// NemoChonk-Nano-95B-A7B-Preview's vision tower on Metal: the kernels of kernels_vision.cu by their names, every activation BF16 between
// them and fp32 inside (vision.h). kernels_vision.mm launches them.
//
// The patches, the norm and the merge are CUDA's kernels. The products and the attention have its steps and its roundings, and an order
// of additions of their own, because the tensor cores' is not known: a sum over k is the chain c = fma(a[k], b[k], c), k = 0, 1, 2, ...
// So simdgroup_multiply_accumulate computes it on the measured GPU (metal/test_math.cpp). The Metal Shading Language Specification
// does not say how that function rounds, so another GPU may give other bits.
#include "metal/ops/common.h"

#define UNROLL _Pragma("clang loop unroll(full)")  // (a loop over matrices that is left a loop has them in memory, not in registers)

inline float2 bf16r(float2 v) { return float2(bfloat2(v)); }

struct MvPatchesArgs {
    device ushort *x;
    device const ushort *px;
    int H, W, ps, kc;
};
kernel void mv_patches(constant MvPatchesArgs &a [[buffer(0)]]) {
    const uint ps = a.ps, wp = a.W / ps, hp = a.H / ps, i = blockIdx.x * 256 + threadIdx_x();
    if (i >= hp * wp * a.kc) return;
    const uint f = i % a.kc, p = i / a.kc;
    if (f >= 3 * ps * ps) {
        a.x[i] = 0;
        return;
    }
    const uint c = f / (ps * ps), py = f / ps % ps, px = f % ps, pr = p / wp, pc = p % wp;
    a.x[i] = a.px[((size_t)c * a.H + pr * ps + py) * a.W + pc * ps + px];
}

// a block of 256 a row
struct MvRmsnormArgs {
    device bfloat *y;
    device const bfloat *x, *w;
    int dim;
    float eps;
};
kernel void mv_rmsnorm(constant MvRmsnormArgs &a [[buffer(0)]]) {
    threadgroup float sh[8];
    const size_t row = (size_t)blockIdx.x * a.dim;
    float ss = 0.f;
    for (int d = threadIdx_x(); d < a.dim; d += 256) {
        const float v = float(a.x[row + d]);
        ss = fma(v, v, ss);
    }
    const float r = rsqrtf(block_sum(ss, sh) / (float)a.dim + a.eps);
    for (int d = threadIdx_x(); d < a.dim; d += 256) a.y[row + d] = bfloat(float(a.x[row + d]) * r * float(a.w[d]));
}

struct MvMergeArgs {
    device ushort *y;
    device const ushort *x;
    int hp, wp, dim, m;
};
kernel void mv_merge(constant MvMergeArgs &a [[buffer(0)]]) {
    const uint m = a.m, wp = a.wp, bw = wp / m, K = a.dim * m * m, i = blockIdx.x * 256 + threadIdx_x();
    if (i >= a.hp / m * bw * K) return;
    const uint f = i % K, d = f / (m * m), q = f % (m * m), t = i / K;
    a.y[i] = a.x[((size_t)(m * (t / bw) + q / m) * wp + m * (t % bw) + q % m) * a.dim + d];
}

// ---------------------------------------------------------------------------------------------------- the products
enum { kMvBits, kMvRes, kMvGelu, kMvSwiglu, kMvQkv };  // vision.h says what each does with the sums
struct MvG {                                            // as in kernels_vision.mm
    device bfloat *y;
    device const bfloat *xb, *w;
    device const int *rc;
    device const float *cs;
    int rows, k, n, heads, hd;
};
struct MvGemmArgs {
    MvG g;
};

// torch's tanh GELU of a BF16 value, rounded to BF16
inline float mv_gelu_tanh(float x) {
    const float kBeta = 0.7978845608028654f, kKappa = 0.044715f;  // sqrt(2 / pi)
    const float inner = kBeta * fma(kKappa, x * x * x, x);
    return bf16r(0.5f * x * (1.f + tanhf(inner)));
}
// bf16(bf16(silu(gate)) up)
inline float mv_swiglu(float g, float u) { return bf16r(bf16r(g / (1.f + expf(-g))) * u); }

// the outputs (m, r) and (m, r + 1), r even, from their sums (kMvSwiglu's are made by its caller)
template <int kKind>
inline void mv_epi(constant MvG &g, int m, int r, float2 sum) {
    const float2 v = bf16r(sum);
    device bfloat2 *y = (device bfloat2 *)(g.y + (size_t)m * g.rows + r);
    if (kKind == kMvBits) {
        *y = bfloat2(v);
    } else if (kKind == kMvRes) {
        *y = bfloat2(float2(*y) + v);
    } else if (kKind == kMvGelu) {
        *y = bfloat2(float2(mv_gelu_tanh(v.x), mv_gelu_tanh(v.y)));
    } else {  // kMvQkv
        const int D = g.heads * g.hd, part = r / D, head = r % D / g.hd, d = r % g.hd, p = d / 2, half_ = g.hd / 2;
        float2 x = v;
        if (part < 2) {  // q and k: the pair times the complex number c + s i of the patch's row, for the first quarter of the pairs, or column
            const int at = g.rc[2 * m + (p < half_ / 2 ? 0 : 1)];
            const float2 cs = ((device const float2 *)g.cs)[at * half_ + p];
            x = bf16r(float2(fma(v.x, cs.x, -(v.y * cs.y)), fma(v.x, cs.y, v.y * cs.x)));
        }
        *(device bfloat2 *)(g.y + (((size_t)part * g.heads + head) * g.n + m) * g.hd + d) = bfloat2(x);
    }
}

// y [n][rows] from xb [n][k] and w [rows][k] (k % 16 == 0). A block has 64 positions and 64 rows, a warp 32 and 32 of them in 4 x 4 pieces
// of 8 x 8. Both inputs go through threadgroup memory, 16 values of k at a time: xb's as they are, w's turned, k down.
constexpr constant int kTM = 64, kTN = 64, kTK = 16;
template <int kKind>
kernel void mv_gemm(constant MvGemmArgs &args [[buffer(0)]]) {
    constant MvG &g = args.g;
    threadgroup float A[kTM * kTK], B[kTK * kTN];
    const int tid = threadIdx_x(), lane = laneIdx, wm = warpIdx / 2 * 32, wn = warpIdx % 2 * 32, m0 = blockIdx.y * kTM, n0 = blockIdx.x * kTN;
    simdgroup_float8x8 c[4][4];
    UNROLL for (int i = 0; i < 4; i++) UNROLL for (int j = 0; j < 4; j++) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    // a thread's part of the copies: values 4 q .. 4 q + 3 of 2 rows of each input (past the end the last row's, which nobody uses)
    const int q = tid % 4, r0 = tid / 4, r1 = r0 + 32;
    const auto xb = (device const bfloat4 *)g.xb + q, w = (device const bfloat4 *)g.w + q;
    const size_t K = g.k / 4;
    device const bfloat4 *x0 = xb + min(m0 + r0, g.n - 1) * K, *x1 = xb + min(m0 + r1, g.n - 1) * K;
    device const bfloat4 *w0 = w + min(n0 + r0, g.rows - 1) * K, *w1 = w + min(n0 + r1, g.rows - 1) * K;
    threadgroup float4 *a0 = (threadgroup float4 *)A + tid, *a1 = a0 + 128;
    threadgroup float *b = B + q * 4 * kTN;
    for (int k = 0; k < g.k / 4; k += kTK / 4) {
        *a0 = float4(x0[k]), *a1 = float4(x1[k]);
        const float4 v0 = float4(w0[k]), v1 = float4(w1[k]);
        UNROLL for (int e = 0; e < 4; e++) b[e * kTN + r0] = v0[e], b[e * kTN + r1] = v1[e];
        syncthreads();
        UNROLL for (int kk = 0; kk < kTK; kk += 8) {
            simdgroup_float8x8 x[4], y[4];
            UNROLL for (int i = 0; i < 4; i++) simdgroup_load(x[i], A + (wm + i * 8) * kTK + kk, kTK);
            UNROLL for (int j = 0; j < 4; j++) simdgroup_load(y[j], B + kk * kTN + wn + j * 8, kTN);
            UNROLL for (int i = 0; i < 4; i++) UNROLL for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(c[i][j], x[i], y[j], c[i][j]);
        }
        syncthreads();
    }
    // the outputs by way of the warp's quarter of A: 8 positions at a time, their 32 rows shared out among the lanes in pairs
    threadgroup float *o = A + warpIdx * 256;
    UNROLL for (int i = 0; i < 4; i++) {
        UNROLL for (int j = 0; j < 4; j++) simdgroup_store(c[i][j], o + j * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (kKind == kMvSwiglu) {  // 8 gates, their 8 ups, 8 gates, 8 ups
            UNROLL for (int e = lane; e < 64; e += 32) {
                const int m = m0 + wm + i * 8 + e / 8, at = e % 8 / 4 * 16 + e % 4 * 2, r = n0 + wn + at;
                threadgroup const float *u = o + e / 8 * 32 + at;
                if (m < g.n && r < g.rows)
                    *(device bfloat2 *)(g.y + (size_t)m * (g.rows / 2) + r / 16 * 8 + r % 16) =
                        bfloat2(float2(mv_swiglu(bf16r(u[0]), bf16r(u[8])), mv_swiglu(bf16r(u[1]), bf16r(u[9]))));
            }
        } else {
            UNROLL for (int e = lane; e < 128; e += 32) {
                const int m = m0 + wm + i * 8 + e / 16, r = n0 + wn + e % 16 * 2;
                if (m < g.n && r < g.rows) mv_epi<kKind>(g, m, r, ((threadgroup float2 *)o)[e]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#define GEMM(name, kind) template [[host_name(name)]] kernel void mv_gemm<kind>(constant MvGemmArgs &args [[buffer(0)]]);
GEMM("mv_gemm_bits", kMvBits) GEMM("mv_gemm_res", kMvRes) GEMM("mv_gemm_gelu", kMvGelu) GEMM("mv_gemm_swiglu", kMvSwiglu) GEMM("mv_gemm_qkv", kMvQkv)

// ---------------------------------------------------------------------------------------------------- the attention (head dim 128)
// Grid (queries in blocks of 64, heads), a warp 16 rows, keys k0 .. k1 - 1 in tiles of 32: S = q k^T, the online softmax in exp2 with the
// scale folded (p = exp2(s sl2 - m sl2)), o += bf16(p) v, and at the end o / l, l the sum of the unrounded p.
// Between the launches over parts of the keys a row's sums, its largest score and its l are in state [heads][rows][130].
struct MvAttnArgs {
    device bfloat *o;
    device const bfloat *pack;
    device float *state;
    int n, heads, q0, rows, k0, k1;
    float sl2;
};
constexpr constant int kAQ = 64, kAK = 32, kAS = 130;
kernel void mv_attn(constant MvAttnArgs &a [[buffer(0)]]) {
    // by turns: 16 values of the 64 queries, and of the tile's keys; S, which becomes p, and 16 rows of the values; half of the outputs
    threadgroup float sm[4096];
    threadgroup float *A = sm, *B = sm + kAQ * 16, *P = sm + warpIdx * 16 * kAK, *W = sm + kAQ * kAK;
    const int n = a.n, h = blockIdx.y, b0 = blockIdx.x * kAQ, tid = threadIdx_x(), lane = laneIdx, row = lane / 2, col = lane % 2;
    const auto pack = (device const bfloat4 *)a.pack;
    device const bfloat4 *Q = pack + ((size_t)h * n + min(a.q0 + b0 + tid / 2, n - 1)) * 32 + col * 2;
    device const bfloat4 *K = pack + (size_t)(a.heads + h) * n * 32, *V = pack + (size_t)(2 * a.heads + h) * n * 32;
    device float *st = a.state + ((size_t)h * a.rows + b0 + warpIdx * 16) * kAS;  // the warp's rows
    simdgroup_float8x8 O[2][16];
    float mx = -INFINITY, ls = 0.f;
    if (a.k0 == 0) {
        UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 16; j++) O[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    } else {
        UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 16; j++) simdgroup_load(O[i][j], st + i * 8 * kAS + j * 8, kAS);
        mx = st[row * kAS + 128], ls = st[row * kAS + 129];
    }
    for (int k0 = a.k0; k0 < a.k1; k0 += kAK) {
        {
            simdgroup_float8x8 S[2][4];
            UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 4; j++) S[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
            device const bfloat4 *key = K + min(k0 + tid / 4, n - 1) * 32 + tid % 4;
            for (int c = 0; c < 32; c += 4) {
                ((threadgroup float4 *)A)[tid * 2] = float4(Q[c]), ((threadgroup float4 *)A)[tid * 2 + 1] = float4(Q[c + 1]);
                ((threadgroup float4 *)B)[tid] = float4(key[c]);
                syncthreads();
                UNROLL for (int kk = 0; kk < 16; kk += 8) {
                    simdgroup_float8x8 x[2], y[4];
                    UNROLL for (int i = 0; i < 2; i++) simdgroup_load(x[i], A + (warpIdx * 2 + i) * 8 * 16 + kk, 16);
                    UNROLL for (int j = 0; j < 4; j++) simdgroup_load(y[j], B + j * 8 * 16 + kk, 16, 0, true);
                    UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(S[i][j], x[i], y[j], S[i][j]);
                }
                syncthreads();
            }
            UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 4; j++) simdgroup_store(S[i][j], P + i * 8 * kAK + j * 8, kAK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // the softmax: two lanes a row, each with 16 keys
        threadgroup float4 *mine = (threadgroup float4 *)(P + row * kAK) + col * 4;
        float4 s[4];
        UNROLL for (int i = 0; i < 4; i++) s[i] = select(mine[i], -INFINITY, k0 + col * 16 + i * 4 + int4(0, 1, 2, 3) >= n);  // keys past n out
        const float4 s4 = max(max(s[0], s[1]), max(s[2], s[3]));
        float m = max(max(s4.x, s4.y), max(s4.z, s4.w));
        m = max(mx, max(m, simd_shuffle_xor(m, 1)));
        const float ms = m * a.sl2, sc = exp2f((mx - m) * a.sl2);  // sc: what the sums so far are worth now (0 at the first tile: mx is -inf)
        mx = m;
        float4 l4 = 0.f;
        UNROLL for (int i = 0; i < 4; i++) {
            const float4 p = exp2f(fma(s[i], a.sl2, -ms));
            l4 += p, mine[i] = float4(bfloat4(p));
        }
        const float l = (l4.x + l4.y) + (l4.z + l4.w);
        ls = fma(ls, sc, l + simd_shuffle_xor(l, 1));
        if (simd_any(sc != 1.f)) {  // the sums times sc, by a diagonal matrix
            threadgroup float *X = W + warpIdx * 128;
            UNROLL for (int e = 0; e < 4; e++) X[lane * 4 + e] = 0.f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (col == 0) X[row / 8 * 64 + row % 8 * 9] = sc;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (int i = 0; i < 2; i++) {
                simdgroup_float8x8 d;
                simdgroup_load(d, X + i * 64, 8);
                UNROLL for (int j = 0; j < 16; j++) simdgroup_multiply(O[i][j], d, O[i][j]);
            }
        }
        for (int kv = 0; kv < kAK; kv += 16) {
            syncthreads();
            UNROLL for (int i = 0; i < 16; i += 4)
                ((threadgroup float4 *)W)[(i + warpIdx) * 32 + lane] = float4(V[(size_t)min(k0 + kv + i + (int)warpIdx, n - 1) * 32 + lane]);
            syncthreads();
            UNROLL for (int kk = 0; kk < 16; kk += 8) {
                simdgroup_float8x8 p[2];
                UNROLL for (int i = 0; i < 2; i++) simdgroup_load(p[i], P + i * 8 * kAK + kv + kk, kAK);
                UNROLL for (int j = 0; j < 16; j++) {
                    simdgroup_float8x8 v;
                    simdgroup_load(v, W + kk * 128 + j * 8, 128);
                    UNROLL for (int i = 0; i < 2; i++) simdgroup_multiply_accumulate(O[i][j], p[i], v, O[i][j]);
                }
            }
        }
        syncthreads();
    }
    if (a.k1 < n) {
        UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 16; j++) simdgroup_store(O[i][j], st + i * 8 * kAS + j * 8, kAS);
        if (col == 0) st[row * kAS + 128] = mx, st[row * kAS + 129] = ls;
        return;
    }
    const float inv = 1.f / ls;
    const int r = a.q0 + b0 + warpIdx * 16 + row;
    threadgroup float *o = sm + warpIdx * 16 * 64;
    UNROLL for (int half_ = 0; half_ < 2; half_++) {
        UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 8; j++) simdgroup_store(O[i][half_ * 8 + j], o + i * 8 * 64 + j * 8, 64);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (int d = col * 32; d < col * 32 + 32; d += 4)
            if (r < n) *(device bfloat4 *)(a.o + ((size_t)r * a.heads + h) * 128 + half_ * 64 + d) = bfloat4(*(threadgroup float4 *)(o + row * 64 + d) * inv);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// the check's reference: a thread a (query, head), fp32 throughout (two passes over the keys), o fp32
struct MvAttnRefArgs {
    device float *o;
    device const bfloat *pack;
    int n, heads;
    float scale;
};
kernel void mv_attn_ref(constant MvAttnRefArgs &a [[buffer(0)]]) {
    const int r = blockIdx.x * 64 + threadIdx_x(), h = blockIdx.y, n = a.n;
    if (r >= n) return;
    device const bfloat *q = a.pack + ((size_t)h * n + r) * 128, *K = a.pack + (size_t)(a.heads + h) * n * 128, *V = a.pack + (size_t)(2 * a.heads + h) * n * 128;
    float m = -INFINITY, l = 0.f, acc[128];
    for (int j = 0; j < n; j++) {
        float d = 0.f;
        for (int e = 0; e < 128; e++) d = fma(float(q[e]), float(K[j * 128 + e]), d);
        m = max(m, d * a.scale);
    }
    for (int e = 0; e < 128; e++) acc[e] = 0.f;
    for (int j = 0; j < n; j++) {
        float d = 0.f;
        for (int e = 0; e < 128; e++) d = fma(float(q[e]), float(K[j * 128 + e]), d);
        const float p = expf(d * a.scale - m);
        l += p;
        for (int e = 0; e < 128; e++) acc[e] = fma(p, float(V[j * 128 + e]), acc[e]);
    }
    for (int e = 0; e < 128; e++) a.o[((size_t)r * a.heads + h) * 128 + e] = acc[e] / l;
}
