// NemoChonk-Nano's kernels on the GPU's SIMD-group matrices (metal/ops/matrix.h), each output bit for bit that of the plain kernel.
// kernels_ml5_pf.mm launches them: for the layer-wise prefill the products of a resident matrix and many columns, those of
// stbl_ml5_gemm_pf and stbl_ml5_mx_gemm_pf; for it and for the decode the attention and the indexer's scores (at the end).
//
// The products. A lane l of CUDA's kernels adds the products of the values l, l + 32, .. of a row and a column. A matrix is read fastest when its 64
// values lie together, so both inputs are first copied into an order by lanes: x' [n / 8][32 lanes][J][8 columns][8 values of the lane]
// and w' [rows / 8][32 lanes][J][8 values][8 rows], J = k / 256 matrices a lane. The weights' exact values are BF16 numbers, those of
// MXFP8 codes too, so that one kernel serves both kinds.
#include "metal/ops/gemv.h"
#include "metal/ops/matrix.h"

// A thread: 8 values of 4 lanes of a column. (Of the last 8 columns those past the n-th are that one again.)
struct Ml5GemmXArgs {
    device float *o;
    device const float *x;
    int ldx, k, n;
};
kernel void ml5_gemm_x(constant Ml5GemmXArgs &a [[buffer(0)]]) {
    const uint i = blockIdx.x * blockDim.x + threadIdx_x(), q = a.k / 32, c = i / q, l = i % q % 8 * 4, j = i % q / 8;
    if (c >= (uint(a.n) + 7) / 8 * 8) return;
    device const packed_float4 *x = (device const packed_float4 *)(a.x + (size_t)min(c, uint(a.n) - 1) * a.ldx + j * 256 + l);
    float4 v[8];
    for (int t = 0; t < 8; t++) v[t] = x[t * 8];
    device packed_float4 *o = (device packed_float4 *)a.o + (((size_t)(c / 8) * 32 + l) * (a.k / 256) + j) * 16 + c % 8 * 2;
    for (int e = 0; e < 4; e++, o += a.k / 256 * 16) o[0] = float4(v[0][e], v[1][e], v[2][e], v[3][e]), o[1] = float4(v[4][e], v[5][e], v[6][e], v[7][e]);
}

// A thread: a value of 4 lanes of 4 rows. w.value(r, c): the weights 4 c .. 4 c + 3 of row r
struct Bf16Values {
    device const bfloat *w;
    int k;
    bfloat4 value(size_t r, uint c) const { return ((device const packed_bfloat4 *)(w + r * k))[c]; }
};
struct Mx8Values {
    device const uchar *w, *exps;
    int k;
    bfloat4 value(size_t r, uint c) const {
        return bfloat4(mxfp8x4(as_type<uint>(uchar4(((device const packed_uchar4 *)(w + r * k))[c])), exps[r * (k / 32) + c / 8]));
    }
};
template <class W>
inline void gemm_w(device bfloat *to, W w, int rows, int k) {
    const uint i = blockIdx.x * blockDim.x + threadIdx_x(), q = k / 4, r = i / q * 4, c = i % q, l = c % 8 * 4, j = c / 8;
    if (r >= (uint(rows) + 31) / 32 * 32) return;
    bfloat4 v[4];
    for (uint e = 0; e < 4; e++) v[e] = w.value(min(r + e, uint(rows) - 1), c);
    device packed_bfloat4 *o = (device packed_bfloat4 *)to + (((size_t)(r / 8) * 32 + l) * (k / 256) + j / 8) * 16 + j % 8 * 2 + r / 4 % 2;
    for (int e = 0; e < 4; e++, o += k / 256 * 16) *o = bfloat4(v[0][e], v[1][e], v[2][e], v[3][e]);
}
struct Ml5GemmWArgs {
    device bfloat *o;
    device const bfloat *w;
    int rows, k;
};
kernel void ml5_gemm_w(constant Ml5GemmWArgs &a [[buffer(0)]]) { gemm_w(a.o, Bf16Values{a.w, a.k}, a.rows, a.k); }
struct Ml5GemmMxArgs {
    device bfloat *o;
    device const uchar *w, *exps;
    int rows, k;
};
kernel void ml5_gemm_mx(constant Ml5GemmMxArgs &a [[buffer(0)]]) { gemm_w(a.o, Mx8Values{a.w, a.exps, a.k}, a.rows, a.k); }

// y [n][rows] = bf16(W x). Grid (tiles of 8 M columns from c0 on, tiles of 32 rows), 4 warps. The sums of the lanes l and l + 16 are in a
// warp, those of the 16 pairs in 4 parts of the 4 warps.
struct Ml5GemmArgs {
    device float *y;
    device const float *x;
    device const bfloat *w;
    int ldy, rows, k, n, c0;
};
struct Ml5GemmOut {
    device float *y;
    int ldy, rows, n;
    device float *at(int i, int j) const { return i < n && j < rows ? y + (size_t)i * ldy + j : nullptr; }
    float last(float v) const { return bf16r(v); }
};
// c = lane l's sums for the tile
template <int M, int N>
inline void gemm_lane(thread simdgroup_float8x8 (&c)[M][N], constant Ml5GemmArgs &a, int c0, int r0, int l) {
    const int J = a.k / 256;
    device const float *x[M];
    device const bfloat *w[N];
    UNROLL for (int i = 0; i < M; i++) x[i] = a.x + ((size_t)(c0 / 8 + i) * 32 + l) * J * 64;
    UNROLL for (int j = 0; j < N; j++) w[j] = a.w + ((size_t)(r0 / 8 + j) * 32 + l) * J * 64;
    EACH(M, N) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (int t = 0; t < J; t++) {
        simdgroup_float8x8 xt[M];
        simdgroup_bfloat8x8 wt[N];
        UNROLL for (int i = 0; i < M; i++) simdgroup_load(xt[i], x[i] + t * 64);
        UNROLL for (int j = 0; j < N; j++) simdgroup_load(wt[j], w[j] + t * 64);
        EACH(M, N) simdgroup_multiply_accumulate(c[i][j], xt[i], wt[j], c[i][j]);
    }
}
template <int M>
kernel void ml5_gemm(constant Ml5GemmArgs &a [[buffer(0)]]) {
    constexpr int N = 4, P = 4;
    threadgroup float s[256 * N], nodes[64 * M * N];
    const int c0 = a.c0 + blockIdx.x * 8 * M, r0 = blockIdx.y * 8 * N;
    const Ml5GemmOut out{a.y + (size_t)c0 * a.ldy + r0, a.ldy, a.rows - r0, a.n - c0};
    for (int part = 0; part < P; part++) {
        const int l = mat_lane<P>(part, warpIdx);
        simdgroup_float8x8 n[M][N], c[M][N];
        gemm_lane<M, N>(n, a, c0, r0, l);
        gemm_lane<M, N>(c, a, c0, r0, l + 16);
        EACH(M, N) mat_add(n[i][j], c[i][j]);
        mat_tree<P, M, N>(part, n, s, nodes, out);
    }
}
#define GEMM(m) template [[host_name("ml5_gemm_" #m)]] kernel void ml5_gemm<m>(constant Ml5GemmArgs &a [[buffer(0)]]);
GEMM(1) GEMM(2) GEMM(3) GEMM(4)

// ---- the attention ----
//
// ml5_attn (kernels_ml5.metal) in three launches, which hand on the logits, then the probabilities: lg [positions][16 heads][2048 keys].
// CUDA's stbl_ml5_attn_mh too shares what it reads among the heads. q must be BF16 values, as the engine's are.

constexpr constant int kAH = 16, kAD = 256, kAKeys = 2048;  // attention heads, head dim, the most keys
struct AttnArgs {
    device float *out, *lg;
    device const float *q;
    int ldq;
    device const ushort *kv;
    device const int *sel, *dv;
    int topk, j0;
};
// The keys of position j: how many, and the row of key i in the cache
struct AttnKeys {
    int n;
    bool all;
    device const int *sel;
    AttnKeys(constant AttnArgs &a, int j) {
        const int p = a.dv[0] + a.j0 + j;
        all = p + 1 <= a.topk, n = all ? p + 1 : a.topk, sel = a.sel + (size_t)j * a.topk;
    }
    int row(int i) const { return all ? i : sel[i]; }
};
inline device const packed_bfloat4 *attn_row(constant AttnArgs &a, int row, int at) {
    return (device const packed_bfloat4 *)(a.kv + (size_t)row * 2 * kAD + at);
}

// Grid (blocks of 32 keys, positions), 4 warps: the logits of the 16 heads, not scaled yet. As in ml5_attn, lane l makes the FMA chains over the dims
// 8 l .. 8 l + 7, and the lanes' sums are added as warp_sum adds them: here a warp makes the sums of 8 lanes for all keys and heads, those of
// f + 4 e, and adds them (AttnLanes); then the 4 warps' sums are added.
struct AttnTile {
    simdgroup_float8x8 c[4][2];  // [keys][heads]
};
template <int M>
struct AttnLanes {  // s = the sums of the lanes e, e + M, .. of the warp's 8. k and q: 8 x 8 values for each lane and 8 keys or heads
    static inline void sum(thread AttnTile &s, threadgroup const bfloat *k, threadgroup const bfloat *q, int e) {
        AttnTile o;
        AttnLanes<M * 2>::sum(s, k, q, e), AttnLanes<M * 2>::sum(o, k, q, e + M);
        EACH(4, 2) mat_add(s.c[i][j], o.c[i][j]);
    }
};
template <>
struct AttnLanes<8> {
    static inline void sum(thread AttnTile &s, threadgroup const bfloat *k, threadgroup const bfloat *q, int e) {
        simdgroup_bfloat8x8 kt[4], qt[2];
        UNROLL for (int i = 0; i < 4; i++) simdgroup_load(kt[i], k + (e * 4 + i) * 64);
        UNROLL for (int j = 0; j < 2; j++) simdgroup_load(qt[j], q + (e * 2 + j) * 64);
        EACH(4, 2) s.c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f), simdgroup_multiply_accumulate(s.c[i][j], kt[i], qt[j], s.c[i][j]);
    }
};
kernel void ml5_attn_logits(constant AttnArgs &a [[buffer(0)]]) {
    threadgroup bfloat ks[4][32 * 64], qs[4][16 * 64];  // [warp][its lane e][keys or heads / 8][8 keys][8 dims], [..][8 dims][8 heads]
    const int j = blockIdx.y, i0 = blockIdx.x * 32, lane = laneIdx, f = mat_lane<4>(warpIdx, 0);
    const AttnKeys keys(a, j);
    if (i0 >= keys.n) return;
    threadgroup bfloat *k = ks[warpIdx], *q = qs[warpIdx];
    {  // a thread: key i0 + lane, and 4 of the 8 dims of a head
        const int h = lane / 2, d = lane % 2 * 4;
        device const packed_bfloat4 *kr = attn_row(a, keys.row(min(i0 + lane, keys.n - 1)), f * 8);
        device const packed_float4 *qr = (device const packed_float4 *)(a.q + (size_t)j * a.ldq + h * kAD + f * 8 + d);
        bfloat4 kv[8][2];
        float4 qv[8];
        UNROLL for (int e = 0; e < 8; e++) kv[e][0] = kr[e * 8], kv[e][1] = kr[e * 8 + 1], qv[e] = qr[e * 8];
        UNROLL for (int e = 0; e < 8; e++) {
            threadgroup packed_bfloat4 *to = (threadgroup packed_bfloat4 *)(k + (e * 4 + lane / 8) * 64 + lane % 8 * 8);
            to[0] = kv[e][0], to[1] = kv[e][1];
            UNROLL for (int u = 0; u < 4; u++) q[(e * 2 + h / 8) * 64 + (d + u) * 8 + h % 8] = bfloat(qv[e][u]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    AttnTile s;
    AttnLanes<1>::sum(s, k, q, 0);
    syncthreads();
    threadgroup float *sums = (threadgroup float *)ks;  // [warp][keys / 8][heads / 8][8 keys][8 heads]
    EACH(4, 2) simdgroup_store(s.c[i][j], sums + warpIdx * 512 + (i * 2 + j) * 64);
    syncthreads();
    for (int e = threadIdx_x(); e < 512; e += 128) {
        const int tile = e / 64, key = tile / 2 * 8 + e % 64 / 8, h = tile % 2 * 8 + e % 8;
        a.lg[((size_t)j * kAH + h) * kAKeys + i0 + key] = (sums[e] + sums[512 + e]) + (sums[1024 + e] + sums[1536 + e]);
    }
}

// Grid (heads, positions), 256 threads: the logits become the keys' probabilities, with zeros up to the next multiple of 64 keys
kernel void ml5_attn_softmax(constant AttnArgs &a [[buffer(0)]]) {
    threadgroup float sh[32];
    const int j = blockIdx.y, t = threadIdx_x(), n = AttnKeys(a, j).n;
    device float *lg = a.lg + ((size_t)j * kAH + blockIdx.x) * kAKeys;
    float v[kAKeys / 256], mx = -INFINITY, sum = 0.f;
    UNROLL for (int u = 0; u < kAKeys / 256; u++) v[u] = lg[min(t + 256 * u, n - 1)] * 0.0625f;
    UNROLL for (int u = 0; u < kAKeys / 256; u++) mx = max(mx, v[u]);  // (behind the last key it is that one's again)
    mx = block_max(mx, sh);
    UNROLL for (int u = 0; u < kAKeys / 256; u++) v[u] = t + 256 * u < n ? expf(v[u] - mx) : 0.f, sum += v[u];
    sum = block_sum(sum, sh);
    UNROLL for (int u = 0; u < kAKeys / 256; u++)
        if (t + 256 * u < (n + 63) / 64 * 64) lg[t + 256 * u] = v[u] / sum;
}

// Grid (tiles of 8 M heads x 8 N dims, positions), a warp: the FMA chains over the keys in their order, S x 8 keys a round. The rows of a round
// are asked for while the one before is added.
template <int M, int N, int S>
kernel void ml5_attn_values(constant AttnArgs &a [[buffer(0)]]) {
    constexpr int R = S / 4;  // a lane's keys in a round
    threadgroup bfloat vs[S * N * 64];  // [keys / 8][dims / 8][8 keys][8 dims]
    const int j = blockIdx.y, lane = laneIdx, h0 = blockIdx.x % (2 / M) * 8, d0 = blockIdx.x / (2 / M) * N * 8;
    const AttnKeys keys(a, j);
    device const float *p = a.lg + ((size_t)j * kAH + h0) * kAKeys;
    simdgroup_float8x8 c[M][N];
    EACH(M, N) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    bfloat4 v[R][N * 2];
    int row[R];
#define ROWS(i) UNROLL for (int r = 0; r < R; r++) row[r] = keys.row(min((i) + r * 32 + lane, keys.n - 1));
#define VALUES UNROLL for (int r = 0; r < R; r++) UNROLL for (int e = 0; e < N * 2; e++) v[r][e] = attn_row(a, row[r], kAD + d0)[e];
    ROWS(0)
    VALUES
    ROWS(S * 8)
    for (int i = 0; i < keys.n; i += S * 8) {
        UNROLL for (int r = 0; r < R; r++) UNROLL for (int e = 0; e < N * 2; e++)
            *(threadgroup packed_bfloat4 *)(vs + ((r * 4 + lane / 8) * N + e / 2) * 64 + lane % 8 * 8 + e % 2 * 4) = v[r][e];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        VALUES
        ROWS(i + S * 16)
        simdgroup_float8x8 pt[S][M];
        simdgroup_bfloat8x8 vt[S][N];
        UNROLL for (int s = 0; s < S; s++) {
            UNROLL for (int m = 0; m < M; m++) simdgroup_load(pt[s][m], p + m * 8 * kAKeys + i + s * 8, kAKeys);
            UNROLL for (int n = 0; n < N; n++) simdgroup_load(vt[s][n], vs + (s * N + n) * 64);
        }
        UNROLL for (int s = 0; s < S; s++) EACH(M, N) simdgroup_multiply_accumulate(c[i][j], pt[s][i], vt[s][j], c[i][j]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef ROWS
#undef VALUES
    threadgroup float *o = (threadgroup float *)vs;
    UNROLL for (int m = 0; m < M; m++) UNROLL for (int n = 0; n < N; n++) {
        simdgroup_store(c[m][n], o);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = lane; e < 64; e += 32) a.out[((size_t)j * kAH + h0 + m * 8 + e / 8) * kAD + d0 + n * 8 + e % 8] = bf16r(o[e]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#define VALUES(m, n, s) template [[host_name("ml5_attn_values_" #m "_" #n)]] kernel void ml5_attn_values<m, n, s>(constant AttnArgs &a [[buffer(0)]]);
VALUES(1, 1, 8) VALUES(1, 2, 4) VALUES(2, 2, 4)

// ---- the indexer's scores ----
//
// ml5_idx_score for several positions at once. Grid (tiles of 8 R keys, tiles of 2 C positions with 4 heads each), a warp. The last tiles begin
// earlier, so that they end with the cache's keys and with the positions: what two tiles have, both write.
constexpr constant int kIH = 4, kID = 128, kIRow = 132;  // as in kernels_ml5.metal
struct IdxScoreArgs {
    device float *sc;
    device const float *ik, *iqq, *wq;
    device const int *dv;
    int j0, topk, ctx, n;
};
template <int R, int C>
kernel void ml5_idx_score(constant IdxScoreArgs &a [[buffer(0)]]) {
    constexpr int P = 2 * C;  // positions
    threadgroup float ds[8 * 8 * C];
    const int j0 = min((int)blockIdx.y * P, a.n - P), s0 = min((int)blockIdx.x * 8 * R, a.ctx - 8 * R), p0 = a.dv[0] + a.j0 + j0;
    if (p0 + P <= a.topk || s0 >= p0 + P) return;
    device const float *ik = a.ik + (size_t)s0 * kIRow, *iq = a.iqq + (size_t)j0 * kIH * kID;
    simdgroup_float8x8 d[R][C];
    EACH(R, C) d[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (int t = 0; t < kID; t += 8) {
        simdgroup_float8x8 k[R], q[C];
        UNROLL for (int i = 0; i < R; i++) simdgroup_load(k[i], ik + i * 8 * kIRow + t, kIRow);
        UNROLL for (int j = 0; j < C; j++) simdgroup_load(q[j], iq + j * 8 * kID + t, kID, ulong2(0), true);  // (a column is a head)
        EACH(R, C) simdgroup_multiply_accumulate(d[i][j], k[i], q[j], d[i][j]);
    }
    // a lane: 4 keys at a time of a position
    const int j = laneIdx % P, p = p0 + j;
    const float4 wq = *(device const packed_float4 *)(a.wq + (size_t)(j0 + j) * kIH);
    UNROLL for (int i = 0; i < R; i++) {
        UNROLL for (int e = 0; e < C; e++) simdgroup_store(d[i][e], ds + e * 8, 8 * C);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = laneIdx / P * 4; e < 8; e += 128 / P)
            for (int u = e; u < e + 4; u++) {
                const int s = s0 + i * 8 + u;
                if (p + 1 <= a.topk || s > p) continue;
                const float4 dh = *(threadgroup const packed_float4 *)(ds + u * 8 * C + j * kIH);
                float tot = 0.f;
                UNROLL for (int h = 0; h < kIH; h++) tot += wq[h] * max(dh[h], 0.f);
                a.sc[(size_t)(j0 + j) * a.ctx + s] = ik[(i * 8 + u) * kIRow + kID] * tot;
            }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#define SCORE(r, c) template [[host_name("ml5_idx_score_" #r "_" #c)]] kernel void ml5_idx_score<r, c>(constant IdxScoreArgs &a [[buffer(0)]]);
SCORE(2, 1) SCORE(4, 2) SCORE(4, 4)
