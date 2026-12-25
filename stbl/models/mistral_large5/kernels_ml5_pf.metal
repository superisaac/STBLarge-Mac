// NemoChonk-Nano's layer-wise prefill on Metal: the products of a resident matrix and many columns on the GPU's SIMD-group matrices
// (metal/ops/matrix.h), each output bit for bit what stbl_ml5_gemm_pf or stbl_ml5_mx_gemm_pf gives. kernels_ml5_pf.mm launches them.
//
// A lane l of CUDA's kernels adds the products of the values l, l + 32, .. of a row and a column. A matrix is read fastest when its 64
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
        return bfloat4(e4m3x4(as_type<uint>(uchar4(((device const packed_uchar4 *)(w + r * k))[c]))) * e8m0(exps[r * (k / 32) + c / 8]));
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
