// NemoChonk-Nano's routed experts in the layer-wise prefill on Metal, on the GPU's SIMD-group matrices (metal/ops/matrix.h) in place of
// the tensor cores of kernels_ml5_xtc.cu: each output bit for bit what stbl_ml5_xpf gives. kernels_ml5_xtc.mm launches them.
//
// CUDA's kernel adds the 32 products of a block as integers, and needs an argument, limbs and a flag for that. Here a warp makes the
// chain itself, d = fma(x[i], f[i], d) for the 32 values in order, with 4 products of matrices, for 32 rows and 8 or 16 columns at once.
// Then it adds d as the lane does, acc = fma(scale, d, acc), with the matrix that has the 8 rows' scales on its diagonal.
#include "metal/ops/matrix.h"

struct Ml5XpfArgs {  // as in kernels.h
    device const uchar *w[64], *s[64];
    int q0[64], cnt[64];
    device const float *x;
    device const int *xrow;
    int ldx;
    device float *y;
    int ldy;
};
// x' has the columns in groups of 8, all of one expert: group i is its columns at[i] .. at[i] + 7. First come those that make a tile of 16
// columns with the next, then the single ones, from group `first` on. (The host makes the table: to look for the expert here takes a tenth
// of a tile's time.)
struct Ml5XtcGroups {
    ushort g[384], at[384];
};
struct Ml5XtcArgs {
    Ml5XpfArgs m;
    Ml5XtcGroups t;
    device bfloat *x;  // x' [groups][k][8]
    int rows, k, first;
};

// Grid (parts of k, groups), a thread: 4 values of each of the group's 8 columns. (Past an expert's last column that one again.)
kernel void ml5_xtc_x(constant Ml5XtcArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= a.k / 4) return;
    const int g = a.t.g[blockIdx.y], at = a.t.at[blockIdx.y];
    float4 v[8];
    for (int c = 0; c < 8; c++) {
        const int q = a.m.q0[g] + min(at + c, a.m.cnt[g] - 1);
        v[c] = ((device const packed_float4 *)(a.m.x + (size_t)(a.m.xrow ? a.m.xrow[q] : q) * a.m.ldx))[i];
    }
    device packed_bfloat4 *o = (device packed_bfloat4 *)a.x + ((size_t)blockIdx.y * a.k + i * 4) * 2;
    for (int e = 0; e < 4; e++) {
        o[e * 2] = bfloat4(float4(v[0][e], v[1][e], v[2][e], v[3][e]));
        o[e * 2 + 1] = bfloat4(float4(v[4][e], v[5][e], v[6][e], v[7][e]));
    }
}

// The codes of 32 rows' block b as the matrices f [4][4][8 rows][8 values] and the rows' scales on the diagonals of sc [4][8][8]. A lane has a row.
inline void xtc_block(threadgroup half4 *f, threadgroup bfloat *sc, device const uchar *w, device const uchar *s, int k, int b) {
    const int r = laneIdx;
    const uint4 u = uint4(((device const packed_uint4 *)(w + (size_t)r * (k / 2)))[b]);
    threadgroup half4 *o = f + r / 8 * 64 + r % 8 * 2;
    UNROLL for (int q = 0; q < 4; q++) {
        half2 v[4];
        fp4x8(u[q], v);  // 2^-14 of the values
        o[q * 16] = half4(v[0].x, v[1].x, v[2].x, v[3].x) * 0x1p14h, o[q * 16 + 1] = half4(v[0].y, v[1].y, v[2].y, v[3].y) * 0x1p14h;
    }
    sc[r / 8 * 64 + r % 8 * 9] = as_type<bfloat>(ushort(s[(size_t)r * (k / 32) + b] << 7));
}

// Grid (tiles of 32 rows, tiles of 8 N columns), 4 warps. ONE: a lane has no second block and the lanes from 24 on have none (k <= 768): a
// warp adds the blocks l, l + 16 and l + 8 for two of the numbers l < 8. Otherwise it goes through 8 of the 32 lanes, one after another.
struct Ml5XtcOut {
    device float *y;
    int ldy, rows, cnt;
    device float *at(int i, int j) const { return i < rows && j < cnt ? y + (size_t)j * ldy + i : nullptr; }
    float last(float v) const { return v; }
};
template <int N, bool ONE>
kernel void ml5_xtc(constant Ml5XtcArgs &a [[buffer(0)]]) {
    constexpr int M = 4, P = ONE ? 2 : 8;
    threadgroup half4 f_[4 * 256];
    threadgroup bfloat sc_[4 * 64 * M];
    threadgroup float nodes[(ONE ? 1 : 2) * 64 * M * N];
    threadgroup half4 *f = f_ + warpIdx * 256;
    threadgroup bfloat *sc = sc_ + warpIdx * 64 * M;
    for (int e = laneIdx; e < 64 * M; e += 32) sc[e] = 0.bf;
    const int i0 = a.first + blockIdx.y * N, g = a.t.g[i0], at = a.t.at[i0], r0 = blockIdx.x * 8 * M, nb = a.k / 32;
    device const uchar *w = a.m.w[g] + (size_t)r0 * (a.k / 2), *s = a.m.s[g] + (size_t)r0 * nb;
    device const bfloat *x[N];
    UNROLL for (int j = 0; j < N; j++) x[j] = a.x + (size_t)(i0 + j) * a.k * 8;
    const Ml5XtcOut out{a.m.y + (size_t)(a.m.q0[g] + at) * a.m.ldy + r0, a.m.ldy, a.rows - r0, a.m.cnt[g] - at};
    for (int part = 0; part < P; part++) {
        const int l = mat_lane<P>(part, warpIdx);
        simdgroup_float8x8 acc[M][N];
        EACH(M, N) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (int u = 0; u < (ONE ? 3 : (nb + 31) / 32); u++) {
            const int b = l + (ONE ? u * 16 % 24 : u * 32);  // (ONE: 0, 16, 8 further)
            if (b >= nb) continue;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            xtc_block(f, sc, w, s, a.k, b);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 d[M][N];
            EACH(M, N) d[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
            UNROLL for (int q = 0; q < 4; q++) {
                simdgroup_half8x8 ft[M];
                simdgroup_bfloat8x8 xt[N];
                UNROLL for (int i = 0; i < M; i++) simdgroup_load(ft[i], (threadgroup half *)f + (i * 4 + q) * 64);
                UNROLL for (int j = 0; j < N; j++) simdgroup_load(xt[j], x[j] + (b * 4 + q) * 64);
                EACH(M, N) simdgroup_multiply_accumulate(d[i][j], ft[i], xt[j], d[i][j]);
            }
            simdgroup_bfloat8x8 st[M];
            UNROLL for (int i = 0; i < M; i++) simdgroup_load(st[i], sc + i * 64);
            EACH(M, N) simdgroup_multiply_accumulate(acc[i][j], st[i], d[i][j], acc[i][j]);
        }
        mat_tree<P, M, N, 512>(part, acc, (threadgroup float *)f_, nodes, out);
    }
}
#define XTC(name, n, one) template [[host_name(name)]] kernel void ml5_xtc<n, one>(constant Ml5XtcArgs &a [[buffer(0)]]);
XTC("ml5_xtc_1", 1, false) XTC("ml5_xtc_2", 2, false) XTC("ml5_xtc_1_24", 1, true) XTC("ml5_xtc_2_24", 2, true)
