// The product of a matrix [rows][k] and n columns, k a multiple of 32. All CUDA forms of it that a kernel here stands for make the same
// sums: lane l of a row's warp adds x[i] w[i] for i = l, l + 32, ... with an fma each, from 0, and warp_sum adds the lanes' sums.
// Here a row has 8 threads, and thread j makes the sums of lanes 4 j to 4 j + 3, so that it reads 4 weights at a time. Of the steps of
// warp_sum those of 16, 8 and 4 lanes are then shuffles between the threads, and those of 2 and 1 are in a thread.
//
// The grid is (blocks of 8 rows, tiles of NC columns). On an M2 Max one column of a large BF16 or MXFP8 matrix runs at the speed at which
// the GPU reads the matrix, and tiles of 4 make 1.1 to 1.2 * 10^12 fma a second.
#pragma once
#ifndef __METAL_VERSION__
// The launchers' side: how many columns a tile has in a launch of n. A kernel has instances for 1 to 5.
inline int gemv_tile(int n) { return n < 2 ? 1 : n <= 5 ? n : n == 6 ? 3 : 4; }
#else
#include "metal/ops/common.h"

// The row of a thread: a block has blockDim.x / 8 rows. (Past the last row a thread returns, with all the 8 of its row.)
inline int gemv_row() { return blockIdx.x * (blockDim.x / 8) + threadIdx_x() / 8; }
inline int gemv_lane() { return laneIdx % 8 * 4; }  // the first of the thread's 4 lanes

// warp_sum of a row's 32 lanes: each of its 8 threads gives the sums of its 4 and gets the whole
inline float gemv_total(float4 v) {
    v += simd_shuffle_xor(v, 4);  // lanes 16 apart
    v += simd_shuffle_xor(v, 2);  // 8
    v += simd_shuffle_xor(v, 1);  // 4
    return (v.x + v.z) + (v.y + v.w);
}

// W: the weights of the thread's lanes; values<U>(t, wv) gives those of its row's 32-value blocks t to t + U - 1.
template <int NC, int U, class W>
inline void gemv_blocks(W w, thread device const packed_float4 *const *x, int t, thread float4 *acc) {
    float4 xv[NC][U], wv[U];
    for (int c = 0; c < NC; c++)
        for (int u = 0; u < U; u++) xv[c][u] = x[c][(t + u) * 8];
    w.template values<U>(t, wv);
    for (int u = 0; u < U; u++)
        for (int c = 0; c < NC; c++) acc[c] = fma(xv[c][u], wv[u], acc[c]);
}
// The sums of the thread's lanes: acc[c] += the row's products with the column x[c], of which x[c] points to the thread's first values
template <int NC, class W>
inline void gemv_lanes(W w, thread device const packed_float4 *const *x, int k, thread float4 *acc) {
    // the loads of U blocks go out together: with one after another a small matrix waits for them. (More take too many registers.)
    constexpr int U = NC == 1 ? 4 : 2;
    int t = 0;
    for (; t + U <= k / 32; t += U) gemv_blocks<NC, U>(w, x, t, acc);
    for (; t < k / 32; t++) gemv_blocks<NC, 1>(w, x, t, acc);
}

// y[c][r] = the row r of W times x[c] for the columns c of a tile, xs values apart in x and ys in y. (Past the last of the n columns a
// tile makes that one again and stores nothing.)
template <int NC, class W>
inline void gemv(device float *y, size_t ys, W w, device const float *x, size_t xs, int r, int k, int n, bool round_out) {
    const int c0 = blockIdx.y * NC;
    device const packed_float4 *xc[NC];  // (4 columns are a fifth faster so than with an address worked out at each load)
    float4 acc[NC];
    for (int c = 0; c < NC; c++) {
        xc[c] = (device const packed_float4 *)(x + min(c0 + c, n - 1) * xs + gemv_lane());
        acc[c] = 0.f;
    }
    gemv_lanes<NC>(w, xc, k, acc);
    for (int c = 0; c < NC; c++) {
        const float a = gemv_total(acc[c]);
        if (gemv_lane() == 0 && c0 + c < n) y[(c0 + c) * ys + r] = round_out ? bf16r(a) : a;
    }
}

// BF16 weights
struct Bf16Row {
    device const packed_bfloat4 *w;
    template <int U>
    void values(int t, thread float4 *wv) const {
        bfloat4 v[U];
        for (int u = 0; u < U; u++) v[u] = w[(t + u) * 8];
        for (int u = 0; u < U; u++) wv[u] = float4(v[u]);
    }
};
inline Bf16Row bf16_row(device const bfloat *w, size_t r, int k) { return {(device const packed_bfloat4 *)(w + r * k + gemv_lane())}; }
#endif
