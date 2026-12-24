// The product of a matrix [rows][k] and 1 to 8 columns, k a multiple of 32. All CUDA forms of it that a kernel here stands for make the
// same sums: lane l of a row's warp adds x[i] w[i] for i = l, l + 32, ... with an fma each, from 0, and warp_sum adds the lanes' sums.
// Here a row has 8 threads, and thread j makes the sums of lanes 4 j to 4 j + 3, so that it reads 4 weights at a time. Of the steps of
// warp_sum those of 16, 8 and 4 lanes are then shuffles between the threads, and those of 2 and 1 are in a thread.
//
// On an M2 Max one column of a large BF16 or MXFP8 matrix runs at the speed at which the GPU reads the matrix.
#pragma once
#include "metal/ops/common.h"

// The row of a thread: a block has blockDim.x / 8 rows. (Past the last row a thread returns, with all the 8 of its row.)
inline int gemv_row() { return blockIdx.x * (blockDim.x / 8) + threadIdx_x() / 8; }
inline int gemv_lane() { return laneIdx % 8 * 4; }  // the first of the thread's 4 lanes

// W: the weights of the thread's lanes; values<U>(t, wv) gives those of its row's 32-value blocks t to t + U - 1.
template <int NC, int U, class W>
inline void gemv_blocks(W w, device const packed_float4 *x, size_t xs, int t, thread float4 *acc) {
    float4 xv[NC][U], wv[U];
    for (int c = 0; c < NC; c++)
        for (int u = 0; u < U; u++) xv[c][u] = *(device const packed_float4 *)((device const float *)(x + (t + u) * 8) + c * xs);
    w.template values<U>(t, wv);
    for (int u = 0; u < U; u++)
        for (int c = 0; c < NC; c++) acc[c] = fma(xv[c][u], wv[u], acc[c]);
}

// y[c][r] = the row r of W times x[c], the columns xs values apart in x and rows apart in y.
template <int NC, class W>
inline void gemv(device float *y, W w, device const float *x, size_t xs, int r, int rows, int k, bool round_out) {
    // the loads of U blocks go out together: with one after another a small matrix waits for them. (More take too many registers.)
    constexpr int U = NC == 1 ? 4 : NC <= 5 ? 2 : 1;
    device const packed_float4 *xl = (device const packed_float4 *)(x + gemv_lane());
    float4 acc[NC];
    for (int c = 0; c < NC; c++) acc[c] = 0.f;
    int t = 0;
    for (; t + U <= k / 32; t += U) gemv_blocks<NC, U>(w, xl, xs, t, acc);
    for (; t < k / 32; t++) gemv_blocks<NC, 1>(w, xl, xs, t, acc);
    for (int c = 0; c < NC; c++) {
        float4 v = acc[c];
        v += simd_shuffle_xor(v, 4);  // lanes 16 apart
        v += simd_shuffle_xor(v, 2);  // 8
        v += simd_shuffle_xor(v, 1);  // 4
        const float a = (v.x + v.z) + (v.y + v.w);
        if (gemv_lane() == 0) y[(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}
