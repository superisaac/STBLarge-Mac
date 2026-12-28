// The product of a matrix [rows][k] and n columns, k a multiple of 32. All CUDA forms of it that a kernel here stands for make the same
// sums: lane l of a row's warp adds x[i] w[i] for i = l, l + 32, ... with an fma each, from 0, and warp_sum adds the lanes' sums.
// Here a row has 8 threads, each of which makes the sums of 4 lanes next to each other, so that it reads 4 weights at a time. Of the
// steps of warp_sum those of 16, 8 and 4 lanes are then shuffles between the threads, and those of 2 and 1 are in a thread.
//
// The 4 threads of a quad have the same lanes of 4 rows, so they need the same values of x. Each loads every fourth block of 32 and the
// others get it by quad_broadcast. For several columns it is not the weights that take the time but the loads of x, which a GPU core
// serves at 64 bytes a cycle at most, to all its threads together, even from its own cache (github.com/philipturner/metal-benchmarks).
//
// The grid is (blocks of 8 rows, tiles of NC columns). On an M2 Max one column of a large BF16 or MXFP8 matrix runs at the speed at which
// the GPU reads the matrix, and tiles of 8 make 1.2 to 1.3 * 10^12 fma a second.
#pragma once
#ifndef __METAL_VERSION__
// The launchers' side: how many columns a tile has in a launch of n, `most` at most: as few tiles as that allows, and those as small as they can be.
inline int gemv_tile(int n, int most = 8) {
    const int tiles = n <= most ? 1 : (n + most - 1) / most;
    return n < 1 ? 1 : (n + tiles - 1) / tiles;
}
#else
#include "metal/ops/common.h"

// The row of a thread: a block has blockDim.x / 8 rows. A quad needs all its threads. So past the last row a thread returns only if none of
// its quad has a row (gemv_idle); else it makes the last row again and stores nothing.
inline int gemv_row() { return blockIdx.x * (blockDim.x / 8) + warpIdx * 4 + quadIdx; }
inline bool gemv_idle(int rows) { return gemv_row() - (int)quadIdx >= rows; }
inline int gemv_lane() { return laneIdx / 4 * 4; }  // the first of the thread's 4 lanes

// warp_sum of a row's 32 lanes: each of its 8 threads gives the sums of its 4 and gets the whole
inline float gemv_total(float4 v) {
    v += simd_shuffle_xor(v, 16);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    return (v.x + v.z) + (v.y + v.w);
}

// The sums of the thread's lanes: acc[c] += the row's products with column c, whose value of the thread's first lane is x[o[c]].
// W: the row's weights in the thread's lanes: load<U>(t) of the 32-value blocks t to t + U - 1, as they lie in memory, of which get(u) gives
// the values of block t + u, and one(t) the values of block t. shared: the threads of a quad have the same columns.
template <int NC, class W>
inline void gemv_lanes(W w, device const float *x, thread const int (&o)[NC], int k, bool shared, thread float4 (&acc)[NC]) {
    // The loads of U blocks go out together: with one after another a small matrix waits for them. (More take too many registers.)
    constexpr int U = NC > 4 ? 4 : W::kBlocks;
    device const float *mine = x + quadIdx * 32;
    int t = 0;
    for (; shared && t + U <= k / 32; t += U) {
        float4 xv[U / 4][NC];  // (the offsets are ints until the last addition: with one of 64 bits before it 8 columns take 1.5 times as long)
        EACH(U / 4, NC) xv[i][j] = *(device const packed_float4 *)(mine + (o[j] + (t + 4 * i) * 32));
        const auto b = w.template load<U>(t);
        UNROLL for (int u = 0; u < U; u++) {
            const float4 wv = b.get(u);
            UNROLL for (int c = 0; c < NC; c++) acc[c] = fma(quad_broadcast(xv[u / 4][c], u % 4), wv, acc[c]);
        }
    }
    for (; t < k / 32; t++) {
        const float4 wv = w.one(t);
        UNROLL for (int c = 0; c < NC; c++) acc[c] = fma(float4(*(device const packed_float4 *)(x + (o[c] + t * 32))), wv, acc[c]);
    }
}

// y[c][r] = the row r of W times x[c] for the columns c of a tile, xs values apart in x and ys in y. (Past the last of the n columns a
// tile makes that one again and stores nothing.)
template <int NC, class W>
inline void gemv(device float *y, size_t ys, W w, device const float *x, size_t xs, int r, int k, int n, bool round_out, bool shared = true) {
    const int c0 = blockIdx.y * NC;
    int o[NC];
    float4 acc[NC];
    UNROLL for (int c = 0; c < NC; c++) o[c] = min(c, n - 1 - c0) * (int)xs, acc[c] = 0.f;
    gemv_lanes<NC>(w, x + c0 * xs + gemv_lane(), o, k, shared, acc);
    UNROLL for (int c = 0; c < NC; c++) {
        const float a = gemv_total(acc[c]);
        if (gemv_lane() == 0 && r == gemv_row() && c0 + c < n) y[(c0 + c) * ys + r] = round_out ? bf16r(a) : a;
    }
}

// BF16 weights
template <int U>
struct Bf16Blocks {
    bfloat4 v[U];
    float4 get(int u) const { return float4(v[u]); }
};
struct Bf16Row {
    enum { kBlocks = 8 };
    device const packed_bfloat4 *w;
    template <int U>
    Bf16Blocks<U> load(int t) const {
        Bf16Blocks<U> b;
        UNROLL for (int u = 0; u < U; u++) b.v[u] = w[(t + u) * 8];
        return b;
    }
    float4 one(int t) const { return float4(bfloat4(w[t * 8])); }
};
inline Bf16Row bf16_row(device const bfloat *w, size_t r, int k) { return {(device const packed_bfloat4 *)(w + r * k + gemv_lane())}; }
#endif
