// The MXFP6 copy of an output head (ops/gemv_mx6.cu), which finds the rows that can be the greatest; their logits are then computed from
// the BF16 rows. Codes in E2M3 (a sign, 2 bits of exponent, 3 of mantissa: magnitudes from 0 to 7.5), and for each 32 values of a row a
// scale, the exponent of a power of two.
//
// The codes and scales are CUDA's. Their places in the copy are not, nor is the order in which the products are added: this one is the
// BF16 head's (gemv.h), so that a row has 8 threads which read x side by side. On an M2 Max 4 columns take 3.9 ms so and 6.5 ms in CUDA's
// order, for 262,144 rows of 3072 values. Only the kernels that include this file know the places.
//
// A copy of `all` rows of k values, k a multiple of 128, has three planes: lo [all][k / 2] bytes, the low 4 bits of each code; hi
// [all][k / 4], its sign and the high bit of its exponent; the scales [all][k / 32]. Value 128 t + 32 u + 4 j + e of a row (u < 4, j < 8,
// e < 4) has the low bits in word u / 2 of the pair of words 8 t + j of lo, from bit 8 (u % 2) + 4 (e / 2) + 16 (e % 2) on, and the high
// bit of the exponent in word 8 t + j of hi at bit u + 8 (e / 2) + 16 (e % 2), with the sign 4 bits above it. So thread j loads 3 words
// for its 16 values in 4 blocks of 32, and two values become halves by two shifts: with the sign at bit 15 and the rest from bit 11 down, the
// half is 2^-14 times the value of the code, also for the subnormal ones.
#pragma once
#include "metal/ops/gemv.h"

struct Mx6Row {  // of one thread j
    device const packed_uint2 *lo;
    device const uint *hi;
    device const packed_uchar4 *scale;
};
inline Mx6Row mx6_row(device const uchar *q6, int all, int k, size_t r, int j) {
    const size_t rk = (size_t)all * k;
    return {(device const packed_uint2 *)(q6 + r * (k / 2)) + j, (device const uint *)(q6 + rk / 2 + r * (k / 4)) + j,
            (device const packed_uchar4 *)(q6 + rk / 2 + rk / 4 + r * (k / 32))};
}

struct Mx6Codes {
    uint2 lo;
    uint hi;
    float4 scale;  // times 2^14
};
inline Mx6Codes mx6_codes(Mx6Row w, int t) { return {w.lo[t * 8], w.hi[t * 8], as_type<float4>((uint4(uchar4(w.scale[t])) + 14) << 23)}; }
// The thread's 4 values of block u
inline float4 mx6_values(Mx6Codes c, int u) {
    constexpr uint kLow = 0x07800780u, kHigh = 0x88008800u;
    const uint w = c.lo[u / 2], a = u % 2 ? w >> 1 : w << 7, b = u % 2 ? w >> 5 : w << 3;
    const half2 p = as_type<half2>((a & kLow) | (c.hi << (11 - u) & kHigh)), q = as_type<half2>((b & kLow) | (c.hi << (3 - u) & kHigh));
    return float4(half4(p, q)) * c.scale[u];
}
// Value i of row r
inline float mx6_value(device const uchar *q6, int all, int k, size_t r, int i) {
    return mx6_values(mx6_codes(mx6_row(q6, all, k, r, i / 4 % 8), i / 128), i / 32 % 4)[i % 4];
}

// gemv.h's gemv() with these weights
template <int NC>
inline void gemv_lanes(Mx6Row w, thread device const packed_float4 *const *x, int k, thread float4 *acc) {
    for (int t = 0; t < k / 128; t++) {
        const Mx6Codes codes = mx6_codes(w, t);
        for (int u = 0; u < 4; u++) {
            const float4 wv = mx6_values(codes, u);
            for (int c = 0; c < NC; c++) acc[c] = fma(float4(x[c][(t * 4 + u) * 8]), wv, acc[c]);
        }
    }
}

// For a row whose copy differs by d from it, of the sums of squares of d, of the row a and of the copy b, each thread with its 4 lanes':
// |d| + gamma (|a| + |b|), or a little more, gamma = n u / (1 - n u), u = 2^-24, n the roundings that a product goes through at most. CUDA
// computes this in double and rounds up. Here a sum of squares is at most n u of itself too small, and less than 2^-110 from what the GPU
// takes as 0; the last line gives back more than that and the few roundings after it.
inline float row_bound(float4 d, float4 a, float4 b, int n) {
    const float nu = n * 0x1p-24f, gamma = nu / (1.f - nu);
    const float v = sqrt(gemv_total(d)) + gamma * (sqrt(gemv_total(a)) + sqrt(gemv_total(b)));
    return v * (1.f + (n + 16) * 0x1p-23f) + 1e-16f;
}
