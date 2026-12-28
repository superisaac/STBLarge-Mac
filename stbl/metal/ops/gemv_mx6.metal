// The MXFP6 copy of an output head on Metal: the kernels of ops/gemv_mx6.cu. gemv_mx6.mm launches them.
#include "metal/ops/gemv_mx6.h"

// The copy of the BF16 rows w: for each 32 values the scale 2^ceil(log2(amax / 7.5)), from 2^-126 to 2^113, and the values over it rounded
// to nearest even. A warp takes 128 values: lane 8 u + j the values 4 j to 4 j + 3 of block u.
struct QuantMx6Args {
    device uchar *q6;
    device const bfloat *w;
    int rows, k;
};
kernel void quant_mx6(constant QuantMx6Args &a [[buffer(0)]]) {
    const size_t b = (size_t)blockIdx.x * (blockDim.x / 32) + warpIdx, n = (size_t)a.rows * a.k;
    if (b >= n / 128) return;
    const uint u = laneIdx / 8, j = laneIdx % 8;
    const float4 v = float4(bfloat4(((device const packed_bfloat4 *)(a.w + b * 128))[laneIdx])), size = fabs(v);
    float most = max(max(size.x, size.y), max(size.z, size.w));
    for (ushort o = 4; o > 0; o /= 2) most = max(most, simd_shuffle_xor(most, o));
    const float scale = min(pow2_ceil(max(most, 7.5f * 0x1p-126f) / 7.5f), 0x1p113f);
    uint lo = 0, hi = 0;
    for (uint e = 0; e < 4; e++) {
        const float m = min(size[e] / scale, 7.5f);  // the magnitudes: 0 to 2 by 1/8, to 4 by 1/4, to 7.5 by 1/2
        const uint code = m < 2.f ? (uint)rint(m * 8.f) : m < 4.f ? (uint)rint(m * 4.f) + 8 : (uint)rint(m * 2.f) + 16;
        lo |= (code & 15) << (8 * (u % 2) + 4 * (e / 2) + 16 * (e % 2));
        hi |= (code >> 4 | uint(v[e] < 0.f && code) << 4) << (u + 8 * (e / 2) + 16 * (e % 2));
    }
    lo |= simd_shuffle_xor(lo, 8);
    hi |= simd_shuffle_xor(hi, 8);
    hi |= simd_shuffle_xor(hi, 16);
    if (u % 2 == 0) ((device uint *)a.q6)[b * 16 + j * 2 + u / 2] = lo;
    if (u == 0) ((device uint *)(a.q6 + n / 2))[b * 8 + j] = hi;
    if (j == 0) a.q6[n / 2 + n / 4 + b * 4 + u] = uchar(as_type<uint>(scale) >> 23);
}

// cb[r] >= |y - z| / |x| for the row's product y with the BF16 row and z with the copy, each product through at most k / 32 + 5 roundings:
// |w . x - q . x| <= |w - q| |x|, and a computed product is within gamma |w| |x| of the exact one.
struct HeadBoundMx6Args {
    device float *cb;
    device const bfloat *w;
    device const uchar *q6;
    int rows, k;
};
kernel void head_bound_mx6(constant HeadBoundMx6Args &a [[buffer(0)]]) {
    const int r = gemv_row();
    if (r >= a.rows) return;
    const Bf16Row w = bf16_row(a.w, r, a.k);
    const Mx6Row q = mx6_row(a.q6, a.rows, a.k, r, laneIdx / 4);
    float4 d2 = 0.f, w2 = 0.f, q2 = 0.f;
    for (int t = 0; t < a.k / 32; t += 4) {
        const Bf16Blocks<4> wb = w.load<4>(t);
        const Mx6Blocks qb = q.load<4>(t);
        UNROLL for (int u = 0; u < 4; u++) {
            const float4 x = wb.get(u), y = qb.get(u), d = x - y;
            d2 = fma(d, d, d2), w2 = fma(x, x, w2), q2 = fma(y, y, q2);
        }
    }
    const float v = row_bound(d2, w2, q2, a.k / 32 + 5);
    if (gemv_lane() == 0) a.cb[r] = v;
}

// y [n][rows] = the first `rows` rows of a copy of `all` rows times x [n][k] (stride xs)
struct GemvMx6Args {
    device float *y;
    device const uchar *q6;
    device const float *x;
    ulong xs;
    int rows, all, k, n;
};
template <int NC>
kernel void gemv_mx6(constant GemvMx6Args &a [[buffer(0)]]) {
    if (gemv_idle(a.rows)) return;
    const int r = min(gemv_row(), a.rows - 1);
    gemv<NC>(a.y, a.rows, mx6_row(a.q6, a.all, a.k, r, laneIdx / 4), a.x, a.xs, r, a.k, a.n, false);
}
#define MX6(c) template [[host_name("gemv_mx6_" #c)]] kernel void gemv_mx6<c>(constant GemvMx6Args &a [[buffer(0)]]);
MX6(1) MX6(2) MX6(3) MX6(4) MX6(5)
