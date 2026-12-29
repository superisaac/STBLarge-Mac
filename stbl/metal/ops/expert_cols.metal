// Products with MXFP4 matrices in the checkpoints' layout on Metal: what stbl_gemv_mxfp4_cols_split of ops/expert_cols.cu computes, in the
// order of its additions. expert_cols.mm launches it.
#include "metal/ops/common.h"

// The products of 32 weights, from the code words u (times 2^14), with x: 16 of them behind the 16 before them with an fma each, then the
// pairs 8, 4, 2 and 1 apart. (The product of a weight and an x of at most 22 significant bits is exact, so the first step rounds once, as
// a sum of two products does.)
inline float mxfp4_tree(uint4 u, device const packed_float4 *x) {
    float4 p[4];
    for (int i = 0; i < 2; i++) {
        half2 a[4], b[4];
        fp4x8(u[i], a), fp4x8(u[i + 2], b);
        p[2 * i] = fma(float4(x[2 * i + 4]), float4(b[0].x, b[1].x, b[2].x, b[3].x), x[2 * i] * float4(a[0].x, a[1].x, a[2].x, a[3].x));
        p[2 * i + 1] = fma(float4(x[2 * i + 5]), float4(b[0].y, b[1].y, b[2].y, b[3].y), x[2 * i + 1] * float4(a[0].y, a[1].y, a[2].y, a[3].y));
    }
    const float4 h = (p[0] + p[2]) + (p[1] + p[3]);
    return (h.x + h.z) + (h.y + h.w);
}

// y[c] [rows] = bf16(w x[c]): codes w [rows][k / 2], a byte's low bits the first of its two values, and scales s [rows][k / 32]. A thread takes a
// row, so that all the threads of a warp read the same place of x, and adds the sums of its blocks of 32 in their order. It loads the codes of
// 4 blocks at a time: with them one after another an M2 Max reads a row a third slower.
struct Mxfp4Cols {
    device const uchar *w, *s;
    device const float *x[4];
    device float *y[4];
};
struct GemvMxfp4Args {
    Mxfp4Cols m;
    int rows, k;
};
template <int NC>
kernel void gemv_mxfp4(constant GemvMxfp4Args &a [[buffer(0)]]) {
    const int r = blockIdx.x * blockDim.x + threadIdx_x(), nb = a.k / 32;
    if (r >= a.rows) return;
    device const packed_uint4 *w = (device const packed_uint4 *)(a.m.w + (size_t)r * (a.k / 2));
    device const uchar *s = a.m.s + (size_t)r * nb;
    float acc[NC];
    for (int c = 0; c < NC; c++) acc[c] = 0.f;
    int b = 0;
    for (; b + 4 <= nb; b += 4) {
        uint4 u[4];
        for (int i = 0; i < 4; i++) u[i] = w[b + i];
        const float4 scale = as_type<float4>((uint4(uchar4(*(device const packed_uchar4 *)(s + b)))) << 23) * 0x1p14f;
        for (int i = 0; i < 4; i++)
            for (int c = 0; c < NC; c++) acc[c] += mxfp4_tree(u[i], (device const packed_float4 *)a.m.x[c] + (b + i) * 8) * scale[i];
    }
    for (; b < nb; b++)
        for (int c = 0; c < NC; c++) acc[c] += mxfp4_tree(w[b], (device const packed_float4 *)a.m.x[c] + b * 8) * (e8m0(s[b]) * 0x1p14f);
    for (int c = 0; c < NC; c++) a.m.y[c][r] = bf16r(acc[c]);
}
#define MX4(c) template [[host_name("gemv_mxfp4_" #c)]] kernel void gemv_mxfp4<c>(constant GemvMxfp4Args &a [[buffer(0)]]);
MX4(1) MX4(2) MX4(3) MX4(4)
