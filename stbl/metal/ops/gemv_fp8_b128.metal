// The FP8 products with a scale for each block of 128 x 128 on Metal: k_qa128 and k_fp8b_cols of ops/gemv_fp8_b128.cu, whose order of additions
// (dot 0 there) this is. gemv_fp8_b128.mm launches them.
#include "metal/ops/gemv.h"

// Column blockIdx.y of k values -> its codes, then its k / 128 scales. A warp takes a block of 128 values.
struct ActQuantB128Args {
    device uchar *dst;
    size_t ds;
    device const float *x;
    size_t xs;
    int k;
};
kernel void act_quant_b128(constant ActQuantB128Args &a [[buffer(0)]]) {
    const int b = blockIdx.x * (blockDim.x / 32) + warpIdx;
    if (b >= a.k / 128) return;
    device uchar *col = a.dst + blockIdx.y * a.ds * 4;
    float s;
    const uint c = fp8_act_codes(*(device const packed_float4 *)(a.x + blockIdx.y * a.xs + b * 128 + laneIdx * 4), s);
    ((device uint *)(col + b * 128))[laneIdx] = c;
    if (laneIdx == 0) ((device float *)(col + a.k))[b] = s;
}

// The values of a word's codes times 2^-8
inline half4 e4m3x4(uint v) {
    const half2 a = as_type<half2>(((v & 0x00ff00ffu) + (v & 0x00800080u)) << 7), b = as_type<half2>((v & 0x7f007f00u) >> 1 | (v & 0x80008000u));
    return half4(a.x, b.x, a.y, b.y);
}
// The products of 16 codes with 16 others, times 2^-16, added as dot16 adds them: those 8 apart first, then 4, 2 and 1. (A product is exact, so the fma
// rounds once, as the sum of two products does.)
inline float fp8_dot16(uint4 w, uint4 x) {
    const float4 lo = fma(float4(e4m3x4(w.z)), float4(e4m3x4(x.z)), float4(e4m3x4(w.x)) * float4(e4m3x4(x.x)));
    const float4 hi = fma(float4(e4m3x4(w.w)), float4(e4m3x4(x.w)), float4(e4m3x4(w.y)) * float4(e4m3x4(x.y)));
    const float4 h = lo + hi;
    return (h.x + h.z) + (h.y + h.w);
}

// The matrices of a launch, each with NC columns: matrix e takes the k codes at x[4 e + c], behind which are their scales, to the `rows` at y[4 e + c].
// Its own scales are behind its codes, a row of them for 128 rows. Block (8 rows, matrix), 8 threads a row. (NC is at most 4. With 8 a launch took 3.7 times
// as long as with 4 on an M2 Max; the registers seem to be full.)
struct Fp8Cols {
    device const uchar *w[16];
    device const uchar *x[64];
    device float *y[64];
};
struct Fp8ColsArgs {
    Fp8Cols m;
    int rows, k, round_out;
};
template <int NC>
kernel void gemv_fp8b_cols(constant Fp8ColsArgs &a [[buffer(0)]]) {
    if (gemv_idle(a.rows)) return;
    const int e = blockIdx.y, r = min(gemv_row(), a.rows - 1), n = a.k / 128, piece = laneIdx / 4;
    device const packed_uint4 *w = (device const packed_uint4 *)(a.m.w[e] + (size_t)r * a.k) + piece;
    device const packed_float4 *ws = (device const packed_float4 *)(a.m.w[e] + (size_t)a.rows * a.k + r / 128 * n * 4);
    device const uchar *x = a.m.x[4 * e];
    int o[NC];
    float acc[NC];
    UNROLL for (int c = 0; c < NC; c++) o[c] = (int)(a.m.x[4 * e + c] - x), acc[c] = 0.f;
    for (int b = 0; b < n; b += 4) {
        uint4 xv[NC], wv[4];
        float4 xs[NC];
        UNROLL for (int c = 0; c < NC; c++) xv[c] = *(device const packed_uint4 *)(x + (o[c] + (b + (int)quadIdx) * 128 + piece * 16));
        UNROLL for (int c = 0; c < NC; c++) xs[c] = *(device const packed_float4 *)(x + (o[c] + a.k + b * 4));
        UNROLL for (int i = 0; i < 4; i++) wv[i] = w[(b + i) * 8];
        const float4 s = ws[b / 4];
        UNROLL for (int i = 0; i < 4; i++)
            UNROLL for (int c = 0; c < NC; c++) {
                float d = fp8_dot16(wv[i], quad_broadcast(xv[c], i));
                d += simd_shuffle_xor(d, 4);
                d += simd_shuffle_xor(d, 8);
                d += simd_shuffle_xor(d, 16);
                acc[c] = fma(d * 0x1p16f * xs[c][i], s[i], acc[c]);
            }
    }
    UNROLL for (int c = 0; c < NC; c++)
        if (piece == 0 && r == gemv_row()) a.m.y[4 * e + c][r] = a.round_out ? bf16r(acc[c]) : acc[c];
}
#define COLS(c) template [[host_name("gemv_fp8b_cols_" #c)]] kernel void gemv_fp8b_cols<c>(constant Fp8ColsArgs &a [[buffer(0)]]);
COLS(1) COLS(2) COLS(3) COLS(4)
