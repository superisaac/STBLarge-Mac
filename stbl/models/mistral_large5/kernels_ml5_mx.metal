// NemoChonk-Nano's MXFP8 trunk weights on Metal: the kernels of kernels_ml5_mx.cu, each by the name of its entry point, with its
// arithmetic and its order of additions. kernels_ml5_mx.mm launches them.
#include "metal/ops/gemv.h"

// The codes and exponents of served values v ([rows][k], BF16) of scales qs ([rows][k / 32] fp32 powers of two); bad counts the
// values that code x 2^e, as the products compute it, does not give back bit for bit.
struct MxPackArgs {
    device uchar *codes, *exps;
    device const ushort *v;
    device const float *qs;
    int rows, k;
    device atomic_uint *bad;
};
kernel void ml5_mx_pack(constant MxPackArgs &a [[buffer(0)]]) {
    const ulong i = (ulong)blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= (ulong)a.rows * a.k) return;
    const ulong r = i / a.k, c = i % a.k;
    const float s = a.qs[r * (a.k / 32) + c / 32];
    const uchar e = uchar(as_type<uint>(s) >> 23);
    const float x = float(as_type<bfloat>(a.v[i]));
    const uint q = e4m3_code(e4m3_round(clamp(x / s, -448.f, 448.f)));
    a.codes[i] = uchar(q);
    if (c % 32 == 0) a.exps[r * (a.k / 32) + c / 32] = e;
    if (as_type<uint>(mxfp8x4(q, e).x) != as_type<uint>(x)) atomic_fetch_add_explicit(a.bad, 1u, memory_order_relaxed);
}

// The products (metal/ops/gemv.h): each weight becomes its exact fp32 value, code x 2^e, before the fma.
struct Mx8Blocks {
    uint v[4];
    uchar4 e;
    float4 get(int u) const { return mxfp8x4(v[u], e[u]); }
};
struct Mx8Row {
    enum { kBlocks = 4 };
    device const packed_uchar4 *w;
    device const uchar *exps;
    template <int U>
    Mx8Blocks load(int t) const {
        static_assert(U == 4, "one load for the exponents of 4 blocks");
        Mx8Blocks b;
        UNROLL for (int u = 0; u < 4; u++) b.v[u] = as_type<uint>(uchar4(w[(t + u) * 8]));
        b.e = *(device const packed_uchar4 *)(exps + t);
        return b;
    }
    float4 one(int t) const { return mxfp8x4(as_type<uint>(uchar4(w[t * 8])), exps[t]); }
};
struct MxGemvArgs {
    device float *y;
    device const uchar *w, *exps;
    device const float *x;
    int ldx, ldy, rows, k, n;
};
template <int NC>
kernel void ml5_mx_gemv(constant MxGemvArgs &a [[buffer(0)]]) {
    if (gemv_idle(a.rows)) return;
    const int r = min(gemv_row(), a.rows - 1);
    const Mx8Row w{(device const packed_uchar4 *)(a.w + (size_t)r * a.k + gemv_lane()), a.exps + (size_t)r * (a.k / 32)};
    gemv<NC>(a.y, a.ldy, w, a.x, a.ldx, r, a.k, a.n, true);
}
#define MXV(c) template [[host_name("ml5_mx_gemv_" #c)]] kernel void ml5_mx_gemv<c>(constant MxGemvArgs &a [[buffer(0)]]);
MXV(1) MXV(2) MXV(3) MXV(4) MXV(5) MXV(6) MXV(7) MXV(8)

// The same products, strided (a warp a row, lane l the values i = l, l + 32, ..); n <= 8 columns.
struct MxGemvSArgs {
    device float *y;
    device const uchar *w, *exps;
    device const float *x;
    int rows, k, n;
};
kernel void ml5_mx_gemv_strided(constant MxGemvSArgs &a [[buffer(0)]]) {
    const int r = blockIdx.x * 8 + warpIdx;
    if (r >= a.rows) return;
    device const uchar *wr = a.w + (size_t)r * a.k, *er = a.exps + (size_t)r * (a.k / 32);
    float acc[8] = {};
    for (int i = laneIdx; i < a.k; i += 32) {
        const float wv = e4m3_value(wr[i]) * e8m0(er[i / 32]);
        for (int c = 0; c < a.n; c++) acc[c] = fma(a.x[(size_t)c * a.k + i], wv, acc[c]);
    }
    for (int c = 0; c < a.n; c++) {
        const float v = warp_sum(acc[c]);
        if (laneIdx == 0) a.y[(size_t)c * a.rows + r] = bf16r(v);
    }
}
