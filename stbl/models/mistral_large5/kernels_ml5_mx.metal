// NemoChonk-Nano's MXFP8 trunk weights on Metal: the kernels of kernels_ml5_mx.cu, each by the name of its entry point, with its
// arithmetic and its order of additions. kernels_ml5_mx.mm launches them.
#include "metal/ops/common.h"

// The codes and exponents of served values v ([rows][k], BF16) of scales qs ([rows][k / 32] fp32 powers of two); bad counts the
// values that code x 2^e does not give back bit for bit.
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
    if (as_type<uint>(e4m3_value(q) * e8m0(e)) != as_type<uint>(x)) atomic_fetch_add_explicit(a.bad, 1u, memory_order_relaxed);
}
