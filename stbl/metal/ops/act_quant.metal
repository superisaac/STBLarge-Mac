// The FP8 activation quantization on Metal: k_act_quant_fp8 of ops/act_quant.cu. act_quant.mm launches it.
#include "metal/ops/common.h"

// A warp per block of 32 values: scale = 2^ceil(log2(max(amax, 1e-4) / 448)), a value -> e4m3(x / scale) * scale. src may be x.
struct ActQuantFp8Args {
    device float *x;
    device const float *src;
    int n_blocks;
};
kernel void act_quant_fp8(constant ActQuantFp8Args &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= a.n_blocks * 32) return;
    const float v = a.src[i], s = pow2_ceil(max(warp_max(fabs(v)), 1e-4f) * (1.f / 448.f));
    a.x[i] = bf16r(e4m3_round(clamp(v / s, -448.f, 448.f)) * s);
}
