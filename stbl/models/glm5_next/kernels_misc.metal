// The FP8 MLPs' SwiGLU with the quantization of its output on Metal: k_swiglu_q of kernels_misc.cu. kernels_misc.mm launches it.
#include "metal/ops/common.h"

// Row blockIdx.y of `inter` values: bf16(bf16(silu(min(g, lim))) clamp(u, +-lim)), of which mid gets the codes and behind them a scale for each 128. A
// warp takes a block of 128.
struct SwigluQArgs {
    device uchar *mid;
    device const float *g, *u;
    size_t ld;
    int inter;
    float lim;
};
kernel void glm_swiglu_q(constant SwigluQArgs &a [[buffer(0)]]) {
    const int b = blockIdx.x * (blockDim.x / 32) + warpIdx;
    if (b >= a.inter / 128) return;
    const size_t row = blockIdx.y * a.ld, at = row + b * 128 + laneIdx * 4;
    const float4 g = min(float4(*(device const packed_float4 *)(a.g + at)), a.lim), u = clamp(float4(*(device const packed_float4 *)(a.u + at)), -a.lim, a.lim);
    float4 y;
    UNROLL for (int i = 0; i < 4; i++) y[i] = bf16r(bf16r(g[i] / (1.f + expf(-g[i]))) * u[i]);
    float s;
    const uint c = fp8_act_codes(y, s);
    device uchar *out = a.mid + row * 4;
    ((device uint *)(out + b * 128))[laneIdx] = c;
    if (laneIdx == 0) ((device float *)(out + a.inter))[b] = s;
}
