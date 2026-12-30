// The routed experts' SwiGLU in BF16 on Metal: k_swiglu2_bf16 of ops/swiglu_bf16.cu. swiglu_bf16.mm launches it.
#include "metal/ops/common.h"

// Pair blockIdx.y: gu [2 inter] (the gate, then up) -> mid [inter] = bf16(bf16(silu(gate)) up). limit > 0: the gate is at most limit, and up
// within +-limit.
struct Swiglu2Args {
    device float *mid;
    device const float *gu;
    int inter;
    float limit;
};
kernel void swiglu2_bf16(constant Swiglu2Args &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= a.inter) return;
    device const float *row = a.gu + (size_t)blockIdx.y * 2 * a.inter;
    float g = row[i], u = row[a.inter + i];
    if (a.limit > 0.f) g = min(g, a.limit), u = clamp(u, -a.limit, a.limit);
    a.mid[(size_t)blockIdx.y * a.inter + i] = bf16r(bf16r(g / (1.f + expf(-g))) * u);
}
