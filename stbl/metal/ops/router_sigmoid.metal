// The router's sigmoid scores on Metal: the kernels of ops/router_sigmoid.cu. router_sigmoid.mm launches them.
#include "metal/ops/common.h"

inline float sigmoid_f32(float x) { return 1.f / (1.f + expf(-x)); }  // torch's sigmoid

// h may be s, or pinned host memory
struct SigmoidArgs {
    device float *h;
    device const float *s;
    int n;
};
kernel void sigmoid_to(constant SigmoidArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i < a.n) a.h[i] = sigmoid_f32(a.s[i]);
}
