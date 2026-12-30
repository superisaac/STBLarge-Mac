// The router's softmax scores on Metal: k_route_softmax of ops/router_softmax.cu for 256 experts, in the order of torch's softmax on CUDA.
// router_softmax.mm launches it.
#include "metal/ops/common.h"

// Each row of 256 logits, by a warp: h = the softmax of bf16(s). Lane t has the values t + 32 i and adds their exponentials in this order,
// then warp_sum adds the lanes' sums. h may be s, or pinned host memory.
struct RouteSoftmaxArgs {
    device float *h;
    device const float *s;
    int rows;
};
kernel void route_softmax(constant RouteSoftmaxArgs &a [[buffer(0)]]) {
    const int row = blockIdx.x * (blockDim.x / 32) + warpIdx;
    if (row >= a.rows) return;
    const size_t at = (size_t)row * 256 + laneIdx;
    float v[8], m = -INFINITY, sum = 0.f;
    UNROLL for (int i = 0; i < 8; i++) v[i] = bf16r(a.s[at + 32 * i]), m = max(m, v[i]);
    m = warp_max(m);
    UNROLL for (int i = 0; i < 8; i++) v[i] = expf(v[i] - m), sum += v[i];
    sum = warp_sum(sum);
    UNROLL for (int i = 0; i < 8; i++) a.h[at + 32 * i] = v[i] / sum;
}
