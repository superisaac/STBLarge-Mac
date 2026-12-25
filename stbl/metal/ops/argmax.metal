// The argmax of a row and a bias on Metal: the kernels of ops/argmax.cu. argmax.mm launches them. Each block reduces a strided share of the
// n values, and one block the results of all.
#include "metal/ops/argmax.h"

struct ArgmaxAddArgs {
    device const float *row, *bias;
    int n;
    device float *pv;
    device int *pi;
    device float *pv2;  // the second-greatest values, or null
};
kernel void argmax_add(constant ArgmaxAddArgs &a [[buffer(0)]]) {
    threadgroup Top sh[8];
    Top t = top_none();
    for (int e = blockIdx.x * blockDim.x + threadIdx_x(); e < a.n; e += gridDim.x * blockDim.x) t = top_merge(t, {a.row[e] + a.bias[e], e, -INFINITY});
    t = block_top(t, sh);
    if (threadIdx_x() != 0) return;
    a.pv[blockIdx.x] = t.v, a.pi[blockIdx.x] = t.i;
    if (a.pv2) a.pv2[blockIdx.x] = t.second;
}

struct ArgmaxFinalArgs {
    device const float *pv;
    device const int *pi;
    device const float *pv2;
    int nb;
    device int *out;
    device float *vals;  // [2] the two values, or null
};
kernel void argmax_final(constant ArgmaxFinalArgs &a [[buffer(0)]]) {
    threadgroup Top sh[8];
    Top t = top_none();
    for (int b = threadIdx_x(); b < a.nb; b += blockDim.x) t = top_merge(t, {a.pv[b], a.pi[b], a.pv2 ? a.pv2[b] : -INFINITY});
    t = block_top(t, sh);
    if (threadIdx_x() != 0) return;
    *a.out = t.i;
    if (a.vals) a.vals[0] = t.v, a.vals[1] = t.second;
}
