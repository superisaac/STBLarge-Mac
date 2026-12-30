// The shared expert's activation and gate on Metal: two kernels of kernels_misc.cu by their names, in the forms that follow Transformers
// (kHf there). kernels_misc.mm launches them.
#include "models/qwen4_exp/kq_dense_dev.h"

// mid = bf16(bf16(silu(g)) u)
struct SharedActArgs {
    device float *mid;
    device const float *g, *u;
    int cnt;
};
kernel void kq_shared_act(constant SharedActArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * 256 + threadIdx_x();
    if (i >= a.cnt) return;
    a.mid[i] = bf16r(bf16r(silu_torch(a.g[i])) * a.u[i]);
}

// out = bf16(bf16(sigmoid(sg)) sh), one gate for each position. Block (256 columns, position); out may be sh.
struct SharedGateArgs {
    device float *out;
    device const float *sh, *sg;
};
kernel void kq_shared_gate(constant SharedGateArgs &a [[buffer(0)]]) {
    const size_t i = (size_t)blockIdx.y * kDim + blockIdx.x * 256 + threadIdx_x();
    a.out[i] = bf16r(bf16r(sig_torch(a.sg[blockIdx.y])) * a.sh[i]);
}
