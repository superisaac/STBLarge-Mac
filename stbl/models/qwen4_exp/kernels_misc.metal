// The draft head's norms, and the shared expert's activation and gate, on Metal: three kernels of kernels_misc.cu by their names, in the forms
// that follow Transformers (kHf there). kernels_misc.mm launches them.
#include "models/qwen4_exp/kq_dense_dev.h"

// out = bf16(x r (1 + w)) for a row of dim values, r = 1 / rms of them all. Block (row), 256 threads, each with the columns thread + 256 i.
struct Rms1pArgs {
    device float *out;
    device const float *x;
    device const ushort *w;
    int dim;
};
kernel void kq_rms1p(constant Rms1pArgs &a [[buffer(0)]]) {
    threadgroup float sh[8];
    const size_t row = (size_t)blockIdx.x * a.dim;
    device const float *x = a.x + row;
    float ss = 0.f;
    for (int c = threadIdx_x(); c < a.dim; c += 256) ss += x[c] * x[c];
    const float r = rsqrtf(bfly_block_sum<8>(ss, sh) * (1.f / a.dim) + 1e-6f);
    for (int c = threadIdx_x(); c < a.dim; c += 256) a.out[row + c] = bf16r(x[c] * r * (1.f + bfw(a.w[c])));
}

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
