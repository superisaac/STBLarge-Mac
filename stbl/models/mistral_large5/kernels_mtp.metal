// NemoChonk-Nano's RMSNorm modules on Metal: the kernel of kernels_mtp.cu, with its arithmetic and its order of additions.
// kernels_mtp.mm launches it. That arithmetic follows Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca,
// Copyright contributors to the vLLM project, Apache License 2.0; csrc/layernorm_kernels.cu), as kernels_mtp.cu says.
#include "metal/ops/common.h"

// block j: row j. s = a (+ b) (+ c), each sum rounded to BF16 when rin (a alone: bf16(a)); res (if given) = s; out = the norm of s.
// D at most 256 * kPer.
constexpr constant int kPer = 16;
struct RmsnArgs {
    device float *out;
    int ldo;
    device float *res;
    device const float *a;
    int lda;
    device const float *b, *c, *w;
    float eps;
    int D, rin;
};
kernel void ml5_rmsn(constant RmsnArgs &a [[buffer(0)]]) {
    threadgroup float sh[32];
    const int j = blockIdx.x;
    float v[kPer];
    float ss = 0.f;
    int q = 0;
    for (int d = threadIdx_x(); d < a.D; d += blockDim.x, q++) {
        float x = a.a[(size_t)j * a.lda + d];
        if (a.rin) x = bf16r(x);
        if (a.b) {
            x += a.b[(size_t)j * a.D + d];
            if (a.rin) x = bf16r(x);
        }
        if (a.c) {
            x += a.c[(size_t)j * a.D + d];
            if (a.rin) x = bf16r(x);
        }
        v[q] = x;
        ss = fma(x, x, ss);
    }
    const float r = rsqrtf(block_sum(ss, sh) / (float)a.D + a.eps);
    q = 0;
    for (int d = threadIdx_x(); d < a.D; d += blockDim.x, q++) {
        if (a.res) a.res[(size_t)j * a.D + d] = v[q];
        a.out[(size_t)j * a.ldo + d] = bf16r(v[q] * r * a.w[d]);
    }
}
