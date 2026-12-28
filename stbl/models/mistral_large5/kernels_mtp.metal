// NemoChonk-Nano's RMSNorm modules on Metal: the kernel of kernels_mtp.cu, with its arithmetic and its order of additions.
// kernels_mtp.mm launches it. That arithmetic follows Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca,
// Copyright contributors to the vLLM project, Apache License 2.0; csrc/layernorm_kernels.cu), as kernels_mtp.cu says.
#include "metal/ops/row.h"

// block j: row j (metal/ops/row.h). s = a (+ b) (+ c), each sum rounded to BF16 when rin (a alone: bf16(a)); res (if given) = s; out = the
// norm of s.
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
// TAKE: kTake, or 4 for rows of up to 4 values a thread, which would otherwise wait for loads that give nothing
template <int TAKE, bool WIDE>
kernel void ml5_rmsn(constant RmsnArgs &a [[buffer(0)]]) {
    threadgroup float sh[32];
    const size_t j = blockIdx.x;
    device float *o = a.out + j * a.ldo;
    float ss = 0.f, x[TAKE], w[TAKE];
    int d = threadIdx_x();
    do {
        float b[TAKE], c[TAKE];
        row_load(x, a.a + j * a.lda, d, a.D), row_load(w, a.w, d, a.D);
        if (a.b) row_load(b, a.b + j * a.D, d, a.D);
        if (a.c) row_load(c, a.c + j * a.D, d, a.D);
        UNROLL for (int i = 0; i < TAKE; i++) {
            float v = x[i];
            if (a.rin) v = bf16r(v);
            if (a.b) {
                v += b[i];
                if (a.rin) v = bf16r(v);
            }
            if (a.c) {
                v += c[i];
                if (a.rin) v = bf16r(v);
            }
            x[i] = row_has(d, i, a.D) ? v : 0.f;
            ss = fma(x[i], x[i], ss);
        }
        if (WIDE) row_store(o, d, a.D, x);
        d += TAKE * blockDim.x;
    } while (WIDE && d < a.D);
    const float r = rsqrtf(block_sum(ss, sh) / (float)a.D + a.eps);
    d = threadIdx_x();
    do {
        if (WIDE) row_load(x, o, d, a.D), row_load(w, a.w, d, a.D);
        if (a.res) row_store(a.res + j * a.D, d, a.D, x);
        UNROLL for (int i = 0; i < TAKE; i++) x[i] = bf16r(x[i] * r * w[i]);
        row_store(o, d, a.D, x);
        d += TAKE * blockDim.x;
    } while (WIDE && d < a.D);
}
template [[host_name("ml5_rmsn_narrow")]] kernel void ml5_rmsn<4, false>(constant RmsnArgs &a [[buffer(0)]]);
template [[host_name("ml5_rmsn")]] kernel void ml5_rmsn<kTake, false>(constant RmsnArgs &a [[buffer(0)]]);
template [[host_name("ml5_rmsn_wide")]] kernel void ml5_rmsn<kTake, true>(constant RmsnArgs &a [[buffer(0)]]);
