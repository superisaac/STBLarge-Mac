// Qwen4-35B-A3B's Gated Residual on Metal: 4 streams of 2048 values around every attention and MoE block, and the final mixer. These are the
// kernels of kernels_hc.cu by their names, in the forms that follow Transformers (kHf and kWbHfTwo there), with their roundings and their
// order of additions; metal/ops/common.h says what differs between the two. kernels_hc.mm launches them.
#include "models/qwen4_exp/kq_dense_dev.h"

// 1 / rms from the sum of a stream's squares: torch's mean, which is the sum times fp32(1 / 2048), then + eps and rsqrt
inline float inv_rms(float ss) { return rsqrtf(ss * (1.f / kDim) + 1e-6f); }

// N = bf16(x r (1 + w)) of each stream. Block (stream, position), 256 threads, each with the columns thread + 256 i.
struct HcNormArgs {
    device float *N;
    device const float *X;
    device const ushort *w;
};
kernel void kq_hc_norm(constant HcNormArgs &a [[buffer(0)]]) {
    threadgroup float sh[8];
    const int s = blockIdx.x, t = threadIdx_x();
    const size_t row = ((size_t)blockIdx.y * kHc + s) * kDim + t;
    float v[kDim / 256], w[kDim / 256], ss = 0.f;
    UNROLL for (int i = 0; i < kDim / 256; i++) v[i] = a.X[row + 256 * i], w[i] = bfw(a.w[s * kDim + t + 256 * i]);
    UNROLL for (int i = 0; i < kDim / 256; i++) ss += v[i] * v[i];
    const float r = inv_rms(bfly_block_sum<8>(ss, sh));
    UNROLL for (int i = 0; i < kDim / 256; i++) a.N[row + 256 * i] = bf16r(v[i] * r * (1.f + w[i]));
}

// a = silu(bf16(d / 4))
struct HcLowrankActArgs {
    device float *a;
    device const float *d;
    int cnt;
};
kernel void kq_hc_lowrank_act(constant HcLowrankActArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * 256 + threadIdx_x();
    if (i >= a.cnt) return;
    a.a[i] = bf16r(silu_torch(bf16r(a.d[i] * 0.25f)));
}

// x = the mean over the streams of bf16(bf16(sigmoid(G)) N), added in their order from 0; inj = 2 bf16(sigmoid(bf16(injl / 4))), null for the
// final mixer. Block (256 columns, position).
struct HcMixArgs {
    device float *x, *inj;
    device const float *N, *G, *injl;
};
kernel void kq_hc_mix(constant HcMixArgs &a [[buffer(0)]]) {
    const int j = blockIdx.y, c = blockIdx.x * 256 + threadIdx_x();
    if (a.inj && c < kHc) a.inj[j * kHc + c] = 2.f * bf16r(sig_torch(bf16r(a.injl[j * kHc + c] * 0.25f)));
    const size_t at = (size_t)j * kHc * kDim + c;
    float n[kHc], g[kHc], tot = 0.f;
    UNROLL for (int s = 0; s < kHc; s++) n[s] = a.N[at + s * kDim], g[s] = a.G[at + s * kDim];
    UNROLL for (int s = 0; s < kHc; s++) tot += bf16r(bf16r(sig_torch(g[s])) * n[s]);
    a.x[(size_t)j * kDim + c] = bf16r(tot * 0.25f);
}

// The write-back of one value: X + bf16(o inj), rounded
inline float wb(float X, float o, float inj) { return bf16r(X + bf16r(o * inj)); }

// Block (256 columns, stream, position)
struct HcCombineArgs {
    device float *Xo;
    device const float *X, *o, *inj;
};
kernel void kq_hc_combine(constant HcCombineArgs &a [[buffer(0)]]) {
    const int c = blockIdx.x * 256 + threadIdx_x(), s = blockIdx.y, j = blockIdx.z;
    const size_t at = ((size_t)j * kHc + s) * kDim + c;
    a.Xo[at] = wb(a.X[at], a.o[(size_t)j * kDim + c], a.inj[j * kHc + s]);
}

// The write-back, and the next mix's norm of the rounded streams. Block (stream, position), 256 threads, each with 8 columns in a row, whose
// squares it adds in their order (kq_hc_norm's threads have others, so its sum has other bits).
struct HcCombineNormArgs {
    device float *Xo, *N;
    device const float *X, *o, *inj;
    device const ushort *w;
};
kernel void kq_hc_combine_norm(constant HcCombineNormArgs &a [[buffer(0)]]) {
    threadgroup float sh[8];
    const int s = blockIdx.x, j = blockIdx.y, t = 8 * threadIdx_x();
    const size_t row = ((size_t)j * kHc + s) * kDim + t;
    device const float *o = a.o + (size_t)j * kDim + t;
    device const ushort *wr = a.w + s * kDim + t;
    const float inj = a.inj[j * kHc + s];
    float v[8], u[8], w[8], ss = 0.f;
    UNROLL for (int e = 0; e < 8; e++) v[e] = a.X[row + e], u[e] = o[e], w[e] = bfw(wr[e]);
    UNROLL for (int e = 0; e < 8; e++) v[e] = wb(v[e], u[e], inj), ss += v[e] * v[e];
    UNROLL for (int e = 0; e < 8; e++) a.Xo[row + e] = v[e];
    const float r = inv_rms(bfly_block_sum<8>(ss, sh));
    UNROLL for (int e = 0; e < 8; e++) a.N[row + e] = bf16r(v[e] * r * (1.f + w[e]));
}
