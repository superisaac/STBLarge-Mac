// NemoChonk-Nano-95B-A7B-Preview's kernels on Metal: those of kernels_ml5.cu, each by the name of its entry point, with its arithmetic
// and its order of additions (metal/ops/common.h says what differs between the two). kernels_ml5.mm launches them.
#include "metal/ops/common.h"

struct Ml5F3 {  // as in kernels.h
    float v[3];
};

// The E8M0 exponent of an MXFP8 block: amax / 448 rounded up to a power of two by its bits, clamped to [0, 254]. (An amax below
// 448 * 2^-126 gives 0, and so a block of zeros; CUDA's kernels keep such numbers.)
inline int mx_exp(float amax) {
    const uint b = as_type<uint>(amax / 448.f);
    return min(int(b >> 23 & 0xff) + ((b & 0x7fffffu) != 0), 254);
}
// One value of an MXFP8 block of exponent e, quantized and dequantized (exact in fp32).
inline float mx_qdq(float v, int e) { return e4m3_round(clamp(v * e8m0(254 - e), -448.f, 448.f)) * e8m0(e); }

struct MxWeightArgs {
    device ushort *w;
    device const float *qs;
    int rows, k;
};
kernel void ml5_mx_weight(constant MxWeightArgs &a [[buffer(0)]]) {
    const ulong i = (ulong)blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= (ulong)a.rows * a.k) return;
    const ulong r = i / a.k, c = i % a.k;
    const float s = a.qs[r * (a.k / 32) + c / 32];
    const float v = float(as_type<bfloat>(a.w[i]));
    a.w[i] = as_type<ushort>(bfloat(e4m3_round(clamp(v / s, -448.f, 448.f)) * s));
}

// block j: 256 threads over D
struct ReadArgs {
    device float *out;
    device const float *S;
    Ml5F3 f;
    device const float *w;
    float eps;
    int D;
};
kernel void ml5_read(constant ReadArgs &a [[buffer(0)]]) {
    threadgroup float sh[32];
    device const float *s = a.S + (size_t)blockIdx.x * 3 * a.D;
    device float *o = a.out + (size_t)blockIdx.x * a.D;
    float ss = 0.f;
    for (int d = threadIdx_x(); d < a.D; d += blockDim.x) {
        float mix = 0.f;
        for (int t = 0; t < 3; t++) mix = fma(a.f.v[t], s[(size_t)t * a.D + d], mix);  // products exact (BF16 x BF16)
        const float x = bf16r(mix);
        o[d] = x;
        ss = fma(x, x, ss);
    }
    const float r = rsqrtf(block_sum(ss, sh) / (float)a.D + a.eps);
    for (int d = threadIdx_x(); d < a.D; d += blockDim.x) o[d] = bf16r(o[d] * r * a.w[d]);
}

struct WriteArgs {
    device float *S;
    device const float *u;
    Ml5F3 wr, ret;
    int D, n;
};
kernel void ml5_write(constant WriteArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= a.n * a.D) return;
    const int j = i / a.D, d = i % a.D;
    const float x = a.u[i];
    for (int t = 0; t < 3; t++) {
        device float *p = a.S + ((size_t)j * 3 + t) * a.D + d;
        *p = bf16r(x * a.wr.v[t] + *p * a.ret.v[t]);
    }
}

// a warp per block of 32 (count % 32 == 0: all of a warp has work, or none)
struct QdqArgs {
    device float *dst;
    device const float *src;
    int count;
};
kernel void ml5_qdq(constant QdqArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= a.count) return;
    const float v = a.src[i];
    a.dst[i] = mx_qdq(v, mx_exp(warp_max(fabs(v))));
}

// a warp per 32 values of a row (inter % 32 == 0)
struct ActArgs {
    device float *dst;
    int ds;
    device const float *src;
    int ss, inter, cnt, q;
};
kernel void ml5_act(constant ActArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= a.cnt * a.inter) return;
    const int c = i / a.inter, x = i % a.inter;
    const float t = max(16.f * tanhf(a.src[(size_t)c * a.ss + x] * 0.0625f), 0.f);
    float v = bf16r(t * t);
    if (a.q) v = mx_qdq(v, mx_exp(warp_max(v)));
    a.dst[(size_t)c * a.ds + x] = v;
}

// block j, 256 threads
struct LayernormArgs {
    device float *out;
    device const float *x, *w, *b;
    float eps;
    int D;
};
kernel void ml5_layernorm(constant LayernormArgs &a [[buffer(0)]]) {
    threadgroup float sh[32];
    device const float *xr = a.x + (size_t)blockIdx.x * a.D;
    device float *o = a.out + (size_t)blockIdx.x * a.D;
    float s = 0.f;
    for (int d = threadIdx_x(); d < a.D; d += blockDim.x) s += xr[d];
    const float mean = block_sum(s, sh) / (float)a.D;
    float v = 0.f;
    for (int d = threadIdx_x(); d < a.D; d += blockDim.x) {
        const float c = xr[d] - mean;
        v = fma(c, c, v);
    }
    const float r = rsqrtf(block_sum(v, sh) / (float)a.D + a.eps);
    for (int d = threadIdx_x(); d < a.D; d += blockDim.x) o[d] = bf16r((xr[d] - mean) * r * a.w[d] + a.b[d]);
}

struct AddArgs {
    device float *out;
    device const float *a, *b;
    int count;
};
kernel void ml5_add(constant AddArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i < a.count) a.out[i] = a.a[i] + a.b[i];
}
