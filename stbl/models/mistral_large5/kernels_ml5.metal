// NemoChonk-Nano-95B-A7B-Preview's kernels on Metal: those of kernels_ml5.cu, each by the name of its entry point, with its arithmetic
// and its order of additions (metal/ops/common.h says what differs between the two). kernels_ml5.mm launches them.
#include "metal/ops/common.h"

struct Ml5F3 {  // as in kernels.h
    float v[3];
};

constexpr constant int kH = 24, kK = 128, kV = 64, kN = 3;        // GDP heads, key dim, value dim, Householder steps
constexpr constant int kRec = kN * kK + kN * kV + 1 + kN;          // a head's record: keys [3][128], values [3][64], decay, betas [3]
constexpr constant int kC = kH * kK + kH * kN * kK + kH * kN * kV;  // the convolution's channels (q | k | v): 16896

inline float sigmoid_t(float x) { return 1.f / (1.f + expf(-x)); }  // torch's sigmoid
inline float silu_t(float x) { return x / (1.f + expf(-x)); }        // torch's silu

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

// thread per channel; window x_{p-3} .. x_p (tap 3 the current position), x_{<0} = 0
struct GdpConvArgs {
    device float *out, *ring;
    device const float *g;
    int ldg;
    device const float *w;
    device const int *dv;
    int C, R, n;
};
kernel void ml5_gdp_conv(constant GdpConvArgs &a [[buffer(0)]]) {
    const int c = blockIdx.x * blockDim.x + threadIdx_x();
    if (c >= a.C) return;
    const int pos0 = a.dv[0];
    device const float *w = a.w + (size_t)c * 4;
    float x[4];
    for (int t = 0; t < 3; t++) {  // the 3 positions before these
        const int q = pos0 - 3 + t;
        x[t] = q < 0 ? 0.f : a.ring[(size_t)(q % a.R) * a.C + c];
    }
    for (int j = 0; j < a.n; j++) {
        x[3] = a.g[(size_t)j * a.ldg + c];
        float v = x[0] * w[0];
        for (int t = 1; t < 4; t++) v += x[t] * w[t];
        a.out[(size_t)j * a.C + c] = bf16r(silu_t(v));
        for (int t = 0; t < 3; t++) x[t] = x[t + 1];
    }
    for (int j = 0; j < a.n; j++) a.ring[(size_t)((pos0 + j) % a.R) * a.C + c] = a.g[(size_t)j * a.ldg + c];
}

// block (head, position), 128 threads: the record and the query
struct GdpPrepArgs {
    device float *rec0, *rec1, *qn;
    device const float *conv, *ab;
    int ldg;
    device const float *A_log, *dt_bias;
    device const int *dv;
};
kernel void ml5_gdp_prep(constant GdpPrepArgs &a [[buffer(0)]]) {
    threadgroup float sh[32];
    const int h = blockIdx.x, j = blockIdx.y, t = threadIdx_x();
    device float *rec = (a.dv[2] ? a.rec0 : a.rec1) + ((size_t)j * kH + h) * kRec;
    device const float *c = a.conv + (size_t)j * kC;
    for (int i = 0; i < kN; i++) {
        const float k = c[kH * kK + (h * kN + i) * kK + t];
        rec[i * kK + t] = k / sqrt(block_sum(k * k, sh) + 1e-6f);
        if (t < kV) rec[kN * kK + i * kV + t] = c[kH * kK + kH * kN * kK + (h * kN + i) * kV + t];
    }
    const float q = c[h * kK + t];
    a.qn[((size_t)j * kH + h) * kK + t] = q / sqrt(block_sum(q * q, sh) + 1e-6f) * 0.08838834764831845f;
    device const float *ab = a.ab + (size_t)j * a.ldg;
    if (t == 0) {  // g = -exp(A_log) softplus(a + dt_bias) (threshold 20); the decay exp(g)
        const float x = ab[h] + a.dt_bias[h];
        const float sp = x > 20.f ? x : log1pf(expf(x));
        rec[kN * kK + kN * kV] = expf(-expf(a.A_log[h]) * sp);
    } else if (t <= kN) {
        rec[kN * kK + kN * kV + t] = sigmoid_t(ab[kH + h * kN + t - 1]);
    }
}

// block (head, 8 value rows), a warp per row; a lane holds the row's columns lane + 32 e. The layer-wise prefill's form (PF): the
// new positions' records from rpf, and the state after them written back (committed).
struct GdpRecArgs {
    device float *S;
    device const float *rec0, *rec1, *qn;
    device float *o;
    device const int *dv;
    int n;
    device const float *rpf;
};
inline float4 gdp_lane(device const float *row) { return float4(row[laneIdx], row[laneIdx + 32], row[laneIdx + 64], row[laneIdx + 96]); }
inline float gdp_dot(float4 s, float4 k) {
    float m = 0.f;
    for (int e = 0; e < 4; e++) m = fma(s[e], k[e], m);
    return warp_sum(m);
}
// Record r onto row vr of its head's state: the decay, then three times s += beta (v - s k) k
inline float4 gdp_step(float4 s, device const float *r, int vr) {
    s *= r[kN * kK + kN * kV];
    for (int i = 0; i < kN; i++) {
        const float4 k = gdp_lane(r + i * kK);
        const float u = r[kN * kK + kN * kV + 1 + i] * (r[kN * kK + i * kV + vr] - gdp_dot(s, k));
        s += u * k;
    }
    return s;
}
inline void gdp_store(device float *row, float4 s) {
    for (int e = 0; e < 4; e++) row[laneIdx + 32 * e] = s[e];
}
template <bool PF>
kernel void ml5_gdp_rec(constant GdpRecArgs &a [[buffer(0)]]) {
    const int h = blockIdx.x, vr = blockIdx.y * 8 + warpIdx;
    const int fold = a.dv[1], par = a.dv[2];
    device const float *rold = par ? a.rec1 : a.rec0, *rnew = PF ? a.rpf : par ? a.rec0 : a.rec1;
    device float *Sr = a.S + ((size_t)h * kV + vr) * kK;
    float4 s = gdp_lane(Sr);
    for (int j = 0; j < fold; j++) s = gdp_step(s, rold + ((size_t)j * kH + h) * kRec, vr);
    if (fold > 0) gdp_store(Sr, s);
    for (int j = 0; j < a.n; j++) {
        s = gdp_step(s, rnew + ((size_t)j * kH + h) * kRec, vr);
        const float v = gdp_dot(s, gdp_lane(a.qn + ((size_t)j * kH + h) * kK));
        if (laneIdx == 0) a.o[((size_t)j * kH + h) * kV + vr] = bf16r(v);
    }
    if (PF && a.n > 0) gdp_store(Sr, s);
}
template [[host_name("ml5_gdp_rec")]] kernel void ml5_gdp_rec<false>(constant GdpRecArgs &a [[buffer(0)]]);
template [[host_name("ml5_gdp_rec_pf")]] kernel void ml5_gdp_rec<true>(constant GdpRecArgs &a [[buffer(0)]]);

// block (head, position), 64 threads
struct GdpOutArgs {
    device float *y;
    device const float *o, *z;
    int ldz;
    device const float *w;
    float eps;
};
kernel void ml5_gdp_out(constant GdpOutArgs &a [[buffer(0)]]) {
    threadgroup float sh[32];
    const int h = blockIdx.x, j = blockIdx.y, t = threadIdx_x();
    const float x = a.o[((size_t)j * kH + h) * kV + t] * silu_t(a.z[(size_t)j * a.ldz + h * kV + t]);
    const float r = rsqrtf(block_sum(x * x, sh) / (float)kV + a.eps);
    a.y[(size_t)j * kH * kV + h * kV + t] = bf16r(x * r * a.w[h * kV + t]);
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
