// Qwen4-35B-A3B's linear attention on Metal, a gated delta net: the kernels of kernels_gdn.cu by their names, in the forms that follow
// Transformers (kHf there), with their roundings and their order of additions; metal/ops/common.h says what differs between the two.
// kernels_gdn.mm launches them.
//
// A layer keeps a matrix of 128 x 128 for each of 32 value heads and the convolution's last inputs. A forward writes what its positions do to
// the matrices into their records, and the next one puts those that were kept into the matrices (fold), so that rejected drafts leave no trace.
#include "models/qwen4_exp/kq_dense_dev.h"

constexpr constant int kHd = 128, kKh = 16, kVh = 32, kPer = kVh / kKh;  // a head's width, the key heads, the value heads, and those of a key head
constexpr constant int kConvCh = (2 * kKh + kVh) * kHd;                  // the convolution's channels (q | k | v)
constexpr constant int kVRec = kHd + 2;                                  // a value head's record: v [128], g, beta
constexpr constant int kRecPos = kKh * kHd + kVh * kVRec;                // and a position's: k [16][128], then those
constexpr constant float kQScale = 0.0883883461356163f;                  // fp32(1 / fp32(sqrt(128)))

// out = silu(conv), a thread a channel: the products of its 4 taps, the oldest position's first, added from 0. The ring has the inputs of the
// last R positions.
struct GdnConvArgs {
    device float *out, *ring;
    device const float *x;
    device const ushort *w;
    int n, pos0, R, write;
};
kernel void kq_gdn_conv(constant GdnConvArgs &a [[buffer(0)]]) {
    const int c = blockIdx.x * 256 + threadIdx_x();
    float win[4], w[4];
    UNROLL for (int t = 0; t < 4; t++) w[t] = bfw(a.w[c * 4 + t]);
    UNROLL for (int t = 0; t < 3; t++) {
        const int p = a.pos0 - 3 + t;
        win[t] = p < 0 ? 0.f : a.ring[(size_t)(p % a.R) * kConvCh + c];
    }
    for (int j = 0; j < a.n; j++) {
        win[3] = a.x[(size_t)j * kConvCh + c];
        float s = 0.f;
        UNROLL for (int t = 0; t < 4; t++) s += win[t] * w[t];
        a.out[(size_t)j * kConvCh + c] = bf16r(silu_torch(bf16r(s)));
        if (a.write && j >= a.n - a.R) a.ring[(size_t)((a.pos0 + j) % a.R) * kConvCh + c] = win[3];
        UNROLL for (int t = 0; t < 3; t++) win[t] = win[t + 1];
    }
}

// Block (key head, position), 64 threads: the first warp makes the head's query, the second its key (each over its length, the query times
// kQScale), and all of them the records of its two value heads: v, g = -exp(A_log) softplus(a + dt_bias), beta = bf16(sigmoid(b)).
struct GdnPrepArgs {
    device float *rec, *qn;
    device const float *qkv, *a, *b;
    device const ushort *A_log, *dt_bias;
};
kernel void kq_gdn_prep(constant GdnPrepArgs &a [[buffer(0)]]) {
    const int kh = blockIdx.x, j = blockIdx.y, t = threadIdx_x(), key = warpIdx;
    device const float *row = a.qkv + (size_t)j * kConvCh;
    device float *rec = a.rec + (size_t)j * kRecPos, *heads = rec + kKh * kHd + kh * kPer * kVRec;
    float v[4], ss = 0.f;
    UNROLL for (int e = 0; e < 4; e++) v[e] = row[(key * kKh + kh) * kHd + laneIdx + 32 * e];
    UNROLL for (int e = 0; e < 4; e++) ss += v[e] * v[e];
    const float inv = rsqrtf(bfly_sum(ss) + 1e-6f);
    device float *to = (key ? rec : a.qn + (size_t)j * kKh * kHd) + kh * kHd + laneIdx;
    UNROLL for (int e = 0; e < 4; e++) to[32 * e] = key ? v[e] * inv : v[e] * inv * kQScale;
    for (int i = t; i < kPer * kHd; i += 64) heads[i / kHd * kVRec + i % kHd] = row[(2 * kKh + kh * kPer) * kHd + i];
    if (t >= kPer) return;
    const int h = kh * kPer + t;
    const float x = a.a[j * kVh + h] + bfw(a.dt_bias[h]);
    const float soft = x <= 20.f ? log1pf(expf(x)) : x;  // softplus as torch has it
    heads[t * kVRec + kHd] = -expf(bfw(a.A_log[h])) * soft;
    heads[t * kVRec + kHd + 1] = bf16r(sig_torch(a.b[j * kVh + h]));
}

// The recurrence of the matrices S [32][128 v][128 k]. Block (value head, 32 of its rows), 256 threads: 8 lanes a row, each with the columns
// lane + 8 e. For each position s *= exp(g), m = s k, s += (v - m) beta k; its output is s q. The sums are made in the order of e, then
// over the 8 lanes, neighbours first.
struct GdnRecArgs {
    device float *S;
    device const float *rec_old;
    int fold;
    device const float *rec_new, *qn;
    device float *o;
    int n, commit, write;
};
struct GdnCols {  // a lane's values of a row
    float v[16];
};
inline GdnCols gdn_load(device const float *row) {
    GdnCols c;
    UNROLL for (int e = 0; e < 16; e++) c.v[e] = row[laneIdx % 8 + 8 * e];
    return c;
}
inline void gdn_store(device float *row, GdnCols c) {
    UNROLL for (int e = 0; e < 16; e++) row[laneIdx % 8 + 8 * e] = c.v[e];
}
inline float gdn_dot(GdnCols a, GdnCols b) {
    float s = 0.f;
    UNROLL for (int e = 0; e < 16; e++) s += a.v[e] * b.v[e];
    s += simd_shuffle_xor(s, 1);
    s += simd_shuffle_xor(s, 2);
    return s + simd_shuffle_xor(s, 4);
}
// The row vr of value head h after the position with this record
inline GdnCols gdn_step(GdnCols s, device const float *rec, int h, int vr) {
    device const float *head = rec + kKh * kHd + h * kVRec;
    const GdnCols k = gdn_load(rec + h / kPer * kHd);
    const float v = head[vr], decay = expf(head[kHd]), beta = head[kHd + 1];
    UNROLL for (int e = 0; e < 16; e++) s.v[e] *= decay;
    const float d = (v - gdn_dot(s, k)) * beta;
    UNROLL for (int e = 0; e < 16; e++) s.v[e] += d * k.v[e];
    return s;
}
kernel void kq_gdn_rec(constant GdnRecArgs &a [[buffer(0)]]) {
    const int h = blockIdx.x, vr = blockIdx.y * 32 + threadIdx_x() / 8;
    device float *row = a.S + ((size_t)h * kHd + vr) * kHd;
    GdnCols s = gdn_load(row);
    for (int j = 0; j < a.fold; j++) s = gdn_step(s, a.rec_old + (size_t)j * kRecPos, h, vr);
    if (a.write && !a.commit && a.fold > 0) gdn_store(row, s);
    for (int j = 0; j < a.n; j++) {
        s = gdn_step(s, a.rec_new + (size_t)j * kRecPos, h, vr);
        const float o = gdn_dot(s, gdn_load(a.qn + ((size_t)j * kKh + h / kPer) * kHd));
        if (laneIdx % 8 == 0) a.o[((size_t)j * kVh + h) * kHd + vr] = bf16r(o);
    }
    if (a.write && a.commit) gdn_store(row, s);
}

// out = bf16(bf16(bf16(x r) w) sigmoid(z)), r = 1 / rms of the head's 128 values. Block (value head, position), 128 threads.
struct GdnOutArgs {
    device float *out;
    device const float *o, *z;
    device const ushort *w;
};
kernel void kq_gdn_out(constant GdnOutArgs &a [[buffer(0)]]) {
    threadgroup float sh[4];
    const int i = threadIdx_x();
    const size_t at = ((size_t)blockIdx.y * kVh + blockIdx.x) * kHd + i;
    const float x = a.o[at], r = rsqrtf(bfly_block_sum<4>(x * x, sh) * (1.f / kHd) + 1e-6f);
    a.out[at] = bf16r(bf16r(bf16r(x * r) * bfw(a.w[i])) * sig_torch(a.z[at]));
}
