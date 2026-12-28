// NemoChonk-Nano-95B-A7B-Preview's kernels on Metal: those of kernels_ml5.cu, each by the name of its entry point, with its arithmetic
// and its order of additions (metal/ops/common.h says what differs between the two). kernels_ml5.mm launches them.
#include "metal/ops/gemv.h"
#include "metal/ops/row.h"

struct Ml5F3 {  // these four as in kernels.h
    float v[3];
};
struct Ml5XArgs {
    device const uchar *w[16], *s[16];
    int nc[16];
    device const float *x[16 * 8];
    device float *y[16 * 8];
};
struct Ml5SumW {
    float w[8 * 16];
};
struct Ml5XpfArgs {
    device const uchar *w[64], *s[64];
    int q0[64], cnt[64];
    device const float *x;
    device const int *xrow;
    int ldx;
    device float *y;
    int ldy;
};

constexpr constant int kH = 24, kK = 128, kV = 64, kN = 3;        // GDP heads, key dim, value dim, Householder steps
constexpr constant int kRec = kN * kK + kN * kV + 1 + kN;          // a head's record: keys [3][128], values [3][64], decay, betas [3]
constexpr constant int kC = kH * kK + kH * kN * kK + kH * kN * kV;  // the convolution's channels (q | k | v): 16896
constexpr constant int kAH = 16, kAD = 256;                        // attention heads, head dim
constexpr constant int kIH = 4, kID = 128, kIRow = 132;            // indexer heads, dim; an index key row (codes, scale, padding)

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
// The fp8 cache's and the indexer's power-of-two scale: amax / 448 rounded up by its bits, (bits + 0x7FFFFF) & 0x7F800000.
inline float pow2_up(float amax) { return as_type<float>((as_type<uint>(amax / 448.f) + 0x7fffffu) & 0x7f800000u); }
inline float fp8_code(float v, float sc) {  // e4m3(clamp(v / sc)) as fp32 (sc 0: 0)
    const float inv = sc == 0.f ? 0.f : 1.f / sc;
    return e4m3_round(clamp(v * inv, -448.f, 448.f));
}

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

// block j: 256 threads over D (metal/ops/row.h)
struct ReadArgs {
    device float *out;
    device const float *S;
    Ml5F3 f;
    device const float *w;
    float eps;
    int D;
};
template <bool WIDE>
kernel void ml5_read(constant ReadArgs &a [[buffer(0)]]) {
    threadgroup float sh[32];
    device const float *s = a.S + (size_t)blockIdx.x * 3 * a.D;
    device float *o = a.out + (size_t)blockIdx.x * a.D;
    float ss = 0.f, x[kTake], w[kTake];
    int d = threadIdx_x();
    do {
        float v[3][kTake];
        UNROLL for (int t = 0; t < 3; t++) row_load(v[t], s + t * a.D, d, a.D);
        row_load(w, a.w, d, a.D);
        UNROLL for (int i = 0; i < kTake; i++) {
            float mix = 0.f;
            UNROLL for (int t = 0; t < 3; t++) mix = fma(a.f.v[t], v[t][i], mix);  // products exact (BF16 x BF16)
            x[i] = row_has(d, i, a.D) ? bf16r(mix) : 0.f;
            ss = fma(x[i], x[i], ss);
        }
        if (WIDE) row_store(o, d, a.D, x);
        d += kTake * blockDim.x;
    } while (WIDE && d < a.D);
    const float r = rsqrtf(block_sum(ss, sh) / (float)a.D + a.eps);
    d = threadIdx_x();
    do {
        if (WIDE) row_load(x, o, d, a.D), row_load(w, a.w, d, a.D);
        UNROLL for (int i = 0; i < kTake; i++) x[i] = bf16r(x[i] * r * w[i]);
        row_store(o, d, a.D, x);
        d += kTake * blockDim.x;
    } while (WIDE && d < a.D);
}
template [[host_name("ml5_read")]] kernel void ml5_read<false>(constant ReadArgs &a [[buffer(0)]]);
template [[host_name("ml5_read_wide")]] kernel void ml5_read<true>(constant ReadArgs &a [[buffer(0)]]);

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
    threadgroup float4 sh[32];
    const int h = blockIdx.x, j = blockIdx.y, t = threadIdx_x();
    device float *rec = (a.dv[2] ? a.rec0 : a.rec1) + ((size_t)j * kH + h) * kRec;
    device const float *c = a.conv + (size_t)j * kC;
    float4 k;  // of the keys and the query, whose sums are made side by side
    UNROLL for (int i = 0; i < kN; i++) k[i] = c[kH * kK + (h * kN + i) * kK + t];
    k[kN] = c[h * kK + t];
    if (t < kV) UNROLL for (int i = 0; i < kN; i++) rec[kN * kK + i * kV + t] = c[kH * kK + kH * kN * kK + (h * kN + i) * kV + t];
    k = k / sqrt(block_sum(k * k, sh) + 1e-6f);
    UNROLL for (int i = 0; i < kN; i++) rec[i * kK + t] = k[i];
    a.qn[((size_t)j * kH + h) * kK + t] = k[kN] * 0.08838834764831845f;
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
template <bool WIDE>
kernel void ml5_layernorm(constant LayernormArgs &a [[buffer(0)]]) {
    threadgroup float sh[32];
    device const float *xr = a.x + (size_t)blockIdx.x * a.D;
    device float *o = a.out + (size_t)blockIdx.x * a.D;
    float s = 0.f, v = 0.f, x[kTake], w[kTake], b[kTake];
    int d = threadIdx_x();
    do {
        row_load(x, xr, d, a.D), row_load(w, a.w, d, a.D), row_load(b, a.b, d, a.D);
        UNROLL for (int i = 0; i < kTake; i++) s = row_has(d, i, a.D) ? s + x[i] : s;
        d += kTake * blockDim.x;
    } while (WIDE && d < a.D);
    const float mean = block_sum(s, sh) / (float)a.D;
    d = threadIdx_x();
    do {
        if (WIDE) row_load(x, xr, d, a.D);
        UNROLL for (int i = 0; i < kTake; i++) {
            x[i] = row_has(d, i, a.D) ? x[i] - mean : 0.f;
            v = fma(x[i], x[i], v);
        }
        d += kTake * blockDim.x;
    } while (WIDE && d < a.D);
    const float r = rsqrtf(block_sum(v, sh) / (float)a.D + a.eps);
    d = threadIdx_x();
    do {
        if (WIDE) row_load(x, xr, d, a.D), row_load(w, a.w, d, a.D), row_load(b, a.b, d, a.D);
        UNROLL for (int i = 0; i < kTake; i++) x[i] = bf16r((WIDE ? x[i] - mean : x[i]) * r * w[i] + b[i]);
        row_store(o, d, a.D, x);
        d += kTake * blockDim.x;
    } while (WIDE && d < a.D);
}
template [[host_name("ml5_layernorm")]] kernel void ml5_layernorm<false>(constant LayernormArgs &a [[buffer(0)]]);
template [[host_name("ml5_layernorm_wide")]] kernel void ml5_layernorm<true>(constant LayernormArgs &a [[buffer(0)]]);

// block j, 256 threads: k[t] and v[t]
struct KvWriteArgs {
    device ushort *kv;
    device const float *qkv;
    int ldq;
    device const int *dv;
};
kernel void ml5_kv_write(constant KvWriteArgs &a [[buffer(0)]]) {
    threadgroup float sh[8];
    const int j = blockIdx.x, t = threadIdx_x();
    device ushort *row = a.kv + (size_t)(a.dv[0] + j) * 2 * kAD;
    for (int m = 0; m < 2; m++) {
        const float x = a.qkv[(size_t)j * a.ldq + kAH * kAD + m * kAD + t];
        const float v = warp_max(fabs(x));
        syncthreads();
        if (laneIdx == 0) sh[warpIdx] = v;
        syncthreads();
        const int g = t / 128 * 4;  // the 4 warps of this half
        const float sc = pow2_up(max(max(sh[g], sh[g + 1]), max(sh[g + 2], sh[g + 3])));
        row[m * kAD + t] = as_type<ushort>(bfloat(fp8_code(x, sc) * sc));
    }
}

// block j, 128 threads
struct IdxPostArgs {
    device float *ik, *iqq, *wq;
    device const float *iq, *ikw, *knw, *knb;
    device const int *dv;
};
kernel void ml5_idx_post(constant IdxPostArgs &a [[buffer(0)]]) {
    threadgroup float sh[32];
    threadgroup float4 sh4[32];
    const int j = blockIdx.x, t = threadIdx_x();
    device const float *kw = a.ikw + (size_t)j * (kID + kIH);
    {  // the key: LayerNorm (eps 1e-6), BF16, fp8 with one scale
        const float x = kw[t];
        const float c = x - block_sum(x, sh) / (float)kID;
        const float r = rsqrtf(block_sum(c * c, sh) / (float)kID + 1e-6f);
        const float k = bf16r(c * r * a.knw[t] + a.knb[t]);
        const float sc = pow2_up(block_max(fabs(k), sh));
        device float *row = a.ik + (size_t)(a.dv[0] + j) * kIRow;
        row[t] = fp8_code(k, sc);
        if (t == 0) row[kID] = sc;
    }
    float4 x;  // of the 4 heads
    UNROLL for (int h = 0; h < kIH; h++) x[h] = a.iq[(size_t)j * kIH * kID + h * kID + t];
    const float4 most = block_max(fabs(x), sh4);
    UNROLL for (int h = 0; h < kIH; h++) {
        const float sc = pow2_up(most[h]);
        a.iqq[((size_t)j * kIH + h) * kID + t] = fp8_code(x[h], sc);
        if (t == 0) a.wq[j * kIH + h] = kw[kID + h] * sc * 0.044194173824159216f;
    }
}

// grid (key blocks, position), a thread a key: the index scores of keys 0 .. p, positions with more than topk keys only. A thread makes
// the FMA chains of the 4 heads side by side, so that it reads its row once.
struct IdxScoreArgs {
    device float *sc;
    device const float *ik, *iqq, *wq;
    device const int *dv;
    int j0, topk, ctx;
};
kernel void ml5_idx_score(constant IdxScoreArgs &a [[buffer(0)]]) {
    threadgroup float4 q[kID];  // the queries' codes, those of the 4 heads together
    const int j = blockIdx.y, p = a.dv[0] + a.j0 + j, t = threadIdx_x(), s = blockIdx.x * blockDim.x + t;
    if (p + 1 <= a.topk || s - t > p) return;  // (all of a block's threads, or none)
    device const float *qj = a.iqq + (size_t)j * kIH * kID, *wq = a.wq + (size_t)j * kIH;
    q[t] = float4(qj[t], qj[kID + t], qj[2 * kID + t], qj[3 * kID + t]);
    syncthreads();
    if (s > p) return;
    device const float *row = a.ik + (size_t)s * kIRow;
    float4 d = 0.f;
    for (int i = 0; i < kID; i += 16) {
        float4 k[4];
        for (int u = 0; u < 4; u++) k[u] = *(device const packed_float4 *)(row + i + 4 * u);  // (the loads go out together)
        for (int u = 0; u < 16; u++) d = fma(q[i + u], float4(k[u / 4][u % 4]), d);
    }
    float tot = 0.f;
    for (int h = 0; h < kIH; h++) tot += wq[h] * max(d[h], 0.f);
    a.sc[(size_t)j * a.ctx + s] = row[kID] * tot;
}

// The keys of the scores of bits s[i] to s[i + 3], in the order of the floats; 0, the lowest, for those from s[N] on
inline uint4 ord_keys(device const uint *s, int i, int N) {
    uint4 u = 0xffffffffu;
    if (i + 3 < N) u = *(device const packed_uint4 *)(s + i);
    else
        for (int e = 0; e < 4; e++)
            if (i + e < N) u[e] = s[i + e];
    return select(u | 0x80000000u, ~u, (u & 0x80000000u) != 0);
}
// The sum of m over a block of 32 warps, and over its threads before this one (integers, so in any order). sh: an int for each warp.
struct Count {
    int before, all;
};
inline Count block_count(int m, threadgroup int *sh) {
    Count c = {simd_prefix_exclusive_sum(m), 0};
    m = simd_sum(m);
    syncthreads();
    if (laneIdx == 0) sh[warpIdx] = m;
    syncthreads();
    const int v = sh[laneIdx];  // of warp laneIdx
    c.all = simd_sum(v), c.before += simd_sum(laneIdx < warpIdx ? v : 0);
    return c;
}

// The topk largest scores' keys in ascending order (ties at the boundary: the lower keys), for the positions with more than topk keys. Grid (blocks
// of 4096 keys, positions), 1024 threads with 4 keys each; CUDA has one block for all keys. What a block hands on to the others is in `work`,
// whose histograms begin as zeros.
//   ml5_idx_hist, round 0, 1 and 2: 11, 11 and 10 more bits of thr, the topk-th largest key. The blocks count how often each value of these bits
//     is there among the keys that begin with the bits already known. The next launch finds it in their sums.
//   ml5_idx_count: each block's keys above thr, and those equal to it.
//   ml5_idx_write: a block knows from the counts of the blocks before it where its keys belong.
struct IdxTopkArgs {
    device int *sel;
    device const float *sc;
    device uint *work;  // [positions][kTopkWork]
    device const int *dv;
    int j0, topk, ctx, round;
};
constexpr constant int kBins = 2048, kTopkBlocks = 1024;  // (at most 4 Mi keys)
constexpr constant int kTopkFound = 3 * kBins, kTopkCount = kTopkFound + 8, kTopkWork = kTopkCount + 2 * kTopkBlocks;
constant int kTopkShift[3] = {21, 10, 0}, kTopkBins[3] = {2048, 2048, 1024};

// thr's bits that are known before a round, and how many of the keys that begin with them are among the topk: what the launch before found before its
// own round (at w + kTopkFound), and the histogram of that round
struct TopkFound {
    uint thr;
    int left;
};
inline TopkFound topk_found(constant IdxTopkArgs &a, device uint *w, int round, threadgroup int *sh, threadgroup int *at) {
    TopkFound f = {0, a.topk};
    if (round == 0) return f;
    device uint *kept = w + kTopkFound;
    if (round > 1) f = {kept[2 * round - 2], (int)kept[2 * round - 1]};
    // the values from the largest down, two a thread: the one that takes the count to `left` or past it
    device const uint *hist = w + (round - 1) * kBins;
    const int d = kTopkBins[round - 1] - 1 - 2 * threadIdx_x(), h1 = d > 0 ? hist[d] : 0, h0 = d > 0 ? hist[d - 1] : 0;
    const int before = block_count(h1 + h0, sh).before;
    if (before < f.left && before + h1 + h0 >= f.left) {
        const bool first = before + h1 >= f.left;
        at[0] = first ? d : d - 1, at[1] = f.left - before - (first ? 0 : h1);
    }
    syncthreads();
    f.thr |= (uint)at[0] << kTopkShift[round - 1], f.left = at[1];
    if (blockIdx.x == 0 && threadIdx_x() == 0) kept[2 * round] = f.thr, kept[2 * round + 1] = f.left;
    return f;
}
// A block's place: false: it has no keys, or its position no more than topk
struct TopkPlace {
    int j, N, first;  // the position, its keys, the thread's first
};
inline bool topk_place(constant IdxTopkArgs &a, thread TopkPlace &p) {
    p.j = blockIdx.y, p.N = a.dv[0] + a.j0 + p.j + 1, p.first = blockIdx.x * 4096 + threadIdx_x() * 4;
    return p.N > a.topk && (int)blockIdx.x * 4096 < p.N;
}
inline uint4 topk_keys(constant IdxTopkArgs &a, TopkPlace p) { return ord_keys((device const uint *)(a.sc + (size_t)p.j * a.ctx), p.first, p.N); }
// Of 4 keys those above thr and those equal to it. (Those past the last are 0, and so is thr if it is the lowest key: they do not count.)
inline int2 topk_counts(uint4 k, uint thr, TopkPlace p) {
    int2 n = 0;
    UNROLL for (int e = 0; e < 4; e++) n += p.first + e < p.N ? int2(k[e] > thr, k[e] == thr) : 0;
    return n;
}

kernel void ml5_idx_hist(constant IdxTopkArgs &a [[buffer(0)]]) {
    threadgroup int sh[32], at[2];
    threadgroup atomic_uint hist[kBins];
    TopkPlace p;
    if (!topk_place(a, p)) return;
    const int r = a.round, t = threadIdx_x();
    device uint *w = a.work + (size_t)p.j * kTopkWork;
    const uint thr = topk_found(a, w, r, sh, at).thr;
    for (int e = 0; e < 2; e++) atomic_store_explicit(hist + t * 2 + e, 0, memory_order_relaxed);
    syncthreads();
    const uint4 k = topk_keys(a, p);
    for (int e = 0; e < 4; e++)
        if (p.first + e < p.N && (r == 0 || k[e] >> kTopkShift[r - 1] == thr >> kTopkShift[r - 1]))
            atomic_fetch_add_explicit(hist + (k[e] >> kTopkShift[r] & (kTopkBins[r] - 1)), 1, memory_order_relaxed);
    syncthreads();
    for (int e = 0; e < 2; e++)
        if (const uint n = atomic_load_explicit(hist + t * 2 + e, memory_order_relaxed))
            atomic_fetch_add_explicit((device atomic_uint *)(w + r * kBins + t * 2 + e), n, memory_order_relaxed);
}

kernel void ml5_idx_count(constant IdxTopkArgs &a [[buffer(0)]]) {
    threadgroup int sh[32], at[2];
    TopkPlace p;
    if (!topk_place(a, p)) return;
    device uint *w = a.work + (size_t)p.j * kTopkWork;
    const int2 n = topk_counts(topk_keys(a, p), topk_found(a, w, 3, sh, at).thr, p);
    const int gt = block_count(n[0], sh).all, eq = block_count(n[1], sh).all;
    if (threadIdx_x() == 0) w[kTopkCount + 2 * blockIdx.x] = gt, w[kTopkCount + 2 * blockIdx.x + 1] = eq;
}

kernel void ml5_idx_write(constant IdxTopkArgs &a [[buffer(0)]]) {
    threadgroup int sh[32];
    TopkPlace p;
    if (!topk_place(a, p)) return;
    device const uint *w = a.work + (size_t)p.j * kTopkWork, *count = w + kTopkCount;
    const uint thr = w[kTopkFound + 6], t = threadIdx_x();
    const int need = w[kTopkFound + 7];  // of the keys equal to thr
    const uint4 k = topk_keys(a, p);
    const int2 n = topk_counts(k, thr, p);
    int g0 = block_count(t < blockIdx.x ? count[2 * t] : 0, sh).all, e0 = block_count(t < blockIdx.x ? count[2 * t + 1] : 0, sh).all;
    g0 += block_count(n[0], sh).before, e0 += block_count(n[1], sh).before;
    // the output's order: ascending key; slot of key i = (keys above thr before i) + (ties taken before i)
    device int *sel = a.sel + (size_t)p.j * a.topk;
    for (int e = 0; e < 4 && p.first + e < p.N; e++) {
        if (k[e] > thr) {
            sel[g0 + min(e0, need)] = p.first + e;
            g0++;
        } else if (k[e] == thr) {
            if (e0 < need) sel[g0 + e0] = p.first + e;
            e0++;
        }
    }
}

// block (head, position), 256 threads
struct AttnArgs {
    device float *out;
    device const float *q;
    int ldq;
    device const ushort *kv;
    device const int *sel, *dv;
    int topk;
};
kernel void ml5_attn(constant AttnArgs &a [[buffer(0)]]) {
    threadgroup float qs[kAD], lg[2048], sh[32];
    threadgroup int ss[2048];  // the keys' rows
    const int h = blockIdx.x, j = blockIdx.y, t = threadIdx_x();
    const int p = a.dv[0] + j, all = p + 1 <= a.topk, nk = all ? p + 1 : a.topk;
    device const int *sj = a.sel + (size_t)j * a.topk;
    qs[t] = a.q[(size_t)j * a.ldq + h * kAD + t];
    for (int i = t; i < nk; i += 256) ss[i] = all ? i : sj[i];
    syncthreads();
    // The logits: a warp takes 4 keys at a time, whose loads go out together; lane l makes the FMA chains over dims 8 l .. 8 l + 7.
    threadgroup const float *ql = qs + laneIdx * 8;
    for (int i = warpIdx * 4; i < nk; i += 32) {
        bfloat4 k[4][2];
        for (int u = 0; u < 4; u++) {
            device const packed_bfloat4 *kr = (device const packed_bfloat4 *)(a.kv + (size_t)ss[min(i + u, nk - 1)] * 2 * kAD + laneIdx * 8);
            k[u][0] = kr[0], k[u][1] = kr[1];
        }
        float4 d = 0.f;
        for (int e = 0; e < 8; e++) d = fma(float4(ql[e]), float4(k[0][e / 4][e % 4], k[1][e / 4][e % 4], k[2][e / 4][e % 4], k[3][e / 4][e % 4]), d);
        d = warp_sum(d);
        if (laneIdx < 4 && i + (int)laneIdx < nk) lg[i + laneIdx] = d[laneIdx] * 0.0625f;
    }
    syncthreads();
    float mx = -INFINITY;
    for (int i = t; i < nk; i += 256) mx = max(mx, lg[i]);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int i = t; i < nk; i += 256) {
        const float e = expf(lg[i] - mx);
        lg[i] = e;
        sum += e;
    }
    sum = block_sum(sum, sh);
    for (int i = t; i < nk; i += 256) lg[i] = lg[i] / sum;
    syncthreads();
    // dim t of the values, the keys in their order, 16 loads at a time
    device const ushort *vt = a.kv + kAD + t;
    float acc = 0.f;
    int i = 0;
    for (; i + 16 <= nk; i += 16) {
        ushort v[16];
        for (int u = 0; u < 16; u++) v[u] = vt[(size_t)ss[i + u] * 2 * kAD];
        for (int u = 0; u < 16; u++) acc = fma(lg[i + u], float(as_type<bfloat>(v[u])), acc);
    }
    for (; i < nk; i++) acc = fma(lg[i], float(as_type<bfloat>(vt[(size_t)ss[i] * 2 * kAD])), acc);
    a.out[(size_t)j * kAH * kAD + h * kAD + t] = bf16r(acc);
}

// A row of a matrix times NC columns at once, 1 or 2. w and s are the matrix's codes and scales, x[c] a column and y[c] its product. A row
// has 8 threads, and thread g of them the 32-value blocks b = g, g + 8, ..: what the lanes g, g + 8, g + 16 and g + 24 of a CUDA warp have.
// The threads of a quad have the same blocks of 4 rows. Each loads a quarter of the columns' values and gives it to the others, as in
// metal/ops/gemv.h (whose rows these are, also after the last one).
template <int NC>
inline void xgemv(device const uchar *w, device const uchar *s, int rows, int k, thread device const packed_float4 *const *x,
                  thread device float *const *y) {
    const int g = laneIdx / 4, nb = k / 32, r = min(gemv_row(), rows - 1);
    device const packed_uint4 *wr = (device const packed_uint4 *)(w + (size_t)r * (k / 2));
    device const uchar *sr = s + (size_t)r * nb;
    float4 acc[NC];
    UNROLL for (int c = 0; c < NC; c++) acc[c] = 0.f;
    for (int b = g; b < nb; b += 8) {
        float4 xv[NC][2];
        EACH(NC, 2) xv[i][j] = x[i][b * 8 + quadIdx * 2 + j];
        const uint4 code = wr[b];
        const float scale = e8m0(sr[b]);
        float d[NC];
        UNROLL for (int c = 0; c < NC; c++) d[c] = 0.f;
        UNROLL for (int q = 0; q < 4; q++) {  // 8 values at a time
            half2 wv[4];
            fp4x8(code[q], wv);
            UNROLL for (int c = 0; c < NC; c++) UNROLL for (int h = 0; h < 2; h++) {
                const float4 v = quad_broadcast(xv[c][h], q);
                UNROLL for (int e = 0; e < 4; e++) d[c] = fma(v[e], (float)wv[e][h], d[c]);
            }
        }
        UNROLL for (int c = 0; c < NC; c++) acc[c][b / 8 % 4] = fma(d[c] * 0x1p14f, scale, acc[c][b / 8 % 4]);
    }
    UNROLL for (int c = 0; c < NC; c++) {  // warp_sum: the lanes 16 and 8 apart are in one thread
        float v = (acc[c].x + acc[c].z) + (acc[c].y + acc[c].w);
        v += simd_shuffle_xor(v, 16);
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        if (g == 0 && r == gemv_row()) y[c][r] = v;
    }
}

// grid (blocks of 8 rows, columns or pairs of them), 64 threads
struct XgemvArgs {
    Ml5XArgs m;
    int rows, k;
};
template <int NC>
kernel void ml5_xgemv(constant XgemvArgs &a [[buffer(0)]]) {
    if (gemv_idle(a.rows)) return;
    int mj = 0, g = blockIdx.y;  // of the matrices' pairs of columns the g-th (NC 2), or of the last columns of an odd number (NC 1)
    for (; mj < 15; mj++) {
        const int n = NC == 2 ? a.m.nc[mj] / 2 : a.m.nc[mj] % 2;
        if (g < n) break;
        g -= n;
    }
    const int c0 = mj * 8 + (NC == 2 ? 2 * g : a.m.nc[mj] - 1);
    device const packed_float4 *x[NC];
    device float *y[NC];
    for (int c = 0; c < NC; c++) x[c] = (device const packed_float4 *)a.m.x[c0 + c], y[c] = a.m.y[c0 + c];
    xgemv<NC>(a.m.w[mj], a.m.s[mj], a.rows, a.k, x, y);
}
template [[host_name("ml5_xgemv_1")]] kernel void ml5_xgemv<1>(constant XgemvArgs &a [[buffer(0)]]);
template [[host_name("ml5_xgemv_2")]] kernel void ml5_xgemv<2>(constant XgemvArgs &a [[buffer(0)]]);

// The layer-wise prefill's form: grid (blocks of 8 rows, pairs of columns, expert), 64 threads. An expert with fewer columns than the widest
// one has blocks without work. Of an odd number of columns the last one is computed twice.
struct XpfArgs {
    Ml5XpfArgs m;
    int rows, k;
};
kernel void ml5_xpf(constant XpfArgs &a [[buffer(0)]]) {
    const int c0 = blockIdx.y * 2, g = blockIdx.z, cnt = a.m.cnt[g];
    if (gemv_idle(a.rows) || c0 >= cnt) return;
    device const packed_float4 *x[2];
    device float *y[2];
    for (int c = 0; c < 2; c++) {
        const int q = a.m.q0[g] + min(c0 + c, cnt - 1);
        x[c] = (device const packed_float4 *)(a.m.x + (size_t)(a.m.xrow ? a.m.xrow[q] : q) * a.m.ldx);
        y[c] = a.m.y + (size_t)q * a.m.ldy;
    }
    xgemv<2>(a.m.w[g], a.m.s[g], a.rows, a.k, x, y);
}

struct XsumArgs {
    device float *out;
    device const float *eo;
    Ml5SumW w;
    int n, K, dim;
};
kernel void ml5_xsum(constant XsumArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= a.n * a.dim) return;
    const int j = i / a.dim, d = i % a.dim;
    float acc = 0.f;
    for (int r = 0; r < a.K; r += 4) {
        float x[4];  // (the loads go out together)
        UNROLL for (int e = 0; e < 4; e++) x[e] = a.eo[((size_t)j * a.K + min(r + e, a.K - 1)) * a.dim + d];
        UNROLL for (int e = 0; e < 4; e++) acc = r + e < a.K ? acc + a.w.w[j * a.K + min(r + e, a.K - 1)] * x[e] : acc;
    }
    a.out[i] = acc;
}

// the layer-wise prefill: pair q's output y [q][dim] times its routing weight into row yi[q] of eo [.][dim] (ml5_xsum's products)
struct PfScatterArgs {
    device float *eo;
    device const float *y;
    device const int *yi;
    device const float *wts;
    int q, dim;
};
kernel void ml5_pf_scatter(constant PfScatterArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= a.q * a.dim) return;
    const int c = i / a.dim, d = i % a.dim;
    a.eo[(size_t)a.yi[c] * a.dim + d] = a.wts[c] * a.y[i];
}

// ml5_xsum on the products that ml5_pf_scatter left
struct XsumPreArgs {
    device float *out;
    device const float *eo;
    int n, K, dim;
};
kernel void ml5_xsum_pre(constant XsumPreArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= a.n * a.dim) return;
    const int j = i / a.dim, d = i % a.dim;
    float acc = 0.f;
    for (int r = 0; r < a.K; r++) acc = acc + a.eo[((size_t)j * a.K + r) * a.dim + d];
    a.out[i] = acc;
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
