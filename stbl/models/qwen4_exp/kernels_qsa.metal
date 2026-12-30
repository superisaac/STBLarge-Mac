// Qwen4-35B-A3B's sparse attention on Metal, and the indexer that chooses its keys: the kernels of kernels_qsa.cu by their names, in the forms
// that follow Transformers (kHf there, and kHfSdpa for the attention), with their roundings and their order of additions;
// metal/ops/common.h says what differs between the two. kernels_qsa.mm launches them.
//
// 16 query heads read 2 heads of keys and values. The indexer, 4 smaller heads, has a key for every group of 4 positions: a position attends to
// the 512 groups that score highest, and to those behind the last whole group.
#include "models/qwen4_exp/kq_dense_dev.h"

constexpr constant int kQh = 16, kKvh = 2, kHd = 256;                  // the query heads, those of the keys and values, and a head's width
constexpr constant int kIh = 4, kId = 128, kIdxRow = (kIh + 1) * kId;  // the indexer's heads, their width, and its projection: q [4][128] | k [128]
constexpr constant int kTopG = 512, kBlock = 128;                      // the groups that are chosen; torch's block of keys
constexpr constant int kRot = 64, kHalf = kRot / 2;                    // the first values of a head turn; the table cs has [position][cos 32 | sin 32]
constexpr constant float kIdxScale = 0.0883883461356163f;              // fp32(1 / sqrt(128))

// Value i of the first 64 of x, turned to position p
inline float rope_bf16(threadgroup const float *x, int i, device const float *cs, int p) {
    device const float *row = cs + (size_t)p * kRot + i % kHalf;
    const float c = bf16r(row[0]), s = bf16r(row[kHalf]);
    return bf16r(bf16r(x[i] * c) + bf16r((i < kHalf ? -x[i + kHalf] : x[i - kHalf]) * s));
}
// bf16(x r (1 + w)), r = 1 / rms of the block's D values, a thread each, then turned to position p. sh, nv: a float for each warp, for each thread
template <int D>
inline float norm_rope(float x, device const ushort *w, device const float *cs, int p, threadgroup float *sh, threadgroup float *nv) {
    const int d = threadIdx_x();
    const float r = rsqrtf(bfly_block_sum<D / 32>(x * x, sh) * (1.f / D) + 1e-6f);
    nv[d] = bf16r(x * r * (1.f + bfw(w[d])));
    syncthreads();
    return d < kRot ? rope_bf16(nv, d, cs, p) : nv[d];
}

// Block (the 16 query heads, then the 2 of the keys; position), 256 threads. A query head's gate is copied: the second half of its row.
struct QkPostArgs {
    device float *q, *gate, *k;
    device const float *qraw, *kraw;
    device const ushort *qn_w, *kn_w;
    device const float *cs;
    int pos0;
};
kernel void kq_qk_post(constant QkPostArgs &a [[buffer(0)]]) {
    threadgroup float sh[kHd / 32], nv[kHd];
    const int h = blockIdx.x, j = blockIdx.y, d = threadIdx_x();
    const bool query = h < kQh;
    const size_t at = query ? ((size_t)j * kQh + h) * kHd : ((size_t)j * kKvh + h - kQh) * kHd;
    if (query) a.gate[at + d] = a.qraw[2 * at + kHd + d];
    (query ? a.q : a.k)[at + d] = norm_rope<kHd>(query ? a.qraw[2 * at + d] : a.kraw[at + d], query ? a.qn_w : a.kn_w, a.cs, a.pos0 + j, sh, nv);
}

// k and v of n positions into the caches [position][2][256]
struct KvWriteArgs {
    device ushort *kc, *vc;
    device const float *k, *v;
    int pos0;
};
kernel void kq_kv_write(constant KvWriteArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * 256 + threadIdx_x();
    const size_t at = (size_t)a.pos0 * kKvh * kHd + i;
    a.kc[at] = as_type<ushort>(bfloat(a.k[i]));
    a.vc[at] = as_type<ushort>(bfloat(a.v[i]));
}

// Block (the indexer's 4 heads, then its key, which stays as it is; position), 128 threads
struct IdxPostArgs {
    device float *iq;
    device ushort *ik;
    device const float *qkraw;
    device const ushort *qn_w;
    device const float *cs;
    int pos0;
};
kernel void kq_idx_post(constant IdxPostArgs &a [[buffer(0)]]) {
    threadgroup float sh[kId / 32], nv[kId];
    const int h = blockIdx.x, j = blockIdx.y, d = threadIdx_x();
    const float x = a.qkraw[(size_t)j * kIdxRow + h * kId + d];
    if (h == kIh) a.ik[(size_t)(a.pos0 + j) * kId + d] = as_type<ushort>(bfloat(x));
    else a.iq[((size_t)j * kIh + h) * kId + d] = norm_rope<kId>(x, a.qn_w, a.cs, a.pos0 + j, sh, nv);
}

// The key of group g0 + the block's number: the mean of its 4 positions' keys, normed and turned to the group's first position
struct IdxPoolArgs {
    device float *gk;
    device const ushort *ik, *norm_w;
    device const float *cs;
    int g0;
};
kernel void kq_idx_pool(constant IdxPoolArgs &a [[buffer(0)]]) {
    threadgroup float sh[kId / 32], nv[kId];
    const int i = blockIdx.x, g = a.g0 + i, d = threadIdx_x();
    float tot = 0.f;
    UNROLL for (int t = 0; t < 4; t++) tot += bfw(a.ik[(size_t)(4 * g + t) * kId + d]);
    a.gk[(size_t)i * kId + d] = norm_rope<kId>(bf16r(tot * 0.25f), a.norm_w, a.cs, 4 * g, sh, nv);
}

// The scores [position][gcap] of the whole groups up to each position: the sum over the heads of max(q.k, 0), times kIdxScale. A warp a group.
struct IdxScoreArgs {
    device float *score;
    device const float *iq, *gk;
    int pos0, gcap;
};
kernel void kq_idx_score(constant IdxScoreArgs &a [[buffer(0)]]) {
    const int j = blockIdx.y, g = blockIdx.x * 8 + warpIdx, lane = laneIdx;
    if (g >= (a.pos0 + j + 1) / 4) return;
    device const float *q = a.iq + (size_t)j * kIh * kId + lane, *k = a.gk + (size_t)g * kId + lane;
    float kv[4], sc = 0.f;
    UNROLL for (int e = 0; e < 4; e++) kv[e] = k[32 * e];
    UNROLL for (int h = 0; h < kIh; h++) {
        float s = 0.f;
        UNROLL for (int e = 0; e < 4; e++) s += q[h * kId + 32 * e] * kv[e];
        sc += max(bfly_sum(s), 0.f);
    }
    if (lane == 0) a.score[(size_t)j * a.gcap + g] = sc * kIdxScale;
}

// In how many threads of a block of 1024 before this one f is true, and in how many of all. ws: an int for each warp
inline int block_rank(bool f, threadgroup int *ws, thread int &all) {
    const int before = simd_prefix_exclusive_sum(int(f));
    syncthreads();
    if (laneIdx == 31) ws[warpIdx] = before + f;
    syncthreads();
    if (warpIdx == 0) ws[laneIdx] = simd_prefix_inclusive_sum(ws[laneIdx]);
    syncthreads();
    all = ws[31];
    return before + (warpIdx ? ws[warpIdx - 1] : 0);
}

// The positions that position pos0 + the block's number attends to, ascending, into its row of sel, and how many they are: those of the groups
// that score highest, of equal ones the earlier, and those behind the last whole group. The scores are >= 0, so their bits have their order: 4
// rounds of 8 bits find the 512th.
struct IdxSelectArgs {
    device int *sel, *nsel;
    device const float *score;
    int pos0, gcap;
};
kernel void kq_idx_select(constant IdxSelectArgs &a [[buffer(0)]]) {
    threadgroup atomic_int hist[256];
    threadgroup int ws[32], cut;
    threadgroup uint found;
    const int j = blockIdx.x, p = a.pos0 + j, G = (p + 1) / 4, t = threadIdx_x();
    device const uint *score = (device const uint *)a.score + (size_t)j * a.gcap;
    device int *out = a.sel + (size_t)j * kSelCap;
    uint last = 0, mask = 0;  // the 512th's bits as far as they are known, and which these are
    int need = kTopG;         // how many are taken of the groups with these bits
    if (G > kTopG)
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (t < 256) atomic_store_explicit(hist + t, 0, memory_order_relaxed);
            syncthreads();
            for (int g = t; g < G; g += 1024)
                if ((score[g] & mask) == last) atomic_fetch_add_explicit(hist + (score[g] >> shift & 255), 1, memory_order_relaxed);
            syncthreads();
            if (t == 0) {
                int digit = 255, left = need;
                for (int n; digit > 0 && (n = atomic_load_explicit(hist + digit, memory_order_relaxed)) < left; digit--) left -= n;
                cut = left, found = last | uint(digit) << shift;
            }
            syncthreads();
            need = cut, last = found, mask |= 255u << shift;
        }
    int taken = 0, equal = 0;  // among the groups before g0
    for (int g0 = 0; g0 < G; g0 += 1024) {
        const int g = g0 + t;
        bool take = g < G;
        int all;
        if (G > kTopG) {
            const uint u = take ? score[g] : 0;
            const bool eq = take && u == last;
            const int rank = equal + block_rank(eq, ws, all);
            equal += all;
            take = take && (u > last || (eq && rank < need));
        }
        const int at = taken + block_rank(take, ws, all);
        if (take) UNROLL for (int e = 0; e < 4; e++) out[4 * at + e] = 4 * g + e;
        taken += all;
    }
    if (4 * G + t <= p) out[4 * taken + t] = 4 * G + t;
    if (t == 0) a.nsel[j] = 4 * taken + p + 1 - 4 * G;
}

// The attention as torch's scaled_dot_product_attention computes it (kq_qsa_sdpa.cuh). Block (query head, position), 256 threads. The keys go in
// blocks of 128 of the cache. For each block that has chosen keys
//   y = (q.k / 16) log2 e of its keys, m = the largest y so far, r = 2^(the m before - m), p = 2^(y - m), s = r s + the sum of its p,
//   O = the sum of bf16(p) v over its keys, D = r D + O,
// and in the end out = bf16(bf16(D / s) bf16(sigmoid(gate))), where the division is a product with 1 / s that comes into the last block's D.
// q.k and O are chains of fused operations over the values and the keys in their order: CUDA's matrix units take them 8 at a time, in which
// order nobody says.
struct QsaSdpaArgs {
    device float *o;
    device const float *q, *gate;
    device const ushort *kc, *vc;
    device const int *sel, *nsel;
    int pos0;
};
kernel void kq_qsa_sdpa(constant QsaSdpaArgs &a [[buffer(0)]]) {
    threadgroup float4 qs[kHd / 4];
    threadgroup float pr[kSelCap], sum[1];  // each key's y, then bf16(p); s
    threadgroup float rise[kSelCap / 4];    // each block's r: these are enough, for the keys come in groups of 4
    threadgroup int ends[kSelCap / 4];      // and where its keys end
    const int h = blockIdx.x, j = blockIdx.y, t = threadIdx_x(), n = a.nsel[j];
    device const uint *key = (device const uint *)a.sel + (size_t)j * kSelCap;
    const size_t at = ((size_t)j * kQh + h) * kHd, row = kKvh * kHd, head = h / (kQh / kKvh) * kHd;
    if (t < kHd / 4) qs[t] = *(device const float4 *)(a.q + at + 4 * t);
    syncthreads();
    for (int i = t; i < n; i += 256) {
        const auto k = (device const bfloat4 *)(a.kc + key[i] * row + head);
        float s = 0.f;
        for (int e = 0; e < kHd / 4; e++) {
            const float4 x = qs[e], y = float4(k[e]);
            UNROLL for (int c = 0; c < 4; c++) s = fma(x[c], y[c], s);
        }
        pr[i] = s * 0.0625f * 1.4426950408889634f;
    }
    syncthreads();
    if (t == 0) {
        float m = -INFINITY, s = 0.f;
        int b = 0;
        for (int i = 0, end = 0; i < n; b++) {
            const float before = m;
            for (const uint T = key[i] / kBlock; end < n && key[end] / kBlock == T; end++) m = max(m, pr[end]);
            rise[b] = before < m ? exp2f(before - m) : 1.f, ends[b] = end;
            s *= rise[b];
            while (i < end) {  // 32 keys of the cache: a warp's on CUDA, where a lane adds those of 2 neighbouring columns of each 8
                float4 q = 0.f;
                for (const uint w = key[i] / 32; i < end && key[i] / 32 == w; i++) {
                    const float p = exp2f(pr[i] - m);
                    q[key[i] / 2 % 4] += p, pr[i] = bf16r(p);
                }
                s += (q.x + q.y) + (q.z + q.w);
            }
        }
        sum[0] = s;
    }
    syncthreads();
    const bool own = key[n - 1] / kBlock == uint(a.pos0 + j) / kBlock;  // whether the last block, which has the position itself, has a chosen key
    const float inv = 1.f / sum[0];
    float D = 0.f;
    for (int b = 0, i = 0; i < n; b++) {
        float O = 0.f;
        for (; i < ends[b]; i++) O = fma(pr[i], bfw(a.vc[key[i] * row + head + t]), O);
        D = i == n && own ? fma(inv, O, inv * rise[b] * D) : fma(rise[b], D, O);
    }
    if (!own) D = inv * D;
    a.o[at + t] = bf16r(bf16r(D) * bf16r(sig_torch(a.gate[at + t])));
}
