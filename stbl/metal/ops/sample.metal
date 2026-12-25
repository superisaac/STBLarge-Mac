// Sampling's candidates on Metal: the kernels of core/sample.cu under its names, which launches them itself.
#include "metal/ops/common.h"

constant int kSgThreads = 256, kSgWarps = 64 * kSgThreads / 32;

// numpy's Philox4x64-10 (random/src/philox/philox.h): the block at counter (c0, c1, 0, 0), key (k0, k1)
inline ulong4 sg_philox(ulong c0, ulong c1, ulong k0, ulong k1) {
    ulong c2 = 0, c3 = 0;
    for (int r = 0; r < 10; r++) {
        if (r) k0 += 0x9E3779B97F4A7C15ul, k1 += 0xBB67AE8584CAA73Bul;
        const ulong a = 0xD2E7470EE14C6C93ul, b = 0xCA5A826395121157ul;
        const ulong hi0 = mulhi(a, c0), lo0 = a * c0, hi1 = mulhi(b, c2), lo1 = b * c2;
        const ulong n0 = hi1 ^ c1 ^ k0, n2 = hi0 ^ c3 ^ k1;
        c0 = n0, c1 = lo1, c2 = n2, c3 = lo0;
    }
    return ulong4(c0, c1, c2, c3);
}

// -ln(-ln u), u = (w >> 11) 2^-53, within 2^-21 (1 + |g|) of the exact value, as on CUDA: the conversions of the integers and logf and
// log1pf are as good here (metal/test_math.cpp)
inline float sg_gumbel(ulong w) {
    const ulong q = w >> 11;
    if (!q) return -INFINITY;
    const float a = q > (1ul << 52) ? -log1pf(-float((1ul << 53) - q) * 0x1p-53f) : -logf(float(q) * 0x1p-53f);
    return -logf(a);
}

// The bits of (w >> 11) 2^-53 as a double, which Metal does not have
inline ulong sg_uniform(ulong w) {
    const ulong q = w >> 11, e = 63 - clz(q);  // 2^e <= q
    return q ? (e + 1023 - 53) << 52 | (q << (52 - e) & ((1ul << 52) - 1)) : 0;
}

inline float sg_dn(float x) { return fma(-fabs(x), 0x1p-20f, x) - 1e-30f; }
inline float sg_up(float x) { return fma(fabs(x), 0x1p-20f, x) + 1e-30f; }
inline float sg_err(float x, float g) { return 0x1p-16f * (1.f + fabs(x) + fabs(g)); }

inline float sg_round(float v, int hb) { return hb ? bf16r(v) : v; }

struct SgK {
    device const float *src;  // [n][V]: the full logits (full) or the screen's scores z
    device const float *cb, *xn;
    device const long *pos;
    ulong k0, k1;
    float invT;
    int V, n, topk, full, hb, cap;
};

// Token v's bounds at row j: the logit's (topk) or the score's (temperature alone), w the noise's word
inline void sg_bounds(constant SgK &a, int j, int v, ulong w, thread float &lo, thread float &hi, device atomic_int *bad) {
    const float s = a.src[(size_t)j * a.V + v];
    float ly = s, hy = s;
    if (!a.full) {
        const float c = sg_up(a.cb[v] * a.xn[j]);
        ly = sg_round(sg_dn(s - c), a.hb), hy = sg_round(sg_up(s + c), a.hb);
    }
    if (isnan(ly) || isnan(hy)) atomic_store_explicit(bad, 1, memory_order_relaxed);
    if (a.topk) {
        lo = ly, hi = hy;
        return;
    }
    const float g = sg_gumbel(w);
    if (g == -INFINITY) {
        lo = hi = -INFINITY;
        return;
    }
    const float xl = ly * a.invT, xh = hy * a.invT;
    lo = xl + g - sg_err(xl, g), hi = xh + g + sg_err(xh, g);
}

// Row blockIdx.y: each warp's greatest lo -> wmax[j][kSgWarps]
struct SgLoArgs {
    SgK a;
    device float *wmax;
    device atomic_int *bad;
};
kernel void k_sg_lo(constant SgLoArgs &p [[buffer(0)]]) {
    constant SgK &a = p.a;
    const int j = blockIdx.y;
    float m = -INFINITY;
    for (int gi = blockIdx.x * blockDim.x + threadIdx_x(); gi * 4 < a.V; gi += gridDim.x * blockDim.x) {
        const ulong4 w = a.topk ? ulong4(0) : sg_philox((ulong)gi + 1, a.pos[j], a.k0, a.k1);
        for (int e = 0; e < 4 && gi * 4 + e < a.V; e++) {
            float lo, hi;
            sg_bounds(a, j, gi * 4 + e, w[e], lo, hi, p.bad + j);
            m = max(m, lo);
        }
    }
    m = warp_max(m);
    if (laneIdx == 0) p.wmax[(size_t)j * kSgWarps + blockIdx.x * (kSgThreads / 32) + warpIdx] = m;
}

// Row blockIdx.x: tau[j] = the K-th greatest of the kSgWarps maxima (K = topk, or 1). Equal ones count in their order, so one thread writes.
struct SgTauArgs {
    device float *tau;
    device const float *wmax;
    int K;
};
kernel void k_sg_tau(constant SgTauArgs &a [[buffer(0)]]) {
    const int j = blockIdx.x;
    threadgroup float s[kSgWarps];
    for (int i = threadIdx_x(); i < kSgWarps; i += blockDim.x) s[i] = a.wmax[(size_t)j * kSgWarps + i];
    syncthreads();
    for (int i = threadIdx_x(); i < kSgWarps; i += blockDim.x) {
        const float v = s[i];
        int before = 0;
        for (int q = 0; q < kSgWarps; q++) before += s[q] > v || (s[q] == v && q < i);
        if (before == a.K - 1) a.tau[j] = v;
    }
}

// Row blockIdx.y: the tokens with hi >= tau[j] -> cand[j][< cap], cnt[j] (cnt > cap: too many)
struct SgSelectArgs {
    SgK a;
    device const float *tau;
    device int *cand;
    device atomic_int *cnt, *bad;
};
kernel void k_sg_select(constant SgSelectArgs &p [[buffer(0)]]) {
    constant SgK &a = p.a;
    const int j = blockIdx.y;
    const float T0 = p.tau[j];
    for (int gi = blockIdx.x * blockDim.x + threadIdx_x(); gi * 4 < a.V; gi += gridDim.x * blockDim.x) {
        const ulong4 w = a.topk ? ulong4(0) : sg_philox((ulong)gi + 1, a.pos[j], a.k0, a.k1);
        for (int e = 0; e < 4 && gi * 4 + e < a.V; e++) {
            float lo, hi;
            sg_bounds(a, j, gi * 4 + e, w[e], lo, hi, p.bad + j);
            if (hi >= T0) {
                const int i = atomic_fetch_add_explicit(p.cnt + j, 1, memory_order_relaxed);
                if (i < a.cap) p.cand[(size_t)j * a.cap + i] = gi * 4 + e;
            }
        }
    }
}

// Row blockIdx.x: the candidates' exact logits (full: from src; else val, the head's rows for them, rounded as the head rounds) and their
// u. Temperature alone: only those whose score can still be the greatest (s + e >= the greatest s - e). -> out*[j][< cap], ocnt[j]
// (-1: the row had more than cap candidates).
struct SgFinalArgs {
    SgK a;
    device const int *cand, *cnt;
    device const float *val;
    device int *otok;
    device float *oy;
    device ulong *ou;  // a double's bits
    device int *ocnt;
};
kernel void k_sg_final(constant SgFinalArgs &p [[buffer(0)]]) {
    constant SgK &a = p.a;
    const int j = blockIdx.x, c = p.cnt[j];
    device const int *cand = p.cand + (size_t)j * a.cap;
    device const float *val = p.val + (size_t)j * a.cap, *src = a.src + (size_t)j * a.V;
    threadgroup float red[kSgThreads / 32];
    threadgroup atomic_int nout;
    if (c > a.cap) {
        if (threadIdx_x() == 0) p.ocnt[j] = -1;
        return;
    }
    if (threadIdx_x() == 0) atomic_store_explicit(&nout, 0, memory_order_relaxed);
    float m = -INFINITY;
    for (int i = threadIdx_x(); i < c && !a.topk; i += blockDim.x) {
        const int v = cand[i];
        const float y = a.full ? src[v] : sg_round(val[i], a.hb);
        const float g = sg_gumbel(sg_philox((ulong)(v / 4) + 1, a.pos[j], a.k0, a.k1)[v % 4]), x = y * a.invT;
        if (g != -INFINITY) m = max(m, x + g - sg_err(x, g));
    }
    const float M = block_max(m, red);
    for (int i = threadIdx_x(); i < c; i += blockDim.x) {
        const int v = cand[i];
        const float y = a.full ? src[v] : sg_round(val[i], a.hb);
        const ulong w = sg_philox((ulong)(v / 4) + 1, a.pos[j], a.k0, a.k1)[v % 4];
        if (!a.topk) {
            const float g = sg_gumbel(w), x = y * a.invT;
            if (g == -INFINITY || x + g + sg_err(x, g) < M) continue;
        }
        const size_t o = (size_t)j * a.cap + atomic_fetch_add_explicit(&nout, 1, memory_order_relaxed);
        p.otok[o] = v, p.oy[o] = y, p.ou[o] = sg_uniform(w);
    }
    syncthreads();
    if (threadIdx_x() == 0) p.ocnt[j] = atomic_load_explicit(&nout, memory_order_relaxed);
}
