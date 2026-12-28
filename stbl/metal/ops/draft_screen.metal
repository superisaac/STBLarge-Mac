// The drafts' output head screened by an MXFP4 copy of its MXFP6 copy, on Metal: the kernels of ops/draft_screen.cu for the latter copy
// (gemv_mx6.h). draft_screen.mm launches them. The score of a row is S = L + B: L the MXFP6 copy's value, B the bias. A is the MXFP4 copy's value,
// and cb |x| bounds |L - A|. Of the rows whose A + B + c cb |x| reaches the second-greatest A + B - c cb |x| the scores are computed exactly
// as the whole MXFP6 head gives them. With c < 1 this is no proof that the greatest one is among them: the drafts only steer the verification.
#include "metal/ops/argmax.h"
#include "metal/ops/gemv_mx6.h"

// The MXFP6 copy's values as MXFP4 in the checkpoints' layout: codes [rows][k / 2] (byte i of a block: value 2 i in the low bits, 2 i + 1 in
// the high ones), scales [rows][k / 32]. A warp per block of 32
struct QuantMx4Args {
    device uchar *codes, *s4;
    device const uchar *q6;
    int rows, k;
};
kernel void quant_mx4(constant QuantMx4Args &a [[buffer(0)]]) {
    const size_t b = (size_t)blockIdx.x * (blockDim.x / 32) + warpIdx, nb = a.k / 32;
    if (b >= a.rows * nb) return;
    const float v = mx6_value(a.q6, a.rows, a.k, b / nb, b % nb * 32 + laneIdx);
    const float scale = pow2_ceil(max(warp_max(fabs(v)), 6.f * 0x1p-126f) * (1.f / 6.f)), m = min(fabs(v) / scale, 6.f);
    uint c = m < 2.f ? (uint)rint(m * 2.f) : m < 4.f ? (uint)rint(m) + 2 : (uint)rint(m * 0.5f) + 4;  // 0 to 2 by 1/2, to 4 by 1, 6
    c |= uint(v < 0.f && c) << 3;
    const uint next = simd_shuffle_xor(c, 1);
    if (laneIdx % 2 == 0) a.codes[b * 16 + laneIdx / 2] = uchar(c | next << 4);
    if (laneIdx == 0) a.s4[b] = uchar(as_type<uint>(scale) >> 23);
}

// cb[r] >= |L - A| / |x| for the values that the two copies give (A before its rounding to BF16), each product through at most k / 32 + 8
// roundings
struct DsBoundArgs {
    device float *cb;
    device const uchar *q6, *codes, *s4;
    int rows, k;
};
kernel void ds_bound(constant DsBoundArgs &a [[buffer(0)]]) {
    const int r = gemv_row(), j = laneIdx / 4;
    if (r >= a.rows) return;
    const Mx6Row q = mx6_row(a.q6, a.rows, a.k, r, j);
    device const packed_uchar2 *w = (device const packed_uchar2 *)(a.codes + (size_t)r * (a.k / 2)) + j;  // the thread's 4 codes of a block
    float4 d2 = 0.f, a2 = 0.f, b2 = 0.f;
    for (int t = 0; t < a.k / 32; t += 4) {
        const Mx6Blocks b = q.load<4>(t);
        for (int u = 0; u < 4; u++) {
            half2 v[4];
            fp4x8(as_type<ushort>(uchar2(w[(t + u) * 8])), v);
            const float4 x = b.get(u), y = float4(v[0].x, v[1].x, v[2].x, v[3].x) * 0x1p14f * e8m0(a.s4[(size_t)r * (a.k / 32) + t + u]), d = x - y;
            d2 = fma(d, d, d2), a2 = fma(x, x, a2), b2 = fma(y, y, b2);
        }
    }
    const float v = row_bound(d2, a2, b2, a.k / 32 + 8);
    if (j == 0) a.cb[r] = v;
}

// Per block the two largest lower ends A + B - c cb |x| of its rows: part[2 block], part[2 block + 1]
struct DsLoArgs {
    device float *part;
    device const float *a, *bias, *cb, *xn;
    float c;
    int rows;
};
kernel void ds_lo(constant DsLoArgs &a [[buffer(0)]]) {
    threadgroup Top sh[8];
    const float X = a.c * *a.xn;
    Top t = top_none();
    for (int r = blockIdx.x * blockDim.x + threadIdx_x(); r < a.rows; r += gridDim.x * blockDim.x)
        t = top_merge(t, {fma(-a.cb[r], X, a.a[r] + a.bias[r]), r, -INFINITY});
    t = block_top(t, sh);
    if (threadIdx_x() == 0) a.part[2 * blockIdx.x] = t.v, a.part[2 * blockIdx.x + 1] = t.second;
}

// The candidates: the rows whose upper end A + B + c cb |x| reaches the second-largest lower end. cand[< cap], *count
struct DsSelectArgs {
    device int *cand;
    device atomic_int *count;
    device const float *part;
    int nparts;
    device const float *a, *bias, *cb, *xn;
    float c;
    int rows, cap;
};
kernel void ds_select(constant DsSelectArgs &a [[buffer(0)]]) {
    threadgroup Top sh[8];
    Top t = top_none();
    for (int p = threadIdx_x(); p < a.nparts; p += blockDim.x) t = top_merge(t, {a.part[2 * p], p, a.part[2 * p + 1]});
    const float least = block_top(t, sh).second, X = a.c * *a.xn;
    for (int r = blockIdx.x * blockDim.x + threadIdx_x(); r < a.rows; r += gridDim.x * blockDim.x)
        if (fma(a.cb[r], X, a.a[r] + a.bias[r]) >= least) {
            const int i = atomic_fetch_add_explicit(a.count, 1, memory_order_relaxed);
            if (i < a.cap) a.cand[i] = r;
        }
}

// The candidates' S, bit for bit those of the whole MXFP6 head (gemv_mx6 and argmax_add): 8 threads for each (as in screen_rows). rows: all
// of the copy
struct DsRowsArgs {
    device float *val;
    device const uchar *q6;
    int rows;
    device const float *x, *bias;
    int k;
    device const int *cand, *count;
    int cap;
};
kernel void ds_rows(constant DsRowsArgs &a [[buffer(0)]]) {
    const int cnt = min(*a.count, a.cap);
    const int first[1] = {0};
    for (int i = gemv_row(); i - (int)quadIdx < cnt; i += gridDim.x * (blockDim.x / 8)) {
        const int r = a.cand[min(i, cnt - 1)];
        float4 acc[1] = {0.f};
        gemv_lanes<1>(mx6_row(a.q6, a.rows, a.k, r, laneIdx / 4), a.x + gemv_lane(), first, a.k, true, acc);
        const float v = gemv_total(acc[0]);
        if (gemv_lane() == 0 && i < cnt) a.val[i] = v + a.bias[r];
    }
}

// *out = the row of the greatest S (the lowest of equal ones; 0 without candidates), vals = {it, the greatest of the others}
struct DsReduceArgs {
    device int *out;
    device float *vals;
    device const float *val;
    device const int *cand, *count;
    int cap;
};
kernel void ds_reduce(constant DsReduceArgs &a [[buffer(0)]]) {
    threadgroup Top sh[8];
    const int cnt = min(*a.count, a.cap);
    Top t = top_none();
    for (int i = threadIdx_x(); i < cnt; i += blockDim.x) t = top_merge(t, {a.val[i], a.cand[i], -INFINITY});
    t = block_top(t, sh);
    if (threadIdx_x() == 0) *a.out = cnt ? t.i : 0, a.vals[0] = t.v, a.vals[1] = t.second;
}
