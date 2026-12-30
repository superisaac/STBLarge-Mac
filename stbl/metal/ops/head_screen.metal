// The certified screen of an output head on Metal: the kernels of ops/head_screen.cu. head_screen.mm launches them. From the scores z of the
// MXFP6 copy (gemv_mx6.h) and the bounds cb with |y - z| <= cb |x| they find the rows that can have the greatest logit y, and
// compute those from the BF16 rows, in the arithmetic of the whole head (gemv.h). A head whose logits are rounded to BF16 (ops/head_bf16.cu) has
// two kernels of its own here, which head_bf16.mm launches.
//
// CUDA computes the bounds' ends with directed roundings, and the norm in double. Metal has neither: here each is moved outward by more than its
// rounding error.
#include "metal/ops/argmax.h"
#include "metal/ops/gemv.h"

// Below and above every number that an operation can have rounded to v; also less and more by what the head's products lose where the GPU
// takes a number below 2^-126 as 0.
inline float screen_dn(float v) { return v - (fabs(v) * 0x1p-20f + 1e-30f); }
inline float screen_up(float v) { return v + (fabs(v) * 0x1p-20f + 1e-30f); }

// out[j] >= |x_j|, the 2-norm of row j (k values): one block for each, whose sum of squares is at most (k / 256 + 13) 2^-24 of itself too small
struct NormRuArgs {
    device float *out;
    device const float *x;
    int k;
};
kernel void norm_ru(constant NormRuArgs &a [[buffer(0)]]) {
    threadgroup float sh[8];
    float s = 0.f;
    for (int i = threadIdx_x(); i < a.k; i += blockDim.x) {
        const float v = a.x[(size_t)blockIdx.x * a.k + i];
        s = fma(v, v, s);
    }
    s = block_sum(s, sh);
    if (threadIdx_x() == 0) a.out[blockIdx.x] = sqrt(s) * (1.f + (a.k / 256 + 32) * 0x1p-24f) + 1e-16f;
}

// Position blockIdx.y: per block the largest lower bound z - cb |x| of its rows
struct ScreenLoArgs {
    device float *part;
    device const float *z, *cb, *xn;
    int rows;
};
kernel void screen_lo(constant ScreenLoArgs &a [[buffer(0)]]) {
    threadgroup float sh[8];
    const int j = blockIdx.y;
    const float X = a.xn[j];
    device const float *z = a.z + (size_t)j * a.rows;
    float most = -INFINITY;
    for (int r = blockIdx.x * blockDim.x + threadIdx_x(); r < a.rows; r += gridDim.x * blockDim.x) most = max(most, screen_dn(fma(-a.cb[r], X, z[r])));
    most = block_max(most, sh);
    if (threadIdx_x() == 0) a.part[(size_t)j * gridDim.x + blockIdx.x] = most;
}

// Every number that rounds to the BF16 value of L, or to a greater one, is at least this: L less a unit of BF16, and less two below 0, where |L|
// may round up to a power of two, beyond which a unit is twice as large. (-inf stays.)
inline float bf16_least(float L) {
    const float unit = as_type<float>(as_type<uint>(L) & 0x7f800000u) * 0x1p-7f;
    return L - (L > 0.f ? unit : 2.f * unit);
}

// The candidates of position blockIdx.y: rows whose upper bound z + cb |x| reaches the largest lower bound. One row is worth at least that
// one, so every other row is below the top value. With BF16 logits the rows that may round to the same value are candidates too.
// cand[j][< cap], count[j]
struct ScreenSelectArgs {
    device int *cand;
    device atomic_int *count;
    device const float *part;
    int nparts;
    device const float *z, *cb, *xn;
    int rows, cap;
};
template <bool BF16>
kernel void screen_select_n(constant ScreenSelectArgs &a [[buffer(0)]]) {
    threadgroup float sh[8];
    const int j = blockIdx.y;
    float least = -INFINITY;
    for (int p = threadIdx_x(); p < a.nparts; p += blockDim.x) least = max(least, a.part[(size_t)j * a.nparts + p]);
    least = block_max(least, sh);
    if (BF16) least = bf16_least(least);
    const float X = a.xn[j];
    device const float *z = a.z + (size_t)j * a.rows;
    for (int r = blockIdx.x * blockDim.x + threadIdx_x(); r < a.rows; r += gridDim.x * blockDim.x)
        if (screen_up(fma(a.cb[r], X, z[r])) >= least) {
            const int i = atomic_fetch_add_explicit(a.count + j, 1, memory_order_relaxed);
            if (i < a.cap) a.cand[(size_t)j * a.cap + i] = r;
        }
}
template [[host_name("screen_select")]] kernel void screen_select_n<false>(constant ScreenSelectArgs &a [[buffer(0)]]);
template [[host_name("hb_select")]] kernel void screen_select_n<true>(constant ScreenSelectArgs &a [[buffer(0)]]);

// The candidates' values, 8 threads for each (gemv.h: after the last one some threads of its quad make it again); none for a position with
// more than cap candidates
struct ScreenRowsArgs {
    device float *val;
    device const bfloat *w;
    device const float *x;
    int k;
    device const int *cand, *count;
    int cap;
};
kernel void screen_rows(constant ScreenRowsArgs &a [[buffer(0)]]) {
    const int j = blockIdx.y, cnt = a.count[j] > a.cap ? 0 : a.count[j];
    const int first[1] = {0};
    for (int i = gemv_row(); i - (int)quadIdx < cnt; i += gridDim.x * (blockDim.x / 8)) {
        const size_t at = (size_t)j * a.cap + min(i, cnt - 1);
        float4 acc[1] = {0.f};
        gemv_lanes<1>(bf16_row(a.w, a.cand[at], a.k), a.x + (size_t)j * a.k + gemv_lane(), first, a.k, true, acc);
        const float v = gemv_total(acc[0]);
        if (gemv_lane() == 0 && i < cnt) a.val[at] = v;
    }
}

// Block j: out[j] = {the row of the greatest value (the lowest of equal ones), the number of candidates, that value's bits, 0}; BF16: of the
// values rounded to it
struct ScreenReduceArgs {
    device int *out;
    device const float *val;
    device const int *cand, *count;
    int cap;
};
template <bool BF16>
kernel void screen_reduce_n(constant ScreenReduceArgs &a [[buffer(0)]]) {
    threadgroup Top sh[8];
    const int j = blockIdx.x, cnt = a.count[j] > a.cap ? 0 : a.count[j];
    Top t = top_none();
    for (int i = threadIdx_x(); i < cnt; i += blockDim.x) {
        const float v = a.val[(size_t)j * a.cap + i];
        t = top_merge(t, {BF16 ? bf16r(v) : v, a.cand[(size_t)j * a.cap + i], -INFINITY});
    }
    t = block_top(t, sh);
    if (threadIdx_x() != 0) return;
    device int *out = a.out + j * 4;
    out[0] = t.i, out[1] = a.count[j], out[2] = as_type<int>(t.v), out[3] = 0;
}
template [[host_name("screen_reduce")]] kernel void screen_reduce_n<false>(constant ScreenReduceArgs &a [[buffer(0)]]);
template [[host_name("hb_reduce")]] kernel void screen_reduce_n<true>(constant ScreenReduceArgs &a [[buffer(0)]]);
