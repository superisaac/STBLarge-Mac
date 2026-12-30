// The routed experts' BF16 products on Metal: stbl_qw_expert_bf16_gemv of kernels_bf16x.cu, gate_up and down by one kernel in the order of
// additions of metal/ops/gemv.h. kernels_bf16x.mm launches it.
#include "metal/ops/gemv.h"

// The matrices of a launch, each with NC columns: matrix e takes the k values at x[8 e + c] to the `rows` at y[8 e + c]. Block (8 rows, matrix).
struct ExpertCols {
    device const bfloat *w[16];
    device const float *x[128];
    device float *y[128];
};
struct ExpertArgs {
    ExpertCols m;
    int rows, k, round_out;
};
template <int NC>
kernel void kq_bf16_cols(constant ExpertArgs &a [[buffer(0)]]) {
    if (gemv_idle(a.rows)) return;
    const int e = blockIdx.y, r = min(gemv_row(), a.rows - 1);
    device const float *x = a.m.x[8 * e];
    int o[NC];
    float4 acc[NC];
    UNROLL for (int c = 0; c < NC; c++) o[c] = (int)(a.m.x[8 * e + c] - x), acc[c] = 0.f;
    gemv_lanes<NC>(bf16_row(a.m.w[e], r, a.k), x + gemv_lane(), o, a.k, true, acc);
    UNROLL for (int c = 0; c < NC; c++) {
        const float v = gemv_total(acc[c]);
        if (gemv_lane() == 0 && r == gemv_row()) a.m.y[8 * e + c][r] = a.round_out ? bf16r(v) : v;
    }
}
#define COLS(c) template [[host_name("kq_bf16_cols_" #c)]] kernel void kq_bf16_cols<c>(constant ExpertArgs &a [[buffer(0)]]);
COLS(1) COLS(2) COLS(3) COLS(4) COLS(5) COLS(6) COLS(7) COLS(8)
