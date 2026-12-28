// The BF16 products on Metal: those of ops/gemv_bf16.cu, ops/gemv_n.cu and ops/prefill_tree.cu, which all give the same bits. gemv_n.mm
// launches them.
#include "metal/ops/gemv.h"

// group_rows > 0: row r reads x + (r / group_rows) * k (the block-diagonal wo_a einsum)
struct GemvBf16Args {
    device float *y;
    device const bfloat *w;
    device const float *x;
    ulong xs, ys;
    int rows, k, n, round_out, group_rows;
};
template <int NC>
kernel void gemv_bf16_n(constant GemvBf16Args &a [[buffer(0)]]) {
    if (gemv_idle(a.rows)) return;
    const int r = min(gemv_row(), a.rows - 1);
    device const float *x = a.x + (a.group_rows > 0 ? (size_t)(r / a.group_rows) * a.k : 0);
    gemv<NC>(a.y, a.ys, bf16_row(a.w, r, a.k), x, a.xs, r, a.k, a.n, a.round_out, a.group_rows % 4 == 0);
}
#define GEMV(c) template [[host_name("gemv_bf16_" #c)]] kernel void gemv_bf16_n<c>(constant GemvBf16Args &a [[buffer(0)]]);
GEMV(1) GEMV(2) GEMV(3) GEMV(4) GEMV(5) GEMV(6) GEMV(7) GEMV(8)
