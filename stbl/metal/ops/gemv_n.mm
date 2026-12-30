// The entry points of ops/gemv_bf16.cu and ops/gemv_n.cu for BF16 matrices, and of ops/prefill_tree.cu what a prefill without FP8 weights
// needs, on macOS (metal/launch.h).
#include "metal/ops/gemv.h"
#include "core/head_rows.h"
#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_gemv_bf16[8] = {{"gemv_bf16_1"}, {"gemv_bf16_2"}, {"gemv_bf16_3"}, {"gemv_bf16_4"},
                                      {"gemv_bf16_5"}, {"gemv_bf16_6"}, {"gemv_bf16_7"}, {"gemv_bf16_8"}};

void gemv_bf16(const char *name, float *y, size_t ys, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows, int n,
               cudaStream_t st) {
    if (k % 32) throw std::runtime_error(std::string(name) + ": rows of " + std::to_string(k) + " values, not a multiple of 32: no Metal version yet (docs/metal.md)");
    const int nc = gemv_tile(n);
    launch(k_gemv_bf16[nc - 1], dim3(GRID(rows, 8), GRID(n, nc)), 64, 0, st, y, (const __nv_bfloat16 *)w, x, xs, ys, rows, k, n, round_out, group_rows);
}
}  // namespace

extern "C" {

void stbl_gemv_bf16_n(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows, int n, cudaStream_t st) {
    if (stbl_hb_gemv(y, w, x, xs, rows, k, round_out, group_rows, n, st)) return;  // the output head with BF16 logits (head_bf16.mm)
    if (stbl_hr_gemv(y, w, x, xs, rows, k, round_out, group_rows, n, st)) return;  // STBL_HEAD_ROWS: the head from the drive (core/head_rows.cpp)
    if (n < 1 || n > 8) throw std::runtime_error("stbl_gemv_bf16_n: " + std::to_string(n) + " columns, not 1 to 8");
    gemv_bf16("stbl_gemv_bf16_n", y, rows, w, x, xs, rows, k, round_out, group_rows, n, st);
}
void stbl_gemv_bf16(float *y, const void *w, const float *x, int rows, int k, int round_out, int group_rows, cudaStream_t st) {
    stbl_gemv_bf16_n(y, w, x, (size_t)k, rows, k, round_out, group_rows, 1, st);
}
// Several matrices in one launch: none, so the caller launches each. A launch more takes 1.2 to 1.6 us here (docs/metal.md, section 3.5).
int stbl_gemv_multi(int, int, float *const *, const void *const *, const void *const *, const int *, const int *, const float *, size_t, int, int,
                    cudaStream_t) {
    return 0;
}
void stbl_pf_strided(float *y, const void *w, int wtype, const void *, const float *x, int ldx, int ldy, int rows, int k, int n, int round_out,
                     int group_rows, cudaStream_t st) {
    if (wtype != 1) throw std::runtime_error("stbl_pf_strided: weights of type " + std::to_string(wtype) + ": only BF16, type 1, has a Metal version yet (docs/metal.md)");
    gemv_bf16("stbl_pf_strided", y, ldy, w, x, ldx, rows, k, round_out, group_rows, n, st);
}
// A record of the tree products, stbl_pf_tree: 6 pointers and an int. They have no Metal version, but each prefill makes room for the records.
int stbl_pf_mat_bytes(void) { return 7 * sizeof(void *); }

}  // extern "C"
