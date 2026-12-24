// The entry points of ops/gemv_bf16.cu and ops/gemv_n.cu for BF16 matrices, on macOS (metal/launch.h).
#include "core/head_rows.h"
#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_gemv_bf16[8] = {{"gemv_bf16_1"}, {"gemv_bf16_2"}, {"gemv_bf16_3"}, {"gemv_bf16_4"},
                                      {"gemv_bf16_5"}, {"gemv_bf16_6"}, {"gemv_bf16_7"}, {"gemv_bf16_8"}};
}  // namespace

extern "C" {

void stbl_gemv_bf16_n(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows, int n, cudaStream_t st) {
    // (CUDA's asks ops/head_bf16.cu here too: that head has no Metal version, and stbl_hb_open, which turns it on, throws.)
    if (stbl_hr_gemv(y, w, x, xs, rows, k, round_out, group_rows, n, st)) return;  // STBL_HEAD_ROWS: the head from the drive (core/head_rows.cpp)
    if (n < 1 || n > 8) throw std::runtime_error("stbl_gemv_bf16_n: " + std::to_string(n) + " columns, not 1 to 8");
    if (k % 32) throw std::runtime_error("stbl_gemv_bf16_n: rows of " + std::to_string(k) + " values, not a multiple of 32: no Metal version yet (docs/metal.md)");
    launch(k_gemv_bf16[n - 1], GRID(rows, 8), 64, 0, st, y, (const __nv_bfloat16 *)w, x, xs, rows, k, round_out, group_rows);
}
void stbl_gemv_bf16(float *y, const void *w, const float *x, int rows, int k, int round_out, int group_rows, cudaStream_t st) {
    stbl_gemv_bf16_n(y, w, x, (size_t)k, rows, k, round_out, group_rows, 1, st);
}
// Several matrices in one launch: none, so the caller launches each. A launch more takes 1.2 to 1.6 us here (docs/metal.md, section 3.5).
int stbl_gemv_multi(int, int, float *const *, const void *const *, const void *const *, const int *, const int *, const float *, size_t, int, int,
                    cudaStream_t) {
    return 0;
}

}  // extern "C"
