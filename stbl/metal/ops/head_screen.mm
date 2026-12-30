// The entry points of ops/head_screen.cu on macOS (metal/launch.h). (stbl_head_bound, for an FP8 copy of the head, has no Metal version yet: by
// default the engine makes the MXFP6 copy, gemv_mx6.mm.)
#include "core/head_rows.h"
#include "kernels.h"
#include "metal/launch.h"
#include "ops/head_screen.cuh"

namespace {
constexpr MtlKernel k_norm_ru{"norm_ru"}, k_screen_lo{"screen_lo"}, k_screen_select{"screen_select"}, k_screen_rows{"screen_rows"},
    k_screen_reduce{"screen_reduce"};
}  // namespace

extern "C" {

size_t stbl_head_screen_scratch(int n, int cap) { return (size_t)n * (2 * cap * 4 + kScreenParts * 4 + 8) + 256; }
void stbl_head_screen(int *out, const float *z, const float *cb, const void *w, const float *x, int rows, int k, int n, int cap, void *scratch,
                      cudaStream_t st) {
    if (stbl_hb_screen(out, z, cb, w, x, rows, k, n, cap, scratch, st)) return;  // the output head with BF16 logits (head_bf16.mm)
    if (stbl_hr_screen(out, z, cb, w, x, rows, k, n, cap, scratch, st)) return;  // STBL_HEAD_ROWS: the rows from the drive (core/head_rows.cpp)
    int *count, *cand;
    float *val;
    stbl_head_screen_sel(z, cb, x, rows, k, n, cap, scratch, st, &count, &cand, &val);
    stbl_head_screen_fin(out, val, w, x, k, cand, cand, count, n, cap, st);
}
void stbl_norm_ru(float *out, const float *x, int n, int k, cudaStream_t st) { launch(k_norm_ru, n, 256, 0, st, out, x, k); }
void stbl_head_screen_sel(const float *z, const float *cb, const float *x, int rows, int k, int n, int cap, void *scratch, cudaStream_t st,
                          int **count_out, int **cand_out, float **val_out) {
    float *part = (float *)scratch;
    float *xn = (float *)(part + (size_t)n * kScreenParts), *val = xn + n;
    int *count = (int *)(val + (size_t)n * cap), *cand = count + n;
    cudaMemsetAsync(count, 0, n * sizeof(int), st);
    stbl_norm_ru(xn, x, n, k, st);
    launch(k_screen_lo, dim3(kScreenParts, n), 256, 0, st, part, z, cb, xn, rows);
    launch(k_screen_select, dim3(kScreenParts, n), 256, 0, st, cand, count, part, kScreenParts, z, cb, xn, rows, cap);
    *count_out = count, *cand_out = cand, *val_out = val;
}
void stbl_head_screen_fin(int *out, float *val, const void *w, const float *x, int k, const int *cand_w, const int *cand, const int *count, int n,
                          int cap, cudaStream_t st) {
    if (k % 32) throw std::runtime_error("stbl_head_screen_fin: rows of " + std::to_string(k) + " values, not a multiple of 32");
    launch(k_screen_rows, dim3(32, n), 256, 0, st, val, (const __nv_bfloat16 *)w, x, k, cand_w, count, cap);
    launch(k_screen_reduce, n, 256, 0, st, out, val, cand, count, cap);
}

}  // extern "C"
