// The entry points of ops/draft_screen.cu on macOS (metal/launch.h), for an MXFP6 copy of the output head.
#include "kernels.h"
#include "metal/launch.h"
#include "ops/head_screen.cuh"

namespace {
constexpr MtlKernel k_quant_mx4{"quant_mx4"}, k_ds_bound{"ds_bound"}, k_ds_lo{"ds_lo"}, k_ds_select{"ds_select"}, k_ds_rows{"ds_rows"},
    k_ds_reduce{"ds_reduce"};

void only_mx6(const char *name, const void *scale) {
    if (scale) throw std::runtime_error(std::string(name) + ": the FP8 copy of an output head (STBL_HEAD_MX6 below 2) has no Metal version yet (docs/metal.md)");
}
}  // namespace

extern "C" {

void stbl_quant_mx4(void *codes, void *s4, const void *q, const void *scale, int rows, int k, cudaStream_t st) {
    only_mx6("stbl_quant_mx4", scale);
    launch(k_quant_mx4, (unsigned)GRID((size_t)rows * (k / 32), 8), 256, 0, st, (uint8_t *)codes, (uint8_t *)s4, (const uint8_t *)q, rows, k);
}
void stbl_ds_bound(float *cb, const void *q, const void *scale, const void *codes, const void *s4, int rows, int k, cudaStream_t st) {
    only_mx6("stbl_ds_bound", scale);
    launch(k_ds_bound, GRID(rows, 8), 64, 0, st, cb, (const uint8_t *)q, (const uint8_t *)codes, (const uint8_t *)s4, rows, k);
}
size_t stbl_ds_screen_scratch(int cap) { return (size_t)(2 * kScreenParts + 2 * cap) * 4 + 256; }
void stbl_ds_screen(int *out, float *vals, int *count, const float *a, const float *bias, const float *cb, const void *w, const void *scale,
                    const float *x, const float *xnorm, float c, int rows, int k, int cap, void *scratch, cudaStream_t st) {
    only_mx6("stbl_ds_screen", scale);
    stbl_ds_screen_v(out, vals, count, a, bias, cb, w, x, xnorm, c, rows, rows, k, cap, scratch, st);
}
void stbl_ds_screen_v(int *out, float *vals, int *count, const float *a, const float *bias, const float *cb, const void *q6, const float *x,
                      const float *xnorm, float c, int rows, int all, int k, int cap, void *scratch, cudaStream_t st) {
    float *part = (float *)scratch, *val = part + 2 * kScreenParts;  // (core/leaf.cu reads val and cand here too)
    int *cand = (int *)(val + cap);
    cudaMemsetAsync(count, 0, sizeof(int), st);
    launch(k_ds_lo, kScreenParts, 256, 0, st, part, a, bias, cb, xnorm, c, rows);
    launch(k_ds_select, kScreenParts, 256, 0, st, cand, count, part, kScreenParts, a, bias, cb, xnorm, c, rows, cap);
    launch(k_ds_rows, 32, 256, 0, st, val, (const uint8_t *)q6, all, x, bias, k, cand, count, cap);
    launch(k_ds_reduce, 1, 256, 0, st, out, vals, val, cand, count, cap);
}

}  // extern "C"
