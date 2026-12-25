// stbl_gemv_mxfp4_cols_split of ops/expert_cols.cu on macOS (metal/launch.h): each matrix a launch, and at most 4 of its columns.
#include <algorithm>

#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_gemv_mxfp4[4] = {{"gemv_mxfp4_1"}, {"gemv_mxfp4_2"}, {"gemv_mxfp4_3"}, {"gemv_mxfp4_4"}};
struct Mxfp4Cols {
    const uint8_t *w, *s;
    const float *x[4];
    float *y[4];
};
}  // namespace

extern "C" {

void stbl_gemv_mxfp4_cols_split(const void *const *w, const void *const *s, const int *ncol, const float *const *x, float *const *y, int n, int rows,
                                int k, cudaStream_t st) {
    if (k % 32) throw std::runtime_error("stbl_gemv_mxfp4_cols_split: rows of " + std::to_string(k) + " values, not a multiple of 32");
    for (int j = 0; j < n; j++)
        for (int c0 = 0; c0 < ncol[j]; c0 += 4) {
            const int nc = std::min(4, ncol[j] - c0);
            Mxfp4Cols m = {(const uint8_t *)w[j], (const uint8_t *)s[j]};
            for (int c = 0; c < nc; c++) m.x[c] = x[j * 8 + c0 + c], m.y[c] = y[j * 8 + c0 + c];  // (8: kCols of ops/expert_cols.cuh)
            launch(k_gemv_mxfp4[nc - 1], GRID(rows, 64), 64, 0, st, m, rows, k);
        }
}

}  // extern "C"
