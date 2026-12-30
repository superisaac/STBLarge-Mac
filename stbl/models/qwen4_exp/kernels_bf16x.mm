// stbl_qw_expert_bf16_gemv of kernels_bf16x.cu on macOS (metal/launch.h). The kernels are in kernels_bf16x.metal.
#include "kernels.h"
#include "metal/launch.h"
#include "models/qwen4_exp/kq_bf16.h"

namespace {
constexpr int kCols = 8;
constexpr MtlKernel k_cols[kCols] = {{"kq_bf16_cols_1"}, {"kq_bf16_cols_2"}, {"kq_bf16_cols_3"}, {"kq_bf16_cols_4"},
                                     {"kq_bf16_cols_5"}, {"kq_bf16_cols_6"}, {"kq_bf16_cols_7"}, {"kq_bf16_cols_8"}};
struct ExpertCols {
    const __nv_bfloat16 *w[kMxBatch];
    const float *x[kMxBatch * kCols];
    float *y[kMxBatch * kCols];
};
}  // namespace

extern "C" {

// One launch for the matrices that have the same number of columns
int stbl_qw_expert_bf16_gemv(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, int round_out,
                             cudaStream_t st) {
    if (n < 1 || n > kMxBatch || rows < 1 || k < 32 || k % 32) return 0;
    for (int j = 0; j < n; j++) {
        if (nc[j] < 0 || nc[j] > kCols) return 0;
        for (int c = 0; c < nc[j]; c++)
            if (const ptrdiff_t o = x[j * kCols + c] - x[j * kCols]; o != (int)o) return 0;  // (the kernel has an int for it)
    }
    for (int cols = 1; cols <= kCols; cols++) {
        ExpertCols m = {};
        int cnt = 0;
        for (int j = 0; j < n; j++) {
            if (nc[j] != cols) continue;
            m.w[cnt] = (const __nv_bfloat16 *)w[j];
            for (int c = 0; c < cols; c++) m.x[cnt * kCols + c] = x[j * kCols + c], m.y[cnt * kCols + c] = y[j * kCols + c];
            cnt++;
        }
        launch(k_cols[cols - 1], dim3(GRID(rows, 8), cnt), 64, 0, st, m, rows, k, round_out);
    }
    return 1;
}

}  // extern "C"
