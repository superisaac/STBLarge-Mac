// The FP8 products with a scale for each block of 128 x 128 of ops/gemv_fp8_b128.cu on macOS (metal/launch.h), as far as Qwen4-35B-A3B's experts need
// them. The kernels are in gemv_fp8_b128.metal.
#include <algorithm>

#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr int kCols = 4, kMats = 16;
constexpr MtlKernel k_act_quant_b128{"act_quant_b128"};
constexpr MtlKernel k_cols[kCols] = {{"gemv_fp8b_cols_1"}, {"gemv_fp8b_cols_2"}, {"gemv_fp8b_cols_3"}, {"gemv_fp8b_cols_4"}};
struct Fp8Cols {
    const uint8_t *w[kMats];
    const uint8_t *x[kMats * kCols];
    float *y[kMats * kCols];
};
}  // namespace

extern "C" {

size_t stbl_qa128_floats(int k) { return (size_t)k / 4 + (size_t)k / 128; }

void stbl_act_quant_b128(float *dst, size_t ds, const float *x, size_t xs, int k, int n, cudaStream_t st) {
    if (k % 128) throw std::runtime_error("stbl_act_quant_b128: columns of " + std::to_string(k) + " values, not a multiple of 128");
    if (n > 0) launch(k_act_quant_b128, dim3(GRID(k / 128, 8), n), 256, 0, st, (uint8_t *)dst, ds, x, xs, k);
}

// dot 0 alone: the sums of dot 1 are those of CUDA's tensor cores, whose order is not documented
int stbl_gemv_fp8b_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, int round_out, int dot,
                        cudaStream_t st) {
    if (dot) throw std::runtime_error("stbl_gemv_fp8b_cols: Metal has no dot " + std::to_string(dot));
    if (k % 512 || rows % 128) return 0;
    // a launch for the matrices that have the same number of columns; the columns of one that has more than 4 go in pieces
    for (int cols = 1; cols <= kCols; cols++) {
        Fp8Cols m = {};
        int cnt = 0;
        auto go = [&] {
            if (cnt) launch(k_cols[cols - 1], dim3(GRID(rows, 8), cnt), 64, 0, st, m, rows, k, round_out);
            cnt = 0;
        };
        for (int j = 0; j < n; j++)
            for (int c0 = 0; c0 < nc[j]; c0 += kCols) {
                if (std::min(nc[j] - c0, kCols) != cols) continue;
                if (cnt == kMats) go();
                m.w[cnt] = (const uint8_t *)w[j];
                for (int c = 0; c < cols; c++) m.x[cnt * kCols + c] = (const uint8_t *)x[j * 8 + c0 + c], m.y[cnt * kCols + c] = y[j * 8 + c0 + c];
                cnt++;
            }
        go();
    }
    return 1;
}

}  // extern "C"
