// Launches the kernels of kernels_ple.metal: the C functions at the end of kernels_ple.cu, on macOS (metal/launch.h).
#include "metal/launch.h"
#include "models/qwen4_exp/kq_dense.h"
#include "models/qwen4_exp/kq_dense_dev.h"

#include <math.h>
#include <algorithm>

namespace {
constexpr MtlKernel k_gate{"kq_ple_gate"}, k_conv{"kq_ple_conv"}, k_ngram_bf16{"kq_ngram_bf16"}, k_ngram_fp8{"kq_ngram_fp8"};
constexpr int kSpan = 9;  // the convolution looks back so many positions
}  // namespace

extern "C" {

void stbl_qw_ple(float *X, float *key, const float *val, const uint16_t *knorm, const uint16_t *qnorm, const uint16_t *unorm,
                 const uint16_t *conv_w, float *ring, int R, int pos0, int n, int write, int dim, int mode, cudaStream_t st, int lc, int) {
    kq_only(dim == kDim && mode == kHf && lc < 0, "stbl_qw_ple");  // (lc: a leaf, core/leaf.h)
    if (!write || R <= kSpan) throw std::runtime_error("stbl_qw_ple: the update writes its normed values into a ring of over 9 rows");
    const float inv = 1.f / sqrtf((float)kDim);
    // so many positions at a time that their rows in the ring are not those that the first of them looks back to
    for (int j = 0, cnt; j < n; j += cnt) {
        cnt = std::min(n - j, R - kSpan);
        float *x = X + (size_t)j * kHc * kDim, *v = key + (size_t)j * kHc * kDim;
        launch(k_gate, dim3(kHc, cnt), 256, 0, st, x, v, val + (size_t)j * kDim, knorm, qnorm, unorm, ring, R, pos0 + j, inv);
        launch(k_conv, dim3(kHc * kDim / 256, cnt), 256, 0, st, x, v, conv_w, ring, R, pos0 + j);
    }
}

void stbl_qw_ngram_bf16(float *e, const uint16_t *rows, int n, int dim, cudaStream_t st) {
    kq_only(dim == kDim, "stbl_qw_ngram_bf16");
    if (n > 0) launch(k_ngram_bf16, n * (kDim / 256), 256, 0, st, e, rows);
}

void stbl_qw_ngram_fp8(float *e, const uint8_t *rows, float scale, int n, int dim, cudaStream_t st) {
    kq_only(dim == kDim, "stbl_qw_ngram_fp8");
    if (n > 0) launch(k_ngram_fp8, n * (kDim / 256), 256, 0, st, e, rows, scale);
}

}  // extern "C"
