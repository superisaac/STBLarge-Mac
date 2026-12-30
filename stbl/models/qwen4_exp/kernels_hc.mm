// Launches the kernels of kernels_hc.metal: the C functions at the end of kernels_hc.cu, on macOS (metal/launch.h).
#include "metal/launch.h"
#include "models/qwen4_exp/kq_dense.h"
#include "models/qwen4_exp/kq_dense_dev.h"

namespace {
constexpr MtlKernel k_norm{"kq_hc_norm"}, k_lowrank_act{"kq_hc_lowrank_act"}, k_mix{"kq_hc_mix"}, k_combine{"kq_hc_combine"},
    k_combine_norm{"kq_hc_combine_norm"};
constexpr int kBlocks = kDim / 256;  // of 256 columns
}  // namespace

extern "C" {

void stbl_qw_hc_norm(float *N, const float *X, const uint16_t *w, int n, int dim, int mode, cudaStream_t st) {
    kq_only(dim == kDim && mode == kHf, "stbl_qw_hc_norm");
    if (n > 0) launch(k_norm, dim3(kHc, n), 256, 0, st, N, X, w);
}

void stbl_qw_hc_lowrank_act(float *a, const float *d, int n, int lowrank, int mode, cudaStream_t st) {
    kq_only(mode == kHf, "stbl_qw_hc_lowrank_act");
    if (n > 0) launch(k_lowrank_act, GRID(n * lowrank, 256), 256, 0, st, a, d, n * lowrank);
}

void stbl_qw_hc_mix(float *x, float *inj, const float *N, const float *G, const float *injl, int n, int dim, int mode, cudaStream_t st) {
    kq_only(dim == kDim && mode == kHf, "stbl_qw_hc_mix");
    if (n > 0) launch(k_mix, dim3(kBlocks, n), 256, 0, st, x, inj, N, G, injl);
}

void stbl_qw_hc_combine(float *Xo, const float *X, const float *o, const float *inj, int n, int dim, int mode, cudaStream_t st) {
    kq_only(dim == kDim && mode == kWbHfTwo, "stbl_qw_hc_combine");
    if (n > 0) launch(k_combine, dim3(kBlocks, kHc, n), 256, 0, st, Xo, X, o, inj);
}

// (fma: a choice of the 4-bit checkpoint's form alone)
void stbl_qw_hc_combine_norm(float *Xo, float *N, const float *X, const float *o, const float *inj, const uint16_t *w, int n,
                             int dim, int mode, int, cudaStream_t st) {
    kq_only(dim == kDim && mode == kWbHfTwo, "stbl_qw_hc_combine_norm");
    if (n > 0) launch(k_combine_norm, dim3(kHc, n), 256, 0, st, Xo, N, X, o, inj, w);
}

}  // extern "C"
