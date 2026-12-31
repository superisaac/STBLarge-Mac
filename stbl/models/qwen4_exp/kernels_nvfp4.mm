// Launches the kernel of kernels_nvfp4.metal: a C function of kernels_nvfp4.cu, on macOS (metal/launch.h).
#include "metal/launch.h"
#include "models/qwen4_exp/kq_nvfp4.h"

namespace {
constexpr MtlKernel k_scatter{"kq_nvfp4_scatter"};
}  // namespace

extern "C" {

void stbl_qw_nvfp4_scatter(uint16_t *eo, const float *src, const int *yi, int q, int width, cudaStream_t st) {
    if (q > 0) launch(k_scatter, dim3(GRID(width, 256), q), 256, 0, st, eo, src, yi, width);
}

}  // extern "C"
