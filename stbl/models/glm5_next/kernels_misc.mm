// stbl_glm_swiglu_q of kernels_misc.cu on macOS (metal/launch.h), which Qwen4-35B-A3B's FP8 experts use too
#include "metal/launch.h"
#include "models/glm5_next/kernels.h"

namespace {
constexpr MtlKernel k_swiglu_q{"glm_swiglu_q"};
}  // namespace

extern "C" {

void stbl_glm_swiglu_q(float *mid, const float *g, const float *u, size_t ld, int cnt, int inter, float limit, cudaStream_t st) {
    if (inter % 128) throw std::runtime_error("stbl_glm_swiglu_q: rows of " + std::to_string(inter) + " values, not a multiple of 128");
    if (cnt > 0) launch(k_swiglu_q, dim3(GRID(inter / 128, 8), cnt), 256, 0, st, (uint8_t *)mid, g, u, ld, inter, limit);
}

}  // extern "C"
