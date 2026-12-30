// stbl_swiglu2_bf16 of ops/swiglu_bf16.cu on macOS (metal/launch.h).
#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_swiglu2{"swiglu2_bf16"};
}  // namespace

extern "C" {

void stbl_swiglu2_bf16(float *mid, const float *gu, int cnt, int inter, float limit, cudaStream_t st) {
    if (cnt > 0) launch(k_swiglu2, dim3(GRID(inter, 256), cnt), 256, 0, st, mid, gu, inter, limit);
}

}  // extern "C"
