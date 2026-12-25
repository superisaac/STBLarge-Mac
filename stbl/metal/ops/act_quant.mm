// The FP8 entry points of ops/act_quant.cu on macOS (metal/launch.h).
#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_act_quant_fp8{"act_quant_fp8"};
}  // namespace

extern "C" {

void stbl_act_quant_fp8(float *x, int n, cudaStream_t st) { stbl_act_quant_fp8_to(x, x, n, st); }
void stbl_act_quant_fp8_to(float *dst, const float *src, int n, cudaStream_t st) {
    launch(k_act_quant_fp8, GRID(n / 32, 8), 256, 0, st, dst, src, n / 32);
}

}  // extern "C"
