// Launches the kernel of kernels_vision.metal (metal/launch.h).
#include "metal/launch.h"
#include "models/qwen4_exp/vision.h"

namespace {
constexpr MtlKernel k_embed_rows{"kv_embed_rows"};
}  // namespace

extern "C" void stbl_qv_embed_rows(float *X, const uint16_t *src, int n, int dim, int hc, cudaStream_t st) {
    if (n <= 0) return;
    launch(k_embed_rows, dim3((unsigned)GRID((size_t)n * dim, 256)), 256, 0, st, X, (const __nv_bfloat16 *)src, n, dim, hc);
}
