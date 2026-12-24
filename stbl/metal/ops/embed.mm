// An entry point of ops/embed.cu on macOS (metal/launch.h).
#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_embed{"embed"};
}  // namespace

extern "C" void stbl_embed(float *h, const void *table, int token, int dim, int hc, cudaStream_t st) {
    launch(k_embed, GRID(dim, 256), 256, 0, st, h, (const __nv_bfloat16 *)table, token, dim, hc);
}
