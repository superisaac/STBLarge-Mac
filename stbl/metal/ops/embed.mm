// The embedding's entry points, of ops/embed.cu and ops/prefill_attn.cu, on macOS (metal/launch.h).
#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_embed{"embed"}, k_embed_dev{"embed_dev"}, k_pf_embed{"pf_embed"}, k_from_bf16{"pf_from_bf16"};
}  // namespace

extern "C" {

void stbl_embed_dev(float *h, const void *table, const int *token, int dim, cudaStream_t st) {
    launch(k_embed_dev, GRID(dim, 256), 256, 0, st, h, (const __nv_bfloat16 *)table, token, dim);
}
void stbl_embed(float *h, const void *table, int token, int dim, int hc, cudaStream_t st) {
    launch(k_embed, GRID(dim, 256), 256, 0, st, h, (const __nv_bfloat16 *)table, token, dim, hc);
}
void stbl_pf_embed(float *h, const void *table, const int *tokens, int dim, int hc, int n, cudaStream_t st) {
    launch(k_pf_embed, dim3(GRID(dim, 256), n), 256, 0, st, h, (const __nv_bfloat16 *)table, tokens, dim, hc);
}
void stbl_bf16_to_f32_async(float *out, const void *in, size_t n, cudaStream_t st) {
    launch(k_from_bf16, (unsigned)GRID(n, 256), 256, 0, st, out, (const __nv_bfloat16 *)in, n);
}

}  // extern "C"
