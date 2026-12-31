// The embedding's kernels on Metal: those of ops/embed.cu, and k_pf_embed and k_pf_from_bf16 of ops/prefill_attn.cu. embed.mm launches them.
#include "metal/ops/common.h"

struct EmbedArgs {
    device float *h;
    device const bfloat *table;
    int token, dim, hc;
};
kernel void embed(constant EmbedArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= a.dim) return;
    const float v = float(a.table[(size_t)a.token * a.dim + i]);
    for (int j = 0; j < a.hc; j++) a.h[(size_t)j * a.dim + i] = v;
}

// The same, one copy, for a token in device memory
struct EmbedDevArgs {
    device float *h;
    device const bfloat *table;
    device const int *token;
    int dim;
};
kernel void embed_dev(constant EmbedDevArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i < a.dim) a.h[i] = float(a.table[(size_t)*a.token * a.dim + i]);
}

// The values of `in`, for a row that comes from the drive
struct FromBf16Args {
    device float *out;
    device const bfloat *in;
    size_t n;
};
kernel void pf_from_bf16(constant FromBf16Args &a [[buffer(0)]]) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx_x();
    if (i < a.n) a.out[i] = float(a.in[i]);
}

// h[j] = hc copies of the table's row tokens[j] (tokens null: row j): grid (values, position)
struct PfEmbedArgs {
    device float *h;
    device const bfloat *table;
    device const int *tokens;
    int dim, hc;
};
kernel void pf_embed(constant PfEmbedArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x(), j = blockIdx.y;
    if (i >= a.dim) return;
    const size_t row = a.tokens ? a.tokens[j] : j;
    const float v = float(a.table[row * a.dim + i]);
    for (int s = 0; s < a.hc; s++) a.h[((size_t)j * a.hc + s) * a.dim + i] = v;
}
