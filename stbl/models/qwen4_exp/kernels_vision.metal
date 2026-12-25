// The image rows of a sequence on Metal: kv_embed_rows of kernels_vision.cu, which NemoChonk-Nano's images take too
// (models/mistral_large5/vision.h). The kernels of Qwen's own vision tower are not ported.
#include "metal/ops/common.h"

// the rows r of X, hc copies each, from the BF16 features src [n][dim]
struct EmbedRowsArgs {
    device float *X;
    device const bfloat *src;
    int n, dim, hc;
};
kernel void kv_embed_rows(constant EmbedRowsArgs &a [[buffer(0)]]) {
    const uint i = blockIdx.x * 256 + threadIdx_x(), dim = a.dim;
    if (i >= a.n * dim) return;
    const uint r = i / dim, c = i % dim;
    const float v = float(a.src[i]);
    for (int k = 0; k < a.hc; k++) a.X[((size_t)r * a.hc + k) * dim + c] = v;
}
