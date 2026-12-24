// The kernel of ops/embed.cu on Metal. embed.mm launches it.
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
