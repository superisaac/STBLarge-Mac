// Qwen4-35B-A3B's prefill on Metal: the one kernel of kernels_nvfp4.cu that its experts in BF16 use. kernels_nvfp4.mm launches it.
#include "models/qwen4_exp/kq_dense_dev.h"

// Row blockIdx.y of src, BF16 values in fp32, into row yi[blockIdx.y] of eo
struct ScatterArgs {
    device ushort *eo;
    device const float *src;
    device const int *yi;
    int width;
};
kernel void kq_nvfp4_scatter(constant ScatterArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * 256 + threadIdx_x();
    if (i < a.width) a.eo[(size_t)a.yi[blockIdx.y] * a.width + i] = as_type<uint>(a.src[(size_t)blockIdx.y * a.width + i]) >> 16;
}
