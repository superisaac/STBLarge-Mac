// Launches the kernels of kernels_ml5_mx.metal: the C functions at the end of kernels_ml5_mx.cu, on macOS (metal/launch.h).
#include "metal/launch.h"
#include "models/mistral_large5/kernels.h"

namespace {
constexpr MtlKernel k_mx_pack{"ml5_mx_pack"};
}  // namespace

extern "C" {

unsigned stbl_ml5_mx_pack(void *codes, void *exps, const void *v, const float *qs, int rows, int k, cudaStream_t st) {
    if (k % 32) throw std::runtime_error("stbl_ml5_mx_pack: k not a multiple of 32");
    auto ck = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("stbl_ml5_mx_pack: ") + cudaGetErrorString(e));
    };
    unsigned *bad;
    ck(cudaMalloc(&bad, 4));
    ck(cudaMemsetAsync(bad, 0, 4, st));
    launch(k_mx_pack, (unsigned)GRID((size_t)rows * k, 256), 256, 0, st, (uint8_t *)codes, (uint8_t *)exps, (const uint16_t *)v, qs, rows, k, bad);
    unsigned h = 0;
    ck(cudaMemcpyAsync(&h, bad, 4, cudaMemcpyDeviceToHost, st));
    ck(cudaStreamSynchronize(st));
    ck(cudaFree(bad));
    return h;
}

}  // extern "C"
