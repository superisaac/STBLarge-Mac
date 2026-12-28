// Launches the kernels of kernels_ml5_mx.metal: the C functions at the end of kernels_ml5_mx.cu, on macOS (metal/launch.h).
#include "metal/launch.h"
#include "metal/ops/gemv.h"
#include "models/mistral_large5/kernels.h"

namespace {
constexpr MtlKernel k_mx_pack{"ml5_mx_pack"}, k_mx_gemv_s{"ml5_mx_gemv_strided"};
constexpr MtlKernel k_mx_gemv[8] = {{"ml5_mx_gemv_1"}, {"ml5_mx_gemv_2"}, {"ml5_mx_gemv_3"}, {"ml5_mx_gemv_4"},
                                    {"ml5_mx_gemv_5"}, {"ml5_mx_gemv_6"}, {"ml5_mx_gemv_7"}, {"ml5_mx_gemv_8"}};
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
void stbl_ml5_mx_gemv(float *y, const void *w, const void *exps, const float *x, int rows, int k, int n, cudaStream_t st) {
    if (k % 32 || n < 1 || n > 8) throw std::runtime_error("stbl_ml5_mx_gemv: unexpected shape");
    stbl_ml5_mx_gemm_pf(y, w, exps, x, k, rows, rows, k, n, st);
}
void stbl_ml5_mx_gemv_strided(float *y, const void *w, const void *exps, const float *x, int rows, int k, int n, cudaStream_t st) {
    if (k % 32 || n < 1 || n > 8) throw std::runtime_error("stbl_ml5_mx_gemv_strided: unexpected shape");
    launch(k_mx_gemv_s, GRID(rows, 8), 256, 0, st, y, (const uint8_t *)w, (const uint8_t *)exps, x, rows, k, n);
}
void stbl_ml5_mx_gemm_pf(float *y, const void *w, const void *exps, const float *x, int ldx, int ldy, int rows, int k, int n,
                         cudaStream_t st) {
    if (k % 32) throw std::runtime_error("stbl_ml5_mx_gemm_pf: k not a multiple of 32");
    const int nc = gemv_tile(n);
    launch(k_mx_gemv[nc - 1], dim3(GRID(rows, 8), GRID(n, nc)), 64, 0, st, y, (const uint8_t *)w, (const uint8_t *)exps, x, ldx, ldy, rows, k, n);
}

}  // extern "C"
