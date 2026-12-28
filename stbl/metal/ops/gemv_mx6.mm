// The entry points of ops/gemv_mx6.cu on macOS (metal/launch.h). (stbl_gemv_mx6_r, which only measurements call, has no Metal version.)
#include "metal/ops/gemv.h"
#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_quant_mx6{"quant_mx6"}, k_head_bound_mx6{"head_bound_mx6"};
constexpr MtlKernel k_gemv_mx6[5] = {{"gemv_mx6_1"}, {"gemv_mx6_2"}, {"gemv_mx6_3"}, {"gemv_mx6_4"}, {"gemv_mx6_5"}};

int gemv_mx6(float *y, const void *q6, const float *x, size_t xs, int rows, int all, int k, int n, cudaStream_t st) {
    const int nc = gemv_tile(n, 5);  // (a tile of 7 or 8 takes longer than two of 4)
    launch(k_gemv_mx6[nc - 1], dim3(GRID(rows, 8), GRID(n, nc)), 64, 0, st, y, (const uint8_t *)q6, x, xs, rows, all, k, n);
    return 1;
}
}  // namespace

extern "C" {

size_t stbl_mx6_bytes(int rows, int k) { return (size_t)rows * k * 3 / 4 + (size_t)rows * k / 32; }
void stbl_quant_mx6(void *q6, const void *w, int rows, int k, cudaStream_t st) {
    if (k % 128) throw std::runtime_error("stbl_quant_mx6: rows of " + std::to_string(k) + " values, not a multiple of 128");
    launch(k_quant_mx6, (unsigned)GRID((size_t)rows * k / 128, 8), 256, 0, st, (uint8_t *)q6, (const __nv_bfloat16 *)w, rows, k);
}
void stbl_head_bound_mx6(float *cb, const void *w, const void *q6, int rows, int k, cudaStream_t st) {
    launch(k_head_bound_mx6, GRID(rows, 8), 64, 0, st, cb, (const __nv_bfloat16 *)w, (const uint8_t *)q6, rows, k);
}
// The shapes that these two leave to the caller, by returning 0, are CUDA's.
int stbl_gemv_mx6_n(float *y, const void *q6, const float *x, size_t xs, int rows, int k, int n, cudaStream_t st) {
    if (k % 512 || ((uintptr_t)x & 15) || xs % 4 || n < 1 || n > 8) return 0;
    return gemv_mx6(y, q6, x, xs, rows, rows, k, n, st);
}
int stbl_gemv_mx6_v(float *y, const void *q6, const float *x, int rows, int all, int k, cudaStream_t st) {
    if (k % 512 || ((uintptr_t)x & 15) || rows < 1 || rows > all || (rows != all && rows % 32)) return 0;
    return gemv_mx6(y, q6, x, (size_t)k, rows, all, k, 1, st);
}

}  // extern "C"
