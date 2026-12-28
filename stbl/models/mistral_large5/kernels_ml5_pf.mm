// Launches the kernels of kernels_ml5_pf.metal (metal/launch.h). CUDA has no such entry point: its prefill makes these products as its
// decode does. The other functions of kernels_ml5_pf.cu are in kernels_ml5.mm.
#include <algorithm>

#include "metal/launch.h"
#include "metal/ops/matrix.h"
#include "models/mistral_large5/kernels.h"

namespace {
constexpr MtlKernel k_gemm_x{"ml5_gemm_x"}, k_gemm_w{"ml5_gemm_w"}, k_gemm_mx{"ml5_gemm_mx"};
constexpr MtlKernel k_gemm[4] = {{"ml5_gemm_1"}, {"ml5_gemm_2"}, {"ml5_gemm_3"}, {"ml5_gemm_4"}};
}  // namespace

extern "C" int stbl_ml5_gemm_mat(float *y, const void *w, const void *exps, const float *x, int ldx, int ldy, int rows, int k, int n, void *room,
                                 size_t bytes, cudaStream_t st) {
    if (k % 256 || n < (exps ? kMl5MatColsMx : kMl5MatCols) || !mat_chain(st)) return 0;
    const size_t xb = (size_t)GRID(n, 8) * 8 * k * sizeof(float), tile = (size_t)32 * k * 2;
    if (bytes < xb + tile) return 0;
    float *xl = (float *)room;
    __nv_bfloat16 *wl = (__nv_bfloat16 *)((uint8_t *)room + xb);
    launch(k_gemm_x, (unsigned)GRID((size_t)GRID(n, 8) * 8 * (k / 32), 256), 256, 0, st, xl, x, ldx, k, n);
    // as many rows at a time as have room, in equal shares
    const int tiles = GRID(rows, 32), slices = (int)GRID((size_t)tiles, (bytes - xb) / tile), step = GRID(tiles, slices) * 32;
    for (int r = 0; r < rows; r += step) {
        const int m = std::min(step, rows - r);
        const unsigned grid = (unsigned)GRID((size_t)GRID(m, 32) * 8 * k, 256);
        if (exps) launch(k_gemm_mx, grid, 256, 0, st, wl, (const uint8_t *)w + (size_t)r * k, (const uint8_t *)exps + (size_t)r * (k / 32), m, k);
        else launch(k_gemm_w, grid, 256, 0, st, wl, (const __nv_bfloat16 *)((const uint8_t *)w + (size_t)r * k * 2), m, k);
        launch(k_gemm[3], dim3(n / 32, GRID(m, 32)), 128, 0, st, y + r, xl, wl, ldy, m, k, n, 0);
        if (n % 32) launch(k_gemm[GRID(n % 32, 8) - 1], dim3(1, GRID(m, 32)), 128, 0, st, y + r, xl, wl, ldy, m, k, n, n / 32 * 32);
    }
    return 1;
}
