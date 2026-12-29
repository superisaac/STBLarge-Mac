// Launches the kernels of kernels_ml5_pf.metal (metal/launch.h). CUDA has no stbl_ml5_gemm_mat: its prefill makes these products as its
// decode does. The other functions of kernels_ml5_pf.cu but stbl_ml5_attn_mh and stbl_ml5_idx_score_t are in kernels_ml5.mm.
#include <algorithm>

#include "metal/launch.h"
#include "metal/ops/matrix.h"
#include "metal/stream.h"
#include "models/mistral_large5/kernels.h"

namespace {
constexpr MtlKernel k_gemm_x{"ml5_gemm_x"}, k_gemm_w{"ml5_gemm_w"}, k_gemm_mx{"ml5_gemm_mx"};
constexpr MtlKernel k_gemm[4] = {{"ml5_gemm_1"}, {"ml5_gemm_2"}, {"ml5_gemm_3"}, {"ml5_gemm_4"}};
constexpr MtlKernel k_logits{"ml5_attn_logits"}, k_softmax{"ml5_attn_softmax"};
constexpr MtlKernel k_values[3] = {{"ml5_attn_values_1_1"}, {"ml5_attn_values_1_2"}, {"ml5_attn_values_2_2"}};
constexpr MtlKernel k_score{"ml5_idx_score"}, k_scores[3] = {{"ml5_idx_score_2_1"}, {"ml5_idx_score_4_2"}, {"ml5_idx_score_4_4"}};
constexpr int kAH = 16, kAD = 256, kAKeys = 2048;  // as in kernels_ml5_pf.metal
constexpr int kAttnRows = 32;                      // the most positions at a time: 4 MiB of logits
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

// stbl_ml5_attn on the matrices: only where mat_chain() says that they round as the plain kernels do, and only for queries of BF16 values
extern "C" void stbl_ml5_attn_mh(float *out, const float *q, int ldq, const uint16_t *kv, const int *sel, const int *dv, int topk, int n,
                                 cudaStream_t st) {
    if (topk > kAKeys) throw std::runtime_error("stbl_ml5_attn_mh: top k above 2048");
    for (int j0 = 0; j0 < n; j0 += kAttnRows) {
        const int m = std::min(kAttnRows, n - j0);
        float *o = out + (size_t)j0 * kAH * kAD, *lg = (float *)mtl_scratch(st, (size_t)m * kAH * kAKeys * 4);
        const float *qj = q + (size_t)j0 * ldq;
        const int *sj = sel + (size_t)j0 * topk;
        launch(k_logits, dim3(GRID(topk, 32), m), 128, 0, st, o, lg, qj, ldq, kv, sj, dv, topk, j0);
        launch(k_softmax, dim3(kAH, m), 256, 0, st, o, lg, qj, ldq, kv, sj, dv, topk, j0);
        // tiles of 8 heads x 8 dims, 8 x 16 or 16 x 16: small ones make use of more GPU cores, large ones read less (tried on an M2 Max with 30)
        const int tile = m <= 4 ? 0 : m <= 8 ? 1 : 2;
        launch(k_values[tile], dim3(64 >> tile, m), 32, 0, st, o, lg, qj, ldq, kv, sj, dv, topk, j0);
    }
}

// (With one position it is the memory that limits the scores, and the plain kernel does.)
extern "C" void stbl_ml5_idx_score_t(float *sc, const float *ik, const float *iqq, const float *wq, const int *dv, int j0, int topk, int ctx, int n,
                                     cudaStream_t st) {
    if (n < 2 || ctx < 32 || !mat_chain(st)) return launch(k_score, dim3(GRID(ctx, 128), n), 128, 0, st, sc, ik, iqq, wq, dv, j0, topk, ctx);
    const int w = n < 4 ? 0 : n < 16 ? 1 : 2, keys = w ? 32 : 16, rows = 2 << w;
    launch(k_scores[w], dim3(GRID(ctx, keys), GRID(n, rows)), 32, 0, st, sc, ik, iqq, wq, dv, j0, topk, ctx, n);
}
