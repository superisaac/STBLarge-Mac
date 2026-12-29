// Launches the kernels of kernels_ml5.metal: the C functions at the end of kernels_ml5.cu and of kernels_ml5_pf.cu, on macOS
// (metal/launch.h). Two of the second are in kernels_ml5_pf.mm.
#include <algorithm>

#include "../../kernels.h"  // stbl/kernels.h (not this directory's kernels.h): stbl_pf_strided
#include "metal/launch.h"
#include "metal/ops/matrix.h"
#include "metal/ops/row.h"
#include "metal/stream.h"
#include "models/mistral_large5/kernels.h"

namespace {
constexpr MtlKernel k_mx_weight{"ml5_mx_weight"}, k_write{"ml5_write"}, k_qdq{"ml5_qdq"}, k_act{"ml5_act"},
    k_add{"ml5_add"}, k_gdp_conv{"ml5_gdp_conv"}, k_gdp_prep{"ml5_gdp_prep"}, k_gdp_rec{"ml5_gdp_rec"}, k_gdp_rec_pf{"ml5_gdp_rec_pf"},
    k_gdp_out{"ml5_gdp_out"}, k_kv_write{"ml5_kv_write"}, k_idx_post{"ml5_idx_post"},
    k_idx_hist{"ml5_idx_hist"}, k_idx_count{"ml5_idx_count"}, k_idx_write{"ml5_idx_write"}, k_attn{"ml5_attn"}, k_xsum{"ml5_xsum"},
    k_xpf{"ml5_xpf"}, k_pf_scatter{"ml5_pf_scatter"}, k_xsum_pre{"ml5_xsum_pre"};
constexpr MtlKernel k_xgemv[2] = {{"ml5_xgemv_1"}, {"ml5_xgemv_2"}};
constexpr MtlKernel k_read[2] = {{"ml5_read"}, {"ml5_read_wide"}}, k_layernorm[2] = {{"ml5_layernorm"}, {"ml5_layernorm_wide"}};
constexpr int kH = 24, kK = 128, kV = 64, kC = 16896, kAH = 16, kAD = 256, kID = 128;  // as in kernels_ml5.metal
constexpr int kTopkBlocks = 1024, kTopkWork = 3 * 2048 + 8 + 2 * kTopkBlocks;
constexpr int kTopkRows = 128;  // the most positions at a time: 4 MiB of `work`
}  // namespace

extern "C" {

void stbl_ml5_mx_weight(void *w, const float *qs, int rows, int k, cudaStream_t st) {
    if (k % 32) throw std::runtime_error("stbl_ml5_mx_weight: k not a multiple of 32");
    launch(k_mx_weight, (unsigned)GRID((size_t)rows * k, 256), 256, 0, st, (uint16_t *)w, qs, rows, k);
}
void stbl_ml5_read(float *out, const float *S, Ml5F3 f, const float *w, float eps, int D, int n, cudaStream_t st) {
    launch(k_read[row_wide(D, 256)], n, 256, 0, st, out, S, f, w, eps, D);
}
void stbl_ml5_write(float *S, const float *u, Ml5F3 wr, Ml5F3 ret, int D, int n, cudaStream_t st) {
    launch(k_write, GRID(n * D, 256), 256, 0, st, S, u, wr, ret, D, n);
}
void stbl_ml5_qdq(float *dst, const float *src, int count, cudaStream_t st) {
    if (count % 32) throw std::runtime_error("stbl_ml5_qdq: count not a multiple of 32");
    launch(k_qdq, GRID(count, 256), 256, 0, st, dst, src, count);
}
void stbl_ml5_act(float *dst, int ds, const float *src, int ss, int inter, int cnt, int q, cudaStream_t st) {
    if (inter % 32) throw std::runtime_error("stbl_ml5_act: width not a multiple of 32");
    launch(k_act, GRID(cnt * inter, 256), 256, 0, st, dst, ds, src, ss, inter, cnt, q);
}
void stbl_ml5_gdp_conv(float *out, float *ring, const float *g, int ldg, const float *w, const int *dv, int C, int R, int n,
                       cudaStream_t st) {
    if (C != kC) throw std::runtime_error("stbl_ml5_gdp_conv: unexpected channel count");
    launch(k_gdp_conv, GRID(C, 256), 256, 0, st, out, ring, g, ldg, w, dv, C, R, n);
}
void stbl_ml5_gdp_prep(float *rec0, float *rec1, float *qn, const float *conv, const float *ab, int ldg, const float *A_log,
                       const float *dt_bias, const int *dv, int n, cudaStream_t st) {
    launch(k_gdp_prep, dim3(kH, n), kK, 0, st, rec0, rec1, qn, conv, ab, ldg, A_log, dt_bias, dv);
}
void stbl_ml5_gdp_rec(float *S, const float *rec0, const float *rec1, const float *qn, float *o, const int *dv, int n,
                      cudaStream_t st) {
    launch(k_gdp_rec, dim3(kH, kV / 8), 256, 0, st, S, rec0, rec1, qn, o, dv, n, (const float *)nullptr);
}
void stbl_ml5_gdp_rec_pf(float *S, const float *rec0, const float *rec1, const float *rnew, const float *qn, float *o, const int *dv,
                         int n, cudaStream_t st) {
    launch(k_gdp_rec_pf, dim3(kH, kV / 8), 256, 0, st, S, rec0, rec1, qn, o, dv, n, rnew);
}
void stbl_ml5_gdp_out(float *y, const float *o, const float *z, int ldz, const float *w, float eps, int n, cudaStream_t st) {
    launch(k_gdp_out, dim3(kH, n), kV, 0, st, y, o, z, ldz, w, eps);
}
void stbl_ml5_layernorm(float *out, const float *x, const float *w, const float *b, float eps, int D, int n, cudaStream_t st) {
    launch(k_layernorm[row_wide(D, 256)], n, 256, 0, st, out, x, w, b, eps, D);
}
void stbl_ml5_kv_write(uint16_t *kv, const float *qkv, int ldq, const int *dv, int n, cudaStream_t st) {
    launch(k_kv_write, n, kAD, 0, st, kv, qkv, ldq, dv);
}
void stbl_ml5_idx_post(float *ik, float *iqq, float *wq, const float *iq, const float *ikw, const float *knw, const float *knb,
                       const int *dv, int n, cudaStream_t st) {
    launch(k_idx_post, n, kID, 0, st, ik, iqq, wq, iq, ikw, knw, knb, dv);
}
void stbl_ml5_idx_select(int *sel, float *sc, const float *ik, const float *iqq, const float *wq, const int *dv, int topk, int ctx,
                         int n, cudaStream_t st) {
    stbl_ml5_idx_select_at(sel, sc, ik, iqq, wq, dv, 0, topk, ctx, n, st);
}
void stbl_ml5_idx_select_at(int *sel, float *sc, const float *ik, const float *iqq, const float *wq, const int *dv, int j0, int topk,
                            int ctx, int n, cudaStream_t st) {
    if (ctx <= topk) return;  // never more keys than topk
    if (GRID(ctx, 4096) > kTopkBlocks) throw std::runtime_error("stbl_ml5_idx_select: more than 4194304 positions");
    stbl_ml5_idx_score_t(sc, ik, iqq, wq, dv, j0, topk, ctx, n, st);
    for (int j = 0; j < n; j += kTopkRows) {
        const int m = std::min(kTopkRows, n - j);
        const size_t bytes = (size_t)m * kTopkWork * 4;
        unsigned *work = (unsigned *)mtl_scratch(st, bytes);
        if (cudaError_t e = cudaMemsetAsync(work, 0, bytes, st)) throw std::runtime_error(std::string("stbl_ml5_idx_select: ") + cudaGetErrorString(e));
        const auto run = [&](const MtlKernel &k, int round) {
            launch(k, dim3(GRID(ctx, 4096), m), 1024, 0, st, sel + (size_t)j * topk, sc + (size_t)j * ctx, work, dv, j0 + j, topk, ctx, round);
        };
        for (int round = 0; round < 3; round++) run(k_idx_hist, round);
        run(k_idx_count, 0), run(k_idx_write, 0);
    }
}
void stbl_ml5_attn(float *out, const float *q, int ldq, const uint16_t *kv, const int *sel, const int *dv, int topk, int n,
                   cudaStream_t st) {
    if (topk > 2048) throw std::runtime_error("stbl_ml5_attn: top k above 2048");
    // One launch is faster than the other's three up to some 175 keys for 1 position, 100 for 4 and 60 for 8, on an M2 Max. (While there are fewer
    // keys than its top k, ml5_attn in recipe.cu gives their number for topk.)
    if (topk * (n + 3) >= 700 && mat_chain(st)) return stbl_ml5_attn_mh(out, q, ldq, kv, sel, dv, topk, n, st);
    launch(k_attn, dim3(kAH, n), 256, 0, st, out, q, ldq, kv, sel, dv, topk);
}
void stbl_ml5_xgemv(const Ml5XArgs &a, int nm, int rows, int k, cudaStream_t st) {
    if (k % 32 || nm > kMl5XMats) throw std::runtime_error("stbl_ml5_xgemv: unexpected shape");
    int pairs = 0, ones = 0;  // the matrices' columns two at a time, and the ones that are left
    for (int j = 0; j < nm; j++) {
        if ((uintptr_t)a.w[j] % 4) throw std::runtime_error("stbl_ml5_xgemv: codes that are not at a multiple of 4 bytes");
        pairs += a.nc[j] / 2, ones += a.nc[j] % 2;
    }
    launch(k_xgemv[1], dim3(GRID(rows, 8), pairs), 64, 0, st, a, rows, k);
    launch(k_xgemv[0], dim3(GRID(rows, 8), ones), 64, 0, st, a, rows, k);
}
void stbl_ml5_xsum(float *out, const float *eo, const Ml5SumW &w, int n, int K, int dim, cudaStream_t st) {
    if (n * K > kMl5SumMax) throw std::runtime_error("stbl_ml5_xsum: too many weights");
    launch(k_xsum, GRID(n * dim, 256), 256, 0, st, out, eo, w, n, K, dim);
}
void stbl_ml5_xpf(const Ml5XpfArgs &a, int ne, int widest, int rows, int k, cudaStream_t st) {
    if (k % 32 || ne > kMl5XpfMax) throw std::runtime_error("stbl_ml5_xpf: unexpected shape");
    for (int g = 0; g < ne; g++)
        if ((uintptr_t)a.w[g] % 4) throw std::runtime_error("stbl_ml5_xpf: codes that are not at a multiple of 4 bytes");
    launch(k_xpf, dim3(GRID(rows, 8), GRID(widest, 2), ne), 64, 0, st, a, rows, k);
}
void stbl_ml5_gemm_pf(float *y, const void *w, const float *x, int ldx, int ldy, int rows, int k, int n, cudaStream_t st) {
    stbl_pf_strided(y, w, 1, nullptr, x, ldx, ldy, rows, k, n, 1, 0, st);  // the same products
}
void stbl_ml5_pf_scatter(float *eo, const float *y, const int *yi, const float *wts, int q, int dim, cudaStream_t st) {
    launch(k_pf_scatter, GRID(q * dim, 256), 256, 0, st, eo, y, yi, wts, q, dim);
}
void stbl_ml5_xsum_pre(float *out, const float *eo, int n, int K, int dim, cudaStream_t st) {
    launch(k_xsum_pre, GRID(n * dim, 256), 256, 0, st, out, eo, n, K, dim);
}
void stbl_ml5_add(float *out, const float *a, const float *b, int count, cudaStream_t st) {
    launch(k_add, GRID(count, 256), 256, 0, st, out, a, b, count);
}

}  // extern "C"
