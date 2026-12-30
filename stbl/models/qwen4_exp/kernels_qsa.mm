// Launches the kernels of kernels_qsa.metal: the C functions at the end of kernels_qsa.cu, on macOS (metal/launch.h).
#include "metal/launch.h"
#include "models/qwen4_exp/kq_dense.h"
#include "models/qwen4_exp/kq_dense_dev.h"

namespace {
constexpr MtlKernel k_qk_post{"kq_qk_post"}, k_kv_write{"kq_kv_write"}, k_idx_post{"kq_idx_post"}, k_idx_pool{"kq_idx_pool"},
    k_idx_score{"kq_idx_score"}, k_idx_select{"kq_idx_select"}, k_qsa_sdpa{"kq_qsa_sdpa"};
constexpr int kQh = 16, kKvh = 2, kHd = 256;  // the query heads, those of the keys and values, and a head's width
constexpr int kIh = 4, kId = 128;             // the indexer's heads and their width
static_assert(kSelCap == KQ_SEL_CAP, "the rows of sel");
}  // namespace

extern "C" {

void stbl_qw_qk_post(float *q, float *gate, float *k, const float *qraw, const float *kraw, const uint16_t *qn_w, const uint16_t *kn_w,
                     const float *cs, int pos0, int n, int qh, int mode, cudaStream_t st, int lc, int) {
    kq_only(qh == kQh && mode == kHfSdpa && lc < 0, "stbl_qw_qk_post");  // (lc: a leaf, core/leaf.h)
    if (n > 0) launch(k_qk_post, dim3(kQh + kKvh, n), kHd, 0, st, q, gate, k, qraw, kraw, qn_w, kn_w, cs, pos0);
}

void stbl_qw_kv_write(void *kc, void *vc, const float *k, const float *v, int pos0, int n, int kv_fp8, int, cudaStream_t st) {
    kq_only(!kv_fp8, "stbl_qw_kv_write");
    if (n > 0) launch(k_kv_write, n * kKvh, kHd, 0, st, (uint16_t *)kc, (uint16_t *)vc, k, v, pos0);
}

void stbl_qw_idx_post(float *iq, void *ik, const float *qkraw, const uint16_t *qn_w, const float *cs, int pos0, int n, int mode,
                      cudaStream_t st, int lc, int) {
    kq_only(!mode && lc < 0, "stbl_qw_idx_post");
    if (n > 0) launch(k_idx_post, dim3(kIh + 1, n), kId, 0, st, iq, (uint16_t *)ik, qkraw, qn_w, cs, pos0);
}

void stbl_qw_idx_pool(float *gk, const void *ik, const uint16_t *norm_w, const float *cs, int g0, int count, int mode, cudaStream_t st) {
    kq_only(!mode, "stbl_qw_idx_pool");
    if (count > 0) launch(k_idx_pool, count, kId, 0, st, gk, (const uint16_t *)ik, norm_w, cs, g0);
}

void stbl_qw_idx_select(int *sel, int *nsel, float *score, int gcap, const float *iq, const float *gk, int pos0, int n, int ctx_cap,
                        int form, cudaStream_t st, int lc, int) {
    kq_only(!form && lc < 0, "stbl_qw_idx_select");
    if (n <= 0) return;
    const int groups = (pos0 + n) / 4;  // those of the last position
    if (ctx_cap != kSelCap) throw std::runtime_error("stbl_qw_idx_select: the rows of sel hold KQ_SEL_CAP tokens");
    if (groups > 512) {
        if (!score || gcap < groups) throw std::runtime_error("stbl_qw_idx_select: the score scratch holds fewer groups than are visible");
        launch(k_idx_score, dim3(GRID(groups, 8), n), 256, 0, st, score, iq, gk, pos0, gcap);
    }
    launch(k_idx_select, n, 1024, 0, st, sel, nsel, (const float *)score, pos0, gcap);
}

void stbl_qw_qsa_attn(float *o, const float *q, const float *gate, const void *kc, const void *vc, const int *sel, const int *nsel,
                      int pos0, int n, int qh, int kv_fp8, int mode, int splits, int, float *, cudaStream_t st, int lc, int) {
    kq_only(qh == kQh && !kv_fp8 && mode == kHfSdpa && !splits && lc < 0, "stbl_qw_qsa_attn");
    if (n > 0) launch(k_qsa_sdpa, dim3(kQh, n), kHd, 0, st, o, q, gate, (const uint16_t *)kc, (const uint16_t *)vc, sel, nsel, pos0);
}

}  // extern "C"
