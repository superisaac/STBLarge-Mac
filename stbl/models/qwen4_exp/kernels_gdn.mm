// Launches the kernels of kernels_gdn.metal: the C functions at the end of kernels_gdn.cu, on macOS (metal/launch.h).
#include "metal/launch.h"
#include "models/qwen4_exp/kq_dense.h"
#include "models/qwen4_exp/kq_dense_dev.h"

namespace {
constexpr MtlKernel k_conv{"kq_gdn_conv"}, k_prep{"kq_gdn_prep"}, k_rec{"kq_gdn_rec"}, k_out{"kq_gdn_out"};
constexpr int kKh = 16, kVh = 32, kHd = 128;  // key heads, value heads, a head's width
}  // namespace

extern "C" {

int stbl_qw_gdn_rec_row(int vh) {
    kq_only(vh == kVh, "stbl_qw_gdn_rec_row");
    return kKh * kHd + kVh * (kHd + 2);
}

void stbl_qw_gdn_conv(float *out, float *ring, const float *x, const uint16_t *w, int n, int pos0, int R, int write, int vh, int mode,
                      cudaStream_t st) {
    kq_only(vh == kVh && mode == kHf, "stbl_qw_gdn_conv");
    if (n > 0) launch(k_conv, (2 * kKh + kVh) * kHd / 256, 256, 0, st, out, ring, x, w, n, pos0, R, write);
}

void stbl_qw_gdn_prep(float *rec, float *qn, const float *qkv, const float *a, const float *b, const uint16_t *A_log,
                      const uint16_t *dt_bias, int n, int vh, int mode, int fma, cudaStream_t st) {
    kq_only(vh == kVh && mode == kHf, "stbl_qw_gdn_prep");  // (its Transformers form fuses nothing, whatever fma says)
    if (n > 0) launch(k_prep, dim3(kKh, n), 64, 0, st, rec, qn, qkv, a, b, A_log, dt_bias);
}

void stbl_qw_gdn_rec(float *S, const float *rec_old, int fold, const float *rec_new, const float *qn, float *o, int n, int commit,
                     int write, int vh, int fma, cudaStream_t st, int lc, int) {
    kq_only(vh == kVh && !fma && lc < 0, "stbl_qw_gdn_rec");  // (a leaf: core/leaf.h)
    if (fold > 0 || n > 0) launch(k_rec, dim3(kVh, kHd / 32), 256, 0, st, S, rec_old, fold, rec_new, qn, o, n, commit, write);
}

void stbl_qw_gdn_out(float *out, const float *o, const float *z, const uint16_t *w, int n, int vh, int mode, cudaStream_t st) {
    kq_only(vh == kVh && mode == kHf, "stbl_qw_gdn_out");
    if (n > 0) launch(k_out, dim3(kVh, n), kHd, 0, st, out, o, z, w);
}

}  // extern "C"
