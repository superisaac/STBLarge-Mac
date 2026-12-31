// The entry points of kernels_misc.cu on macOS (metal/launch.h). The kernels are in kernels_misc.metal.
#include "metal/launch.h"
#include "models/qwen4_exp/kq_dense.h"
#include "models/qwen4_exp/kq_dense_dev.h"

namespace {
constexpr MtlKernel k_rms1p{"kq_rms1p"}, k_shared_act{"kq_shared_act"}, k_shared_gate{"kq_shared_gate"};
}  // namespace

extern "C" {

void stbl_qw_rms1p(float *out, const float *x, const uint16_t *w, int rows, int dim, int mode, cudaStream_t st) {
    kq_only(mode == kHf, "stbl_qw_rms1p");
    if (rows > 0) launch(k_rms1p, rows, 256, 0, st, out, x, w, dim);
}

void stbl_qw_shared_act(float *mid, const float *g, const float *u, int n, int inter, int mode, cudaStream_t st) {
    kq_only(mode == kHf, "stbl_qw_shared_act");
    if (n > 0) launch(k_shared_act, GRID(n * inter, 256), 256, 0, st, mid, g, u, n * inter);
}

void stbl_qw_shared_gate(float *out, const float *sh, const float *sg, int n, int dim, int mode, cudaStream_t st) {
    kq_only(dim == kDim && mode == kHf, "stbl_qw_shared_gate");
    if (n > 0) launch(k_shared_gate, dim3(kDim / 256, n), 256, 0, st, out, sh, sg);
}

// The sizes that the Metal kernels are made for are Qwen4-35B-A3B's.
int stbl_qw_shape_ok(int dim, int lk_heads, int lv_heads, int lhd, int heads, int kv_heads, int hd) {
    return dim == kDim && lk_heads == 16 && lv_heads == 32 && lhd == 128 && heads == 16 && kv_heads == 2 && hd == 256;
}

}  // extern "C"
