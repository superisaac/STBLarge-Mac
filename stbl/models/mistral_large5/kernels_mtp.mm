// Launches the kernel of kernels_mtp.metal: the C functions at the end of kernels_mtp.cu, on macOS (metal/launch.h).
#include "metal/launch.h"
#include "models/mistral_large5/kernels.h"

namespace {
constexpr MtlKernel k_rmsn{"ml5_rmsn"};
constexpr int kPer = 16;  // the kernel's: values of a row for each of its 256 threads
}  // namespace

extern "C" {

void stbl_ml5_rmsn(float *out, int ldo, const float *x, int ldx, const float *w, float eps, int D, int n, int rin, cudaStream_t st) {
    if (D > 256 * kPer) throw std::runtime_error("stbl_ml5_rmsn: row too wide");
    launch(k_rmsn, n, 256, 0, st, out, ldo, (float *)nullptr, x, ldx, (const float *)nullptr, (const float *)nullptr, w, eps, D, rin);
}
void stbl_ml5_add_rmsn(float *out, float *res, const float *a, const float *b, const float *c, const float *w, float eps, int D, int n, int rin,
                       cudaStream_t st) {
    if (D > 256 * kPer) throw std::runtime_error("stbl_ml5_add_rmsn: row too wide");
    launch(k_rmsn, n, 256, 0, st, out, D, res, a, D, b, c, w, eps, D, rin);
}

}  // extern "C"
