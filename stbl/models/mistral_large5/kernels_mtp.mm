// Launches the kernel of kernels_mtp.metal: the C functions at the end of kernels_mtp.cu, on macOS (metal/launch.h).
#include "metal/launch.h"
#include "metal/ops/row.h"
#include "models/mistral_large5/kernels.h"

namespace {
constexpr int kPer = 16;  // CUDA's: values of a row for each of its 256 threads
const MtlKernel &rmsn_of(int D) {
    static constexpr MtlKernel narrow{"ml5_rmsn_narrow"}, row{"ml5_rmsn"}, wide{"ml5_rmsn_wide"};
    return D <= 4 * 256 ? narrow : row_wide(D, 256) ? wide : row;
}
}  // namespace

extern "C" {

void stbl_ml5_rmsn(float *out, int ldo, const float *x, int ldx, const float *w, float eps, int D, int n, int rin, cudaStream_t st) {
    if (D > 256 * kPer) throw std::runtime_error("stbl_ml5_rmsn: row too wide");
    launch(rmsn_of(D), n, 256, 0, st, out, ldo, (float *)nullptr, x, ldx, (const float *)nullptr, (const float *)nullptr, w, eps, D, rin);
}
void stbl_ml5_add_rmsn(float *out, float *res, const float *a, const float *b, const float *c, const float *w, float eps, int D, int n, int rin,
                       cudaStream_t st) {
    if (D > 256 * kPer) throw std::runtime_error("stbl_ml5_add_rmsn: row too wide");
    launch(rmsn_of(D), n, 256, 0, st, out, D, res, a, D, b, c, w, eps, D, rin);
}

}  // extern "C"
