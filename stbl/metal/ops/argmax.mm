// The entry points of ops/argmax.cu on macOS (metal/launch.h).
#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_argmax_add{"argmax_add"}, k_argmax_final{"argmax_final"};

void argmax(int *out, float *vals, const float *row, const float *bias, int n, float *pv, int *pi, float *pv2, cudaStream_t st) {
    launch(k_argmax_add, 256, 256, 0, st, row, bias, n, pv, pi, pv2);
    launch(k_argmax_final, 1, 256, 0, st, pv, pi, pv2, 256, out, vals);
}
}  // namespace

extern "C" {

void stbl_argmax_add(int *out, const float *row, const float *bias, int n, float *pv, int *pi, cudaStream_t st) {
    argmax(out, nullptr, row, bias, n, pv, pi, nullptr, st);
}
void stbl_argmax2_add(int *out, float *vals, const float *row, const float *bias, int n, float *pv, int *pi, float *pv2, cudaStream_t st) {
    argmax(out, vals, row, bias, n, pv, pi, pv2, st);
}

}  // extern "C"
