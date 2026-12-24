// The entry points of ops/router_sigmoid.cu on macOS (metal/launch.h). CUDA's ask ops/router_softmax.cu first (stbl_rs_take): it has no
// Metal version, and stbl_router_softmax_set, which turns it on, throws.
#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_sigmoid_to{"sigmoid_to"};
}  // namespace

extern "C" {

void stbl_sigmoid_to(float *h, const float *s, int n, cudaStream_t st) { launch(k_sigmoid_to, GRID(n, 256), 256, 0, st, h, s, n); }
void stbl_sigmoid(float *s, int n, cudaStream_t st) { stbl_sigmoid_to(s, s, n, st); }

}  // extern "C"
