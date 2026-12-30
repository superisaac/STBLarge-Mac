// The entry points of ops/router_sigmoid.cu on macOS (metal/launch.h).
#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_sigmoid_to{"sigmoid_to"};
}  // namespace

extern "C" {

void stbl_sigmoid_to(float *h, const float *s, int n, cudaStream_t st) {
    if (stbl_rs_take(h, s, n, st)) return;  // the router's softmax where it is set (router_softmax.mm)
    launch(k_sigmoid_to, GRID(n, 256), 256, 0, st, h, s, n);
}
void stbl_sigmoid(float *s, int n, cudaStream_t st) { stbl_sigmoid_to(s, s, n, st); }

}  // extern "C"
