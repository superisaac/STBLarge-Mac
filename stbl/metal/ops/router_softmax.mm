// The entry points of ops/router_softmax.cu on macOS (metal/launch.h): the streams whose router takes the softmax in place of the sigmoid.
#include <algorithm>

#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_softmax{"route_softmax"};
constexpr int kExperts = 256, kStreams = 8;  // (models with the softmax open at once)
cudaStream_t g_rs[kStreams];
int g_rs_n = 0;  // none: off
}  // namespace

extern "C" {

void stbl_router_softmax_set(cudaStream_t st, int E, int variant) {
    if (variant && (E != kExperts || variant != STBL_RS_TORCH))
        throw std::runtime_error("stbl_router_softmax_set: " + std::to_string(E) + " experts, variant " + std::to_string(variant) + ": Metal has torch's softmax over " +
                                 std::to_string(kExperts) + " alone");
    int i = 0;
    while (i < g_rs_n && g_rs[i] != st) i++;
    if (!variant) {
        if (i < g_rs_n) g_rs[i] = g_rs[--g_rs_n];
        return;
    }
    if (i < g_rs_n) return;
    if (g_rs_n == kStreams) throw std::runtime_error("stbl_router_softmax_set: more than " + std::to_string(kStreams) + " streams");
    g_rs[g_rs_n++] = st;
}

int stbl_rs_take(float *h, const float *s, int n, cudaStream_t st) {
    if (std::find(g_rs, g_rs + g_rs_n, st) == g_rs + g_rs_n) return 0;  // another model's router: its own score function
    if (n % kExperts) throw std::runtime_error("router softmax: " + std::to_string(n) + " values, not rows of " + std::to_string(kExperts));
    const int rows = n / kExperts;
    launch(k_softmax, GRID(rows, 8), 256, 0, st, h, s, rows);
    return 1;
}

}  // extern "C"
