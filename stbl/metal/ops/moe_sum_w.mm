// stbl_moe_sum_wx of ops/moe_sum_w.cu on macOS (metal/launch.h).
#include <algorithm>

#include "kernels.h"
#include "metal/launch.h"

namespace {
constexpr MtlKernel k_moe_sum_w{"moe_sum_w"};
constexpr int kSumPairs = 256;  // of a position and an expert in a launch
struct SumW {
    float w[kSumPairs];
    int r[kSumPairs];
};
}  // namespace

extern "C" {

void stbl_moe_sum_wx(float *out, const float *eo, const uint16_t *eo16, const float *shared, const float *w, const int *r, int n, int K, int dim, int lanes,
                     int flags, cudaStream_t st) {
    if (K > kSumPairs) throw std::runtime_error("stbl_moe_sum_wx: " + std::to_string(K) + " routed experts a position, over the " + std::to_string(kSumPairs) + " a launch takes");
    const int per = std::max(1, kSumPairs / std::max(1, K));
    for (int j0 = 0; j0 < n; j0 += per) {
        const int cnt = std::min(per, n - j0);
        const size_t at = (size_t)j0 * K, off = at * dim;
        SumW s = {};
        std::copy_n(w + at, cnt * K, s.w), std::copy_n(r + at, cnt * K, s.r);
        launch(k_moe_sum_w, GRID(cnt * dim, 256), 256, 0, st, out + (size_t)j0 * dim, eo ? eo + off : nullptr, eo16 ? eo16 + off : nullptr,
               shared ? shared + (size_t)j0 * dim : nullptr, s, cnt, K, dim, std::max(1, std::min(8, lanes)), flags);
    }
}

}  // extern "C"
