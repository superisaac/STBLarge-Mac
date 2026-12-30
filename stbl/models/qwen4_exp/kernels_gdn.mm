// The entry points of kernels_gdn.cu on macOS (metal/launch.h).
#include <stdexcept>
#include <string>

#include "models/qwen4_exp/kq_dense.h"

namespace {
constexpr int kKh = 16, kVh = 32, kHd = 128;  // key heads, value heads, a head's width: Qwen4-35B-A3B's
}  // namespace

extern "C" {

int stbl_qw_gdn_rec_row(int vh) {
    if (vh != kVh) throw std::runtime_error("qwen4_exp kernels: " + std::to_string(vh) + " GDN value heads: the Metal kernels are made for " + std::to_string(kVh));
    return kKh * kHd + kVh * (kHd + 2);
}

}  // extern "C"
