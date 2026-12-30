// The entry points of kernels_misc.cu on macOS (metal/launch.h).
#include "models/qwen4_exp/kq_dense.h"

extern "C" {

// The sizes that the Metal kernels are made for are Qwen4-35B-A3B's.
int stbl_qw_shape_ok(int dim, int lk_heads, int lv_heads, int lhd, int heads, int kv_heads, int hd) {
    return dim == 2048 && lk_heads == 16 && lv_heads == 32 && lhd == 128 && heads == 16 && kv_heads == 2 && hd == 256;
}

}  // extern "C"
