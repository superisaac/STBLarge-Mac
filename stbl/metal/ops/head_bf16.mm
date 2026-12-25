// What ops/head_bf16.cu says of an output head on macOS: none is open, for stbl_hb_open and stbl_hb_open_order have no Metal version and
// throw (metal/gen_stubs.sh).
#include "kernels.h"

extern "C" {

int stbl_hb_owns(const void *) { return 0; }
int stbl_hb_order(const void *) { return 0; }
int stbl_hb_rows(float *, const void *, const float *, int, const int *, const int *, int, int, cudaStream_t) { return 0; }

}  // extern "C"
