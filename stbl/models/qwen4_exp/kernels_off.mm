// What the load and the forward ask of kernels that macOS does not have (docs/qwen4-metal.md, section 6): the second forms of others, which are
// off (kernels_gate1.cu, kernels_qsa_par.cu, kernels_xbq.cu), and those of the 4-bit checkpoint (kernels_mxfp8.cu, kernels_xpipe.cu,
// kernels_shpipe.cu).
#include <stdlib.h>
#include <string.h>

#include <stdexcept>
#include <string>

#include "models/qwen4_exp/kq_bf16.h"
#include "models/qwen4_exp/kq_dense.h"
#include "models/qwen4_exp/kq_nvfp4.h"

namespace {

// 0, and an error when the switch asks for the form: nobody is to measure one that does not run.
int off(const char *k) {
    if (const char *v = getenv(k); v && v[0] && strcmp(v, "0"))
        throw std::runtime_error(std::string("qwen4_exp: ") + k + "=" + v + ": this form has no Metal version (docs/qwen4-metal.md); 0 or unset");
    return 0;
}

}  // namespace

extern "C" {

// (Each switch is read once a process, as on CUDA; a default of the recipe has nothing to turn on.)
void stbl_qw_gate1_default(int) {}
int stbl_qw_gate1_on() {
    static const int v = off("STBL_QW_GATE1");
    return v;
}
void stbl_qw_qsa_par_default(int) {}
int stbl_qw_qsa_par_on() {
    static const int v = off("STBL_QW_QSA_PAR");
    return v;
}
int stbl_qw_qsa_par_pf() { return 0; }
void stbl_qw_pf_xbatch_default(int) {}
int stbl_qw_pf_xbatch(void) {
    static const int v = off("STBL_QW_PF_XBATCH");
    return v;
}

// No scratch of theirs to free
size_t stbl_qw_qsa_par_forget() { return 0; }
int stbl_qw_xpipe_forget(void) { return 0; }
int stbl_qw_shpipe_forget(void) { return 0; }

size_t stbl_qw_mxfp8_xq_bytes(int n, int k) { return (size_t)n * k + (size_t)n * (k / 32); }

}  // extern "C"
