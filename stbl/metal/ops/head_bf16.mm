// The entry points of ops/head_bf16.cu on macOS (metal/launch.h), for heads of order 0: every logit rounded to BF16, and of equal ones the lowest
// row wins. The screen has no Metal version yet (docs/qwen4-metal.md, step 3e) and throws for such a head; so do stbl_hb_open_order and
// stbl_hb_bound, for heads of order 1 (metal/gen_stubs.sh).
#include "core/head_rows.h"
#include "kernels.h"
#include "metal/launch.h"

namespace {

struct Head {
    const void *w;
    int rows, k;
};
constexpr int kHeads = 8;  // models with such a head open at once
Head g_hb[kHeads];
int g_hb_n = 0;  // none: off
const Head *find(const void *w) {
    for (int i = 0; i < g_hb_n; i++)
        if (g_hb[i].w == w) return &g_hb[i];
    return nullptr;
}
thread_local bool g_busy = false;  // this thread is in stbl_hb_gemv's own call of stbl_gemv_bf16_n on the head

}  // namespace

extern "C" {

void stbl_hb_open(const void *head, int rows, int k) {
    if (stbl_hr_owns(head)) throw std::runtime_error("the BF16 output head (logits rounded before the argmax) does not go with STBL_HEAD_ROWS");
    if (!head || rows <= 0 || k <= 0) throw std::runtime_error("stbl_hb_open: no head");
    if (find(head)) throw std::runtime_error("stbl_hb_open: the head is open already");
    if (g_hb_n == kHeads) throw std::runtime_error("stbl_hb_open: more than " + std::to_string(kHeads) + " heads");
    g_hb[g_hb_n++] = {head, rows, k};
}
void stbl_hb_close(const void *head) {
    if (const Head *h = find(head)) g_hb[h - g_hb] = g_hb[--g_hb_n];
}
int stbl_hb_owns(const void *w) { return find(w) != nullptr; }
int stbl_hb_order(const void *) { return 0; }
int stbl_hb_rows(float *, const void *, const float *, int, const int *, const int *, int, int, cudaStream_t) { return 0; }

int stbl_hb_screen(int *, const float *, const float *, const void *w, const float *, int, int, int, int, void *, cudaStream_t) {
    if (find(w)) mtl_no_kernel("stbl_hb_screen");
    return 0;
}

int stbl_hb_gemv(float *y, const void *w, const float *x, size_t xs, int rows, int k, int, int group_rows, int n, cudaStream_t st) {
    if (g_busy || !find(w)) return 0;
    g_busy = true;  // the call below comes back through this hook: it passes it by
    try {
        stbl_gemv_bf16_n(y, w, x, xs, rows, k, 1, group_rows, n, st);
    } catch (...) {
        g_busy = false;
        throw;
    }
    g_busy = false;
    return 1;
}

}  // extern "C"
