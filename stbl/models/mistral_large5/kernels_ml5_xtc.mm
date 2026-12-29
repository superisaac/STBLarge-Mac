// Launches the kernels of kernels_ml5_xtc.metal: the C functions at the end of kernels_ml5_xtc.cu, on macOS (metal/launch.h).
#include <algorithm>

#include "metal/launch.h"
#include "metal/ops/matrix.h"
#include "models/mistral_large5/kernels.h"

namespace {
constexpr MtlKernel k_xtc_x{"ml5_xtc_x"};
constexpr MtlKernel k_xtc[2][2] = {{{"ml5_xtc_1"}, {"ml5_xtc_2"}}, {{"ml5_xtc_1_24"}, {"ml5_xtc_2_24"}}};
struct Groups {  // as in kernels_ml5_xtc.metal. (On macOS a batch has at most 2048 pairs, core/prefill.cu: enough for all of them)
    uint16_t g[384], at[384];
};
}  // namespace

extern "C" {

// CUDA's makes the limbs that the tensor cores add. The matrices take the values, in an order that depends on the experts' shares of the
// pairs. So stbl_ml5_xtc, which knows them, makes the copy, in the limbs' room. (No block is flagged: there is no other way to its sum.)
void stbl_ml5_xtc_limbs(int8_t *, float *, const float *, const int *, int, int, int, unsigned long long *, cudaStream_t) {}

void stbl_ml5_xtc(const Ml5XpfArgs &a, int ne, int widest, int rows, int k, const int8_t *L, const float *, int, cudaStream_t st) {
    if (k % 32 || rows % 32 || ne > kMl5XpfMax) throw std::runtime_error("stbl_ml5_xtc: unexpected shape");
    const bool mat = mat_chain(st);
    int q = 0;
    for (int g = 0; g < ne; g++) q += a.cnt[g];
    // Expert by expert, the columns for the matrices, and the last few of 16, which are faster on stbl_ml5_xpf: 1 to 4 of a w1, 1 to 6 of a w2
    // (on an M2 Max).
    // L has 3 k bytes a pair: room for 1.5 columns. An expert whose groups of 8 do not fit any more goes to stbl_ml5_xpf too.
    const bool one = k <= 768;
    Ml5XpfArgs m = a, few = a;
    int nf = 0, groups = 0, most = 0;
    for (int g = 0; g < ne; g++) {
        const int c = a.cnt[g] % 16 > (one ? 4 : 6) ? a.cnt[g] : a.cnt[g] / 16 * 16, n = GRID(c, 8);
        const bool fits = mat && (groups + n) * 16 <= q * 3 && groups + n <= (int)(sizeof(Groups::g) / sizeof(uint16_t));
        m.cnt[g] = fits ? c : 0, groups += fits ? n : 0;
        if (const int left = a.cnt[g] - m.cnt[g]) few.w[nf] = a.w[g], few.s[nf] = a.s[g], few.q0[nf] = a.q0[g] + m.cnt[g], few.cnt[nf++] = left, most = std::max(most, left);
    }
    Groups t{};
    int i = 0, twos = 0;
    for (int g = 0; g < ne; g++)
        for (int c = 0; c + 8 < m.cnt[g]; c += 16, twos++) t.g[i] = g, t.at[i++] = c, t.g[i] = g, t.at[i++] = c + 8;
    for (int g = 0; g < ne; g++)
        if (const int n = GRID(m.cnt[g], 8); n % 2) t.g[i] = g, t.at[i++] = n * 8 - 8;
    __nv_bfloat16 *x = (__nv_bfloat16 *)L;
    launch(k_xtc_x, dim3(GRID(k, 4 * 64), groups), 64, 0, st, m, t, x, rows, k, 0);
    launch(k_xtc[one][1], dim3(GRID(rows, 32), twos), 128, 0, st, m, t, x, rows, k, 0);
    launch(k_xtc[one][0], dim3(GRID(rows, 32), groups - 2 * twos), 128, 0, st, m, t, x, rows, k, 2 * twos);
    if (nf) stbl_ml5_xpf(few, nf, most, rows, k, st);
}

}  // extern "C"
