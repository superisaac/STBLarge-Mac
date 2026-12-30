// The routed experts' sum with the routing weights on the outputs, on Metal: k_moe_sum_w of ops/moe_sum_w.cu. moe_sum_w.mm launches it.
#include "metal/ops/common.h"

// Value d of position j: term t is row r[t] of its K outputs, times w[t]. The terms go in turn to `lanes` (1 to 8) sums from 0, which are then
// added in their order, as torch's reduce kernel on CUDA does. flags: 1, each term is bf16(e bf16(w)); 2, the sum is rounded to BF16 before
// `shared` (or null) is added. The outputs are in eo16, or where that is null in eo.
struct SumW {
    float w[256];
    int r[256];
};
struct MoeSumWArgs {
    device float *out;
    device const float *eo;
    device const ushort *eo16;
    device const float *shared;
    SumW s;
    int n, K, dim, lanes, flags;
};
kernel void moe_sum_w(constant MoeSumWArgs &a [[buffer(0)]]) {
    const int i = blockIdx.x * blockDim.x + threadIdx_x();
    if (i >= a.n * a.dim) return;
    const int first = i / a.dim * a.K, d = i % a.dim;
    float s[8];
    UNROLL for (int l = 0; l < 8; l++) s[l] = 0.f;
    for (int t = 0; t < a.K; t += a.lanes)
        UNROLL for (int l = 0; l < 8; l++) {
            if (l >= a.lanes || t + l >= a.K) break;
            const float w = a.s.w[first + t + l];
            const size_t at = (size_t)(first + a.s.r[first + t + l]) * a.dim + d;
            const float e = a.eo16 ? float(as_type<bfloat>(a.eo16[at])) : a.eo[at];
            s[l] += a.flags & 1 ? bf16r(e * bf16r(w)) : e * w;
        }
    float v = s[0];
    UNROLL for (int l = 1; l < 8; l++) v = l < a.lanes ? v + s[l] : v;
    if (a.flags & 2) v = bf16r(v);
    a.out[i] = bf16r(a.shared ? v + a.shared[i] : v);
}
