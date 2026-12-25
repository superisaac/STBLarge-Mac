// The draft head's runner-up on Metal: the kernels of core/leaf.cu under its names, which launches them itself.
#include "metal/ops/common.h"

// *out = min(*out, the lowest token but *ids whose score is top2[1]), the scores being row + bias
struct LeafId2RowArgs {
    device atomic_int *out;
    device const float *row, *bias;
    int V;
    device const float *top2;
    device const int *ids;
};
kernel void k_leaf_id2_row(constant LeafId2RowArgs &a [[buffer(0)]]) {
    const float v2 = a.top2[1];
    const int i1 = *a.ids;
    for (int e = blockIdx.x * blockDim.x + threadIdx_x(); e < a.V; e += gridDim.x * blockDim.x)
        if (e != i1 && a.row[e] + a.bias[e] == v2) atomic_fetch_min_explicit(a.out, e, memory_order_relaxed);
}

// The same among a screen's candidates, whose scores are in val
struct LeafId2CandArgs {
    device atomic_int *out;
    device const float *val;
    device const int *cand;
    int cap;
    device const int *cnt;
    device const float *top2;
    device const int *ids;
};
kernel void k_leaf_id2_cand(constant LeafId2CandArgs &a [[buffer(0)]]) {
    const float v2 = a.top2[1];
    const int i1 = *a.ids, c = min(*a.cnt, a.cap);
    for (int i = threadIdx_x(); i < c; i += blockDim.x)
        if (a.cand[i] != i1 && a.val[i] == v2) atomic_fetch_min_explicit(a.out, a.cand[i], memory_order_relaxed);
}

// Copy blockIdx.y of a list
struct LeafCp {
    device float *dst;
    device const float *src;
    ulong n;
};
struct LeafCopyArgs {
    device const LeafCp *c;
};
kernel void k_leaf_copy(constant LeafCopyArgs &a [[buffer(0)]]) {
    const LeafCp x = a.c[blockIdx.y];
    for (ulong i = (ulong)blockIdx.x * blockDim.x + threadIdx_x(); i < x.n; i += (ulong)gridDim.x * blockDim.x) x.dst[i] = x.src[i];
}
