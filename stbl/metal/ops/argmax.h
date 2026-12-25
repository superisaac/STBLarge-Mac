// The greatest value of many and where it is, and the second-greatest value: the merges of ops/argmax.cuh, whose results do not depend on
// the order of the merges.
#pragma once
#include "metal/ops/common.h"

struct Top {
    float v;
    int i;         // the lowest index among equal values
    float second;  // the greatest of the others: v again when two are equal
};
inline Top top_none() { return {-INFINITY, 0x7fffffff, -INFINITY}; }
inline Top top_merge(Top a, Top b) {
    if (b.v > a.v || (b.v == a.v && b.i < a.i)) return {b.v, b.i, max(a.v, b.second)};
    return {a.v, a.i, max(a.second, b.v)};
}

// Of all the threads of a block of whole warps; every thread gets it. sh: one for each warp
inline Top block_top(Top t, threadgroup Top *sh) {
    for (ushort o = 16; o > 0; o /= 2) t = top_merge(t, {simd_shuffle_xor(t.v, o), simd_shuffle_xor(t.i, o), simd_shuffle_xor(t.second, o)});
    syncthreads();
    if (laneIdx == 0) sh[warpIdx] = t;
    syncthreads();
    t = sh[0];
    for (uint w = 1; w < blockDim.x / 32; w++) t = top_merge(t, sh[w]);
    return t;
}
