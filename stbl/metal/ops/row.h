// How a block works on a row of D values. Thread d of it has the values d, d + blockDim.x, .. It takes kTake of them at a time, for with one
// load after the other it would wait for each. A kernel for rows of up to kTake blockDim.x values (WIDE false) takes all that a thread has
// at once and keeps them in registers: 3072 values are 12 for each of 256 threads. For wider rows it goes round, and what it needs again
// waits in memory:
//     int d = threadIdx_x();
//     do {
//         ..
//         d += kTake * blockDim.x;
//     } while (WIDE && d < D);
#pragma once
enum { kTake = 12 };
#ifndef __METAL_VERSION__
// The launchers' side: whether rows of D values need the kernel with WIDE true, in blocks of so many threads
inline bool row_wide(int D, int threads) { return D > kTake * threads; }
#else
#include "metal/ops/common.h"

inline bool row_has(int d, int i, int D) { return d + i * (int)blockDim.x < D; }  // whether there is an i-th value from d on
template <int N>
inline void row_load(thread float (&v)[N], device const float *row, int d, int D) {  // (past the row's end its last value, for nothing)
    UNROLL for (int i = 0; i < N; i++) v[i] = row[min(d + i * (int)blockDim.x, D - 1)];
}
template <int N>
inline void row_store(device float *row, int d, int D, thread const float (&v)[N]) {
    UNROLL for (int i = 0; i < N; i++)
        if (row_has(d, i, D)) row[d + i * blockDim.x] = v[i];
}
#endif
