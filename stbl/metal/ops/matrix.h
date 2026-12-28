// Products of many columns on the GPU's SIMD-group matrices (Metal Shading Language Specification, sections 2.4 and 6.8), whose sums are
// those of CUDA's kernels bit for bit. An 8 x 8 matrix is shared out among the 32 lanes of a warp, and Metal does not say which lane has
// which element. So a warp here does not make the 32 lanes' sums for one output: it makes the sums of one lane l, over the values l,
// l + 32, .., for a tile of outputs at once. The lanes' sums are then added as warp_sum adds them (mat_tree).
//
// This needs simdgroup_multiply_accumulate(c, a, b, c) to be the chain c = fma(a[i][k], b[k][j], c), k = 0 .. 7. On an M2 Max it is, but
// the specification does not say how the function rounds. mat_chain() asks the GPU, and a launcher takes these kernels only if it is so.
// The factors are float, half or bfloat matrices, the sums float (matrix.metal has the pairs that the kernels use).
#pragma once
#ifndef __METAL_VERSION__
#include <cuda_runtime.h>

// How many elements of the GPU's matrix products are not what the chain gives, of kMatChecks (matrix.metal). backwards: the chain from
// k = 7 to 0 instead, whose sums are others: a test that the comparison sees the order.
enum { kMatForms = 6, kMatChecks = 64 * 4 * 64 * kMatForms };
extern "C" int mtl_matrices(int backwards, cudaStream_t st);
// Whether it is none: found out at the first call, which waits for st; a line on stderr if not
bool mat_chain(cudaStream_t st);
// For the tests: with off = 1 mat_chain() says no, as on a GPU whose functions round in another way.
extern "C" void mtl_matrices_off(int off);
#else
#include "metal/ops/common.h"

// a += b. Metal's specification has no function for it. Its header lets one at a matrix's elements, thread_elements(): an addition by them takes 3
// cycles. With a header that does not, b times the identity is added, which rounds once too and takes 20.
template <class M>
inline auto mat_add_as(thread M &a, M b, int) -> decltype(void(a.thread_elements() += b.thread_elements())) { a.thread_elements() += b.thread_elements(); }
template <class M>
inline void mat_add_as(thread M &a, M b, long) { simdgroup_multiply_accumulate(a, b, M(1.f), a); }
inline void mat_add(thread simdgroup_float8x8 &a, simdgroup_float8x8 b) { mat_add_as(a, b, 0); }

// The lanes' sums of a tile of M x N matrices added as warp_sum does. The block has 4 warps and goes through P parts, 2, 4 or 8. In each
// part warp w brings n, the sum of the lanes whose number is mat_lane<P>(part, w) modulo 4 P, added in warp_sum's order too. The 4 warps'
// sums make one of the lanes modulo P, and it waits for the other half of its pair: in `nodes`, 64 M N floats for each of the log2(P)
// levels but the last, whose sums wait in the output. out.at(i, j): the place of the tile's row i and column j in the output, or null outside
// of it; out.last(v): what goes there of the whole sum. s: room for the warps' matrices of one row of them, warp w's from w S on.
// (The less threadgroup memory a block has, the more blocks a GPU core runs at a time.)
template <int P>
inline int mat_lane(int part, int w) { return (reverse_bits(uint(part)) >> (P == 2 ? 31 : P == 4 ? 30 : 29)) + P * w; }
template <int P, int M, int N, int S = 64 * N, class Out>
inline void mat_tree(int part, const thread simdgroup_float8x8 (&n)[M][N], threadgroup float *s, threadgroup float *nodes, Out out) {
    constexpr int E = 64 * N, L = P == 2 ? 1 : P == 4 ? 2 : 3;
    UNROLL for (int i = 0; i < M; i++) {
        UNROLL for (int j = 0; j < N; j++) simdgroup_store(n[i][j], s + warpIdx * S + j * 8, N * 8);
        syncthreads();
        for (int e = threadIdx_x(); e < E; e += 128) {
            float v = (s[e] + s[2 * S + e]) + (s[S + e] + s[3 * S + e]);
            threadgroup float *o = nodes + i * E + e;
            device float *y = out.at(i * 8 + e / (N * 8), e % (N * 8));
            int p = part, l = 1;
            for (; l < L && p & 1; p >>= 1, l++, o += M * E) v = *o + v;
            if (l < L) *o = v;
            else if (y) *y = p & 1 ? out.last(*y + v) : v;
        }
        syncthreads();
    }
}
#endif
