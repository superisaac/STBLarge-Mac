// What the Metal kernels share: the helpers of ops/common.cuh under their names, with the same results, and the library functions.
// A kernel is written as its CUDA twin is, so that the two can be read side by side.
//
// The compiler fuses no multiply and add here (MTL_FLAGS in the Makefile) and CUDA's does: where a CUDA kernel adds a product without
// an intrinsic, its Metal version says fma. Numbers below 2^-126 are 0 to the operations of this GPU, which CUDA's keep.
#pragma once
#include "metal/ops/math.h"

// A thread's place, by CUDA's names. (Built-ins at program scope: Metal Shading Language Specification, section 5.9.) A warp is a
// SIMD-group: 32 lanes, which mtl_pipeline() checks. threadIdx.x is not thread_index_in_threadgroup: Metal does not say which threads
// make a SIMD-group.
uint3 blockIdx [[threadgroup_position_in_grid]];
uint3 blockDim [[threads_per_threadgroup]];
uint3 gridDim [[threadgroups_per_grid]];
uint warpIdx [[simdgroup_index_in_threadgroup]];
uint laneIdx [[thread_index_in_simdgroup]];
uint quadIdx [[thread_index_in_quadgroup]];  // laneIdx % 4: a quad is 4 lanes in a row, which the library asks the GPU when it loads (metal/canary.metal)
inline int threadIdx_x() { return (int)(warpIdx * 32 + laneIdx); }
inline void syncthreads() { threadgroup_barrier(mem_flags::mem_threadgroup); }

// For loops over the elements of an array: one that stays a loop has the array in memory, not in registers.
#define UNROLL _Pragma("clang loop unroll(full)")
#define EACH(m, n) UNROLL for (int i = 0; i < m; i++) UNROLL for (int j = 0; j < n; j++)

inline float rsqrtf(float x) { return rsqrt(x); }  // correctly rounded (Metal Shading Language Specification, table 8.1)

inline float bf16r(float x) { return float(bfloat(x)); }

// The sum over the warp, the lanes 16 apart added first, then those 8, 4, 2 and 1 apart. (simd_sum has no order that can be relied on.)
// T: float, or a vector for several sums at once.
template <class T>
inline T warp_sum(T v) {
    v += simd_shuffle_xor(v, 16);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    return v + simd_shuffle_xor(v, 1);
}
inline float warp_max(float v) { return simd_max(v); }

// The sum over a block of whole warps: each one's warp_sum, then those in their order, from 0. Every thread gets it, and the largest
// value from block_max. T: float, or a vector for several at once. sh: a T for each warp.
template <class T>
inline T block_sum(T v, threadgroup T *sh) {
    v = warp_sum(v);
    syncthreads();
    if (laneIdx == 0) sh[warpIdx] = v;
    syncthreads();
    T t = 0.f;
    for (uint i = 0, n = blockDim.x / 32; i < n; i += 4) {
        T s[4];  // (the loads go out together)
        UNROLL for (uint e = 0; e < 4; e++) s[e] = sh[min(i + e, n - 1)];
        UNROLL for (uint e = 0; e < 4; e++) t = i + e < n ? t + s[e] : t;
    }
    return t;
}
template <class T>
inline T block_max(T v, threadgroup T *sh) {
    v = simd_max(v);
    syncthreads();
    if (laneIdx == 0) sh[warpIdx] = v;
    syncthreads();
    T t = sh[0];
    for (uint i = 1; i < blockDim.x / 32; i++) t = max(t, sh[i]);
    return t;
}

inline float e8m0(uint s) { return as_type<float>(s << 23); }
// 2^ceil(log2(t)) by the bits of t, a normal number > 0
inline float pow2_ceil(float t) { return as_type<float>((as_type<uint>(t) + 0x7fffffu) & 0x7f800000u); }

// The value of an E4M3 code: as a half its bits mean 2^-8 of it, subnormal numbers too. (The NaN codes 0x7f and 0xff give +-480.)
inline float e4m3_value(uint c) { return float(as_type<half>(ushort((c & 0x7f) << 7 | (c & 0x80) << 8))) * 256.f; }
// 4 MXFP8 values: the codes in a word, the lowest byte's first, times 2^(e - 127). With one multiplication for both powers of two, so only for e
// from 1 to 246. (An addition moves the signs of two codes a bit further than the one shift moves their other bits: shifts are slow, see fp4x8.)
inline float4 mxfp8x4(uint v, uint e) {
    const half2 a = as_type<half2>(((v & 0x00ff00ffu) + (v & 0x00800080u)) << 7), b = as_type<half2>((v & 0x7f007f00u) >> 1 | (v & 0x80008000u));
    return float4(half4(a.x, b.x, a.y, b.y)) * as_type<float>((e + 8) << 23);
}

// The values of the 8 E2M1 codes of a word, the lowest bits' first, times 2^-14: value i is w[i % 4][i / 4]. With the sign at bit 15 and
// the other three bits from bit 9 on, a code is the half of 2^-14 times its value, the subnormal one too. Shifts are the slow part (a
// GPU core makes a quarter as many as additions or bitwise operations), so each moves the whole word and serves two codes.
inline void fp4x8(uint u, thread half2 *w) {
    constexpr uint kSign = 0x80008000u, kRest = 0x0e000e00u;
    w[0] = as_type<half2>((u << 12 & kSign) | (u << 9 & kRest));
    w[1] = as_type<half2>((u << 8 & kSign) | (u << 5 & kRest));
    w[2] = as_type<half2>((u << 4 & kSign) | (u << 1 & kRest));
    w[3] = as_type<half2>((u & kSign) | (u >> 3 & kRest));
}

// The E4M3 value nearest to x, ties to even, x within +-448: behind the sum with 2^20 times the power of two below |x| (2^-6 for
// the subnormal numbers) there is room for 3 bits after the first.
inline float e4m3_round(float x) {
    const float a = fabs(x), c = as_type<float>(max(as_type<uint>(a) & 0x7f800000u, 0x3c800000u) + (20u << 23));
    return copysign((a + c) - c, x);
}
// The code of an E4M3 value
inline uint e4m3_code(float v) {
    const uint u = as_type<uint>(v), a = u & 0x7fffffffu;
    return (a < 0x3c800000u ? uint(fabs(v) * 512.f) : (a >> 20) - 960u) | (u >> 24 & 0x80u);
}
// The FP8 activations with a scale for each block of 128 values: CUDA's helpers in their default form, whose scale is a product with 1 / 448.
inline float fp8_act_scale(float amax) { return amax * (1.f / 448.f); }
inline uint fp8_act_code(float a, float s) { return e4m3_code(e4m3_round(clamp(a / max(s, 1e-12f), -448.f, 448.f))); }
// A warp's block, of which each lane has 4 values: their codes, the first one's in the lowest byte, and the block's scale
inline uint fp8_act_codes(float4 v, thread float &s) {
    const float4 a = fabs(v);
    s = fp8_act_scale(warp_max(max(max(a.x, a.y), max(a.z, a.w))));
    return fp8_act_code(v.x, s) | fp8_act_code(v.y, s) << 8 | fp8_act_code(v.z, s) << 16 | fp8_act_code(v.w, s) << 24;
}
