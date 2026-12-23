// What the Metal kernels share: the helpers of ops/common.cuh under their names, with the same results, and the library functions.
// A warp of CUDA is a SIMD-group here: 32 lanes, which mtl_pipeline() checks. A thread's place in its group is simdgroup_index * 32 +
// lane, as threadIdx.x is on CUDA, and not thread_index_in_threadgroup: Metal does not say which threads make a SIMD-group.
//
// The compiler fuses no multiply and add here (MTL_FLAGS in the Makefile) and CUDA's does: where a CUDA kernel adds a product without
// an intrinsic, its Metal version says fma. Numbers below 2^-126 are 0 to the operations of this GPU, which CUDA's keep.
#pragma once
#include "metal/ops/math.h"

inline float rsqrtf(float x) { return rsqrt(x); }  // correctly rounded (Metal Shading Language Specification, table 8.1)

inline float bf16r(float x) { return float(bfloat(x)); }

// The sum over the warp, the lanes 16 apart added first, then those 8, 4, 2 and 1 apart. (simd_sum has no order that can be relied on.)
inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    return v + simd_shuffle_xor(v, 1);
}
inline float warp_max(float v) { return simd_max(v); }

inline float e8m0(uint s) { return as_type<float>(s << 23); }

// The value of an E4M3 code: as a half its bits mean 2^-8 of it, subnormal numbers too. (The NaN codes 0x7f and 0xff give +-480.)
inline float e4m3_value(uint c) { return float(as_type<half>(ushort((c & 0x7f) << 7 | (c & 0x80) << 8))) * 256.f; }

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
