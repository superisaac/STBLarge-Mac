// The canary of the compiler flags (docs/metal.md, section 7): sums and functions whose results change when the kernels are built
// without them. metal/metal_runtime.mm runs it when it loads the library and compares with the CPU's IEEE results. This file has no
// fp pragma on purpose: it says what the flags of the Makefile (MTL_FLAGS) do to a kernel that has none. Its operands are read from
// memory, so that the compiler cannot work the results out.
#include <metal_stdlib>
using namespace metal;

// in: a, b, c, d, e, then the pairs x, y of kCanaryPairs; out: three sums, then x / y, exp(x), precise::exp(x) of each pair
kernel void stbl_metal_canary(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], constant int &pairs [[buffer(2)]]) {
    const float a = in[0], b = in[1], c = in[2], d = in[3], e = in[4];
    out[0] = a * b + c;  // contraction inside a statement
    const float p = a * b;
    out[1] = p + c;        // and across two
    out[2] = (d + e) - d;  // reassociation
    for (int i = 0; i < pairs; i++) {
        const float x = in[5 + 2 * i], y = in[6 + 2 * i];
        out[3 + 3 * i] = x / y, out[4 + 3 * i] = exp(x), out[5 + 3 * i] = precise::exp(x);
    }
}

// Whether a quad is 4 lanes in a row of one SIMD-group, thread q of it the lane 4 n + q. The kernels that share values within a quad
// (metal/ops/gemv.h) need that, and the specification of the language (section 4.4.1) does not say it. out: 0 for each thread that finds it so.
kernel void stbl_metal_quads(device uint *out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]],
                             uint q [[thread_index_in_quadgroup]]) {
    const uint4 lanes(quad_broadcast(lane, 0), quad_broadcast(lane, 1), quad_broadcast(lane, 2), quad_broadcast(lane, 3));
    const uint4 warps(quad_broadcast(warp, 0), quad_broadcast(warp, 1), quad_broadcast(warp, 2), quad_broadcast(warp, 3));
    out[warp * 32 + lane] = q != lane % 4 || any(lanes != lane / 4 * 4 + uint4(0, 1, 2, 3)) || any(warps != warp);
}
