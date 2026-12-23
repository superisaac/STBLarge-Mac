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
