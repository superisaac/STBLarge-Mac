// Metal canary kernel: tests that fp contract(off) is in effect (docs/metal.md, section 7, Phase 2 step 2.4).
// Compiled with xcrun metal -std=metal3.1 as part of libstbl.metallib (stbl/Makefile, Darwin branch).
//
// The pragma here and the Makefile's -fno-fast-math together ensure fp contraction is off.
// This kernel distinguishes the two modes by a sum where the rounding differs:
//   a = 4097.0, c = -16785408.0 (= -(float)(4097*4097) rounded)
//   Without contraction: round(a*a) + c = 16785408 - 16785408 = 0
//   With contraction (FMA): fma(a,a,c) = 16785409 - 16785408 = 1
// metal_runtime.mm runs this kernel at init and aborts if the result is not 0.
#pragma METAL fp contract(off)
#include <metal_stdlib>

[[kernel]] void stbl_metal_canary(device float* out [[buffer(0)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    float a = 4097.0f;
    float c = -16785408.0f;
    out[0] = a * a + c;  // 0 iff fp contract(off) is in effect
}
