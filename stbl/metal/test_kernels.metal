// Kernels of the tests in stbl/metal (test_*.cpp, test_*.py). They are built into build/metal/test_kernels.metallib, not into the library.
// Integers only, so that the CPU's copy of each is exact.
#include <metal_stdlib>
using namespace metal;

// dst[i] = src[(5 i + 3) mod n] * mul + add: every value comes from another place, so a launch that starts before the one that wrote
// src is over gives another result
struct MixArgs {
    device uint *dst;
    device const uint *src;
    uint n, mul, add;
};
kernel void test_mix(constant MixArgs &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) a.dst[i] = a.src[(i * 5 + 3) % a.n] * a.mul + a.add;
}

// keeps the GPU busy: 65,536 threads that take `steps` steps each and leave their result in out
struct SpinArgs {
    device uint *out;
    uint steps;
};
kernel void test_spin(constant SpinArgs &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint x = i + a.out[i];
    for (uint k = 0; k < a.steps; k++) x = x * 1664525u + 1013904223u;
    a.out[i] = x;
}
