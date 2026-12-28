// Kernels of the tests in stbl/metal (test_*.cpp, test_*.py). They are built into build/metal/test_kernels.metallib, not into the library.
// Integers only, so that the CPU's copy of each is exact, but for those of metal/test_math.cpp, which are about the numbers.
#include "metal/ops/common.h"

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

// ---- for metal/test_launch.cpp ----

// One argument of every type that a launch can have: the kernel leaves the bits of each in out, and what each pointer leads to
struct Inner {
    float v[3];
};
struct Row {
    device uint *to;
    int n;
};
struct Table {
    device uint *to[4];
    int n[3];
    constant uint *from;
    Row row[3];
    device uint *two[2][3];
};
struct AllArgs {
    device ulong *out;
    uchar u8;
    char i8;
    ushort u16;
    short i16;
    bool yes;
    float f;
    int i32;
    uint u32;
    Inner in;
    long i64;
    ulong u64;
    device const uchar *pu8;
    device const char *pi8;
    device const ushort *pu16;
    device const bfloat *pbf;
    device const int *pi32;
    device const uint *pd;
    Table t;
    device const float *none;
    bool last;
};
kernel void test_args(constant AllArgs &a [[buffer(0)]]) {
    device ulong *o = a.out;
    o[0] = a.u8, o[1] = (ulong)a.i8, o[2] = a.u16, o[3] = (ulong)a.i16, o[4] = a.yes, o[5] = as_type<uint>(a.f), o[6] = (ulong)a.i32, o[7] = a.u32;
    for (int k = 0; k < 3; k++) o[8 + k] = as_type<uint>(a.in.v[k]);
    o[11] = (ulong)a.i64, o[12] = a.u64;
    o[13] = a.pu8[1], o[14] = (ulong)a.pi8[1], o[15] = a.pu16[1], o[16] = as_type<ushort>(a.pbf[1]), o[17] = (ulong)a.pi32[1], o[18] = a.pd[1];
    for (int k = 0; k < 3; k++) o[19 + k] = (ulong)a.t.n[k];
    for (int k = 0; k < 4; k++)
        if (a.t.to[k]) a.t.to[k][0] = a.t.from[0] + k;
    for (int k = 0; k < 3; k++) a.t.row[k].to[0] = a.t.row[k].n;
    for (int k = 0; k < 6; k++) a.t.two[k / 3][k % 3][0] = 100 + k;
    o[22] = a.none == nullptr, o[23] = a.last;
}

// each thread's place in a launch, and a sum through threadgroup memory
struct GridArgs {
    device uint *out;
    uint words;
};
kernel void test_grid(constant GridArgs &a [[buffer(0)]], threadgroup uint *m [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
                      uint3 groups [[threadgroups_per_grid]], uint3 at [[thread_position_in_threadgroup]], uint3 threads [[threads_per_threadgroup]],
                      uint i [[thread_index_in_threadgroup]]) {
    const uint n = threads.x * threads.y * threads.z;
    for (uint k = i; k < a.words; k += n) m[k] = k + 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sum = 0;
    for (uint k = 0; k < a.words; k++) sum += m[k];
    device uint *o = a.out + 4 * (((group.z * groups.y + group.y) * groups.x + group.x) * n + i);
    o[0] = group.x | group.y << 8 | group.z << 16, o[1] = at.x | at.y << 12 | at.z << 24, o[2] = sum, o[3] = n;
}

struct AddArgs {
    device uint *p;
    uint v;
};
kernel void test_add(constant AddArgs &a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a.p[i] += a.v; }

// Pointers that the CPU wrote into memory: the kernel follows each and writes through it. (Metal has no pointer to pointers.)
struct Entry {
    device uint *p;
};
struct TableArgs {
    device const Entry *table;
    device uint *out;
    uint n;
};
kernel void test_table(constant TableArgs &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    device uint *p = a.table[i].p;
    a.out[i] = p[0] + i;
    p[1] = p[0] * 3;
}

// Counters: to the launch, pointers to integers
struct CountArgs {
    device atomic_uint *up;
    device atomic_int *down;
    uint n;
};
kernel void test_count(constant CountArgs &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    atomic_fetch_add_explicit(a.up, i, memory_order_relaxed);
    atomic_fetch_sub_explicit(a.down, 1, memory_order_relaxed);
}

// kernels that launch() cannot serve
kernel void test_two_buffers(constant AddArgs &a [[buffer(0)]], constant uint &b [[buffer(1)]], uint i [[thread_position_in_grid]]) { a.p[i] = b; }
kernel void test_no_struct(device uint *p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] = 1; }

// ---- for metal/test_math.cpp ----

// y = f(x) for the floats with the bits first, first + 1, ...
struct MathArgs {
    device uint *y;
    uint first;
    int f;
};
kernel void test_math(constant MathArgs &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const uint u = a.first + i;
    const float x = as_type<float>(u);
    float y = 0;
    switch (a.f) {
    case 0: y = bf16r(x); break;
    case 1: y = e4m3_round(clamp(x, -448.f, 448.f)); break;
    case 2: a.y[i] = e4m3_code(e4m3_round(clamp(x, -448.f, 448.f))); return;
    case 3: y = sqrt(x); break;
    case 4: y = rsqrtf(x); break;
    case 5: y = 1.f / x; break;
    case 6: y = x / 448.f; break;
    case 7: y = expf(x); break;
    case 8: y = tanhf(x); break;
    case 9: y = log1pf(x); break;
    case 14: y = logf(x); break;
    case 15:  // of a number and of four: the same bits (-1 is no power)
        y = exp2f(x);
        if (x == x && any(as_type<uint4>(exp2f(float4(x))) != as_type<uint>(y))) y = -1.f;
        break;
    // codes: the first 256 or 65,536
    case 10: y = e4m3_value(u); break;
    case 11: y = e8m0(u); break;
    case 12: y = float(as_type<bfloat>(ushort(u))); break;
    // the first 2^18: code u % 256 as byte u / 256 % 4 of a word whose other bytes are other codes, with the exponent u / 1024
    case 13: y = mxfp8x4((u & 0xff) << (u >> 8 & 3) * 8 | (u * 0x9e3779b1u & ~(0xffu << (u >> 8 & 3) * 8)), u >> 10)[u >> 8 & 3]; break;
    }
    a.y[i] = as_type<uint>(y);
}

struct Math3Args {
    device float *y;  // [5][n]
    device const float *a, *b, *c;
    uint n;
};
kernel void test_math3(constant Math3Args &t [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= t.n) return;
    const float a = t.a[i], b = t.b[i], c = t.c[i];
    t.y[i] = a + b, t.y[t.n + i] = a - b, t.y[2 * t.n + i] = a * b, t.y[3 * t.n + i] = a / b, t.y[4 * t.n + i] = fma(a, b, c);
}

struct WarpArgs {
    device float *warp, *most, *block, *block_most;
    device const float *v;
};
kernel void test_warp(constant WarpArgs &a [[buffer(0)]]) {
    threadgroup float sh[32];
    const uint i = blockIdx.x * blockDim.x + threadIdx_x();
    a.warp[i] = warp_sum(a.v[i]), a.most[i] = warp_max(a.v[i]);
    a.block[i] = block_sum(a.v[i], sh), a.block_most[i] = block_max(a.v[i], sh);
}

// Each SIMD-group: c [8][8] = a [8][32] b [32][8], 8 columns of a and rows of b at a time
struct MatrixArgs {
    device float *c;
    device const float *a, *b;
};
kernel void test_matrix(constant MatrixArgs &t [[buffer(0)]]) {
    const uint i = blockIdx.x * (blockDim.x / 32) + warpIdx;
    simdgroup_float8x8 a, b, c;
    for (uint k = 0; k < 32; k += 8) {
        simdgroup_load(a, t.a + i * 256 + k, 32), simdgroup_load(b, t.b + i * 256 + k * 8, 8);
        if (k) simdgroup_multiply_accumulate(c, a, b, c);
        else simdgroup_multiply(c, a, b);
    }
    simdgroup_store(c, t.c + i * 64, 8);
}

// 64-bit integers: the float of each, and the upper half of the product of two
struct IntegersArgs {
    device float *f;
    device ulong *hi;
    device const ulong *a, *b;
    uint n;
};
kernel void test_integers(constant IntegersArgs &t [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < t.n) t.f[i] = float(t.a[i]), t.hi[i] = mulhi(t.a[i], t.b[i]);
}
