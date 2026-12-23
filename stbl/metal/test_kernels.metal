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

// kernels that launch() cannot serve
kernel void test_two_buffers(constant AddArgs &a [[buffer(0)]], constant uint &b [[buffer(1)]], uint i [[thread_position_in_grid]]) { a.p[i] = b; }
kernel void test_no_struct(device uint *p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] = 1; }
