// Whether the GPU's matrix functions round as metal/ops/matrix.h says. matrix.mm launches it.
#include "metal/ops/matrix.h"

// Every element counts: +-1.m times a power of two from 2^-9 to 2^8, m any 7 bits (what a BF16 number has), or, `fine`, any 23
inline float some(thread uint &h, bool fine) {
    h ^= h << 13, h ^= h >> 17, h ^= h << 5;  // (xorshift)
    return as_type<float>((h & 0x80000000u) | (118 + (h >> 23 & 0xff) % 18) << 23 | (h & (fine ? 0x7fffffu : 0x7f0000u)));
}

// 64 blocks of 4 warps, each with matrices of its own: the products that the kernels make, by the matrix functions and by fma. The forms: float x
// bfloat, half x bfloat, a diagonal bfloat x float, mat_add, bfloat x bfloat, float x float.
struct MatricesArgs {
    device atomic_uint *wrong;
    int backwards;
};
kernel void mtl_matrices(constant MatricesArgs &a [[buffer(0)]]) {
    threadgroup float af_[256], bf_[256], c_[256], o_[256];
    threadgroup half ah_[256];
    threadgroup bfloat ab_[256], b_[256], d_[256];
    threadgroup float *af = af_ + warpIdx * 64, *bf = bf_ + warpIdx * 64, *c = c_ + warpIdx * 64, *o = o_ + warpIdx * 64;
    threadgroup half *ah = ah_ + warpIdx * 64;
    threadgroup bfloat *ab = ab_ + warpIdx * 64, *b = b_ + warpIdx * 64, *d = d_ + warpIdx * 64;
    uint h = (blockIdx.x * 128 + threadIdx_x() + 1) * 0x9e3779b9u;
    for (int e = laneIdx; e < 64; e += 32) {
        af[e] = some(h, true), ah[e] = half(some(h, false)), b[e] = bfloat(some(h, false)), c[e] = some(h, true);
        ab[e] = bfloat(some(h, false)), bf[e] = some(h, true);
        d[e] = e % 9 ? 0.bf : as_type<bfloat>(ushort((112 + h % 16) << 7));  // the diagonal: powers of two
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 A, F, C, O;
    simdgroup_half8x8 H;
    simdgroup_bfloat8x8 E, B, D;
    simdgroup_load(A, af), simdgroup_load(F, bf), simdgroup_load(C, c), simdgroup_load(H, ah);
    simdgroup_load(E, ab), simdgroup_load(B, b), simdgroup_load(D, d);
    uint wrong = 0;
    UNROLL for (int form = 0; form < 6; form++) {
        if (form == 0) simdgroup_multiply_accumulate(O, A, B, C);
        if (form == 1) simdgroup_multiply_accumulate(O, H, B, C);
        if (form == 2) simdgroup_multiply_accumulate(O, D, A, C);
        if (form == 3) {
            O = C;
            if (warpIdx % 2) mat_add_as(O, A, 0L);  // (both of its ways)
            else mat_add(O, A);
        }
        if (form == 4) simdgroup_multiply_accumulate(O, E, B, C);
        if (form == 5) simdgroup_multiply_accumulate(O, A, F, C);
        simdgroup_store(O, o);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = laneIdx; e < 64; e += 32) {
            const int i = e / 8, j = e % 8;
            float v = c[e];
            for (int t = 0; t < 8 && form != 2 && form != 3; t++) {
                const int k = a.backwards ? 7 - t : t, l = i * 8 + k, r = k * 8 + j;
                v = fma(form == 1 ? float(ah[l]) : form == 4 ? float(ab[l]) : af[l], form == 5 ? bf[r] : float(b[r]), v);
            }
            if (form == 2) v = fma(float(d[i * 9]), af[e], v);
            if (form == 3) v += af[e];
            wrong += as_type<uint>(v) != as_type<uint>(o[e]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    wrong = simd_sum(wrong);
    if (laneIdx == 0) atomic_fetch_add_explicit(a.wrong, wrong, memory_order_relaxed);
}
