// The library functions that the kernels call, by CUDA's names, made of additions, multiplications, fma, divisions and rint. IEEE 754
// fixes the result of each of these, so every GPU gives the same bits, and the CPU gives them too: metal/test_math.cpp includes this
// file and compares over all floats. Metal's own exp and tanh may be 4 and 5 units in the last place off (Metal Shading Language
// Specification, table 8.1), on each GPU in its own way.
//
// CUDA's functions are other functions: its guide allows expf, exp2f, tanhf and rsqrtf 2 units, log1pf and logf 1, and the bits are not these.
#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#endif

// e^x within 1 unit in the last place; 0 where e^x is below the smallest normal number
inline float expf(float x) {
    const float n = rint(x * 1.44269504f);  // x = n ln 2 + r, |r| <= ln 2 / 2
    const float r = fma(n, -0x1.7f7d1cp-20f, fma(n, -0x1.62e4p-1f, x));
    float q = 0x1.98f678p-13f;  // (e^r - 1 - r) / r^2
    q = fma(q, r, 0x1.6cbd3ap-10f);
    q = fma(q, r, 0x1.11143p-7f);
    q = fma(q, r, 0x1.55553cp-5f);
    q = fma(q, r, 0x1.555554p-3f);
    q = fma(q, r, 0.5f);
    const float y = 1.f + fma(r * r, q, r);
    return x > 88.72283f ? INFINITY : x < -87.33654f ? 0.f : as_type<float>(as_type<uint>(y) + (uint(int(n)) << 23));
}

// within 1.34 units
inline float tanhf(float x) {
    const float a = fabs(x), s = x * x;
    float p = -0x1.750f06p-8f;  // (tanh(x) / x - 1) / x^2, |x| < 0.625
    p = fma(p, s, 0x1.51f8cep-6f);
    p = fma(p, s, -0x1.b835a4p-5f);
    p = fma(p, s, 0x1.1106f6p-3f);
    p = fma(p, s, -0x1.555532p-2f);
    return a < 0.625f ? fma(x * s, p, x) : copysign(1.f - 2.f / (expf(2.f * a) + 1.f), x);
}

// (2^f - 1) / f, for |f| <= 1/2. T: float, or a vector
template <class T>
inline T exp2_part(T f) {
    T q = 0x1.4c2054p-13f;
    q = fma(q, f, T(0x1.5fc206p-10f));
    q = fma(q, f, T(0x1.3b2176p-7f));
    q = fma(q, f, T(0x1.c6ada8p-5f));
    q = fma(q, f, T(0x1.ebfbe6p-3f));
    return fma(q, f, T(0x1.62e432p-1f));
}
// 2^x within 1 unit; 0 where 2^x is below the smallest normal number
inline float exp2f(float x) {
    const float n = rint(x), f = x - n, y = fma(f, exp2_part(f), 1.f);
    return x >= 128.f ? INFINITY : x < -126.f ? 0.f : as_type<float>(as_type<uint>(y) + (uint(int(n)) << 23));
}
#ifdef __METAL_VERSION__
inline float4 exp2f(float4 x) {
    const float4 n = rint(x), f = x - n, y = fma(f, exp2_part(f), float4(1.f));
    return select(select(as_type<float4>(as_type<uint4>(y) + (uint4(int4(n)) << 23)), 0.f, x < -126.f), INFINITY, x >= 128.f);
}
#endif

// n log 2 + log(1 + f), for -1/4 <= f < 1/2
inline float log_parts(float n, float f) {
    const float s = f / (2.f + f), z = s * s, h = 0.5f * f * f;  // log(1 + f) = f - (h - s (h + z q)), q in s^2
    float q = 0x1.ee9b3p-3f;
    q = fma(q, z, 0x1.23e042p-2f);
    q = fma(q, z, 0x1.999c0cp-2f);
    q = fma(q, z, 0x1.555554p-1f);
    return fma(n, 0x1.62e4p-1f, f - (h - fma(s, fma(q, z, h), n * 0x1.7f7d1cp-20f)));
}

// log(1 + y) within 1 unit, for -1 < y < 2^126 only
inline float log1pf(float y) {
    const int n = (as_type<int>(y + 1.f) - as_type<int>(0.75f)) >> 23;  // 1 + y = 2^n (1 + f)
    const float t = as_type<float>((127 - n) << 23);
    return log_parts(float(n), fma(y, t, t - 1.f));
}

// log(x) within 1 unit, for the normal numbers x > 0 only
inline float logf(float x) {
    const int n = (as_type<int>(x) - as_type<int>(0.75f)) >> 23;  // x = 2^n (1 + f)
    return log_parts(float(n), as_type<float>(as_type<int>(x) - (n << 23)) - 1.f);
}
