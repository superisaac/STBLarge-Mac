// The FP8 types' names for host files (docs/metal.md, section 5.3): a byte each. The conversions are the kernels' (Metal
// shaders decode E4M3 and E8M0 themselves, tested over all codes), not a host function.
#pragma once
#include <stdint.h>

typedef uint8_t __nv_fp8_storage_t;
struct __nv_fp8_e4m3 {
    __nv_fp8_storage_t __x;
};
struct __nv_fp8_e5m2 {
    __nv_fp8_storage_t __x;
};
