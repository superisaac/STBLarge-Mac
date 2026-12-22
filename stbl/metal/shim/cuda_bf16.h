// The BF16 type's name for host files (docs/metal.md, section 5.3). Host code only passes __nv_bfloat16 pointers around (the
// layer-wise prefill's buffers); the arithmetic is the kernels', in Metal's bfloat. No conversion functions are declared here:
// a host file that converts a BF16 value on the CPU does it with its own bit operations.
#pragma once
#include <stdint.h>

struct __nv_bfloat16 {
    uint16_t bits;
};
typedef struct __nv_bfloat16 __nv_bfloat16;
