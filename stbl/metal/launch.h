// Launching a kernel on macOS (docs/metal.md, section 5.3), as ops/common.cuh's launch() does on CUDA: the host code keeps its
// calls, and a kernel is the name of a Metal function (MtlKernel) in place of a __global__ function.
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>

#include <stdexcept>
#include <string>

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

struct MtlKernel {
    const char *name;
};

// Throws: this entry point or kernel has no Metal version yet. metal/gen_stubs.sh makes the calls for the entry points.
[[noreturn]] void mtl_no_kernel(const char *name);

template <class... A>
[[noreturn]] void launch(MtlKernel k, dim3, dim3, size_t, cudaStream_t, const A &...) {
    mtl_no_kernel(k.name);
}
