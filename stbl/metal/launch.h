// Launching a kernel on macOS (docs/metal.md, section 5.3), as ops/common.cuh's launch() does on CUDA: the host code keeps its
// calls, and a kernel is the name of a Metal function (MtlKernel) in place of a __global__ function.
//
// The Metal function takes a launch's arguments as one struct, `constant Args &a [[buffer(0)]]`, whose members are the arguments in
// their order, and the launch's dynamic shared memory, if any, as `threadgroup T *m [[threadgroup(0)]]`. The compiler cannot compare
// the two sides, so a kernel's first launch does, with the types that the library gives for the struct's members. A pointer may lead to
// device or to pinned memory; the kernel gets its GPU address.
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>
#include <string.h>

#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "metal/metal_runtime.h"

struct __nv_bfloat16;

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

struct MtlKernel {
    const char *name;
    mutable std::atomic<const MtlPipeline *> made{nullptr};  // these two: from its first launch
    mutable std::atomic<const MtlArg *> checked{nullptr};    // the arguments that were compared with the kernel's
};

// Throws: this entry point has no Metal version yet. metal/gen_stubs.sh makes the calls.
[[noreturn]] void mtl_no_kernel(const char *name);

template <class T>
constexpr MtlType mtl_type() {
    if constexpr (std::is_pointer_v<T>) return {'p', sizeof(T)};
    else if constexpr (std::is_same_v<T, bool>) return {'b', sizeof(T)};
    else if constexpr (std::is_same_v<T, float>) return {'f', sizeof(T)};
    else if constexpr (std::is_same_v<T, __nv_bfloat16>) return {'x', 2};
    else if constexpr (std::is_integral_v<T>) return {std::is_signed_v<T> ? 'i' : 'u', sizeof(T)};
    else {
        static_assert(std::is_class_v<T> && std::is_trivially_copyable_v<T>, "a Metal kernel takes no argument of this type");
        return {'s', sizeof(T)};
    }
}

// What an argument that is a pointer leads to. Metal has no double and no pointer to pointers: the first is not compared, and the
// kernel's form of the second leads to a struct that holds a pointer.
template <class T, class To = std::remove_cv_t<std::remove_pointer_t<T>>>
constexpr MtlType mtl_pointee() {
    if constexpr (!std::is_pointer_v<T> || std::is_void_v<To> || std::is_same_v<To, double>) return {0, 0};
    else if constexpr (std::is_pointer_v<To>) return {'s', sizeof(To)};
    else return mtl_type<To>();
}

// The arguments of types A... as the members of a struct
template <class... A>
struct MtlArgs {
    MtlArg arg[sizeof...(A)] = {};
    size_t bytes = 0;
    constexpr MtlArgs() {
        static_assert(!(std::is_same_v<A, double> || ...), "Metal has no double");
        size_t i = 0, align = 1;
        ((bytes = (bytes + alignof(A) - 1) / alignof(A) * alignof(A), arg[i].at = (unsigned)bytes, arg[i].type = mtl_type<A>(),
          arg[i++].to = mtl_pointee<A>(), bytes += sizeof(A), align = alignof(A) > align ? alignof(A) : align),
         ...);
        bytes = (bytes + align - 1) / align * align;
    }
};

// Puts the kernel on the stream; throws an error with the kernel's name when it cannot run as asked. `args` holds the struct, whose
// pointers this function replaces with GPU addresses.
void mtl_launch(const MtlKernel &k, dim3 grid, dim3 block, size_t smem, cudaStream_t st, unsigned char *args, size_t bytes, const MtlArg *arg, size_t n);

// How many blocks of b threads n of them make
#define GRID(n, b) (((n) + (b) - 1) / (b))

// An empty grid (no work) is not launched, as on CUDA.
template <class... A>
void launch(const MtlKernel &k, dim3 grid, dim3 block, size_t smem, cudaStream_t st, const A &...a) {
    if (!grid.x || !grid.y || !grid.z) return;
    static constexpr MtlArgs<A...> t;
    alignas(16) unsigned char args[t.bytes] = {};
    size_t i = 0;
    (memcpy(args + t.arg[i++].at, &a, sizeof a), ...);
    mtl_launch(k, grid, block, smem, st, args, t.bytes, t.arg, sizeof...(A));
}
