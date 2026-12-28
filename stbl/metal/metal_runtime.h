// The GPU and the kernels of libstbl-metal.dylib (docs/metal.md, step 2.4; metal/metal_runtime.mm).
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Opens the default GPU, loads libstbl.metallib from the directory of this library and runs the canary kernel. The first call does
// the work and later ones return its result: 0, or -1 with the reason in err. Loading the library alone does not start the GPU
// (stbl/vision_np.py loads it for the image loops).
int mtl_init(char *err, int errlen);

// id<MTLDevice> and id<MTLLibrary>, and the GPU's name; NULL and "?" when mtl_init fails. They call it.
const void *mtl_device(void);
const void *mtl_library(void);
const char *mtl_device_name(void);

// Runs the canary kernel of a .metallib file (NULL: the loaded one). 0: the results are IEEE's; else the sum of 1 (a multiply and an add in
// one statement were fused), 2 (in two statements), 4 (a sum was reassociated), 8 (a division is not correctly rounded), 16 (exp is
// not the precise function): the file was built with other flags than MTL_FLAGS of the Makefile; and of 32 (a quad is not 4 lanes in a row).
// -1: it did not run, err says why.
int mtl_canary(const char *metallib, char *err, int errlen);

#ifdef __cplusplus
}  // extern "C"
#include <string>
#include <vector>

// The type of a launch's argument, and of a member of a kernel's argument struct: 'p' a pointer, 'f' a float or a half, 'x' a bfloat,
// 'i' and 'u' the integers, 'b' a bool, 's' a struct, '?' any other type of Metal's; 0 for void.
struct MtlType {
    char kind;
    unsigned bytes;  // 0: not known
};
struct MtlArg {
    unsigned at;       // its place in the struct
    MtlType type, to;  // to: what a pointer points to
};

// A kernel of the library, ready to run.
struct MtlPipeline {
    std::string name;
    const void *pso;   // id<MTLComputePipelineState>, kept for the life of the process
    size_t threads;    // the most threads of a threadgroup
    size_t group_mem;  // the threadgroup memory that a launch may ask for: the GPU's limit less what the kernel declares itself
    // what it takes, as the library describes it
    bool one_struct = true;        // no more than `constant Args &a [[buffer(0)]]` and `threadgroup T *m [[threadgroup(0)]]`
    bool takes_group_mem = false;  // the second of them
    std::vector<MtlArg> args;      // the members of Args
    size_t args_bytes = 0;
    std::vector<unsigned> pointers;  // where all its pointers are, those in its structs and arrays too
};

// The library's kernel `name`, made ready at its first call; null when there is none or it is not made for SIMD-groups of 32 lanes
// (CUDA's warp), with the reason in why.
const MtlPipeline *mtl_pipeline(const char *name, std::string &why);
// For the tests: the kernels of another .metallib are found too. False when it does not load, with the reason in why.
bool mtl_add_library(const char *path, std::string &why);
#endif
