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
// not the precise function): the file was built with other flags than MTL_FLAGS of the Makefile. -1: it did not run, err says why.
int mtl_canary(const char *metallib, char *err, int errlen);

#ifdef __cplusplus
}  // extern "C"
#include <string>

// A kernel of the library, ready to run.
struct MtlPipeline {
    std::string name;
    const void *pso;   // id<MTLComputePipelineState>, kept for the life of the process
    size_t threads;    // the most threads of a threadgroup
    size_t group_mem;  // the threadgroup memory that a launch may ask for: the GPU's limit less what the kernel declares itself
};

// The library's kernel `name`, made ready at its first call; null when there is none or it is not made for SIMD-groups of 32 lanes
// (CUDA's warp), with the reason in why.
const MtlPipeline *mtl_pipeline(const char *name, std::string &why);
// For the tests: the kernels of another .metallib are found too. False when it does not load, with the reason in why.
bool mtl_add_library(const char *path, std::string &why);
#endif
