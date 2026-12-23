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
}
#endif
