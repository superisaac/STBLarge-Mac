// C API into the Objective-C++ Metal runtime (metal/metal_runtime.mm), Phase 2 step 2.4.
// Called from runtime_stub.cpp and future C++ compile units.
#pragma once
#ifdef __APPLE__
#ifdef __cplusplus
extern "C" {
#endif

// Initialize the Metal device and load libstbl.metallib (found next to this dylib).
// Idempotent: the first call does the work; later calls return the same result.
// Returns 0 on success, -1 on failure (errbuf filled with a reason).
// Also called automatically at dylib load time (__attribute__((constructor))).
int mtl_init(char *errbuf, int errlen);

// The loaded MTLDevice and MTLLibrary as opaque pointers (NULL before mtl_init succeeds).
const void *mtl_device(void);
const void *mtl_library(void);

// 1: stbl_metal_canary returned 0 (fp contract(off) confirmed).
// 0: canary returned a wrong value (compilation flags incorrect).
// -1: not yet run (mtl_init not called or failed before the canary).
int mtl_canary_ok(void);

// GPU name from MTLDevice.name, or "?" before mtl_init succeeds.
const char *mtl_device_name(void);

#ifdef __cplusplus
}
#endif
#endif  // __APPLE__
