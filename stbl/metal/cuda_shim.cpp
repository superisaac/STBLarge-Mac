// The CUDA calls of the macOS build that are not about a stream (docs/metal.md, section 5.3): errors, the device, memory, and the ones
// that this build refuses. Streams, events, copies and fills are in metal/stream.mm.
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal/launch.h"
#include "metal/mem_runtime.h"
#include "metal/metal_runtime.h"
#include "metal/stream.h"

namespace {

cudaError_t g_last = cudaSuccess;

// False when the GPU or the kernels are not there; cudaGetErrorString(cudaErrorInitializationError) then says why.
char g_init_why[640];
bool started() {
    char err[512] = {};
    if (mtl_init(err, sizeof err) == 0) return true;
    snprintf(g_init_why, sizeof g_init_why, "cudaErrorInitializationError: Metal: %s", err);
    return false;
}

const char *name_of(cudaError_t e) {
    switch (e) {
#define NAME(x) case x: return #x
        NAME(cudaSuccess);
        NAME(cudaErrorInvalidValue);
        NAME(cudaErrorMemoryAllocation);
        NAME(cudaErrorInitializationError);
        NAME(cudaErrorInvalidDevice);
        NAME(cudaErrorInvalidResourceHandle);
        NAME(cudaErrorNotReady);
        NAME(cudaErrorLaunchFailure);
        NAME(cudaErrorNotSupported);
        NAME(cudaErrorUnknown);
#undef NAME
    }
    return "an unknown cudaError_t";
}

cudaError_t not_supported(const char *call) {
    fprintf(stderr, "stbl: Metal: %s is not supported on macOS (docs/metal.md)\n", call);
    return g_last = cudaErrorNotSupported;
}

// The switches whose default is another one here, before anything reads them; a value that the user set stays: there are no CUDA
// graphs, no kernels yet for the calibration, and the prefill's routed experts go through stbl_ml5_xpf (the tensor-core form,
// stbl_ml5_xtc, has the same outputs and no Metal version).
__attribute__((constructor)) void metal_defaults() {
    for (const char *name : {"STBL_GRAPH", "STBL_CALIB", "STBL_ML5_PF_XTC"}) setenv(name, "0", 0);
}

}  // namespace

void mtl_no_kernel(const char *name) { throw std::runtime_error(std::string(name) + " has no Metal version yet (docs/metal.md)"); }

extern "C" {

// ---- errors ----

const char *cudaGetErrorName(cudaError_t e) { return name_of(e); }
const char *cudaGetErrorString(cudaError_t e) {
    const char *why = e == cudaErrorInitializationError ? g_init_why : e == cudaErrorLaunchFailure ? mtl_failure() : nullptr;
    return why && why[0] ? why : name_of(e);
}
cudaError_t cudaPeekAtLastError() { return mtl_failure() ? cudaErrorLaunchFailure : g_last; }
cudaError_t cudaGetLastError() {  // (a failure of the GPU stays)
    const cudaError_t e = cudaPeekAtLastError();
    g_last = cudaSuccess;
    return e;
}

// ---- the device ----

cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *p, int) {
    if (!p) return cudaErrorInvalidValue;
    memset(p, 0, sizeof *p);
    if (!started()) return cudaErrorInitializationError;
    strncpy(p->name, mtl_device_name(), sizeof p->name - 1);
    size_t left = 0;
    mtl_mem_info(&left, &p->totalGlobalMem);
    return cudaSuccess;
}
cudaError_t cudaGetDevice(int *device) { return device ? (*device = 0, cudaSuccess) : cudaErrorInvalidValue; }
cudaError_t cudaDeviceGetAttribute(int *value, enum cudaDeviceAttr attr, int) {
    if (!value) return cudaErrorInvalidValue;
    if (attr == cudaDevAttrPageableMemoryAccess) return *value = 0, cudaSuccess;  // a kernel reaches shared buffers only
    return not_supported("this attribute of cudaDeviceGetAttribute");
}
cudaError_t cudaDeviceGetStreamPriorityRange(int *least, int *greatest) {
    if (!started()) return cudaErrorInitializationError;  // the engine's first call: a load without the GPU stops here
    if (least) *least = 0;
    if (greatest) *greatest = 0;  // Metal's queues have no priorities
    return cudaSuccess;
}
cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
    return mtl_mem_info(free_bytes, total_bytes) == 0 ? cudaSuccess : started() ? cudaErrorUnknown : cudaErrorInitializationError;
}

// ---- memory: metal/mem_runtime.mm ----

cudaError_t cudaMalloc(void **p, size_t bytes) {
    if (!p) return cudaErrorInvalidValue;
    return mtl_malloc(p, bytes) == 0 ? cudaSuccess : cudaErrorMemoryAllocation;
}
// The GPU's work is waited for first: a command buffer does not keep the memory of its kernels.
cudaError_t cudaFree(void *p) {
    if (!p) return cudaSuccess;
    cudaDeviceSynchronize();
    return mtl_free(p) == 0 ? cudaSuccess : cudaErrorInvalidValue;
}
cudaError_t cudaMallocHost(void **p, size_t bytes) {
    if (!p) return cudaErrorInvalidValue;
    if (!mtl_device())  // no GPU: plain memory, for what runs without one (the image code)
        return posix_memalign(p, 16384, bytes ? bytes : 1) ? (*p = nullptr, cudaErrorMemoryAllocation) : cudaSuccess;
    return mtl_malloc_host(p, bytes) == 0 ? cudaSuccess : cudaErrorMemoryAllocation;
}
cudaError_t cudaFreeHost(void *p) {
    if (!p) return cudaSuccess;
    if (!mtl_device()) return free(p), cudaSuccess;
    cudaDeviceSynchronize();
    return mtl_free_host(p) == 0 ? cudaSuccess : cudaErrorInvalidValue;
}
cudaError_t cudaHostGetDevicePointer(void **device, void *host, unsigned) {
    if (!device || !host) return cudaErrorInvalidValue;
    *device = (void *)(uintptr_t)mtl_host_to_gpu(host);
    return *device ? cudaSuccess : cudaErrorInvalidValue;  // not pinned
}
CUresult cuMemAlloc(CUdeviceptr *p, size_t bytes) {
    void *v = nullptr;
    if (!p || !bytes) return CUDA_ERROR_INVALID_VALUE;
    const int e = mtl_malloc(&v, bytes);
    *p = (CUdeviceptr)(uintptr_t)v;
    return e ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_SUCCESS;
}
CUresult cuMemFree(CUdeviceptr p) { return p && cudaFree((void *)(uintptr_t)p) == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE; }

// ---- refused: graphs (STBL_GRAPH is 0 here) ----

cudaError_t cudaStreamBeginCapture(cudaStream_t, enum cudaStreamCaptureMode) { return not_supported("cudaStreamBeginCapture"); }
cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t *graph) { return *graph = nullptr, not_supported("cudaStreamEndCapture"); }
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus *status) { return *status = cudaStreamCaptureStatusNone, cudaSuccess; }
cudaError_t cudaGraphInstantiate(cudaGraphExec_t *exec, cudaGraph_t, unsigned long long) { return *exec = nullptr, not_supported("cudaGraphInstantiate"); }
cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return not_supported("cudaGraphLaunch"); }
cudaError_t cudaGraphDestroy(cudaGraph_t) { return not_supported("cudaGraphDestroy"); }
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return not_supported("cudaGraphExecDestroy"); }

// ---- refused: the virtual-memory calls. The features that map the expert cache in bands (STBL_DIRECT_SLOT, STBL_MEMGUARD,
// STBL_CACHE_BANDS) then take their other path, as when a driver refuses them ----

CUresult cuMemGetAllocationGranularity(size_t *g, const CUmemAllocationProp *, CUmemAllocationGranularity_flags) { return *g = 0, CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemAddressReserve(CUdeviceptr *p, size_t, size_t, CUdeviceptr, unsigned long long) { return *p = 0, CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemAddressFree(CUdeviceptr, size_t) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemCreate(CUmemGenericAllocationHandle *h, size_t, const CUmemAllocationProp *, unsigned long long) { return *h = 0, CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemRelease(CUmemGenericAllocationHandle) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemMap(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemUnmap(CUdeviceptr, size_t) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc *, size_t) { return CUDA_ERROR_NOT_SUPPORTED; }

}  // extern "C"
