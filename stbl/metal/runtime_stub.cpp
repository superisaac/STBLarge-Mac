// CUDA runtime stub for the macOS (Metal) build, Phase 1 step 1.1 (docs/metal.md, section 5.3).
// All GPU calls fail with cudaErrorNotSupported and a one-line message until Phase 2 replaces them
// with the Metal shim. The host code (stbl/core/, stbl/model.cu) compiles unchanged against
// stbl/metal/shim/cuda_runtime.h; the functions defined here give that code a clear error at run time.
//
// Phase 2 (docs/metal.md) rewrites this file: memory, streams, events and the launch helper.

#include <metal/shim/cuda_runtime.h>
#include <metal/shim/cuda.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

// ---- error strings ----------------------------------------------------------

static const char *stub_str(cudaError_t e) {
    switch (e) {
    case cudaSuccess:              return "cudaSuccess";
    case cudaErrorInvalidValue:    return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation:return "cudaErrorMemoryAllocation";
    case cudaErrorNotSupported:    return "cudaErrorNotSupported";
    case cudaErrorNotReady:        return "cudaErrorNotReady";
    case cudaErrorInvalidResourceHandle: return "cudaErrorInvalidResourceHandle";
    case cudaErrorLaunchFailure:   return "cudaErrorLaunchFailure";
    default:                       return "cudaError(unknown)";
    }
}

static cudaError_t g_last = cudaSuccess;

static cudaError_t not_supported(const char *fn) {
    fprintf(stderr, "stbl: Metal stub: %s is not yet implemented (Phase 2)\n", fn);
    g_last = cudaErrorNotSupported;
    return cudaErrorNotSupported;
}

// ---- error API --------------------------------------------------------------

extern "C" {

const char *cudaGetErrorString(cudaError_t e) { return stub_str(e); }
const char *cudaGetErrorName(cudaError_t e)   { return stub_str(e); }
cudaError_t cudaGetLastError()                { cudaError_t e = g_last; g_last = cudaSuccess; return e; }
cudaError_t cudaPeekAtLastError()             { return g_last; }

// ---- device -----------------------------------------------------------------

cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *p, int) {
    if (!p) return cudaErrorInvalidValue;
    memset(p, 0, sizeof *p);
    strncpy(p->name, "Apple GPU (Metal stub)", 255);
    p->totalGlobalMem = 0;
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize() { return not_supported("cudaDeviceSynchronize"); }

cudaError_t cudaDeviceGetStreamPriorityRange(int *lo, int *hi) {
    // Return a valid but flat priority range so the engine's stream creation succeeds.
    if (lo) *lo = 0;
    if (hi) *hi = 0;
    return cudaSuccess;
}

cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
    return not_supported("cudaMemGetInfo");
}

// ---- memory -----------------------------------------------------------------

cudaError_t cudaMalloc(void **p, size_t bytes) {
    (void)bytes; *p = nullptr;
    return not_supported("cudaMalloc");
}

cudaError_t cudaFree(void *p) {
    (void)p;
    return not_supported("cudaFree");
}

cudaError_t cudaMallocHost(void **p, size_t bytes) {
    (void)bytes; *p = nullptr;
    return not_supported("cudaMallocHost");
}

cudaError_t cudaFreeHost(void *p) {
    (void)p;
    return not_supported("cudaFreeHost");
}

cudaError_t cudaHostGetDevicePointer(void **device, void *host, unsigned) {
    (void)host; *device = nullptr;
    return not_supported("cudaHostGetDevicePointer");
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, enum cudaMemcpyKind kind) {
    (void)dst; (void)src; (void)bytes; (void)kind;
    return not_supported("cudaMemcpy");
}

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t bytes, enum cudaMemcpyKind kind,
                             cudaStream_t st) {
    (void)dst; (void)src; (void)bytes; (void)kind; (void)st;
    return not_supported("cudaMemcpyAsync");
}

cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch,
                               size_t width, size_t height, enum cudaMemcpyKind kind,
                               cudaStream_t st) {
    (void)dst; (void)dpitch; (void)src; (void)spitch; (void)width; (void)height; (void)kind; (void)st;
    return not_supported("cudaMemcpy2DAsync");
}

cudaError_t cudaMemset(void *p, int value, size_t bytes) {
    (void)p; (void)value; (void)bytes;
    return not_supported("cudaMemset");
}

cudaError_t cudaMemsetAsync(void *p, int value, size_t bytes, cudaStream_t st) {
    (void)p; (void)value; (void)bytes; (void)st;
    return not_supported("cudaMemsetAsync");
}

// ---- streams ----------------------------------------------------------------

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *st, unsigned) {
    *st = nullptr;
    return not_supported("cudaStreamCreateWithFlags");
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t *st, unsigned, int) {
    *st = nullptr;
    return not_supported("cudaStreamCreateWithPriority");
}

cudaError_t cudaStreamDestroy(cudaStream_t st)        { (void)st; return not_supported("cudaStreamDestroy"); }
cudaError_t cudaStreamSynchronize(cudaStream_t st)    { (void)st; return not_supported("cudaStreamSynchronize"); }
cudaError_t cudaStreamQuery(cudaStream_t st)          { (void)st; return not_supported("cudaStreamQuery"); }

cudaError_t cudaStreamWaitEvent(cudaStream_t st, cudaEvent_t ev, unsigned) {
    (void)st; (void)ev;
    return not_supported("cudaStreamWaitEvent");
}

cudaError_t cudaStreamBeginCapture(cudaStream_t st, enum cudaStreamCaptureMode mode) {
    (void)st; (void)mode;
    return not_supported("cudaStreamBeginCapture");
}

cudaError_t cudaStreamEndCapture(cudaStream_t st, cudaGraph_t *graph) {
    (void)st; *graph = nullptr;
    return not_supported("cudaStreamEndCapture");
}

// ---- events -----------------------------------------------------------------

cudaError_t cudaEventCreate(cudaEvent_t *ev)              { *ev = nullptr; return not_supported("cudaEventCreate"); }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *ev, unsigned) { *ev = nullptr; return not_supported("cudaEventCreateWithFlags"); }
cudaError_t cudaEventDestroy(cudaEvent_t ev)              { (void)ev; return not_supported("cudaEventDestroy"); }
cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t st) { (void)ev; (void)st; return not_supported("cudaEventRecord"); }
cudaError_t cudaEventRecordWithFlags(cudaEvent_t ev, cudaStream_t st, unsigned) { (void)ev; (void)st; return not_supported("cudaEventRecordWithFlags"); }
cudaError_t cudaEventSynchronize(cudaEvent_t ev)          { (void)ev; return not_supported("cudaEventSynchronize"); }
cudaError_t cudaEventQuery(cudaEvent_t ev)                { (void)ev; return not_supported("cudaEventQuery"); }
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t, cudaEvent_t) { *ms = 0; return not_supported("cudaEventElapsedTime"); }

// ---- graphs (STBL_GRAPH=0 disables these on macOS, but the declarations must link) -----------

cudaError_t cudaGraphInstantiate(cudaGraphExec_t *exec, cudaGraph_t, unsigned long long) {
    *exec = nullptr; return not_supported("cudaGraphInstantiate"); }
cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t st) { (void)exec; (void)st; return not_supported("cudaGraphLaunch"); }
cudaError_t cudaGraphDestroy(cudaGraph_t g)             { (void)g; return not_supported("cudaGraphDestroy"); }
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec)  { (void)exec; return not_supported("cudaGraphExecDestroy"); }

// ---- CUDA driver API (cuda.h) -----------------------------------------------

CUresult cuStreamWriteValue32(CUstream st, CUdeviceptr addr, uint32_t value, unsigned) {
    (void)st; (void)addr; (void)value;
    fprintf(stderr, "stbl: Metal stub: cuStreamWriteValue32 is not yet implemented (Phase 2)\n");
    return CUDA_ERROR_NOT_SUPPORTED;
}

// Virtual-memory API (cuMem*): disabled on macOS via -DSTBL_DIRECT_SLOT=0, STBL_MEMGUARD=0,
// STBL_CACHE_BANDS=0. Stubs so the engine's other code paths compile cleanly.
CUresult cuMemAlloc(CUdeviceptr *p, size_t)       { *p = 0; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemFree(CUdeviceptr)                   { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemGetAllocationGranularity(size_t *g, const CUmemAllocationProp *, CUmemAllocationGranularity_flags) {
    *g = 0; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemAddressReserve(CUdeviceptr *p, size_t, size_t, CUdeviceptr, unsigned long long) {
    *p = 0; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemAddressFree(CUdeviceptr, size_t)    { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemCreate(CUmemGenericAllocationHandle *h, size_t, const CUmemAllocationProp *, unsigned long long) {
    *h = 0; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemRelease(CUmemGenericAllocationHandle)  { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemMap(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemUnmap(CUdeviceptr, size_t)          { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc *, size_t) { return CUDA_ERROR_NOT_SUPPORTED; }

}  // extern "C"
