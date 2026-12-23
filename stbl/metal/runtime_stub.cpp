// CUDA runtime stub for the macOS (Metal) build (docs/metal.md, section 5.3).
//   Phase 1 (steps 1.1 + 1.3): GPU calls fail with cudaErrorNotSupported.
//     cudaMallocHost, cudaFreeHost, streams, events, HostToHost/HostToDevice memcpy work as CPU
//     operations so the reader can be exercised without a GPU.
//   Phase 2 step 2.4: cudaGetDeviceProperties calls mtl_init() (metal/metal_runtime.mm) to load
//     libstbl.metallib, run the fp-contract canary, and report the real GPU name.
//   Phase 2 step 2.1a: cudaMalloc/Free, cudaMallocHost/FreeHost, cudaHostGetDevicePointer,
//     cudaMemcpy (all kinds), cudaMemset, and cudaMemGetInfo are backed by MTLBuffer allocations
//     (metal/mem_runtime.mm).  Streams and events are still dummy objects (Phase 2.1b).

#include <metal/shim/cuda_runtime.h>
#include <metal/shim/cuda.h>
#include <metal/launch.h>
#include <metal/metal_runtime.h>
#include <metal/mem_runtime.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>

// ---- error strings ----------------------------------------------------------

static const char *stub_str(cudaError_t e) {
    switch (e) {
    case cudaSuccess:              return "cudaSuccess";
    case cudaErrorInvalidValue:    return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation:return "cudaErrorMemoryAllocation";
    case cudaErrorInitializationError: return "cudaErrorInitializationError";
    case cudaErrorNotSupported:    return "cudaErrorNotSupported";
    case cudaErrorNotReady:        return "cudaErrorNotReady";
    case cudaErrorInvalidResourceHandle: return "cudaErrorInvalidResourceHandle";
    case cudaErrorLaunchFailure:   return "cudaErrorLaunchFailure";
    default:                       return "cudaError(unknown)";
    }
}

static cudaError_t g_last = cudaSuccess;

// False when the GPU or the kernels are not there; cudaGetErrorString(cudaErrorInitializationError) then says why.
static char g_init_why[640];
static bool started() {
    char err[512] = {};
    if (mtl_init(err, sizeof err) == 0) return true;
    snprintf(g_init_why, sizeof g_init_why, "cudaErrorInitializationError: Metal: %s", err);
    return false;
}

static cudaError_t not_supported(const char *fn) {
    fprintf(stderr, "stbl: Metal stub: %s is not yet implemented (Phase 2)\n", fn);
    g_last = cudaErrorNotSupported;
    return cudaErrorNotSupported;
}

void mtl_no_kernel(const char *name) { throw std::runtime_error(std::string(name) + " has no Metal version yet (docs/metal.md)"); }

// The switches whose default is another one here, before anything reads them; a value that the user set stays: there are no CUDA
// graphs, no kernels yet for the calibration, and the prefill's routed experts go through stbl_ml5_xpf (the tensor-core form,
// stbl_ml5_xtc, has the same outputs and no Metal version).
__attribute__((constructor)) static void metal_defaults() {
    for (const char *name : {"STBL_GRAPH", "STBL_CALIB", "STBL_ML5_PF_XTC"}) setenv(name, "0", 0);
}

// ---- error API --------------------------------------------------------------

extern "C" {

const char *cudaGetErrorString(cudaError_t e) {
    return e == cudaErrorInitializationError && g_init_why[0] ? g_init_why : stub_str(e);
}
const char *cudaGetErrorName(cudaError_t e)   { return stub_str(e); }
cudaError_t cudaGetLastError()                { cudaError_t e = g_last; g_last = cudaSuccess; return e; }
cudaError_t cudaPeekAtLastError()             { return g_last; }

// ---- device -----------------------------------------------------------------

cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *p, int) {
    if (!p) return cudaErrorInvalidValue;
    memset(p, 0, sizeof *p);
    if (!started()) return cudaErrorInitializationError;
    strncpy(p->name, mtl_device_name(), 255);
    return cudaSuccess;
}

cudaError_t cudaGetDevice(int *device) {
    *device = 0;
    return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int *, enum cudaDeviceAttr, int) { return not_supported("cudaDeviceGetAttribute"); }

cudaError_t cudaDeviceSynchronize() { return not_supported("cudaDeviceSynchronize"); }

cudaError_t cudaDeviceGetStreamPriorityRange(int *lo, int *hi) {
    if (!started()) return cudaErrorInitializationError;  // the engine's first call: a load without the GPU stops here
    // Return a valid but flat priority range so the engine's stream creation succeeds.
    if (lo) *lo = 0;
    if (hi) *hi = 0;
    return cudaSuccess;
}

cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
    if (mtl_mem_info(free_bytes, total_bytes) != 0)
        return not_supported("cudaMemGetInfo");
    return cudaSuccess;
}

// ---- memory -----------------------------------------------------------------
// The allocations are metal/mem_runtime.mm's: the CPU and the GPU share them, so a copy is a memcpy between CPU addresses.

// The CPU address of the n bytes at p that a call names as device memory; null, with a line that names the call, when they are not in
// one allocation. (Pinned memory counts too, as in CUDA.)
static void *device_bytes(const void *p, size_t n, const char *call) {
    const uint64_t a = (uint64_t)(uintptr_t)p;
    if (mtl_host_to_gpu(p) && mtl_host_to_gpu((const char *)p + n - 1) == mtl_host_to_gpu(p) + n - 1) return (void *)p;
    char *first = (char *)mtl_gpu_to_cpu(a), *last = (char *)mtl_gpu_to_cpu(a + n - 1);
    if (first && last == first + n - 1) return first;
    fprintf(stderr, "stbl: Metal: %s: %zu bytes at %p are not in one allocation of device memory\n", call, n, p);
    return nullptr;
}

static bool to_device(enum cudaMemcpyKind k) { return k == cudaMemcpyHostToDevice || k == cudaMemcpyDeviceToDevice; }
static bool from_device(enum cudaMemcpyKind k) { return k == cudaMemcpyDeviceToHost || k == cudaMemcpyDeviceToDevice; }

static cudaError_t mem_copy(void *dst, const void *src, size_t n, enum cudaMemcpyKind kind, const char *call) {
    if (!n) return cudaSuccess;
    if (!dst || !src || (unsigned)kind > cudaMemcpyDeviceToDevice) return cudaErrorInvalidValue;  // (the engine always names both sides)
    void *d = to_device(kind) ? device_bytes(dst, n, call) : dst;
    const void *s = from_device(kind) ? device_bytes(src, n, call) : src;
    if (!d || !s) return cudaErrorInvalidValue;
    memcpy(d, s, n);
    return cudaSuccess;
}

cudaError_t cudaMalloc(void **p, size_t bytes) {
    if (!p) return cudaErrorInvalidValue;
    return mtl_malloc(p, bytes) == 0 ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t cudaFree(void *p) {
    if (!p) return cudaSuccess;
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
    return mtl_free_host(p) == 0 ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaHostGetDevicePointer(void **device, void *host, unsigned) {
    if (!device || !host) return cudaErrorInvalidValue;
    *device = (void *)(uintptr_t)mtl_host_to_gpu(host);
    return *device ? cudaSuccess : cudaErrorInvalidValue;  // not pinned
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, enum cudaMemcpyKind kind) {
    return mem_copy(dst, src, bytes, kind, "cudaMemcpy");
}

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t bytes, enum cudaMemcpyKind kind, cudaStream_t) {
    return mem_copy(dst, src, bytes, kind, "cudaMemcpyAsync");
}

cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind,
                              cudaStream_t) {
    if (width > dpitch || width > spitch) return cudaErrorInvalidValue;
    for (size_t row = 0; row < height; ++row)
        if (cudaError_t e = mem_copy((char *)dst + row * dpitch, (const char *)src + row * spitch, width, kind, "cudaMemcpy2DAsync")) return e;
    return cudaSuccess;
}

cudaError_t cudaMemset(void *p, int value, size_t bytes) {
    if (!bytes) return cudaSuccess;
    void *cpu = p ? device_bytes(p, bytes, "cudaMemset") : nullptr;
    if (!cpu) return cudaErrorInvalidValue;
    memset(cpu, value, bytes);
    return cudaSuccess;
}

cudaError_t cudaMemsetAsync(void *p, int value, size_t bytes, cudaStream_t) { return cudaMemset(p, value, bytes); }

// ---- streams ----------------------------------------------------------------

// ---- streams and events (Phase 1: dummy objects; Phase 2 replaces with MTLCommandQueue / MTLSharedEvent) ----
// The reader loop (metal/reader.cpp) creates per-stage streams and events, so these must succeed.

// Phase 1: streams and events are heap-allocated opaque structs; CUstream_st / CUevent_st are forward-declared in
// cuda_runtime.h as the pointer targets, so we define them here.
struct CUstream_st { int dummy; };
struct CUevent_st  { int dummy; };

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *st, unsigned) {
    *st = new CUstream_st{};  return cudaSuccess;
}
cudaError_t cudaStreamCreateWithPriority(cudaStream_t *st, unsigned, int) {
    *st = new CUstream_st{};  return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t st) {
    delete st;  return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t)  { return cudaSuccess; }  // Phase 1: sync is a no-op
cudaError_t cudaStreamQuery(cudaStream_t)         { return cudaSuccess; }

cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }

cudaError_t cudaStreamBeginCapture(cudaStream_t, enum cudaStreamCaptureMode) {
    return not_supported("cudaStreamBeginCapture");
}
cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t *graph) {
    *graph = nullptr;  return not_supported("cudaStreamEndCapture");
}
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus *status) {
    *status = cudaStreamCaptureStatusNone;  // no graphs here
    return cudaSuccess;
}

// ---- events -----------------------------------------------------------------

cudaError_t cudaEventCreate(cudaEvent_t *ev)              { *ev = new CUevent_st{};  return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *ev, unsigned) { *ev = new CUevent_st{};  return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t ev) {
    delete ev;  return cudaSuccess;
}
// Phase 1: all copies are synchronous memcpy, so recording an event means "done immediately".
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t)                { return cudaSuccess; }
cudaError_t cudaEventRecordWithFlags(cudaEvent_t, cudaStream_t, unsigned) { return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t)                         { return cudaSuccess; }
cudaError_t cudaEventQuery(cudaEvent_t)                               { return cudaSuccess; }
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

CUresult cuMemAlloc(CUdeviceptr *p, size_t bytes) {
    void *v = nullptr;
    if (!p || !bytes) return CUDA_ERROR_INVALID_VALUE;
    const int e = mtl_malloc(&v, bytes);
    *p = (CUdeviceptr)(uintptr_t)v;
    return e ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_SUCCESS;
}
CUresult cuMemFree(CUdeviceptr p) { return mtl_free((void *)(uintptr_t)p) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE; }

// The virtual-memory calls: refused, so the features that map the expert cache in bands (STBL_DIRECT_SLOT, STBL_MEMGUARD,
// STBL_CACHE_BANDS) take their other path, as when a driver refuses them.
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
