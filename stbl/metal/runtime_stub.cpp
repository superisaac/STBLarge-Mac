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
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>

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
// Phase 2 step 2.1a: all allocations are MTLBuffer-backed (mem_runtime.mm).
// Device pointers are gpuAddress values stored as void*.
// Host pointers are CPU-side buffer.contents pointers.
// cudaMemcpy resolves device pointers to CPU addresses via mtl_gpu_to_cpu, then uses memcpy;
// no Metal blit is needed because Shared-mode buffers are always CPU/GPU coherent on Apple Silicon.

// Translate a pointer to its CPU address given a memcpy kind side (src or dst).
// For host sides: returned as-is.  For device sides: looked up in the MTL buffer table.
// Falls back to the original pointer if not in the table (should not happen with correct usage).
static void *cpu_ptr_of(const void *ptr, bool is_device) {
    if (!is_device) return (void *)ptr;
    void *cpu = mtl_gpu_to_cpu((uint64_t)(uintptr_t)ptr);
    return cpu ? cpu : (void *)ptr;
}

// Determine which side is a device pointer from the cudaMemcpyKind.
static void mem_copy(void *dst, const void *src, size_t bytes, enum cudaMemcpyKind kind) {
    bool dst_dev, src_dev;
    switch (kind) {
    case cudaMemcpyHostToHost:     dst_dev = false; src_dev = false; break;
    case cudaMemcpyHostToDevice:   dst_dev = true;  src_dev = false; break;
    case cudaMemcpyDeviceToHost:   dst_dev = false; src_dev = true;  break;
    case cudaMemcpyDeviceToDevice: dst_dev = true;  src_dev = true;  break;
    default:  // cudaMemcpyDefault: probe the GPU table
        dst_dev = (mtl_gpu_to_cpu((uint64_t)(uintptr_t)dst) != nullptr);
        src_dev = (mtl_gpu_to_cpu((uint64_t)(uintptr_t)src) != nullptr);
        break;
    }
    memcpy(cpu_ptr_of(dst, dst_dev), cpu_ptr_of(src, src_dev), bytes);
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
    // If Metal is not yet initialised (e.g. called very early), fall back to plain malloc.
    if (!mtl_device()) {
        if (posix_memalign(p, 4096, bytes) != 0) { *p = nullptr; return cudaErrorMemoryAllocation; }
        return cudaSuccess;
    }
    return mtl_malloc_host(p, bytes) == 0 ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t cudaFreeHost(void *p) {
    if (!p) return cudaSuccess;
    // If this pointer is in the MTL table, free it there; otherwise it was a plain malloc.
    if (mtl_host_to_gpu(p)) return mtl_free_host(p) == 0 ? cudaSuccess : cudaErrorInvalidValue;
    free(p);
    return cudaSuccess;
}

cudaError_t cudaHostGetDevicePointer(void **device, void *host, unsigned) {
    if (!device || !host) return cudaErrorInvalidValue;
    uint64_t gpu = mtl_host_to_gpu(host);
    if (!gpu) { *device = nullptr; return not_supported("cudaHostGetDevicePointer (not in table)"); }
    *device = (void *)(uintptr_t)gpu;
    return cudaSuccess;
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, enum cudaMemcpyKind kind) {
    if (!dst || !src || !bytes) return cudaSuccess;
    mem_copy(dst, src, bytes, kind);
    return cudaSuccess;
}

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t bytes, enum cudaMemcpyKind kind,
                             cudaStream_t) {
    if (!dst || !src || !bytes) return cudaSuccess;
    mem_copy(dst, src, bytes, kind);  // Phase 2.1b adds real async dispatch
    return cudaSuccess;
}

cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch,
                               size_t width, size_t height, enum cudaMemcpyKind kind,
                               cudaStream_t) {
    if (!dst || !src || !width || !height) return cudaSuccess;
    bool dst_dev = (kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice);
    bool src_dev = (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice);
    for (size_t row = 0; row < height; ++row) {
        void       *d = cpu_ptr_of((uint8_t *)dst + row * dpitch, dst_dev);
        const void *s = cpu_ptr_of((const uint8_t *)src + row * spitch, src_dev);
        memcpy(d, s, width);
    }
    return cudaSuccess;
}

cudaError_t cudaMemset(void *p, int value, size_t bytes) {
    if (!p || !bytes) return cudaSuccess;
    void *cpu = cpu_ptr_of(p, true);
    memset(cpu, value, bytes);
    return cudaSuccess;
}

cudaError_t cudaMemsetAsync(void *p, int value, size_t bytes, cudaStream_t) {
    return cudaMemset(p, value, bytes);
}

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

// ---- reader test entry point (Phase 1 step 1.3; stbl/test_reader_mac.py) -------------------
// Opens `path` with F_NOCACHE, reads `npieces` consecutive pieces of `piece_bytes` bytes each
// starting at `start_off`, and verifies every byte against a second pread on a plain (cached) fd.
// Returns nullptr on success, or a static error string on failure.
const char *stbl_test_pread_nocache(const char *path, uint64_t piece_bytes, int npieces, uint64_t start_off) {
    static char err[512];
    const int F_NOCACHE_MAC = 48;
    // Open with F_NOCACHE
    int nc_fd = open(path, O_RDONLY);
    if (nc_fd < 0) { snprintf(err, sizeof err, "open nocache: %s", strerror(errno)); return err; }
    if (fcntl(nc_fd, F_NOCACHE_MAC, 1) != 0) {
        snprintf(err, sizeof err, "F_NOCACHE: %s", strerror(errno));
        close(nc_fd); return err;
    }
    // Open plain fd for reference
    int ref_fd = open(path, O_RDONLY);
    if (ref_fd < 0) { snprintf(err, sizeof err, "open ref: %s", strerror(errno)); close(nc_fd); return err; }

    uint8_t *nc_buf  = (uint8_t *)malloc(piece_bytes);
    uint8_t *ref_buf = (uint8_t *)malloc(piece_bytes);
    if (!nc_buf || !ref_buf) {
        free(nc_buf); free(ref_buf); close(nc_fd); close(ref_fd);
        snprintf(err, sizeof err, "malloc %llu bytes", (unsigned long long)piece_bytes); return err;
    }
    const char *result = nullptr;
    for (int i = 0; i < npieces && !result; i++) {
        const uint64_t off = start_off + (uint64_t)i * piece_bytes;
        // pread via F_NOCACHE fd
        uint64_t got = 0;
        while (got < piece_bytes) {
            ssize_t n = pread(nc_fd, nc_buf + got, (size_t)(piece_bytes - got), (off_t)(off + got));
            if (n <= 0) {
                snprintf(err, sizeof err, "pread(nocache) at %llu+%llu: %s",
                         (unsigned long long)off, (unsigned long long)got, n < 0 ? strerror(errno) : "EOF");
                result = err; break;
            }
            got += (uint64_t)n;
        }
        if (result) break;
        // pread via plain fd for reference
        got = 0;
        while (got < piece_bytes) {
            ssize_t n = pread(ref_fd, ref_buf + got, (size_t)(piece_bytes - got), (off_t)(off + got));
            if (n <= 0) {
                snprintf(err, sizeof err, "pread(ref) at %llu+%llu: %s",
                         (unsigned long long)off, (unsigned long long)got, n < 0 ? strerror(errno) : "EOF");
                result = err; break;
            }
            got += (uint64_t)n;
        }
        if (result) break;
        // Compare
        if (memcmp(nc_buf, ref_buf, piece_bytes) != 0) {
            for (size_t b = 0; b < piece_bytes; b++) {
                if (nc_buf[b] != ref_buf[b]) {
                    snprintf(err, sizeof err, "mismatch piece %d byte %zu (off %llu): got 0x%02x want 0x%02x",
                             i, b, (unsigned long long)(off + b), nc_buf[b], ref_buf[b]);
                    result = err; break;
                }
            }
        }
    }
    free(nc_buf); free(ref_buf);
    close(nc_fd); close(ref_fd);
    return result;
}

}  // extern "C"
