// Metal memory allocator (Phase 2 step 2.1a): MTLBuffer-backed cudaMalloc, cudaFree,
// cudaMallocHost, cudaFreeHost, cudaMemcpy and cudaMemset shim.
//
// Every buffer uses MTLResourceStorageModeShared.  On Apple Silicon, shared buffers are always
// coherent between CPU and GPU without an explicit blit: a memcpy to buffer.contents is immediately
// visible to any subsequently dispatched GPU kernel.
//
// The table stores plain C metadata (gpu addr, cpu addr, size) alongside a CFRetained id<MTLBuffer>
// that keeps the buffer live.  std::vector is used for storage; CFRetain/CFRelease manage the ObjC
// object lifetime without relying on ARC interactions with C++ move semantics.
#import <Metal/Metal.h>
#include "metal_runtime.h"
#include "mem_runtime.h"
#include <stdio.h>
#include <algorithm>
#include <mutex>
#include <vector>

struct BufEntry {
    CFTypeRef buf_cf;   // CFRetained id<MTLBuffer>
    void     *cpu;      // buffer.contents
    uint64_t  gpu;      // buffer.gpuAddress
    size_t    size;     // buffer.length
    bool      is_host;  // true for cudaMallocHost
};

static std::vector<BufEntry> g_bufs;
static std::mutex g_mu;
static size_t g_total  = 0;
static size_t g_budget = 0;  // 0 = unlimited; set by mtl_set_budget or lazily from Metal

// ---- helpers (called under g_mu) ------------------------------------------------

// A new buffer, retained (the caller releases it), or null. The engine's threads have no autorelease pool, and an object that is
// autoreleased without one is never freed: so there is a pool here.
static CFTypeRef make_buf(size_t bytes, BufEntry &e, bool is_host) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device();
        id<MTLBuffer> buf = [dev newBufferWithLength:(bytes ? bytes : 1) options:MTLResourceStorageModeShared];
        e = {buf ? CFBridgingRetain(buf) : nullptr, buf.contents, buf.gpuAddress, buf.length, is_host};
        return e.buf_cf;
    }
}

// Lazily initialise the budget from recommendedMaxWorkingSetSize (called under g_mu).
static void ensure_budget(id<MTLDevice> dev) {
    if (!g_budget && dev)
        g_budget = (size_t)dev.recommendedMaxWorkingSetSize;
}

// Returns a non-zero error string if adding `bytes` would exceed the budget.
static const char *budget_check(size_t bytes) {
    if (!g_budget) return nullptr;  // unlimited
    if (g_total + bytes <= g_budget) return nullptr;
    static char msg[256];
    size_t limit_mib = g_budget >> 20;
    size_t used_mib  = g_total  >> 20;
    size_t ask_mib   = bytes    >> 20;
    snprintf(msg, sizeof msg,
             "stbl: Metal: a buffer of %zu MiB does not fit: %zu MiB of the limit of %zu MiB are taken. A smaller expert cache "
             "(--cache-max-gib, or a larger --reserve) or a smaller --ctx leaves more room\n",
             ask_mib, used_mib, limit_mib);
    return msg;
}

static int find_gpu_exact(uint64_t gpu) {
    for (int i = 0; i < (int)g_bufs.size(); ++i)
        if (g_bufs[i].gpu == gpu) return i;
    return -1;
}

static int find_gpu_range(uint64_t gpu_addr) {
    for (int i = 0; i < (int)g_bufs.size(); ++i) {
        const BufEntry &b = g_bufs[i];
        if (gpu_addr >= b.gpu && gpu_addr < b.gpu + b.size) return i;
    }
    return -1;
}

static int find_cpu_exact(void *cpu) {
    for (int i = 0; i < (int)g_bufs.size(); ++i)
        if (g_bufs[i].cpu == cpu && g_bufs[i].is_host) return i;
    return -1;
}

static int find_cpu_range(const void *cpu_ptr) {
    const uint8_t *p = (const uint8_t *)cpu_ptr;
    for (int i = 0; i < (int)g_bufs.size(); ++i) {
        const BufEntry &b = g_bufs[i];
        if (!b.is_host) continue;
        const uint8_t *base = (const uint8_t *)b.cpu;
        if (p >= base && p < base + b.size) return i;
    }
    return -1;
}

// Swap-and-pop removal (order doesn't matter; O(1)).
static void remove_at(size_t idx) {
    CFRelease(g_bufs[idx].buf_cf);
    g_total -= g_bufs[idx].size;
    if (idx != g_bufs.size() - 1) g_bufs[idx] = g_bufs.back();
    g_bufs.pop_back();
}

// ---- public C API ---------------------------------------------------------------

extern "C" {

int mtl_malloc(void **out, size_t bytes) {
    if (!out) return -1;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device();
    BufEntry e;
    if (!make_buf(bytes, e, false)) { *out = nullptr; return -1; }
    std::lock_guard<std::mutex> lk(g_mu);
    ensure_budget(dev);
    const char *err = budget_check(e.size);
    if (err) {
        CFRelease(e.buf_cf);
        fprintf(stderr, "%s", err);
        *out = nullptr;
        return -1;
    }
    g_bufs.push_back(e);
    g_total += e.size;
    *out = (void *)(uintptr_t)e.gpu;
    return 0;
}

int mtl_free(void *gpu_ptr) {
    uint64_t gpu = (uint64_t)(uintptr_t)gpu_ptr;
    std::lock_guard<std::mutex> lk(g_mu);
    int idx = find_gpu_exact(gpu);
    if (idx < 0) {
        fprintf(stderr, "stbl: mtl_free: unknown gpu ptr 0x%llx\n",
                (unsigned long long)gpu);
        return -1;
    }
    remove_at((size_t)idx);
    return 0;
}

int mtl_malloc_host(void **out, size_t bytes) {
    if (!out) return -1;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device();
    BufEntry e;
    if (!make_buf(bytes, e, true)) { *out = nullptr; return -1; }
    std::lock_guard<std::mutex> lk(g_mu);
    ensure_budget(dev);
    const char *err = budget_check(e.size);
    if (err) {
        CFRelease(e.buf_cf);
        fprintf(stderr, "%s", err);
        *out = nullptr;
        return -1;
    }
    g_bufs.push_back(e);
    g_total += e.size;
    *out = e.cpu;
    return 0;
}

int mtl_free_host(void *cpu_ptr) {
    std::lock_guard<std::mutex> lk(g_mu);
    int idx = find_cpu_exact(cpu_ptr);
    if (idx < 0) {
        fprintf(stderr, "stbl: mtl_free_host: unknown cpu ptr %p\n", cpu_ptr);
        return -1;
    }
    remove_at((size_t)idx);
    return 0;
}

uint64_t mtl_host_to_gpu(const void *cpu_ptr) {
    std::lock_guard<std::mutex> lk(g_mu);
    int idx = find_cpu_range(cpu_ptr);
    if (idx < 0) return 0;
    const BufEntry &b = g_bufs[(size_t)idx];
    uint64_t offset = (const uint8_t *)cpu_ptr - (const uint8_t *)b.cpu;
    return b.gpu + offset;
}

void *mtl_gpu_to_cpu(uint64_t gpu_addr) {
    std::lock_guard<std::mutex> lk(g_mu);
    int idx = find_gpu_range(gpu_addr);
    if (idx < 0) return nullptr;
    const BufEntry &b = g_bufs[(size_t)idx];
    uint64_t offset = gpu_addr - b.gpu;
    return (uint8_t *)b.cpu + offset;
}

void mtl_set_budget(size_t bytes) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_budget = bytes;
}

size_t mtl_budget(void) {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_budget;
}

size_t mtl_allocated(void) {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_total;
}

// What core/engine_load.cu takes for the memory available, of which it leaves `headroom` free and gives the rest to the expert
// cache. So that number, less the headroom, is at most: what the system has available, less the headroom; what is left of the
// working set, less kLater for the buffers allocated after the cache; and the largest buffer, for the cache is one.
int64_t mtl_cache_memory(int64_t available, int64_t headroom) {
    constexpr int64_t kLater = 1ll << 30;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device();
    if (!dev) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    ensure_budget(dev);
    const int64_t limit = (int64_t)g_budget, held = (int64_t)std::max(g_total, (size_t)dev.currentAllocatedSize);
    const int64_t gpu = std::min(limit - held - kLater, (int64_t)dev.maxBufferLength);
    const double g = 1024.0 * 1024 * 1024;
    fprintf(stderr, "stbl: %.1f GiB of memory available, %.1f GiB left free; Metal: %.1f of %.1f GiB taken, buffers of at most %.1f GiB: the "
            "expert cache gets at most %.1f GiB\n", available / g, headroom / g, held / g, limit / g, dev.maxBufferLength / g,
            std::max<int64_t>(0, std::min(available - headroom, gpu)) / g);
    return std::max<int64_t>(0, std::min(available, gpu + headroom));
}

int mtl_mem_info(size_t *free_bytes, size_t *total_bytes) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device();
    if (!dev) return -1;
    size_t total   = (size_t)dev.recommendedMaxWorkingSetSize;
    size_t current = (size_t)dev.currentAllocatedSize;
    if (total_bytes) *total_bytes = total;
    if (free_bytes)  *free_bytes  = current < total ? total - current : 0;
    return 0;
}

}  // extern "C"
