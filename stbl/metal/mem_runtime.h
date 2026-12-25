// The memory of the macOS build (docs/metal.md, section 5.3): what cudaMalloc, cudaMallocHost, cuMemAlloc and their frees stand on.
//
// Every allocation is a shared MTLBuffer: the CPU and the GPU use the same bytes, with no copy between them. What the engine holds
// is an address: for device memory the buffer's GPU address, for pinned host memory its CPU address. The two kinds cannot be
// mistaken for each other: GPU addresses are below kMtlSpan, and pinned memory lies in a window of its own at kMtlHost.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <atomic>
#include <shared_mutex>
extern "C" {
#endif

// Device memory (cudaMalloc): its GPU address in *out. 0 on success; -1 when it does not fit, with the reason on stderr.
int mtl_malloc(void **out, size_t bytes);
int mtl_free(void *gpu_ptr);

// Pinned host memory (cudaMallocHost): its CPU address in *out.
int mtl_malloc_host(void **out, size_t bytes);
int mtl_free_host(void *cpu_ptr);

// The GPU address of pinned memory, 0 when cpu_ptr is not in any; the CPU address of a GPU address of either kind, or NULL.
uint64_t mtl_host_to_gpu(const void *cpu_ptr);
void *mtl_gpu_to_cpu(uint64_t gpu_addr);

// Metal's own numbers: its working set (recommendedMaxWorkingSetSize) and what of it is not allocated yet. 0, or -1 without a GPU.
int mtl_mem_info(size_t *free_bytes, size_t *total_bytes);

// The most bytes that the allocations may take together (docs/metal.md, section 5.4). 0: Metal's working set, which is the default.
void mtl_set_budget(size_t bytes);
size_t mtl_budget(void);     // 0 before the first allocation, when none was set
size_t mtl_allocated(void);  // the bytes of the live allocations, each in whole pages

// The memory that core/engine_load.cu sizes the expert cache from: it leaves `headroom` of it free and gives the cache the rest.
// available: what the system has; asked: what of the headroom is not the engine's own (--reserve, and what run and serve add to it).
int64_t mtl_cache_memory(int64_t available, int64_t headroom, int64_t asked);

// What the system has available, in bytes, or -1: MemAvailable of the /proc/meminfo that metal/proc.cpp writes. vision_mem.py asks for
// it before it takes memory for an image.
int64_t mtl_available(void);

#ifdef __cplusplus
}  // extern "C"

// The pages of the live allocations. An allocation is made of whole pages that it shares with no other one, so a page tells where an
// address belongs: gpu[a >> kMtlPageBits] of a GPU address a is the CPU address of its page, and host[(a - kMtlHost) >> kMtlPageBits]
// of a pinned address a the GPU address of its page, each with bit 0 set; 0 is a page of no allocation. They are read without a lock,
// because the launch of a kernel asks for each of its pointers.
constexpr int kMtlPageBits = 14;
constexpr uint64_t kMtlPage = 1ull << kMtlPageBits, kMtlSpan = 1ull << 40, kMtlHost = 1ull << 44;
struct MtlPages {
    std::atomic<uint64_t> *gpu, *host;  // null before the first allocation
};
extern MtlPages g_mtl_pages;

inline uint64_t mtl_other_side(const std::atomic<uint64_t> *pages, uint64_t at) {
    const uint64_t e = pages ? pages[at >> kMtlPageBits].load(std::memory_order_acquire) : 0;
    return e ? (e & ~1ull) + (at & (kMtlPage - 1)) : 0;
}

// What a kernel gets for a pointer that the engine passes: device memory's address as it is, and pinned memory's GPU address; 0 for
// any other pointer. The GPU says nothing when a kernel reads or writes an address without a buffer: a read gives 0, a write is
// lost, and the command buffer completes without an error (measured on an M2 Max). So a launch checks its pointers here.
inline uint64_t mtl_kernel_address(const void *p) {
    const uint64_t a = (uint64_t)(uintptr_t)p;
    if (a < kMtlSpan) return mtl_other_side(g_mtl_pages.gpu, a) ? a : 0;
    return a - kMtlHost < kMtlSpan ? mtl_other_side(g_mtl_pages.host, a - kMtlHost) : 0;
}

// The CPU address of the n bytes at p that a call names as device memory (pinned memory counts too, as in CUDA); null, and a line that names
// the call, when they are not in one allocation.
void *mtl_device_bytes(const void *p, size_t n, const char *call);

// id<MTLResidencySet> of every live allocation, for the command queues (null without a GPU). The set's methods are not thread-safe, and
// the commit of a command buffer reads it: the allocator changes it under this mutex, and a commit holds it shared.
const void *mtl_residency();
std::shared_mutex &mtl_residency_mutex();
#endif
