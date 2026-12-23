// Metal memory allocator (Phase 2 step 2.1a): MTLBuffer-backed cudaMalloc / cudaMemcpy shim.
// All buffers use MTLStorageModeShared (CPU + GPU visible without blit on Apple Silicon).
// Device pointers (returned by mtl_malloc) == buffer.gpuAddress (a 64-bit GPU virtual address).
// Host pointers   (returned by mtl_malloc_host) == buffer.contents (a CPU virtual address).
// cudaMemcpy is implemented as memcpy between CPU addresses after a GPU→CPU table lookup.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Allocate a Shared MTLBuffer; stores its gpuAddress as a void* in *out. 0 on success.
int mtl_malloc(void **out, size_t bytes);
int mtl_free(void *gpu_ptr);

// Allocate a Shared MTLBuffer for pinned host memory; stores buffer.contents in *out. 0 on success.
int mtl_malloc_host(void **out, size_t bytes);
int mtl_free_host(void *cpu_ptr);

// GPU address of a CPU pointer from mtl_malloc_host (range lookup); 0 if not found.
uint64_t mtl_host_to_gpu(const void *cpu_ptr);
// CPU address of any GPU address in the allocator's table (range lookup); NULL if not found.
void    *mtl_gpu_to_cpu(uint64_t gpu_addr);

// GPU memory information (recommendedMaxWorkingSetSize and currentAllocatedSize from MTLDevice).
int mtl_mem_info(size_t *free_bytes, size_t *total_bytes);

// Budget enforcement (Phase 2 step 2.5).
// Set the maximum bytes the shim may hold simultaneously.  0 means no limit.
// The default after the first allocation is recommendedMaxWorkingSetSize (Metal's hard limit).
// Call this before model load with the computed cache budget to enforce a tighter limit.
void   mtl_set_budget(size_t bytes);
size_t mtl_budget(void);        // current budget (0 = unlimited)
size_t mtl_allocated(void);     // bytes currently held by live allocations

// The memory that core/engine_load.cu sizes the expert cache from: it leaves `headroom` of it free and gives the cache the rest.
// available: what the system has (/proc/meminfo's MemAvailable; metal/proc.cpp).
int64_t mtl_cache_memory(int64_t available, int64_t headroom);

#ifdef __cplusplus
}
#endif
