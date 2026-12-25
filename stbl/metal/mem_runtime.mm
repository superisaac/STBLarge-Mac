// The memory of the macOS build (metal/mem_runtime.h).
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdio.h>
#include <sys/mman.h>

#include <algorithm>
#include <map>
#include <mutex>

#include "metal/mem_runtime.h"
#include "metal/metal_runtime.h"

MtlPages g_mtl_pages;

namespace {

struct Buf {
    CFTypeRef obj;  // id<MTLBuffer>, retained here
    uint64_t gpu;
    size_t size;
};

// (The objects here are not destroyed when the process ends: the engine's threads still run.)
std::mutex &g_mu = *new std::mutex;  // for the variables below
// by the address that the engine holds: a GPU address, or one of the pinned window
std::map<uint64_t, Buf> &g_bufs = *new std::map<uint64_t, Buf>;
size_t g_total = 0, g_budget = 0;
// the free ranges of the pinned window: the start and the size of each
std::map<uint64_t, uint64_t> &g_window = *new std::map<uint64_t, uint64_t>;

std::shared_mutex &g_set_mu = *new std::shared_mutex;
id<MTLResidencySet> g_set;

id<MTLDevice> device() { return (__bridge id<MTLDevice>)mtl_device(); }

// The tables, the window and the residency set; under g_mu. An entry of a table takes memory only once its page of the table is
// written: 8 bytes for each 16 KiB of an allocation.
bool ready(id<MTLDevice> dev) {
    if (g_set) return true;
    std::atomic<uint64_t> *t[2];
    for (auto &p : t) {
        void *m = mmap(nullptr, (kMtlSpan >> kMtlPageBits) * sizeof *p, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) return perror("stbl: Metal: the page tables"), false;
        p = (std::atomic<uint64_t> *)m;
    }
    NSError *e = nil;
    MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
    d.initialCapacity = 4096;
    g_set = [dev newResidencySetWithDescriptor:d error:&e];
    if (!g_set) return fprintf(stderr, "stbl: Metal: no residency set: %s\n", e.localizedDescription.UTF8String), false;
    g_window[kMtlHost] = kMtlSpan;
    g_mtl_pages = {t[0], t[1]};
    return true;
}

void map_pages(const Buf &b, uint64_t cpu, bool host, bool live) {
    for (uint64_t at = 0; at < b.size; at += kMtlPage) {
        g_mtl_pages.gpu[(b.gpu + at) >> kMtlPageBits].store(live ? (cpu + at) | 1 : 0, std::memory_order_release);
        if (host) g_mtl_pages.host[(cpu - kMtlHost + at) >> kMtlPageBits].store(live ? (b.gpu + at) | 1 : 0, std::memory_order_release);
    }
}

void window_free(uint64_t at, uint64_t n) {
    auto i = g_window.emplace(at, n).first;
    if (auto next = std::next(i); next != g_window.end() && at + n == next->first) i->second += next->second, g_window.erase(next);
    if (i != g_window.begin())
        if (auto prev = std::prev(i); prev->first + prev->second == at) prev->second += i->second, g_window.erase(i);
}

// n bytes of new memory in the pinned window, 0 when there are none. A range where something else of the process lies is refused by
// the system, and left out of the window from then on.
uint64_t window_alloc(uint64_t n) {
    for (auto i = g_window.begin(); i != g_window.end();) {
        const uint64_t at = i->first, size = i->second;
        if (size < n) {
            ++i;
            continue;
        }
        mach_vm_address_t a = at;
        const bool ok = mach_vm_allocate(mach_task_self(), &a, n, VM_FLAGS_FIXED) == KERN_SUCCESS;
        i = g_window.erase(i);
        if (size > n) i = g_window.emplace(at + n, size - n).first;
        if (ok) return at;
    }
    return 0;
}

int fail(size_t bytes, const char *why) {
    fprintf(stderr, "stbl: Metal: a buffer of %zu MiB: %s\n", bytes >> 20, why);
    return -1;
}

// The engine's threads have no autorelease pool, and an object that is autoreleased without one is never freed: hence the pools here.
int allocate(void **out, size_t bytes, bool host) {
    if (!out) return -1;
    *out = nullptr;
    id<MTLDevice> dev = device();
    if (!dev) return fail(bytes, "no GPU");
    const size_t n = std::max<size_t>(1, (bytes + kMtlPage - 1) >> kMtlPageBits) << kMtlPageBits;
    std::lock_guard<std::mutex> lk(g_mu);
    @autoreleasepool {
        if (!ready(dev)) return -1;
        if (!g_budget) g_budget = (size_t)dev.recommendedMaxWorkingSetSize;
        if (n > g_budget || g_total > g_budget - n) {
            fprintf(stderr, "stbl: Metal: a buffer of %zu MiB does not fit: %zu MiB of the limit of %zu MiB are taken. A smaller expert cache "
                    "(--cache-max-gib, or a larger --reserve) or a smaller --ctx leaves more room\n", n >> 20, g_total >> 20, g_budget >> 20);
            return -1;
        }
        const MTLResourceOptions opt = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;  // (the streams order the work)
        const uint64_t at = host ? window_alloc(n) : 0;
        if (host && !at) return fail(n, "the system has no memory for it");
        id<MTLBuffer> b = !host ? [dev newBufferWithLength:n options:opt]
                                : [dev newBufferWithBytesNoCopy:(void *)at length:n options:opt deallocator:nil];
        const uint64_t gpu = b.gpuAddress, cpu = (uint64_t)(uintptr_t)b.contents;
        if (!b || gpu >= kMtlSpan || n > kMtlSpan - gpu || ((gpu | cpu) & (kMtlPage - 1))) {
            if (at) mach_vm_deallocate(mach_task_self(), at, n), window_free(at, n);
            char why[160];
            if (b) snprintf(why, sizeof why, "the address 0x%llx on the GPU and 0x%llx on the CPU are not ones that this build can keep", gpu, cpu);
            else snprintf(why, sizeof why, "Metal gave none (its largest is %zu MiB)", (size_t)dev.maxBufferLength >> 20);
            return fail(n, why);
        }
        const Buf buf{CFBridgingRetain(b), gpu, n};
        const uint64_t mine = host ? at : gpu;
        g_bufs.emplace(mine, buf), g_total += n;
        map_pages(buf, cpu, host, true);
        {
            std::unique_lock<std::shared_mutex> set(g_set_mu);
            [g_set addAllocation:b];
            [g_set commit];
        }
        *out = (void *)(uintptr_t)mine;
        return 0;
    }
}

int release(void *p, bool host) {
    const uint64_t at = (uint64_t)(uintptr_t)p;
    std::lock_guard<std::mutex> lk(g_mu);
    const auto i = g_bufs.find(at);
    if (i == g_bufs.end() || host != (at >= kMtlHost)) {
        fprintf(stderr, "stbl: Metal: %s of %p, which it did not allocate\n", host ? "cudaFreeHost" : "cudaFree", p);
        return -1;
    }
    const Buf b = i->second;
    @autoreleasepool {
        id<MTLBuffer> o = (__bridge id<MTLBuffer>)b.obj;
        map_pages(b, (uint64_t)(uintptr_t)o.contents, host, false);
        std::unique_lock<std::shared_mutex> set(g_set_mu);
        [g_set removeAllocation:o];
        [g_set commit];
    }
    CFRelease(b.obj);
    if (host) mach_vm_deallocate(mach_task_self(), at, b.size), window_free(at, b.size);
    g_bufs.erase(i), g_total -= b.size;
    return 0;
}

}  // namespace

void *mtl_device_bytes(const void *p, size_t n, const char *call) {
    const uint64_t at = (uint64_t)(uintptr_t)p, gpu = at < kMtlSpan ? at : mtl_host_to_gpu(p);
    char *first = gpu ? (char *)mtl_gpu_to_cpu(gpu) : nullptr, *last = gpu ? (char *)mtl_gpu_to_cpu(gpu + n - 1) : nullptr;
    if (first && last == first + n - 1) return first;
    fprintf(stderr, "stbl: Metal: %s: %zu bytes at %p are not in one allocation of device memory\n", call, n, p);
    return nullptr;
}

const void *mtl_residency() {
    id<MTLDevice> dev = device();
    std::lock_guard<std::mutex> lk(g_mu);
    @autoreleasepool {
        return dev && ready(dev) ? (__bridge const void *)g_set : nullptr;
    }
}
std::shared_mutex &mtl_residency_mutex() { return g_set_mu; }

extern "C" {

int mtl_malloc(void **out, size_t bytes) { return allocate(out, bytes, false); }
int mtl_free(void *gpu_ptr) { return release(gpu_ptr, false); }
int mtl_malloc_host(void **out, size_t bytes) { return allocate(out, bytes, true); }
int mtl_free_host(void *cpu_ptr) { return release(cpu_ptr, true); }

uint64_t mtl_host_to_gpu(const void *cpu_ptr) {
    const uint64_t a = (uint64_t)(uintptr_t)cpu_ptr;
    return a - kMtlHost < kMtlSpan ? mtl_kernel_address(cpu_ptr) : 0;
}
void *mtl_gpu_to_cpu(uint64_t gpu_addr) { return gpu_addr < kMtlSpan ? (void *)(uintptr_t)mtl_other_side(g_mtl_pages.gpu, gpu_addr) : nullptr; }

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
// working set, less `later` for the buffers allocated after the cache; and the largest buffer, for the cache is one.
// later: 1.5 GiB, of which text takes less than 0.1, and up to 5 GiB of what was asked to be left free. There a vision tower finds its
// place, which opens with the first image: NemoChonk-Nano's takes 3.4 GiB with its largest image, and run and serve ask for 2 or more.
int64_t mtl_cache_memory(int64_t available, int64_t headroom, int64_t asked) {
    const int64_t later = (3ll << 29) + std::clamp<int64_t>(asked, 0, 5ll << 30);
    id<MTLDevice> dev = device();
    if (!dev) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_budget) g_budget = (size_t)dev.recommendedMaxWorkingSetSize;
    const int64_t limit = (int64_t)g_budget, held = (int64_t)std::max(g_total, (size_t)dev.currentAllocatedSize);
    const int64_t gpu = std::min(limit - held - later, (int64_t)dev.maxBufferLength);
    const double g = 1024.0 * 1024 * 1024;
    fprintf(stderr, "stbl: %.1f GiB of memory available, %.1f GiB left free (--reserve); Metal: %.1f of %.1f GiB taken, %.1f GiB left for later, "
            "buffers of at most %.1f GiB: the expert cache gets at most %.1f GiB\n", available / g, headroom / g, held / g, limit / g, later / g,
            dev.maxBufferLength / g, std::max<int64_t>(0, std::min(available - headroom, gpu)) / g);
    return std::max<int64_t>(0, std::min(available, gpu + headroom));
}

int mtl_mem_info(size_t *free_bytes, size_t *total_bytes) {
    id<MTLDevice> dev = device();
    if (!dev) return -1;
    const size_t total = (size_t)dev.recommendedMaxWorkingSetSize, taken = (size_t)dev.currentAllocatedSize;
    if (total_bytes) *total_bytes = total;
    if (free_bytes) *free_bytes = taken < total ? total - taken : 0;
    return 0;
}

}  // extern "C"
