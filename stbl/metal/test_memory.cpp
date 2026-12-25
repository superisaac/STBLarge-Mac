// The memory of the macOS build (docs/metal.md): what the engine's sizing stands on (step 1.4), which is /proc's counters as
// metal/proc.cpp writes them, the page cache hint and the bytes that the expert cache may take; and the allocations (step 2.1a), whose
// addresses the CPU and the GPU sides find from each other.
//   python3 stbl/metal/test_programs.py memory    builds this program and runs it
#include "model.cu"  // core/memguard.h's parsers are in its anonymous namespace

#include "metal/mem_runtime.h"

namespace {

int g_failed = 0;
void say(const std::string &name, bool ok, const std::string &detail = "") {
    printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    g_failed += !ok;
}
std::string gib(double b) {
    char t[32];
    snprintf(t, sizeof t, "%.2f GiB", b / (1 << 30));
    return t;
}

// vm_stat's count of pages on the line that starts with `name`, in bytes
double vm_stat(const char *name) {
    double v = -1;
    FILE *p = popen("vm_stat", "r");
    for (char line[256]; fgets(line, sizeof line, p);)
        if (!strncmp(line, name, strlen(name))) v = atof(line + strcspn(line, "0123456789")) * getpagesize();
    pclose(p);
    return v;
}

void test_counters() {
    const MgSample s = mg_sample(1.5);
    const double avail = vm_stat("Pages free") + vm_stat("Pages speculative") + vm_stat("Pages purgeable") + vm_stat("File-backed pages");
    say("MemAvailable is the free, purgeable and file-backed pages of vm_stat", fabs(s.mem_avail - avail) < 0.05 * avail,
        gib(s.mem_avail) + " and " + gib(avail));
    say("the engine's reader of it (core/conc.cu) sees the same, and so does vision_mem.py's",
        fabs((double)conc_mem_available() - s.mem_avail) < 0.05 * avail && fabs((double)mtl_available() - s.mem_avail) < 0.05 * avail);
    say("the free memory is a part of it, and the swap and the faults are counted", s.mem_free > 0 && s.mem_free <= s.mem_avail &&
        s.swap_free >= 0 && s.pswpin >= 0 && s.pswpout >= 0 && s.self_majflt >= 0 && s.t == 1.5);
    say("what macOS does not count is absent", s.psi_some == -1 && s.self_swap == -1 && !fopen("/proc/buddyinfo", "r"));
}

void test_drop(const std::string &dir) {
    const std::string path = dir + "/f";
    const size_t page = getpagesize(), n = 200 * page + 100;
    std::vector<uint8_t> b(n), got(n);
    for (size_t i = 0; i < n; i++) b[i] = (uint8_t)(i * 31 + i / page);
    FILE *f = fopen(path.c_str(), "wb");
    if (!f || fwrite(b.data(), 1, n, f) != n || fclose(f)) throw std::runtime_error("cannot write " + path);
    const int fd = open(path.c_str(), O_RDONLY);
    auto in = [&](size_t first, size_t count) {  // pages of the file in the page cache
        char *p = (char *)mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
        std::vector<char> v(201);
        mincore(p, n, v.data());
        munmap(p, n);
        return (size_t)std::count_if(v.begin() + first, v.begin() + first + count, [](char c) { return c & MINCORE_INCORE; });
    };
    const size_t before = in(0, 201);
    const int e = posix_fadvise(fd, 10 * page + 1, 20 * page, POSIX_FADV_DONTNEED);  // whole pages of it: 11 to 29
    const size_t hole = in(11, 19), rest = in(0, 11) + in(30, 171);
    say("POSIX_FADV_DONTNEED drops the whole pages of its range", !e && before == 201 && hole == 0 && rest == 182,
        std::to_string(before) + " pages cached, then " + std::to_string(hole) + " in the range and " + std::to_string(rest) + " around it");
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    say("and with a length of 0 the file's, to its end", in(0, 201) == 0, std::to_string(in(0, 201)) + " left");
    say("nothing written is lost", pread(fd, got.data(), n, 0) == (ssize_t)n && got == b);
    close(fd);
}

void test_cache_memory() {
    const int64_t g = 1ll << 30, head = 4 * g;
    size_t left = 0, ws = 0;
    CK(cudaMemGetInfo(&left, &ws));
    const int64_t later = 3 * g / 2;
    say("a small system: what it has available decides", mtl_cache_memory(6 * g, head, 0) == 6 * g);
    void *big = nullptr;
    const int64_t largest = mtl_cache_memory(1000 * g, 0, 0);  // the memory is no limit: Metal's
    say("a large one: Metal's largest buffer or working set does", largest > g && largest <= (int64_t)ws - later, gib(largest) + " of a working set of " + gib(ws));
    say("the engine's own headroom is the system's, not the GPU's", mtl_cache_memory(1000 * g, head, 0) == largest + head);
    say("that much can be allocated in one buffer", (cudaMalloc)(&big, (size_t)largest) == cudaSuccess, gib(largest));  // (not touched: no memory is taken)
    say("with 1.5 GiB and more of the working set left for the buffers after it", mtl_cache_memory(1000 * g, 0, 0) <= (int64_t)ws - largest - later);
    (cudaFree)(big);
    mtl_set_budget(9 * g);
    const int64_t all = mtl_cache_memory(1000 * g, head, 0) - head;
    say("a lower budget lowers it", all <= 9 * g - later && all > 9 * g - later - g / 4, gib(all) + " of 9");
    say("what is asked for beyond that headroom is left on the GPU's side too, up to 5 GiB", mtl_cache_memory(1000 * g, head + 2 * g, 2 * g) == all + head &&
        mtl_cache_memory(1000 * g, head + 20 * g, 20 * g) == all + head + 15 * g && mtl_cache_memory(1000 * g, g, -3 * g) == all + g);
    mtl_set_budget(g / 2);
    say("and none is left under 1.5 GiB of it", mtl_cache_memory(1000 * g, 0, 0) == 0);
}

// One allocation: the address the engine holds, the bytes, and whether it is pinned memory
struct Mem {
    char *p;
    size_t n;
    bool host;
};
cudaError_t get(Mem &a) { return a.host ? (cudaMallocHost)(&a.p, a.n) : (cudaMalloc)(&a.p, a.n); }
cudaError_t give(const Mem &a) { return a.host ? (cudaFreeHost)(a.p) : (cudaFree)(a.p); }

// what is wrong with one live allocation, or nullptr: the byte `at` of it from both sides, and a copy in and out over [at, at + len)
const char *wrong(const Mem &a, size_t at, size_t len, uint32_t seed) {
    char *q = a.p + at;
    const uint64_t gpu = a.host ? mtl_host_to_gpu(q) : (uint64_t)q;
    char *cpu = (char *)mtl_gpu_to_cpu(gpu);
    if (!gpu || !cpu || (a.host && cpu != q)) return "the two addresses";
    if (mtl_kernel_address(q) != gpu) return "a kernel's address";
    if (void *d = nullptr; a.host && (cudaHostGetDevicePointer(&d, q, 0) != cudaSuccess || (uint64_t)d != gpu)) return "cudaHostGetDevicePointer";
    std::vector<uint8_t> v(len), w(len);
    for (size_t i = 0; i < len; i++) v[i] = (uint8_t)((seed + i) * 2654435761u >> 24);
    if (cudaMemcpy(q, v.data(), len, a.host ? cudaMemcpyHostToHost : cudaMemcpyHostToDevice) != cudaSuccess) return "a copy in";
    if (memcmp(cpu, v.data(), len)) return "the bytes at the CPU's address";
    if (cudaMemcpy(w.data(), (void *)gpu, len, cudaMemcpyDeviceToHost) != cudaSuccess || v != w) return "a copy out by the GPU's address";
    return nullptr;
}

void test_allocations() {
    const size_t before = mtl_allocated();
    std::mt19937_64 r(7);
    std::vector<Mem> live;
    std::string bad;
    size_t held = 0, most = 0;
    int made = 0;
    for (int step = 0; step < 6000 && bad.empty(); step++) {
        if (live.empty() || (r() % 100 < 55 && held < (size_t)1 << 30)) {
            Mem a{nullptr, (size_t)1 << r() % 26, (r() & 1) != 0};
            a.n += r() % a.n;
            if (get(a) != cudaSuccess) bad = "an allocation failed";
            if (a.host != ((uint64_t)a.p - kMtlHost < kMtlSpan)) bad = "pinned memory and its window";
            live.push_back(a), held += a.n, made++, most = std::max(most, live.size());
        }
        Mem &a = live[r() % live.size()];
        const size_t at = r() % a.n, len = std::min<size_t>(a.n - at, 1 + r() % 5000);
        if (const char *w = wrong(a, at, len, (uint32_t)step)) bad = w;
        if (r() % 100 < 45) {
            const Mem b = a;
            const uint64_t gpu = b.host ? mtl_host_to_gpu(b.p) : (uint64_t)b.p;
            if (give(b) != cudaSuccess || mtl_kernel_address(b.p) || mtl_gpu_to_cpu(gpu)) bad = "an address after its memory was freed";
            held -= b.n, a = live.back(), live.pop_back();
        }
    }
    std::vector<std::pair<uint64_t, size_t>> at;
    for (const Mem &a : live) at.push_back({a.host ? mtl_host_to_gpu(a.p) : (uint64_t)a.p, a.n});
    std::sort(at.begin(), at.end());
    for (size_t i = 1; i < at.size(); i++)
        if (at[i - 1].first + at[i - 1].second > at[i].first) bad = "two allocations overlap";
    for (const Mem &a : live) give(a);
    say("random allocations of both kinds, found from both sides at every step", bad.empty() && mtl_allocated() == before,
        bad.empty() ? std::to_string(made) + " made, up to " + std::to_string(most) + " at once" : bad);
}

void test_wrong_pointers() {
    char *d = nullptr, *h = nullptr, local[8] = {};
    CK((cudaMalloc)(&d, 100));
    CK((cudaMallocHost)(&h, 100));
    say("each kind is freed by its own call only", (cudaFree)(h) != cudaSuccess && (cudaFreeHost)(d) != cudaSuccess && (cudaFree)(d + 16384) != cudaSuccess);
    void *q = local;
    say("memory that is not pinned has no GPU address", !mtl_kernel_address(local) && cudaHostGetDevicePointer(&q, local, 0) == cudaErrorInvalidValue && !q);
    char *none = d + (1ull << 34);  // no allocation of this test is there
    say("a copy or a fill at an address without memory is refused", cudaMemcpy(none, local, 8, cudaMemcpyHostToDevice) == cudaErrorInvalidValue &&
        cudaMemcpy(local, none, 8, cudaMemcpyDeviceToHost) == cudaErrorInvalidValue && cudaMemset(none, 0, 8) == cudaErrorInvalidValue);
    say("a copy of nothing needs no address", cudaMemcpy(nullptr, nullptr, 0, cudaMemcpyHostToDevice) == cudaSuccess);
    CUdeviceptr c = 0;
    const bool made = cuMemAlloc(&c, 4) == CUDA_SUCCESS && c;
    say("cuMemAlloc gives device memory", made && !wrong({(char *)c, 4, false}, 0, 4, 1) && cuMemFree(c) == CUDA_SUCCESS && cuMemFree(c) != CUDA_SUCCESS);
    (cudaFree)(d), (cudaFreeHost)(h);
}

void test_threads() {
    const size_t before = mtl_allocated();
    std::atomic<int> bad{0};
    std::vector<std::thread> t;
    for (int k = 0; k < 8; k++)
        t.emplace_back([&, k] {
            std::mt19937_64 r(k);
            std::vector<Mem> live;
            for (int step = 0; step < 1500; step++) {
                if (live.size() < 20) {
                    Mem a{nullptr, 1 + r() % 100000, (r() & 1) != 0};
                    bad += get(a) != cudaSuccess;
                    live.push_back(a);
                }
                Mem &a = live[r() % live.size()];
                const size_t at = r() % a.n;
                bad += wrong(a, at, std::min<size_t>(a.n - at, 100), (uint32_t)step) != nullptr;
                if (r() & 1) give(a), a = live.back(), live.pop_back();
            }
            for (const Mem &a : live) give(a);
        });
    for (auto &x : t) x.join();
    say("8 threads at once", !bad && mtl_allocated() == before, std::to_string(bad.load()) + " wrong");
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return printf("usage: test_memory DIR\n"), 2;
    try {
        test_counters();
        test_drop(argv[1]);
        test_allocations();
        test_wrong_pointers();
        test_threads();
        test_cache_memory();
    } catch (const std::exception &e) {
        say("no error", false, e.what());
    }
    printf("test_memory: %d failed\n", g_failed);
    return g_failed ? 1 : 0;
}
