// What the engine's memory sizing stands on, on macOS (docs/metal.md, step 1.4): /proc's counters as metal/proc.cpp writes them, the
// page cache hint, and the bytes that the expert cache may take.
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
    say("the engine's reader of it (core/conc.cu) sees the same", fabs((double)conc_mem_available() - s.mem_avail) < 0.05 * avail);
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
    say("a small system: what it has available decides", mtl_cache_memory(6 * g, head) == 6 * g);
    void *big = nullptr;
    const int64_t largest = mtl_cache_memory(1000 * g, 0);  // the memory is no limit: Metal's
    say("a large one: Metal's largest buffer or working set does", largest > g && largest <= (int64_t)ws - g, gib(largest) + " of a working set of " + gib(ws));
    say("the headroom is the system's, not the GPU's", mtl_cache_memory(1000 * g, head) == largest + head);
    say("that much can be allocated in one buffer", (cudaMalloc)(&big, (size_t)largest) == cudaSuccess, gib(largest));  // (not touched: no memory is taken)
    say("with 1 GiB and more of the working set left for the buffers after it", mtl_cache_memory(1000 * g, 0) <= (int64_t)ws - largest - g);
    (cudaFree)(big);
    mtl_set_budget(3 * g);
    say("a lower budget lowers it", mtl_cache_memory(1000 * g, 0) <= 2 * g && mtl_cache_memory(1000 * g, 0) > g);
    mtl_set_budget(g / 2);
    say("and none is left under 1 GiB of it", mtl_cache_memory(1000 * g, 0) == 0);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return printf("usage: test_memory DIR\n"), 2;
    try {
        test_counters();
        test_drop(argv[1]);
        test_cache_memory();
    } catch (const std::exception &e) {
        say("no error", false, e.what());
    }
    printf("test_memory: %d failed\n", g_failed);
    return g_failed ? 1 : 0;
}
