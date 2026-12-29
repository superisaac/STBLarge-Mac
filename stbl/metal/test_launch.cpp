// launch() of a Metal kernel (metal/launch.h; docs/metal.md, step 2.2): the arguments arrive, the pointers are found and changed, and
// a launch that does not fit its kernel or the GPU throws an error that names the kernel and says what is wrong.
//   python3 stbl/metal/test_programs.py launch    builds this program and runs it
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <chrono>
#include <random>
#include <vector>

#include "kernels.h"
#include "metal/launch.h"
#include "metal/mem_runtime.h"

namespace {

int g_failed = 0;
void say(const std::string &name, bool ok, const std::string &detail = "") {
    printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    fflush(stdout);
    g_failed += !ok;
}
void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CK(x) ck(x, #x)

cudaStream_t g_st = nullptr;
template <class T>
T *dev(const std::vector<T> &v) {
    T *p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
std::vector<T> get(const T *p, size_t n) {
    std::vector<T> v(n);
    CK(cudaStreamSynchronize(g_st));
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
uint32_t bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

struct Inner {
    float v[3];
};
struct Row {
    uint32_t *to;
    int n;
};
struct Table {
    uint32_t *to[4];
    int n[3];
    const uint32_t *from;
    Row row[3];
    uint32_t *two[2][3];
};
constexpr MtlKernel k_args{"test_args"}, k_grid{"test_grid"}, k_add{"test_add"}, k_count{"test_count"};

void test_arguments() {
    uint64_t *out = dev(std::vector<uint64_t>(24, 7));
    const uint8_t *pu8 = dev<uint8_t>({1, 200});
    const int8_t *pi8 = dev<int8_t>({1, -100});
    const uint16_t *pu16 = dev<uint16_t>({1, 60000});
    const __nv_bfloat16 *pbf = dev<__nv_bfloat16>({{1}, {0xc123}});
    const int *pi32 = dev<int>({1, -70000});
    const double *pd = dev<double>({0.0});  // (a double has no type in Metal: the kernel reads its words)
    uint32_t *pinned = nullptr, *d = dev<uint32_t>({0, 0, 0, 0});
    CK(cudaMallocHost(&pinned, 128));
    for (int i = 0; i < 32; i++) pinned[i] = 1000;
    Table t{};
    t.to[0] = d + 1, t.to[1] = pinned + 8, t.to[3] = pinned + 9;  // (the third is null)
    t.n[0] = -1, t.n[1] = 2, t.n[2] = -3, t.from = pinned;
    for (int k = 0; k < 3; k++) t.row[k] = {pinned + 16 + k, 70 + k};
    for (int k = 0; k < 6; k++) t.two[k / 3][k % 3] = pinned + 20 + k;
    Inner in{{1.5f, -2.5f, 3.25f}};
    launch(k_args, 1, 1, 0, g_st, out, (uint8_t)250, (int8_t)-5, (uint16_t)65000, (int16_t)-300, true, -0.1f, -123456789, 4000000000u, in, -1234567890123ll,
           (size_t)12345678901234567890ull, pu8, pi8, pu16, pbf, pi32, pd, t, (const float *)nullptr, true);
    t.to[0] = nullptr, t.n[0] = 9, in.v[0] = 9;  // the launch has its own copy
    const std::vector<uint64_t> got = get(out, 24);
    const std::vector<uint64_t> want = {250, (uint64_t)-5, 65000, (uint64_t)-300, 1, bits(-0.1f), (uint64_t)-123456789, 4000000000u, bits(1.5f), bits(-2.5f), bits(3.25f),
                                        (uint64_t)-1234567890123ll, 12345678901234567890ull, 200, (uint64_t)-100, 60000, 0xc123, (uint64_t)-70000, 0, (uint64_t)-1, 2, (uint64_t)-3, 1, 1};
    std::string bad;
    for (size_t i = 0; i < want.size(); i++)
        if (got[i] != want[i]) bad += " " + std::to_string(i);
    say("an argument of each type arrives", bad.empty(), bad);
    say("so do the pointers in an array of a struct, to device and to pinned memory", get(d, 4) == std::vector<uint32_t>({0, 1000, 0, 0}) && pinned[8] == 1001 && pinned[9] == 1003);
    bool all = true;
    for (int k = 0; k < 3; k++) all = all && pinned[16 + k] == 70u + k;
    for (int k = 0; k < 6; k++) all = all && pinned[20 + k] == 100u + k;
    say("and those in an array of structs and in an array of arrays", all && pinned[0] == 1000 && pinned[10] == 1000 && pinned[26] == 1000);
    launch(k_add, 1, 1, 0, g_st, pinned + 8, 5u);
    CK(cudaStreamSynchronize(g_st));
    say("a pinned pointer is an argument like a device pointer", pinned[8] == 1006);
    launch(k_add, dim3(0), 1, 0, g_st, d, 5u), launch(k_add, dim3(3, 0), 1, 0, g_st, d, 5u), launch(MtlKernel{"no_such_kernel"}, 0, 1, 0, g_st, d);
    say("an empty grid is not launched", get(d, 1)[0] == 0);
}

void test_shapes() {
    std::string bad;
    int shapes = 0;
    for (const dim3 grid : {dim3(1), dim3(5), dim3(3, 4), dim3(2, 3, 4), dim3(1, 1, 7)})
        for (const dim3 block : {dim3(1), dim3(32), dim3(256), dim3(1024), dim3(33), dim3(16, 4), dim3(4, 8, 2)})
            for (const unsigned words : {1u, 100u, 8192u}) {
                const size_t n = (size_t)block.x * block.y * block.z, all = n * grid.x * grid.y * grid.z;
                uint32_t *out = dev(std::vector<uint32_t>(4 * all, 7));
                launch(k_grid, grid, block, words * 4, g_st, out, words);
                const std::vector<uint32_t> v = get(out, 4 * all);
                for (size_t i = 0; i < all && bad.empty(); i++) {
                    const uint32_t g = (uint32_t)(i / n), l = (uint32_t)(i % n);
                    const uint32_t want[4] = {g % grid.x | g / grid.x % grid.y << 8 | g / grid.x / grid.y << 16, l % block.x | l / block.x % block.y << 12 | l / block.x / block.y << 24,
                                              words * (words + 1) / 2, (uint32_t)n};
                    if (memcmp(want, &v[4 * i], 16)) bad = "thread " + std::to_string(l) + " of group " + std::to_string(g) + ", block " + std::to_string(n);
                }
                CK(cudaFree(out));
                shapes++;
            }
    say("grids and blocks of 1 to 3 dimensions, with threadgroup memory up to the GPU's 32 KiB", bad.empty(), bad.empty() ? std::to_string(shapes) + " shapes" : bad);
}

// A table of pointers in device memory, as the engine keeps them: to as many buffers, each its own allocation
void test_table() {
    const uint32_t n = 5000;
    std::vector<uint32_t *> p(n), own(n);
    for (uint32_t i = 0; i < n; i++) {
        if (i % 7) CK(cudaMalloc(&own[i], 8)), p[i] = own[i];
        else CK(cudaMallocHost(&own[i], 8)), CK(cudaHostGetDevicePointer((void **)&p[i], own[i], 0));
        ((uint32_t *)mtl_gpu_to_cpu((uint64_t)p[i]))[0] = i * 11;
    }
    uint32_t **table = dev(p), *out = dev(std::vector<uint32_t>(n));
    launch(MtlKernel{"test_table"}, (n + 255) / 256, 256, 0, g_st, table, out, n);
    const std::vector<uint32_t> v = get(out, n);
    uint32_t right = 0;
    for (uint32_t i = 0; i < n; i++) right += v[i] == i * 12 && ((uint32_t *)mtl_gpu_to_cpu((uint64_t)p[i]))[1] == i * 33;
    say("a kernel follows a table of pointers to 5000 buffers", right == n, std::to_string(right) + " right");
    for (uint32_t i = 0; i < n; i++) CK(i % 7 ? cudaFree(own[i]) : cudaFreeHost(own[i]));
    CK(cudaFree(table)), CK(cudaFree(out));
}

void test_counters() {
    uint32_t *up = dev<uint32_t>({5});
    int *down = dev<int>({5});
    launch(k_count, 40, 256, 0, g_st, up, down, 10000u);
    say("10000 threads add to one counter and take from another", get(up, 1)[0] == 5 + 10000 * 9999 / 2 && get(down, 1)[0] == 5 - 10000);
}

template <class F>
void refused(const std::string &what, const std::vector<std::string> &words, F f) {
    std::string text = "no error";
    try {
        f();
    } catch (const std::exception &e) {
        text = e.what();
    }
    bool all = true;
    for (const std::string &w : words) all = all && text.find(w) != std::string::npos;
    say(what + " is refused", all, text);
}

void test_refusals() {
    uint32_t *d = dev<uint32_t>({1, 2, 3, 4}), local[4] = {};
    refused("a kernel that is not there", {"no_such_kernel", "no Metal version"}, [&] { launch(MtlKernel{"no_such_kernel"}, 1, 1, 0, g_st, d); });
    refused("a pointer to the stack", {"test_add: argument 1: ", "not in device or pinned memory"}, [&] { launch(k_add, 1, 1, 0, g_st, (uint32_t *)local, 5u); });
    refused("a device address that nothing has", {"test_add: argument 1: "}, [&] { launch(k_add, 1, 1, 0, g_st, d + (1ull << 34), 5u); });
    Table t{};
    t.from = local;
    uint64_t *out = dev(std::vector<uint64_t>(24));
    refused("one in a struct", {"test_args: argument 19 (byte 48 of the struct): "}, [&] {
        launch(k_args, 1, 1, 0, g_st, out, (uint8_t)0, (int8_t)0, (uint16_t)0, (int16_t)0, true, 0.f, 0, 0u, Inner{}, 0ll, (size_t)0, (const uint8_t *)nullptr, (const int8_t *)nullptr,
               (const uint16_t *)nullptr, (const __nv_bfloat16 *)nullptr, (const int *)nullptr, (const double *)nullptr, t, (const float *)nullptr, true);
    });
    refused("an argument too few", {"the launch passes 1 arguments, the kernel takes 2"}, [&] { launch(k_add, 1, 1, 0, g_st, d); });
    refused("an argument too many", {"the launch passes 3 arguments, the kernel takes 2"}, [&] { launch(k_add, 1, 1, 0, g_st, d, 5u, 1); });
    refused("an int for a uint", {"argument 2: the launch passes int32, the kernel takes uint32"}, [&] { launch(k_add, 1, 1, 0, g_st, d, 5); });
    refused("a float for a uint", {"argument 2: the launch passes float, the kernel takes uint32"}, [&] { launch(k_add, 1, 1, 0, g_st, d, 5.f); });
    refused("a pointer to another type", {"argument 1: the launch passes a pointer to float, the kernel takes a pointer to uint32"}, [&] { launch(k_add, 1, 1, 0, g_st, (float *)d, 5u); });
    refused("a pointer to values for one to pointers", {"argument 1: the launch passes a pointer to uint32, the kernel takes a pointer to a struct of 8 bytes"},
            [&] { launch(MtlKernel{"test_table"}, 1, 1, 0, g_st, d, d, 1u); });
    refused("a float for a counter", {"argument 1: the launch passes a pointer to float, the kernel takes a pointer to uint32"},
            [&] { launch(k_count, 1, 1, 0, g_st, (float *)d, (int *)d, 1u); });
    refused("a uint for a counter that is an int", {"argument 2: the launch passes a pointer to uint32, the kernel takes a pointer to int32"},
            [&] { launch(k_count, 1, 1, 0, g_st, d, d, 1u); });
    refused("a value for a pointer", {"argument 1: the launch passes uint64, the kernel takes a pointer to uint32"}, [&] { launch(k_add, 1, 1, 0, g_st, (size_t)d, 5u); });
    refused("a kernel with two buffers", {"test_two_buffers", "something else than one struct"}, [&] { launch(MtlKernel{"test_two_buffers"}, 1, 1, 0, g_st, d, 5u); });
    refused("a kernel without a struct", {"test_no_struct", "something else than one struct"}, [&] { launch(MtlKernel{"test_no_struct"}, 1, 1, 0, g_st, d); });
    refused("a block of 2048 threads", {"1 to 1024 threads", "block 2048x1x1"}, [&] { launch(k_add, 1, 2048, 0, g_st, d, 5u); });
    refused("a block of no threads", {"1 to 1024 threads"}, [&] { launch(k_add, 1, 0, 0, g_st, d, 5u); });
    refused("more threadgroup memory than the GPU has", {"leaves it 32768 bytes", "32772 bytes of threadgroup memory"}, [&] { launch(k_grid, 1, 1, 32772, g_st, d, 5u); });
    refused("threadgroup memory for a kernel that takes none", {"it takes no threadgroup memory"}, [&] { launch(k_add, 1, 1, 64, g_st, d, 5u); });
    refused("a launch without the threadgroup memory that its kernel takes", {"it takes threadgroup memory"}, [&] { launch(k_grid, 1, 1, 0, g_st, d, 5u); });
    launch(k_add, 4, 1, 0, g_st, (void *)d, 5u);  // (a pointer to void fits)
    say("after all of these the kernel still runs, and none of them did", get(d, 4) == std::vector<uint32_t>({6, 7, 8, 9}));
}

// The read of STBL_BW_PROBE (metal/ops/bw_probe.metal). A thread writes `out` when all that it read, xored, is 0x12345678. The values are
// random but for one of a thread's own, which makes that so for it: `out` says then whether the thread read all its values and no others.
void test_read() {
    constexpr MtlKernel k_read{"bw_read"};
    constexpr uint32_t kWord = 0x12345678;
    std::mt19937 rng(5);
    uint32_t *out = dev<uint32_t>({0});
    auto read = [&](const uint32_t *p, size_t n, unsigned blocks) {
        const uint32_t zero = 0;
        CK(cudaMemcpy(out, &zero, 4, cudaMemcpyHostToDevice));
        launch(k_read, blocks, 256, 0, g_st, (const void *)p, n, out);
        return get(out, 1)[0];
    };
    int tried = 0, wrong = 0;
    for (const unsigned blocks : {1u, 3u, 512u}) {
        const size_t step = blocks * 256;
        for (const size_t n : {(size_t)1, step - 1, step, 3 * step + 77, 10 * step + 1}) {
            std::vector<uint32_t> x((n + step) * 4);  // (also behind the end)
            for (uint32_t &v : x) v = rng();
            uint32_t *p = dev(x);
            for (const size_t t : {(size_t)0, (size_t)255, step - 1, rng() % step, rng() % std::min(n, step)}) {
                uint32_t own = 0;
                for (size_t i = t; i < n; i += step) own ^= x[4 * i] ^ x[4 * i + 1] ^ x[4 * i + 2] ^ x[4 * i + 3];
                const uint32_t as_it_was = x[4 * t], fits = as_it_was ^ own ^ kWord;  // (a thread without values: one behind the end changes)
                wrong += read(p, n, blocks) != 0;
                CK(cudaMemcpy(p + 4 * t, &fits, 4, cudaMemcpyHostToDevice));
                wrong += read(p, n, blocks) != (t < n ? kWord : 0);
                CK(cudaMemcpy(p + 4 * t, &as_it_was, 4, cudaMemcpyHostToDevice));
                tried += 2;
            }
            CK(cudaFree(p));
        }
    }
    say("bw_read: a thread reads its own values, all of them and no others", !wrong, std::to_string(wrong) + " of " + std::to_string(tried) + " wrong");

    const size_t kFlush = 96 << 20, kMost = 256 << 20;
    uint8_t *flush = nullptr, *p = nullptr;
    CK(cudaMalloc(&flush, kFlush));
    CK(cudaMalloc(&p, kMost));
    CK(cudaMemset(flush, 0, kFlush));
    CK(cudaMemset(p, 0, kMost));
    auto us = [&](size_t bytes) {  // (the best of three medians: other programs use the GPU too)
        double best = 1e9;
        for (int i = 0; i < 3; i++) best = std::min(best, stbl_bw_read_us(p, bytes, flush, kFlush, 0, 5, g_st));
        return best;
    };
    const double none = us(4096), quarter = us(kMost / 4) - none, whole = us(kMost) - none;
    // the same bytes as a matrix: its product with one column is as fast as the GPU reads it (docs/metal.md, Phase 5 item 2)
    const int kRows = 32768, kCols = kMost / 2 / kRows;
    float *x = dev(std::vector<float>(kCols)), *y = dev(std::vector<float>(kRows)), ms = 0;
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    double product = 1e9;
    for (int i = 0; i < 5; i++) {
        stbl_gemv_bf16_n(y, p, x, kCols, kRows, kCols, 0, 0, 1, g_st);
        CK(cudaEventRecord(a, g_st));
        stbl_gemv_bf16_n(y, p, x, kCols, kRows, kCols, 0, 0, 1, g_st);
        CK(cudaEventRecord(b, g_st));
        CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&ms, a, b));
        product = std::min(product, ms * 1e3 - none);
    }
    char d[160];
    snprintf(d, sizeof d, "a launch %.1f us, 64 MiB %.0f more, 256 MiB %.0f more: %.0f GB/s", none, quarter, whole, kMost / whole / 1e3);
    say("stbl_bw_read_us: the time of the read, not of the one before it", none > 0 && none < 100 && whole > 3 * quarter && whole < 5 * quarter, d);
    snprintf(d, sizeof d, "%.0f GB/s", kMost / product / 1e3);
    say("  a matrix of 256 MiB is read as fast by its product with a column", whole > 0.75 * product && whole < 1.33 * product, d);
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    CK(cudaFree(x));
    CK(cudaFree(y));
    CK(cudaFree(out));
    CK(cudaFree(flush));
    CK(cudaFree(p));
}

void time_launches() {
    uint32_t *d = dev(std::vector<uint32_t>(32));
    double best = 1e9;
    const int n = 4000;
    for (int r = 0; r < 10; r++) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < n; k++) launch(k_add, 1, 32, 0, g_st, d, 1u);
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        CK(cudaStreamSynchronize(g_st));
    }
    char t[80];
    snprintf(t, sizeof t, "%.2f us of the CPU each", best / n * 1e6);
    say("40000 launches in a row", get(d, 32) == std::vector<uint32_t>(32, 10 * n), t);
}

}  // namespace

int main(int, char **argv) {
    try {
        std::string why;
        const std::string self = argv[0];
        if (!mtl_add_library((self.substr(0, self.rfind('/')) + "/test_kernels.metallib").c_str(), why)) throw std::runtime_error(why);
        CK(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking));
        test_arguments();
        test_shapes();
        test_table();
        test_counters();
        test_refusals();
        test_read();
        time_launches();
    } catch (const std::exception &e) {
        say("no error", false, e.what());
    }
    printf("test_launch: %d failed\n", g_failed);
    return g_failed ? 1 : 0;
}
