// Streams, events, copies and fills on Metal (docs/metal.md, step 2.1b), each against what the same calls do to a model in the CPU's
// memory. The program links the library, so these are the calls that the engine makes.
//   python3 stbl/metal/test_programs.py streams    builds this program and runs it
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "metal/mem_runtime.h"
#include "metal/stream.h"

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
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class T>
T *dev(size_t n) {
    T *p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
template <class T>
T *pinned(size_t n) {
    T *p = nullptr;
    CK(cudaMallocHost(&p, n * sizeof(T)));
    return p;
}
cudaStream_t new_stream() {
    cudaStream_t s = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    return s;
}
cudaEvent_t new_event() {
    cudaEvent_t e = nullptr;
    CK(cudaEventCreate(&e));
    return e;
}

// ---- the kernels of metal/test_kernels.metal ----

void run(cudaStream_t st, const char *kernel, unsigned threads, const void *args, size_t bytes) {
    std::string why;
    const MtlPipeline *p = mtl_pipeline(kernel, why);
    if (!p) throw std::runtime_error(why);
    const unsigned g[3] = {(threads + 255) / 256, 1, 1}, t[3] = {256, 1, 1};
    CK(mtl_dispatch(st, *p, g, t, 0, args, bytes));
}
struct MixArgs {
    uint64_t dst, src;
    uint32_t n, mul, add;
};
void mix(cudaStream_t st, uint32_t *dst, const uint32_t *src, uint32_t n, uint32_t mul, uint32_t add) {
    const MixArgs a{mtl_kernel_address(dst), mtl_kernel_address(src), n, mul, add};
    run(st, "test_mix", n, &a, sizeof a);
}
void cpu_mix(uint32_t *dst, const uint32_t *src, uint32_t n, uint32_t mul, uint32_t add) {
    std::vector<uint32_t> s(src, src + n);
    for (uint32_t i = 0; i < n; i++) dst[i] = s[(i * 5u + 3u) % n] * mul + add;
}
uint32_t *g_spin = nullptr;  // test_spin's memory: one for each use at a time
struct SpinArgs {
    uint64_t out;
    uint32_t steps;
};
uint32_t g_ms = 0;  // the steps of 1 ms
void spin(cudaStream_t st, double ms, int which = 0) {
    const SpinArgs a{mtl_kernel_address(g_spin + 65536 * (size_t)which), (uint32_t)std::max(1.0, ms * g_ms)};
    run(st, "test_spin", 65536, &a, sizeof a);
}
void calibrate() {
    g_spin = dev<uint32_t>(65536 * 8);
    CK(cudaMemset(g_spin, 0, 65536 * 8 * 4));
    cudaStream_t s = new_stream();
    g_ms = 1000;
    for (int k = 0; k < 8; k++) {
        double best = 1e9;
        for (int r = 0; r < 4; r++) {
            const double t = now();
            spin(s, 5);
            CK(cudaStreamSynchronize(s));
            best = std::min(best, now() - t);
        }
        g_ms = (uint32_t)std::min(4e9, std::max(1.0, g_ms * std::min(20.0, 5e-3 / best)));
    }
    CK(cudaStreamDestroy(s));
}

// ---- the tests ----

void test_order() {
    const uint32_t n = 4096;
    uint32_t *x[2] = {dev<uint32_t>(n), dev<uint32_t>(n)};
    std::vector<uint32_t> v(n), got(n);
    for (int cut : {0, 7, 1}) {  // a record after each `cut` launches
        cudaStream_t s = new_stream();
        cudaEvent_t e = new_event();
        for (uint32_t i = 0; i < n; i++) v[i] = i * 77;
        CK(cudaMemcpy(x[0], v.data(), n * 4, cudaMemcpyHostToDevice));
        const int launches = cut == 1 ? 1500 : 6000;
        for (int k = 0; k < launches; k++) {
            mix(s, x[~k & 1], x[k & 1], n, 2 * k + 3, k);
            cpu_mix(v.data(), v.data(), n, 2 * k + 3, k);
            if (cut && k % cut == 0) CK(cudaEventRecord(e, s));
        }
        CK(cudaMemcpyAsync(got.data(), x[launches & 1], n * 4, cudaMemcpyDeviceToHost, s));
        say(std::to_string(launches) + " launches, each on the last one's output, " + (cut ? "a record after each " + std::to_string(cut) : "no record between them"), got == v);
        CK(cudaStreamDestroy(s)), CK(cudaEventDestroy(e));
    }
    cudaStream_t s = new_stream();
    const volatile uint32_t *seen = (const uint32_t *)mtl_gpu_to_cpu((uint64_t)x[0]);
    CK(cudaMemset(x[0], 0, 4));
    for (int k = 0; k < 100; k++) mix(s, x[0], x[0], 1, 1, 1);  // each adds 1
    for (const double t = now(); *seen < 64 && now() - t < 1;) std::this_thread::yield();
    const uint32_t early = *seen;
    CK(cudaStreamSynchronize(s));
    say("of 100 launches the GPU runs the first 64 while nobody waits for them", early == 64 && *seen == 100, std::to_string(early));
    CK(cudaStreamDestroy(s));
    CK(cudaFree(x[0])), CK(cudaFree(x[1]));
}

// A random program on one stream: every call that puts something on it, with the same done to a model
struct Program {
    static constexpr size_t N = 40000;  // bytes of each memory
    std::mt19937 r;
    cudaStream_t s = new_stream();
    cudaEvent_t e = new_event();
    uint8_t *real[3];                // two of device memory, one pinned
    std::vector<uint8_t> model[3];
    int which, calls[12] = {};
    std::string bad;
    Program(unsigned seed, int which_) : r(seed), which(which_) {
        for (int k = 0; k < 3; k++) {
            real[k] = k < 2 ? dev<uint8_t>(N) : pinned<uint8_t>(N);
            model[k].resize(N);
            for (auto &b : model[k]) b = (uint8_t)r();
            CK(cudaMemcpy(real[k], model[k].data(), N, k < 2 ? cudaMemcpyHostToDevice : cudaMemcpyHostToHost));
        }
    }
    ~Program() {
        cudaStreamDestroy(s), cudaEventDestroy(e);
        cudaFree(real[0]), cudaFree(real[1]), cudaFreeHost(real[2]);
    }
    size_t below(size_t n) { return r() % n; }
    void check(const char *when) {
        for (int k = 0; k < 3; k++) {
            const uint8_t *p = k < 2 ? (const uint8_t *)mtl_gpu_to_cpu((uint64_t)real[k]) : real[k];
            for (size_t i = 0; i < N && bad.empty(); i++)
                if (p[i] != model[k][i]) bad = std::string(when) + ": memory " + std::to_string(k) + " at " + std::to_string(i);
        }
    }
    void step() {
        const int op = (int)below(12);
        calls[op]++;
        const size_t unit = (size_t)1 << below(5), n = (1 + below(below(4) ? 600 : 12000)) / unit * unit + (unit > 1 ? unit : 0);  // aligned to a unit, often
        const int a = (int)below(3), b = (int)below(3);
        const size_t at = below((N - n) / unit) * unit, from = below((N - n) / unit) * unit;
        switch (op) {
        case 0: case 1: {  // between two memories, or two ranges of one that do not touch
            if (a == b && (at < from + n && from < at + n)) return;
            const cudaMemcpyKind k = a < 2 ? b < 2 ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice : b < 2 ? cudaMemcpyDeviceToHost : cudaMemcpyHostToHost;
            if (a == 2 && b == 2) CK(cudaStreamSynchronize(s));  // (the host's own copy)
            CK(cudaMemcpyAsync(real[a] + at, real[b] + from, n, k, s));
            memcpy(&model[a][at], &model[b][from], n);
            break;
        }
        case 2: {  // from memory that is not pinned: its bytes are taken before the call returns
            std::vector<uint8_t> v(n);
            for (auto &x : v) x = (uint8_t)r();
            memcpy(&model[a & 1][at], v.data(), n);
            CK(cudaMemcpyAsync(real[a & 1] + at, v.data(), n, cudaMemcpyHostToDevice, s));
            std::fill(v.begin(), v.end(), 0xee);
            break;
        }
        case 3: {  // to memory that is not pinned: it is there when the call returns
            std::vector<uint8_t> v(n);
            CK(cudaMemcpyAsync(v.data(), real[a & 1] + at, n, cudaMemcpyDeviceToHost, s));
            if (memcmp(v.data(), &model[a & 1][at], n)) bad = "a copy to memory that is not pinned";
            break;
        }
        case 4: {
            const int v = (int)r();
            CK(cudaMemsetAsync(real[a & 1] + at, v, n, s));
            memset(&model[a & 1][at], v, n);
            break;
        }
        case 5: {
            const uint32_t v = r();
            const size_t w = at / 4 * 4;
            if (cuStreamWriteValue32(s, (CUdeviceptr)(real[a & 1] + w), v, CU_STREAM_WRITE_VALUE_DEFAULT) != CUDA_SUCCESS) bad = "cuStreamWriteValue32";
            memcpy(&model[a & 1][w], &v, 4);
            break;
        }
        case 6: {  // rows
            const size_t w = std::max<size_t>(1, n / 16), dp = w + below(3) * unit, sp = w + below(3) * unit, h = 1 + below(12);
            const size_t to = below((N - dp * h) / unit) * unit, off = below((N - sp * h) / unit) * unit;
            CK(cudaMemcpy2DAsync(real[0] + to, dp, real[1] + off, sp, w, h, cudaMemcpyDeviceToDevice, s));
            for (size_t i = 0; i < h; i++) memcpy(&model[0][to + i * dp], &model[1][off + i * sp], w);
            break;
        }
        case 7: case 8: {
            const uint32_t m = 1 + (uint32_t)below(N / 4), mul = r(), add = r();
            mix(s, (uint32_t *)real[a & 1], (uint32_t *)real[~a & 1], m, mul, add);
            cpu_mix((uint32_t *)model[a & 1].data(), (uint32_t *)model[~a & 1].data(), m, mul, add);
            break;
        }
        case 9: spin(s, 0.01 * below(20), which); break;
        case 10:
            if (below(2)) CK(cudaEventRecord(e, s));
            else if (cudaError_t q = cudaStreamQuery(s); q != cudaSuccess && q != cudaErrorNotReady) CK(q);
            break;
        case 11:
            if (below(4)) break;
            CK(below(2) ? cudaStreamSynchronize(s) : cudaDeviceSynchronize());
            check("after a synchronization");
        }
    }
};

void test_programs() {
    std::string bad;
    int calls[12] = {};
    for (unsigned seed = 0; seed < 12 && bad.empty(); seed++) {
        Program p(seed, 0);
        for (int k = 0; k < 2500 && p.bad.empty(); k++) p.step();
        CK(cudaStreamSynchronize(p.s));
        p.check("at the end");
        bad = p.bad.empty() ? "" : "seed " + std::to_string(seed) + ", " + p.bad;
        for (int k = 0; k < 12; k++) calls[k] += p.calls[k];
    }
    say("random copies, fills, writes and launches on a stream", bad.empty(), bad.empty() ? "12 programs of 2500 calls" : bad);

    std::vector<std::thread> t;
    std::vector<std::string> bads(6);
    std::atomic<bool> stop{false};
    std::vector<std::unique_ptr<Program>> ps;
    for (int k = 0; k < 6; k++) ps.emplace_back(new Program(100 + k, k));
    std::thread asker([&] {  // the engine's reader asks for events that the main thread records
        while (!stop)
            for (auto &p : ps)
                if (cudaError_t e = cudaEventQuery(p->e); e != cudaSuccess && e != cudaErrorNotReady) bads[0] = "cudaEventQuery";
    });
    for (int k = 0; k < 6; k++)
        t.emplace_back([&, k] {
            try {
                for (int i = 0; i < 2500 && ps[k]->bad.empty(); i++) ps[k]->step();
                CK(cudaStreamSynchronize(ps[k]->s));
                ps[k]->check("at the end");
                if (!ps[k]->bad.empty()) bads[k] = ps[k]->bad;
            } catch (const std::exception &e) {
                bads[k] = e.what();
            }
        });
    for (auto &x : t) x.join();
    stop = true, asker.join();
    std::string all;
    for (auto &b : bads) all += b.empty() ? "" : b + "; ";
    say("the same on 6 streams, a thread each, and a thread that asks for their events", all.empty(), all);
}

void test_events() {
    const uint32_t n = 4096;
    uint32_t *x = dev<uint32_t>(n), *h = pinned<uint32_t>(n);
    cudaStream_t s = new_stream();
    cudaEvent_t e = new_event(), before = new_event();
    say("an event that was never recorded is over, and has no time", cudaEventQuery(e) == cudaSuccess && cudaEventSynchronize(e) == cudaSuccess &&
        [&] { float ms; return cudaEventElapsedTime(&ms, e, before) == cudaErrorInvalidResourceHandle; }());
    CK(cudaEventRecord(e, s));
    say("one recorded on an idle stream is over at once", cudaEventQuery(e) == cudaSuccess);
    int right = 0, early = 0, asked = 0;
    const int rounds = 40;
    CK(cudaMemset(x, 0, n * 4));
    for (int k = 0; k < rounds; k++) {  // the engine's layer: scores to the host, an event, more work, the host waits for the event
        spin(s, 0.3);
        CK(cudaMemsetAsync(x, k + 1, n * 4, s));
        CK(cudaMemcpyAsync(h, x, n * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaEventRecord(e, s));
        asked += cudaEventQuery(e) == cudaErrorNotReady;
        spin(s, 6);
        CK(cudaEventRecord(before, s));  // (commits the long kernel)
        CK(cudaEventSynchronize(e));
        const uint32_t want = (uint32_t)(k + 1) * 0x01010101u;
        right += std::count(h, h + n, want) == n && cudaEventQuery(e) == cudaSuccess;
        early += cudaEventQuery(before) == cudaErrorNotReady;
        CK(cudaStreamSynchronize(s));
        if (cudaEventQuery(before) != cudaSuccess) right = -1000;
    }
    say("the host sees what was written before a record", right == rounds, std::to_string(right) + " of " + std::to_string(rounds));
    say("while the kernel behind it still runs", early > rounds * 3 / 4, std::to_string(early) + " of " + std::to_string(rounds));
    say("and it was not over when it was recorded", asked > rounds * 3 / 4, std::to_string(asked) + " of " + std::to_string(rounds));

    float ms = 0;
    CK(cudaEventRecord(before, s));
    spin(s, 8);
    CK(cudaEventRecord(e, s));
    const bool not_yet = cudaEventElapsedTime(&ms, before, e) == cudaErrorNotReady;
    const double t0 = now();
    CK(cudaEventSynchronize(e));
    const double t = (now() - t0) * 1e3;
    CK(cudaEventElapsedTime(&ms, before, e));
    char d[80];
    snprintf(d, sizeof d, "%.2f ms, %.2f by the CPU's clock", ms, t);
    say("cudaEventElapsedTime of a kernel of 8 ms", not_yet && ms > 5 && ms < 20 && ms < t + 1, d);
    CK(cudaEventRecord(before, s)), spin(s, 1), CK(cudaEventRecord(e, s)), spin(s, 1);
    CK(cudaEventSynchronize(e));
    CK(cudaEventElapsedTime(&ms, before, e));
    say("its times are there as soon as the events are over", ms > 0.3 && ms < 10);

    CK(cudaEventRecord(e, s)), spin(s, 5), CK(cudaEventRecord(e, s));
    int *other = dev<int>(10);
    CK(cudaFree(other));
    say("memory is freed after the GPU's work is over", cudaEventQuery(e) == cudaSuccess);
    spin(s, 5), CK(cudaEventRecord(e, s));
    CK(cudaStreamDestroy(s));
    say("so is a stream", cudaEventQuery(e) == cudaSuccess && cudaEventSynchronize(e) == cudaSuccess);
    CK(cudaFree(x)), CK(cudaFreeHost(h)), CK(cudaEventDestroy(e)), CK(cudaEventDestroy(before));
}

// Two streams that work on one array in turn, each turn behind the other's event; no wait of the CPU
void test_two_streams() {
    const uint32_t n = 4096;
    uint32_t *x[2] = {dev<uint32_t>(n), dev<uint32_t>(n)};
    auto turns = [&](bool ordered) {
        cudaStream_t s[2] = {new_stream(), new_stream()};
        cudaEvent_t e[2] = {new_event(), new_event()};
        std::vector<uint32_t> v(n), got(n);
        for (uint32_t i = 0; i < n; i++) v[i] = i;
        CK(cudaMemcpy(x[0], v.data(), n * 4, cudaMemcpyHostToDevice));
        const int rounds = 300;
        for (int k = 0; k < rounds; k++) {
            const int a = k & 1;
            if (k && ordered) CK(cudaStreamWaitEvent(s[a], e[!a]));
            if (k % 5 == 0) spin(s[a], 0.2, a);  // the other stream is faster now
            mix(s[a], x[!a], x[a], n, 2 * k + 5, k);
            cpu_mix(v.data(), v.data(), n, 2 * k + 5, k);
            CK(cudaEventRecord(e[a], s[a]));
        }
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got.data(), x[rounds & 1], n * 4, cudaMemcpyDeviceToHost));
        for (int k = 0; k < 2; k++) CK(cudaStreamDestroy(s[k])), CK(cudaEventDestroy(e[k]));
        return got == v;
    };
    say("two streams that take turns, each behind the other's event", turns(true));
    say("(without the waits the result is another one, so the test can tell)", !turns(false));
    cudaStream_t s = new_stream(), t = new_stream();
    cudaEvent_t e = new_event(), f = new_event();
    spin(s, 4), CK(cudaEventRecord(e, s));
    CK(cudaStreamWaitEvent(t, e)), CK(cudaEventRecord(f, t));  // a command buffer that only waits
    const bool waits = cudaEventQuery(f) == cudaErrorNotReady;
    CK(cudaEventSynchronize(f));
    say("an event behind nothing but a wait is over after what it waits for", waits && cudaEventQuery(e) == cudaSuccess);
    int late = 0;
    for (int k = 0; k < 20; k++) {
        spin(t, 3, 1), CK(cudaEventRecord(f, t));  // t is still at work when s is done
        spin(s, 0.5), CK(cudaEventRecord(e, s));
        cudaEvent_t g = new_event();
        CK(cudaStreamWaitEvent(t, e)), CK(cudaEventRecord(g, t));
        CK(cudaEventSynchronize(g));
        late += cudaEventQuery(f) == cudaSuccess;
        CK(cudaEventDestroy(g));
    }
    say("and after the work of its own stream before it", late == 20, std::to_string(late) + " of 20");
    spin(s, 1), CK(cudaEventRecord(e, s)), CK(cudaStreamDestroy(s));
    say("an event outlives its stream", cudaEventSynchronize(e) == cudaSuccess && cudaEventQuery(e) == cudaSuccess);
    CK(cudaStreamDestroy(t)), CK(cudaEventDestroy(e)), CK(cudaEventDestroy(f));
    CK(cudaFree(x[0])), CK(cudaFree(x[1]));
}

// mtl_host_waits, which the engine calls while its host waits for the drive
void test_host_waits() {
    const uint32_t n = 4096;
    uint32_t *x = dev<uint32_t>(n);
    const volatile uint32_t *seen = (const uint32_t *)mtl_gpu_to_cpu((uint64_t)x);
    cudaStream_t s = new_stream(), other = new_stream();
    int held = 0, begun = 0;
    const int rounds = 30;
    CK(cudaMemset(x, 0, n * 4));
    for (int k = 0; k < rounds; k++) {
        const uint32_t before = *seen;
        mix(s, x, x, 1, 1, 1);  // adds 1
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        held += *seen == before;
        for (const double t = now(); *seen == before && now() - t < 1;) mtl_host_waits(s);
        begun += *seen == before + 1;
    }
    say("a launch that waits for a record begins when the host waits", held == rounds && begun == rounds, std::to_string(held) + " waited, " + std::to_string(begun) + " began");
    cudaEvent_t e = new_event();
    begun = 0;
    for (int k = 0; k < rounds; k++) {  // (one event for two streams by turns; it is over before the wait in every third round)
        const uint32_t before = *seen;
        cudaStream_t t = k % 2 ? other : s;
        spin(t, 0.3), CK(cudaEventRecord(e, t));
        mix(t, x, x, 1, 1, 1);
        if (k % 3 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        CK(cudaEventSynchronize(e));
        for (const double t0 = now(); *seen == before && now() - t0 < 0.1;) {}
        begun += *seen == before + 1;
        CK(cudaStreamSynchronize(t));
    }
    say("so does one behind a record when the host waits for the event", begun == rounds, std::to_string(begun) + " of " + std::to_string(rounds));
    spin(other, 3), CK(cudaEventRecord(e, other)), CK(cudaStreamWaitEvent(s, e));
    const uint32_t before = *seen;
    mix(s, x, x, 1, 1, 1);
    bool early = false;
    for (const double t = now(); *seen == before && now() - t < 1;) mtl_host_waits(s), early = early || (*seen != before && cudaEventQuery(e) != cudaSuccess);
    say("but not before what its stream waits for", *seen == before + 1 && !early);
    {
        CK(cudaEventRecord(e, s));  // (over at once; each wait for it commits what the stream has got since)
        std::atomic<bool> done{false};
        std::thread drive([&] {
            while (!done) mtl_host_waits(s);
        });
        std::thread event([&] {
            while (!done) CK(cudaEventSynchronize(e));
        });
        const uint32_t from = *seen, launches = 20000;
        for (uint32_t k = 0; k < launches; k++) mix(s, x, x, 1, 1, 1);
        CK(cudaStreamSynchronize(s));
        done = true, drive.join(), event.join();
        say("other threads may wait, for the drive and for an event, while launches are made", *seen == from + launches, std::to_string(*seen - from) + " of " + std::to_string(launches));
    }

    // how long a small launch takes after others, after 5 ms in which the GPU had nothing to do, and after 5 ms with the calls
    enum { kAwake, kIdle, kWaits };
    std::vector<double> took[3];
    for (int k = 0; k < 60; k++)
        for (int how : {kAwake, kIdle, kWaits}) {
            spin(s, 0.5), CK(cudaStreamSynchronize(s));
            for (const double t = now(); how != kAwake && now() - t < 5e-3;)
                if (how == kWaits) mtl_host_waits(s);
            const double t = now();
            mix(s, x, x, n, 3, 1);
            CK(cudaStreamSynchronize(s));
            took[how].push_back(1e3 * (now() - t));
        }
    for (auto &v : took) std::sort(v.begin(), v.end());
    const double a = took[kAwake][30], i = took[kIdle][30], w = took[kWaits][30];
    char d[160];
    snprintf(d, sizeof d, "%.3f ms after work, %.3f after a pause, %.3f after a pause with the calls", a, i, w);
    say("the GPU stays on while the host waits (if it switches itself off otherwise)", i < 1.5 * a || w < a + 0.4 * (i - a), d);
    CK(cudaStreamDestroy(s)), CK(cudaStreamDestroy(other)), CK(cudaEventDestroy(e)), CK(cudaFree(x));
}

// mtl_scratch: memory of a stream's own, in which a few launches hand values on
void test_scratch() {
    const uint32_t n = 4096;
    uint32_t *x = dev<uint32_t>(n), *y = dev<uint32_t>(2 * n);
    std::vector<uint32_t> v(n), want(2 * n), got(2 * n);
    for (uint32_t i = 0; i < n; i++) v[i] = i * 7 + 1;
    CK(cudaMemcpy(x, v.data(), n * 4, cudaMemcpyHostToDevice));
    const size_t before = mtl_allocated();
    cudaStream_t s = new_stream(), t = new_stream();
    cudaEvent_t used = new_event();
    void *last = nullptr;
    for (int k = 0; k < 2; k++) {  // the second time more of it, while the launches that use the first are waiting for the GPU
        const size_t bytes = k ? 3u << 20 : n * 4;
        last = mtl_scratch(s, bytes);
        if (k) say("a stream's scratch memory is not given back while launches use it", cudaEventQuery(used) == cudaSuccess);
        if (mtl_allocated() < before + bytes) return say("  and has the size that was asked for", false);
        uint32_t *a = (uint32_t *)last + bytes / 4 - n;  // the end of it
        spin(s, 4);
        mix(s, a, x, n, 3, 5 + k), mix(s, y + k * n, a, n, 7, 1);
        CK(cudaEventRecord(used, s));
        cpu_mix(want.data() + k * n, v.data(), n, 3, 5 + k), cpu_mix(want.data() + k * n, want.data() + k * n, n, 7, 1);
    }
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(got.data(), y, 2 * n * 4, cudaMemcpyDeviceToHost));
    say("  hands values on, also while it grows", got == want);
    say("  is the same until more is asked for, and another stream's is another", mtl_scratch(s, 100) == last && mtl_scratch(s, 3u << 20) == last && mtl_scratch(t, 100) != last);
    CK(cudaStreamDestroy(s)), CK(cudaStreamDestroy(t)), CK(cudaEventDestroy(used));
    say("  and goes with the stream", mtl_allocated() == before, std::to_string(mtl_allocated() - before) + " bytes left");
    CK(cudaFree(x)), CK(cudaFree(y));
}

void test_refusals() {
    char local[64] = {};
    cudaStream_t s = new_stream();
    char *d = dev<char>(64), *none = d + (1ull << 34);
    for (bool busy : {false, true}) {
        if (busy) spin(s, 2);
        say(std::string("wrong addresses are refused on ") + (busy ? "a busy stream" : "an idle one"),
            cudaMemcpyAsync(none, local, 64, cudaMemcpyHostToDevice, s) == cudaErrorInvalidValue && cudaMemcpyAsync(local, none, 64, cudaMemcpyDeviceToHost, s) == cudaErrorInvalidValue &&
            cudaMemsetAsync(none, 0, 64, s) == cudaErrorInvalidValue && cuStreamWriteValue32(s, (CUdeviceptr)none, 0, 0) == CUDA_ERROR_INVALID_VALUE &&
            cuStreamWriteValue32(s, (CUdeviceptr)d + 2, 0, 0) == CUDA_ERROR_INVALID_VALUE && cudaMemcpy2DAsync(d, 4, d + 32, 8, 8, 2, cudaMemcpyDeviceToDevice, s) == cudaErrorInvalidValue);
    }
    CK(cudaStreamSynchronize(s));
    say("null streams and events are refused where they must be", cudaStreamDestroy(nullptr) == cudaErrorInvalidResourceHandle && cudaEventRecord(nullptr, s) == cudaErrorInvalidResourceHandle &&
        cudaEventQuery(nullptr) == cudaErrorInvalidResourceHandle && cudaStreamWaitEvent(s, nullptr) == cudaErrorInvalidResourceHandle);
    spin(nullptr, 1);
    say("stream 0 is a stream", cudaStreamQuery(nullptr) == cudaErrorNotReady && cudaStreamSynchronize(nullptr) == cudaSuccess && cudaStreamQuery(nullptr) == cudaSuccess);
    CK(cudaStreamDestroy(s)), CK(cudaFree(d));
}

// In a process of its own, for a failure of the GPU stays: a command buffer that never signals, and a stream that waits for it
int test_failure() {
    cudaStream_t s = new_stream(), t = new_stream();
    cudaEvent_t e = new_event(), f = new_event();
    uint32_t *x = dev<uint32_t>(4096);
    mtl_break_next(s);
    mix(s, x, x, 100, 1, 0), mix(s, x, x, 100, 1, 0), spin(s, 0.1);
    CK(cudaEventRecord(e, s));
    CK(cudaStreamWaitEvent(t, e));
    spin(t, 0.1, 1);
    CK(cudaEventRecord(f, t));
    const double t0 = now();
    const cudaError_t a = cudaEventSynchronize(f);
    const double took = now() - t0;
    const std::string text = cudaGetErrorString(a);
    say("a failure ends the wait of a stream that waits for the failed one", a == cudaErrorLaunchFailure && took < 1, std::to_string(took) + " s");
    say("and names the kernels", text.find("test_mix x2, test_spin") != std::string::npos, text);
    say("every later call returns it", cudaStreamSynchronize(s) == a && cudaStreamQuery(t) == a && cudaEventQuery(e) == a && cudaEventSynchronize(e) == a &&
        cudaEventRecord(e, t) == a && cudaMemcpyAsync(x, x + 100, 4, cudaMemcpyDeviceToDevice, t) == a && cudaMemsetAsync(x, 0, 4, s) == a && cudaDeviceSynchronize() == a &&
        cuStreamWriteValue32(s, (CUdeviceptr)x, 1, 0) == CUDA_ERROR_LAUNCH_FAILED && cudaGetLastError() == a && cudaGetLastError() == a);
    mtl_host_waits(t);
    say("streams and memory can still be given back", cudaStreamDestroy(s) == cudaSuccess && cudaStreamDestroy(t) == cudaSuccess && cudaFree(x) == cudaSuccess);
    return g_failed ? 1 : 0;
}

// A process of its own that ends in the middle of the work, as run.py does after an error: a stream has a launch that no command buffer
// was committed with, another is waited for by nobody, and a thread goes on launching and waiting.
int test_leaving() {
    const uint32_t n = 4096;
    uint32_t *a = dev<uint32_t>(n), *b = dev<uint32_t>(n);
    cudaStream_t open = new_stream(), running = new_stream(), busy = new_stream();
    spin(running, 20);
    CK(cudaEventRecord(new_event(), running));
    mix(open, a, a, n, 3, 1);
    std::atomic<int> rounds{0};
    std::thread([&] {
        for (cudaEvent_t e = new_event();; rounds++) {
            mix(busy, b, b, n, 5, 7);
            CK(cudaEventRecord(e, busy));
            CK(cudaEventSynchronize(e));
            for (const double t = now(); now() - t < 1e-3;) mtl_host_waits(busy);
        }
    }).detach();
    while (rounds < 3) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::microseconds(600));  // (the thread waits again)
    exit(0);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) return printf("usage: test_streams DIR [failure | leaving]\n"), 2;
    try {
        std::string why;
        const std::string self = argv[0];
        if (!mtl_add_library((self.substr(0, self.rfind('/')) + "/test_kernels.metallib").c_str(), why)) throw std::runtime_error(why);
        calibrate();
        if (argc > 2) return argv[2] == std::string("leaving") ? test_leaving() : test_failure();
        test_order();
        test_programs();
        test_events();
        test_two_streams();
        test_host_waits();
        test_scratch();
        test_refusals();
        const std::string again = "'" + self + "' '" + argv[1] + "' ";
        say("(the last four in a process of their own)", system((again + "failure").c_str()) == 0);
        bool ok = true;
        for (int i = 0; i < 10; i++) ok = ok && system((again + "leaving").c_str()) == 0;
        say("a process may end with work open, in flight and in a thread, 10 times", ok);
    } catch (const std::exception &e) {
        say("no error", false, e.what());
    }
    printf("test_streams: %d failed\n", g_failed);
    return g_failed ? 1 : 0;
}
