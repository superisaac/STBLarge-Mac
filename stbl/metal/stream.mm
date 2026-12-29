// Streams and events on Metal (docs/metal.md, section 5.3), under CUDA's names.
//
// A stream is a command queue with at most one open command buffer, and in it at most one open serial compute encoder, where the
// launches go in order. The GPU starts on them when the command buffer is committed: at a record, a query or a synchronization of the
// stream, when the host waits for an event of it, or when it holds kMaxLaunches. Kernels reach memory by its address, which Metal does not
// follow, so the encoders of a stream are ordered by a fence.
//
// Every command buffer ends with a signal of its stream's shared event, whose value is the command buffer's number. So a cudaEvent_t is
// a stream's shared event and a number, and a record ends the command buffer. That is what lets the host go on in time: it sees
// what the kernels before the signal wrote 0.13 ms after the commit, while the kernels after it run on; behind a signal in the middle
// of a command buffer it sees them near the command buffer's end (docs/metal.md, section 3.5).
//
// A stream with nothing open and nothing in flight is idle. A copy or a fill on it is done by the CPU, at once: all that it had to wait for
// is over, and a command buffer committed later sees the bytes. The streams of the reader are always idle, so its pieces land by a
// memcpy and its events are done when they are recorded, and Metal is not asked.
#import <Metal/Metal.h>
#include <cuda.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/mem_runtime.h"
#include "metal/stream.h"

namespace {

// The most launches in a command buffer. A prefill makes hundreds between two synchronizations, seconds of work, and what macOS does with a
// command buffer that long was not tried (docs/metal.md, section 3.8). 64 of a prefill's took 0.12 s on an M2 Max. No step of the decode got
// slower by it.
constexpr size_t kMaxLaunches = 64;

// A command buffer that was committed. It keeps what it uses alive, for the command buffers here do not (…WithUnretainedReferences).
struct Flight {
    uint64_t seq;
    id<MTLCommandBuffer> cb;
    std::vector<const char *> kernels;      // the names, for an error
    std::vector<id<MTLSharedEvent>> waits;  // of other streams
    bool broken;                            // mtl_break_next
};

}  // namespace

struct CUstream_st : std::enable_shared_from_this<CUstream_st> {
    std::mutex mu;
    id<MTLCommandQueue> queue;  // this and the next two: at the first work for the GPU
    id<MTLSharedEvent> done;    // the number of the last command buffer that ended
    id<MTLFence> fence;
    uint64_t seq = 0;           // the number of the last one committed
    std::deque<Flight> flights;
    // the open command buffer
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
    const void *pso = nullptr;  // the encoder's kernel
    std::vector<const char *> kernels;
    std::vector<id<MTLSharedEvent>> waits;
    bool broken = false;
    void *scratch = nullptr;    // mtl_scratch
    size_t scratch_bytes = 0;
};

struct CUevent_st {
    std::mutex mu;            // the engine records in one thread and asks in another
    bool recorded = false;
    std::weak_ptr<CUstream_st> stream;
    id<MTLSharedEvent> done;  // the stream's; nil: the stream was idle at the record
    uint64_t seq = 0;
    id<MTLCommandBuffer> cb;  // the one that ends with it
    double at = 0;            // the time of a record on an idle stream
};

namespace {

double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }  // the clock of GPUEndTime

// ---- the streams, and the first failure ----

// None of the three is destroyed when the process ends: a stream may have an encoder open then (Metal ends a process that lets go of
// one), and the engine's threads still run.
std::mutex &g_mu = *new std::mutex;  // for the two below
std::map<CUstream_st *, std::shared_ptr<CUstream_st>> &g_streams = *new std::map<CUstream_st *, std::shared_ptr<CUstream_st>>;
std::string &g_why = *new std::string;
std::atomic<bool> g_failed{false};

CUstream_st *add_stream() {
    auto s = std::make_shared<CUstream_st>();
    std::lock_guard<std::mutex> lk(g_mu);
    return g_streams.emplace(s.get(), s).first->first;
}
// (The engine's streams are all cudaStreamNonBlocking: they do not wait for the default stream, nor it for them.)
CUstream_st &stream(cudaStream_t st) {
    static CUstream_st *const zero = add_stream();
    return st ? *st : *zero;
}
std::vector<std::shared_ptr<CUstream_st>> all_streams() {
    std::lock_guard<std::mutex> lk(g_mu);
    std::vector<std::shared_ptr<CUstream_st>> v;
    for (auto &x : g_streams) v.push_back(x.second);
    return v;
}

cudaError_t status() { return g_failed.load(std::memory_order_acquire) ? cudaErrorLaunchFailure : cudaSuccess; }

void fail(const Flight &f) {
    std::string why = "cudaErrorLaunchFailure: Metal: the GPU did not finish ";
    if (f.kernels.empty()) why += "a wait";
    for (size_t i = 0, n = 1, shown = 0; i < f.kernels.size(); i += n, shown++) {
        for (n = 1; i + n < f.kernels.size() && !strcmp(f.kernels[i], f.kernels[i + n]);) n++;
        if (shown == 12) {
            why += " and " + std::to_string(f.kernels.size() - i) + " more";
            break;
        }
        why += (shown ? ", " : "") + std::string(f.kernels[i]) + (n > 1 ? " x" + std::to_string(n) : "");
    }
    NSError *e = f.broken ? nil : f.cb.error;
    why += std::string(": ") + (e ? e.localizedDescription.UTF8String : f.broken ? "a test asked for it" : "no reason given");
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_why.empty()) g_why = why;
    g_failed.store(true, std::memory_order_release);
}

// Looks for a command buffer that failed: it may never signal, and then neither a wait of the CPU for it nor one of another stream would
// end. Such waits are let go: every call returns the error from then on.
bool find_failure() {
    @autoreleasepool {
        for (auto &s : all_streams()) {
            std::lock_guard<std::mutex> lk(s->mu);
            for (Flight &f : s->flights)
                if (f.broken || f.cb.status == MTLCommandBufferStatusError) {
                    fail(f);
                    if (s->done.signaledValue < s->seq) s->done.signaledValue = s->seq;
                    break;
                }
        }
    }
    return g_failed.load(std::memory_order_acquire);
}

// ---- a stream's command buffer; under its mutex, and in an autorelease pool: the engine's threads have none ----

bool idle(const CUstream_st &s) { return !s.cb && (s.flights.empty() || s.done.signaledValue >= s.seq); }

void open_buffer(CUstream_st &s) {
    if (s.cb) return;
    if (!s.queue) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device();
        s.queue = [dev newCommandQueueWithMaxCommandBufferCount:512];  // a commit past them waits for one to end
        [s.queue addResidencySet:(__bridge id<MTLResidencySet>)mtl_residency()];
        s.done = [dev newSharedEvent], s.fence = [dev newFence];
    }
    s.cb = [s.queue commandBufferWithUnretainedReferences];
}

void close_encoder(CUstream_st &s) {
    if (!s.enc) return;
    [s.enc updateFence:s.fence];
    [s.enc endEncoding];
    s.enc = nil, s.pso = nullptr;
}

void open_encoder(CUstream_st &s) {
    open_buffer(s);
    if (s.enc) return;
    s.enc = [s.cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    [s.enc waitForFence:s.fence];
}

void commit(CUstream_st &s) {
    if (s.cb) {
        close_encoder(s);
        // Without an encoder no fence orders its signal behind the last one. (A test saw them in order without this too, but no document
        // promises it.)
        if (s.kernels.empty()) [s.cb encodeWaitForEvent:s.done value:s.seq];
        s.seq++;
        if (!s.broken) [s.cb encodeSignalEvent:s.done value:s.seq];
        {
            std::shared_lock<std::shared_mutex> set(mtl_residency_mutex());
            [s.cb commit];
        }
        s.flights.push_back({s.seq, s.cb, std::move(s.kernels), std::move(s.waits), s.broken});
        s.cb = nil, s.kernels.clear(), s.waits.clear(), s.broken = false;
    }
    while (!s.flights.empty() && s.flights.front().seq <= s.done.signaledValue) {
        const MTLCommandBufferStatus now = s.flights.front().cb.status;
        if (now == MTLCommandBufferStatusError) fail(s.flights.front());
        if (now < MTLCommandBufferStatusCompleted) break;  // (the signal is seen a little before the end)
        s.flights.pop_front();
    }
}

// Until the stream's shared event has the value: the CPU spins, for a round trip is 0.13 ms on an M2 Max and a wake-up would add to it. After
// 3 ms it sleeps between looks.
cudaError_t wait(id<MTLSharedEvent> done, uint64_t seq) {
    if (done.signaledValue >= seq) return status();
    const double t0 = now();
    double looked = t0;
    for (unsigned n = 1; done.signaledValue < seq; n++) {
        if (n & 63) continue;
        const double t = now();
        if (t - looked > 1e-3) {
            looked = t;
            if (find_failure()) break;
        }
        if (t - t0 > 3e-3)
            @autoreleasepool {
                [done waitUntilSignaledValue:seq timeoutMS:2];
            }
    }
    return status();
}

cudaError_t finish(CUstream_st &s) {
    id<MTLSharedEvent> done;
    uint64_t seq;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        @autoreleasepool {
            commit(s);
        }
        if (s.flights.empty()) return status();
        done = s.done, seq = s.seq;
    }
    return wait(done, seq);
}

// ---- copies and fills ----

const MtlPipeline &own_kernel(const char *name) {
    std::string why;
    const MtlPipeline *p = mtl_pipeline(name, why);
    if (!p) throw std::runtime_error(std::string("Metal: ") + name + ": " + why);
    return *p;
}

// the kernel of the largest unit that divides all of `sizes` (addresses and sizes, or-ed together)
template <size_t N>
const MtlPipeline &by_unit(const char *const (&names)[N], const MtlPipeline *(&made)[N], uint64_t sizes) {
    const size_t i = N == 3 ? (sizes % 16 == 0 ? 0 : sizes % 4 == 0 ? 1 : 2) : sizes % 4 == 0 ? 0 : 1;
    static std::mutex &mu = *new std::mutex;
    std::lock_guard<std::mutex> lk(mu);
    if (!made[i]) made[i] = &own_kernel(names[i]);
    return *made[i];
}

cudaError_t encode(CUstream_st &s, const MtlPipeline &p, const unsigned groups[3], const unsigned threads[3], size_t smem, const void *args, size_t bytes) {
    @autoreleasepool {
        open_encoder(s);
        if (s.pso != p.pso) [s.enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)(s.pso = p.pso)];
        if (smem) [s.enc setThreadgroupMemoryLength:(smem + 15) / 16 * 16 atIndex:0];
        [s.enc setBytes:args length:bytes atIndex:0];
        [s.enc dispatchThreadgroups:MTLSizeMake(groups[0], groups[1], groups[2]) threadsPerThreadgroup:MTLSizeMake(threads[0], threads[1], threads[2])];
        s.kernels.push_back(p.name.c_str());
        if (s.kernels.size() == kMaxLaunches) commit(s);
    }
    return cudaSuccess;
}

// `n` pieces of work in threadgroups of at most 256 threads, times `rows`
cudaError_t encode_pieces(CUstream_st &s, const MtlPipeline &p, uint64_t n, size_t rows, const void *args, size_t bytes) {
    const unsigned t = (unsigned)std::min<uint64_t>(n, 256), threads[3] = {t, 1, 1}, groups[3] = {(unsigned)((n + t - 1) / t), (unsigned)rows, 1};
    return encode(s, p, groups, threads, 0, args, bytes);
}

struct CopyArgs {  // metal/runtime.metal
    uint64_t dst, src, dst_pitch, src_pitch, width;
};
struct FillArgs {
    uint64_t dst, width;
    uint32_t value;
};
struct PutArgs {
    uint64_t dst, width;
    unsigned char data[kMtlArgs - 16];
};

cudaError_t put(CUstream_st &s, uint64_t dst, const void *data, size_t n) {
    static const char *const names[] = {"stbl_mem_put4", "stbl_mem_put1"};
    static const MtlPipeline *made[2];
    PutArgs a;
    a.dst = dst, a.width = n;
    memcpy(a.data, data, n);
    return encode_pieces(s, by_unit(names, made, dst | n), (dst | n) % 4 ? n : n / 4, 1, &a, 16 + (n + 3) / 4 * 4);
}

void copy_rows(void *d, size_t dp, const void *s, size_t sp, size_t w, size_t h) {
    for (size_t i = 0; i < h; i++) memcpy((char *)d + i * dp, (const char *)s + i * sp, w);
}

cudaError_t copy(void *dst, size_t dp, const void *src, size_t sp, size_t w, size_t h, enum cudaMemcpyKind kind, cudaStream_t st, const char *call) {
    if (!w || !h) return cudaSuccess;
    if (!dst || !src || (unsigned)kind > cudaMemcpyDeviceToDevice || (h > 1 && (w > dp || w > sp))) return cudaErrorInvalidValue;
    const bool to = kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice, from = kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice;
    void *d = to ? mtl_device_bytes(dst, (h - 1) * dp + w, call) : dst;
    const void *f = from ? mtl_device_bytes(src, (h - 1) * sp + w, call) : src;
    if (!d || !f) return cudaErrorInvalidValue;
    CUstream_st &s = stream(st);
    {
        std::unique_lock<std::mutex> lk(s.mu);
        if (cudaError_t e = status()) return e;
        if (idle(s)) return copy_rows(d, dp, f, sp, w, h), cudaSuccess;
        const uint64_t gd = to ? mtl_kernel_address(dst) : mtl_host_to_gpu(dst), gs = from ? mtl_kernel_address(src) : mtl_host_to_gpu(src);
        if (gd && gs) {
            static const char *const names[] = {"stbl_mem_copy16", "stbl_mem_copy4", "stbl_mem_copy1"};
            static const MtlPipeline *made[3];
            const CopyArgs a{gd, gs, h > 1 ? dp : 0, h > 1 ? sp : 0, w};
            return encode_pieces(s, by_unit(names, made, a.dst | a.src | a.dst_pitch | a.src_pitch | a.width), (w + 63) / 64, h, &a, sizeof a);
        }
        // pageable memory: the call may use it only until it returns
        if (gd && h == 1 && w <= sizeof PutArgs::data) return put(s, gd, src, w);
    }
    if (cudaError_t e = finish(s)) return e;
    copy_rows(d, dp, f, sp, w, h);
    return cudaSuccess;
}

cudaError_t fill(void *p, int value, size_t n, cudaStream_t st, const char *call) {
    if (!n) return cudaSuccess;
    void *cpu = p ? mtl_device_bytes(p, n, call) : nullptr;
    if (!cpu) return cudaErrorInvalidValue;
    CUstream_st &s = stream(st);
    std::lock_guard<std::mutex> lk(s.mu);
    if (cudaError_t e = status()) return e;
    if (idle(s)) return memset(cpu, value, n), cudaSuccess;
    static const char *const names[] = {"stbl_mem_fill16", "stbl_mem_fill4", "stbl_mem_fill1"};
    static const MtlPipeline *made[3];
    const FillArgs a{mtl_kernel_address(p), n, (uint32_t)(value & 0xff) * 0x01010101u};
    return encode_pieces(s, by_unit(names, made, a.dst | n), (n + 63) / 64, 1, &a, sizeof a);
}

// An event as a thread sees it now
struct Mark {
    bool recorded;
    id<MTLSharedEvent> done;
    uint64_t seq;
    id<MTLCommandBuffer> cb;
    double at;
    bool over() const { return !done || done.signaledValue >= seq; }
};
Mark mark(CUevent_st &e) {
    std::lock_guard<std::mutex> lk(e.mu);
    return {e.recorded, e.done, e.seq, e.cb, e.at};
}
double time_of(const Mark &m) {
    if (!m.cb) return m.at;
    @autoreleasepool {
        [m.cb waitUntilCompleted];  // its signal was seen; its times are there a moment later
        return m.cb.GPUEndTime;
    }
}

// Work for the GPU while it would have none: one thread that counts for 0.3 ms, and another one behind it. They have a queue of their own, so
// what a stream commits meanwhile runs beside them. They take 1.5 W on an M2 Max.
void keep_on() {
    struct Count {
        std::mutex mu;
        const MtlPipeline *p = nullptr;
        id<MTLCommandQueue> queue;
        id<MTLBuffer> x;
        id<MTLCommandBuffer> runs[2];
    };
    static Count &c = *new Count;
    const uint32_t n = 10000;
    std::lock_guard<std::mutex> lk(c.mu);
    if (!c.p) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device();
        c.queue = [dev newCommandQueue], c.x = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        c.p = &own_kernel("stbl_count");
    }
    for (id<MTLCommandBuffer> __strong &r : c.runs) {
        if (r && r.status < MTLCommandBufferStatusCompleted) continue;
        @autoreleasepool {
            r = [c.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [r computeCommandEncoder];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c.p->pso];
            [enc setBytes:&n length:sizeof n atIndex:0];
            [enc setBuffer:c.x offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [r commit];
        }
    }
}

}  // namespace

cudaError_t mtl_dispatch(cudaStream_t st, const MtlPipeline &p, const unsigned groups[3], const unsigned threads[3], size_t smem, const void *args,
                         size_t bytes) {
    CUstream_st &s = stream(st);
    std::lock_guard<std::mutex> lk(s.mu);
    if (cudaError_t e = status()) return e;
    return encode(s, p, groups, threads, smem, args, bytes);
}

void *mtl_scratch(cudaStream_t st, size_t bytes) {
    CUstream_st &s = stream(st);
    if (bytes > s.scratch_bytes) {
        cudaFree(s.scratch);  // (it waits for the launches that use it)
        s.scratch = nullptr, s.scratch_bytes = 0;
        if (cudaError_t e = cudaMalloc(&s.scratch, bytes)) throw std::runtime_error(std::string("a stream's scratch memory: ") + cudaGetErrorString(e));
        s.scratch_bytes = bytes;
    }
    return s.scratch;
}

const char *mtl_failure() {
    if (!g_failed.load(std::memory_order_acquire)) return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    return g_why.c_str();  // (it does not change any more)
}
void mtl_break_next(cudaStream_t st) {
    CUstream_st &s = stream(st);
    std::lock_guard<std::mutex> lk(s.mu);
    s.broken = true;
}

extern "C" {

// The engine's host waits for the drive, not for the GPU, and calls this again and again meanwhile. On CUDA the launches made so far run by then;
// here they would begin at the next record, after the reads. And a GPU that had no work for 1 ms switches itself off: the next launch
// begins 0.5 ms after its commit, not 0.08, and after 3 ms it also runs up to twice as long at first (docs/metal.md, section 3.5).
void mtl_host_waits(cudaStream_t st) {
    CUstream_st &s = stream(st);
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.cb)
        @autoreleasepool {
            commit(s);
        }
    if (idle(s) && !g_failed) keep_on();
}

// ---- streams ----

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *st, unsigned) { return st ? (*st = add_stream(), cudaSuccess) : cudaErrorInvalidValue; }
cudaError_t cudaStreamCreateWithPriority(cudaStream_t *st, unsigned flags, int) { return cudaStreamCreateWithFlags(st, flags); }  // (Metal has none)

cudaError_t cudaStreamDestroy(cudaStream_t st) {
    if (!st) return cudaErrorInvalidResourceHandle;
    finish(*st);
    cudaFree(st->scratch);
    {
        std::lock_guard<std::mutex> lk(st->mu);
        @autoreleasepool {
            if (!g_failed)
                for (Flight &f : st->flights) [f.cb waitUntilCompleted];
        }
    }
    std::lock_guard<std::mutex> lk(g_mu);
    g_streams.erase(st);
    return cudaSuccess;
}

cudaError_t cudaStreamSynchronize(cudaStream_t st) { return finish(stream(st)); }

cudaError_t cudaStreamQuery(cudaStream_t st) {
    CUstream_st &s = stream(st);
    std::lock_guard<std::mutex> lk(s.mu);
    @autoreleasepool {
        commit(s);
    }
    if (cudaError_t e = status()) return e;
    return idle(s) ? cudaSuccess : cudaErrorNotReady;
}

cudaError_t cudaStreamWaitEvent(cudaStream_t st, cudaEvent_t ev, unsigned) {
    if (!ev) return cudaErrorInvalidResourceHandle;
    const Mark m = mark(*ev);
    CUstream_st &s = stream(st);
    std::lock_guard<std::mutex> lk(s.mu);
    if (cudaError_t e = status()) return e;
    if (m.over() || m.done == s.done) return cudaSuccess;  // (an event of the same stream: its work is in order)
    @autoreleasepool {
        open_buffer(s);
        close_encoder(s);
        [s.cb encodeWaitForEvent:m.done value:m.seq];
        s.waits.push_back(m.done);
    }
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize() {
    for (auto &s : all_streams()) finish(*s);
    return status();
}

// ---- events ----

cudaError_t cudaEventCreateWithFlags(cudaEvent_t *ev, unsigned) { return ev ? (*ev = new CUevent_st, cudaSuccess) : cudaErrorInvalidValue; }
cudaError_t cudaEventCreate(cudaEvent_t *ev) { return cudaEventCreateWithFlags(ev, 0); }
cudaError_t cudaEventDestroy(cudaEvent_t ev) { return ev ? (delete ev, cudaSuccess) : cudaErrorInvalidResourceHandle; }

cudaError_t cudaEventRecordWithFlags(cudaEvent_t ev, cudaStream_t st, unsigned) {
    if (!ev) return cudaErrorInvalidResourceHandle;
    CUstream_st &s = stream(st);
    std::lock_guard<std::mutex> lk(s.mu);
    @autoreleasepool {
        commit(s);
    }
    if (cudaError_t e = status()) return e;
    std::lock_guard<std::mutex> le(ev->mu);
    ev->recorded = true, ev->stream = s.weak_from_this();
    if (idle(s)) ev->done = nil, ev->cb = nil, ev->seq = 0, ev->at = now();
    else ev->done = s.done, ev->cb = s.flights.back().cb, ev->seq = s.seq;
    return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t st) { return cudaEventRecordWithFlags(ev, st, 0); }

cudaError_t cudaEventSynchronize(cudaEvent_t ev) {
    if (!ev) return cudaErrorInvalidResourceHandle;
    const Mark m = mark(*ev);
    std::shared_ptr<CUstream_st> s;
    {
        std::lock_guard<std::mutex> lk(ev->mu);
        s = ev->stream.lock();
    }
    // The launches behind the record begin now, as on CUDA, where they began when they were made. At the next record the GPU would have been
    // without work since this event.
    if (s) {
        std::lock_guard<std::mutex> lk(s->mu);
        @autoreleasepool {
            commit(*s);
        }
    }
    return m.done ? wait(m.done, m.seq) : status();
}

cudaError_t cudaEventQuery(cudaEvent_t ev) {
    if (!ev) return cudaErrorInvalidResourceHandle;
    const Mark m = mark(*ev);
    if (cudaError_t e = status()) return e;
    if (m.over()) return cudaSuccess;
    static std::atomic<double> looked{0};  // a thread that only asks finds a failure too, a few milliseconds later
    const double t = now();
    if (double last = looked.load(std::memory_order_relaxed); t - last > 5e-3 && looked.compare_exchange_strong(last, t)) find_failure();
    return g_failed ? cudaErrorLaunchFailure : cudaErrorNotReady;
}

// The GPU's times: the end of the command buffer that each record ended, or the CPU's time of a record on an idle stream.
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end) {
    if (!ms) return cudaErrorInvalidValue;
    if (!start || !end) return cudaErrorInvalidResourceHandle;
    const Mark a = mark(*start), b = mark(*end);
    if (!a.recorded || !b.recorded) return cudaErrorInvalidResourceHandle;
    if (cudaError_t e = status()) return e;
    if (!a.over() || !b.over()) return cudaErrorNotReady;
    *ms = (float)((time_of(b) - time_of(a)) * 1e3);
    return cudaSuccess;
}

// ---- copies and fills in a stream's order ----

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t bytes, enum cudaMemcpyKind kind, cudaStream_t st) {
    return copy(dst, bytes, src, bytes, bytes, 1, kind, st, "cudaMemcpyAsync");
}
cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind,
                              cudaStream_t st) {
    return copy(dst, dpitch, src, spitch, width, height, kind, st, "cudaMemcpy2DAsync");
}
cudaError_t cudaMemsetAsync(void *p, int value, size_t bytes, cudaStream_t st) { return fill(p, value, bytes, st, "cudaMemsetAsync"); }

// The two without a stream are the default stream's, and return when they are done.
cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, enum cudaMemcpyKind kind) {
    if (cudaError_t e = finish(stream(nullptr))) return e;
    return copy(dst, bytes, src, bytes, bytes, 1, kind, nullptr, "cudaMemcpy");
}
cudaError_t cudaMemset(void *p, int value, size_t bytes) {
    if (cudaError_t e = finish(stream(nullptr))) return e;
    return fill(p, value, bytes, nullptr, "cudaMemset");
}

CUresult cuStreamWriteValue32(CUstream st, CUdeviceptr addr, uint32_t value, unsigned) {
    uint32_t *cpu = addr % 4 ? nullptr : (uint32_t *)mtl_device_bytes((void *)(uintptr_t)addr, 4, "cuStreamWriteValue32");
    if (!cpu) return CUDA_ERROR_INVALID_VALUE;
    CUstream_st &s = stream(st);
    std::lock_guard<std::mutex> lk(s.mu);
    if (status()) return CUDA_ERROR_LAUNCH_FAILED;
    if (idle(s)) *cpu = value;
    else put(s, mtl_kernel_address((void *)(uintptr_t)addr), &value, 4);
    return CUDA_SUCCESS;
}

}  // extern "C"
