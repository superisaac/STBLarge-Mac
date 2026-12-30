// The drive's side of the expert reader on macOS (docs/metal.md, section 5.3, "The reader"): io_uring's three system calls, as
// the engine uses them, over a pool of threads that call pread. The engine's own code is the same as on Linux: core/io_uring.cu
// (and every other user of a ring) fills the submission ring, enters, and takes completions from the completion ring.
// metal/shim/linux/io_uring.h turns its syscall() into the functions below. A ring is a shared memory object with the kernel's
// layout, so mmap, munmap and close of its descriptor do what they do on Linux.
//
// Reads stay out of the page cache when the descriptor has F_NOCACHE (set where the engine opens it, core/engine_load.cu) and
// the file offset and the address are multiples of 4 KiB, as the engine's O_DIRECT reads are; measured: a read at any other
// alignment goes through the page cache, and the drive reads whole pages of 16 KiB for it.
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

namespace {

constexpr unsigned kMaxEntries = 32768;  // of a submission ring, as the kernel's
constexpr size_t kMaxThreads = 128;      // two reads for each piece of the deepest reader (STBL_URING_DEPTH=64)
enum : uint32_t { kHead = 0, kTail = 128, kMask = 256, kEntries = 260, kZero = 264, kSlots = 384 };  // offsets in either ring

// This side of a ring (the caller has mappings of its own). A read holds it until its completion is in, so a ring whose
// descriptor's number came back from a later setup goes with its last read.
struct Ring {
    uint8_t *sq = nullptr, *cq = nullptr;
    io_uring_sqe *sqes = nullptr;
    unsigned sq_n = 0, cq_n = 0;
    std::mutex mu;                  // the completion ring's tail and `held`
    std::condition_variable cv;     // a completion is in
    std::deque<io_uring_cqe> held;  // completions that found the ring full

    static unsigned &at(uint8_t *ring, uint32_t off) { return *(unsigned *)(ring + off); }
    size_t sq_bytes() const { return kSlots + sq_n * sizeof(unsigned); }
    size_t cq_bytes() const { return kSlots + cq_n * sizeof(io_uring_cqe); }
    size_t sqe_bytes() const { return sq_n * sizeof(io_uring_sqe); }

    // (mu held) completions that the caller has not taken yet, once the held ones have moved up as far as there is room
    unsigned ready() {
        unsigned tail = at(cq, kTail);
        const unsigned head = __atomic_load_n(&at(cq, kHead), __ATOMIC_ACQUIRE);
        for (; !held.empty() && tail - head < cq_n; held.pop_front()) ((io_uring_cqe *)(cq + kSlots))[tail++ & (cq_n - 1)] = held.front();
        __atomic_store_n(&at(cq, kTail), tail, __ATOMIC_RELEASE);
        return tail - head;
    }
    void complete(uint64_t user_data, int res) {
        std::lock_guard<std::mutex> lk(mu);
        held.push_back({user_data, res, 0});
        ready();
        cv.notify_all();
    }
    ~Ring() {
        if (sq) munmap(sq, sq_bytes());
        if (cq) munmap(cq, cq_bytes());
        if (sqes) munmap(sqes, sqe_bytes());
    }
};

struct Read {
    std::shared_ptr<Ring> ring;
    io_uring_sqe e;
};

// One pool for every ring of the process; its threads start as reads need them and stay.
struct Pool {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Read> q;
    size_t threads = 0, free = 0;  // free: those that wait for a read or are about to
    std::map<int, std::shared_ptr<Ring>> rings;  // by descriptor
};
Pool &pool() {
    static Pool &p = *new Pool;  // never destroyed: its threads run until the process ends
    return p;
}

// The result of a read as the kernel gives it: the bytes read (fewer than asked for at the end of the file), or -errno.
int run(const io_uring_sqe &e) {
    if (e.opcode != IORING_OP_READ && e.opcode != IORING_OP_READ_FIXED) return -EINVAL;
    uint32_t got = 0;
    while (got < e.len) {
        const ssize_t n = pread(e.fd, (uint8_t *)e.addr + got, e.len - got, (off_t)(e.off + got));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && !got) return -errno;
        if (n <= 0) break;
        got += (uint32_t)n;
    }
    return (int)got;
}

void work() {
    Pool &p = pool();
    std::unique_lock<std::mutex> lk(p.mu);
    for (;;) {
        p.cv.wait(lk, [&] { return !p.q.empty(); });
        Read r = std::move(p.q.front());
        p.q.pop_front();
        p.free--;
        lk.unlock();
        r.ring->complete(r.e.user_data, run(r.e));
        r.ring.reset();
        lk.lock();
        p.free++;
    }
}

}  // namespace

int stbl_uring_setup(unsigned entries, io_uring_params *p) {
    if (!entries || entries > kMaxEntries || p->flags) return errno = EINVAL, -1;
    auto r = std::make_shared<Ring>();
    for (r->sq_n = 1; r->sq_n < entries;) r->sq_n *= 2;
    r->cq_n = 2 * r->sq_n;
    static std::atomic<unsigned> made{0};
    char name[32];  // (PSHMNAMLEN)
    snprintf(name, sizeof name, "/stbl-%d-%u", (int)getpid(), made++);
    const int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return -1;
    shm_unlink(name);
    bool ok = ftruncate(fd, (off_t)(IORING_OFF_SQES + r->sqe_bytes())) == 0;
    auto map = [&](size_t bytes, uint64_t off) {
        void *m = ok ? mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)off) : MAP_FAILED;
        ok = m != MAP_FAILED;
        return ok ? (uint8_t *)m : nullptr;
    };
    r->sq = map(r->sq_bytes(), IORING_OFF_SQ_RING);
    r->cq = map(r->cq_bytes(), IORING_OFF_CQ_RING);
    r->sqes = (io_uring_sqe *)map(r->sqe_bytes(), IORING_OFF_SQES);
    if (!ok) {
        const int e = errno;
        close(fd);
        return errno = e, -1;
    }
    Ring::at(r->sq, kMask) = r->sq_n - 1, Ring::at(r->sq, kEntries) = r->sq_n;
    Ring::at(r->cq, kMask) = r->cq_n - 1, Ring::at(r->cq, kEntries) = r->cq_n;
    p->sq_entries = r->sq_n, p->cq_entries = r->cq_n, p->features = 0;
    p->sq_off = {kHead, kTail, kMask, kEntries, kZero, kZero, kSlots, 0, 0};
    p->cq_off = {kHead, kTail, kMask, kEntries, kZero, kSlots, kZero, 0, 0};
    std::shared_ptr<Ring> old;  // (freed after the lock)
    std::lock_guard<std::mutex> lk(pool().mu);
    old = std::exchange(pool().rings[fd], std::move(r));
    return fd;
}

int stbl_uring_enter(int fd, unsigned submit, unsigned wait) {
    Pool &p = pool();
    std::shared_ptr<Ring> r;
    unsigned n = 0;
    {
        std::lock_guard<std::mutex> lk(p.mu);
        const auto it = p.rings.find(fd);
        if (it == p.rings.end()) return errno = EBADF, -1;
        r = it->second;
        unsigned head = Ring::at(r->sq, kHead);
        const unsigned tail = __atomic_load_n(&Ring::at(r->sq, kTail), __ATOMIC_ACQUIRE), mask = r->sq_n - 1;
        for (; n < submit && head != tail; n++, head++) p.q.push_back({r, r->sqes[((unsigned *)(r->sq + kSlots))[head & mask] & mask]});
        __atomic_store_n(&Ring::at(r->sq, kHead), head, __ATOMIC_RELEASE);
        try {
            for (; p.q.size() > p.free && p.threads < kMaxThreads; p.threads++, p.free++) std::thread(work).detach();
        } catch (const std::system_error &) {  // no more threads: the ones there are read it all
            if (!p.threads) throw;
        }
    }
    for (unsigned i = 0; i < n; i++) p.cv.notify_one();
    std::unique_lock<std::mutex> lk(r->mu);
    r->cv.wait(lk, [&] { return r->ready() >= wait; });
    return (int)n;
}

// The buffers to register are pinned host memory already, and a read of one names its address: nothing to keep.
int stbl_uring_register(int, unsigned op, const void *, unsigned) { return op == IORING_REGISTER_BUFFERS ? 0 : (errno = EINVAL, -1); }
