// macOS pread + F_NOCACHE reader, Phase 1 step 1.3 (docs/metal.md, section 5.3).
// Included by core/io_uring.cu inside the anonymous namespace on macOS, as a replacement for the
// Linux uring_loop() and ring_setup() functions. The interface (Piece, UrReq, Uring, PfJob, IoStats)
// is the same as the Linux reader; uring_submit / uring_wait / uring_next / uring_done are shared.
//
// Design: each demand piece is read synchronously by pread() into the stage buffer, then landed via
// land_piece() (which copies to the destination and signals the event).  The reader runs one piece at
// a time per depth slot; with depth=8 (the default) and 8 threads one could pipeline them, but for
// Phase 1 a single thread is sufficient and correct.  Phase 2 replaces this with a thread pool.

#include <fcntl.h>
#include <unistd.h>

static const int F_NOCACHE_MAC = 48;  // sys/fcntl.h on macOS

// Open `path` and set F_NOCACHE; returns the fd or throws.
static int mac_open_nocache(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) throw std::runtime_error(std::string("open: ") + strerror(errno));
    if (fcntl(fd, F_NOCACHE_MAC, 1) != 0)
        fprintf(stderr, "stbl: F_NOCACHE on %s: %s (reads go through the page cache)\n", path, strerror(errno));
    return fd;
}

// Read a piece (codes + scales) from the checkpoint with pread, then land it.
// Returns true on success; false on a failed read.
static bool mac_read_piece(stbl_model *m, Uring &u, Uring::Buf &bf) {
    const Piece &pc = bf.rq.pc;
    uint8_t *stage = bf.stage;
    // Codes
    const uint8_t *w = read_range(m, stage, pc.fd, pc.off, pc.bytes);
    if (!w) return false;
    // Scales
    const uint8_t *s = nullptr;
    if (pc.sbytes && !pc.shost) {
        s = read_range(m, stage + kScaleAt, pc.fd, pc.soff, pc.sbytes);
        if (!s) return false;
    } else if (pc.sbytes && pc.shost) {
        s = pc.shost;  // resident companion scales: supplied by caller, not read from file
    }
    return land_piece(m, stage, pc, bf.st);
}

// macOS reader loop: replaces uring_loop() on Darwin.
void uring_loop_mac(stbl_model *m) {
    Uring &u = *m->ur;
    for (;;) {
        // Drain completed copies (state 2: cudaEventQuery tells when done).
        for (Uring::Buf &bf : u.b) {
            if (bf.state != 2) continue;
            const cudaError_t q = cudaEventQuery(bf.ev);
            if (q == cudaErrorNotReady) continue;
            uring_done(m, bf.rq, q == cudaSuccess);
            bf.state = 0;
        }

        // Pick a free slot and pull a demand item.
        bool did_work = false;
        for (Uring::Buf &bf : u.b) {
            if (bf.state) continue;
            UrReq rq;
            {
                std::unique_lock<std::mutex> lk(u.mu);
                u.cv.wait(lk, [&] { return u.stop || !u.demand.empty() || [&] {
                    for (auto &b2 : u.b) if (b2.state) return true;  // still have copies in flight
                    return false;
                }(); });
                if (u.stop && u.demand.empty()) return;
                if (u.demand.empty()) break;
                rq = std::move(u.demand.front());
                u.demand.pop_front();
                u.demand_busy++;
            }
            bf.rq = std::move(rq);
            bf.state = 1;
            const bool ok = mac_read_piece(m, u, bf);
            if (!ok) {
                uring_done(m, bf.rq, false);
                bf.state = 0;
            } else {
                // land_piece started an async copy; set state 2 so the next iteration drains it.
                CK(cudaEventRecord(bf.ev, bf.st));
                bf.state = 2;
            }
            did_work = true;
        }
        if (!did_work) {
            // Nothing happened; yield so we do not spin.
            std::this_thread::yield();
        }
    }
}

// Called by uring_open() on macOS instead of ring_setup().
static void ring_setup_mac(Uring &u, int /*entries*/) {
    // Nothing: no io_uring to set up. The fd is opened per-shard by the engine (m->rfd).
    (void)u;
}
