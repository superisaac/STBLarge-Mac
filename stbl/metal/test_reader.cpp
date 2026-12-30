// The expert reader on macOS (docs/metal.md, step 1.3): the engine's own queues and loop (core/io_uring.cu, the same source as
// on Linux) over metal/reader.cpp. What a request, a prefetch and a background job leave in their slots is compared with the
// file, byte by byte, with the bytes around it.
//   python3 stbl/metal/test_programs.py reader    builds this program and runs it
//   stbl/build/metal/test_reader speed FILE       the reader's rate on FILE (larger than the memory, or not in the page cache)
#include "model.cu"  // the reader is in its anonymous namespace

#include <libproc.h>
#include <sys/resource.h>

#include "metal/mem_runtime.h"

namespace {

constexpr int kLayers = 4;  // (a piece of a layer from here on is the draft head's)
int g_failed = 0;

void say(const std::string &name, bool ok, const std::string &detail = "") {
    printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    fflush(stdout);
    g_failed += !ok;
}

struct File {
    std::string path;
    std::vector<uint8_t> b;  // its content
    int fd = -1;             // for the reader, as engine_load.cu opens a shard
};

File make_file(const std::string &path, size_t bytes, uint64_t seed) {
    File f;
    f.path = path;
    std::mt19937_64 rng(seed);
    f.b.resize(bytes + 8);
    for (size_t i = 0; i < bytes; i += 8) {
        const uint64_t x = rng();
        memcpy(&f.b[i], &x, 8);
    }
    f.b.resize(bytes);
    const int o = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (o < 0 || write(o, f.b.data(), bytes) != (ssize_t)bytes || fsync(o)) throw std::runtime_error("cannot write " + path);
    close(o);
    f.fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    fcntl(f.fd, F_NOCACHE, 1);
    return f;
}

// Pages of the file in the page cache; drop: they are dropped first.
size_t cached_pages(const File &f, bool drop) {
    const int fd = open(f.path.c_str(), O_RDONLY);
    const size_t n = f.b.size(), pages = (n + getpagesize() - 1) / getpagesize();
    char *p = (char *)mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
    if (drop) msync(p, n, MS_INVALIDATE);
    std::vector<char> in(pages);
    mincore(p, n, in.data());
    munmap(p, n);
    close(fd);
    return (size_t)std::count_if(in.begin(), in.end(), [](char c) { return c & MINCORE_INCORE; });
}

uint64_t drive_bytes() {  // that this process has read from the drive so far
    rusage_info_v4 r = {};
    proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&r);
    return r.ri_diskio_bytesread;
}

// A model that has a reader and nothing else.
struct Reader {
    std::unique_ptr<stbl_model> owned = std::make_unique<stbl_model>();
    stbl_model *m = owned.get();
    Reader(int depth, int pf) {
        m->c.layers = kLayers;
        m->direct = true;
        stbl_ledger_open(m);
        uring_open(m, depth, pf, 0);
        stbl_ledger_opened(m, 1);
    }
    ~Reader() {  // as stbl_close
        {
            std::lock_guard<std::mutex> lk(m->ur->mu);
            m->ur->stop = true;
        }
        m->ur->cv.notify_all();
        m->ur->th.join();
        close(m->ur->fd);
        for (const auto &b : m->ur->b) cudaStreamDestroy(b.st), cudaEventDestroy(b.ev);
        const void *key = m;
        owned.reset();
        stbl_ledger_release(key, 1);
    }
};

// Random pieces, each with a slot of its own in one device buffer, and what the buffer must hold once they have landed.
struct Pieces {
    static constexpr size_t kSlot = kPiece + kPiece / 16 + 512;
    std::vector<Piece> ps;
    std::vector<uint8_t> want;
    std::vector<std::vector<uint8_t>> scales;  // resident ones (Piece::shost)
    uint8_t *dev = nullptr;
    uint64_t drive = 0;  // bytes the drive reads for them: 4 KiB blocks, up to the end of the file

    Pieces(std::mt19937_64 &rng, const std::vector<File> &files, int n, int layer = 0) : want(n * kSlot, 0xa5) {
        CK((cudaMalloc)(&dev, want.size()));
        CK(cudaMemcpy(dev, want.data(), want.size(), cudaMemcpyHostToDevice));
        const uint64_t sizes[] = {1, 511, 4096, 4097, 100003, 1572864, kPiece - 1, kPiece};
        auto span = [&](const File &f, uint64_t off, uint64_t bytes) {
            drive += std::min<uint64_t>((off + bytes + kAlign - 1) & ~(kAlign - 1), f.b.size()) - (off & ~(kAlign - 1));
        };
        for (int i = 0; i < n; i++) {
            const File &f = files[rng() % files.size()];
            const uint64_t bytes = rng() % 2 ? sizes[rng() % 8] : 1 + rng() % kPiece, room = f.b.size() - bytes;
            const int kind = (int)(rng() % 4);  // where it lies: anywhere, at a block's start, at the file's end
            Piece pc{};
            pc.fd = f.fd, pc.bytes = bytes;
            pc.off = kind == 0 ? room : kind == 1 ? rng() % (room + 1) & ~(kAlign - 1) : rng() % (room + 1);
            pc.layer = (int16_t)layer, pc.e = (int16_t)i;
            const size_t at = i * kSlot + rng() % 128, sat = at + bytes + rng() % 128;
            pc.dst = dev + at;
            memcpy(&want[at], &f.b[pc.off], bytes);
            span(f, pc.off, bytes);
            if (rng() % 4) {  // with scales: from the file, or resident
                pc.sbytes = 1 + rng() % (kPiece / 16), pc.sdst = dev + sat;
                pc.soff = rng() % (f.b.size() - pc.sbytes + 1);
                if (rng() % 4 == 0) {
                    scales.emplace_back(pc.sbytes, (uint8_t)(i + 1));
                    pc.shost = scales.back().data();
                    memcpy(&want[sat], pc.shost, pc.sbytes);
                } else {
                    memcpy(&want[sat], &f.b[pc.soff], pc.sbytes);
                    span(f, pc.soff, pc.sbytes);
                }
            }
            ps.push_back(pc);
        }
    }
    ~Pieces() { (cudaFree)(dev); }
    Pieces(const Pieces &) = delete;

    // Whether the pieces [a, b) (or all) have landed and nothing around them has changed; else where the first difference is.
    std::string differ(bool untouched = false) const {
        std::vector<uint8_t> got(want.size());
        CK(cudaMemcpy(got.data(), dev, got.size(), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); i++)
            if (got[i] != (untouched ? 0xa5 : want[i])) {
                const Piece &pc = ps[i / kSlot];
                return "piece " + std::to_string(i / kSlot) + " (" + std::to_string(pc.bytes) + " bytes at " + std::to_string(pc.off) +
                       "), byte " + std::to_string(i % kSlot) + " of its slot";
            }
        return "";
    }
};

// A job of these pieces in the prefetch queue, or with bg in the background one.
std::shared_ptr<PfJob> queue_job(stbl_model *m, const std::vector<Piece> &ps, bool bg) {
    auto jb = std::make_shared<PfJob>();
    jb->layer = ps[0].layer, jb->e = ps[0].e, jb->ps = ps, jb->bg = bg;
    {
        std::lock_guard<std::mutex> lk(m->pf_mu);
        for (int i = 0; i < (int)ps.size(); i++) (bg ? m->pf_bg : m->pf_queue).push_back({jb, i});
    }
    m->ur->cv.notify_all();
    return jb;
}

// Waits until a job is in one of the states >= 2 (landed, cancelled, failed, ...) and none of its pieces is in flight.
int settle(stbl_model *m, PfJob &jb) {
    for (int ms = 0; ms < 20000; ms++) {
        {
            std::lock_guard<std::mutex> lk(m->pf_mu);
            if (jb.state.load() >= 2 && !jb.inflight) break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return jb.state.load();
}

void test_requests(const std::vector<File> &files) {
    std::mt19937_64 rng(1);
    for (int depth : {1, 2, 16, 64}) {
        Reader r(depth, 8);
        std::string bad;
        const uint64_t before = g_io.b[kIoDemand];
        uint64_t drive = 0;
        for (int round = 0; round < 4 && bad.empty(); round++) {
            Pieces p(rng, files, 48);
            read_pieces(r.m, p.ps);
            bad = p.differ(), drive += p.drive;
        }
        say("requests, depth " + std::to_string(depth) + ": 192 pieces of 1 byte to 2 MiB equal the files", bad.empty(), bad);
        const uint64_t counted = g_io.b[kIoDemand] - before;
        say("and the bytes read are counted", counted == drive, std::to_string(counted) + " of " + std::to_string(drive));
    }
}

// Other programs may read the files meanwhile: Spotlight reads the first and the last MiB of new ones where it makes its index (so not in
// the directory that test_programs.py gives), and something reads the first page of a few. So pages are looked for up to five times. The
// reader's own would be there each time.
void test_page_cache(const std::vector<File> &files) {
    std::mt19937_64 rng(2);
    size_t before = 0, after = 0;
    std::string bad;
    int tries = 0;
    do {
        if (tries) std::this_thread::sleep_for(std::chrono::milliseconds(200));
        before = after = 0;
        for (const File &f : files) before += cached_pages(f, true);
        {
            Reader r(16, 8);
            Pieces p(rng, files, 48);
            read_pieces(r.m, p.ps);
            bad = p.differ();
        }
        for (const File &f : files) after += cached_pages(f, false);
        // (the last block of a file that does not end at one: its page may be read through the cache)
    } while (++tries < 5 && bad.empty() && (before || after > files.size()));
    say("requests with none of the files in the page cache equal them", !before && bad.empty(), std::to_string(before) + " pages in it" + bad);
    say("and the reads leave the page cache alone", after <= files.size(), std::to_string(after) + " pages in it, try " + std::to_string(tries));
}

void test_jobs(const std::vector<File> &files) {
    std::mt19937_64 rng(3);
    Reader r(4, 2);
    Pieces a(rng, files, 32), b(rng, files, 32), d(rng, files, 32);
    // the jobs wait in the queues while requests are read
    std::vector<std::shared_ptr<PfJob>> jobs;
    for (int i = 0; i < 32; i += 4) {
        jobs.push_back(queue_job(r.m, {a.ps.begin() + i, a.ps.begin() + i + 4}, false));
        jobs.push_back(queue_job(r.m, {b.ps.begin() + i, b.ps.begin() + i + 4}, true));
        read_pieces(r.m, {d.ps.begin() + i, d.ps.begin() + i + 4});
    }
    int landed = 0;
    for (const auto &j : jobs) landed += settle(r.m, *j) == 2;
    say("prefetch and background jobs land beside requests", landed == 16, std::to_string(landed) + " of 16");
    say("the prefetched pieces equal the files", a.differ().empty(), a.differ());
    say("so do the background ones", b.differ().empty(), b.differ());
    say("and the requested ones", d.differ().empty(), d.differ());
}

void test_job_states(const std::vector<File> &files) {
    std::mt19937_64 rng(4);
    Reader r(4, 2);
    {  // cancelled before a piece started: the reader is held by the queue's lock meanwhile
        Pieces p(rng, files, 6);
        std::shared_ptr<PfJob> jb = std::make_shared<PfJob>();
        jb->ps = p.ps, jb->state = 3;
        {
            std::lock_guard<std::mutex> lk(r.m->pf_mu);
            for (int i = 0; i < 6; i++) r.m->pf_queue.push_back({jb, i});
        }
        for (int ms = 0; ms < 2000 && [&] { std::lock_guard<std::mutex> lk(r.m->pf_mu); return !r.m->pf_queue.empty(); }(); ms++)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        say("a cancelled job is not read", p.differ(true).empty() && r.m->pf_queue.empty(), p.differ(true));
    }
    {  // its layer routed it while it is read: what is still queued becomes a request
        Pieces p(rng, files, 32);
        auto jb = queue_job(r.m, p.ps, false);
        while (jb->state.load() == 0) std::this_thread::yield();  // (the engine asks for a started one; else it takes it over)
        pf_demand(r.m, jb);
        const int st = settle(r.m, *jb);
        say("a prefetch that its layer asks for lands", st == 2 && p.differ().empty(), "state " + std::to_string(st) + " " + p.differ());
    }
    {  // abandoned while pieces are in flight: its slot is free once they are in
        Pieces p(rng, files, 32);
        auto jb = queue_job(r.m, p.ps, false);
        int st = 0;
        for (;;) {
            std::lock_guard<std::mutex> lk(r.m->pf_mu);
            st = jb->state.load();
            if (st == 1 && jb->inflight) {
                jb->slot = 7, jb->state = 6;
                break;
            }
            if (st >= 2) break;
        }
        const int end = settle(r.m, *jb);
        std::lock_guard<std::mutex> lk(r.m->pf_mu);
        say("an abandoned job frees its slot after its last piece", st == 1 && end == 6 && r.m->pf_free == std::vector<int>{7},
            "states " + std::to_string(st) + " " + std::to_string(end) + ", " + std::to_string(r.m->pf_free.size()) + " slots");
    }
    {  // a read that fails
        Pieces p(rng, files, 4), q(rng, files, 4), ok(rng, files, 8);
        p.ps[2].off = files[0].b.size() + 100000, p.ps[2].fd = files[0].fd;  // past the end
        q.ps[1].fd = -1;
        std::string what;
        try {
            read_pieces(r.m, p.ps);
        } catch (const std::exception &e) {
            what = e.what();
        }
        say("a request past the end of a file fails", what == "expert read failed", what);
        const int st = settle(r.m, *queue_job(r.m, q.ps, false));
        say("a prefetch from a bad descriptor fails", st == 4, "state " + std::to_string(st));
        read_pieces(r.m, ok.ps);
        say("and the reader goes on", ok.differ().empty(), ok.differ());
    }
}

void test_cache_check(const std::vector<File> &files) {
    std::mt19937_64 rng(5);
    Reader r(16, 8);
    for (const File &f : files) r.m->cc_fd[f.fd] = open(f.path.c_str(), O_RDONLY);
    Pieces p(rng, files, 32);
    read_pieces(r.m, p.ps);
    say("STBL_CACHE_CHECK compares every piece", r.m->cc_n == 32 && !r.m->cc_bad,
        std::to_string(r.m->cc_n) + " compared, " + std::to_string(r.m->cc_bad) + " differ");
    for (const auto &kv : r.m->cc_fd) close(kv.second);
}

void close_ring(Uring &u) {
    close(u.fd);
    u.fd = -1;
}

void test_rows(const std::vector<File> &files) {  // core/row_table.cu: a ring of thousands of small reads
    RowRing rr;
    rr.ur = std::make_unique<Uring>();
    ring_setup(*rr.ur, 4096);
    rr.left.assign(2, 0);
    RowTable t;
    t.fd[0] = files[0].fd, t.fd[1] = files[1].fd, t.off[0] = 100, t.off[1] = 5, t.bytes[0] = 256, t.bytes[1] = 8;
    const int n = 2000;
    std::vector<uint8_t> got(n * 264), want(n * 264);
    std::vector<uint64_t> row(n);
    std::mt19937_64 rng(6);
    unsigned tail = *rr.ur->sq_tail, queued = 0;
    for (int i = 0; i < n; i++) {
        row[i] = rng() % 100000;
        memcpy(&want[i * 264], &files[0].b[t.at(0, row[i])], 256);
        memcpy(&want[i * 264 + 256], &files[1].b[t.at(1, row[i])], 8);
        queued += row_queue(rr, t, row[i], &got[i * 264], i % 2, i, 512, tail);
    }
    row_submit(rr, tail, queued);
    row_reap(rr, 1);
    bool one = true;
    for (int i = 1; i < n; i += 2) one = one && !memcmp(&got[i * 264], &want[i * 264], 264);
    row_reap(rr, -1);
    say("2000 rows and their companions on a ring of their own, by group", one && got == want && queued == 4000);
    close_ring(*rr.ur);
}

// The same rows past the page cache, as Qwen4-35B-A3B's n-gram rows are read: on a ring that has a buffer for the blocks around each row, and
// by the threads that a prefill has (models/qwen4_exp/ngram.cu). A small read through the page cache need not leave its page there, but the
// drive reads the whole page for it, 16 KiB. The last row of either table ends where its file ends.
void test_direct_rows(const std::vector<File> &files) {
    const int n = 2000, all = 100000;
    RowTable t;
    t.bytes[0] = 256, t.bytes[1] = 8;
    for (int r = 0; r < 2; r++) {
        t.fd[r] = open(files[r].path.c_str(), O_RDONLY), t.dfd[r] = files[r].fd;
        t.off[r] = files[r].b.size() - (uint64_t)all * t.bytes[r];
    }
    std::vector<uint8_t> want(n * 264);
    std::vector<uint64_t> row(n, all - 1);
    std::mt19937_64 rng(9);
    uint64_t blocks = 0;  // bytes in the 4 KiB blocks around them
    for (int i = 0; i < n; i++) {
        if (i) row[i] = rng() % all;
        for (int r = 0; r < 2; r++) {
            const uint64_t at = t.at(r, row[i]);
            memcpy(&want[i * 264 + r * 256], &files[r].b[at], t.bytes[r]);
            blocks += (at + t.bytes[r] + kAlign - 1) / kAlign * kAlign - at / kAlign * kAlign;
        }
    }
    auto ring = [&](uint8_t *to) {
        RowRing rr;
        rr.ur = std::make_unique<Uring>();
        ring_setup(*rr.ur, 2 * n);
        rr.left.assign(1, 0);
        rr.cp.resize(2 * n);
        rr.dio = (uint8_t *)aligned_alloc(kAlign, rr.cp.size() * 2 * kAlign);
        unsigned tail = *rr.ur->sq_tail, queued = 0;
        for (int i = 0; i < n; i++) queued += row_queue(rr, t, row[i], to + i * 264, 0, i, kAlign, tail);
        row_submit(rr, tail, queued);
        row_reap(rr, 0);
        close_ring(*rr.ur);
    };
    auto threads = [&](uint8_t *to) {
        std::vector<QwNgItem> it;
        for (int i = 0; i < n; i++) it.push_back({&t, row[i], to + i * 264});
        qw_ng_pool(it);
    };
    auto read = [&](const std::string &how, const std::function<void(uint8_t *)> &f) {
        std::vector<uint8_t> got;
        size_t before = 0, after = 0;
        uint64_t drive = 0;
        int tries = 0;
        bool past = false;
        do {  // (other programs read the files, too: test_page_cache)
            if (tries) std::this_thread::sleep_for(std::chrono::milliseconds(200));
            before = cached_pages(files[0], true) + cached_pages(files[1], true);
            got.assign(want.size(), 0xa5);
            drive = drive_bytes();
            f(got.data());
            drive = drive_bytes() - drive;
            after = cached_pages(files[0], false) + cached_pages(files[1], false);
            past = !before && after <= 2 && drive <= blocks + (1 << 20);
        } while (++tries < 5 && got == want && !past);
        say("2000 rows and their companions " + how + " past the page cache", got == want && past,
            std::to_string(after) + " pages in it, " + std::to_string(drive >> 10) + " KiB from the drive for blocks of " + std::to_string(blocks >> 10) +
                " KiB, try " + std::to_string(tries) + (got == want ? "" : "; the bytes differ"));
    };
    read("on a ring", ring);
    read("by threads", threads);
    t.dfd[0] = t.dfd[1] = -1;
    std::vector<uint8_t> got(want.size());
    threads(got.data());
    say("and by threads through it where there are no other descriptors", got == want);
    std::string what;
    t.off[0] += 256;  // (the last row is behind the end now)
    try {
        threads(got.data());
    } catch (const std::exception &e) {
        what = e.what();
    }
    say("a row past the end of a file fails", what == "qwen4_exp: n-gram row read failed", what);
    for (int fd : t.fd) close(fd);
}

void test_ring(const std::vector<File> &files) {  // the three calls themselves
    Uring u;
    ring_setup(u, 2);
    std::vector<uint8_t> buf(12 * 4096);
    auto put = [&](unsigned at, int fd, uint64_t off, uint8_t op, uint64_t id) {
        io_uring_sqe *e = &u.sqes[at & *u.sq_mask];
        memset(e, 0, sizeof *e);
        e->opcode = op, e->fd = fd, e->off = off, e->addr = (uint64_t)&buf[id * 4096], e->len = 4096, e->user_data = id;
        u.sq_arr[at & *u.sq_mask] = at & *u.sq_mask;
    };
    const uint64_t end = files[0].b.size();
    int took = 0;
    for (unsigned i = 0; i < 12; i += 2) {  // 12 reads, and none of their completions taken: more than the ring of 4 holds
        const unsigned tail = *u.sq_tail;
        put(tail, i == 8 ? -1 : files[0].fd, i == 6 ? end - 100 : i * 5000, i == 10 ? 99 : IORING_OP_READ, i);
        put(tail + 1, files[0].fd, i == 6 ? end + 100 : i * 7000, IORING_OP_READ_FIXED, i + 1);
        __atomic_store_n(u.sq_tail, tail + 2, __ATOMIC_RELEASE);
        took += (int)syscall(__NR_io_uring_enter, u.fd, 2, 0, IORING_ENTER_GETEVENTS, nullptr, 0);
    }
    std::map<uint64_t, int> res;
    while (res.size() < 12 && syscall(__NR_io_uring_enter, u.fd, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0) >= 0) {
        unsigned head = *u.cq_head;
        for (; head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE); head++) res[u.cqes[head & *u.cq_mask].user_data] = u.cqes[head & *u.cq_mask].res;
        __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
    }
    bool full = true;
    for (unsigned i : {0, 1, 2, 3, 4, 5}) full = full && res[i] == 4096 && !memcmp(&buf[i * 4096], &files[0].b[(i & ~1u) * (i & 1 ? 7000 : 5000)], 4096);
    say("no completion is lost when more come than the ring holds", took == 12 && res.size() == 12 && full);
    say("a read is short at the end of a file, 0 past it, and an error has its number",
        res[6] == 100 && res[7] == 0 && res[8] == -EBADF && res[10] == -EINVAL,
        std::to_string(res[6]) + " " + std::to_string(res[7]) + " " + std::to_string(res[8]) + " " + std::to_string(res[10]));
    close_ring(u);
    errno = 0;
    const bool gone = syscall(__NR_io_uring_enter, 12345, 0, 0, 0, nullptr, 0) < 0 && errno == EBADF;
    say("a descriptor that is no ring is refused", gone, strerror(errno));
}

void test_open_close(const std::vector<File> &files) {
    std::mt19937_64 rng(7);
    auto next_fd = [] {
        const int fd = dup(0);
        close(fd);
        return fd;
    };
    { Reader r(16, 8); }
    const int fd = next_fd();
    const size_t held = mtl_allocated();
    std::string bad;
    for (int i = 0; i < 20 && bad.empty(); i++) {
        Pieces p(rng, files, 4);
        Reader r(16, 8);
        if (i % 2) queue_job(r.m, p.ps, false);  // closed while a job is queued or read
        else read_pieces(r.m, p.ps), bad = p.differ();
    }
    say("20 readers opened and closed leave no memory and no descriptor behind", bad.empty() && mtl_allocated() == held && next_fd() == fd,
        bad + std::to_string((long long)mtl_allocated() - (long long)held) + " bytes, " + std::to_string(next_fd() - fd) + " descriptors");
}

int speed(const char *path) {
    const int fd = open(path, O_RDONLY | O_DIRECT);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size < (off_t)(1u << 30)) return printf("%s: not a file of at least 1 GiB\n", path), 2;
    fcntl(fd, F_NOCACHE, 1);
    std::mt19937_64 rng(8);
    uint8_t *dev;
    CK((cudaMalloc)(&dev, 64 * (kPiece + kPiece / 16)));
    auto pieces = [&](int n, uint64_t bytes, uint64_t sbytes) {
        std::vector<Piece> ps(n);
        for (int i = 0; i < n; i++) {
            Piece &pc = ps[i];
            pc.fd = fd, pc.bytes = bytes, pc.sbytes = sbytes, pc.dst = dev + (i % 64) * (kPiece + kPiece / 16), pc.sdst = pc.dst + bytes;
            pc.off = rng() % (st.st_size - 2 * kPiece), pc.soff = pc.off + bytes, pc.layer = 0, pc.e = 0;
        }
        return ps;
    };
    for (int depth : {4, 8, 16, 32}) {
        Reader r(depth, 8);
        auto run = [&](int n, uint64_t bytes, uint64_t sbytes, double secs, int &calls) {
            const auto t0 = std::chrono::steady_clock::now();
            double t = 0;
            for (calls = 0; t < secs; calls++) {
                read_pieces(r.m, pieces(n, bytes, sbytes));
                t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
            return t;
        };
        int a = 0, b = 0;
        const double ta = run(512, kPiece, 0, 3, a), tb = run(2, 1572864, 98304, 1, b);
        printf("depth %2d: %.2f GiB/s; an expert of 2 pieces of 1.5 MiB, with 96 KiB of scales each, in %.0f us\n", depth,
               a * 512.0 * kPiece / ta / (1 << 30), tb / b * 1e6);
    }
    (cudaFree)(dev);
    close(fd);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "speed")) return speed(argv[2]);
    if (argc != 2) return printf("usage: test_reader DIR | test_reader speed FILE\n"), 2;
    try {
        std::vector<File> files;  // one ends at a block's end
        files.push_back(make_file(std::string(argv[1]) + "/a", (40 << 20) + 12345, 11));
        files.push_back(make_file(std::string(argv[1]) + "/b", 16 << 20, 12));
        files.push_back(make_file(std::string(argv[1]) + "/c", (3 << 20) + 1, 13));
        test_requests(files);
        test_page_cache(files);
        test_jobs(files);
        test_job_states(files);
        test_cache_check(files);
        test_rows(files);
        test_direct_rows(files);
        test_ring(files);
        test_open_close(files);
    } catch (const std::exception &e) {
        say("no error", false, e.what());
    }
    printf("test_reader: %d failed\n", g_failed);
    return g_failed ? 1 : 0;
}
