// What the engine's host code takes from Linux and macOS does not have, force-included (-include) into every unit of the macOS
// build (docs/metal.md, section 5.3). The io_uring reader is not here: linux/io_uring.h beside this file, and metal/reader.cpp.
#pragma once
#ifdef __APPLE__
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

// /proc/meminfo, /proc/vmstat and /proc/self/stat, written from macOS's counters (metal/proc.cpp); any other file is fopen's.
#include <cstdio>
#include <fstream>  // (names std::fopen: before the macro)
FILE *stbl_fopen(const char *path, const char *mode);
#define fopen stbl_fopen

// What /proc/diskstats and /sys say of the drive that has a file (metal/proc.cpp): its name, and its bytes read and written so far.
#include <string>
bool mtl_drive(dev_t dev, std::string &name, uint64_t &read, uint64_t &written);

// O_DIRECT: macOS has fcntl(fd, F_NOCACHE, 1) after the open instead (core/engine_load.cu, for the experts' descriptors).
#ifndef O_DIRECT
#define O_DIRECT 0
#endif

// MAP_POPULATE: a hint.
#ifndef MAP_POPULATE
#define MAP_POPULATE 0
#endif

// The memory that core/engine_load.cu sizes the expert cache from: MemAvailable within what Metal allows (metal/mem_runtime.mm).
extern "C" int64_t mtl_cache_memory(int64_t available, int64_t headroom, int64_t asked);

// For the loops in which the host waits for the drive while the GPU has work or could have some (metal/stream.mm).
extern "C" void mtl_host_waits(struct CUstream_st *st);

// posix_fadvise, which macOS does not have. POSIX_FADV_DONTNEED: the range's whole pages leave the page cache (written first when
// they are dirty). The other hints do nothing.
#ifndef POSIX_FADV_DONTNEED
#define POSIX_FADV_DONTNEED 6
static inline int posix_fadvise(int fd, off_t off, off_t len, int advice) {
    struct stat st;
    if (advice != POSIX_FADV_DONTNEED) return 0;
    if (fstat(fd, &st)) return errno;
    const off_t page = getpagesize(), a = (off + page - 1) / page * page;
    const off_t b = !len || off + len >= st.st_size ? st.st_size : (off + len) / page * page;
    if (a >= b) return 0;
    void *p = mmap(NULL, (size_t)(b - a), PROT_READ, MAP_SHARED, fd, a);
    if (p == MAP_FAILED) return errno;
    const int e = msync(p, (size_t)(b - a), MS_INVALIDATE) ? errno : 0;
    munmap(p, (size_t)(b - a));
    return e;
}
#endif

// Pinning a thread to a CPU (STBL_IO_CPU, the decode threads of the entropy-coded stores): macOS cannot, so it does nothing.
#ifndef _CPU_SET_T
#define _CPU_SET_T
typedef struct { uint64_t bits[16]; } cpu_set_t;
#define CPU_ZERO(s)       do { __builtin_memset((s), 0, sizeof(cpu_set_t)); } while (0)
#define CPU_SET(n, s)     do { (s)->bits[(n) / 64] |=  (1ULL << ((n) % 64)); } while (0)
#define CPU_CLR(n, s)     do { (s)->bits[(n) / 64] &= ~(1ULL << ((n) % 64)); } while (0)
#define CPU_ISSET(n, s)   ((s)->bits[(n) / 64] & (1ULL << ((n) % 64)))
#define CPU_SETSIZE       (16 * 64)
#include <pthread.h>
static inline int pthread_setaffinity_np(pthread_t, size_t, const cpu_set_t *) { return 0; }
static inline int sched_getaffinity(int, size_t, cpu_set_t *s) { CPU_ZERO(s); CPU_SET(0, s); return 0; }
#endif

// statx: it fails here, so STBL_DIRECT_SLOT (host NUMA memory, off by default) says that it is off.
#ifndef AT_FDCWD
#define AT_FDCWD (-100)
#endif
#ifndef STATX_DIOALIGN
#define STATX_DIOALIGN 0x2000U
struct statx_timestamp { int64_t tv_sec; uint32_t tv_nsec; int32_t __reserved; };
struct statx {
    uint32_t stx_mask, stx_blksize; uint64_t stx_attributes;
    uint32_t stx_nlink; uint32_t stx_uid, stx_gid; uint16_t stx_mode;
    uint16_t __spare0[1]; uint64_t stx_ino, stx_size, stx_blocks;
    uint64_t stx_attributes_mask;
    struct statx_timestamp stx_atime, stx_btime, stx_ctime, stx_mtime;
    uint32_t stx_rdev_major, stx_rdev_minor, stx_dev_major, stx_dev_minor;
    uint64_t stx_mnt_id; uint32_t stx_dio_mem_align, stx_dio_offset_align;
    uint64_t __spare3[12];
};
static inline int statx(int, const char *, int, unsigned int, struct statx *) { return -1; }
#endif

#endif  // __APPLE__
