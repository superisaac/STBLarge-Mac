// macOS compatibility stubs for Linux-only POSIX features, force-included via -include in the Darwin
// Makefile branch (docs/metal.md, section 5.3, Phase 1 step 1.1). The stubs below are dead code on
// macOS (io_uring, O_DIRECT and cpu_set_t guards never fire). The Mach/sysctl headers are live:
// core/memguard.h uses them in mg_sample() (Phase 1 step 1.4).
#pragma once
#ifdef __APPLE__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <stddef.h>
#include <stdint.h>

// Memory sizing for core/memguard.h mg_sample() — live code on macOS.
#include <mach/mach.h>
#include <sys/sysctl.h>

// O_DIRECT: replaced by F_NOCACHE (metal/reader.cpp). Defined as 0 so flag expressions compile; the
// engine takes the !m->direct path at runtime (metal/reader.cpp does not set m->direct).
#ifndef O_DIRECT
#define O_DIRECT 0
#endif

// MAP_POPULATE: Linux hint to populate page-table entries on mmap. No-op on macOS.
#ifndef MAP_POPULATE
#define MAP_POPULATE 0
#endif

// posix_fadvise / POSIX_FADV_DONTNEED: macOS has no posix_fadvise; replaced by fcntl(F_NOCACHE) in
// the reader. The calls in core/engine_load.cu and the stores are dead code on macOS.
#ifndef POSIX_FADV_DONTNEED
#define POSIX_FADV_DONTNEED 6
static inline int posix_fadvise(int, off_t, off_t, int) { return 0; }
#endif

// cpu_set_t / CPU_* / pthread_setaffinity_np: thread pinning used in the io_uring reader loop and
// in the ENT/GDEC stores; all dead code on macOS (the pread reader does not pin threads).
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

// statx / STATX_DIOALIGN: used only by the STBL_DIRECT_SLOT path (disabled on macOS via
// -DSTBL_DIRECT_SLOT=0 in the Darwin Makefile flags); stubs for compile-time only.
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
