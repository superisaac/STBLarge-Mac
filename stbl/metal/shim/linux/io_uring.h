// linux/io_uring.h for the macOS build (docs/metal.md, section 5.3, "The reader"): the part of the kernel's interface that the
// engine uses, with the kernel's names, layouts and values. Its three system calls are functions of metal/reader.cpp, a pool of
// threads that call pread; the engine's syscall() lines reach them through the overloads at the end.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <unistd.h>  // (before syscall is a macro)

struct io_uring_sqe {
    uint8_t opcode, flags;
    uint16_t ioprio;
    int32_t fd;
    uint64_t off, addr;
    uint32_t len, rw_flags;
    uint64_t user_data;
    uint16_t buf_index, personality;
    int32_t splice_fd_in;
    uint64_t pad[2];
};
static_assert(sizeof(io_uring_sqe) == 64, "as the kernel's");

struct io_uring_cqe {
    uint64_t user_data;
    int32_t res;
    uint32_t flags;
};

struct io_sqring_offsets {
    uint32_t head, tail, ring_mask, ring_entries, flags, dropped, array, resv1;
    uint64_t user_addr;
};
struct io_cqring_offsets {
    uint32_t head, tail, ring_mask, ring_entries, overflow, cqes, flags, resv1;
    uint64_t user_addr;
};
struct io_uring_params {
    uint32_t sq_entries, cq_entries, flags, sq_thread_cpu, sq_thread_idle, features, wq_fd, resv[3];
    io_sqring_offsets sq_off;
    io_cqring_offsets cq_off;
};

#define IORING_OP_READ_FIXED 4
#define IORING_OP_READ 22
#define IORING_ENTER_GETEVENTS 1u
#define IORING_REGISTER_BUFFERS 0
#define IORING_OFF_SQ_RING 0ULL
#define IORING_OFF_CQ_RING 0x8000000ULL
#define IORING_OFF_SQES 0x10000000ULL

#define __NR_io_uring_setup 425
#define __NR_io_uring_enter 426
#define __NR_io_uring_register 427

// As the system calls: -1 with errno set on an error.
int stbl_uring_setup(unsigned entries, io_uring_params *p);
int stbl_uring_enter(int fd, unsigned submit, unsigned wait);
int stbl_uring_register(int fd, unsigned op, const void *arg, unsigned n);

inline int stbl_uring_syscall(int, unsigned entries, io_uring_params *p) { return stbl_uring_setup(entries, p); }
inline int stbl_uring_syscall(int, int fd, unsigned op, const void *arg, unsigned n) { return stbl_uring_register(fd, op, arg, n); }
inline int stbl_uring_syscall(int, int fd, unsigned submit, unsigned wait, unsigned /*IORING_ENTER_GETEVENTS or 0*/, const void *, size_t) {
    return stbl_uring_enter(fd, submit, wait);
}
#define syscall stbl_uring_syscall
