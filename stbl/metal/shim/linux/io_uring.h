// Stub linux/io_uring.h for the macOS (Metal) build (docs/metal.md, section 5.3, Phase 1 step 1.1).
// The io_uring reader is replaced by metal/reader.cpp on macOS; this header provides just enough types
// and constants so that core/io_uring.cu and core/kc10_reader_view.h compile as dead code.
#pragma once
#include <stdint.h>

struct io_uring_sqe {
    uint8_t  opcode;
    uint8_t  flags;
    uint16_t ioprio;
    int32_t  fd;
    uint64_t off;
    uint64_t addr;
    uint32_t len;
    uint32_t rw_flags;
    uint64_t user_data;
    uint16_t buf_index;
    uint16_t personality;
    int32_t  splice_fd_in;
    uint64_t _pad[2];
};

struct io_uring_cqe {
    uint64_t user_data;
    int32_t  res;
    uint32_t flags;
};

struct io_sqring_offsets {
    uint32_t head, tail, ring_mask, ring_entries, flags, dropped, array;
    uint32_t resv1; uint64_t user_addr;
};
struct io_cqring_offsets {
    uint32_t head, tail, ring_mask, ring_entries, overflow, cqes, flags;
    uint32_t resv1; uint64_t user_addr;
};
struct io_uring_params {
    uint32_t sq_entries, cq_entries, flags, sq_thread_cpu, sq_thread_idle, features;
    uint32_t wq_fd; uint32_t resv[3];
    struct io_sqring_offsets sq_off;
    struct io_cqring_offsets cq_off;
};

#define IORING_OP_READ_FIXED  4
#define IORING_OP_READ       22
#define IORING_ENTER_GETEVENTS 1u
#define IORING_REGISTER_BUFFERS 0
#define IORING_OFF_SQ_RING    0ULL
#define IORING_OFF_CQ_RING    0x8000000ULL
#define IORING_OFF_SQES       0x10000000ULL
// Linux syscall numbers on x86-64 (unused on macOS at runtime; compiled as dead code)
#define __NR_io_uring_setup    425
#define __NR_io_uring_enter    426
#define __NR_io_uring_register 427
