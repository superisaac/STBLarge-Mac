// What the tests of the reads ask macOS: whether a file is in the page cache, and what this process has read from the drive.
#pragma once
#include <fcntl.h>
#include <libproc.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

// Pages of the file in the page cache; drop: they are dropped first.
inline size_t cached_pages(const std::string &path, bool drop) {
    const int fd = open(path.c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) throw std::runtime_error("cannot open " + path);
    const size_t n = (size_t)st.st_size, pages = (n + getpagesize() - 1) / getpagesize();
    char *p = (char *)mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
    if (drop) msync(p, n, MS_INVALIDATE);
    std::vector<char> in(pages);
    mincore(p, n, in.data());
    munmap(p, n);
    close(fd);
    return (size_t)std::count_if(in.begin(), in.end(), [](char c) { return c & MINCORE_INCORE; });
}

inline uint64_t drive_bytes() {  // that this process has read from the drive so far
    rusage_info_v4 r = {};
    proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&r);
    return r.ri_diskio_bytesread;
}
