// The entry point of ops/bw_probe.cu on macOS (metal/launch.h). A record ends the stream's command buffer, and the time of an event is
// the end of that one on the GPU (metal/stream.mm): so two events time the launch between them, as on CUDA.
#include <algorithm>
#include <vector>

#include "kernels.h"
#include "metal/launch.h"
#include "metal/stream.h"

namespace {
constexpr MtlKernel k_bw_read{"bw_read"};
}  // namespace

extern "C" {

// blocks 0: 512, for Metal does not say how many cores the GPU has. With these an M2 Max (30 cores) reads 512 MiB at 367 GB/s, and at 350 to
// 361 with 128 or 256. A loop unrolled by 8, as on CUDA, is as fast.
double stbl_bw_read_us(const void *p, size_t bytes, const void *flush, size_t flush_bytes, int blocks, int reps, cudaStream_t st) {
    unsigned *out = (unsigned *)mtl_scratch(st, sizeof(unsigned));  // (the kernel's never-taken store)
    const dim3 grid(blocks > 0 ? blocks : 512);
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    std::vector<float> ms;
    for (int r = 0; r < reps; r++) {
        if (flush) launch(k_bw_read, grid, 256, 0, st, flush, flush_bytes / 16, out);
        cudaEventRecord(a, st);
        launch(k_bw_read, grid, 256, 0, st, p, bytes / 16, out);
        cudaEventRecord(b, st);
        cudaEventSynchronize(b);
        float t = 0;
        cudaEventElapsedTime(&t, a, b);
        ms.push_back(t);
    }
    cudaEventDestroy(a), cudaEventDestroy(b);
    if (cudaGetLastError() != cudaSuccess || ms.empty()) return -1;
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2] * 1000.0;
}

}  // extern "C"
