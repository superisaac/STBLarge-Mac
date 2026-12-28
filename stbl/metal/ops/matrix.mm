// Asks the GPU how its matrix functions round (metal/ops/matrix.h).
#include "metal/ops/matrix.h"

#include <stdio.h>

#include <atomic>

#include "metal/launch.h"

namespace {
constexpr MtlKernel k_matrices{"mtl_matrices"};
std::atomic<bool> g_off{false};
}  // namespace

extern "C" int mtl_matrices(int backwards, cudaStream_t st) {
    auto ck = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("mtl_matrices: ") + cudaGetErrorString(e));
    };
    unsigned *wrong, h = 0;
    ck(cudaMalloc(&wrong, 4));
    ck(cudaMemsetAsync(wrong, 0, 4, st));
    launch(k_matrices, 64, 128, 0, st, wrong, backwards);
    ck(cudaMemcpyAsync(&h, wrong, 4, cudaMemcpyDeviceToHost, st));
    ck(cudaStreamSynchronize(st));
    ck(cudaFree(wrong));
    return (int)h;
}

bool mat_chain(cudaStream_t st) {
    static const bool ok = [&] {
        const int wrong = mtl_matrices(0, st);
        if (wrong)
            fprintf(stderr, "stbl: this GPU's matrix functions round in another way than fma (%d of %d elements): the prefill and the attention"
                    " do without them\n", wrong, (int)kMatChecks);
        return !wrong;
    }();
    return ok && !g_off;
}

extern "C" void mtl_matrices_off(int off) { g_off = off != 0; }
