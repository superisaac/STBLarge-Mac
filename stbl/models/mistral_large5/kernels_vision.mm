// Launches the kernels of kernels_vision.metal: the C functions at the end of kernels_vision.cu, on macOS (metal/launch.h).
#include "models/mistral_large5/vision.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/launch.h"

namespace {

using bf16 = __nv_bfloat16;

struct MvG {  // as in kernels_vision.metal
    bf16 *y;
    const bf16 *xb, *w;
    const int *rc;
    const float *cs;
    int rows, k, n, heads, hd;
};
constexpr MtlKernel k_patches{"mv_patches"}, k_rmsnorm{"mv_rmsnorm"}, k_merge{"mv_merge"}, k_attn{"mv_attn"}, k_attn_ref{"mv_attn_ref"};
constexpr MtlKernel k_gemm[5] = {{"mv_gemm_bits"}, {"mv_gemm_res"}, {"mv_gemm_gelu"}, {"mv_gemm_swiglu"}, {"mv_gemm_qkv"}};  // by vision.h's kinds
constexpr int kHD = 128, kAQ = 64, kAK = 32, kAS = 130;  // the head dim; a block's queries, a tile's keys, the values of a row's state

// The GPU starts on what is launched so far. After the long launches: so no command buffer gets long, and the display's come between them
// (docs/metal.md, section 3.8).
void go(double fmas, cudaStream_t st) {
    if (fmas > 1e10) cudaStreamQuery(st);  // (4 ms on the measured GPU)
}

}  // namespace

extern "C" {

void stbl_mv_patches(uint16_t *x, const uint16_t *pixels, int H, int W, int patch, int kc, cudaStream_t st) {
    const size_t total = (size_t)(H / patch) * (W / patch) * kc;
    launch(k_patches, dim3((unsigned)GRID(total, 256)), 256, 0, st, x, pixels, H, W, patch, kc);
}

void stbl_mv_rmsnorm(uint16_t *y, const uint16_t *x, const uint16_t *w, int n, int dim, float eps, cudaStream_t st) {
    if (n > 0) launch(k_rmsnorm, dim3((unsigned)n), 256, 0, st, (bf16 *)y, (const bf16 *)x, (const bf16 *)w, dim, eps);
}

void stbl_mv_merge(uint16_t *y, const uint16_t *x, int hp, int wp, int dim, int m, cudaStream_t st) {
    const size_t total = (size_t)hp * wp * dim;
    launch(k_merge, dim3((unsigned)GRID(total, 256)), 256, 0, st, y, x, hp, wp, dim, m);
}

void stbl_mv_linear(int kind, uint16_t *y, const uint16_t *xb, const uint16_t *w, int rows, int k, int n, const int *rc, const float *cs,
                    int heads, int hd, cudaStream_t st) {
    if (rows <= 0 || rows % 16 || k <= 0 || k % 8 || kind < kMvBits || kind > kMvQkv || (kind == kMvQkv && (hd % 4 || rows != 3 * heads * hd)))
        throw std::runtime_error("stbl_mv_linear: shape " + std::to_string(rows) + " x " + std::to_string(k) + " / kind " + std::to_string(kind));
    if (k % 16) throw std::runtime_error("stbl_mv_linear: rows of " + std::to_string(k) + " values, not a multiple of 16: no Metal version yet (docs/metal.md)");
    if (n <= 0) return;
    const bool qkv = kind == kMvQkv;  // (the others need no tables)
    const MvG g = {(bf16 *)y, (const bf16 *)xb, (const bf16 *)w, qkv ? rc : nullptr, qkv ? cs : nullptr, rows, k, n, heads, hd};
    launch(k_gemm[kind], dim3((unsigned)GRID(rows, 64), (unsigned)GRID(n, 64)), 128, 0, st, g);
    go((double)n * rows * k, st);
}

void stbl_mv_attention_in(uint16_t *o, const uint16_t *pack, int n, int heads, void *tmp, size_t bytes, cudaStream_t st) {
    if (n <= 0) return;
    const float scale = (float)(1.0 / sqrt((double)kHD));
    const float sl2 = (float)((double)scale * 1.4426950408889634074);  // FlashAttention-2's scale_softmax_log2
    const int parts = GRID(n, 4096), keys = GRID(GRID(n, parts), kAK) * kAK;
    const int rows = parts == 1 ? n : (int)std::min((size_t)n, bytes / ((size_t)heads * kAS * 4) / kAQ * kAQ);
    if (rows <= 0) throw std::runtime_error("stbl_mv_attention: " + std::to_string(n) + " rows need memory for their sums");
    for (int q0 = 0; q0 < n; q0 += rows)
        for (int k0 = 0; k0 < n; k0 += keys) {
            const int nq = std::min(rows, n - q0), k1 = std::min(k0 + keys, n);
            launch(k_attn, dim3((unsigned)GRID(nq, kAQ), (unsigned)heads), 2 * kAQ, 0, st, (bf16 *)o, (const bf16 *)pack, parts == 1 ? nullptr : (float *)tmp, n, heads,
                   q0, GRID(nq, kAQ) * kAQ, k0, k1, sl2);
            go((double)nq * (k1 - k0) * heads * 2 * kHD, st);
        }
}

void stbl_mv_attention(uint16_t *o, const uint16_t *pack, int n, int heads, cudaStream_t st) { stbl_mv_attention_in(o, pack, n, heads, nullptr, 0, st); }

int stbl_mv_attn_check(int n, int heads, uint32_t seed, long long *out, char *err, int errlen) {
    void *mem[3] = {};
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    int rc = 0;
    try {
        if (n <= 0 || heads <= 0) throw std::runtime_error("sizes");
        const auto ck = [](cudaError_t e, const char *w) {
            if (e != cudaSuccess) throw std::runtime_error(std::string(w) + ": " + cudaGetErrorString(e));
        };
        const size_t cnt = (size_t)3 * heads * n * kHD, oc = (size_t)n * heads * kHD;
        std::vector<uint16_t> h(cnt), ho(oc);
        std::vector<float> hr(oc);
        uint32_t x = seed ? seed : 1u;
        for (size_t i = 0; i < cnt; i++) {
            x ^= x << 13, x ^= x >> 17, x ^= x << 5;
            const float v = ((float)(x >> 8) / 16777216.f - 0.5f) * 6.f;
            uint32_t u;
            memcpy(&u, &v, 4);
            h[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        const size_t bytes[3] = {cnt * 2, oc * 2, oc * 4};
        for (int i = 0; i < 3; i++) ck(cudaMalloc(&mem[i], bytes[i]), "cudaMalloc");
        uint16_t *pack = (uint16_t *)mem[0], *o = (uint16_t *)mem[1];
        float *ref = (float *)mem[2];
        ck(cudaMemcpy(pack, h.data(), cnt * 2, cudaMemcpyHostToDevice), "upload");
        ck(cudaEventCreate(&e0), "event"), ck(cudaEventCreate(&e1), "event");
        stbl_mv_attention(o, pack, n, heads, 0);
        ck(cudaEventRecord(e0, 0), "event");
        stbl_mv_attention(o, pack, n, heads, 0);
        ck(cudaEventRecord(e1, 0), "event");
        launch(k_attn_ref, dim3((unsigned)GRID(n, 64), (unsigned)heads), 64, 0, 0, ref, (const bf16 *)pack, n, heads, (float)(1.0 / sqrt((double)kHD)));
        ck(cudaDeviceSynchronize(), "run");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "event");
        ck(cudaMemcpy(ho.data(), o, oc * 2, cudaMemcpyDeviceToHost), "read");
        ck(cudaMemcpy(hr.data(), ref, oc * 4, cudaMemcpyDeviceToHost), "read");
        double worst = 0;
        for (size_t i = 0; i < oc; i++) {
            const uint32_t u = (uint32_t)ho[i] << 16;
            float v;
            memcpy(&v, &u, 4);
            const double d = fabs((double)v - hr[i]);
            if (!(d <= worst)) worst = d;  // (NaN too)
        }
        out[0] = worst < 1e12 ? (long long)(worst * 1e6) : LLONG_MAX, out[1] = (long long)(ms * 1000.0);
    } catch (const std::exception &x) {
        if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", x.what());
        rc = -1;
    }
    for (void *p : mem)
        if (p) cudaFree(p);
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    return rc;
}

}  // extern "C"
