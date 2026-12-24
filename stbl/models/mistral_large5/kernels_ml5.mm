// Launches the kernels of kernels_ml5.metal: the C functions at the end of kernels_ml5.cu, on macOS (metal/launch.h).
#include "metal/launch.h"
#include "models/mistral_large5/kernels.h"

namespace {
constexpr MtlKernel k_mx_weight{"ml5_mx_weight"}, k_read{"ml5_read"}, k_write{"ml5_write"}, k_qdq{"ml5_qdq"}, k_act{"ml5_act"}, k_layernorm{"ml5_layernorm"},
    k_add{"ml5_add"};
}  // namespace

extern "C" {

void stbl_ml5_mx_weight(void *w, const float *qs, int rows, int k, cudaStream_t st) {
    if (k % 32) throw std::runtime_error("stbl_ml5_mx_weight: k not a multiple of 32");
    launch(k_mx_weight, (unsigned)GRID((size_t)rows * k, 256), 256, 0, st, (uint16_t *)w, qs, rows, k);
}
void stbl_ml5_read(float *out, const float *S, Ml5F3 f, const float *w, float eps, int D, int n, cudaStream_t st) {
    launch(k_read, n, 256, 0, st, out, S, f, w, eps, D);
}
void stbl_ml5_write(float *S, const float *u, Ml5F3 wr, Ml5F3 ret, int D, int n, cudaStream_t st) {
    launch(k_write, GRID(n * D, 256), 256, 0, st, S, u, wr, ret, D, n);
}
void stbl_ml5_qdq(float *dst, const float *src, int count, cudaStream_t st) {
    if (count % 32) throw std::runtime_error("stbl_ml5_qdq: count not a multiple of 32");
    launch(k_qdq, GRID(count, 256), 256, 0, st, dst, src, count);
}
void stbl_ml5_act(float *dst, int ds, const float *src, int ss, int inter, int cnt, int q, cudaStream_t st) {
    if (inter % 32) throw std::runtime_error("stbl_ml5_act: width not a multiple of 32");
    launch(k_act, GRID(cnt * inter, 256), 256, 0, st, dst, ds, src, ss, inter, cnt, q);
}
void stbl_ml5_layernorm(float *out, const float *x, const float *w, const float *b, float eps, int D, int n, cudaStream_t st) {
    launch(k_layernorm, n, 256, 0, st, out, x, w, b, eps, D);
}
void stbl_ml5_add(float *out, const float *a, const float *b, int count, cudaStream_t st) {
    launch(k_add, GRID(count, 256), 256, 0, st, out, a, b, count);
}

}  // extern "C"
