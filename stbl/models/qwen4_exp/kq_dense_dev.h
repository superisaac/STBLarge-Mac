// What the recipe's kernels share on Metal: the helpers of kq_dense_dev.cuh that the BF16 release of Qwen4-35B-A3B needs, by their names
// where they do the same. The sizes are this model's, for the load takes no others (stbl_qw_shape_ok).
#pragma once
enum { kHc = 4, kDim = 2048 };  // the streams, and their width
enum { kSelCap = 2064 };        // how many keys a row of the sparse attention's choice holds (KQ_SEL_CAP)
#ifndef __METAL_VERSION__
#include <stdexcept>
#include <string>

// The launchers' side: the forms that follow Transformers (qround.h's kQwFormHf, kQwFormHfSdpa and kQwWbHfTwo), and the error of a call that asks for another
// one or for another width
enum { kHf = 1, kHfSdpa = 2, kWbHfTwo = 2 };
inline void kq_only(bool ok, const char *entry) {
    if (!ok) throw std::runtime_error(std::string(entry) + ": the Metal kernels are made for Qwen4-35B-A3B in BF16 (docs/qwen4-metal.md)");
}
#else
#include "metal/ops/common.h"

inline float bfw(ushort u) { return float(as_type<bfloat>(u)); }  // a BF16 weight's value

// torch's sigmoid and silu
inline float sig_torch(float x) { return 1.f / (1.f + expf(-x)); }
inline float silu_torch(float x) { return x / (1.f + expf(-x)); }

// The sum over the warp in the order of b12x's kernels: neighbours first, then those 2, 4, 8 and 16 lanes apart. Every lane gets it.
inline float bfly_sum(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 8);
    return v + simd_shuffle_xor(v, 16);
}
// The sum over a block of WARPS warps, a power of two, whose sums are added in the same order: neighbours first. Every thread gets it. (block_sum of
// metal/ops/common.h, NemoChonk's, adds in another order, within a warp and over the warps.) sh: a float for each warp.
template <int WARPS>
inline float bfly_block_sum(float v, threadgroup float *sh) {
    v = bfly_sum(v);
    syncthreads();
    if (laneIdx == 0) sh[warpIdx] = v;
    syncthreads();
    float s[WARPS];
    UNROLL for (int i = 0; i < WARPS; i++) s[i] = sh[i];
    UNROLL for (int n = WARPS / 2; n; n /= 2)
        UNROLL for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
    return s[0];
}

// 1 / rms from the sum of a stream's squares: torch's mean, which is the sum times fp32(1 / 2048), then + eps and rsqrt
inline float inv_rms(float ss) { return rsqrtf(ss * (1.f / kDim) + 1e-6f); }

// What a thread of a block of 256 has of a stream's values: the columns thread + 256 i. The pointers lead to the first of them.
struct StreamCols {
    float v[kDim / 256];
};
inline StreamCols stream_load(device const float *p) {
    StreamCols x;
    UNROLL for (int i = 0; i < kDim / 256; i++) x.v[i] = p[256 * i];
    return x;
}
inline void stream_store(device float *p, StreamCols x) {
    UNROLL for (int i = 0; i < kDim / 256; i++) p[256 * i] = x.v[i];
}
// The stream's norm bf16(x r (1 + w)), r = 1 / rms. sh: a float for each warp
inline StreamCols stream_norm(StreamCols x, device const ushort *w, threadgroup float *sh) {
    float f[kDim / 256], ss = 0.f;
    UNROLL for (int i = 0; i < kDim / 256; i++) f[i] = 1.f + bfw(w[256 * i]);
    UNROLL for (int i = 0; i < kDim / 256; i++) ss += x.v[i] * x.v[i];
    const float r = inv_rms(bfly_block_sum<8>(ss, sh));
    UNROLL for (int i = 0; i < kDim / 256; i++) x.v[i] = bf16r(x.v[i] * r * f[i]);
    return x;
}
#endif
