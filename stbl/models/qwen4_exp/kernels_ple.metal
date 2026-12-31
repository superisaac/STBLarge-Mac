// Qwen4-35B-A3B's n-gram layer on Metal: the kernels of kernels_ple.cu by their names, in the forms that follow Transformers (kHf there), with
// their roundings and their order of additions; metal/ops/common.h says what differs between the two. kernels_ple.mm launches them.
//
// A position's n-gram rows make a key for each stream and one value for all. A gate for each stream lets the more of the value through the more
// the key is like the stream, and a convolution adds what came through 3, 6 and 9 positions back.
#include "models/qwen4_exp/kq_dense_dev.h"

// Block (stream, position), 256 threads: g = bf16(bf16(k.q) inv) of the norms k of the key and q of the stream, inv = 1 / sqrt(2048), each product
// rounded to BF16; gate = bf16(sigmoid(+- bf16(sqrt(|g|)))) with the sign of g, |g| at least 1e-6. V = bf16(gate val) goes to where the key was,
// and its norm U into the ring's row of the position.
struct PleGateArgs {
    device const float *X;
    device float *key;
    device const float *val;
    device const ushort *knorm, *qnorm, *unorm;
    device float *ring;
    int R, pos0;
    float inv;
};
kernel void kq_ple_gate(constant PleGateArgs &a [[buffer(0)]]) {
    threadgroup float sh[8];
    const int j = blockIdx.y, t = threadIdx_x(), c = blockIdx.x * kDim + t;
    const size_t at = (size_t)j * kHc * kDim + c;
    const StreamCols k = stream_norm(stream_load(a.key + at), a.knorm + c, sh), q = stream_norm(stream_load(a.X + at), a.qnorm + c, sh);
    float dot = 0.f;
    UNROLL for (int i = 0; i < kDim / 256; i++) dot += bf16r(k.v[i] * q.v[i]);
    const float g = bf16r(bf16r(bfly_block_sum<8>(dot, sh)) * a.inv);
    const float gate = bf16r(sig_torch(bf16r(sqrt(max(fabs(g), bf16r(1e-6f)))) * sign(g)));
    StreamCols v = stream_load(a.val + (size_t)j * kDim + t);
    UNROLL for (int i = 0; i < kDim / 256; i++) v.v[i] = bf16r(gate * v.v[i]);
    stream_store(a.key + at, v);
    stream_store(a.ring + (size_t)((a.pos0 + j) % a.R) * kHc * kDim + c, stream_norm(v, a.unorm + c, sh));
}

// X = bf16(X + bf16(V + silu(conv))), conv the products of the channel's 4 weights and U at the positions 9, 6, 3 and 0 back, added in this
// order; before the first position U is 0. Block (256 channels, position).
struct PleConvArgs {
    device float *X;
    device const float *V;
    device const ushort *w;
    device const float *ring;
    int R, pos0;
};
kernel void kq_ple_conv(constant PleConvArgs &a [[buffer(0)]]) {
    const int c = blockIdx.x * 256 + threadIdx_x(), p = a.pos0 + blockIdx.y;
    const size_t at = (size_t)blockIdx.y * kHc * kDim + c;
    float s = 0.f;
    UNROLL for (int i = 0; i < 4; i++) {
        const int back = 9 - 3 * i;
        if (p >= back) s += a.ring[(size_t)((p - back) % a.R) * kHc * kDim + c] * bfw(a.w[c * 4 + i]);
    }
    a.X[at] = bf16r(a.X[at] + bf16r(a.V[at] + bf16r(silu_torch(bf16r(s)))));
}

// e = the values of the positions' rows, as they are
struct NgramBf16Args {
    device float *e;
    device const ushort *rows;
};
kernel void kq_ngram_bf16(constant NgramBf16Args &a [[buffer(0)]]) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx_x();
    a.e[i] = bfw(a.rows[i]);
}

// The FP8 release's rows, whose table has one scale: e = bf16(value scale)
struct NgramFp8Args {
    device float *e;
    device const uchar *rows;
    float scale;
};
kernel void kq_ngram_fp8(constant NgramFp8Args &a [[buffer(0)]]) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx_x();
    a.e[i] = bf16r(e4m3_value(a.rows[i]) * a.scale);
}
