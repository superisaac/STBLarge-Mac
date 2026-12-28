// The kernels of the runtime's own copies and fills (metal/stream.mm): on a stream that has work before them they take their place
// behind it, in the same encoder. Addresses are GPU addresses. T is the largest unit that divides every address and size.
#include <metal_stdlib>
using namespace metal;

constant ulong kPiece = 64;  // the bytes of a row that one thread copies or fills

struct CopyArgs {
    ulong dst, src, dst_pitch, src_pitch, width;
};
template <typename T>
kernel void stbl_mem_copy(constant CopyArgs &a [[buffer(0)]], uint3 at [[thread_position_in_grid]]) {
    const ulong off = (ulong)at.x * kPiece;
    if (off >= a.width) return;
    device T *d = reinterpret_cast<device T *>(a.dst + at.y * a.dst_pitch + off);
    device const T *s = reinterpret_cast<device const T *>(a.src + at.y * a.src_pitch + off);
    const uint n = (uint)(min(kPiece, a.width - off) / sizeof(T));
    for (uint i = 0; i < n; i++) d[i] = s[i];
}
template [[host_name("stbl_mem_copy16")]] kernel void stbl_mem_copy<uint4>(constant CopyArgs &, uint3);
template [[host_name("stbl_mem_copy4")]] kernel void stbl_mem_copy<uint>(constant CopyArgs &, uint3);
template [[host_name("stbl_mem_copy1")]] kernel void stbl_mem_copy<uchar>(constant CopyArgs &, uint3);

struct FillArgs {
    ulong dst, width;
    uint value;  // the byte, four times
};
template <typename T>
kernel void stbl_mem_fill(constant FillArgs &a [[buffer(0)]], uint at [[thread_position_in_grid]]) {
    const ulong off = (ulong)at * kPiece;
    if (off >= a.width) return;
    device T *d = reinterpret_cast<device T *>(a.dst + off);
    const uint n = (uint)(min(kPiece, a.width - off) / sizeof(T));
    for (uint i = 0; i < n; i++) d[i] = T(a.value);
}
template [[host_name("stbl_mem_fill16")]] kernel void stbl_mem_fill<uint4>(constant FillArgs &, uint);
template [[host_name("stbl_mem_fill4")]] kernel void stbl_mem_fill<uint>(constant FillArgs &, uint);
template [[host_name("stbl_mem_fill1")]] kernel void stbl_mem_fill<uchar>(constant FillArgs &, uint);

// One thread that counts, for the GPU to stay on while the host waits for the drive (mtl_host_waits)
kernel void stbl_count(constant uint &n [[buffer(0)]], device float *out [[buffer(1)]]) {
    float x = *out;
    for (uint i = 0; i < n; i++) x = fma(x, 0.5f, 1.f);
    *out = x;
}

// Bytes that the CPU passed with the launch: they follow the struct
struct PutArgs {
    ulong dst, width;
};
template <typename T>
kernel void stbl_mem_put(constant PutArgs &a [[buffer(0)]], uint at [[thread_position_in_grid]]) {
    if (at < a.width / sizeof(T)) reinterpret_cast<device T *>(a.dst)[at] = reinterpret_cast<constant T *>(&a + 1)[at];
}
template [[host_name("stbl_mem_put4")]] kernel void stbl_mem_put<uint>(constant PutArgs &, uint);
template [[host_name("stbl_mem_put1")]] kernel void stbl_mem_put<uchar>(constant PutArgs &, uint);
