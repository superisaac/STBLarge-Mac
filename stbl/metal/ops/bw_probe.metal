// One read of a buffer on Metal, for its time: the kernel of ops/bw_probe.cu. bw_probe.mm launches it.
#include "metal/ops/common.h"

struct BwReadArgs {
    device const uint4 *p;
    ulong n;
    device uint *out;
};
// 16-byte loads, strided over the grid (a warp's loads consecutive)
kernel void bw_read(constant BwReadArgs &a [[buffer(0)]]) {
    uint acc = 0;
    const ulong step = (ulong)gridDim.x * blockDim.x;
    for (ulong i = blockIdx.x * (ulong)blockDim.x + threadIdx_x(); i < a.n; i += step) {
        const uint4 v = a.p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) *a.out = acc;
}
