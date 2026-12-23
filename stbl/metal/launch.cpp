// launch() of a Metal kernel (metal/launch.h).
#include "metal/launch.h"

#include <stdio.h>

#include "metal/mem_runtime.h"
#include "metal/stream.h"

namespace {

std::string text(const MtlType &t) {
    const std::string bits = std::to_string(t.bytes * 8);
    switch (t.kind) {
    case 0: return "void";
    case 'p': return "a pointer";
    case 'f': return t.bytes == 4 ? "float" : "half";
    case 'x': return "bfloat";
    case 'b': return "bool";
    case 'i': return "int" + bits;
    case 'u': return "uint" + bits;
    case 's': return t.bytes ? "a struct of " + std::to_string(t.bytes) + " bytes" : "a struct";
    }
    return "a type that no launch has";
}
std::string text(const MtlArg &a) { return a.type.kind == 'p' ? "a pointer to " + text(a.to) : text(a.type); }

bool same(const MtlType &a, const MtlType &b) { return a.kind == b.kind && (!a.bytes || !b.bytes || a.bytes == b.bytes); }

// How the arguments of a launch differ from the kernel's; empty when they are the same. (A pointer to void fits every pointer.)
std::string difference(const MtlPipeline &p, const MtlArg *arg, size_t n, size_t bytes) {
    if (!p.one_struct) return "the kernel takes something else than one struct at buffer(0) and threadgroup memory at threadgroup(0)";
    for (size_t i = 0; i < n && i < p.args.size(); i++) {
        const MtlArg &a = arg[i], &b = p.args[i];
        if (!same(a.type, b.type) || (a.type.kind == 'p' && a.to.kind && b.to.kind && !same(a.to, b.to)))
            return "argument " + std::to_string(i + 1) + ": the launch passes " + text(a) + ", the kernel takes " + text(b);
        if (a.at != b.at) return "argument " + std::to_string(i + 1) + ": at byte " + std::to_string(a.at) + " in the launch, at " + std::to_string(b.at) + " in the kernel";
    }
    if (n != p.args.size()) return "the launch passes " + std::to_string(n) + " arguments, the kernel takes " + std::to_string(p.args.size());
    if (bytes != p.args_bytes) return "the launch passes " + std::to_string(bytes) + " bytes, the kernel takes " + std::to_string(p.args_bytes);
    return "";
}

}  // namespace

void mtl_no_kernel(const char *name) { throw std::runtime_error(std::string(name) + " has no Metal version yet (docs/metal.md)"); }

void mtl_launch(const MtlKernel &k, dim3 grid, dim3 block, size_t smem, cudaStream_t st, unsigned char *args, size_t bytes, const MtlArg *arg, size_t n) {
    auto refuse = [&](const std::string &why) {
        auto shape = [](dim3 d) { return std::to_string(d.x) + "x" + std::to_string(d.y) + "x" + std::to_string(d.z); };
        throw std::runtime_error(std::string("kernel launch failed: ") + k.name + ": " + why + " (grid " + shape(grid) + ", block " + shape(block) + ", " +
                                 std::to_string(smem) + " bytes of threadgroup memory)");
    };
    const MtlPipeline *p = k.made.load(std::memory_order_acquire);
    if (!p) {
        std::string why;
        if (!(p = mtl_pipeline(k.name, why))) refuse(why);
        k.made.store(p, std::memory_order_release);
    }
    if (k.checked.load(std::memory_order_acquire) != arg) {
        if (std::string d = difference(*p, arg, n, bytes); !d.empty()) refuse(d);
        k.checked.store(arg, std::memory_order_release);
    }
    const size_t threads = (size_t)block.x * block.y * block.z;
    if (!threads || threads > p->threads) refuse("this GPU runs it with 1 to " + std::to_string(p->threads) + " threads in a threadgroup");
    if (smem > p->group_mem) refuse("this GPU leaves it " + std::to_string(p->group_mem) + " bytes of threadgroup memory");
    if (!smem != !p->takes_group_mem) refuse(smem ? "it takes no threadgroup memory" : "it takes threadgroup memory");
    if (bytes > kMtlArgs) refuse("its arguments are more than " + std::to_string(kMtlArgs) + " bytes");
    for (const unsigned at : p->pointers) {
        void *v;
        memcpy(&v, args + at, sizeof v);
        if (!v) continue;
        const uint64_t gpu = mtl_kernel_address(v);
        if (!gpu) {
            size_t i = 0;
            while (i + 1 < n && arg[i + 1].at <= at) i++;
            char a[32];
            snprintf(a, sizeof a, "%p", v);
            refuse("argument " + std::to_string(i + 1) + (arg[i].type.kind == 'p' ? "" : " (byte " + std::to_string(at - arg[i].at) + " of the struct)") + ": " + a +
                   " is not in device or pinned memory");
        }
        memcpy(args + at, &gpu, sizeof gpu);
    }
    const unsigned g[3] = {grid.x, grid.y, grid.z}, t[3] = {block.x, block.y, block.z};
    if (cudaError_t e = mtl_dispatch(st, *p, g, t, smem, args, bytes)) refuse(cudaGetErrorString(e));
}
