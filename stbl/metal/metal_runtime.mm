// The GPU, the kernel library and its canary (metal/metal_runtime.h).
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "metal/metal_runtime.h"

namespace {

id<MTLDevice> g_device;
id<MTLLibrary> g_library;
std::string g_name = "?", g_why;  // the GPU's name; why mtl_init failed
bool g_ok = false;

std::string text(NSError *e) { return e ? std::string(e.localizedDescription.UTF8String) : std::string("no reason given"); }

id<MTLLibrary> load(id<MTLDevice> dev, NSString *path, std::string &why) {
    NSError *e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
    if (!lib) why = std::string(path.UTF8String) + ": " + text(e);
    return lib;
}

constexpr int kPairs = 64, kQuadThreads = 256;

// The canary kernels of lib: the bits of mtl_canary, or -1.
int canary(id<MTLDevice> dev, id<MTLLibrary> lib, std::string &why) {
    NSError *e = nil;
    id<MTLComputePipelineState> made[2];
    NSString *const names[2] = {@"stbl_metal_canary", @"stbl_metal_quads"};
    for (int i = 0; i < 2; i++) {
        id<MTLFunction> f = [lib newFunctionWithName:names[i]];
        made[i] = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made[i]) return why = f ? "the canary kernel: " + text(e) : "no kernel " + std::string(names[i].UTF8String) + " in the library", -1;
    }
    id<MTLBuffer> in = [dev newBufferWithLength:(5 + 2 * kPairs) * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [dev newBufferWithLength:(3 + 3 * kPairs) * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> quads = [dev newBufferWithLength:kQuadThreads * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (!in || !out || !quads) return why = "no memory for the canary kernel", -1;
    float *x = (float *)in.contents, *y = (float *)out.contents;
    // 4097^2 = 16785409 rounds to 16785408, so the unfused sum is 0 and the fused one 1; 2^25 + 1 rounds to 2^25
    const float abc[5] = {4097.f, 4097.f, -16785408.f, 33554432.f, 1.f};
    memcpy(x, abc, sizeof abc);
    for (int i = 0; i < kPairs; i++) x[5 + 2 * i] = -3.f + 0.09371f * (float)i, x[6 + 2 * i] = 0.7f + 0.1313f * (float)i;
    for (int i = 0; i < 3 + 3 * kPairs; i++) y[i] = -1.f;
    memset(quads.contents, 0xff, quads.length);
    id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:made[0]];
    [enc setBuffer:in offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc setBytes:&kPairs length:sizeof kPairs atIndex:2];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc setComputePipelineState:made[1]];
    [enc setBuffer:quads offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(kQuadThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(kQuadThreads, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return why = "the canary kernel: " + text(cb.error), -1;
    int bad = (y[0] != 0.f ? 1 : 0) | (y[1] != 0.f ? 2 : 0) | (y[2] != 0.f ? 4 : 0);
    for (int i = 0; i < kPairs; i++) {
        volatile float q = x[5 + 2 * i] / x[6 + 2 * i];
        if (y[3 + 3 * i] != q) bad |= 8;
        if (y[4 + 3 * i] != y[5 + 3 * i]) bad |= 16;
    }
    for (int i = 0; i < kQuadThreads; i++)
        if (((const uint32_t *)quads.contents)[i]) bad |= 32;
    return bad;
}

bool start() {
    g_device = MTLCreateSystemDefaultDevice();
    if (!g_device) return g_why = "no Metal GPU", false;
    // The kernels add up within SIMD-groups and multiply matrices there, which the GPUs of the M1 and later do. (That of a virtual machine may not.)
    if (![g_device supportsFamily:MTLGPUFamilyApple7]) return g_why = std::string(g_device.name.UTF8String) + ": not a GPU of Apple's family 7 (M1) or later", false;
    Dl_info self;
    if (!dladdr((const void *)&mtl_init, &self) || !self.dli_fname) return g_why = "the library's own path is unknown", false;
    NSString *dir = [[NSString stringWithUTF8String:self.dli_fname] stringByDeletingLastPathComponent];
    g_library = load(g_device, [dir stringByAppendingPathComponent:@"libstbl.metallib"], g_why);
    if (!g_library) return g_why = "the kernels did not load (make -C stbl builds them): " + g_why, false;
    const int bad = canary(g_device, g_library, g_why);
    if (bad > 0 && bad & 32) g_why = "the 4 threads of a quad are not neighbours in a SIMD-group on this GPU, and the kernels of this port need that (metal/ops/gemv.h)";
    else if (bad > 0)
        g_why = "the kernels were built with other floating-point flags than stbl/Makefile's (canary " + std::to_string(bad) + "): make -C stbl clean, then make -C stbl";
    if (bad) return g_library = nil, false;
    g_name = g_device.name.UTF8String;
    return true;
}

bool ready() {
    static std::once_flag once;
    std::call_once(once, [] {
        @autoreleasepool {
            g_ok = start();
        }
    });
    return g_ok;
}

// (These too are not destroyed when the process ends: the engine's threads still run.)
std::mutex &g_kernels_mu = *new std::mutex;
std::map<std::string, MtlPipeline> &g_kernels = *new std::map<std::string, MtlPipeline>;  // (a node of a map stays where it is)
std::vector<id<MTLLibrary>> &g_more = *new std::vector<id<MTLLibrary>>;                   // mtl_add_library's

MtlType type_of(MTLDataType t) {
    switch (t) {
    case MTLDataTypeNone: return {0, 0};
    case MTLDataTypePointer: return {'p', 8};
    case MTLDataTypeFloat: return {'f', 4};
    case MTLDataTypeHalf: return {'f', 2};
    case MTLDataTypeBFloat: return {'x', 2};
    case MTLDataTypeBool: return {'b', 1};
    case MTLDataTypeChar: return {'i', 1};
    case MTLDataTypeShort: return {'i', 2};
    case MTLDataTypeInt: return {'i', 4};
    case MTLDataTypeLong: return {'i', 8};
    case MTLDataTypeUChar: return {'u', 1};
    case MTLDataTypeUShort: return {'u', 2};
    case MTLDataTypeUInt: return {'u', 4};
    case MTLDataTypeULong: return {'u', 8};
    case MTLDataTypeStruct: return {'s', 0};
    default: return {'?', 0};
    }
}

// The places of the pointers in a struct or an array that begins at `at`
void find_pointers(MTLArrayType *a, size_t at, std::vector<unsigned> &v);
void find_pointers(MTLStructType *s, size_t at, std::vector<unsigned> &v) {
    for (MTLStructMember *m in s.members)
        if (m.dataType == MTLDataTypePointer) v.push_back((unsigned)(at + m.offset));
        else if (m.dataType == MTLDataTypeStruct) find_pointers(m.structType, at + m.offset, v);
        else if (m.dataType == MTLDataTypeArray) find_pointers(m.arrayType, at + m.offset, v);
}
void find_pointers(MTLArrayType *a, size_t at, std::vector<unsigned> &v) {
    const size_t step = a.elementType == MTLDataTypePointer ? 8 : a.stride;  // (Metal gives 0 as the stride of pointers)
    for (NSUInteger i = 0; i < a.arrayLength; i++, at += step)
        if (a.elementType == MTLDataTypePointer) v.push_back((unsigned)at);
        else if (a.elementType == MTLDataTypeStruct) find_pointers(a.elementStructType, at, v);
        else if (a.elementType == MTLDataTypeArray) find_pointers(a.elementArrayType, at, v);
}

void describe(MtlPipeline &p, NSArray<id<MTLBinding>> *bindings) {
    for (id<MTLBinding> b in bindings) {
        if (b.index == 0 && b.type == MTLBindingTypeThreadgroupMemory) p.takes_group_mem = true;
        else if (b.index == 0 && b.type == MTLBindingTypeBuffer && ((id<MTLBufferBinding>)b).bufferStructType) {
            id<MTLBufferBinding> x = (id<MTLBufferBinding>)b;
            p.args_bytes = x.bufferDataSize;
            for (MTLStructMember *m in x.bufferStructType.members) {
                MtlArg a{(unsigned)m.offset, type_of(m.dataType), {0, 0}};
                if (m.dataType == MTLDataTypePointer) a.to = type_of(m.pointerType.elementType);
                if (a.to.kind == 's') {
                    NSArray<MTLStructMember *> *in = m.pointerType.elementStructType.members;
                    if (in.count == 1 && [in[0].name isEqualToString:@"__s"]) a.to = type_of(in[0].dataType);  // so Metal describes an atomic
                    else a.to.bytes = (unsigned)m.pointerType.dataSize;
                }
                p.args.push_back(a);
            }
            find_pointers(x.bufferStructType, 0, p.pointers);
        } else p.one_struct = false;
    }
}

const MtlPipeline *make_kernel(const char *name, std::string &why) {
    id<MTLFunction> f = nil;
    NSString *n = [NSString stringWithUTF8String:name];
    for (size_t i = 0; !f && i <= g_more.size(); i++) f = [(i ? g_more[i - 1] : g_library) newFunctionWithName:n];
    if (!f) return why = "libstbl.metallib has no Metal version of it (docs/metal.md)", nullptr;
    NSError *e = nil;
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.computeFunction = f, d.label = n;
    MTLComputePipelineReflection *r = nil;
    id<MTLComputePipelineState> p = [g_device newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                                                                         reflection:&r error:&e];
    if (!p) return why = text(e), nullptr;
    if (p.threadExecutionWidth != 32) return why = "this GPU runs it in SIMD-groups of " + std::to_string(p.threadExecutionWidth) + " lanes, not 32", nullptr;
    const size_t own = p.staticThreadgroupMemoryLength, most = g_device.maxThreadgroupMemoryLength;
    MtlPipeline &k = g_kernels[name];
    k.name = name, k.pso = CFBridgingRetain(p), k.threads = p.maxTotalThreadsPerThreadgroup, k.group_mem = most > own ? most - own : 0;
    describe(k, r.bindings);
    return &k;
}

int say(char *err, int errlen, const std::string &why) {
    if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", why.c_str());
    return -1;
}

}  // namespace

const MtlPipeline *mtl_pipeline(const char *name, std::string &why) {
    if (!ready()) return why = g_why, nullptr;
    std::lock_guard<std::mutex> lk(g_kernels_mu);
    if (auto i = g_kernels.find(name); i != g_kernels.end()) return &i->second;
    @autoreleasepool {
        return make_kernel(name, why);
    }
}

bool mtl_add_library(const char *path, std::string &why) {
    if (!ready()) return why = g_why, false;
    std::lock_guard<std::mutex> lk(g_kernels_mu);
    @autoreleasepool {
        id<MTLLibrary> lib = load(g_device, [NSString stringWithUTF8String:path], why);
        if (lib) g_more.push_back(lib);
        return lib != nil;
    }
}

extern "C" {

int mtl_init(char *err, int errlen) { return ready() ? 0 : say(err, errlen, g_why); }
const void *mtl_device(void) { return ready() ? (__bridge const void *)g_device : nullptr; }
const void *mtl_library(void) { return ready() ? (__bridge const void *)g_library : nullptr; }
const char *mtl_device_name(void) { return ready() ? g_name.c_str() : "?"; }

int mtl_canary(const char *metallib, char *err, int errlen) {
    @autoreleasepool {
        std::string why;
        id<MTLDevice> dev = metallib ? MTLCreateSystemDefaultDevice() : ready() ? g_device : nil;
        id<MTLLibrary> lib = !dev ? nil : metallib ? load(dev, [NSString stringWithUTF8String:metallib], why) : g_library;
        if (!lib) return say(err, errlen, why.empty() ? g_why.empty() ? "no Metal GPU" : g_why : why);
        const int bad = canary(dev, lib, why);
        return bad < 0 ? say(err, errlen, why) : bad;
    }
}

}  // extern "C"
