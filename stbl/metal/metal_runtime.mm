// Metal device initialization, metallib loading and canary kernel (Phase 2 step 2.4).
// Compiled as Objective-C++ (Clang with ARC); linked into libstbl-metal.dylib.
//
// At dylib load time (__attribute__((constructor))), this module:
//   1. Creates the system default MTLDevice.
//   2. Finds libstbl.metallib next to this dylib (via dladdr) and loads it.
//   3. Runs stbl_metal_canary (metal/canary.metal) to confirm fp contract(off).
//
// All results are reported via fprintf(stderr) during init; callers can check
// mtl_canary_ok() / mtl_device() / mtl_library() without re-triggering the work.
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include "metal_runtime.h"

static id<MTLDevice>  g_device  = nil;
static id<MTLLibrary> g_library = nil;
static int g_canary = -1;              // -1 not run, 0 wrong, 1 ok
static char g_device_name[256] = "?";
static int g_ok = -1;                  // -1 not tried, 0 error, 1 ok

// Find libstbl.metallib in the same directory as this dylib.
static NSURL *metallib_url(void) {
    Dl_info dli;
    if (!dladdr((void *)&metallib_url, &dli) || !dli.dli_fname) return nil;
    NSString *dir = [[NSString stringWithUTF8String:dli.dli_fname]
                     stringByDeletingLastPathComponent];
    return [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"libstbl.metallib"]];
}

static int run_canary(char *err, int errlen) {
    id<MTLFunction> fn = [g_library newFunctionWithName:@"stbl_metal_canary"];
    if (!fn) {
        snprintf(err, errlen, "stbl_metal_canary not found in libstbl.metallib");
        return -1;
    }
    NSError *psoErr = nil;
    id<MTLComputePipelineState> pso =
        [g_device newComputePipelineStateWithFunction:fn error:&psoErr];
    if (!pso) {
        snprintf(err, errlen, "canary pipeline: %s",
                 psoErr ? [[psoErr localizedDescription] UTF8String] : "unknown");
        return -1;
    }
    id<MTLCommandQueue>   q   = [g_device newCommandQueue];
    id<MTLBuffer>         buf = [g_device newBufferWithLength:sizeof(float)
                                                      options:MTLResourceStorageModeShared];
    *(float *)[buf contents] = -1.0f;
    id<MTLCommandBuffer>       cb  = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    float v = *(float *)[buf contents];
    g_canary = (v == 0.0f) ? 1 : 0;
    if (!g_canary)
        fprintf(stderr, "stbl: Metal canary FAILED: fp contract(off) not in effect "
                "(got %.8g, want 0.0 — recheck Makefile flags or metal/canary.metal)\n", (double)v);
    return 0;
}

static int do_init(char *err, int errlen) {
    g_device = MTLCreateSystemDefaultDevice();
    if (!g_device) {
        snprintf(err, errlen, "MTLCreateSystemDefaultDevice: no Metal device");
        return -1;
    }
    snprintf(g_device_name, sizeof g_device_name, "%s", [[g_device name] UTF8String]);

    NSURL *url = metallib_url();
    if (!url) {
        snprintf(err, errlen, "dladdr failed: cannot find this dylib's path");
        return -1;
    }
    NSError *lderr = nil;
    g_library = [g_device newLibraryWithURL:url error:&lderr];
    if (!g_library) {
        snprintf(err, errlen, "Metal library not found at %s: %s",
                 [[url path] UTF8String],
                 lderr ? [[lderr localizedDescription] UTF8String] : "unknown");
        return -1;
    }
    char cerr[256] = {};
    if (run_canary(cerr, sizeof cerr) != 0) {
        snprintf(err, errlen, "canary: %s", cerr);
        return -1;
    }
    return 0;
}

// Runs once at dylib load time; later callers use mtl_init() which returns cached status.
__attribute__((constructor))
static void metal_auto_init(void) {
    char err[512] = {};
    g_ok = (do_init(err, sizeof err) == 0) ? 1 : 0;
    if (!g_ok && err[0])
        fprintf(stderr, "stbl: Metal init: %s\n", err);
}

extern "C" {

int mtl_init(char *errbuf, int errlen) {
    if (g_ok < 0) {
        // constructor should have run; call directly as a fallback
        g_ok = (do_init(errbuf, errlen) == 0) ? 1 : 0;
    }
    return g_ok ? 0 : -1;
}

const void *mtl_device(void)      { return (__bridge const void *)g_device; }
const void *mtl_library(void)     { return (__bridge const void *)g_library; }
int         mtl_canary_ok(void)   { return g_canary; }
const char *mtl_device_name(void) { return g_device_name; }

}  // extern "C"
