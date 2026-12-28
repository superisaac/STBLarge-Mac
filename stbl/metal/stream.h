// The streams of the macOS build (docs/metal.md, section 5.3): what the launcher (metal/launch.h) and the shim (metal/cuda_shim.cpp) need
// of them. The calls on streams and events are defined in metal/stream.mm, under their names of cuda_runtime.h.
#pragma once
#include <cuda_runtime.h>

#include "metal/metal_runtime.h"

constexpr size_t kMtlArgs = 4096;  // the most bytes of a launch's arguments (setBytes:length:atIndex:)

// Puts a launch at the end of the stream: groups[] threadgroups of threads[] each, args at buffer(0) (copied), and smem bytes of threadgroup
// memory at threadgroup(0).
cudaError_t mtl_dispatch(cudaStream_t st, const MtlPipeline &p, const unsigned groups[3], const unsigned threads[3], size_t smem, const void *args,
                         size_t bytes);

// Device memory of the stream's own, at least `bytes`, in which the launches of one call hand values on to each other: what is in it counts until
// the next call of this for the stream. (Like the launches on a stream, one thread's at a time.)
void *mtl_scratch(cudaStream_t st, size_t bytes);

// Why the GPU's work failed, or null: the first failure stays, and every later call on a stream or an event returns
// cudaErrorLaunchFailure, whose text (cudaGetErrorString) this is.
const char *mtl_failure();
// For the tests: the stream's next command buffer counts as one that failed.
void mtl_break_next(cudaStream_t st);
