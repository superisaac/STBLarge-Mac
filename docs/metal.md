<!-- docs/metal.zh-CN.md is this page in 简体中文: change them together. -->
# Metal on macOS: the plan

STBLarge runs on Linux with an NVIDIA GPU. This is the plan to run it on Apple-silicon Macs through Metal. **None of the README's models has run on a Mac yet.** What there is: the engine's library builds and loads on macOS, `stblarge doctor` checks a Mac, and `stblarge run` and `stblarge serve` answer text there with small checkpoints, which have the layers of NemoChonk-Nano-95B-A7B or of Qwen4-35B-A3B and random weights.

[Section 3](#3-what-was-measured) was measured, on one Mac, and each row says how. In [section 6](#6-the-phases), an item that is done says what was built and how it was checked. Everything else is a plan, a proposal or an open question, and says which. When a phase is done, its section is rewritten as what was checked, and this file turns into the documentation of the macOS port. The README lists "AMD and macOS ports, by the community" as in progress; this is the proposal for the macOS half.

| Phase | What | Size | State |
|---|---|---|---|
| 0 | Settle the open questions with measurements | M | 0.1 and 0.10 are answered but for what needs a Mac with more memory, 0.6 but for the test on an older macOS, and 0.2, 0.3, 0.5, 0.7 and 0.8 are answered; the protocol of 0.9b is written, but its issue is not posted; the other spikes are open |
| 1 | The host side on a Mac, without a GPU: build, `doctor`, the reader, memory sizing | M | Steps 1.1 to 1.7 are done. E1, the exit, waits for `scripts/cmp_build.sh`, which needs the CUDA toolchain; that the CUDA build gets the same input as on `main` is checked |
| 2 | The CUDA runtime on Metal (the shim) | M | Done |
| 3 | NemoChonk decode and prefill, correct | L | Steps 3.1a to 3.1g, 3.3, 3.4, E3a and the CPU's side of 3.2 are done; the other steps are open |
| 4 | `run` and `serve` on a Mac | M | Steps 4.1 to 4.3 are done; step 4.4 is open |
| 5 | Speed | L | Steps 5.1 to 5.4 are done, and of 5.5 all but the speed check |
| 6 | More models | L each | Qwen4-35B-A3B has begun: it answers text with a small checkpoint ([its plan](qwen4-metal.md)) |

S, M and L compare the phases with each other. They are not dates. The steps of each phase, and which of them wait for which, are in [Steps and their dependencies](#steps-and-their-dependencies), at the end of section 6.

## 1. Goal and scope

After the install steps in the README, one `stblarge run MODEL` or `stblarge serve MODEL` downloads the model and runs it on an Apple-silicon Mac, the way it does on a DGX Spark ([CONTRIBUTING](../CONTRIBUTING.md#changes-for-other-hardware)). `stblarge doctor` and `stblarge list` work there too.

The engine keeps its design. The experts stay on the SSD and stream into an expert cache in memory that the CPU and the GPU share, and the weights keep the exact bits of the release. Apple silicon, like the DGX Spark, has one memory for both processors, which is why the design carries over: a buffer that `pread` filled was read by the GPU without a copy (section 3.4).

**The first model is NemoChonk-Nano-95B-A7B-Preview** (`mistral_large5`), called M1 below:

- Its download is 63 GB, the smallest of the models in the README (the next is 106 GB), and `stbl/models/mistral_large5/model.json` lists no converted copy: the MXFP4 experts are read as released.
- Its code sits in one directory: 17 CUDA and C++ files with 39 `__global__` kernels.
- Its host code (`stbl/core/`, `stbl/model.cu` and its own host files) mentions 50 of the 185 entry points that the shared `stbl/kernels.h` declares, and all 33 of `stbl/models/mistral_large5/kernels.h`. The 50 are an upper bound, because `stbl/core/` serves every model; Phase 0, item 11 lists the ones that a run launches.
- Its draft head and its images come after its text works.

**In the first port:** Apple-silicon Macs with macOS 15 or later (Phase 0 item 6; only an M2 Max with macOS 26 and 27 was tried), M1, and the commands `run`, `serve`, `doctor` and `list`.

**Not in the first port** (on macOS these stay "not supported"):

- Intel Macs and any GPU that is not Apple's.
- The other models.
- The cluster mode over RDMA (`docs/cluster/`).
- `STBL_PF_FAST`, the prefill through cuBLAS (21 cuBLAS calls in 4 files).
- The derived copies of a checkpoint (the `ent`, `f11`, `f12`, `gdec`, `kc10` and `p7` formats). M1 needs none.
- The features built on the CUDA virtual-memory calls (`cuMem*`, 63 call sites in 6 files). `STBL_DIRECT_SLOT` is one of them, and it is off by default.

## 2. The rules this plan follows

| Rule in CONTRIBUTING | In this plan |
|---|---|
| Same weights | The Mac reads the released bits and decodes MXFP4, MXFP8 and E8M0 in the shaders. No requantizing or repacking for Metal is planned in the first port. |
| Existing kernels stay as they are | No `.cu` kernel file is edited. The Metal kernels are new files beside them. Where a host file holds device code, a guard leaves that code out on macOS (Phase 1 item 6). |
| Same output | A Mac cannot be compared with `main` on the same hardware. CONTRIBUTING says what to attach then: the branch's raw data alone. This plan adds two checks of its own: whether Metal gives CUDA's bits (Phase 0, item 4), and the comparison with the official implementation of Section 5.6 of the technical report (section 7). |
| Not slower, same measurement | The CUDA build must not change: the maintainers compare the built library with `main`'s function by function, and `scripts/cmp_build.sh` is the script for it. `stbl/metal/test_cuda_build.py` checks on a Mac that the build gets the same input. The speed check on macOS has a cold start that needs no root, and a protocol, which waits for its issue (Phase 0 item 9). |
| No machine-specific numbers, nothing needs root | The cache size comes from what the engine measures when it loads. A tuned constant says which Mac it was tuned on. `iogpu.wired_limit_mb` is not changed (setting a sysctl needs root). |
| Model-specific code stays with its model | M1's Metal kernels go in `stbl/models/mistral_large5/`. The shared ones go in `stbl/metal/`. |
| No renames | The C entry points, options, environment variables and log lines keep their names. The macOS library is a file of its own, `libstbl-metal.dylib`, as the table of backends in `stbl/backends.py` names it. |
| New dependencies | None for Python. The build needs Xcode's Metal toolchain (open question 4). |
| Clear errors | The macOS `doctor` names what is missing: Xcode, the Metal toolchain, a Python of 3.12 or later. |
| Documentation says only what was checked | This file says "plan" wherever it is one. |

## 3. What was measured

All of section 3 was measured on one machine: an Apple M2 Max (12 CPU cores, 30 GPU cores), 32 GiB of memory, macOS 26.6.2, pages of 16 KiB, its internal SSD, Xcode 27.2 with its Metal toolchain (`xcrun metal --version` prints Apple metal version 32023.922), Apple clang 21.0.0 and Python 3.14.6 from Homebrew. The commands that identify such a Mac:

```sh
sw_vers
sysctl -n machdep.cpu.brand_string
sysctl -n hw.memsize
sysctl -n hw.pagesize
xcrun --find metal
xcrun metal --version
```

**No model was run.** These are compile checks and microbenchmarks. The probe programs were throwaway and are not in the repository. Each row says how its number was taken, so that it can be taken again, and Phase 0 turns the ones the design depends on into tests that stay. The Mac was updated to macOS 27.3.1 later, with the same Xcode: a number taken there says so, and the tests of `stbl/metal` pass on both versions.

### 3.1 This Mac and the DGX Spark

| | DGX Spark (technical report, Section 2.1) | This Mac (measured for this plan) |
|---|---|---|
| Memory | 121.7 GiB, shared by the CPU and the GPU | 32 GiB, shared. Metal's `recommendedMaxWorkingSetSize` is 24.96 GiB. |
| SSD, reading 2 MiB pieces | 11.35 GiB/s: io_uring, `O_DIRECT`, 16 in flight, the largest file of DeepSeek-V4.1-Flash-1017 | 6.2 GiB/s: `pread` with `F_NOCACHE`, 4 to 32 in flight, random offsets of a 48 GiB file (1.5 times the memory, so the page cache cannot hold it), 4 seconds per setting |
| GPU reading memory | 222.0 GiB/s: the best over three buffers of 2 GiB (the vendor's figure is 273 GB/s) | 344 GiB/s: a kernel that sums a 4 GiB shared buffer, the best of 6 runs, by GPU timestamps (Apple lists 400 GB/s for the M2 Max) |

So this Mac reads its SSD at about 55% of the Spark's rate and its memory at about 155%. An engine that is limited by the SSD is limited more here. Only this Mac's SSD and GPU were measured.

### 3.2 What Metal reports

| Property | Value |
|---|---|
| Memory | Unified. `recommendedMaxWorkingSetSize` 24.96 GiB. |
| Largest single buffer (`maxBufferLength`) | 18.72 GiB |
| Threadgroup memory (`maxThreadgroupMemoryLength`) | 32,768 bytes |
| Threads per threadgroup | 1024 at most |
| SIMD-group width (`threadExecutionWidth`) | 32 |
| GPU families | apple7, apple8, metal3, metal4. Not apple9. |
| `sysctl iogpu.wired_limit_mb` | 0 (the default) |

### 3.3 What the shader language accepted

Each item is a small kernel that was compiled on this Mac at run time (`makeLibrary(source:)`). Where a row says "ran", the kernel also ran and gave the expected result.

| Item | Result |
|---|---|
| Offline build: `xcrun -sdk macosx metal -std=metal3.1 -c kernel.metal -o kernel.air`, then `xcrun -sdk macosx metallib kernel.air -o kernel.metallib` | Both commands ran as written and made the library. |
| The kernels of the port compiled at run time where a program can read neither Xcode nor the Command Line Tools (step 0.6, macOS 27.3.1) | Ran. The compiler is a service of macOS (`MTLCompilerService`), which opened files under `/System` and `/usr` only. The 127 kernels in 21 files took 0.8 s; in the first run of all, which could read everything, 1.3 s. Compiled again they take 0.01 s, from a cache that macOS keeps. |
| `bfloat` load, convert and store (Metal Shading Language 3.1) | Compiled |
| `simdgroup_matrix` of 8 by 8 in `half`, `float` and `bfloat` | Compiled. In `float` a product adds its terms one after the other, each with a fused operation: `c = fma(a[k], b[k], c)` for k = 0, 1, 2, …, bit for bit on this Mac (`metal/test_math.cpp`, step 4.3), and so it does with factors in `half` or `bfloat` and the sums in `float` (`metal/ops/matrix.metal`, step 5.3). The specification of the language does not say how these functions round. Nor does it have a function that adds two matrices: with `thread_elements()`, which only Metal's header names, an addition takes about 3 cycles, and with a product by the identity 20 (step 5.2). |
| `atomic<float>` with `fetch_add`; 32-bit `atomic_fetch_max` | Compiled |
| `simd_shuffle_xor`, `simd_shuffle_down`, `simd_broadcast`, `simd_ballot`, `simd_sum`, prefix sums | Compiled |
| The 4 threads of a quad-group, which give each other values with `quad_broadcast` (step 5.2, macOS 27.3.1) | Ran. On this Mac they are 4 neighbouring lanes of a SIMD-group, thread q the lane 4 n + q. The specification of the language does not say so (sections 4.4.1 and 6.10.3 of version 4.1). The products need it, so the library asks the GPU when it loads (`metal/canary.metal`). |
| `fma`, `precise::exp`, `precise::tanh`, `precise::log`, `precise::sin`, `rsqrt` | Compiled |
| `popcount`, `clz`, `ctz`, `reverse_bits`, `mulhi`, `extract_bits`; `half`; templated kernels; a threadgroup array of 32,768 bytes | Compiled |
| `#pragma METAL fp contract(off)`; `#pragma METAL fp math_mode(safe)` (language 3.2); `MTLCompileOptions.mathMode = .safe` with precise functions | Compiled |
| Language 4.0 with `metal_tensor` and the `MetalPerformancePrimitives` header | Compiled only |
| A kernel that reads through a table of 64-bit values taken from `MTLBuffer.gpuAddress`, cast with `reinterpret_cast<device const float*>(ulong)` | Ran, with `useResource` on the buffers |
| 64-bit `atomic_fetch_max_explicit` on an `atomic_ulong` | **Did not compile.** The CUDA sources use 64-bit atomics only as `atomicAdd` on counters (for example the mismatch counters of the self-check kernels); 64-bit add was not tried. |

### 3.4 Moving the weights: SSD, CPU and GPU

| Measured | Result |
|---|---|
| `pread` with `F_NOCACHE`, 2 MiB at random offsets of the 48 GiB file | 4, 8, 16 and 32 in flight 6.19 to 6.22 GiB/s. Taken again for step 1.3, with the file's pages dropped from the page cache before each run: 1 in flight 3.90, 2 in flight 6.00, 4 to 32 in flight 6.18 to 6.20. (The first run had 3.91 for 2 in flight, which is the number of 1.) |
| The same reads with the buffer's address or the file offset off a multiple of 4 KiB | They go through the page cache in spite of `F_NOCACHE`: more than 9 GiB of the file were in it after 4 seconds. Reads of up to 256 KiB leave nothing there, but the drive reads whole pages of 16 KiB for them: 16.2 KiB for a row of 256 bytes, where the aligned blocks around it take 4.2. |
| `MTLIOCommandQueue` loading into a shared buffer, the same file | 7.3 to 8.9 GiB/s, **but through the page cache**: after it ran, `pread` over the same file read 8.0 GiB/s instead of 6.2. It is not an `O_DIRECT` replacement and the plan does not use it. |
| `pread` of 2 MiB pieces straight into a 1 GiB anonymous `mmap` region wrapped with `makeBuffer(bytesNoCopy:)` | The CPU's checksum of the bytes equals the GPU's. The GPU reads what `pread` wrote, with no copy. |
| 16 `pread` readers at 6.17 GiB/s on a cold 48 GiB file while the GPU kernel streams | The GPU kernel: median 330 GiB/s, best 336. That is about 4% below 344 GiB/s alone. |
| A fixed piece of GPU work beside the engine's reads and copies, or beside CPU threads that spin (step 5.4, macOS 27.3.1) | At most 8% slower. |
| The GPU's clock in a prefill that lasts, by the chip's own counters (IOReport; step 5.4, macOS 27.3.1, a 65 W adapter) | 1398 MHz in the first 12 seconds. Then about 1300 with every expert in the cache (32 W), and 1160 to 1200 when experts are read meanwhile (24 W): the same work takes up to a fifth longer. |
| The same in a decode that lasts: one position a pass, every expert in the cache (step 0.9b, macOS 27.3.1) | 1398 MHz and 20 W for about 7 seconds, in which a pass takes 28 ms. Then 950 MHz, falling to 850, and 11 W: 31 to 32 ms. After a pause of 5 seconds the GPU keeps 1398 MHz for 4 to 5 seconds, and after one of 30 or 60 for about 7 again. |
| The same decode for 4 minutes without a pause (step 0.9b, macOS 27.3.1) | At about 800 MHz a pass took 32 to 33 ms. After 2 minutes macOS's thermal pressure level was heavy. Before 3 minutes were over the clock fell to 450 to 700 MHz, and a pass took 35 to 43 ms (up to 82 for 2 seconds after a new start). The sensors of the power management chip showed 77 °C. In another run, after half an hour of tests, a pass took 58 to 72 ms while the level was nominal, so the level does not show every slowdown. |
| Reads of 2 MiB past the page cache for a minute, at random offsets of 12.4 GiB of files, 8 in flight (step 0.9b, macOS 27.3.1) | 358 GiB: 6.25 GiB/s in the first 5 seconds, then 5.9 to 6.0. |
| `F_NOCACHE` reads of 4.1 GiB of a checkpoint that another program has just read (step 0.9b, macOS 27.3.1) | 42.3 GiB/s: they come from the page cache. After a load of the model, which drops the checkpoint's pages from there without root (Phase 1 item 5), none was left, and the same reads ran at 6.1 GiB/s, as before. |

### 3.5 Round trips between the CPU and the GPU

| Measured | Result |
|---|---|
| Waiting for one tiny kernel, `waitUntilCompleted` | median 138.6 µs (10th to 90th percentile: 110.9 to 214.9) |
| The same, spinning on the command buffer's `status` | 132.9 µs (119.2 to 158.4) |
| The same, completion handler and a semaphore | 149.8 µs (120.3 to 211.0) |
| The same, the GPU signals an `MTLSharedEvent` and the CPU spins on it | 121.7 µs (99.0 to 146.7) |
| Where the time of such a round trip goes (medians, two runs) | 133 to 140 µs: 4 to encode, 2 to commit, 68 to 72 until the GPU starts, 9 on the GPU, 49 to 51 until the CPU sees the event |
| Other ways to make it | Command buffers with unretained references: the same. A Metal 4 queue (macOS 26): 97 to 99 µs; but a whole pass of the model took as long with it as without (step 5.1). Command buffers that are committed beforehand and released by an event that the CPU sets: 161 to 167 µs with one for each step, 132 to 133 with all steps in one |
| 1, 25 and 100 dependent tiny kernels in one command buffer, then a spin | 133, 212 and 449 µs |
| Dependent dispatches in one serial compute encoder | 1.2 to 1.6 µs of GPU time and 0.10 to 0.17 µs of CPU time each; 1000 of them take 1.5 to 1.7 ms |
| 2000 small command buffers one after another | 16 to 17 µs each, the CPU's encoding included |
| A value stored by a kernel, read by the CPU while a kernel that follows it in the same command buffer still runs | Not visible until that kernel ended: the CPU saw it at 8112 µs, after an 8 ms kernel, and the command buffer ended at 8150 µs. The next four rows have an event or a new command buffer in between. |
| The same with a kernel of 8.0 ms behind the values, 60 trials in each of three runs, the CPU polling the memory | Seen after 8.3 to 8.5 ms (medians), never while the kernel still ran, and in 3 to 6 of 60 trials some of the 4096 values were still the old ones when the last one was new |
| The CPU waits for an `MTLSharedEvent` signalled between two encoders of one command buffer, the values before it and the long kernel after it | The values were right in all trials. But the CPU saw the signal while the long kernel still ran in only 4 to 8 of 60: medians 8.3 to 8.4 ms |
| The signal as the last command of a command buffer, the long kernel in the next one, committed right after it | Right in all trials, and seen while the long kernel still ran in all: 130 to 138 µs after the commit (medians; 90th percentile 294 to 570). With both command buffers encoded before the first commit: 128 to 133 µs |
| 40 layers of 0.25 ms of kernels, the host waiting once in each and then working for 20 µs (medians of 25 passes, three runs) | 252 to 253 µs per layer without the wait, in one command buffer. With the signal inside a command buffer, which is committed at the wait: 480 to 490. With a commit at the signal and another at the wait: 420 to 423 |
| A kernel that spins on a flag the CPU stores later | It saw the flag in 2 of 10 runs. The others ran to their iteration limit (about 18 s). |
| A launch after the GPU had nothing to do (step 5.4, macOS 27.3.1) | After a pause of 0.5 ms or less it begins 0.09 ms after its commit. After 1 ms or more it takes 0.4 to 0.7 ms, for the GPU has switched itself off (the chip's counters call the state OFF). After 3 ms or more a kernel that reads 256 MiB also runs for 1.0 to 1.6 ms instead of 0.77. |
| The same when a kernel of another queue, one thread that counts, runs during the pause | It begins after 0.06 to 0.07 ms and runs at full speed after any pause. The counting takes 1.5 W. |

What the engine can rely on: a round trip between the CPU and the GPU costs 0.12 to 0.21 ms, a kernel inside one command buffer costs microseconds, and neither side can poll the other's memory while work is running. The CUDA engine waits on the host for each layer's router scores (`cudaEventSynchronize(m->route_ev[il & 1])` in `stbl/core/moe_sched.cu`) and decides the expert reads there. That is at least one round trip per layer. For a model of 40 layers, these numbers alone make 5 to 8 ms per token, unless the GPU has other work in that time (Phase 5 item 1). And while the host waits for something other than the GPU, such as the drive, the GPU needs something to do, or the next launch begins 0.4 ms late.

### 3.6 A 4-bit decode kernel

A GEMV over MXFP4 weights (E2M1 codes and one E8M0 scale per 32): 1,048,576 rows of k = 4096, 2.125 GiB in all, one SIMD-group per row, fp32 decode and FMA. Its result matches a CPU reference in double to a relative error of about 2e-7.

| Kernel | GiB/s |
|---|---|
| Read-only kernel with the same access pattern (it sums the bytes) | 356 to 363 |
| Decode by a lookup table; by arithmetic | 131.4; 131.3 |
| With more independent work per lane; all loads issued first | 126.7; 123.9 |
| 2, 4 and 8 rows per SIMD-group sharing the activation | 132 to 134 |
| A 256-entry table in threadgroup memory | 133.1 |

Every variant reads 124 to 134 GiB/s, 34 to 37% of the read-only kernel. A plain port of the decode loop would use about a third of the memory bandwidth.

**What held them back** was found with step 3.1f: the decode, and the reads of the activation. Below, each kernel after the second has one change more than the one before it, and all give the same bits. They ran on M1's shapes, 8 experts a launch out of 640 (1 GiB), on macOS 27.3.1, timed by the GPU's clock:

| Kernel | 4096 × 768, GiB/s | 768 × 4096, GiB/s |
|---|---|---|
| Only reads the codes and the scales | 325 | 304 |
| The form of M1's CUDA kernel: a SIMD-group a row, each code through a table of 16 values | 88 | 110 |
| The 8 codes of a word decoded by shifts of the whole word, two of them at once | 140 | 155 |
| And 8 threads for a row, so 4 rows in a SIMD-group: `stbl_ml5_xgemv` | 266 | 249 |

A core of this GPU does 128 additions, `fma` or bitwise operations in a cycle, but 32 shifts ([metal-benchmarks](https://github.com/philipturner/metal-benchmarks); not measured here). `fp4x8()` in `metal/ops/common.h` makes 7 shifts for 8 codes. The activation in fp32 is 8 times as many bytes as a row's codes: with 4 rows in a SIMD-group, its 32 threads read 8 places of it at a time and not 32. The last kernel makes its additions in the order of the CUDA kernel, and reads at 82% of the read-only one. For two columns at once it reads 205 and 185 GiB/s. Since step 5.2 the 4 threads of a quad-group, whose 4 rows need the same places of the activation, load a quarter of them each and give them to the others. The kernel now reads 333 and 307 GiB/s, as fast as the one that only reads, and 236 and 240 for two columns.

### 3.7 The host code on macOS

Measured before the port, at commit 8d9c3b3. Phase 1 says what changed since.

| Measured | Result |
|---|---|
| `ent_decode.o`, `img_resize.o`, `gdec_cpu.o`, `entconv`, `entxconv`, `f12conv`, `f12resconv`, built by hand with the Makefile's flags (including `-march=armv8-a+crc`, which the Makefile uses on arm64) | All seven compiled, unchanged, with no diagnostic. `make` itself was not run. |
| The 20 CPU-only tests of CONTRIBUTING, in a fresh virtual environment (`requirements.txt`, the images packages, `jinja2`) | 19 pass. `test_mistral_images.py` fails one check: 26 of 65 images do not equal the official BF16 pixel values bit for bit (its message names the first three; the grids are equal), with Pillow 12.3.0 and opencv-python-headless 5.1.0. The cause is in Phase 1 item 7. Two tests need network access (they look up sizes on Hugging Face) and two need `jinja2`. |
| `ctypes.CDLL` on a dylib named `libstbl.so` | It loaded, and a probe function returned the expected value. The linker signed it ad hoc. |
| `stblarge doctor` | "this is Darwin; the engine runs on Linux (it reads the checkpoint through io_uring, a Linux interface), so nothing was checked". Exit status 2. |
| `stblarge list` | It ran, printed "No models here" and the places it looked in, and exited with status 0. No model had been downloaded on this Mac; the case with a model present was not tried. |
| Python | `/usr/bin/python3` is 3.9.6. `pyproject.toml` asks for 3.12 or later, so a macOS install needs another Python (the one measured here came from Homebrew). |
| The host code with CUDA types declared by a header of about 60 lines: `model.cu` and what it includes, through `clang++ -std=c++17 -fsyntax-only -x c++` | 194 errors. 93 are in `core/pf_fast.cu` (cuBLAS, not in the first port), 28 in the io_uring reader, 26 in the derived stores (`ent_store.cu`, `gdec_store.cu`), 8 in `models/mistral_large5/prefill.cu`, and the rest in `row_table.cu`, `optlib.cu`, `moe_sched.cu` (`cudaEventRecordExternal`), `calib.cu`, `engine_load.cu` and a few more. **A syntax check only: nothing was built or run.** |
| The files of that kind | Of 130 `.cu` files that are not kernel files, 112 contain no device code at all. |

### 3.8 GPU work that macOS stops

The display shares the GPU, and macOS stops a command buffer that is in its way: it ends with the error `Impacting Interactivity` (`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`). The kernel here only computes, in threadgroups of 256 threads. Beside it a second process sent a tiny command buffer every 4 ms, as a program that draws would. Each cell gives the command buffers that were stopped, and the longest that the second process waited for one of its own.

| What a command buffer held | macOS 26.6.2 | macOS 27.3.1 |
|---|---|---|
| One launch of 0.3 s, threadgroups of 1 ms | 0 of 4; 2.8 ms | 0 of 3; 4.2 ms |
| 50 launches of 10 ms, threadgroups of 1 ms | 0 of 3; 3.5 ms | 0 of 2; 5.1 ms |
| One launch of 0.08 s, threadgroups of 3 ms | 0 of 8; 7.0 ms | 0 of 30; 12.1 ms |
| One launch of 0.08 s, threadgroups of 10 ms | 0 of 8; 15.0 ms | 0 of 30; 19.0 ms |
| One launch of 0.1 s, 400 threadgroups of 30 ms | 0 of 6; 34.0 ms | 1 of 5; 25.0 ms |
| One launch of 0.3 s, 400 threadgroups of 100 ms | 2 of 2; 42.0 ms | 0 of 2; 91.5 ms |
| One launch of 0.1 s, 120 threadgroups of 100 ms, which all ran at once | 0 of 3; 2.0 ms | 0 of 2; 2.3 ms |

The second process waited longer the longer a threadgroup ran, so it seems that the GPU takes up another program's work only between threadgroups, and that macOS acts on this wait, not on the length of a launch or of a command buffer. The 120 threadgroups that ran at once left room for the other process and were not stopped. Which launch is stopped is partly chance.

The first failure of the GPU in this port was of another kind. On 26.6.2 four launches of a product that wrote 2.8 MB behind the end of its output were stopped in 15 of 15 command buffers, the longest after 0.9 s on the GPU; with the writes inside the buffer none was stopped, and they took 39 ms. On 27.3.1 the same wrong writes had no effect: all 15 ended normally.

## 4. What ties the engine to CUDA and to Linux

Counts are at commit 8d9c3b3, over the 271 tracked `.cu` and `.cuh` files under `stbl/`. The pattern is what `grep -E` was given.

| Construct (pattern) | Uses / files | On Metal |
|---|---|---|
| Kernels (`__global__`) | 476 / 124 (154 in `ops/`, 39 in `mistral_large5`) | Written again in Metal Shading Language. This is the bulk of the work. |
| Tensor-core instructions (`mma.sync` 60 / 33, `ldmatrix` 20 / 4) and `cp.async` (90 / 17) | in the prefill paths | Not translated. Metal has `simdgroup_matrix` and no asynchronous copy, so these kernels are designed again (Phase 5). |
| Warp shuffles (`__shfl*_sync`) | 235 / 61 | `simd_shuffle*`, `simd_sum`, `simd_ballot` |
| Atomics (`atomicAdd`, `atomicMin`, `atomicMax`, ...) | 61 / 30 | Metal atomics. The 64-bit uses are `atomicAdd` on counters; 64-bit add was not tried (section 3.3). |
| Explicit rounding (`__fadd_rn`, `__fmul_rn`, `__fmaf_rn`, `__fdiv_rn`, `__fsqrt_rn`, `__frcp_rn`) | 1317 / 89 | `fma` and precise functions, with `fp contract(off)` and safe math |
| Programmatic dependent launch (`cudaGridDependencySynchronize`, `cudaTriggerProgrammaticLaunchCompletion`, `cudaLaunchAttributeProgrammaticStreamSerialization`) | 4 call sites, in `ops/common.cuh` and one more file | An ordinary dispatch. `STBL_PDL=0` already turns it off. |
| CUDA graphs (`cudaGraph*`) and `cuStreamWriteValue32` | 4 / 2 and 8 / 3 | No graphs. `STBL_GRAPH=0` already makes plain launches, and a dispatch is cheap (section 3.5). |
| Dynamic shared memory (`extern __shared__` 68 / 45, `cudaFuncSetAttribute` 39 / 19) | | The limit measured here is 32 KiB per threadgroup (Phase 0, item 8). |
| The runtime (`cudaMalloc` 129 / 49, `cudaMallocHost` 45 / 24, `cudaMemcpyAsync` 253 / 72, `cudaStreamSynchronize` 122 / 55) | | The shim (section 5.3) |
| cuBLAS (21 calls / 4 files), `cuMem*` (63 / 6) | | Not in the first port |

The link to Linux: files under `stbl/core`, `stbl/ops`, `stbl/model.cu` and `stbl/models/mistral_large5` that mention io_uring (22), `O_DIRECT` (10), `/proc/` (8), `MemAvailable` (8), `posix_fadvise` (6), `cpu_set_t` (5), `MAP_POPULATE` (1) and `STATX_DIOALIGN` (1). In Python, `doctor.py` (Linux only), `run.py` (`RLIMIT_MEMLOCK`, `nvcc` and `CUDA_HOME` messages), `serve.py` (`/proc/self/status`) and `scripts/bench_suite.py` (`/proc/uptime`, the boot id, `/proc/buddyinfo`). `vision_mem.py` already has a fallback without `/proc`.

One fact makes the plan possible. Every kernel the recipes use is a C function in `kernels.h` that takes raw pointers and a stream, for example `stbl_ml5_mx_gemv(y, W, E, x, rows, k, n, m->st)`. Below that line is CUDA. Above it is host C++: the expert cache, eviction, prefetch and the scheduler.

## 5. The strategy

### 5.1 The decision

**Keep the engine's host code, and put Metal under it.** Three layers change and everything above them stays.

```
Python: run, serve, doctor, list          small macOS branches in doctor, run and serve
   |  ctypes, stbl/stbl.h
libstbl-metal.dylib, libstbl.metallib
   |- the engine's host code               unchanged: stbl/core/*.cu, models/*/recipe.cu, model.cu
   |      compiled as C++ on macOS, against
   |- a CUDA runtime shim on Metal         new: stbl/metal/
   |- the kernel entry points of kernels.h new: the same C functions, in Metal Shading Language
   |- the reader's system calls            new: io_uring's three calls over a pool of pread threads
```

The expert cache, eviction, prefetch, the scheduler and the loaders live in `stbl/core/`: 114 files and about 23,400 lines. Porting under the C functions keeps one copy of them.

### 5.2 The alternatives

| Alternative | Why not |
|---|---|
| A. A backend interface through the engine, with the CUDA code behind it | It touches nearly every file of `stbl/core/` and every recipe: the files that `scripts/cmp_build.sh` compares, and the rule "Existing kernels stay as they are". |
| B. A separate Metal engine | It writes the cache, eviction, prefetch and scheduling again. The two copies drift. |
| C. The shim and Metal kernels under the C functions (chosen) | The host code is shared. The cost is a runtime shim and a rewrite of the kernels. |
| D. MLX, ggml or llama.cpp as the compute backend | It adds a large dependency and puts the arithmetic in someone else's kernels, so the exactness arguments and the comparison of Section 5.6 would be about those kernels. |
| E. Translating the `.cu` kernels by a tool | Not tried. The kernels are written around instructions without a Metal counterpart (`mma.sync`, `cp.async`, block-scaled FP4 and FP8 MMA), so a translation would end as a rewrite. |

### 5.3 The pieces

**The host code on macOS.** The `.cu` files of the host side are compiled as C++ (`-x c++`) against shim headers that stand in for `cuda_runtime.h`, `cuda.h`, `cuda_bf16.h` and `cuda_fp8.h`. The shim does not define the device built-ins (`threadIdx`, `__shfl_sync`, ...): device code that is left in a host file fails to compile, and cannot run silently on the CPU. On M1's path three host files hold device code: `core/leaf.cu` (3 kernels), `core/sample.cu` (4) and `models/mistral_large5/prefill.cu` (1 kernel and 2 launches). By their header comments, `leaf.cu` is the draft head's runner-up in the verify forward, `sample.cu` is the sampling of `serve.py`'s Sampler on the GPU, and `prefill.cu` is the layer-wise prefill, so their Metal kernels come with the feature they serve (Phase 3 and Phase 4). `core/pf_fast.cu` and `models/mistral_large5/prefill_fast.cu` (cuBLAS) are not in the first port.

**Memory and pointers** (`metal/mem_runtime.mm`). Every allocation is a shared `MTLBuffer` of whole pages of 16 KiB. A device pointer that the engine holds is the buffer's GPU address (`gpuAddress` plus an offset); kernels receive it as a 64-bit value and use it as a pointer (section 3.3: this ran). Pinned host memory (`cudaMallocHost`) is memory of the process that a buffer is made around (`bytesNoCopy`), and the engine holds its CPU address. It lies in a range of addresses of its own (from 2^44), so that no pinned pointer can be taken for a device pointer: GPU addresses are numbers that a CPU pointer can have too. Two tables with one entry per page give the other side's address of either kind, without a lock. `launch()` turns pinned pointers into GPU addresses with them, since the engine passes `route_h` straight to kernels, and refuses a pointer to anything else, which the GPU would not report (Phase 0 item 1). All buffers are in one `MTLResidencySet`, which every queue uses. `cudaMemcpy` and `cudaMemset` are `memcpy` and `memset`. The expert cache is one shared buffer: a heap is limited to `maxBufferLength` as a buffer is, and two buffers wrapped around one `mmap` region are not contiguous on the GPU (Phase 0 item 1). The reader fills its slots through the buffer's CPU pointer.

**Streams, events and graphs** (`metal/stream.mm`). A stream is a command queue with at most one open command buffer, and in it one open serial compute encoder, where the launches run in their order. Metal does not follow memory that kernels reach by its address, so a fence orders one encoder behind the last. `cudaEventRecord` ends the command buffer with a signal of the stream's `MTLSharedEvent` and commits it, because the host would see a signal in the middle of it too late (section 3.5); `cudaStreamSynchronize` and `cudaStreamQuery` commit too, and so does the 64th launch of a command buffer, for a prefill makes hundreds between two synchronizations. When the host waits for an event (`cudaEventSynchronize`), what was launched behind its record is committed as well, so that the GPU works on it during the wait (Phase 5 item 1). While the engine waits for the drive it calls `mtl_host_waits` again and again: what was launched so far is committed, and when the GPU has nothing left to do, one of its threads counts, so that it does not switch itself off (section 3.5). A wait of the host spins, which was the fastest of the waits that were measured (section 3.5), and after 3 ms sleeps between looks. `cudaStreamWaitEvent` encodes a wait. A copy or a fill on a stream with nothing in flight is a `memcpy` or a `memset`, so the reader's streams, which only copy, never reach Metal. Behind work it is a small kernel in the stream's order (`metal/runtime.metal`), and so is `cuStreamWriteValue32`; a copy to pageable memory, or of more than 4,080 bytes from it, waits for the stream first. A stream also has memory of its own, in which the launches of one call hand values on to each other (`mtl_scratch`). When a command buffer fails, every wait ends, and every later call returns `cudaErrorLaunchFailure`, whose text names the kernels that were in it. The CUDA graph is off (`STBL_GRAPH=0`), and so is programmatic dependent launch (`STBL_PDL=0`).

**Kernels.** Each C function of `kernels.h` gets a Metal kernel (`.metal`) and a launcher (`.mm`, since the CUDA library takes in every `.cpp` of `models/*/`). The launcher calls `launch()` (`metal/launch.h`) with the arguments of the CUDA one, and names the kernel in place of the `__global__` function. The kernel takes the arguments as the members of one struct. No compiler compares the two sides, and a mistake would only give wrong values, so a kernel's first launch compares them with what the library says of the struct (Metal's reflection): the number of the arguments, their places and types, and what each pointer points to. Every pointer is looked up, also those in a struct that is passed by value. Templates become explicit Metal instantiations, each with a name of its own. The library is built offline (`xcrun metal`, then `metallib`; section 3.3) and read when the engine loads. Sources are compiled with `fp contract(off)` and safe math, because Metal's default is fast math and a kernel that is built without them changes its rounding without any error. A canary kernel whose result changes under contraction or fast math guards the flags (section 7).

**The reader.** The engine's own, `core/io_uring.cu`, unchanged. It makes three system calls (`io_uring_setup`, `io_uring_enter`, `io_uring_register`), and `metal/reader.cpp` provides them: the rings in shared memory with the kernel's layout, and one pool of threads for the process that calls `pread` for each entry. So the queues, the promotion of a prefetch and the counters are the ones of Linux, and there is no second loop to keep in step. A checkpoint is opened with `F_NOCACHE`, macOS's `O_DIRECT`. The engine keeps its default of 16 reads in flight, but at most 4 of them are prefetches, and not 8 (`STBL_URING_PF`; Phase 5 item 4).

**Memory sizing.** The engine sizes its expert cache from `MemAvailable` in `/proc/meminfo`. macOS has no `/proc`; `metal/proc.cpp` writes the three files of it that the engine opens from macOS's own counters. Section 5.4 says how the cache's size is limited beyond that.

**Python.** `doctor`, `run` and `serve` get macOS branches, and `stbl/backends.py` picks the library. `make` has one branch for Darwin; the rules for Linux are not touched.

### 5.4 How much memory it takes, and how to limit it

Apple silicon has one memory for the CPU and the GPU, so the memory the engine uses is what it holds on both sides together. This section writes down what limits the CUDA engine today, and what the plan does on a Mac.

**Today, on Linux.** Read from `stbl/core/engine_load.cu`, `stbl/run.py`, `stbl/serve.py` and the README; the options were checked with `--help` on the Mac. Nothing here was measured. The engine allocates the resident weights, its buffers, and the KV and state buffers of `--ctx` first. The expert cache gets what is then available (`MemAvailable`) less a headroom: 4 GiB plus 4 KiB per position of `--ctx` by default, about 4.1 GiB at the 32,768 of `stblarge run`. The cache is not made larger than it can fill (`cache_cap`). `stblarge run` leaves nothing more free by default, so it takes the largest cache that fits. `stblarge serve` leaves 15 GiB free in all.

| Option | What it limits |
|---|---|
| `--reserve GIB` (`run`, `serve`) | Leaves that much more memory free, beyond the headroom. The README says the answers stay the same. |
| `--headroom GIB` (`serve`) | Replaces the engine's headroom; `--reserve` adds to it. |
| `--cache-max-gib GIB` (`serve`) | An upper bound of the expert cache. `run` has no such option; the engine reads the variable `STBL_CACHE_MAX_GIB`, which `serve` sets from it. |
| `--ctx N` | The KV and state buffers, which are allocated before the cache is sized. |
| `--session-budget-gib GIB` (`serve`) | Host memory for the saved states of other conversations (default 2). |

No option limits the resident weights and the fixed buffers: they are the least memory the model needs.

**On a Mac** the same options and variables hold, and the block of `engine_load.cu` that sizes the cache stays, with one guarded line. The cache gets the least of three numbers (`mtl_cache_memory` in `metal/mem_runtime.mm`):

- what the system has available, less the headroom. Available are the free, the file-backed and the purgeable pages, as on Linux (Phase 0 item 10 says what was measured about them);
- what is left of Metal's working set (24.96 GiB on the measured Mac, section 3.2) after what the engine holds, less 1.5 GiB for the buffers it allocates after the cache, and less what `--reserve`, `run` and `serve` want left free beyond the engine's own headroom, up to 5 GiB. Text needs little of that: the small model of step 3.4 allocates 58 MiB after its cache, for any `--ctx`, and with M1's vocabulary the engine allocates 78 MiB, or 79 with the draft head, whose own buffers are there before the cache (step 4.2). The rest is for images. M1's vision tower opens with the first one and takes 3.11 GiB, and up to 0.3 GiB more while it encodes (step 4.3). The cache is one buffer and cannot lend it memory, so an image without this room is refused;
- the largest buffer Metal gives (18.72 GiB there), for the cache is one buffer.

The load prints one line with these numbers. Further:

- The shim counts every buffer, device and pinned. An allocation that would pass the working set fails with a message that names the options to change (`stbl/test_metal_budget.py`).
- A user can raise the working set only with a system setting that needs root, `iogpu.wired_limit_mb` (0, the default, on the measured Mac). The engine does not change it. Whether Metal's working set follows it was not tested.
- The options must change the speed and not the output, as the README says of `--reserve`. Section 7 checks that on the Mac.
- While the layer-wise prefill runs, it borrows its buffers from the expert cache, at most a quarter of it. On a Mac a pass takes only as many positions as fit there (Phase 3 item 3). The slots for the experts that it reads are at most a quarter of the cache too with CUDA, and here up to half of it (Phase 5 item 4).

A smaller cache means more experts read from the SSD for each token, so the speed falls. Each expert that misses the cache also takes longer to read than on a DGX Spark: the measured SSD reads 6.2 GiB/s against 11.35 GiB/s (section 3.1). With a checkpoint of M1's size and random weights a token took 77 to 100 ms with 12 to 21% of the experts in the cache (Phase 5 item 4; since step 5.1 it takes about 5 ms less), and 28 ms when none was missed (Phase 5 item 1). What `run` leaves free by default on a Mac is a question for the maintainers (section 9, question 8): with today's 4.1 GiB the measured Mac's memory pressure stayed normal, and with 3 GiB it went to warning once.

## 6. The phases

### Phase 0: settle the open questions (M)

Each item is a question that changes the design, how to answer it, and what ends it.

1. **Pointers and residency.** Can the model of section 5.3 work with a cache of about 25 GiB in buffers of at most 18.72 GiB? How many buffers can a command buffer use through `useResource` or a residency set? How do the kernels that read pointer tables built by the host (the grouped expert kernels) get GPU addresses into those tables? The measured 32 GiB Mac must stay below the working set (24.96 GiB), so a larger test needs a Mac with more memory. *Ends with:* a test that does this with the number and sizes of the buffers the M1 load will use. **Answered**, but for a cache larger than the working set of this Mac:
   - Heaps of 20 GiB and more were refused, so a heap is no way past `maxBufferLength`, and the cache is one buffer of at most that size. (Two buffers of one placement heap have contiguous addresses for the CPU and for the GPU, and a kernel walked from one into the other by one pointer. Two buffers around the halves of one `mmap` region had a gap of 32 KiB between them on the GPU.)
   - A residency set on the queue held 64,000 buffers of 16 KiB, and a kernel read a word of each through a table of their addresses. One more buffer in the set costs about 2 µs. The round trip of a small command buffer did not depend on the size of the set.
   - A buffer takes no memory until it is used, and the first command buffer uses all buffers of the set: 4 GiB that had been written were resident after 0.08 to 0.13 s (three runs), and 4 GiB that nobody had written after 0.17 to 0.71 s (four runs). So the cache takes its whole size at once, as `cudaMalloc` does on CUDA.
   - Between 2 and 5 seconds after the last work macOS takes the memory out of residence. The next command buffer took 0.08 to 0.10 s for 4 GiB. A pause costs that once; nothing is done about it.
   - **A wrong address is no error.** A kernel that read or wrote an address without a buffer completed without an error: the read gave 0 and the write was lost. Metal's shader validation (`MTL_SHADER_VALIDATION=1`) reported the address 16 and did not report one in an unused range. Hence the check of every pointer at a launch. (One exception was seen, on macOS 26.6.2 only: section 3.8.) That check does not see how far a kernel goes from there; the tests' output memory has a margin on either side that shows it.
   - Buffers of 16 KiB and more have their pages alone; smaller ones share them, so the shim makes none smaller. The GPU read memory of the process (`bytesNoCopy`) as fast as Metal's own, 343 to 347 GiB/s.

   The test is `metal/test_memory.cpp`: random allocations of both kinds, up to 310 at once, found from both sides at every step and used by 8 threads at once.
2. **What the CPU can see, and when.** The engine's layer pattern is: router scores are written to host-visible memory, an event is recorded, the host waits and decides the reads, and the GPU goes on with the shared expert queued behind the event. Measure whether data written before an event signal is visible once the CPU sees the event while later work of the stream still runs, with the signal between two encoders and between two command buffers, and what ending a command buffer at each such event costs. *Ends with:* the rule the shim follows at `cudaEventRecord`, and its cost per layer. **Answered** (section 3.5): the data is right behind every signal, but only a signal that ends its command buffer comes in time. The rule: a record encodes the signal as the last command of the command buffer and commits it. Its cost: 0.15 ms per layer, which is the 0.17 ms measured less the 0.02 ms that the host works.
3. **The round trip of each layer.** At least 0.12 to 0.21 ms per layer (section 3.5). Does the first port live with it, or is a GPU-side lookup of the expert cache worth building first (when every expert of a layer is cached, no host step)? *Ends with:* a ceiling on tokens per second, written here as arithmetic from measured numbers (the round trips, and the bytes read per token over 6.2 GiB/s), and the decision. **Answered:** the first port lives with it. 28 of M1's 72 blocks have routed experts, so a token makes 28 round trips; at 0.148 ms each (item 2) that is 4.1 ms. An expert is 3,342,336 bytes, so the 280 of a token are 0.87 GiB, or 141 ms at 6.2 GiB/s when none is cached: 1.41 ms for each percent of misses. The round trips and the reads alone thus allow 1000 / (4.1 + 1.41 m) tokens per second at m percent of misses: 6.9 at 100, 31 at 20, 55 at 10. The round trips cost as much as 3 percent of misses, and a lookup on the GPU would save them only in the layers whose 10 experts are all cached. A Metal 4 queue makes a round trip about 35 µs shorter (section 3.5). Both were left to Phase 5, which needed neither: since step 5.1 the GPU has work during the round trips.
4. **Where Metal gives CUDA's bits.** M1's kernels fix the order of each sum lane by lane. The comment in `kernels_ml5_mx.cu` says: lane l of a warp takes the FMA chain over i = l, l + 32, ..., then the warp's xor butterfly with 16, 8, 4, 2, 1. A SIMD-group on this GPU is 32 lanes wide, and `simd_shuffle_xor` compiled, so the same order can be written in Metal. A kernel that uses only IEEE operations (add, multiply, `fma`, division and square root with correct rounding, conversions) can then give the bits of its CUDA twin. The calls that are not required to agree are the library functions: M1's kernel files call `expf` 10 times, `rsqrtf` 7, `exp2f` 3, `tanhf` 2 and `log1pf` once, and the shared ops of the build call `expf` 29 times, `rsqrtf` 6 and `exp2f` 4 (call sites in the source). The Makefile does not use fast math, so the CUDA side is the accurate library. Where a CUDA kernel writes a multiply and an add without the explicit intrinsics, the compiler may have fused them; the SASS of the DGX Spark build says whether it did (`scripts/cmp_build.sh` already reads SASS). Run each such function with the same inputs on a DGX Spark and on the Mac (every one of the 2^32 floats, where the function can be isolated) and compare. *Ends with* one of two results, each written here. The bits agree for every function M1 calls: the port aims at the tokens of `main` on a DGX Spark, and "Same output" is checked directly. They do not: the Mac build has its own output, checked against the official implementation (section 7), and the differing functions are listed here. **So far:** the library functions of the two sides are different functions. CUDA's guide ([Mathematical Functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)) allows `expf`, `tanhf` and `rsqrtf` an error of 2 units in the last place and `log1pf` 1, so they need not give the nearest value, and only a DGX Spark can say which one they give. Metal's specification allows `exp` 4 units and `tanh` 5. The Metal kernels therefore have functions of their own, made of IEEE operations only (`metal/ops/math.h`): their bits do not depend on the Mac, and the CPU gives them too. The IEEE operations do give the nearest value on the measured Mac (`metal/test_math.cpp`: square roots, `rsqrt`, `1 / x` and `x / 448` on all 2^32 floats; `+ - * /` and `fma` on 100 million numbers each). One difference is left in them: this GPU takes numbers below 2^-126 as 0, and CUDA's default keeps them (as GPUs of the family apple11 may: item 6). The same guide says that `nvcc` fuses a multiply and an add unless told otherwise, so the Metal kernels write `fma` where a CUDA kernel relies on that.
5. **The 4-bit decode kernel.** Section 3.6. Things to try: packed arithmetic where it stays exact (the product of an E2M1 and an E4M3 value has at most 6 significant bits, so it is exact in `half`), fewer instructions per value, `simdgroup_matrix` across the positions of a step (`kMaxPos` is 8), more rows per threadgroup, and the GPU counters in Xcode. *Ends with:* a kernel at 70% or more of the read-only kernel (a proposed bar), or the counter data that explain the limit. **Answered** (section 3.6): the product of the routed experts reads at 82%, and since step 5.2 as fast as the read-only kernel. It has fewer shifts for a code, and 4 rows in a SIMD-group that share the reads of the activation.
6. **Versions.** The lowest macOS, Xcode and Metal language version, and the lowest Apple GPU family (this Mac has apple7 and apple8). Does `makeLibrary(source:)` work on a Mac with only the Command Line Tools, which would remove Xcode from the build (open question 4)? *Ends with:* a stated minimum and the test on it. **Answered**, from what the compilers accept and from Apple's tables, but for the test: there was no Mac with an older macOS or another chip.
   - **macOS 15**, for the residency sets (`MTLResidencySet`). The Makefile compiles the host code for it, and a newer call that is not guarded is an error; for macOS 14 the residency sets are one. `doctor` refuses an older macOS.
   - **Version 3.1 of the language** (macOS 14). The kernels use `bfloat`, and built-in values that are not arguments of a function. With version 3.0, 19 of their 21 files do not compile.
   - **The GPU family apple7**, which the M1 has, and so every Apple-silicon Mac. By Apple's [feature set tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf) (of October 23, 2026) the sums and the products of matrices within a SIMD-group need it, and nothing that the kernels use needs a later one. The GPU of a virtual machine may have less, so the engine asks when it starts. It also asks for what the tables do not say: how the threads of a quad-group are numbered (Phase 5 item 2) and how the matrices round (Phase 5 item 3).
   - **The tables name one more difference:** GPUs of the family apple11 (the M6) support float32 numbers below 2^-126, which the measured Mac takes as 0. There a result could have other bits, and `metal/test_math.cpp` would say so.
   - **Xcode 16** is the first with the SDK of macOS 15, by [Apple's list](https://developer.apple.com/support/xcode/). 27.2 was tried. Since Xcode 26 the Metal compiler is a download of its own (`xcodebuild -downloadComponent MetalToolchain`), and the Command Line Tools do not have it. `doctor` says what to install.
   - **Without Xcode.** `makeLibrary(source:)` needs neither Xcode nor the Command Line Tools (section 3.3). With kernels compiled that way the tests of the kernels and of the engine passed, so their bits are the same, and the rest of the library builds with the Command Line Tools alone. The port could do without Xcode; whether it should is question 4 of section 9.
7. **The GPU time limit.** How long a command buffer can run before macOS stops it, since the display shares the GPU. It sets how prefill is cut up. *Ends with:* the longest safe duration, measured, and the rule for cutting. **Answered** (section 3.8): the length of a command buffer did not matter, up to the longest one tried, 0.5 s. What counts is how long one threadgroup runs: at 10 ms or less none of 88 command buffers was stopped, and of 15 with 400 threadgroups of 30 or 100 ms 3 were. The rule: a threadgroup runs for at most 3 ms, which also keeps the display's wait short. So a kernel whose threads take the positions of a prefill one after the other, as those of the Gated DeltaProduct do, gets no more positions in a launch than fit in that time. The prefill already works in pieces of 256 positions (`STBL_PF_SUB`); they fit: the longest launch of those kernels, the recurrence of 256 positions, takes 0.72 ms in all (step 3.1d, on macOS 27.3.1). The vision tower's attention takes at most 4,096 keys in a launch for the same reason (step 4.3).
8. **Threadgroup memory.** List the dynamic shared memory that the kernels on M1's path request (the `cudaFuncSetAttribute` sites in `ops/prefill_xsum.cu`, `ops/expert_cols.cu`, `kernels_ml5.cu`, `kernels_ml5_pf.cu`, `kernels_vision.cu` and others) against 32 KiB. *Ends with:* the kernels that need another layout. **Answered:** six of the kernels that a run of M1 launches use more than 32 KiB. The numbers for CUDA are read from the source, with the static arrays; those for Metal are the ones that the built pipelines report.

   | Kernel | What it keeps there | Bytes | On Metal |
   |---|---|---|---|
   | `k_gemv_wv`: the BF16 product of 2 to 8 columns, from 4096 rows on | Weights | 36,864 | None (step 3.1c) |
   | `k_xpf`: the experts' products in a prefill | Activations | 36,928 | None (step 3.1g) |
   | `k_attn_mh`: the attention in a prefill, 4 heads at a time | Probabilities, queries, the numbers of the selected rows | 45,184 | The decode's kernels: 24,576 bytes for 32 keys and 16 heads (step 5.2) |
   | `k_idx_score_t`: the indexer's scores in a prefill | Keys and queries | 67,584 | The sums of 8 keys and 8 positions: 1,024 bytes (step 5.2) |
   | `mv_attn`: the attention of the image tower | Keys and values, two tiles of each | 69,632 | 16 values at a time of 64 queries and 32 keys, and their scores: 16,384 bytes |
   | `mv_gemm`: the products of the image tower | Weights and activations, three stages of 32 values | 92,160 | One stage of 16 values: 8,192 bytes |

   No result depends on this memory. It holds copies of the inputs, so that each is read once or ahead of time, and in `k_attn_mh` the probabilities of 4 heads instead of one. A kernel with less of it can therefore give the same bits, and those for text do. The two of the image tower add in an order of their own, but not for want of memory: the order of CUDA's tensor cores is not known (step 4.3). The sites in `ops/prefill_xsum.cu` and `ops/expert_cols.cu` are not on M1's path, because its routed experts have kernels of their own.
9. **The reference data and the speed protocol.** (a) The official implementation of M1 runs on a machine that can hold the model. Someone with a DGX Spark runs it twice for each prompt (the official and the official again, as Section 5.6 asks) and, with the same prompts, `main`. (b) A macOS cold-start protocol for the speed check needs an issue (CONTRIBUTING, "Same measurement"). *Ends with:* the reference files, and the issue. **The protocol of (b) is written** (step 0.9b), as a proposal: the issue is not posted yet, and the maintainers have not answered.

   The cold start is the one of a DGX Spark and needs no root. `scripts/bench_suite.py` gives each sample a process of its own, whose expert cache starts empty, and the engine reads the experts past the page cache. Pages of the checkpoint that another program left there would answer such reads from memory, but each load drops them (section 3.4), so `purge` is not needed. The script, the 13 samples, their lengths, what is timed and the average stay as they are. (The commands in the draft of the issue ran on this Mac with a small checkpoint.) What a Mac adds, as measured on the M2 Max with macOS 27.3.1 and random weights:
   - **One sample first, whose numbers are thrown away,** after a build and after an update of macOS. macOS compiles a kernel for the GPU when it is first used, and keeps the result. With the small checkpoint of step 3.4 the first run after a build took 784 ms for a prefill and 384 ms for 20 rounds of the decode; the next runs took 193 to 196 and 165 to 168.
   - **A pause before each sample: at least a minute, and at least as long as the sample before it took.** A GPU that has just worked is slower, for two reasons (section 3.4). It keeps its highest clock only for the first 7 seconds or so of a decode; after a pause of a minute each 2 seconds of a decode took as long as after a long rest, within 3%. And the Mac gets hot: before 3 minutes without a pause were over, a pass took up to a third longer.
   - **The first sample once more at the end.** It tests whether the pauses were long enough, which is not measured yet. If it is more than 5% slower than the first time, the Mac had become slower, and the run is repeated with longer pauses. Within a sample nothing changes: the two long ones decode up to 8192 tokens without a pause, and if the Mac gets slower meanwhile, that is its speed.
   - **The power adapter, Low Power Mode off, and `caffeinate -i`.** Without it this Mac fell asleep in the middle of a run of the tests, because nobody typed.
   - **No other programs.** The expert cache gets the memory that is free when the model loads. And the decode shares the GPU and the CPU with them: a pass took 10% longer while other programs had 18% of the GPU, and 13 to 17% longer beside 4 to 8 CPU threads that spin.
   - **Next to every number:** the chip with its GPU cores, the memory, the SSD's size, the adapter's watts, the version of macOS, both speeds of the first sample, and the line of the load that says how much of the experts the cache holds and what D is.
10. **Memory limits.** (a) What happens when a process's Metal allocations pass `recommendedMaxWorkingSetSize`: an error, a slowdown, or paging? A test past 24.96 GiB needs a Mac with more memory (the one of section 3 must stay below it, as item 1 says). (b) Does `MTLDevice.currentAllocatedSize` follow what the shim allocates, so that the shim can hold the budget? (c) Which counters of macOS (the free, inactive, speculative and purgeable page counts of `vm_statistics64`, the compressor, `memory_pressure`) say how much can be taken without swapping, after a load that has read the shards? (d) M1's fixed part: the resident weights, the stage buffers, and the KV and state buffers at `--ctx`. (e) Do `--cache-max-gib`, `--reserve`, `--headroom` and `--ctx` change only the speed? *Ends with:* the formula of the budget and its default for `run` and `serve`, the least memory that M1 runs in, and the test that holds them. **So far:** (b) It follows the allocations exactly. (c) The free, the file-backed and the purgeable pages can be had without swapping: with 13.45 GiB of them, a program that took memory step by step made macOS compress other programs' pages once the free ones were used up; at 10 GiB the system's memory pressure went from normal to warning; nothing was swapped out, and the pressure was normal again 5 seconds after the program ended. (d) With `--ctx` 8192, 32768, 131072 and 262144 a model of M1's size takes 7.0, 7.2, 8.4 and 9.9 GiB besides its expert cache (step 5.4), and the draft head takes 1.1 more (step 4.2). The cache needs at least 161 experts, 0.5 GiB, and `run` leaves 4.1 free: so M1 loads from about 12 GiB of available memory on (arithmetic). (e) Yes: they set the size of the cache and the longest sequence, and neither changes a bit of the output (`metal/test_model.py`). (a) is open. What `run` and `serve` should leave free is question 8 of section 9, and Phase 5 item 4 has the measurements.
11. **The kernel list and the test vectors.** Which entry points does a run of M1 launch, and what do the CUDA kernels read and write? Phase 3 item 1 needs the first, and Phase 3 item 2 the second. One run of M1 on a DGX Spark, with the settings of Phase 3 item 4, records each launch of an entry point of `kernels.h`: its name, its shape and its inputs and outputs. *Ends with:* the list of entry points (the shared ones and M1's), each with the shapes it is called with, and the recorded inputs and outputs as the vectors that the kernel tests read. The recording tool is a probe and stays out of the repository.

### Phase 1: the host side on a Mac, without a GPU (M)

All seven are done; what each one is, and how it was checked:

1. **The build.** `make -C stbl` on a Mac builds `libstbl-metal.dylib` and `libstbl.metallib`, with the objects in `stbl/build/metal`. The host side is every unit of the CUDA library without device code, compiled as C++ against `metal/shim`. An entry point without a Metal version (126 after step 5.5, and 162 since Qwen4-35B-A3B is registered too: step 1 of [its plan](qwen4-metal.md)) is a function that throws an error with its name (`metal/gen_stubs.sh`), and any other undefined symbol fails the link. `metal/test_library.py` checks that the library loads with every symbol bound, defines the 69 functions of `stbl.h`, and refuses a model it does not run with an error that names the ones it runs. The CUDA build gets what it got before the port: `metal/test_cuda_build.py` compares with `main`, or with a commit that it is given, the commands that `make` runs on Linux (`make -n` for a Linux system) and the text of the 388 files that they read. Since the commit before the port (9e94708) 367 of these have not changed, 19 are the same without their `__APPLE__` blocks, and in the other two a comment or an empty line differs. None of them uses the number of a line, which the blocks move. The test needs no CUDA toolchain.
2. **`doctor`.** On a Mac it checks the macOS version and the chip, the GPU (its family, Metal's working set and its largest buffer), the memory, the page size, the Metal toolchain, that the library starts the GPU with its kernels, the Python packages, the read speed and, given a model, its files and that one opens with `F_NOCACHE`. The statuses are those of `docs/doctor.md`, which has a macOS section. `run` and `serve` have the library start before they download a model, for it also loads where its kernels are missing or the GPU cannot run them (`metal/test_canary.py`).
3. **The reader** of section 5.3. `metal/test_reader.cpp` compares every byte of random pieces, of 1 byte to 2 MiB, with the files: requests, prefetches and background reads together, promotion, cancelled and abandoned jobs, short reads, errors, more completions than the ring holds. It also checks that the reads leave the page cache alone. On the 48 GiB file of section 3.4 the engine's reader gets 6.12 to 6.15 GiB/s with 4 to 32 reads in flight (`test_reader speed FILE`), the rate of plain `pread`.
4. **The memory sizing** of section 5.4, checked by `metal/test_memory.cpp`: the counters against `vm_stat`, and each of the limits. The small model of step 3.4 loads with it, with several limits, and is refused when they leave no room.
5. **The POSIX gaps.** `posix_fadvise` with `POSIX_FADV_DONTNEED` drops a file's pages (`msync` with `MS_INVALIDATE` on a mapping of them; `metal/test_memory.cpp`), `O_DIRECT` and `MAP_POPULATE` are 0, `cpu_set_t` and `statx` do nothing (`metal/shim/darwin_compat.h`), and `serve.py` and `scripts/bench_suite.py` read macOS's counters.
6. **The device code in host files.** `core/leaf.cu`, `core/sample.cu` and `models/mistral_large5/prefill.cu` leave it out on macOS behind guards, so a file keeps its host code in one place, which a twin file would copy. `p7c.cu` does so since step 3.4, for every load asks its switches. The entry points in question throw until their Metal kernels exist (Phase 3 and Phase 4); those of `core/sample.cu` do since step 4.1, and those of `core/leaf.cu` since step 4.2.
7. **The pixels** of `test_mistral_images.py`: understood and fixed. All 65 images equal the official BF16 values bit for bit. The cause was not ARM against x86-64, for the reference comes from a DGX Spark, which is ARM. The Linux wheel of OpenCV is built by GCC 14.2.1, which by default fuses a product into the addition that uses it (`-ffp-contract=fast`); Apple's clang does that only within one expression, so not across the NEON intrinsics of OpenCV's loops. `metal/img_area.cpp` computes the two paths of `INTER_AREA` that round, a fractional downscale and the bilinear one, with each fused operation written out as the machine code of the Linux wheel has it, and `vision_pre.py` calls it on macOS. OpenCV still computes whole factors, whose sums are exact.

The tests that are programs (`metal/test_*.cpp`) are built and run by `python3 stbl/metal/test_programs.py`.

*Exit:* `stblarge doctor` on a Mac gives a verdict. `stblarge list` works. The CPU-only tests of CONTRIBUTING pass (all 21, on macOS 26.6.2 with Python 3.14.6). The reader test passes. Open: the Linux build compared with `main`'s by `scripts/cmp_build.sh`. Its input is the same (item 1), so no difference is expected.

### Phase 2: the CUDA runtime on Metal (M)

1. The core of the shim, all as section 5.3 says, in two parts that do not wait for each other. (a) Memory: allocation, the table between CPU pointers and GPU addresses, pinned host memory, `cudaMemcpy` and `cudaMemset`. It follows the pointer model that Phase 0 item 1 ends with. **Done:** `metal/mem_runtime.mm`, with `cuMemAlloc` and `cuMemFree`; a copy or a fill whose device side is not in one allocation is refused with an error. (b) Streams, events, errors (with the names that `CK()` prints) and the device queries the engine makes. It follows the event rule that Phase 0 item 2 ends with. **Done:** `metal/stream.mm` and `metal/cuda_shim.cpp`. `metal/test_streams.cpp` runs random programs of launches, copies, fills, records and synchronizations, on one stream and on six at once, each beside the same program on the CPU; 6,000 launches that each read the last one's output; two streams that take turns behind each other's events; the times of events; the refusals; and a process that ends in the middle of its work, which Metal stopped with an error until step 3.4. Of 12 faults put into the code on purpose it finds 11; the twelfth takes out a wait that no test here could show to be needed. A failure of the GPU cannot be had at will, so the test asks the shim for one; the first real one (section 3.8) was reported as intended, with the kernel's name.
2. The launch helper: it finds the pipeline, translates pointers, sets arguments and dispatches. It needs the library of item 4. **Done:** `metal/launch.h` and `metal/launch.cpp`. A launch that does not fit its kernel or the GPU throws an error with the kernel's name, its shape and the reason: another type of argument, a pointer to memory that no kernel reaches, too many threads in a threadgroup, too much threadgroup memory. A launch of two arguments takes 0.1 µs of the CPU. `metal/test_launch.cpp` checks all of it, and finds each of 13 faults put into the code on purpose. One that it found before was no planned one: for an array of pointers, Metal's reflection gives a stride of 0.
3. **Done.** What the Mac tests are written with, `metal/harness.py`. `stbl/test_kernels.py` uses CUDA tensors from torch; the Mac tests use numpy and `ctypes`. The library needs no new C entry points for them, because the shim's `cuda*` functions have C linkage. A test calls the entry points of `kernels.h` with the argument types that the headers declare, sees the GPU's memory as an array, and has the conversions of BF16, E4M3, E8M0 and E2M1. `metal/test_shim.py` tests these, and the shim's functions that the three programs above do not call.
4. **Done.** The Metal library: the offline build of the `.metal` files, the library read when the engine loads, and the canary kernel of section 7. The flags are `-fno-fast-math -ffp-contract=off`: the first alone still fuses a multiply and an add of one statement (Metal Shading Language Specification, section 1.6.3). `metal/test_canary.py` builds the canary with the Makefile's flags and without them, and the engine refuses a library whose canary fails. Since step 5.2 a second kernel looks at the threads of a quad-group (section 3.3), and a GPU that numbers them in another way is refused too.
5. **Done.** The budget of section 5.4: the shim counts the bytes it holds, and an allocation that would pass the budget fails with a message that names the options to change. `stbl/test_metal_budget.py` allocates past a small budget.

*Exit:* a test of every shim function against the CPU (`metal/test_shim.py` checks that each of the 52 is called by a test). A test with two streams and events that orders work across them (`metal/test_streams.cpp`). The pointer-table kernel (`metal/test_launch.cpp`: 5,000 buffers). Every error path prints the name of what failed. The canary kernel gives the result of unfused IEEE operations with the build flags, and another result without them (`metal/test_canary.py`). All of these pass on the measured Mac.

### Phase 3: NemoChonk decode and prefill, correct (L)

1. The kernels in the order a forward pass meets them: the wide residual's reads and writes (three BF16 streams), MXFP8 activation quantization, the clamped squared ReLU, Gated DeltaProduct (convolution, records, recurrence, gated norm), the sparse MQA with its fp8 cache and the DSA indexer, the routers, the routed experts' MXFP4 products, the RMSNorm modules, and the output head (`stbl_step` returns its argmax). That is the 33 entry points of M1's header and the shared ones that Phase 0 item 11 lists. The two tensor-core forms of M1's prefill (`stbl_ml5_xtc_limbs` and `stbl_ml5_xtc`) came with Phase 5 item 3; until then `STBL_ML5_PF_XTC=0` ran `stbl_ml5_xpf` instead, with the same outputs bit for bit (`prefill.cu` says so). The sampler (`core/sample.cu`) comes with Phase 4, and the draft head's leaf (`core/leaf.cu`) with the draft head. **So far:** what the kernels share, `metal/ops/common.h` with the helpers of `ops/common.cuh` and `metal/ops/math.h` with `expf`, `tanhf` and `log1pf`, which are off by at most 1, 1.34 and 1 units in the last place. `metal/test_math.cpp` tries the conversions and these functions on all 2^32 floats, in half a minute. Of M1's entry points, the 10 of step 3.1b: the residual, the norms, MXFP8, the activation function, and the packing of the trunk weights. `metal/test_mistral_kernels.py` compares them with the same arithmetic in numpy, bit for bit, also where a result comes beside the middle of two BF16 values and so shows the last bit of what is before the rounding. It finds each of 22 faults put into them on purpose. Of step 3.1c, 8 entry points: the product of a matrix and 1 to 8 columns, one template for BF16 and MXFP8 weights (`metal/ops/gemv.h`), the embedding, and the router's scores. Their tests (the shared ones are in `metal/test_ops.py`) also use rows that take away what they added before: only the rounding errors are left, and they show the order of the additions and each `fma`. The tests find each of 16 faults put in on purpose. Of step 3.1d, 5 entry points: the Gated DeltaProduct's convolution, records, recurrence (one template for decode and for prefill) and gated norm, with 22 faults of which the tests find each. One block of the model spends 54 µs in them for one position. Of step 3.1e, 5 entry points: the sparse attention's fp8 cache, its indexer's keys, scores and selection, and the attention itself, with 28 faults of which the tests find each. One attention block spent 0.21 ms in them for one position after 5,000 others, and 0.32 ms after 32,700, half of it in the selection (step 5.2 made both faster). Of step 3.1f, 2 entry points: the routed experts' products and their weighted sum, with 21 faults of which the tests find each. The products of 10 experts, launched 8 and 2 at a time as the engine does, take 0.14 ms, so 3.9 ms for the 28 layers of a token. Of step 3.1g, the 7 entry points of M1's prefill and 3 shared ones that it calls, with 35 faults of which the tests find each. The dense products are those of the decode: the template of step 3.1c now takes any number of columns, up to 4 or 5 in a threadgroup. On 256 columns it makes 1.05 to 1.22 × 10^12 `fma` a second, in BF16 and in MXFP8, and the experts' products make 1.02 and 1.11 × 10^12. The attention and the indexer's scores of a prefill are the decode's kernels too. By these times the kernels of a prefill take about 5 ms for a position (arithmetic; Phase 5 item 3 says what prefills took).
2. Each kernel comes with a test against a CPU reference in double, and against reference vectors that the CUDA kernel produced on a DGX Spark. The conversions (E4M3, E8M0, BF16) are tested over all of their codes, and over all 2^32 floats for encoding. **So far:** the CPU's side, in `metal/harness.py`: the kernels' arithmetic in numpy, with each rounding and each order of additions (an `fma` that rounds once, the sums of a warp), so that a kernel is compared bit for bit, and a sum in double beside it. `metal/test_shim.py` checks this arithmetic against exact fractions. The reference vectors wait for Phase 0 item 11.
3. The layer-wise prefill is the exact path: `prefill.cu` says each output is bit for bit what the decode path computes for that position. Metal's version keeps that property for its own decode path. **Done** (step 3.3). The engine's code runs as it is, but for three things. (a) A pass takes as many positions as have their buffers in the quarter of the expert cache that they may borrow (`pf_fit` in `core/prefill.cu`). With CUDA a longer pass is an error, and on a Mac the cache can be small. (b) The experts' products go out in groups of 2,048 pairs of a position and an expert, instead of 8,192. The buffers are 0.3 GiB smaller by that, so a small cache has room for longer passes, and fewer passes read fewer experts: 4,096 positions took 3.1 to 3.5 s instead of 5.4 to 5.9 with a cache of 1.9 GiB for 1,536 experts. With every expert in the cache no difference was seen. (c) A command buffer holds at most 64 launches (section 5.3). The longest one of a pass of 16,384 positions ran for 0.17 s, and beside prefills a second process waited for the GPU at most 6.3 ms. `metal/test_model.py` compares prefills of 16 to 500 positions, and the 8 positions after each, with the decode path, bit for bit: also in shorter passes and pieces, after a rollback, and with a small cache. It finds each of 15 faults put into the host's part. Passes of up to 16,384 positions, with the official `dsa.topk`, were compared by hand, with the same result.
4. Everything runs with `STBL_GRAPH=0`, `STBL_PDL=0`, `STBL_CALIB=0` (the calibration is Phase 5 item 4) and, until step 5.3, `STBL_ML5_PF_XTC=0` (item 1), without the draft head (`STBL_DSPARK=0`) and without images. The shim sets the first unless it is set, and did so with the third until step 5.4; the second changes nothing here. **Done** for the decode (step 3.4), with a small checkpoint: the layers of M1 in their official shapes with random weights, 5 blocks and 96 experts (`metal/small_model.py`; 1.9 GB since step 4.3, with a draft head and two layers of the vision tower). `metal/test_model.py` compares the streams after every block, and the logits, with the reference in PyTorch (`ref/run_ref_nemochonk.py`) on the CPU. The reference gets the engine's streams as the input of each block, so that one block's roundings do not grow in the next. The streams of a position are at most 1.2% off (two positions apart, where the attention had to choose between equal scores), which is as far as the reference is from itself when its library functions are wrong in the last place, and the largest logit is the same token's at each of the 48 positions; so it was at each of 2,300 positions with the official `dsa.topk` of 2,048. (With the weights of step 4.2 the streams are at most 2.3% off, and the reference is 2.2% from itself when it adds in the opposite order.) The test also compares the engine with itself, bit for bit: 1 to 8 positions at once, rollbacks, a new start, and other sizes of the expert cache and of `--ctx`. `metal/test_weights.cpp` compares the weights with the files, the experts also after a decode that kept replacing them. Of 19 faults put into the host code and the shim these two tests find 18; the last one changes less than a step of BF16, and is left to the tests of the kernels. M1's own weights have not been loaded.

*Exit:* M1 generates on the Mac. The Mac's logits are compared as section 7 says. Prefill, verification and decode give the same bits on the Mac, whatever the batch of positions. **The last of these holds** (step E3a), with the small checkpoint: `metal/test_model.py` runs random programs of prefills, single positions, up to 8 positions at once and rollbacks, each on an engine with another cache, other passes and other pieces. In 72 programs of 600 positions every logit had the bits that one position after the other gives.

### Phase 4: `run` and `serve` on a Mac (M)

1. Sessions and sampling in `run` and `serve`. The 4 kernels of `core/sample.cu`, the GPU part of `serve.py`'s Sampler, get their Metal versions here. **Done** (step 4.1), with the small checkpoint of step 3.4, which now has a small tokenizer too. The kernels (`metal/ops/sample.metal`) find the tokens that a pick can choose, and `serve.py` picks among them. They use `logf` and `log1pf`, which are off by at most 0.91 units in the last place on all floats of their domains. `metal/test_ops.py` compares the candidates, their logits and their noise with numpy, bit for bit, for up to 262,144 tokens, and `metal/test_sample.cpp` tries the kernels on logits at the ends of the bounds that a screened output head gives. Of 36 faults put into them the tests find 33; the other 3 take away spare margins and change no result. On a Mac `serve` samples this way for every model, also without the head's screen: a pick from 262,144 logits takes the CPU 1.2 to 4.3 ms, and this 0.3 to 0.4. `metal/test_model.py` saves the state after single positions, after a rollback and after a prefill, and loads it again, also into an engine with another cache and another `--ctx`: the bits that follow are the same. It also runs `stblarge run` and `stblarge serve` as programs. Their answers have the tokens that the engine's logits give one position after the other: greedy and sampled, in three conversations by turns, in chats that go on, streamed, and after a restart. The chat in a terminal was tried by hand, and 400 requests left `serve` with the memory that it had after 100.
2. The draft head (`mtp.cu`), with the 3 kernels of `core/leaf.cu`. **Done** (step 4.2), and on by default, as on CUDA; `STBL_DSPARK=0` turns it off. Its layer runs on the trunk's kernels. New are the argmaxes, the leaf, and two smaller copies of the output head: MXFP6 for the passes and MXFP4 for the drafts, each with a screen that finds the tokens whose exact logits are needed. The copies have CUDA's codes, and the exact logits have the bits of the BF16 head. The screens' bounds are in float32 with a margin, for Metal has neither `double` nor directed rounding. `STBL_HEAD_MX6=0` and `1`, which use an FP8 copy of the head, are not ported and end the load with an error. `metal/test_ops.py` compares the kernels with numpy, and finds 65 of 66 faults put into them; the last one changes no result. The small checkpoint now has a draft head, and `metal/test_model.py` compares every row of the draft layer with the reference: 79 of 107 have the same bits, and 104 are at most 3% off. In the other three, 13% off, a rounding tips a choice, and there the reference leaves itself as well when it adds in the opposite order. Under each of eight settings, text with drafts has the tokens and the logits that one position after the other gives. The draft head's state at a position is the same, byte for byte, after single positions, passes with rows taken back, prefills and a load. The default follows a measurement with M1's 72 sublayers, random weights and every expert in the cache: 29.6 tokens per second without the draft head, and 35.9 with it, if as many drafts are right as `mtp.cu` documents for M1 (54.6%). The gain needs the engine's rule, which leaves out the drafts that are not worth their place in a pass: three drafts in every pass gave 27.6. (These numbers are from step 4.2; steps 5.2 and 5.1 made all of it faster, see Phase 5 item 1.) The draft head takes 1.1 GiB, the room of about 340 experts. What it gains on real text, and when experts are missed, needs M1's own weights.
3. Images: the vision tower's kernels (`kernels_vision.cu`, 6 kernels) and its host code (`vision_tower.cpp`, `vision_pre.py`); `docs/images.md` gets a macOS note. **Done** (step 4.3), with the small checkpoint, which now has two layers of the tower in their official widths. The kernels take CUDA's steps and round to BF16 where CUDA's do. Only the sums in the products and in the attention have an order of their own, because the one of CUDA's tensor cores is not known: a chain of fused operations over k = 0, 1, 2, …. On the measured Mac the SIMD-group matrices compute this chain, which Metal does not promise (section 3.3). A GPU that rounds otherwise would give other bits, and `metal/test_math.cpp` and `metal/test_vision_kernels.py` would fail on it. The second one compares the kernels with numpy, bit for bit. `metal/test_model.py` compares every stage of three images with a reference in PyTorch. After a layer the rows are at most 0.5% off, as far as the reference is from itself when its sums are off by one part in 2^24; after the other stages they are at most 0.09% off. Without the roundings to BF16 the reference is within 2.5e-7 of the Pixtral model of `transformers`. Of 64 faults put into the kernels and the host code the tests find 62; the other 2 change no result. In a sequence, images whose features are the embeddings of a text's tokens give the text's logits, bit for bit, whether they come in steps, in passes, after rollbacks, or in prefills that end within an image. The same holds for the state of the draft head. `run` and `serve` answer to pictures with the tokens that these bits give, in conversations by turns too. The full tower was timed with random weights: it opens in 0.8 s, and it encodes a picture of 900 × 560 pixels in 1.7 s and the largest, 1540 × 1540, in 14 s. More than half of the 14 s goes to the attention, which grows with the square of the number of patches. The official tower's outputs (`ref/run_ref_nemochonk_vision.py`) have not been compared; they need M1's weights and a machine with CUDA.
4. The macOS install steps are written for the README by the maintainers, and every command in them is run as written.

*Exit:* from a fresh clone, the README's steps and one `stblarge run` and one `stblarge serve` work on a Mac, and the copies a run needs are made by `run` and `serve` the first time.

### Phase 5: speed (L)

1. The round trips, with which the first port lived (Phase 0 item 3). **Done** (step 5.1, after step 5.2; measured on macOS 27.3.1). Each MoE layer still makes one, but the GPU now has work in that time.
   - **Where the time went.** On small models that differ in one kind of block an MoE took 0.45 ms for one position, of which the round trip was 0.15. In a pass through M1's 72 sublayers, with every expert in the cache, the GPU was busy for 85% of the time. Nearly all of the rest were the waits for the routers' scores: the engine had already launched the layer's shared expert behind them, but those launches began only at the next record.
   - **A wait commits.** When the host waits for an event, what was launched behind it begins (`cudaEventSynchronize` in `metal/stream.mm`), as it does with CUDA. A pass of one position went from 31.0 to 28.5 ms by that.
   - **The routers come first.** A layer's router and the input of its experts read the residual streams as they are before the layer's mixer, an attention or a Gated DeltaProduct. So on a Mac they are launched before it (`models/mistral_large5/recipe.cu`), and the GPU has the mixer and the shared expert to work on while the host waits, chooses the experts and begins to read the missing ones. No value changes by that. A pass of 1, 2, 4 or 8 positions now takes 27.5, 31.7, 39.1 or 56.6 ms instead of 31.0, 35.5, 43.1 or 61.5. On a checkpoint of M1's size, with 15% of the experts in the cache, a token takes 85 to 89 ms instead of 90 to 94.
   - **The draft head** (`mtp.cu`) launches its router before its attention too, and waits for the GPU less often: the embedding of a drafted token now goes out together with the layer that reads it. The rows that a pass has confirmed only go into the draft layer's caches, as in a prefill, for nobody reads the rest of what the layer computed for them. This takes 0.3 ms instead of 1.2, and with 15% of the experts in the cache instead of 5.2 to 5.6, for it reads no experts any more. With drafts as the engine's rule makes them, 54.6% of them right, a text runs at 54.0 tokens per second instead of 46.3; without the draft head it runs at 36.4 (random weights, every expert in the cache).
   - **What is not needed.** The GPU is now busy for 97% of a pass, and what is left lies between two passes. So the lookup of the expert cache on the GPU has nothing left to save. A Metal 4 queue was tried in the engine: a pass took 31.0 ms with either queue, and 28.4 against 28.5 once a wait commits. The port does without it.
   - **The checks.** Every output has the bits it had (`metal/test_model.py`). `metal/test_streams.cpp` checks that launches behind a record begin when the host waits for its event, also if the event is recorded on two streams by turns or is over before the wait, and that other threads may wait while launches are made. The tests find each of 26 faults put in on purpose. What only costs time, such as the order of the router and the mixer, they do not look at.
2. The decode kernels at the bar of Phase 0 item 5. **Done** (step 5.2, measured on macOS 27.3.1): the products, and after them the attention and the choice of its keys.
   - **One column** of a large matrix is multiplied as fast as the GPU reads the matrix. The BF16 product of an 18528 × 3072 matrix reads 344 GiB/s and the MXFP8 one of a 12288 × 3072 matrix 330, against 344 for a kernel that only reads (section 3.1). The routed experts' product is as fast as its read-only kernel (section 3.6). Two things did most of it: a row has 8 threads that take 4 lanes each, and the loads of 4 or 8 blocks of 32 values go out together. A small matrix spends its time waiting for its loads: 512 × 3072 in BF16 took 19 µs, 156 GiB/s.
   - **Several columns** matter with the draft head, whose passes have up to 4 positions by default. There it was not the matrix that took the time but the loads of the columns: a GPU core gets at most 64 bytes a cycle from its cache, for all its threads together ([metal-benchmarks](https://github.com/philipturner/metal-benchmarks)). Now the 4 threads of a quad-group, which make the same lanes of 4 rows, load a quarter of a column's values each and give them to the others (`metal/ops/gemv.h`). 4 and 8 columns of the two matrices take 1.02 and 1.16 times as long as one in BF16 (1.04 and 1.43 before), and 1.25 and 2.25 times in MXFP8 (1.55 and 2.7). The MXFP6 copy of M1's output head takes 1.7 ms for one column, 2.6 for 4 and 5.1 for 8 (4.0 and 7.9 before), and the BF16 head 4.4 to 4.9: the copy is faster for up to 6 columns.
   - **Kernels that work on a row** of 3072 values, such as the read of the residual streams and the norms, took 7 to 10 µs and now take 4 to 5: here too the loads go out together (`metal/ops/row.h`).
   - **The attention.** Each of the 16 heads read all the keys, and a position with 2,048 keys took 0.135 ms. Now a SIMD-group makes the logits of 32 keys for all heads at once, on the GPU's matrices, with the argument of item 3: the sums of 8 of the 32 lanes, which are then added in the decode's order. The weighted sum of the values is a chain over the keys in their order, and that is a product of matrices as it is. The three launches hand on the logits and the probabilities (`metal/stream.mm`, `mtl_scratch`). A position takes 0.044 ms, 4 take 0.076 instead of 0.27 and 32 take 0.34 instead of 1.6. With few keys, up to about 175 for one position, the kernel before is faster and stays; it also serves a GPU that rounds in another way.
   - **The choice of its keys.** The top k ran in one GPU core, which read all the scores 10 times. Now the blocks take 4,096 keys each. In three rounds they count into histograms which 11, 11 and 10 bits the 2,048th largest score has, and then each writes its keys behind those of the blocks before it. The scores of several positions are made on the matrices too. For one position the scores and the choice from 32,700 keys take 0.06 ms instead of 0.16, for 4 0.07 instead of 0.21; from 262,000 keys one takes 0.41 instead of 1.15, and there the time is that of reading the keys. Nothing is launched for the choice until a position has more than 2,048 keys.
   - **A pass.** With M1's 72 sublayers, random weights and every expert in the cache, a pass of 1, 2, 4 or 8 positions takes 31.3, 35.7, 43.2 or 61.2 ms at the start of a text, where the kernels before this step took 32.9, 39.4, 50.2 and 71.5. After 2,300 positions it takes 32.1, 36.4, 44.1 or 62.9 ms instead of 34.5, 41.3, 52.0 and 74.7. (By turns, with pauses in which the GPU's clock recovers.) Most of that comes from the products; the attention and the choice of its keys save 1.2 to 2.3 ms of a pass after 2,300 positions, and nearly nothing at the start. The routed experts' products are 3.0 ms of a pass of 1 position and 9.6 of one of 4.
   - **The checks.** Every output has the bits it had. Of 99 faults put in on purpose the tests find 97; the other two change no result. In the engine both ways of the attention are compared too, with the release's 2,048 keys (`metal/test_model.py`, `long`).
3. A prefill on `simdgroup_matrix`. The CUDA tensor-core prefill adds each aligned block of 32 products exactly as integers (`kernels_ml5_xtc.cu`, `ops/prefill_xsum.cu`). The Metal version needs its own argument for its accumulation, tested with inputs built to break it, and not assumed. **Done** (step 5.3), for the products of the routed experts and for those of the dense matrices, and no sum is one of integers. The argument has two parts. On the measured Mac a product of SIMD-group matrices is the chain of fused operations that a lane makes (section 3.3). But Metal does not say which lane has which element of a matrix, so a SIMD-group cannot hold the 32 lanes' sums for one output. Here it makes the sums of one lane, for a tile of up to 32 columns and 32 rows at once, and then the 32 lanes' sums are added in the order in which the decode adds them (`metal/ops/matrix.h`). So each output has the decode's bits. Metal does not promise the first part. The engine therefore asks the GPU before the first such product: `metal/ops/matrix.metal` compares 98,304 elements with the chain. If any differs, the engine says so on stderr and makes the prefill with the kernels of step 3.1g. These also take the products of few columns: since step 5.2, which made them faster, fewer than 64 columns of a BF16 matrix and 48 of an MXFP8 one, and of an expert's columns the last 1 to 4 of 16, or 1 to 6 for its second matrix. With `STBL_ML5_PF_XTC=0` they take all products. The inputs built to break the argument have lanes, paired at random, that cancel each other: only the rounding errors are left, and they show the order of the additions. Of 70 faults put into this step on purpose the tests find 69; the last one takes out a barrier whose lack does not show on this GPU. `metal/test_model.py` also runs the prefill's tests without the matrix functions, and with the engine's own comparison of the two kernels for the experts (`STBL_ML5_PF_XTC=2`). On 256 columns the products of the larger dense matrices run at 4.5 to 4.8 TFLOPS (an `fma` counts as two), 1.8 to 2.0 times as fast as before; those of experts with 32 columns each run at 4.0 to 4.2, 1.7 to 2.0 times as fast. (The vision tower's products, step 4.3, reach 6.7 to 7.0: they add all terms in one chain.) The attention and the choice of its keys are the decode's, which step 5.2 made faster: with every expert in the cache a prefill of 512, 2,048 or 4,096 positions behind 2,048 others takes 3.4, 3.1 or 3.0 ms a position at the GPU's full clock, instead of 3.6, 3.3 or 3.3. What a position of a prefill takes, measured on the small models of item 1 in passes of 2,048 positions, with every expert in the cache: 0.033 ms in a Gated DeltaProduct, 0.037 in an attention, 0.032 in a dense FFN and 0.051 in an MoE, and at most 0.006 more in an MoE with 512 experts, as M1 has. By that M1's 72 sublayers would take 2.9 ms a position, and 6.6 with the kernels of step 3.1g, measured on the same day (arithmetic). A prompt that needs all 14,336 experts reads 44.6 GiB, 7.3 s at 6.1 GiB/s: as long as the GPU now works on about 2,500 positions.
4. The calibration (`core/calib.cu`), the cache sizing against swap and memory pressure, the prefetch depth, and the overlap of reads with compute (section 3.4: the GPU lost about 4% while 16 readers ran). **Done** (step 5.4), except that only M1's own weights can show which prefetch depth is best. The times below were measured on macOS 27.3.1 with a checkpoint of M1's size (72 sublayers, 512 experts in each of 28 layers, `--ctx` 32768) and random weights: the experts that a token takes are not those of real text.
   - **The calibration** runs as on Linux: the first load measures the drive and the GPU in 1 second and writes `calib.json`. The drive's name and its counts of bytes, by which the engine notices that another program used it meanwhile, come from the I/O Registry (`metal/proc.cpp`). The measured Mac reads whole experts at random places at 6.6 GB/s, and the engine derives a prefetch depth of 17 or 18 from that. With random weights a depth of 10 was as fast.
   - **The decode.** With 2,100 experts (15%) in the cache a token took 128 to 133 ms, and the GPU had work in only 30% of that time. Launches wait for the next record, so the experts that were in the cache, and those that had been read, began only after the layer's last read, and by then the GPU had switched itself off (section 3.5). Now the host, whenever it waits for reads, commits what it has launched and keeps the GPU on (`mtl_host_waits`, called in `core/moe_sched.cu`). And at most 4 prefetched pieces are in flight instead of 8: the drive is as busy, and the pieces that a layer waits for come 0.9 ms sooner. A token now takes 91 to 94 ms.
   - **The prefill.** A pass can read a layer's experts while the GPU computes the layer before it, if its pool of cache slots has room for both. A quarter of a Mac's cache has not, so the reads and the GPU took turns. Here the pool is now up to half of the cache, and the slots that the layer at work will give back count as room (`pf_fit` in `core/prefill.cu`, and `core/prefill_pass.cu`). Reads ahead that turn out to be of no use are dropped if they have not begun. With the same cache a prefill of 2,048 positions takes 3.7 ms a position instead of 4.5, one of 1,024 positions 5.4 to 5.7 instead of 6.6 to 6.9, and one of 512 positions 9.5 to 10.0 instead of 10.7. With every expert in the cache 2,048 positions take 2.9 to 3.0. In a pass of 4,096 positions the GPU was busy before, and nothing is gained.
   - **The cache's size.** With 20 to 21 GiB available, `run`'s default left 4.1 GiB and gave the cache 19 to 21% of the experts, and a token took 77 to 78 ms. With 8 GiB left the cache held 12 to 14%, and a token took 92 to 100 ms. With 3 GiB left it held 22% in one run and 27% in another, and a token took 75 and 64 ms, but in the second run the memory pressure went from normal to warning. Nothing was swapped out in any of these runs. So the default stays (section 9, question 8).
   - **The checks.** `metal/test_streams.cpp` checks that launches begin while the host waits and that the GPU stays on. `metal/test_model.py` checks that no bit changes and, by the engine's own log, which experts a prefill reads and when (`ahead`), and what the calibration measures and how it is used (`calibration`). Of 27 faults put in on purpose these tests and `metal/test_library.py` find 22. Three of the others give the pool too many slots, which could end a prefill with an error, but only with a cache whose content no test has reached; one only costs time, and one shows only while a process ends.
5. Tuned constants, each with the Mac it was tuned on. **Done** (step 5.5) but for the speed check, which waits for the maintainers' answer to its protocol (Phase 0 item 9) and for M1's own weights. All of them were tuned on the M2 Max of section 3, whose SSD has 1 TB, and the code names it beside each number. Items 2 and 3 say how those of the kernels were found. For the engine's switches two values each took turns, on macOS 27.3.1 with M1's 72 sublayers and random weights:
   - **`STBL_URING_PF`**, the prefetched pieces in flight: 4, where CUDA has 8 (item 4). 3 were as fast, 2, 5 and 6 a little slower, and 8 a tenth slower.
   - **`STBL_PF_MIN`**, the number of positions from which on a prefill goes layer by layer: 16, where CUDA has 64. Fewer are fed in passes of 8. With every expert in the cache such passes take 1.2 times as long for 16 positions, and 2.1 times for 64. With 15% of the experts in the cache both ways take about the same for 16, and the passes 1.55 to 2.25 times as long for 64. The tokens after the prompt come as fast either way. What one types in a chat is often that short.
   - **What a further position costs**, as the draft rule assumes before it has timed a pass (`STBL_VPRIOR_AS`, set by `ml5_rule_defaults` in `models/mistral_large5/load.cu`). The rule verifies a draft only if that is worth its place in the pass. It took the place to cost what its experts take to read from memory, 2.6 ms, and that is right while every expert is in the cache. With 15% of them there, a further position made a pass 64 ms longer, because its experts come from the SSD. Now a quarter of the share that is not cached counts as read from the SSD, at the speed that the calibration finds: 31 ms more in this case. Answers of 30 tokens ran at 9.4, 11.5 and 12.2 tokens per second: with the old assumption, with the new one, and without any drafts. Those of 100 tokens ran at 9.7, 12.2 and 11.3. With half of the experts in the cache the answers of 30 tokens ran at 8.8, 11.7 and 13.3, and with 86% of them at 27.7, 30.5 and 30.6. (As many drafts were right as `mtp.cu` documents for M1, 54.6%.) So with random weights drafts gain little unless every expert is cached. How many experts real text misses needs M1's own weights.
   - **Left as they are.** `STBL_PF_SUB`, 256 positions at a time in a prefill: 512 take 4% less time, and more than that gain nothing, but their buffers leave room for 3,481 positions in a pass instead of 5,126, with a cache of 3.1 GiB, and every pass reads its experts again. The rule's first prices for a step of the draft head, 3.1 and 2.6 ms, from a DGX Spark: here they settle at 2.8 with every expert in the cache and at 6.3 to 6.5 with 15%, but in a simulation of the rule other first prices changed the speed by at most 0.5%.
   - **The script of the speed check runs.** Until then `scripts/bench_suite.py` stopped on a Mac when it loaded the model. It has the engine measure how fast the GPU reads the weights and 8 slots of the expert cache (`STBL_BW_PROBE=2`, a number beside each result), and that read had no Metal version. Now it has one (`metal/ops/bw_probe.metal`), which reads 256 MiB at 361 to 374 GB/s; the same bytes as a matrix are read at 368 by the product with a column. The 8 slots are only 27 MB, so what else uses the GPU shows in their number: 397 to 457 GB/s in four loads and 91 in a fifth. `metal/test_launch.cpp` checks that each thread of the kernel reads its own values and no others, and the rate against the product's; `metal/test_model.py` runs the script on a sample of two turns and compares its tokens with the plain decode's (`suite`). They find each of 10 faults put in on purpose.
   - **The checks.** None of these numbers changes an output. `metal/test_model.py` checks what the rule assumes with more and with fewer of the experts in the cache (`prior`) and from how many positions on a prefill goes layer by layer, and its comparisons now take prefills from 16 positions on, with the draft head's state too. The tests find each of 12 faults put in on purpose.

*Exit:* the speed check of the README, run under the macOS protocol of Phase 0 item 9, with the machine and the model named next to every number.

### Phase 6: more models and formats (L each)

One model per pull request, as CONTRIBUTING asks, in the order of their size and of the kernels already written. The derived copies come last. The first one is Qwen4-35B-A3B, and [docs/qwen4-metal.md](qwen4-metal.md) is its plan, with what is built and checked.

### Steps and their dependencies

The steps below are the items of the phases above. An item is split where its parts can start or end on their own (2.1a and 2.1b, the kernel groups 3.1a to 3.1g, 0.9a and 0.9b), and the exit of a phase is a step of its own when something waits for it (E1, E3a, E3b). The numbers are those of the items, and are not an order of work: 2.2 waits for 2.4, and 3.3 waits for 3.4. This is a proposal for the order, made from the plan and from reading the code. Nothing in it was measured.

An arrow from A to B means that B starts from A's result: B cannot begin, or cannot be finished, before A is done. Only the arrows that other arrows do not imply are drawn and listed, so a step lists the last things it waits for, and it also waits for everything that those wait for. The figures show three parts of the plan, and a grey dashed box in one is a step of another. Boxes with round ends are the spikes of Phase 0, hexagons end a phase or check it, and the colours are the phases.

**Figure 1.** Phases 0 to 2: the spikes, the host side and the shim.

```mermaid
flowchart LR
    n0_1(["0.1 Pointer model<br/>and residency"])
    n0_2(["0.2 What the CPU sees<br/>at an event"])
    n0_3(["0.3 Round trip<br/>of each layer"])
    n0_4(["0.4 Bits equal<br/>to CUDA's?<br/>(DGX Spark)"])
    n0_5(["0.5 4-bit decode<br/>throughput"])
    n0_6(["0.6 Minimum<br/>versions"])
    n0_7(["0.7 GPU time<br/>limit"])
    n0_8(["0.8 Threadgroup<br/>memory audit"])
    n0_9a(["0.9a Official<br/>reference data<br/>(DGX Spark)"])
    n0_9b(["0.9b macOS speed<br/>protocol"])
    n0_10(["0.10 Memory<br/>limits"])
    n0_11(["0.11 Kernel list<br/>and vectors<br/>(DGX Spark)"])
    n1_1["1.1 Darwin build<br/>and stub shim"]
    n1_2["1.2 macOS<br/>doctor"]
    n1_3["1.3 Reader"]
    n1_4["1.4 Memory<br/>sizing"]
    n1_5["1.5 POSIX gaps"]
    n1_6["1.6 Device code<br/>in host files"]
    n1_7["1.7 Pixel<br/>mismatches"]
    nE1{{"E1 Host side<br/>runs on a Mac<br/>(CUDA toolchain)"}}
    n2_1a["2.1a Shim<br/>memory"]
    n2_1b["2.1b Streams,<br/>events, errors"]
    n2_4["2.4 Metal library<br/>build, canary"]
    n2_2["2.2 Launch<br/>helper"]
    n2_5["2.5 Budget<br/>enforcement"]
    n2_3{{"2.3 Shim tests<br/>and harness"}}
    n0_2 --> n0_3
    n0_1 --> n0_10
    n0_6 --> n1_2
    n0_10 --> n1_2
    n1_1 --> n1_2
    n0_10 --> n1_4
    n1_1 --> n1_4
    n1_1 --> n1_5
    n1_1 --> n1_6
    n1_2 --> nE1
    n1_3 --> nE1
    n1_4 --> nE1
    n1_5 --> nE1
    n1_6 --> nE1
    n1_7 --> nE1
    n0_1 --> n2_1a
    n1_1 --> n2_1a
    n0_2 --> n2_1b
    n1_1 --> n2_1b
    n0_6 --> n2_4
    n1_1 --> n2_4
    n2_1a --> n2_2
    n2_1b --> n2_2
    n2_4 --> n2_2
    n2_1a --> n2_5
    n1_4 --> n2_5
    n2_2 --> n2_3
    classDef p0 fill:#e8eef7,stroke:#4a6fa5,color:#111111
    classDef p1 fill:#e3f3e8,stroke:#3c8d5a,color:#111111
    classDef p2 fill:#fff1d6,stroke:#c98a1b,color:#111111
    class n0_1,n0_2,n0_3,n0_4,n0_5,n0_6,n0_7,n0_8,n0_9a,n0_9b,n0_10,n0_11 p0
    class n1_1,n1_2,n1_3,n1_4,n1_5,n1_6,n1_7,nE1 p1
    class n2_1a,n2_1b,n2_4,n2_2,n2_5,n2_3 p2
```

**Figure 2.** Phase 3: M1, correct.

```mermaid
flowchart LR
    n2_3{{"2.3 Shim tests<br/>and harness"}}
    n0_11(["0.11 Kernel list<br/>and vectors<br/>(DGX Spark)"])
    n0_4(["0.4 Bits equal<br/>to CUDA's?<br/>(DGX Spark)"])
    n0_8(["0.8 Threadgroup<br/>memory audit"])
    n1_6["1.6 Device code<br/>in host files"]
    nE1{{"E1 Host side<br/>runs on a Mac<br/>(CUDA toolchain)"}}
    n2_5["2.5 Budget<br/>enforcement"]
    n0_7(["0.7 GPU time<br/>limit"])
    n0_9a(["0.9a Official<br/>reference data<br/>(DGX Spark)"])
    n3_2["3.2 Kernel test<br/>harness"]
    n3_1a["3.1a Helpers and<br/>conversions"]
    n3_1b["3.1b Residual, norms,<br/>elementwise"]
    n3_1c["3.1c Dense products,<br/>router, head"]
    n3_1d["3.1d Gated<br/>DeltaProduct"]
    n3_1e["3.1e Sparse MQA,<br/>DSA indexer"]
    n3_1f["3.1f Routed experts<br/>(decode)"]
    n3_1g["3.1g Prefill forms"]
    n3_4["3.4 M1 decodes<br/>on the Mac"]
    n3_3["3.3 Layer-wise prefill<br/>on the Mac"]
    nE3a{{"E3a Same bits:<br/>prefill, verify,<br/>decode"}}
    nE3b{{"E3b Compared with<br/>the official<br/>implementation"}}
    n2_3 --> n3_2
    n0_11 --> n3_2
    n3_2 --> n3_1a
    n0_4 --> n3_1a
    n3_1a --> n3_1b
    n3_1a --> n3_1c
    n3_1a --> n3_1d
    n3_1a --> n3_1e
    n3_1a --> n3_1f
    n3_1c --> n3_1g
    n3_1d --> n3_1g
    n3_1e --> n3_1g
    n3_1f --> n3_1g
    n0_8 --> n3_1g
    n1_6 --> n3_1g
    nE1 --> n3_4
    n2_5 --> n3_4
    n3_1b --> n3_4
    n3_1c --> n3_4
    n3_1d --> n3_4
    n3_1e --> n3_4
    n3_1f --> n3_4
    n3_4 --> n3_3
    n3_1g --> n3_3
    n0_7 --> n3_3
    n3_3 --> nE3a
    n3_3 --> nE3b
    n0_9a --> nE3b
    classDef p3 fill:#fbe3e3,stroke:#c0504d,color:#111111
    classDef ext fill:#f5f5f5,stroke:#8a8a8a,color:#444444,stroke-dasharray: 4 3
    class n3_2,n3_1a,n3_1b,n3_1c,n3_1d,n3_1e,n3_1f,n3_1g,n3_4,n3_3,nE3a,nE3b p3
    class n2_3,n0_11,n0_4,n0_8,n1_6,nE1,n2_5,n0_7,n0_9a ext
```

**Figure 3.** Phases 4 to 6: `run` and `serve`, speed, more models.

```mermaid
flowchart LR
    nE3a{{"E3a Same bits:<br/>prefill, verify,<br/>decode"}}
    n3_3["3.3 Layer-wise prefill<br/>on the Mac"]
    nE3b{{"E3b Compared with<br/>the official<br/>implementation"}}
    n0_3(["0.3 Round trip<br/>of each layer"])
    n3_4["3.4 M1 decodes<br/>on the Mac"]
    n0_5(["0.5 4-bit decode<br/>throughput"])
    n3_1c["3.1c Dense products,<br/>router, head"]
    n3_1f["3.1f Routed experts<br/>(decode)"]
    n3_1g["3.1g Prefill forms"]
    n0_9b(["0.9b macOS speed<br/>protocol"])
    n4_1["4.1 Sessions<br/>and sampling"]
    n4_2["4.2 Draft head"]
    n4_3["4.3 Images"]
    n4_4{{"4.4 Install steps,<br/>fresh clone"}}
    n5_1["5.1 Round trips"]
    n5_2["5.2 Decode kernels<br/>to the bar"]
    n5_3["5.3 simdgroup_matrix<br/>prefill"]
    n5_4["5.4 Calibration,<br/>cache, prefetch"]
    n5_5{{"5.5 Tuned constants,<br/>speed check"}}
    n6_1["6.1 More models"]
    nE3a --> n4_1
    nE3a --> n4_2
    n3_3 --> n4_3
    n4_1 --> n4_4
    n4_2 --> n4_4
    n4_3 --> n4_4
    nE3b --> n4_4
    n0_3 --> n5_1
    n3_4 --> n5_1
    n0_5 --> n5_2
    n3_1c --> n5_2
    n3_1f --> n5_2
    n3_1g --> n5_3
    n3_4 --> n5_4
    n5_1 --> n5_5
    n5_2 --> n5_5
    n5_3 --> n5_5
    n5_4 --> n5_5
    n0_9b --> n5_5
    nE3b --> n5_5
    n4_2 --> n5_5
    n4_4 --> n6_1
    classDef p4 fill:#eee4f7,stroke:#7b5ea7,color:#111111
    classDef p5 fill:#dff2f2,stroke:#2a8c8c,color:#111111
    classDef p6 fill:#ececec,stroke:#666666,color:#111111
    classDef ext fill:#f5f5f5,stroke:#8a8a8a,color:#444444,stroke-dasharray: 4 3
    class n4_1,n4_2,n4_3,n4_4 p4
    class n5_1,n5_2,n5_3,n5_4,n5_5 p5
    class n6_1 p6
    class nE3a,n3_3,nE3b,n0_3,n3_4,n0_5,n3_1c,n3_1f,n3_1g,n0_9b ext
```

The steps and what each waits for. The last column says where the step runs.

| Step | What | Needs | Runs on |
|---|---|---|---|
| 0.1 | Can the pointer model of section 5.3 work with a cache of about 25 GiB in buffers of at most 18.72 GiB? How many buffers can a command buffer use? | — | Mac |
| 0.2 | Is data written before an event signal visible when the CPU sees the event while later work still runs? The rule the shim follows at `cudaEventRecord`. | — | Mac |
| 0.3 | Does the first port live with 0.12 to 0.21 ms per layer, or is a GPU-side lookup of the expert cache built first? | 0.2 | Mac |
| 0.4 | Which of the library functions that M1 calls give the bits of CUDA's, run on a DGX Spark and on the Mac? | — | Mac and DGX Spark |
| 0.5 | The 4-bit decode kernel reaches 34 to 37% of the read-only kernel (section 3.6): get it to the bar of 70%, or explain the limit with counter data. | — | Mac |
| 0.6 | The lowest macOS, Xcode, Metal language version and GPU family; whether `makeLibrary(source:)` works with only the Command Line Tools. | — | Mac |
| 0.7 | How long a command buffer can run before macOS stops it; the rule for cutting a prefill. | — | Mac |
| 0.8 | The dynamic shared memory that the kernels on M1's path request, against 32 KiB. | — | Reading the source |
| 0.9a | The official implementation run twice for each prompt, and `main` on the same prompts: the reference files. | — | DGX Spark |
| 0.9b | The issue that proposes a cold-start protocol for the speed check on a Mac. | — | An issue |
| 0.10 | What happens past the working set; whether `currentAllocatedSize` follows the shim; which counters say how much is free; M1's fixed part. | 0.1 | Mac; a Mac with more memory for the part past the working set |
| 0.11 | One run of M1 on the CUDA build with the settings of Phase 3 item 4: the entry points it launches, with their shapes, and the inputs and outputs of each as test vectors. | — | DGX Spark |
| 1.1 | A `Makefile` branch for Darwin; shim headers whose GPU calls fail with a clear error; the host-only programs build. | — | Mac |
| 1.2 | `stblarge doctor` for macOS, with the checks of Phase 1 item 2, and a macOS section in `docs/doctor.md`. | 0.6, 0.10, 1.1 | Mac |
| 1.3 | The reader of section 5.3, with a test that compares every byte with the file. | — | Mac |
| 1.4 | The free memory and the working set in place of `MemAvailable`; the budget of section 5.4. | 0.10, 1.1 | Mac |
| 1.5 | `posix_fadvise`, `O_DIRECT`, `cpu_set_t`, `MAP_POPULATE`, `STATX_DIOALIGN`, and `/proc` in `serve.py` and `scripts/bench_suite.py`. | 1.1 | Mac |
| 1.6 | The device code of `core/leaf.cu`, `core/sample.cu` and `models/mistral_large5/prefill.cu` (since 3.4 also of `p7c.cu`) left out on macOS; its entry points fail with a clear error until 4.2, 4.1 and 5.3. | 1.1 | Mac |
| 1.7 | The mismatched images of `test_mistral_images.py`: understood and fixed, or written down as a difference of macOS. | — | Mac |
| E1 | The library builds and loads; `doctor` and `list` answer; the CPU-only tests pass; the reader test passes; `scripts/cmp_build.sh` finds the CUDA build unchanged. | 1.2, 1.3, 1.4, 1.5, 1.6, 1.7 | Mac; the CUDA toolchain for `scripts/cmp_build.sh` |
| 2.1a | Allocation, the table between CPU pointers and GPU addresses, pinned host memory, `cudaMemcpy` and `cudaMemset`. | 0.1, 1.1 | Mac |
| 2.1b | Streams, events, errors (with the names `CK()` prints) and the device queries the engine makes. | 0.2, 1.1 | Mac |
| 2.4 | The offline build of the `.metal` files with `fp contract(off)` and safe math, the library loaded at start, and the canary kernel. | 0.6, 1.1 | Mac |
| 2.2 | Finds the pipeline, translates pointers, sets the arguments and dispatches. | 2.1a, 2.1b, 2.4 | Mac |
| 2.5 | The shim counts what it holds and fails an allocation over the budget, with a message that names the option. | 2.1a, 1.4 | Mac |
| 2.3 | A test of every shim function against the CPU; two streams ordered by events; the pointer-table kernel; every error path; the canary kernel with and without the build flags; the `numpy` and `ctypes` harness. | 2.2 | Mac |
| 3.2 | The CPU references in double, and the loader of the vectors of 0.11. | 2.3, 0.11 | Mac |
| 3.1a | The Metal equivalents of `ops/common.cuh` (BF16 rounding, SIMD-group sums in the CUDA lane order, division and square root, the library functions as 0.4 ends); the E4M3, E8M0 and BF16 conversions tested over all codes and all 2^32 floats. | 3.2, 0.4 | Mac |
| 3.1b | 10 entry points: `stbl_ml5_read`, `_write`, `_layernorm`, `_rmsn`, `_add_rmsn`, `_qdq`, `_act`, `_add`, `_mx_weight`, `_mx_pack`. | 3.1a | Mac |
| 3.1c | `stbl_ml5_mx_gemv` and `_mx_gemv_strided`, and the shared BF16 products, router and output head that 0.11 lists. | 3.1a | Mac |
| 3.1d | 5 entry points: `stbl_ml5_gdp_conv`, `_gdp_prep`, `_gdp_rec`, its prefill form `_gdp_rec_pf`, `_gdp_out`. | 3.1a | Mac |
| 3.1e | 5 entry points: `stbl_ml5_kv_write`, `_idx_post`, `_idx_select`, `_idx_select_at`, `_attn`. | 3.1a | Mac |
| 3.1f | 2 entry points: `stbl_ml5_xgemv` and `_xsum`; their argument structures hold up to 16 matrices of 8 columns, with GPU addresses as pointers. | 3.1a | Mac |
| 3.1g | 7 entry points: `stbl_ml5_attn_mh`, `_idx_score_t`, `_gemm_pf`, `_mx_gemm_pf`, `_xpf`, `_pf_scatter`, `_xsum_pre`; and 3 shared ones: `stbl_pf_embed`, `stbl_pf_strided` for BF16 (the routers), `stbl_pf_mat_bytes`. The tensor-core forms `_xtc_limbs` and `_xtc` fail with a clear error until 5.3. | 3.1c, 3.1d, 3.1e, 3.1f, 0.8, 1.6 | Mac |
| 3.4 | Load and decode text with `STBL_GRAPH=0`, `STBL_PDL=0`, `STBL_DSPARK=0`, `STBL_ML5_PF_XTC=0` and `STBL_CALIB=0`, without images. | E1, 2.5, 3.1b, 3.1c, 3.1d, 3.1e, 3.1f | Mac |
| 3.3 | Every position of a pass goes through a layer before the next, in pieces cut by the rule of 0.7. | 3.4, 3.1g, 0.7 | Mac |
| E3a | Prefill, verification and decode give the same bits for the same positions, whatever the batch. | 3.3 | Mac |
| E3b | `scripts/compare.py` against the official implementation, and against `main` if 0.4 ends with equal bits; the raw data attached. | 3.3, 0.9a | Mac |
| 4.1 | Sessions and sampling in `run` and `serve`, with the 4 kernels of `core/sample.cu`, the GPU part of `serve.py`'s Sampler. | E3a | Mac |
| 4.2 | The draft head (`mtp.cu`), with the 3 kernels of `core/leaf.cu`. | E3a | Mac |
| 4.3 | Images: the vision tower's kernels (`kernels_vision.cu`, 6 kernels) and its host code (`vision_tower.cpp`, `vision_pre.py`); a macOS note in `docs/images.md`. It also waits for the pixels of 1.7 and the audit of 0.8, which 3.3 already implies. | 3.3 | Mac |
| 4.4 | The install steps for the README, which the maintainers write; from a fresh clone, one `stblarge run` and one `stblarge serve` work. | 4.1, 4.2, 4.3, E3b | Mac |
| 5.1 | The per-layer round trips, as 0.3 ends. | 0.3, 3.4 | Mac |
| 5.2 | The 4-bit decode kernel and the dense products, at the bar of 0.5. | 0.5, 3.1c, 3.1f | Mac |
| 5.3 | Prefill on `simdgroup_matrix` with its own exactness argument, tested with inputs built to break it; it takes the place of the tensor-core forms of 3.1g. | 3.1g | Mac |
| 5.4 | `core/calib.cu` on the Mac, the cache sizing against swap and memory pressure, the prefetch depth, and the overlap of reads with compute. | 3.4 | Mac |
| 5.5 | Tuned constants, each with the Mac it was tuned on; the speed check of the README under the macOS protocol. | 5.1, 5.2, 5.3, 5.4, 0.9b, E3b, 4.2 | Mac |
| 6.1 | One model per pull request; the derived copies come last. | 4.4 | Mac |

What the arrows say:

- 13 steps wait for nothing and can start at once: 0.1, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9a, 0.9b, 0.11, 1.1, 1.3 and 1.7. Of them, only 0.4, 0.9a and 0.11 need a DGX Spark.
- The longest chains have 13 steps, for example 0.1, 2.1a, 2.2, 2.3, 3.2, 3.1a, one of 3.1b to 3.1f, 3.4, 3.3, E3a, 4.1, 4.4, 6.1.
- The kernel groups 3.1b to 3.1f do not wait for each other: each waits only for 3.1a. 3.4 waits for all five, and 3.1g (the prefill forms) for 3.1c to 3.1f.
- Phase 2 does not wait for the end of Phase 1. 2.1a, 2.1b and 2.4 need only 1.1 and the spikes 0.1, 0.2 and 0.6; 2.5 also needs 1.4.
- 5.2 and 5.3 work on single kernels: 5.2 needs 0.5, 3.1c and 3.1f, and 5.3 needs 3.1g. Neither waits for the whole model (3.4).
- 4.1 and 4.2 wait for E3a, because sessions and drafts rely on equal bits. 4.3 waits for 3.3 and not for the checks.
- 4.4 waits for E3b, so the install steps wait for the comparison with the official implementation, and with it for 0.9a, which needs a DGX Spark.

## 7. How each step is checked

| What | Check | Where |
|---|---|---|
| A kernel | A test in the repository (`stbl/metal/test_*.py`, and tests beside each model's kernels): the kernel against the same arithmetic on the CPU (`metal/harness.py`), bit for bit, its library functions included, and with a sum in double beside it; and against reference vectors from the CUDA kernel, bit for bit where it uses only IEEE operations, with a bound in units of the last place for each library function, from Phase 0 item 4. | A Mac |
| The build flags | A canary kernel whose result changes when contraction or fast math is on. | A Mac |
| The lowest macOS | The host code is compiled for it: a newer call that is not guarded ends the build. `stbl/test_backends.py` checks that the Makefile and `doctor` name the same one. | A Mac |
| The weights | After a load, the bytes in the cache slots equal the bytes of the file, layer by layer (`metal/test_weights.cpp`). No quantizing, no tuning. | A Mac |
| The memory limits | `--cache-max-gib` at two sizes, and `--reserve` and `--ctx` changed: the tokens are equal bit for bit, and the bytes the shim holds stay within the budget (`metal/test_model.py`). An allocation over it fails with a message that names the option. | A Mac |
| The Mac build with itself | Prefill, verification and decode give the same bits for the same positions, whatever the batch, and so does a state that was saved and loaded; `run` and `serve` answer with the tokens of these bits, to pictures too (`metal/test_model.py`). | A Mac |
| The Mac against the official implementation | `scripts/compare.py` over the reference files of Phase 0 item 9: the first differing token, and per step the largest difference of the logits and the KL divergence. The result is judged against how much the official implementation differs from itself (Section 5.6). The raw `SAMPLE.ids.json` and `SAMPLE.json` of the branch are attached, as CONTRIBUTING asks when `main` does not run on the hardware. Prompts come from `scripts/prompts_train.json`, not from the 13 samples. | A Mac, and a DGX Spark for the reference |
| The Mac against `main` | If Phase 0 item 4 ends with equal bits: the same prompts on a DGX Spark and on the Mac, and the logits compared bit for bit. | A Mac and a DGX Spark |
| The CUDA build | `metal/test_cuda_build.py`: the commands that make runs on Linux and the files that they read, against `main`'s. `scripts/cmp_build.sh`: the host code instruction by instruction and every kernel's SASS, before and after the change. | A Mac for the first; for the second the CUDA toolchain, but no GPU |
| The Python side | The CPU-only tests of CONTRIBUTING. | A Mac |
| Speed | The speed check of the README, with the macOS protocol. | A Mac |
| The user's path | A fresh clone, the README's steps, one `stblarge run`. | A Mac |

## 8. Risks

| Risk | What is known | What is done about it |
|---|---|---|
| A host round trip in each layer | 0.15 ms each; for M1 4.1 ms per token, as much as 3 percent of misses (Phase 0 item 3). Since step 5.1 the GPU works meanwhile: when no expert is missed it is busy for 97% of a pass. | Phase 5 item 1 |
| An SSD slower than the Spark's | 6.2 against 11.35 GiB/s, one Mac measured | The cache and the prefetch matter more; the ceiling of Phase 0 item 3 says by how much. `doctor` reports the read speed, as it does today. |
| Memory | The working set is 24.96 GiB of 32 GiB. The non-expert weights, the KV cache and the expert cache must fit, and swapping would compete with the SSD reads. | Section 5.4; Phase 0 item 10; Phase 1 item 4; Phase 5 item 4. |
| The pointer model and residency | A kernel read 64,000 buffers through a table of their addresses. A kernel that gets a wrong address computes with zeros, and nothing reports it. | Phase 0 item 1: the launcher checks every pointer. The tests of the kernels compare every output. |
| What the CPU sees, and when | Only a signal at the end of a command buffer comes while later work still runs (section 3.5). | Phase 0 item 2: a record ends the command buffer |
| Rounding | Metal compiles with fast math unless told otherwise. Library functions may not agree with CUDA's in the last bits. | The flags and the canary (section 5.3); Phase 0 item 4 |
| Threadgroup memory of 32 KiB | Six of M1's CUDA kernels use more. Each has a Metal form, and they use at most 17.5 KB. | Phase 0 item 8 |
| GPU work that macOS stops | It stopped some launches whose threadgroups ran for 30 ms or more. Long command buffers of short threadgroups it left alone, up to the 0.5 s tried (section 3.8). | Phase 0 item 7: threadgroups of at most 3 ms. Command buffers of at most 64 launches (Phase 3 item 3) |
| The toolchain | The measured Mac has Xcode 27.2 and its Metal toolchain. The system Python is 3.9.6 and the project asks for 3.12. | Phase 0 item 6; `doctor` names the missing piece |
| One machine | Only an M2 Max with 32 GiB and one SSD was measured. Other chips, memory sizes and SSDs are not measured. | The minimum is set in Phase 0 item 6, and every tuned constant names its Mac. |
| The model itself has not run | A small one with its layers and random weights decodes, and agrees with the reference in PyTorch (Phase 3 item 4). The 63 GB of M1 are not on the measured Mac. | E3b |

## 9. Questions for the maintainers

1. Is the shim approach acceptable: the host code unchanged and compiled as C++ on macOS, the kernels as new Metal files, one Darwin branch in the `Makefile`, and short guards in shared files where they hold device code?
2. Is the protocol of Phase 0 item 9 acceptable for the speed check on a Mac? The cold start is the one of a DGX Spark. New are a sample that is thrown away after a build, a pause before each sample, the first sample once more at the end, and what is written next to a number. This needs an issue (CONTRIBUTING, "Same measurement").
3. Is the comparison with the official implementation, with the official's own spread, enough for "Same output" on a Mac, and may someone with a DGX Spark make the reference files? If Phase 0 item 4 shows equal bits, may the bits of `main` be the standard?
4. May the build need Xcode with its Metal toolchain on macOS? It need not: the engine could compile the kernels when it loads, with the compiler of macOS, in 1.3 s the first time (Phase 0 item 6). Then the Command Line Tools would be enough. Should it always do so, or only where the toolchain is missing?
5. Are macOS 15 and the GPU family of the M1 the right minimum (Phase 0 item 6)? They are what the code needs, but only an M2 Max with macOS 26.6.2 and 27.3.1 was tried.
6. Is NemoChonk the right first model? It is the smallest and needs no copy.
7. The install steps on macOS need Python 3.12 or later, and the system Python is 3.9.6. Which source does the README name (Homebrew, python.org, uv)?
8. How much memory should a Mac give the engine by default? The plan starts from Metal's working set and the system's free memory, and leaves the 4.1 GiB headroom that a DGX Spark leaves for `run`. On the measured Mac that is just enough: with a checkpoint of M1's size the memory pressure stayed normal and nothing was swapped out, and with 3 GiB left it went to warning in one of two runs (Phase 5 item 4). `serve` leaves 15 GiB free in all, which is too much with 32 GiB: with 21 GiB available M1's size did not load, for its weights and buffers alone take 7.6 at `serve`'s `--ctx` of 65536; and once, with 13.7 GiB available, not even the small model of step 3.4 loaded without `--reserve 0`. Should `serve` leave less on macOS? And should the draft head, whose 1.1 GiB could hold experts, be on by default however small the memory is? With random weights it gains little unless every expert is in the cache (Phase 5 item 5); what it gains with M1's own weights decides.

## 10. Proposed layout

What exists:

```
stbl/metal/
  shim/                  cuda_runtime.h, cuda.h, cuda_bf16.h, cuda_fp8.h: the CUDA calls the host code makes; darwin_compat.h and
                         linux/io_uring.h: the Linux ones
  metal_runtime.mm       the GPU, the kernel library and its pipelines, the canary
  mem_runtime.mm         the buffers, their table, the budget, the memory the expert cache may take
  stream.mm              streams and events, and the copies and fills in their order, whose kernels are in runtime.metal
  cuda_shim.cpp          the other CUDA calls: errors, the device, memory, and the ones that are refused
  reader.cpp, proc.cpp   io_uring's system calls over pread; what the engine asks /proc and /sys for
  img_area.cpp           OpenCV's INTER_AREA with the bits of its Linux build
  launch.h, launch.cpp   launch() of a Metal kernel, and the check of its arguments
  ops/common.h, math.h   what the kernels share: the helpers of ops/common.cuh, and the library functions
  ops/gemv.h             the product of a matrix and any number of columns, for weights of any format; gemv_mx6.h: its MXFP6 weights
  ops/matrix.h           products on the GPU's SIMD-group matrices with the bits of the other kernels, if the GPU rounds so
  ops/row.h              the loads and stores of a block that works on a row of values
  ops/argmax.h           the merges of the argmaxes
  ops/*.metal, ops/*.mm  shared kernels and their launchers, the C functions of stbl/ops/*.cu: act_quant, argmax, bw_probe,
                         draft_screen, embed, expert_cols, gemv_fp8_b128, gemv_mx6, gemv_n, head_bf16, head_screen, moe_sum_w,
                         router_sigmoid, router_softmax, swiglu_bf16;
                         and the kernels of core/leaf.cu and core/sample.cu
  gen_stubs.sh           makes a function that throws for each entry point without a Metal version
  canary.metal           the kernels that check the compiler flags and the threads of a quad-group
  test_*.py, test_*.cpp  the tests; test_programs.py builds and runs the C++ ones, harness.py is what the kernels' tests use,
                         test_drive.h what the tests of the reads ask macOS, and small_model.py and small_qwen.py make the
                         checkpoints for the tests of whole models
stbl/models/mistral_large5/
  kernels_*.metal, *.mm  NemoChonk's kernels, each file those of the .cu file of its name, and their launchers: ml5
                         (with the kernels of kernels_ml5_pf.cu), ml5_mx, mtp, vision
stbl/models/qwen4_exp/
  kernels_vision.*       the kernel that writes a sequence's image rows, which NemoChonk uses too
  kernels_hc.*, kernels_misc.*, kernels_gdn.*, kernels_qsa.*, kernels_ple.*, kernels_bf16x.*, kernels_nvfp4.*, kq_dense_dev.h
                         Qwen4-35B-A3B's kernels so far (docs/qwen4-metal.md), and what they share
  kernels_off.mm         what needs no kernel for this model
stbl/models/glm5_next/
  kernels_misc.*         the activation of its FP8 experts, which Qwen4-35B-A3B's use too
stbl/Makefile            one branch for Darwin; the rules for Linux are not touched
stbl/backends.py         the table of backends: CUDA, Metal
stbl/doctor.py, serve.py, vision_mem.py
                         the macOS branches
```

Proposed for the kernels:

```
stbl/metal/ops/*.metal, ops/*.mm                         the other shared kernels that a run launches
```

The Makefile's Darwin branch takes in every `.metal` and `.mm` of these directories.
