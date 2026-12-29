# stblarge doctor

`stblarge doctor` checks whether this machine has what the engine needs. Given a model, it also checks that model's files. It prints the command that fixes each problem it finds, for you to run yourself.

```sh
stblarge doctor                                         # the machine
stblarge doctor deepseek-ai/DeepSeek-V4.1-Flash-1214    # the machine and a model (a directory or a repo id)
stblarge doctor --json                                  # the same checks as JSON
```

A repo id is looked for only where it already is on this machine, as `stblarge run` looks before it downloads.

## What it does not do

It changes nothing on the machine. It writes no file, changes no setting, needs no root, and uses no network. To look, it reads files under `/proc` and the state directory, opens and closes one io_uring and one `O_DIRECT` descriptor, loads the engine library that `stblarge run` would use and the driver's `libcuda`, and runs `nvidia-smi`. The read speed comes from the engine's own calibration file. The doctor does not measure the drive.

On Linux it checks the io_uring and NVIDIA driver details. On macOS (Apple Silicon) it checks the macOS version, the chip, the GPU, the available RAM, the page size, the Metal toolchain, and whether the checkpoint opens with `F_NOCACHE`. There it also asks Metal for the GPU, and the engine library starts it with two small test kernels. On another system it says so and exits with status 2.

## The checks

Each line is `ok`, `note` (a fact to know), `warn` (the engine runs, with the fallback the line names) or `FAIL` (the engine does not run here).

| Check | What it looks at | When it is not met |
|---|---|---|
| io_uring | Whether a ring opens, and `kernel.io_uring_disabled` | FAIL. The engine reads the checkpoint through io_uring. In a container, the fix is our seccomp file (see [docker.md](docker.md)). |
| locked memory | The hard `RLIMIT_MEMLOCK`, against the read buffers io_uring registers: 16 buffers of 2,244,608 bytes, rounded up to whole pages (more with `STBL_URING_DEPTH`, and 32 more for a model with an x64 copy) | warn. Reads go on without registered buffers. |
| page size | The kernel's page size | FAIL only with pages larger than 4 KiB and `STBL_UPLOAD_STAGE=0`. That setting copies the resident weights straight from the file mapping, the copy that hung loads on a 64 KiB-page kernel. |
| GPU | `nvidia-smi`: the GPU, its compute capability, the driver; the CUDA version the driver supports; the toolkit in `CUDA_HOME` | FAIL with no GPU, a compute capability below 9.0, or a toolkit of a newer major CUDA version than the driver's. |
| engine | Which engine library `run` and `serve` use: for each backend in `stbl/backends.py` (CUDA: `stbl/libstbl.so`), whether its library is built and its device is there, and the one picked. `STBL_BACKEND=NAME` picks that one | FAIL when none can be picked. The fix builds the library of the device found (`make -C stbl`). |
| engine library | The picked library loads | FAIL. The fix is `make -C stbl`, on this machine. |
| memory | Available memory and swap from `/proc/meminfo` | FAIL only when less than the engine's own headroom (4 GiB plus 4 KiB per position of context) is available. Otherwise it reports the numbers. |
| python packages | The packages in `requirements.txt`; the dev extra | FAIL when one in `requirements.txt` is missing. A missing dev package is a note, since only the tests and tools use them. |
| model | `config.json`, a model this engine runs, every shard and file its chat format reads, and each shard as long as its header says | FAIL. |
| copies | The copies the model's recipe lists (`model.json` `"convert"`) | warn when they are not made yet (`stblarge convert` makes them). Also warn, with the reason and what lets them read the copies, when `run` and `serve` would start without some of them, more slowly: too little free space or a directory that cannot be written to make them, a copy that does not fit the checkpoint, another `stblarge` making them, or a copy's switch set to 0. |
| direct reads | The checkpoint opens with `O_DIRECT` | warn. Expert reads then go through the page cache. |
| read speed | `calib.json` in the state directory (`STBL_STATE_DIR`, default `~/.cache/stblarge`): the drive speed the engine measured on this host | note when not measured yet. The first load measures it. |

The thresholds come from the engine's source and the model's files, not from one machine. Where a number cannot be derived, such as the drive's speed or the memory a model needs, the doctor reports it without a verdict.

## macOS checks

On macOS (Apple Silicon, Metal backend) the Linux-specific checks are replaced:

| Check | What it looks at | When it is not met |
|---|---|---|
| macOS | The macOS version and chip from `sysctl machdep.cpu.brand_string` | FAIL below macOS 15, the first with Metal's residency sets, which the engine uses. |
| GPU | The GPU that Metal names, and its family; Metal's working set, which the weights, the buffers and the expert cache share; its largest buffer, for the cache is one | FAIL with no GPU, or one below Apple's family 7 (M1), as a virtual machine may have. |
| RAM | Total from `sysctl hw.memsize`; available (the free, purgeable and file-backed pages) from `vm_stat` | FAIL when less than the engine's headroom is available. |
| page size | The kernel's page size (16 KiB on Apple Silicon) | FAIL only with `STBL_UPLOAD_STAGE=0` (same threshold as Linux). |
| Metal toolchain | `xcrun metal --version`, the compiler of the kernels | FAIL, or a note when the kernels are built already. The fix is Xcode from the App Store, for its Command Line Tools have no Metal compiler, and since Xcode 26 also `xcodebuild -downloadComponent MetalToolchain`. |
| engine library | The picked library loads, and starts the GPU with its kernels (`stbl/libstbl.metallib`) | FAIL. The fix is `make -C stbl`, on this machine, unless it is the GPU that fails. |
| F_NOCACHE reads | The first checkpoint shard opens with `F_NOCACHE` (bypass the page cache on reads) | warn. Expert reads go through the page cache. Keep the checkpoint on a local APFS or HFS+ volume. |

The `io_uring`, `locked memory`, `memory` and `direct reads` checks are Linux-only and do not appear on macOS.

## Exit status

| Status | Meaning |
|---|---|
| 0 | No warn and no FAIL |
| 1 | At least one warn and no FAIL: the engine runs, with the fallbacks named |
| 2 | At least one FAIL, or a system that is neither Linux nor macOS: the engine does not run here |
