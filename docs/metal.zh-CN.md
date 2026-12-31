<!-- docs/metal.md is this page in English: change them together. -->
# macOS 上的 Metal：计划

STBLarge 目前在带 NVIDIA GPU 的 Linux 上运行。本文是让它通过 Metal 在 Apple 芯片的 Mac 上运行的计划。**README 里的模型还没有一个在 Mac 上跑过。** 已经有的是：引擎的库能在 macOS 上构建和加载，`stblarge doctor` 会检查一台 Mac，`stblarge run` 和 `stblarge serve` 在那里能用小检查点回答文本，它们有 NemoChonk-Nano-95B-A7B 或 Qwen4-35B-A3B 的各种层，权重随机。

[第 3 节](#3-实测结果)是在一台 Mac 上测得的，每一行都写明了是怎么测的。[第 6 节](#6-各阶段)里，做完的项写明做了什么、怎么检查过。其余都是计划、提议或待决的问题，并且会注明是哪一种。一个阶段完成后，它那一节会改写成实际检查过的内容，这个文件也就变成 macOS 移植的文档。README 把“AMD 与 macOS 端的适配，社区在做”列为进行中；本文是 macOS 这一半的提案。

| 阶段 | 内容 | 规模 | 状态 |
|---|---|---|---|
| 0 | 用测量把待决的问题定下来 | M | 0.1 和 0.10 已有答案，只差要用内存更大的 Mac 才能测的部分；0.6 已有答案，只差在更旧的 macOS 上测试；0.2、0.3、0.5、0.7 和 0.8 已有答案；0.9b 的协议已写好，但 issue 还没有发；其他预研还没做 |
| 1 | 不带 GPU 的 Mac 主机端：构建、`doctor`、读盘模块、内存估算 | M | 步骤 1.1 到 1.7 已完成。退出标准 E1 还差 `scripts/cmp_build.sh`，它要有 CUDA 工具链；CUDA 构建的输入与 `main` 上相同，这一点已经查过 |
| 2 | Metal 上的 CUDA runtime（shim） | M | 已完成 |
| 3 | NemoChonk 的解码与预填，结果正确 | L | 步骤 3.1a 到 3.1g、3.3、3.4、E3a 和 3.2 的 CPU 一侧已完成；其他步骤还没做 |
| 4 | Mac 上的 `run` 与 `serve` | M | 步骤 4.1 到 4.3 已完成；步骤 4.4 还没做 |
| 5 | 速度 | L | 步骤 5.1 到 5.4 已完成；步骤 5.5 只剩速度检查 |
| 6 | 更多模型 | 每个 L | Qwen4-35B-A3B 已经开始：它能用小检查点回答文本（[它的计划](qwen4-metal.zh-CN.md)） |

S、M、L 只用来在各阶段之间比较大小，不是日期。各阶段的步骤，以及哪一步要等哪一步，见第 6 节末尾的[步骤与依赖关系](#步骤与依赖关系)。

## 1. 目标与范围

按 README 的安装步骤装好后，一条 `stblarge run MODEL` 或 `stblarge serve MODEL` 就下载模型并在 Apple 芯片的 Mac 上跑起来，和在 DGX Spark 上一样（[CONTRIBUTING](../CONTRIBUTING.md#changes-for-other-hardware)）。`stblarge doctor` 和 `stblarge list` 在那里也能用。

引擎的设计不变。专家留在 SSD 上，流入一块 CPU 与 GPU 共享的内存里的专家缓存，权重保持发布版的精确比特。Apple 芯片和 DGX Spark 一样，两种处理器用同一块内存，设计因此能沿用：一块由 `pread` 填好的 buffer，GPU 不用拷贝就读到了（第 3.4 节）。

**第一个模型是 NemoChonk-Nano-95B-A7B-Preview**（`mistral_large5`），下文称 M1：

- 下载 63 GB，是 README 里最小的（下一个是 106 GB），而且 `stbl/models/mistral_large5/model.json` 没有列任何转换副本：MXFP4 专家按发布时的样子读取。
- 它的代码在一个目录里：17 个 CUDA 与 C++ 文件，39 个 `__global__` 核函数。
- 它的主机端代码（`stbl/core/`、`stbl/model.cu` 和它自己的主机端文件）提到了共享的 `stbl/kernels.h` 所声明的 185 个入口里的 50 个，以及 `stbl/models/mistral_large5/kernels.h` 的全部 33 个。这 50 个是上限，因为 `stbl/core/` 为每个模型服务；阶段 0 第 11 项会列出一次运行真正启动的那些。
- 它的草稿头和图片，在文本能跑之后再做。

**第一版移植包含：** Apple 芯片、macOS 15 或更新的 Mac（阶段 0 第 6 项；只在 macOS 26 和 27 的 M2 Max 上试过）、M1，以及 `run`、`serve`、`doctor`、`list` 这几个命令。

**第一版移植不包含**（在 macOS 上它们仍是“不支持”）：

- Intel Mac，以及任何不是 Apple 的 GPU。
- 其他模型。
- 基于 RDMA 的集群模式（`docs/cluster/`）。
- `STBL_PF_FAST`，经 cuBLAS 的预填（4 个文件里 21 处 cuBLAS 调用）。
- 检查点的派生副本（`ent`、`f11`、`f12`、`gdec`、`kc10`、`p7` 格式）。M1 不需要。
- 建立在 CUDA 虚拟内存调用上的功能（`cuMem*`，6 个文件里 63 处调用）。`STBL_DIRECT_SLOT` 是其中之一，默认关闭。

## 2. 本计划遵守的规则

| CONTRIBUTING 里的规则 | 本计划怎么做 |
|---|---|
| Same weights（权重不变） | Mac 读发布版的精确比特，在着色器里解码 MXFP4、MXFP8 和 E8M0。第一版移植不为 Metal 重新量化或重新打包。 |
| Existing kernels stay as they are（已有核函数保持原样） | 不编辑任何 `.cu` 核函数文件。Metal 核函数是它们旁边的新文件。主机端文件里带的设备代码，在 macOS 上用条件编译去掉（阶段 1 第 6 项）。 |
| Same output（输出不变） | Mac 没法在同一硬件上和 `main` 比。CONTRIBUTING 规定这时附上什么：只附本分支的原始数据。本计划自己加了两项检查：Metal 能不能给出与 CUDA 相同的比特（阶段 0 第 4 项），以及与技术报告第 5.6 节所述的官方实现做对比（第 7 节）。 |
| Not slower, same measurement（不更慢，测法不变） | CUDA 构建必须不变：维护者会把构建出的库与 `main` 的逐函数对比，`scripts/cmp_build.sh` 就是干这个的脚本。`stbl/metal/test_cuda_build.py` 在 Mac 上检查这个构建的输入没有变。macOS 上的速度检查有不用 root 的冷启动，也有了协议，还要等它的 issue（阶段 0 第 9 项）。 |
| No machine-specific numbers, nothing needs root（不写死与机器相关的数，不需要 root） | 缓存大小来自引擎载入时的测量。调过的常数要写明是在哪台 Mac 上调的。不改 `iogpu.wired_limit_mb`（设置 sysctl 要 root）。 |
| Model-specific code stays with its model（模型专有代码跟着模型走） | M1 的 Metal 核函数放在 `stbl/models/mistral_large5/`，共享的放在 `stbl/metal/`。 |
| No renames（不改名） | C 入口、选项、环境变量和日志行的名字都不变。macOS 的库是单独一个文件 `libstbl-metal.dylib`，由 `stbl/backends.py` 的后端表给出。 |
| New dependencies（新依赖） | Python 侧没有。构建需要 Xcode 的 Metal 工具链（第 9 节问题 4）。 |
| Clear errors（报错要清楚） | macOS 版 `doctor` 指出缺什么：Xcode、Metal 工具链、3.12 或更新的 Python。 |
| Documentation says only what was checked（文档只写检查过的） | 凡是计划，本文都写明是“计划”。 |

## 3. 实测结果

第 3 节的全部数据都在一台机器上测得：Apple M2 Max（12 个 CPU 核、30 个 GPU 核）、32 GiB 内存、macOS 26.6.2、16 KiB 的页、机器自带的 SSD、Xcode 27.2 及其 Metal 工具链（`xcrun metal --version` 输出 Apple metal version 32023.922）、Apple clang 21.0.0，以及 Homebrew 装的 Python 3.14.6。用来识别这样一台 Mac 的命令：

```sh
sw_vers
sysctl -n machdep.cpu.brand_string
sysctl -n hw.memsize
sysctl -n hw.pagesize
xcrun --find metal
xcrun metal --version
```

**没有跑过任何模型。** 这些是编译检查和微基准。探测程序都是用完即弃的，不在仓库里。每一行都写明数字是怎么测的，以便重测；阶段 0 会把设计所依赖的那几项变成留在仓库里的测试。这台 Mac 后来升级到 macOS 27.3.1，Xcode 不变：在新版本上测的数字都会注明，`stbl/metal` 的测试在两个版本上都通过。

### 3.1 这台 Mac 与 DGX Spark

| | DGX Spark（技术报告第 2.1 节） | 这台 Mac（为本计划实测） |
|---|---|---|
| 内存 | 121.7 GiB，CPU 与 GPU 共享 | 32 GiB，共享。Metal 的 `recommendedMaxWorkingSetSize` 为 24.96 GiB。 |
| SSD，读 2 MiB 的块 | 11.35 GiB/s：io_uring、`O_DIRECT`、16 个读在途，读 DeepSeek-V4.1-Flash-1017 最大的那个文件 | 6.2 GiB/s：带 `F_NOCACHE` 的 `pread`，4 到 32 个读在途，在一个 48 GiB 文件里随机偏移读（是内存的 1.5 倍，页缓存装不下），每档设置测 4 秒 |
| GPU 读内存 | 222.0 GiB/s：三块 2 GiB buffer 里的最好值（厂商标称 273 GB/s） | 344 GiB/s：一个对 4 GiB 共享 buffer 求和的核函数，6 次里最好的，按 GPU 时间戳（Apple 给 M2 Max 标的是 400 GB/s） |

所以这台 Mac 读 SSD 的速度约为 Spark 的 55%，读内存约为 155%。被 SSD 限制的引擎，在这里被限得更厉害。只测了这台 Mac 的 SSD 和 GPU。

### 3.2 Metal 报告了什么

| 属性 | 值 |
|---|---|
| 内存 | 统一内存。`recommendedMaxWorkingSetSize` 24.96 GiB。 |
| 单个 buffer 的上限（`maxBufferLength`） | 18.72 GiB |
| Threadgroup 内存（`maxThreadgroupMemoryLength`） | 32,768 字节 |
| 每个 threadgroup 的线程数 | 最多 1024 |
| SIMD-group 宽度（`threadExecutionWidth`） | 32 |
| GPU family | apple7、apple8、metal3、metal4。没有 apple9。 |
| `sysctl iogpu.wired_limit_mb` | 0（默认值） |

### 3.3 着色器语言接受了什么

每一项都是一个小核函数，在这台 Mac 上于运行时编译（`makeLibrary(source:)`）。某一行写“已运行”时，表示这个核函数还运行过，并且得到了预期的结果。

| 项 | 结果 |
|---|---|
| 离线构建：`xcrun -sdk macosx metal -std=metal3.1 -c kernel.metal -o kernel.air`，再 `xcrun -sdk macosx metallib kernel.air -o kernel.metallib` | 两条命令都按原样运行，并生成了库。 |
| 在程序既读不到 Xcode、也读不到 Command Line Tools 的情况下，运行时编译本移植的核函数（步骤 0.6，macOS 27.3.1） | 运行了。编译器是 macOS 的一个服务（`MTLCompilerService`），它只打开了 `/System` 和 `/usr` 下的文件。21 个文件里的 127 个核函数用 0.8 s；最早的一次没有这个限制，用 1.3 s。再次编译时从 macOS 保存的缓存里取，用 0.01 s。 |
| `bfloat` 的加载、转换与存储（Metal Shading Language 3.1） | 已编译 |
| 8 乘 8 的 `simdgroup_matrix`，元素类型为 `half`、`float`、`bfloat` | 已编译。元素为 `float` 时，乘积的各项一个接一个地用融合运算相加：`c = fma(a[k], b[k], c)`，k = 0、1、2……，在这台 Mac 上逐位如此（`metal/test_math.cpp`，步骤 4.3）；因子为 `half` 或 `bfloat`、和为 `float` 时也是这样（`metal/ops/matrix.metal`，步骤 5.3）。语言规范没有说这些函数怎样舍入，也没有把两个矩阵相加的函数：用 `thread_elements()`（只有 Metal 的头文件里有它）相加一次约 3 个周期，用与单位矩阵相乘来加则要 20 个（步骤 5.2）。 |
| `atomic<float>` 的 `fetch_add`；32 位 `atomic_fetch_max` | 已编译 |
| `simd_shuffle_xor`、`simd_shuffle_down`、`simd_broadcast`、`simd_ballot`、`simd_sum`、前缀和 | 已编译 |
| quad-group 的 4 个线程，用 `quad_broadcast` 互相传值（步骤 5.2，macOS 27.3.1） | 已运行。在这台 Mac 上，它们是一个 SIMD-group 里相邻的 4 个 lane，线程 q 就是 lane 4 n + q。语言规范没有这样说（4.1 版的 4.4.1 和 6.10.3 节）。各个乘积需要这一点，所以库在载入时先问 GPU（`metal/canary.metal`）。 |
| `fma`、`precise::exp`、`precise::tanh`、`precise::log`、`precise::sin`、`rsqrt` | 已编译 |
| `popcount`、`clz`、`ctz`、`reverse_bits`、`mulhi`、`extract_bits`；`half`；模板化的核函数；32,768 字节的 threadgroup 数组 | 已编译 |
| `#pragma METAL fp contract(off)`；`#pragma METAL fp math_mode(safe)`（语言 3.2）；`MTLCompileOptions.mathMode = .safe` 加 precise 函数 | 已编译 |
| 语言 4.0，带 `metal_tensor` 和 `MetalPerformancePrimitives` 头文件 | 只编译了 |
| 一个核函数，通过一张 64 位值的表读数据，这些值取自 `MTLBuffer.gpuAddress`，用 `reinterpret_cast<device const float*>(ulong)` 转成指针 | 已运行，对这些 buffer 调用了 `useResource` |
| 对 `atomic_ulong` 的 64 位 `atomic_fetch_max_explicit` | **编译不通过。** CUDA 源码里的 64 位原子操作只有对计数器的 `atomicAdd`（例如自检核函数的不一致计数）；64 位加没有试。 |

### 3.4 搬运权重：SSD、CPU 与 GPU

| 测了什么 | 结果 |
|---|---|
| 带 `F_NOCACHE` 的 `pread`，在那个 48 GiB 文件里随机偏移读 2 MiB | 4、8、16、32 个读在途：6.19 到 6.22 GiB/s。做步骤 1.3 时重测过，每次运行前先把这个文件的页从页缓存里清掉：1 个读在途 3.90，2 个 6.00，4 到 32 个 6.18 到 6.20。（第一次测的“2 个在途 3.91”其实是 1 个在途的数。） |
| 同样的读，但 buffer 地址或文件偏移不是 4 KiB 的倍数 | 带了 `F_NOCACHE` 也照样走页缓存：4 秒后文件有 9 GiB 以上在页缓存里。不超过 256 KiB 的读不会在那里留下什么，但硬盘会为它们读整个 16 KiB 的页：一行 256 字节要读 16.2 KiB，而读它所在的对齐的块只要 4.2。 |
| `MTLIOCommandQueue` 读进一块共享 buffer，同一个文件 | 7.3 到 8.9 GiB/s，**但它经过页缓存**：它跑完之后，对同一个文件的 `pread` 读到 8.0 GiB/s，而不是 6.2。它不能替代 `O_DIRECT`，本计划不用它。 |
| 用 `pread` 把 2 MiB 的块直接读进一块 1 GiB、用 `makeBuffer(bytesNoCopy:)` 包起来的匿名 `mmap` 区域 | CPU 算出的这些字节的校验和与 GPU 算出的相等。GPU 读到的就是 `pread` 写进去的，没有拷贝。 |
| 16 个 `pread` 读线程以 6.17 GiB/s 读一个冷的 48 GiB 文件，同时 GPU 核函数在流式读内存 | GPU 核函数：中位数 330 GiB/s，最好 336。比单独跑的 344 GiB/s 低约 4%。 |
| 一份固定的 GPU 工作，旁边有引擎的读和拷贝，或有自旋的 CPU 线程（步骤 5.4，macOS 27.3.1） | 最多慢 8%。 |
| 长时间预填时 GPU 的时钟，按芯片自己的计数器（IOReport；步骤 5.4，macOS 27.3.1，65 W 适配器） | 前 12 秒是 1398 MHz。之后，专家全部在缓存里时约 1300（32 W），同时还要读专家时 1160 到 1200（24 W）：同样的工作最多慢五分之一。 |
| 长时间解码时 GPU 的时钟：一次前向一个位置，专家全部在缓存里（步骤 0.9b，macOS 27.3.1） | 前 7 秒左右是 1398 MHz、20 W，一次前向 28 ms。之后 950 MHz，慢慢降到 850，11 W：31 到 32 ms。停 5 秒之后，GPU 保持 1398 MHz 4 到 5 秒；停 30 秒或 60 秒之后，又是 7 秒左右。 |
| 同样的解码，连续 4 分钟不停（步骤 0.9b，macOS 27.3.1） | 约 800 MHz 时一次前向 32 到 33 ms。2 分钟后，macOS 的热压力等级是 heavy。不到 3 分钟，时钟降到 450 到 700 MHz，一次前向 35 到 43 ms（重新开始后有 2 秒最多到 82）。电源管理芯片的传感器显示 77 °C。另一次运行，在跑了半小时测试之后，一次前向要 58 到 72 ms，而等级是 nominal；可见变慢时等级不一定会变。 |
| 绕过页缓存连续读一分钟：在 12.4 GiB 的文件里随机偏移读 2 MiB，8 个读在途（步骤 0.9b，macOS 27.3.1） | 共 358 GiB：前 5 秒 6.25 GiB/s，之后 5.9 到 6.0。 |
| 一个 checkpoint 里刚被别的程序读过的 4.1 GiB，再用 `F_NOCACHE` 读（步骤 0.9b，macOS 27.3.1） | 42.3 GiB/s：数据来自页缓存。载入一次模型之后（载入时不用 root 就会清掉页缓存里 checkpoint 的页，阶段 1 第 5 项），一页也不剩，同样的读又回到 6.1 GiB/s。 |

### 3.5 CPU 与 GPU 之间的往返

| 测了什么 | 结果 |
|---|---|
| 等一个很小的核函数，`waitUntilCompleted` | 中位数 138.6 µs（第 10 到第 90 百分位：110.9 到 214.9） |
| 同上，在 command buffer 的 `status` 上自旋 | 132.9 µs（119.2 到 158.4） |
| 同上，用 completion handler 加信号量 | 149.8 µs（120.3 到 211.0） |
| 同上，GPU 对一个 `MTLSharedEvent` 发信号，CPU 对它自旋 | 121.7 µs（99.0 到 146.7） |
| 这样一次往返的时间花在哪里（中位数，两次运行） | 133 到 140 µs：编码 4，提交 2，到 GPU 开始 68 到 72，在 GPU 上 9，到 CPU 看见 event 49 到 51 |
| 其他做法 | 用不保留引用的 command buffer：一样。Metal 4 的 queue（macOS 26）：97 到 99 µs；但用它跑模型的一整趟，用时与不用时相同（步骤 5.1）。预先提交 command buffer，再由 CPU 设的 event 放行：每步一个时 161 到 167 µs，所有步放在一个里时 132 到 133 |
| 一个 command buffer 里 1、25、100 个相互依赖的小核函数，再自旋 | 133、212、449 µs |
| 同一个串行 compute encoder 里相互依赖的 dispatch | 每个占 1.2 到 1.6 µs 的 GPU 时间和 0.10 到 0.17 µs 的 CPU 时间；1000 个共 1.5 到 1.7 ms |
| 2000 个小 command buffer 依次提交 | 每个 16 到 17 µs，含 CPU 的编码 |
| 一个核函数存下的值，在同一个 command buffer 里跟在它后面的核函数还在跑时，由 CPU 去读 | 要等那个核函数结束才可见：CPU 在 8112 µs 看到它，那是在一个 8 ms 的核函数之后，command buffer 在 8150 µs 结束。下面四行是中间夹一个 event，或换一个 command buffer 的情形。 |
| 同样的情形，值的后面是一个 8.0 ms 的核函数，三次运行、每次 60 轮，CPU 轮询内存 | 8.3 到 8.5 ms 后看到（中位数），从来不会在那个核函数还在跑时看到；60 轮里有 3 到 6 轮，最后一个值已经是新的，4096 个值里却还有旧的 |
| CPU 等一个 `MTLSharedEvent`，信号在同一个 command buffer 的两个 encoder 之间，值在它之前写，长核函数在它之后 | 每一轮的值都对。但 60 轮里只有 4 到 8 轮是在长核函数还在跑时看到信号的：中位数 8.3 到 8.4 ms |
| 信号是 command buffer 的最后一条命令，长核函数在紧接着提交的下一个里 | 每一轮的值都对，而且每一轮都是在长核函数还在跑时看到信号的：提交后 130 到 138 µs（中位数；第 90 百分位 294 到 570）。两个 command buffer 都先编码好再提交：128 到 133 µs |
| 40 层，每层 0.25 ms 的核函数，主机每层等一次、然后工作 20 µs（每次运行取 25 遍的中位数，三次运行） | 不等、全在一个 command buffer 里：每层 252 到 253 µs。信号在 command buffer 中间、到等待时才提交：480 到 490。在信号处提交一次、等待处再提交一次：420 到 423 |
| 一个核函数对 CPU 之后才写的标志自旋 | 10 次里只有 2 次看到了标志。其余几次一直跑到迭代上限（约 18 秒）。 |
| GPU 停顿一段时间（没有事可做）之后的一次启动（步骤 5.4，macOS 27.3.1） | 停顿不超过 0.5 ms 时，提交后 0.09 ms 开始。停顿 1 ms 以上时要 0.4 到 0.7 ms，因为 GPU 已经自己关掉了（芯片的计数器把这个状态叫 OFF）。停顿 3 ms 以上时，一个读 256 MiB 的核函数还要跑 1.0 到 1.6 ms，而不是 0.77 ms。 |
| 同样的情形，但停顿期间另一个 queue 里有一个核函数在跑，它只用一个线程计数 | 停顿多久都在 0.06 到 0.07 ms 后开始，并以全速运行。计数耗电 1.5 W。 |

引擎能依赖的是：CPU 与 GPU 之间一次往返花 0.12 到 0.21 ms，一个 command buffer 里的核函数每个花几微秒，而且任何一方都不能在工作进行时轮询对方的内存。CUDA 引擎在主机端等每一层的 router 分数（`stbl/core/moe_sched.cu` 里的 `cudaEventSynchronize(m->route_ev[il & 1])`），并在那里决定专家读哪些。这意味着每层至少一次往返。对一个 40 层的模型，仅这些数字就是每个 token 5 到 8 ms，除非 GPU 在这段时间里有别的事可做（阶段 5 第 1 项）。另外，主机在等 GPU 以外的东西（比如读盘）时，要让 GPU 有事可做，否则下一次启动会晚 0.4 ms。

### 3.6 一个 4 位解码核函数

一个对 MXFP4 权重（E2M1 编码，每 32 个一个 E8M0 缩放）的 GEMV：1,048,576 行，k = 4096，共 2.125 GiB，每行一个 SIMD-group，fp32 解码加 FMA。它的结果与 double 精度的 CPU 参考相比，相对误差约 2e-7。

| 核函数 | GiB/s |
|---|---|
| 访问模式相同的只读核函数（对字节求和） | 356 到 363 |
| 用查找表解码；用算术解码 | 131.4；131.3 |
| 每个 lane 有更多互不依赖的工作；所有 load 先发出 | 126.7；123.9 |
| 每个 SIMD-group 处理 2、4、8 行，共用激活 | 132 到 134 |
| threadgroup 内存里一张 256 项的表 | 133.1 |

每种变体都只读到 124 到 134 GiB/s，是只读核函数的 34% 到 37%。把解码循环原样移植，只能用到约三分之一的内存带宽。

**原因**是做步骤 3.1f 时找到的：一是解码，二是读激活。下面从第三个核函数起，每个都比前一个多一处改动，结果逐位相同。它们用 M1 的形状运行，每次启动 8 个专家，从 640 个（1 GiB）里轮流取，在 macOS 27.3.1 上按 GPU 的时钟计时：

| 核函数 | 4096 × 768，GiB/s | 768 × 4096，GiB/s |
|---|---|---|
| 只读编码和缩放 | 325 | 304 |
| M1 的 CUDA 核函数的形式：每行一个 SIMD-group，每个编码查一张 16 个值的表 | 88 | 110 |
| 一个字里的 8 个编码靠对整个字移位来解码，一次得到两个 | 140 | 155 |
| 再加上每行 8 个线程，也就是一个 SIMD-group 有 4 行：`stbl_ml5_xgemv` | 266 | 249 |

这种 GPU 的一个核每周期能做 128 次加法、`fma` 或按位运算，移位却只有 32 次（[metal-benchmarks](https://github.com/philipturner/metal-benchmarks)，这里没有测）。`metal/ops/common.h` 里的 `fp4x8()` 解 8 个编码用 7 次移位。fp32 的激活，字节数是一行编码的 8 倍：一个 SIMD-group 有 4 行时，它的 32 个线程一次只读激活的 8 处，而不是 32 处。最后一个核函数按 CUDA 核函数的顺序做加法，读的速度是只读核函数的 82%。一次算两列时读到 205 和 185 GiB/s。从步骤 5.2 起，一个 quad-group 的 4 个线程（它们的 4 行要读激活的同一些位置）各读四分之一，再传给其他线程。现在这个核函数读到 333 和 307 GiB/s，与只读的核函数一样快；两列时是 236 和 240。

### 3.7 macOS 上的主机端代码

这些是移植开始之前、在提交 8d9c3b3 上测的。之后的变化见阶段 1。

| 测了什么 | 结果 |
|---|---|
| `ent_decode.o`、`img_resize.o`、`gdec_cpu.o`、`entconv`、`entxconv`、`f12conv`、`f12resconv`，用 Makefile 的参数手工构建（包括 `-march=armv8-a+crc`，Makefile 在 arm64 上用它） | 7 个都编译通过，没有改动，没有任何诊断信息。`make` 本身没有运行。 |
| CONTRIBUTING 里的 20 个仅 CPU 的测试，在一个新建的虚拟环境里（`requirements.txt`、图片相关的包、`jinja2`） | 19 个通过。`test_mistral_images.py` 有一项检查失败：65 张图里有 26 张与官方的 BF16 像素值不逐位相等（报错信息只列前三张；网格相同），用的是 Pillow 12.3.0 和 opencv-python-headless 5.1.0。原因见阶段 1 第 7 项。两个测试需要联网（它们去 Hugging Face 查文件大小），两个需要 `jinja2`。 |
| `ctypes.CDLL` 加载一个名为 `libstbl.so` 的 dylib | 加载成功，一个探测函数返回了预期的值。链接器对它做了 ad hoc 签名。 |
| `stblarge doctor` | “this is Darwin; the engine runs on Linux (it reads the checkpoint through io_uring, a Linux interface), so nothing was checked”。退出状态 2。 |
| `stblarge list` | 运行了，输出“No models here”和它查找过的位置，退出状态 0。这台 Mac 上没有下载过任何模型；有模型时的情形没有试。 |
| Python | `/usr/bin/python3` 是 3.9.6。`pyproject.toml` 要求 3.12 或更新，所以 macOS 上安装需要另一个 Python（这里测的那个来自 Homebrew）。 |
| 用一个约 60 行的头文件声明 CUDA 类型后的主机端代码：`model.cu` 及其包含的文件，经 `clang++ -std=c++17 -fsyntax-only -x c++` | 194 个错误。93 个在 `core/pf_fast.cu`（cuBLAS，不在第一版移植里），28 个在 io_uring 读盘模块，26 个在派生存储（`ent_store.cu`、`gdec_store.cu`），8 个在 `models/mistral_large5/prefill.cu`，其余在 `row_table.cu`、`optlib.cu`、`moe_sched.cu`（`cudaEventRecordExternal`）、`calib.cu`、`engine_load.cu` 和另外几个。**只是语法检查：什么都没有构建或运行。** |
| 这类主机端文件的情况 | 130 个不是核函数文件的 `.cu` 文件里，112 个完全不含设备代码。 |

### 3.8 会被 macOS 停掉的 GPU 工作

显示器与它共用 GPU，macOS 会把妨碍显示的 command buffer 停掉：它以错误 `Impacting Interactivity`（`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`）结束。这里的核函数只做计算，每个 threadgroup 256 个线程。旁边有第二个进程，每 4 ms 提交一个很小的 command buffer，就像一个要画图的程序。每一格先写停掉了几个 command buffer，再写第二个进程等自己的 command buffer 最久等了多久。

| 一个 command buffer 的内容 | macOS 26.6.2 | macOS 27.3.1 |
|---|---|---|
| 一次 0.3 s 的启动，每个 threadgroup 1 ms | 4 个停了 0 个；2.8 ms | 3 个停了 0 个；4.2 ms |
| 50 次 10 ms 的启动，每个 threadgroup 1 ms | 3 个停了 0 个；3.5 ms | 2 个停了 0 个；5.1 ms |
| 一次 0.08 s 的启动，每个 threadgroup 3 ms | 8 个停了 0 个；7.0 ms | 30 个停了 0 个；12.1 ms |
| 一次 0.08 s 的启动，每个 threadgroup 10 ms | 8 个停了 0 个；15.0 ms | 30 个停了 0 个；19.0 ms |
| 一次 0.1 s 的启动，400 个 threadgroup，每个 30 ms | 6 个停了 0 个；34.0 ms | 5 个停了 1 个；25.0 ms |
| 一次 0.3 s 的启动，400 个 threadgroup，每个 100 ms | 2 个停了 2 个；42.0 ms | 2 个停了 0 个；91.5 ms |
| 一次 0.1 s 的启动，120 个 threadgroup，每个 100 ms，全部同时跑 | 3 个停了 0 个；2.0 ms | 2 个停了 0 个；2.3 ms |

一个 threadgroup 跑得越久，第二个进程等得越久。所以看来 GPU 只在 threadgroup 之间接手别的程序的工作，而 macOS 看的是这个等待，不是一次启动或一个 command buffer 有多长。同时跑的那 120 个 threadgroup 给另一个进程留了位置，没有被停。哪一次会被停，有一部分是偶然。

这次移植里 GPU 的第一次失败是另一种情形。在 26.6.2 上，一个乘积的 4 次启动把 2.8 MB 写到了输出 buffer 的末尾之后，15 个 command buffer 全部被停，最久的在 GPU 上跑了 0.9 s；写在 buffer 之内时一个都没有被停，用时 39 ms。在 27.3.1 上，同样的越界写没有任何影响：15 个都正常结束。

## 4. 引擎与 CUDA、与 Linux 的耦合

数字取自提交 8d9c3b3，范围是 `stbl/` 下 271 个已跟踪的 `.cu` 和 `.cuh` 文件。所用的模式就是传给 `grep -E` 的那个。

| 构造（模式） | 用法数 / 文件数 | 在 Metal 上 |
|---|---|---|
| 核函数（`__global__`） | 476 / 124（`ops/` 里 154 个，`mistral_large5` 里 39 个） | 用 Metal Shading Language 重写。这是工作量的主体。 |
| Tensor core 指令（`mma.sync` 60 / 33，`ldmatrix` 20 / 4）与 `cp.async`（90 / 17） | 在预填路径里 | 不翻译。Metal 有 `simdgroup_matrix`，没有异步拷贝，所以这些核函数要重新设计（阶段 5）。 |
| Warp shuffle（`__shfl*_sync`） | 235 / 61 | `simd_shuffle*`、`simd_sum`、`simd_ballot` |
| 原子操作（`atomicAdd`、`atomicMin`、`atomicMax` 等） | 61 / 30 | Metal 原子操作。64 位的用法是对计数器的 `atomicAdd`；64 位加没有试（第 3.3 节）。 |
| 显式舍入（`__fadd_rn`、`__fmul_rn`、`__fmaf_rn`、`__fdiv_rn`、`__fsqrt_rn`、`__frcp_rn`） | 1317 / 89 | `fma` 与 precise 函数，配 `fp contract(off)` 和 safe math |
| Programmatic dependent launch（`cudaGridDependencySynchronize`、`cudaTriggerProgrammaticLaunchCompletion`、`cudaLaunchAttributeProgrammaticStreamSerialization`） | 4 处调用，在 `ops/common.cuh` 和另一个文件里 | 普通的 dispatch。`STBL_PDL=0` 已经能把它关掉。 |
| CUDA graph（`cudaGraph*`）与 `cuStreamWriteValue32` | 4 / 2 和 8 / 3 | 不用 graph。`STBL_GRAPH=0` 已经是普通启动，而且一次 dispatch 很便宜（第 3.5 节）。 |
| 动态共享内存（`extern __shared__` 68 / 45，`cudaFuncSetAttribute` 39 / 19） | | 这里测到的上限是每个 threadgroup 32 KiB（阶段 0 第 8 项）。 |
| Runtime（`cudaMalloc` 129 / 49，`cudaMallocHost` 45 / 24，`cudaMemcpyAsync` 253 / 72，`cudaStreamSynchronize` 122 / 55） | | shim（第 5.3 节） |
| cuBLAS（21 处调用 / 4 个文件），`cuMem*`（63 / 6） | | 不在第一版移植里 |

与 Linux 的耦合：`stbl/core`、`stbl/ops`、`stbl/model.cu` 和 `stbl/models/mistral_large5` 下，提到 io_uring（22 个文件）、`O_DIRECT`（10）、`/proc/`（8）、`MemAvailable`（8）、`posix_fadvise`（6）、`cpu_set_t`（5）、`MAP_POPULATE`（1）和 `STATX_DIOALIGN`（1）的文件。Python 里有 `doctor.py`（只支持 Linux）、`run.py`（`RLIMIT_MEMLOCK`，以及 `nvcc` 和 `CUDA_HOME` 的提示）、`serve.py`（`/proc/self/status`）和 `scripts/bench_suite.py`（`/proc/uptime`、boot id、`/proc/buddyinfo`）。`vision_mem.py` 已经有不依赖 `/proc` 的后备路径。

有一个事实让这个计划成为可能。recipe 用到的每个核函数，都是 `kernels.h` 里的一个 C 函数，参数是裸指针和一个 stream，例如 `stbl_ml5_mx_gemv(y, W, E, x, rows, k, n, m->st)`。这条线以下是 CUDA；以上是主机端 C++：专家缓存、逐出、预取和调度器。

## 5. 策略

### 5.1 决定

**保留引擎的主机端代码，把 Metal 放到它下面。** 要变的是三层，它们之上的一切不变。

```
Python：run、serve、doctor、list           doctor、run、serve 里加少量 macOS 分支
   |  ctypes，stbl/stbl.h
libstbl-metal.dylib、libstbl.metallib
   |- 引擎的主机端代码                      不变：stbl/core/*.cu、models/*/recipe.cu、model.cu
   |      在 macOS 上当 C++ 编译，对着
   |- Metal 上的 CUDA runtime shim          新增：stbl/metal/
   |- kernels.h 的核函数入口                新增：同样的 C 函数，用 Metal Shading Language 写
   |- 读盘模块的系统调用                    新增：io_uring 的三个调用，由 pread 线程池来做
```

专家缓存、逐出、预取、调度器和加载器都在 `stbl/core/` 里：114 个文件，约 23,400 行。在这些 C 函数之下做移植，这些代码就只保留一份。

### 5.2 备选方案

| 方案 | 为什么不选 |
|---|---|
| A. 在引擎里做一层后端接口，CUDA 代码放在接口后面 | 它几乎要改动 `stbl/core/` 的每个文件和每个 recipe：这些正是 `scripts/cmp_build.sh` 要对比的文件，也违反“Existing kernels stay as they are”这条规则。 |
| B. 另写一个 Metal 引擎 | 缓存、逐出、预取和调度都要再写一遍。两份代码会越走越远。 |
| C. 在 C 函数之下用 shim 加 Metal 核函数（选这个） | 主机端代码共用。代价是一个 runtime shim 和核函数的重写。 |
| D. 用 MLX、ggml 或 llama.cpp 作为计算后端 | 它会引入一个很大的依赖，并把算术放进别人的核函数里，于是精确性的论证和技术报告第 5.6 节的对比，说的都是那些核函数。 |
| E. 用工具翻译 `.cu` 核函数 | 没有试。这些核函数是围绕 Metal 里没有对应物的指令写的（`mma.sync`、`cp.async`、分块缩放的 FP4 和 FP8 MMA），翻译到头来还是重写。 |

### 5.3 各个部分

**macOS 上的主机端代码。** 主机端的 `.cu` 文件按 C++ 编译（`-x c++`），头文件换成 shim 的，它们代替 `cuda_runtime.h`、`cuda.h`、`cuda_bf16.h` 和 `cuda_fp8.h`。shim 不定义设备内建变量和函数（`threadIdx`、`__shfl_sync` 等）：留在主机端文件里的设备代码会编译失败，不会悄悄地在 CPU 上跑起来。M1 的路径上有三个主机端文件含设备代码：`core/leaf.cu`（3 个核函数）、`core/sample.cu`（4 个）和 `models/mistral_large5/prefill.cu`（1 个核函数、2 处启动）。按它们的头部注释，`leaf.cu` 是验证前向里草稿头的次优候选，`sample.cu` 是 `serve.py` 的 Sampler 在 GPU 上做的采样，`prefill.cu` 是逐层预填，所以它们的 Metal 核函数跟着各自服务的功能一起做（阶段 3 和阶段 4）。`core/pf_fast.cu` 和 `models/mistral_large5/prefill_fast.cu`（cuBLAS）不在第一版移植里。

**内存与指针**（`metal/mem_runtime.mm`）。每次分配都是一块共享的 `MTLBuffer`，大小是 16 KiB 页的整数倍。引擎手里的设备指针是这块 buffer 的 GPU 地址（`gpuAddress` 加偏移）；核函数把它当 64 位值收下，当作指针使用（第 3.3 节：这个跑通了）。锁页主机内存（`cudaMallocHost`）是进程自己的内存，外面包一块 buffer（`bytesNoCopy`），引擎手里拿的是它的 CPU 地址。它位于一段专用的地址范围（从 2^44 开始），这样锁页指针不会被当成设备指针：GPU 地址只是一个数，CPU 指针也可能取到同样的值。两张表，每页一项，不加锁就能查到任一种地址在另一侧的地址。`launch()` 用它们把锁页指针换成 GPU 地址，因为引擎把 `route_h` 直接传给核函数；指向其他内存的指针会被拒绝，因为 GPU 自己不会报告（阶段 0 第 1 项）。所有 buffer 都在同一个 `MTLResidencySet` 里，每个 queue 都用它。`cudaMemcpy` 和 `cudaMemset` 就是 `memcpy` 和 `memset`。专家缓存是一整块共享 buffer：heap 和 buffer 一样受 `maxBufferLength` 限制，而包住同一段 `mmap` 内存的两块 buffer，在 GPU 上地址不连续（阶段 0 第 1 项）。读盘模块通过这块 buffer 的 CPU 指针往槽里填。

**stream、event 与 graph**（`metal/stream.mm`）。一个 stream 是一个 command queue，最多带一个打开着的 command buffer，其中有一个打开着的串行 compute encoder，各次启动在里面按顺序执行。核函数按地址访问的内存，Metal 不会跟踪，所以用一个 fence 让每个 encoder 排在上一个之后。`cudaEventRecord` 用这个 stream 的 `MTLSharedEvent` 的信号结束 command buffer 并提交它，因为放在中间的信号，主机看到得太晚（第 3.5 节）；`cudaStreamSynchronize` 和 `cudaStreamQuery` 也会提交，一个 command buffer 里的第 64 次启动也会，因为预填在两次同步之间有几百次启动。主机等一个 event 时（`cudaEventSynchronize`），排在它的 record 之后的启动也会提交，这样 GPU 在等待期间就能做它们（阶段 5 第 1 项）。引擎在等读盘时会反复调用 `mtl_host_waits`：它把到目前为止的启动提交出去；GPU 没有事可做时，它让 GPU 的一个线程计数，使 GPU 不会自己关掉（第 3.5 节）。主机的等待是自旋，这是测过的几种等法里最快的（第 3.5 节），3 ms 之后改为睡一会儿看一次。`cudaStreamWaitEvent` 编码一个 wait。如果 stream 上没有在途的工作，拷贝和填充就是 `memcpy` 和 `memset`，所以只做拷贝的读盘 stream 从不用到 Metal。如果前面有工作，它们是排在 stream 顺序里的小核函数（`metal/runtime.metal`），`cuStreamWriteValue32` 也是；拷贝到可换页内存，或从可换页内存拷贝超过 4,080 字节，会先等 stream 做完。每个 stream 还有一块自己的内存，同一次调用的几次启动用它来传递中间值（`mtl_scratch`）。一个 command buffer 失败时，所有等待都会结束，之后的每个调用都返回 `cudaErrorLaunchFailure`，它的文字会列出其中的核函数。CUDA graph 关闭（`STBL_GRAPH=0`），programmatic dependent launch 也关闭（`STBL_PDL=0`）。

**核函数。** `kernels.h` 里的每个 C 函数得到一个 Metal 核函数（`.metal`）和一个 launcher（`.mm`，因为 CUDA 库会收进 `models/*/` 里的每个 `.cpp`）。launcher 用与 CUDA 版相同的参数调用 `launch()`（`metal/launch.h`），只是把 `__global__` 函数换成核函数的名字。核函数把这些参数当作一个结构体的成员收下。没有哪个编译器会比较这两边，写错了也只会得到错误的数值，所以核函数第一次启动时，会拿它们与库对这个结构体的描述（Metal 的反射）对照：参数的个数、位置和类型，以及每个指针指向什么。每个指针都要查表，按值传入的结构体里的也一样。模板变成显式的 Metal 实例化，各有自己的名字。库在离线时构建（`xcrun metal`，再 `metallib`；第 3.3 节），引擎载入时读入。源文件用 `fp contract(off)` 和 safe math 编译，因为 Metal 默认是 fast math，不带这些参数构建的核函数会悄悄改变舍入，不会有任何报错。一个 canary 核函数——它的结果在 contraction 或 fast math 下会变——负责守住这些参数（第 7 节）。

**读盘模块。** 就是引擎自己的 `core/io_uring.cu`，没有改动。它用三个系统调用（`io_uring_setup`、`io_uring_enter`、`io_uring_register`），`metal/reader.cpp` 提供它们：环放在共享内存里，布局与内核的一样；全进程共用一个线程池，对每个提交项调用 `pread`。所以队列、预取的提升和各种计数都与 Linux 上的相同，也没有第二套循环要跟着改。检查点用 `F_NOCACHE` 打开，它相当于 macOS 的 `O_DIRECT`。在途读数沿用引擎默认的 16，但其中的预取最多 4 个，而不是 8 个（`STBL_URING_PF`；阶段 5 第 4 项）。

**内存估算。** 引擎按 `/proc/meminfo` 里的 `MemAvailable` 定专家缓存的大小。macOS 没有 `/proc`；引擎会打开的那三个文件，由 `metal/proc.cpp` 用 macOS 自己的计数器写出来。除此之外缓存大小还受什么限制，见第 5.4 节。

**Python。** `doctor`、`run`、`serve` 加 macOS 分支，用哪个库由 `stbl/backends.py` 选。`make` 有一个 Darwin 分支；Linux 的规则不动。

### 5.4 它占多少内存，怎么限制

Apple 芯片上 CPU 与 GPU 共用一块内存，所以引擎用的内存，就是它在两边占用的总和。本节写下两件事：CUDA 引擎现在受什么限制，以及计划在 Mac 上怎么做。

**现在，在 Linux 上。** 读自 `stbl/core/engine_load.cu`、`stbl/run.py`、`stbl/serve.py` 和 README；选项在这台 Mac 上用 `--help` 核对过。这里没有任何测量。引擎先分配常驻权重、它自己的 buffer，以及 `--ctx` 对应的 KV 与状态 buffer。专家缓存拿到的是这时可用的内存（`MemAvailable`）减去一份留白：默认是 4 GiB 加每个位置 4 KiB（`--ctx` 个位置），在 `stblarge run` 默认的 32,768 下约 4.1 GiB。缓存不会做得比它能填满的更大（`cache_cap`）。`stblarge run` 默认不再多留，所以它取能放下的最大缓存；`stblarge serve` 默认一共留出 15 GiB 空闲。

| 选项 | 限制什么 |
|---|---|
| `--reserve GIB`（`run`、`serve`） | 在留白之外再多留这么多内存。README 说答案不变。 |
| `--headroom GIB`（`serve`） | 取代引擎自己的留白；`--reserve` 加在它上面。 |
| `--cache-max-gib GIB`（`serve`） | 专家缓存的上限。`run` 没有这个选项；引擎读环境变量 `STBL_CACHE_MAX_GIB`，`serve` 用这个选项来设它。 |
| `--ctx N` | 缓存定大小之前就分配好的 KV 与状态 buffer。 |
| `--session-budget-gib GIB`（`serve`） | 留给其他对话已存状态的主机内存（默认 2）。 |

没有任何选项能限制常驻权重和固定的 buffer：它们是模型至少需要的内存。

**在 Mac 上**，选项和变量都一样，`engine_load.cu` 里定缓存大小的那一块也保留，只加了一行带条件编译的代码。缓存拿到三个数里最小的（`metal/mem_runtime.mm` 的 `mtl_cache_memory`）：

- 系统可用的内存减去留白。可用的内存是空闲页、文件页和 purgeable 页之和，与 Linux 上的含义一致（关于它们测了什么，见阶段 0 第 10 项）；
- Metal 的工作集（测的这台 Mac 上是 24.96 GiB，第 3.2 节）减去引擎已经占用的，再减去 1.5 GiB，留给缓存之后才分配的 buffer，还要减去 `--reserve`、`run` 和 `serve` 在引擎自己的留白之外要求空出的内存，最多 5 GiB。文本只用其中很少一点：步骤 3.4 的小模型在缓存之后只分配 58 MiB，与 `--ctx` 无关；换成 M1 的词表，引擎分配 78 MiB，带草稿头时是 79，草稿头自己的 buffer 在缓存之前就有了（步骤 4.2）。其余的留给图片。M1 的视觉塔在第一张图到来时打开，占 3.11 GiB，编码时最多再占 0.3 GiB（步骤 4.3）。缓存是一整块 buffer，借不出内存，所以没有这些空间时，图片会被拒绝；
- Metal 单个 buffer 的上限（这台 Mac 上是 18.72 GiB），因为缓存是一整块 buffer。

载入时会打印一行，写出这几个数。此外：

- shim 对每一块 buffer 计数，设备的和锁页的都算。一次会超出工作集的分配，会带着点明该改哪些选项的信息失败（`stbl/test_metal_budget.py`）。
- 用户要抬高工作集，只能靠一个要 root 的系统设置，`iogpu.wired_limit_mb`（测的这台 Mac 上是 0，即默认值）。引擎不改它。Metal 的工作集是否跟着它变，没有测。
- 这些选项必须只改变速度，不改变输出，像 README 对 `--reserve` 说的那样。第 7 节在 Mac 上检查这一点。
- 逐层预填运行时，它的 buffer 从专家缓存里借，最多借四分之一。在 Mac 上，一趟只处理放得下的那么多位置（阶段 3 第 3 项）。它读进来的专家所用的槽，在 CUDA 上也最多占缓存的四分之一，在这里最多占一半（阶段 5 第 4 项）。

缓存小了，每个 token 就要从 SSD 多读一些专家，速度会下降。每个没命中缓存的专家，读起来也比在 DGX Spark 上慢：测的这块 SSD 读 6.2 GiB/s，Spark 的是 11.35 GiB/s（第 3.1 节）。用一个与 M1 一样大、权重随机的检查点时，缓存放下 12 到 21% 的专家，一个 token 用 77 到 100 ms（阶段 5 第 4 项；从步骤 5.1 起少约 5 ms）；没有专家未命中时是 28 ms（阶段 5 第 1 项）。macOS 上 `run` 默认留多少空闲，是要问维护者的问题（第 9 节问题 8）：按现在的 4.1 GiB，测的这台 Mac 内存压力一直正常；只留 3 GiB 时，有一次变成了警告。

## 6. 各阶段

### 阶段 0：把待决的问题定下来（M）

每一项包括：一个会改变设计的问题、回答它的办法，以及什么情况下算做完。

1. **指针与驻留。** 第 5.3 节的模型，能不能配合约 25 GiB 的缓存、每块最大 18.72 GiB 的 buffer 工作？一个 command buffer 通过 `useResource` 或 residency set 能用多少个 buffer？读主机端建好的指针表的核函数（分组的专家核函数），怎么把 GPU 地址放进这些表里？测的这台 32 GiB 的 Mac 必须保持在工作集（24.96 GiB）以下，所以更大的测试要用内存更大的 Mac。*完成标志：* 一个测试，用 M1 载入时会用的 buffer 个数和大小来做这件事。**已有答案**，只差缓存大于这台 Mac 的工作集的情形：
   - 20 GiB 及以上的 heap 都被拒绝，所以靠 heap 绕不过 `maxBufferLength`，缓存就是一整块、不超过这个大小的 buffer。（同一个 placement heap 里的两块 buffer，在 CPU 和 GPU 上的地址都是连续的，一个核函数用一个指针从一块走进了另一块。包住同一段 `mmap` 前后两半的两块 buffer，在 GPU 上中间隔了 32 KiB。）
   - queue 上的一个 residency set 放下了 64,000 块 16 KiB 的 buffer，一个核函数通过地址表从每一块里读了一个字。往集合里再加一块约 2 µs。一个小 command buffer 的往返时间与集合大小无关。
   - buffer 在用到之前不占内存，而第一个 command buffer 会用到集合里的全部 buffer：写过的 4 GiB 用 0.08 到 0.13 s 变为驻留（三次），从没写过的 4 GiB 用 0.17 到 0.71 s（四次）。所以缓存会一次占满它的大小，与 CUDA 上的 `cudaMalloc` 一样。
   - 最后一次工作之后 2 到 5 秒之间，macOS 会解除这些内存的驻留。下一个 command buffer 为 4 GiB 用了 0.08 到 0.10 s。一次停顿只付一次这个代价，不做处理。
   - **地址错了不会报错。** 核函数读或写一个没有 buffer 的地址，照样完成而没有错误：读到 0，写被丢弃。Metal 的着色器验证（`MTL_SHADER_VALIDATION=1`）报告了地址 16，但没有报告一段未使用范围里的地址。所以每次启动都检查每个指针。（见过一次例外，只在 macOS 26.6.2 上：3.8 节。）这项检查看不出核函数从那里出发会走多远；测试的输出内存两侧各留一段空白，越界会在那里显出来。
   - 16 KiB 及以上的 buffer 独占自己的页；更小的会共用一页，所以 shim 不做更小的。GPU 读进程自己的内存（`bytesNoCopy`）与读 Metal 自己的一样快，343 到 347 GiB/s。

   测试是 `metal/test_memory.cpp`：两种内存的随机分配，最多同时 310 块，每一步都从两侧互相查找，并由 8 个线程同时使用。
2. **CPU 能看到什么，什么时候看到。** 引擎每层的模式是：router 分数写到主机可见的内存，记录一个 event，主机等待并决定要读哪些，GPU 则接着做排在 event 后面的共享专家。要测的是：流里后面的工作仍在运行时，CPU 看到 event 之后，event 信号之前写的数据是否可见——信号放在两个 encoder 之间、放在两个 command buffer 之间，两种情况都测；并测出在每个这样的 event 处结束 command buffer 的开销。*完成标志：* shim 在 `cudaEventRecord` 处遵守的规则，以及它每层的开销。**已有答案**（第 3.5 节）：每一种信号之后数据都是对的，但只有放在 command buffer 末尾的信号来得及时。规则是：record 把信号编码成这个 command buffer 的最后一条命令，并提交它。开销：每层 0.15 ms，即测得的 0.17 ms 减去主机自己工作的 0.02 ms。
3. **每层的往返。** 每层至少 0.12 到 0.21 ms（第 3.5 节）。第一版移植接受它，还是值得先做一个 GPU 端的专家缓存查找（一层的专家全在缓存里时，不需要主机端这一步）？*完成标志：* 每秒 token 数的一个上限，在这里写成由实测数字推出的算式（往返次数，以及每个 token 读的字节数除以 6.2 GiB/s），再加上这个决定。**已有答案：** 第一版移植接受它。M1 的 72 个 block 里有 28 个带被选中的专家，所以一个 token 有 28 次往返；按每次 0.148 ms（第 2 项）是 4.1 ms。一个专家是 3,342,336 字节，一个 token 的 280 个是 0.87 GiB，一个都不在缓存里时按 6.2 GiB/s 要读 141 ms：每百分之一的未命中是 1.41 ms。所以只算往返和读盘，未命中率为百分之 m 时，每秒最多 1000 / (4.1 + 1.41 m) 个 token：m 为 100 时 6.9，20 时 31，10 时 55。往返的开销相当于百分之三的未命中，而 GPU 端的查找只能在某一层的 10 个专家全在缓存里时省掉它。Metal 4 的 queue 让一次往返短约 35 µs（第 3.5 节）。两者都留给了阶段 5，结果都用不上：从步骤 5.1 起，GPU 在往返期间有事可做。
4. **Metal 在哪些地方给出与 CUDA 相同的比特。** M1 的核函数把每个求和的顺序按 lane 逐个固定下来。`kernels_ml5_mx.cu` 里的注释说：一个 warp 的第 l 个 lane，沿 i = l、l + 32、… 做 FMA 链，然后 warp 做 xor 蝶形归约，步长 16、8、4、2、1。这块 GPU 上的 SIMD-group 同样是 32 个 lane 宽，而且 `simd_shuffle_xor` 编译通过了，所以同样的顺序可以用 Metal 写出来。只用 IEEE 运算（加、乘、`fma`、正确舍入的除法与平方根、类型转换）的核函数，就可以给出与它的 CUDA 对应版本相同的比特。不要求两边一致的，是库函数：M1 的核函数文件里 `expf` 调了 10 次，`rsqrtf` 7 次，`exp2f` 3 次，`tanhf` 2 次，`log1pf` 1 次，而这次构建用到的共享 ops 里 `expf` 29 次，`rsqrtf` 6 次，`exp2f` 4 次（源码里的调用处数）。Makefile 没有用 fast math，所以 CUDA 这边用的是精确版的库。CUDA 核函数里写了乘和加而没用显式内建函数的地方，编译器可能把它们融合了；DGX Spark 构建的 SASS 能说明它有没有融合（`scripts/cmp_build.sh` 已经会读 SASS）。把每个这样的函数，用同样的输入在 DGX Spark 和 Mac 上各跑一遍（在能把函数单独拿出来的地方，对 2^32 个 float 全部跑），然后比较。*完成标志：* 下面两种结果之一，都写在这里。对 M1 调的每个函数，比特都一致：移植就以 DGX Spark 上 `main` 的 token 为目标，直接检查“Same output”。不一致：Mac 版本有自己的输出，对照官方实现检查（第 7 节），并把有差异的函数列在这里。**目前：** 两边的库函数是不同的函数。CUDA 的文档（[Mathematical Functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)）允许 `expf`、`tanhf` 和 `rsqrtf` 有 2 个末位单位的误差，`log1pf` 有 1 个，所以它们不一定给出最近的值，给出的是哪一个只有 DGX Spark 能说明。Metal 的规范允许 `exp` 差 4 个单位、`tanh` 差 5 个。所以 Metal 核函数用自己的函数，只由 IEEE 运算组成（`metal/ops/math.h`）：它们的比特不随 Mac 而变，CPU 也能算出同样的比特。IEEE 运算在测过的这台 Mac 上确实给出最近的值（`metal/test_math.cpp`：平方根、`rsqrt`、`1 / x` 和 `x / 448` 对全部 2^32 个 float；`+ - * /` 和 `fma` 各对 1 亿个数）。其中还剩一处差别：这块 GPU 把小于 2^-126 的数当作 0，而 CUDA 默认保留它们（家族 apple11 的 GPU 也可能保留：见第 6 项）。同一份文档还说，`nvcc` 默认会把乘和加融合，所以 CUDA 核函数依赖这一点的地方，Metal 核函数写成 `fma`。
5. **4 位解码核函数。** 见第 3.6 节。可以试的：在结果仍然精确的地方用打包的算术（一个 E2M1 值与一个 E4M3 值的乘积最多 6 位有效数字，所以在 `half` 里是精确的）、每个值更少的指令、在一步的各个位置上用 `simdgroup_matrix`（`kMaxPos` 是 8）、每个 threadgroup 处理更多行，以及 Xcode 里的 GPU 计数器。*完成标志：* 一个达到只读核函数 70% 或更高的核函数（这是建议的门槛），或者能解释这个上限的计数器数据。**已有答案**（3.6 节）：被选中的专家的乘积读到 82%，从步骤 5.2 起与只读的核函数一样快。它解一个编码用的移位更少，而且一个 SIMD-group 有 4 行，共用读到的激活。
6. **版本。** 最低的 macOS、Xcode 和 Metal 语言版本，以及最低的 Apple GPU family（这台 Mac 有 apple7 和 apple8）。在只装了 Command Line Tools 的 Mac 上，`makeLibrary(source:)` 能不能用？如果能，构建里就可以不要 Xcode（第 9 节问题 4）。*完成标志：* 写明的最低版本，以及在这个版本上跑过的测试。**已有答案**，依据是各个编译器接受什么，以及苹果的表格；只差测试：手头没有装着更旧的 macOS 或用其他芯片的 Mac。
   - **macOS 15**，因为要用 residency set（`MTLResidencySet`）。Makefile 按它编译主机端代码，用了更新的调用又没有加判断时会报错；按 macOS 14 编译时，residency set 就会报错。`doctor` 不接受更旧的 macOS。
   - **着色器语言 3.1**（macOS 14）。核函数用到 `bfloat`，以及不作为函数参数的内建值。用 3.0 时，21 个文件里有 19 个编译不过。
   - **GPU 家族 apple7**，M1 就是，所以每台 Apple 芯片的 Mac 都够。按苹果的[功能表](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)（2026 年 10 月 23 日版），SIMD-group 内的求和与矩阵乘积需要它，核函数用到的其他功能都不需要更新的家族。虚拟机的 GPU 可能不够，所以引擎启动时会询问 GPU。表里没写的两件事，引擎也会问：quad-group 的线程怎么编号（阶段 5 第 2 项），以及矩阵怎么舍入（阶段 5 第 3 项）。
   - **表里还有一处差别：** 家族 apple11（M6）的 GPU 支持小于 2^-126 的 float32 数，而测的这台 Mac 把它们当作 0。在那种 GPU 上，结果的比特可能不同，`metal/test_math.cpp` 会报告出来。
   - **Xcode 16** 是第一个带 macOS 15 SDK 的版本，见[苹果的列表](https://developer.apple.com/support/xcode/)。试过的是 27.2。从 Xcode 26 起，Metal 编译器要单独下载（`xcodebuild -downloadComponent MetalToolchain`），Command Line Tools 里没有它。`doctor` 会说明该装什么。
   - **不用 Xcode。** `makeLibrary(source:)` 既不需要 Xcode，也不需要 Command Line Tools（第 3.3 节）。用这样编译的核函数，核函数的测试和引擎的测试都通过了，所以比特是相同的；库的其余部分只用 Command Line Tools 就能构建。所以移植可以不要 Xcode；要不要这样做，是第 9 节的问题 4。
7. **GPU 时间上限。** 一个 command buffer 最长能跑多久，macOS 才会把它停掉；显示器与它共用 GPU。它决定预填怎么切分。*完成标志：* 实测的最长安全时长，以及切分的规则。**已有答案**（3.8 节）：command buffer 的长短没有影响，最长试到 0.5 s。要紧的是一个 threadgroup 跑多久：10 ms 以内，88 个 command buffer 一个都没有被停；400 个 threadgroup、每个 30 或 100 ms 时，15 个停了 3 个。规则：一个 threadgroup 最多跑 3 ms，这样显示器等得也短。所以，如果一个核函数的线程要逐个走过预填的各个位置（Gated DeltaProduct 的核函数就是这样），一次启动里的位置数就不能超过这段时间能走完的数目。预填本来就按每块 256 个位置工作（`STBL_PF_SUB`）；这合乎规则：那些核函数里最长的一次启动是 256 个位置的递推，总共才 0.72 ms（步骤 3.1d，在 macOS 27.3.1 上）。出于同样的原因，视觉塔的注意力一次启动最多用 4,096 个 key（步骤 4.3）。
8. **Threadgroup 内存。** 把 M1 路径上的核函数请求的动态共享内存列出来（`ops/prefill_xsum.cu`、`ops/expert_cols.cu`、`kernels_ml5.cu`、`kernels_ml5_pf.cu`、`kernels_vision.cu` 等里的 `cudaFuncSetAttribute` 调用处），与 32 KiB 对照。*完成标志：* 需要换一种布局的那些核函数。**已有答案：** M1 的一次运行会启动的核函数里，有 6 个用到的超过 32 KiB。CUDA 的数字从源码读出，包括静态数组；Metal 的数字是构建好的 pipeline 报告的。

   | 核函数 | 放在里面的东西 | 字节 | 在 Metal 上 |
   |---|---|---|---|
   | `k_gemv_wv`：4096 行及以上、2 到 8 列的 BF16 乘积 | 权重 | 36,864 | 不用（步骤 3.1c） |
   | `k_xpf`：预填里专家的乘积 | 激活 | 36,928 | 不用（步骤 3.1g） |
   | `k_attn_mh`：预填里的注意力，一次 4 个头 | 概率、query、选中的行号 | 45,184 | 用解码的核函数：32 个 key、16 个头，24,576 字节（步骤 5.2） |
   | `k_idx_score_t`：预填里 indexer 的分数 | key 和 query | 67,584 | 8 个 key、8 个位置的和：1,024 字节（步骤 5.2） |
   | `mv_attn`：图像塔的注意力 | key 和 value，各两块 | 69,632 | 64 个 query 和 32 个 key，每次各 16 个值，以及它们的分数：16,384 字节 |
   | `mv_gemm`：图像塔的乘积 | 权重和激活，各三级、每级 32 个值 | 92,160 | 一级，16 个值：8,192 字节 |

   没有一个结果取决于这些内存。里面放的是输入的副本，为的是每个输入只读一次或提前读；`k_attn_mh` 里还有 4 个头而不是一个头的概率。所以用得更少的核函数也能给出同样的比特，处理文本的几个就是这样。图像塔的两个按自己的顺序相加，但不是因为内存不够，而是因为 CUDA 的 tensor core 按什么顺序相加并不清楚（步骤 4.3）。`ops/prefill_xsum.cu` 和 `ops/expert_cols.cu` 里的调用处不在 M1 的路径上，因为它的专家有自己的核函数。
9. **参考数据与速度协议。** (a) M1 的官方实现要在一台装得下这个模型的机器上跑。有 DGX Spark 的人，对每个 prompt 把它跑两次（官方跑一次，官方再跑一次，如技术报告第 5.6 节所要求），并用同样的 prompt 跑 `main`。(b) macOS 上速度检查的冷启动协议需要开一个 issue（CONTRIBUTING，“Same measurement”）。*完成标志：* 参考文件，以及这个 issue。**(b) 的协议已写好**（步骤 0.9b），是一个提议：issue 还没有发，维护者也还没有答复。

   冷启动与 DGX Spark 上的相同，不用 root。`scripts/bench_suite.py` 让每个样本单独用一个进程，专家缓存从空开始，引擎读专家时绕过页缓存。如果别的程序在页缓存里留下了 checkpoint 的页，这样的读会直接从内存得到数据；但每次载入都会先清掉这些页（第 3.4 节），所以不需要 `purge`。这个脚本、13 个样本、它们的长度、计时的范围和平均的算法都不变。（issue 草稿里的命令已在这台 Mac 上用小 checkpoint 运行过。）Mac 上要另外做的事如下，数字是在 M2 Max、macOS 27.3.1 上用随机权重测的：
   - **构建之后、更新 macOS 之后，先跑一个样本，它的数字不要。** 一个核函数第一次使用时，macOS 要为 GPU 编译它，并保存结果。用步骤 3.4 的小 checkpoint，构建后第一次运行的预填用了 784 ms，解码 20 轮用了 384 ms；之后几次是 193 到 196 和 165 到 168。
   - **每个样本之前要停顿：至少一分钟，而且至少与上一个样本用的时间一样长。** 刚工作过的 GPU 会慢，原因有两个（第 3.4 节）。一是解码时它只在前 7 秒左右保持最高时钟；停一分钟之后，解码的每个 2 秒与长时间休息后相比，用时相差在 3% 以内。二是机器会变热：连续跑不到 3 分钟，一次前向就慢了最多三分之一。
   - **最后把第一个样本再跑一次。** 它检查停顿够不够长，这一点还没有测过。如果比第一次慢 5% 以上，说明 Mac 已经变慢，要用更长的停顿重跑。样本内部没有任何改变：两个长输出样本会不停地解码最多 8192 个 token，如果 Mac 在这期间变慢，那就是它的速度。
   - **接电源适配器，关闭低电量模式，并用 `caffeinate -i`。** 不用它时，这台 Mac 曾因为没人操作而在测试中途睡眠。
   - **不开别的程序。** 专家缓存用的是载入模型时空闲的内存。解码还要与别的程序共用 GPU 和 CPU：别的程序占 18% 的 GPU 时，一次前向慢 10%；旁边有 4 到 8 个自旋的 CPU 线程时，慢 13% 到 17%。
   - **每个数字旁边写明：** 芯片和 GPU 核数、内存、SSD 的容量、适配器的瓦数、macOS 的版本、第一个样本的两次速度，以及载入时说明缓存装下多少专家、D 是多少的那一行。
10. **内存限制。** (a) 一个进程的 Metal 分配超过 `recommendedMaxWorkingSetSize` 时会怎样：报错、变慢，还是被换页？要测超过 24.96 GiB，得用内存更多的 Mac（第 3 节用的那台必须保持在它以下，如第 1 项所说）。(b) `MTLDevice.currentAllocatedSize` 是否跟着 shim 的分配走，从而让 shim 能守住预算？(c) macOS 的哪些计数器（`vm_statistics64` 里的空闲、inactive、speculative 和 purgeable 页数，压缩器，`memory_pressure`），能说明在读过分片的载入之后，能拿多少而不引起 swap？(d) M1 的固定部分：常驻权重、stage buffer，以及 `--ctx` 下的 KV 与状态 buffer。(e) `--cache-max-gib`、`--reserve`、`--headroom` 和 `--ctx` 是否只改变速度？*完成标志：* 预算的公式，以及它对 `run` 和 `serve` 的默认值，M1 能跑的最小内存，以及守住这些的测试。**目前已知：** (b) 它与分配完全一致。(c) 空闲页、文件页和 purgeable 页都可以拿来用而不引起 swap：三者共 13.45 GiB 时，一个逐步占用内存的程序在空闲页用完后，让 macOS 开始压缩其他程序的页；占到 10 GiB 时，系统的内存压力从正常变成警告；没有任何页被换出，程序结束 5 秒后压力恢复正常。(d) 一个与 M1 一样大的模型，`--ctx` 为 8192、32768、131072、262144 时，专家缓存之外要占 7.0、7.2、8.4、9.9 GiB（步骤 5.4），草稿头再占 1.1（步骤 4.2）。缓存至少要放 161 个专家，即 0.5 GiB，`run` 又留出 4.1：所以可用内存约 12 GiB 起，M1 才能载入（这是算出来的）。(e) 是的：它们决定缓存的大小和序列的最大长度，这两样都不改变输出的任何一个比特（`metal/test_model.py`）。(a) 还没有答案。`run` 和 `serve` 该留出多少，是第 9 节的问题 8，测量结果在阶段 5 第 4 项。
11. **核函数清单与测试向量。** M1 的一次运行启动了哪些入口，CUDA 核函数读写的又是什么？阶段 3 第 1 项需要前者，阶段 3 第 2 项需要后者。在 DGX Spark 上用阶段 3 第 4 项的设置跑一次 M1，把对 `kernels.h` 里每个入口的每次启动都记录下来：名字、形状，以及它的输入与输出。*完成标志：* 入口清单（共享的和 M1 的），每个都带它被调用时的形状，以及记录下来的输入与输出，作为核函数测试要读的向量。记录用的工具是探测程序，不放进仓库。

### 阶段 1：不带 GPU 的 Mac 主机端（M）

7 项都已完成。每一项是什么，怎么检查过：

1. **构建。** 在 Mac 上 `make -C stbl` 构建出 `libstbl-metal.dylib` 和 `libstbl.metallib`，目标文件在 `stbl/build/metal`。主机端是 CUDA 库里每个不含设备代码的单元，按 C++ 对着 `metal/shim` 编译。没有 Metal 版本的入口（步骤 5.5 之后 126 个；Qwen4-35B-A3B 也注册之后是 162 个，见[它的计划](qwen4-metal.zh-CN.md)的步骤 1）是一个抛出带自己名字的错误的函数（`metal/gen_stubs.sh`），其他任何未定义的符号都会让链接失败。`metal/test_library.py` 检查：库加载时每个符号都有着落，`stbl.h` 的 69 个函数都有定义，遇到不支持的模型会拒绝，报错里写明支持哪些。CUDA 构建的输入与移植前相同：`metal/test_cuda_build.py` 把 `make` 在 Linux 上执行的命令（按 Linux 系统做 `make -n`），以及这些命令读取的 388 个文件的内容，与 `main` 的对比，也可以指定别的提交。与移植前的提交（9e94708）相比，其中 367 个没有改动，19 个去掉 `__APPLE__` 块后相同，另外两个只差一处注释或一个空行。这些块会推移行号，但没有一个文件用到行号。这个测试不需要 CUDA 工具链。
2. **`doctor`。** 在 Mac 上它检查 macOS 版本与芯片、GPU（它的 family、Metal 的工作集和最大的 buffer）、内存、页大小、Metal 工具链、库能否带着自己的核函数启动 GPU、Python 包、读速度；给了模型时，还检查它的文件，以及其中一个能否用 `F_NOCACHE` 打开。状态沿用 `docs/doctor.md` 的，该文档有 macOS 小节。`run` 和 `serve` 在下载模型之前也先让库启动一次，因为缺核函数文件、或者 GPU 运行不了它们时，库照样能加载（`metal/test_canary.py`）。
3. 第 5.3 节的**读盘模块**。`metal/test_reader.cpp` 把 1 字节到 2 MiB 的随机块逐字节与文件对比：请求、预取和后台读一起进行，提升、取消和放弃的任务，读到文件末尾的短读，错误，以及完成数超过环容量的情形。它还检查这些读不进页缓存。在第 3.4 节的 48 GiB 文件上，引擎的读盘模块在 4 到 32 个读在途时是 6.12 到 6.15 GiB/s（`test_reader speed FILE`），与直接用 `pread` 的速度相当。
4. 第 5.4 节的**内存估算**，由 `metal/test_memory.cpp` 检查：计数器对照 `vm_stat`，以及每一条限制。步骤 3.4 的小模型用它在几种限制下载入过；限制不留余地时，载入会被拒绝。
5. **POSIX 方面的缺口。** 带 `POSIX_FADV_DONTNEED` 的 `posix_fadvise` 会丢掉文件的页（对它们的映射做带 `MS_INVALIDATE` 的 `msync`；`metal/test_memory.cpp`），`O_DIRECT` 和 `MAP_POPULATE` 是 0，`cpu_set_t` 和 `statx` 什么也不做（`metal/shim/darwin_compat.h`），`serve.py` 和 `scripts/bench_suite.py` 读 macOS 的计数器。
6. **主机端文件里的设备代码。** `core/leaf.cu`、`core/sample.cu` 和 `models/mistral_large5/prefill.cu` 在 macOS 上用条件编译把它去掉，这样每个文件的主机端代码只有一份；另做对应文件就要复制一份。`p7c.cu` 从步骤 3.4 起也这样做，因为每次载入都会询问它的开关。相关的入口在 Metal 核函数做出来之前会抛出错误（阶段 3 和阶段 4）；`core/sample.cu` 的从步骤 4.1 起已经有了，`core/leaf.cu` 的从步骤 4.2 起也有了。
7. `test_mistral_images.py` 的**像素**：原因弄清了，也修好了。65 张图都与官方的 BF16 值逐位相等。原因不是 ARM 与 x86-64 的差别，因为参考数据来自 DGX Spark，它也是 ARM。OpenCV 的 Linux wheel 由 GCC 14.2.1 构建，GCC 默认把乘积融合进使用它的加法（`-ffp-contract=fast`）；Apple 的 clang 只在一个表达式之内这样做，跨不过 OpenCV 循环里的 NEON intrinsics。`metal/img_area.cpp` 计算 `INTER_AREA` 里有舍入的两条路径（非整数倍的缩小，以及双线性），每个融合运算都按 Linux wheel 的机器码写明，`vision_pre.py` 在 macOS 上调用它。整数倍仍由 OpenCV 计算，那里的求和是精确的。

写成程序的测试（`metal/test_*.cpp`）由 `python3 stbl/metal/test_programs.py` 构建并运行。

*退出标准：* Mac 上的 `stblarge doctor` 给出结论。`stblarge list` 能用。CONTRIBUTING 里仅 CPU 的测试全部通过（21 个，macOS 26.6.2，Python 3.14.6）。读盘模块的测试通过。还没做的：用 `scripts/cmp_build.sh` 把 Linux 构建与 `main` 的构建对比。它的输入相同（第 1 项），所以预计没有差别。

### 阶段 2：Metal 上的 CUDA runtime（M）

1. shim 的核心，全都按第 5.3 节所说，分成互不等待的两部分。(a) 内存：分配、CPU 指针与 GPU 地址之间的对应表、锁页主机内存、`cudaMemcpy` 和 `cudaMemset`。它遵循阶段 0 第 1 项得出的指针模型。**已完成：** `metal/mem_runtime.mm`，包括 `cuMemAlloc` 和 `cuMemFree`；拷贝或填充的设备一侧如果不在同一次分配之内，会以错误拒绝。(b) stream、event、错误（带 `CK()` 打印的名字）和引擎做的设备查询。它遵循阶段 0 第 2 项得出的 event 规则。**已完成：** `metal/stream.mm` 和 `metal/cuda_shim.cpp`。`metal/test_streams.cpp` 运行由启动、拷贝、填充、record 和同步随机组成的程序，先在一个 stream 上，再在六个 stream 上同时跑，每个都与 CPU 上的同一个程序对照；6,000 次启动，每次都读上一次的输出；两个 stream 轮流工作，各自等对方的 event；event 的时间；各种拒绝；以及一个在工作中途就结束的进程，步骤 3.4 之前 Metal 会让它带着错误中止。故意在代码里放进 12 个错误，它能发现 11 个；第 12 个去掉的是一个等待，这里没有测试能证明它是必需的。GPU 的失败没法随意制造，所以测试是请 shim 装作失败一次；后来第一次真正的失败（3.8 节）按预想报告了出来，带有核函数的名字。
2. launch 辅助函数：找到 pipeline、转换指针、设置参数并 dispatch。它需要第 4 项的库。**已完成：** `metal/launch.h` 和 `metal/launch.cpp`。启动如果与核函数或 GPU 不符，会抛出错误，写明核函数的名字、启动的形状和原因：参数类型不同、指针指向核函数访问不到的内存、一个 threadgroup 的线程太多、threadgroup 内存太大。两个参数的启动占 0.1 µs 的 CPU 时间。`metal/test_launch.cpp` 检查了这一切，故意放进代码的 13 个错误它都能发现。在此之前它还发现了一个并非故意的：对指针数组，Metal 的反射给出的步长是 0。
3. **已完成。** Mac 上写测试用的 `metal/harness.py`。`stbl/test_kernels.py` 用的是 torch 的 CUDA 张量，Mac 上的测试用 numpy 和 `ctypes`。库不需要为它们增加 C 入口，因为 shim 的 `cuda*` 函数是 C 链接。测试按头文件声明的参数类型调用 `kernels.h` 的入口，把 GPU 的内存当作数组来看，并有 BF16、E4M3、E8M0 和 E2M1 的转换。`metal/test_shim.py` 测试这些，以及上面三个程序没有调用的 shim 函数。
4. **已完成。** Metal 库：离线构建 `.metal` 文件，引擎载入时读入这个库，以及第 7 节的 canary 核函数。编译参数是 `-fno-fast-math -ffp-contract=off`：只用前一个时，同一条语句里的乘和加仍会融合（Metal Shading Language Specification 第 1.6.3 节）。`metal/test_canary.py` 用 Makefile 的参数和不带参数各构建一次 canary；canary 不对的库，引擎会拒绝。从步骤 5.2 起，第二个核函数检查 quad-group 的线程（3.3 节），编号方式不同的 GPU 也会被拒绝。
5. **已完成。** 第 5.4 节的预算：shim 对占用的字节计数，一次会超出预算的分配，会带着点明该改哪些选项的信息失败。`stbl/test_metal_budget.py` 把分配撑过一个很小的预算。

*退出标准：* 对每个 shim 函数各有一个对照 CPU 的测试（`metal/test_shim.py` 会检查 52 个函数每个都有测试调用）。一个用两个 stream 和 event 把工作跨 stream 排好顺序的测试（`metal/test_streams.cpp`）。指针表核函数（`metal/test_launch.cpp`：5,000 块 buffer）。每条错误路径都打印出失败的是什么。canary 核函数在带构建参数时给出不融合的 IEEE 运算的结果，不带时给出另一个结果（`metal/test_canary.py`）。这些在测过的这台 Mac 上全部通过。

### 阶段 3：NemoChonk 的解码与预填，结果正确（L）

1. 核函数按一次前向遇到它们的顺序来做：wide residual 的读和写（三条 BF16 流）、MXFP8 激活量化、clamped squared ReLU、Gated DeltaProduct（卷积、records、递推、gated norm）、带 fp8 缓存的稀疏 MQA 与 DSA indexer、router、被选中的专家的 MXFP4 乘积、RMSNorm 模块，以及输出头（`stbl_step` 返回它的 argmax）。这就是 M1 头文件里的 33 个入口，加上阶段 0 第 11 项列出的共享入口。M1 预填的两个 tensor core 形式（`stbl_ml5_xtc_limbs` 和 `stbl_ml5_xtc`）随阶段 5 第 3 项完成；在那之前用 `STBL_ML5_PF_XTC=0` 改走 `stbl_ml5_xpf`，二者的输出逐位相同（`prefill.cu` 里这么写）。采样器（`core/sample.cu`）随阶段 4，草稿头的 leaf（`core/leaf.cu`）随草稿头。**目前：** 核函数共用的部分：`metal/ops/common.h`，内容是 `ops/common.cuh` 的辅助函数；`metal/ops/math.h`，内容是 `expf`、`tanhf` 和 `log1pf`，误差最多 1、1.34 和 1 个末位单位。`metal/test_math.cpp` 对全部 2^32 个 float 试过各种转换和这些函数，用时半分钟。M1 的入口里已有步骤 3.1b 的 10 个：wide residual、各个 norm、MXFP8、激活函数，以及主干权重的打包。`metal/test_mistral_kernels.py` 把它们与 numpy 里同样的算术逐位对比，也包括结果落在两个 BF16 值正中间附近的输入：这时舍入之前那些运算的最后一位才看得出来。有意放进去的 22 个错误，它每个都找得出。步骤 3.1c 有 8 个入口：一个矩阵与 1 到 8 列的乘积，BF16 和 MXFP8 权重共用一个模板（`metal/ops/gemv.h`），以及 embedding 和 router 的分数。它们的测试（共享核函数的在 `metal/test_ops.py`）还用了会把先前加上的再减掉的行：剩下的只有舍入误差，加法的顺序和每个 `fma` 都从中看得出来。有意放进去的 16 个错误，这些测试每个都找得出。步骤 3.1d 有 5 个入口：Gated DeltaProduct 的卷积、records、递推（解码和预填共用一个模板）和 gated norm；有意放进去的 22 个错误，测试每个都找得出。模型的一个 block 处理一个位置时，在它们上面共用 54 µs。步骤 3.1e 有 5 个入口：稀疏注意力的 fp8 缓存，它的 indexer 的 key、分数和选择，以及注意力本身；有意放进去的 28 个错误，测试每个都找得出。一个注意力 block 处理一个位置时，前面有 5,000 个位置就在它们上面共用 0.21 ms，有 32,700 个则用 0.32 ms，其中一半花在选择上（步骤 5.2 之后二者都更快）。步骤 3.1f 有 2 个入口：被选中的专家的乘积和它们的加权和；有意放进去的 21 个错误，测试每个都找得出。10 个专家的乘积像引擎那样分 8 个和 2 个启动，用 0.14 ms，一个 token 的 28 层就是 3.9 ms。步骤 3.1g 有 M1 预填的 7 个入口和它会调用的 3 个共享入口；有意放进去的 35 个错误，测试每个都找得出。稠密乘积就是解码的乘积：步骤 3.1c 的模板现在接受任意多列，一个 threadgroup 最多处理 4 或 5 列。256 列时它每秒做 1.05 到 1.22 × 10^12 次 `fma`，BF16 和 MXFP8 都是这样；专家的乘积是 1.02 和 1.11 × 10^12 次。预填的注意力和 indexer 的分数也用解码的核函数。按这些时间算，预填一个位置要在核函数上花约 5 ms（这是算出来的；实际跑预填用了多少，见阶段 5 第 3 项）。
2. 每个核函数都带一个测试：对照 double 精度的 CPU 参考，也对照 CUDA 核函数在 DGX Spark 上产生的参考向量。转换（E4M3、E8M0、BF16）对它们的全部编码做测试，编码方向对全部 2^32 个 float 做测试。**目前：** CPU 这一侧已有，在 `metal/harness.py` 里：用 numpy 写出核函数的算术，包括每次舍入和每个加法顺序（只舍入一次的 `fma`、一个 warp 的求和），所以核函数可以逐位对比，旁边再放一个 double 的和。`metal/test_shim.py` 用精确的分数检查这套算术。参考向量要等阶段 0 第 11 项。
3. 逐层预填是精确路径：`prefill.cu` 说它的每个输出与解码路径对那个位置算出的结果逐位相同。Metal 版本对它自己的解码路径保持这一性质。**已完成**（步骤 3.3）。引擎的代码照原样运行，只有三处不同。(a) 一趟处理多少位置，要看它们的 buffer 能不能放进可以借用的那四分之一专家缓存（`core/prefill.cu` 的 `pf_fit`）。在 CUDA 上，趟太长是一个错误，而 Mac 上的缓存可能很小。(b) 专家的乘积按 2,048 对（一个位置与一个专家）一组启动，而不是 8,192 对。buffer 因此少占 0.3 GiB，小缓存就放得下更长的趟，趟数少了，要读的专家也少：缓存 1.9 GiB、专家 1,536 个时，4,096 个位置用 3.1 到 3.5 s，原来是 5.4 到 5.9 s。专家全部在缓存里时，看不出差别。(c) 一个 command buffer 最多放 64 次启动（第 5.3 节）。16,384 个位置的一趟里，最长的一个跑了 0.17 s；预填运行时，另一个进程等 GPU 最多等 6.3 ms。`metal/test_model.py` 把 16 到 500 个位置的预填以及每次之后的 8 个位置与解码路径逐位对比，也包括更短的趟和更小的块、回滚之后，以及小缓存。有意放进主机端这部分的 15 个错误，它每个都找得出。最多 16,384 个位置一趟、用官方 `dsa.topk` 的情形是手工对比的，结果同样逐位相同。
4. 全部用 `STBL_GRAPH=0`、`STBL_PDL=0`、`STBL_CALIB=0`（校准是阶段 5 第 4 项），步骤 5.3 之前还用 `STBL_ML5_PF_XTC=0`（第 1 项），不带草稿头（`STBL_DSPARK=0`）、不带图片来跑。没有设置时，shim 会设好第一个变量，步骤 5.4 之前也会设第三个；第二个在这里不起作用。解码**已完成**（步骤 3.4），用的是一个小检查点：M1 的各种层，形状与官方的相同，权重随机，共 5 个 block、96 个专家（`metal/small_model.py`；从步骤 4.3 起 1.9 GB，带草稿头和视觉塔的两层）。`metal/test_model.py` 把每个 block 之后的流以及 logits 与 PyTorch 写的参考实现（`ref/run_ref_nemochonk.py`，在 CPU 上）对比。参考实现的每个 block 都以引擎的流为输入，这样一个 block 的舍入不会在下一个里放大。一个位置的流最多差 1.2%（有两个位置不计，那里注意力要在相等的分数之间选择），与参考实现在库函数末位有误差时同它自己的差一样大；48 个位置上，最大的 logit 都是同一个 token；用官方的 `dsa.topk`（2,048）比较 2,300 个位置，也个个如此。（换成步骤 4.2 的权重后，流最多差 2.3%；参考实现按相反的顺序相加时，与它自己差 2.2%。）这个测试还让引擎与它自己逐位对比：一次 1 到 8 个位置、回滚、重新开始，以及专家缓存和 `--ctx` 的其他大小。`metal/test_weights.cpp` 把权重与文件对比，专家还在一次不断把它们换出换入的解码之后再比一遍。有意放进主机端代码和 shim 的 19 个错误，这两个测试找得出 18 个；剩下的一个改变的量不到 BF16 的一步，要靠核函数的测试。M1 自己的权重还没有载入过。

*退出标准：* M1 在 Mac 上能生成。Mac 的 logits 按第 7 节所说去对比。预填、验证和解码在 Mac 上给出相同的比特，不管一批有几个位置。**其中最后一条已经成立**（步骤 E3a），用的是小检查点：`metal/test_model.py` 随机混合预填、逐个位置、一次最多 8 个位置和回滚，每个这样的程序用一个缓存、趟长和块长都不同的引擎。在 72 个各有 600 个位置的程序里，每个 logit 的比特都与逐个位置算出的相同。

### 阶段 4：Mac 上的 `run` 与 `serve`（M）

1. `run` 和 `serve` 里的会话与采样。`core/sample.cu` 的 4 个核函数，也就是 `serve.py` 的 Sampler 在 GPU 上的那一部分，在这里得到 Metal 版本。**已完成**（步骤 4.1），用的是步骤 3.4 的小检查点，它现在也有一个小的 tokenizer。核函数（`metal/ops/sample.metal`）找出一次采样可能选中的 token，`serve.py` 再从中选一个。它们用到 `logf` 和 `log1pf`，这两个函数在定义域内的所有 float 上误差最多 0.91 个末位单位。`metal/test_ops.py` 把候选、它们的 logits 和噪声与 numpy 逐位对比，最多 262,144 个 token；`metal/test_sample.cpp` 用落在输出头筛选的误差界两端的 logits 来试这些核函数。有意放进去的 36 个错误，这些测试找得出 33 个；另外 3 个只是去掉多留的余量，不改变任何结果。在 Mac 上，`serve` 对每个模型都这样采样，没有输出头的筛选也一样：从 262,144 个 logits 里选一个，CPU 要用 1.2 到 4.3 ms，这样只用 0.3 到 0.4 ms。`metal/test_model.py` 在逐个位置、回滚和预填之后分别保存状态，再载入，也载入到缓存和 `--ctx` 都不同的引擎里：接下去的比特相同。它还把 `stblarge run` 和 `stblarge serve` 当作程序来运行。它们的回答，token 与引擎逐个位置算出的 logits 所给出的相同：贪心的和采样的，三个轮流进行的对话里的，继续下去的聊天里的，流式的，以及重启之后的。终端里的聊天是手工试的；400 次请求之后，`serve` 占用的内存与 100 次之后相同。
2. 草稿头（`mtp.cu`），带上 `core/leaf.cu` 的 3 个核函数。**已完成**（步骤 4.2），并且和 CUDA 上一样默认打开；`STBL_DSPARK=0` 把它关掉。它的那一层用主干的核函数来跑。新做的是几个 argmax、leaf，以及输出头的两份较小的拷贝：一趟里的位置用 MXFP6，草稿用 MXFP4，每份都带一个筛选，找出哪些 token 需要精确的 logit。拷贝的编码与 CUDA 的相同，精确的 logit 与 BF16 输出头逐位相同。筛选的误差界用 float32 加上余量来算，因为 Metal 既没有 `double`，也不能指定舍入方向。`STBL_HEAD_MX6=0` 和 `1` 要用输出头的 FP8 拷贝，没有移植，载入时会报错退出。`metal/test_ops.py` 把这些核函数与 numpy 对比，有意放进去的 66 个错误，测试找得出 65 个；剩下的一个不改变任何结果。小检查点现在有草稿头，`metal/test_model.py` 把草稿层的每一行与参考实现对比：107 行里 79 行逐位相同，104 行最多差 3%。另外三行差 13%，那里一次舍入改变了一个选择；参考实现按相反的顺序相加时，在这几行也与它自己不同。在八种设置下，带草稿的文本，token 和 logits 都与逐个位置算出的相同。同一个位置上，不管是逐个位置、带回滚的多位置的趟、预填还是载入得来的，草稿头的状态都逐字节相同。默认打开的依据是一次测量，用 M1 的 72 个子层、随机权重，专家全部在缓存里：不带草稿头每秒 29.6 个 token；带上它，并且草稿的正确率与 `mtp.cu` 为 M1 记录的相同（54.6%）时，是 35.9。这个收益离不开引擎的规则，它会去掉不值得在一趟里占一个位置的草稿：每趟都带三个草稿时只有 27.6。（这些是步骤 4.2 时的数字；步骤 5.2 和 5.1 之后都更快，见阶段 5 第 1 项。）草稿头占用 1.1 GiB，约为 340 个专家的空间。它在真实文本上、以及有专家不在缓存里时能快多少，要用 M1 自己的权重来测。
3. 图片：视觉塔的核函数（`kernels_vision.cu`，6 个核函数）和它的主机端代码（`vision_tower.cpp`、`vision_pre.py`）；`docs/images.md` 加一条 macOS 说明。**已完成**（步骤 4.3），用的是小检查点，它现在带有视觉塔的两层，宽度与官方的相同。核函数的步骤与 CUDA 的相同，也在同样的地方舍入到 BF16。只有乘积和注意力里的求和用自己的顺序，因为 CUDA 的 tensor core 按什么顺序相加并不清楚：这里是按 k = 0、1、2…… 走的一条融合运算链。在测的这台 Mac 上，SIMD-group 矩阵算的就是这条链，而 Metal 并没有保证这一点（3.3 节）。换成舍入方式不同的 GPU，会得到别的比特，`metal/test_math.cpp` 和 `metal/test_vision_kernels.py` 在上面就会失败。后者把核函数与 numpy 逐位对比。`metal/test_model.py` 把三张图的每一个阶段与 PyTorch 写的参考实现对比。每层之后，各行最多差 0.5%，与参考实现的求和有 2^24 分之一的误差时同它自己的差一样大；其他阶段之后最多差 0.09%。去掉到 BF16 的舍入，参考实现与 `transformers` 的 Pixtral 模型相差不超过 2.5e-7。有意放进核函数和主机端代码的 64 个错误，测试找得出 62 个；另外 2 个不改变任何结果。在一个序列里，如果图片的特征就是一段文本的各个 token 的 embedding，得到的 logits 就与这段文本的逐位相同，不管这些位置是逐个来的、一趟几个来的、回滚之后来的，还是在停在图片中间的预填里来的。草稿头的状态也是这样。`run` 和 `serve` 对图片的回答就是这些比特给出的 token，几个对话轮流进行时也一样。完整的视觉塔用随机权重测了时间：打开用 0.8 s，编码一张 900 × 560 像素的图用 1.7 s，最大的 1540 × 1540 用 14 s。这 14 s 有一半以上花在注意力上，它随 patch 数的平方增长。官方视觉塔的输出（`ref/run_ref_nemochonk_vision.py`）还没有对比过，那需要 M1 的权重和一台有 CUDA 的机器。
4. README 里 macOS 的安装步骤由维护者来写，步骤里每条命令都按原样运行过。

*退出标准：* 从一份全新的克隆开始，按 README 的步骤，一次 `stblarge run` 和一次 `stblarge serve` 在 Mac 上能用，运行需要的副本由 `run` 和 `serve` 在第一次运行时做好。

### 阶段 5：速度（L）

1. 往返，第一版移植接受了它（阶段 0 第 3 项）。**已完成**（步骤 5.1，在步骤 5.2 之后；在 macOS 27.3.1 上测的）。每个 MoE 层仍有一次往返，但现在 GPU 在这段时间里有事可做。
   - **时间原来花在哪里。** 用只差一种 block 的几个小模型测，一个 MoE 对一个位置用 0.45 ms，其中往返占 0.15 ms。用 M1 的 72 个子层跑一趟，专家全部在缓存里时，GPU 只有 85% 的时间在忙。其余几乎全是在等 router 的分数：引擎已经在分数之后启动了这一层的共享专家，但这些启动要到下一次 record 才开始执行。
   - **等待时提交。** 主机等一个 event 时，排在它后面的启动就开始执行（`metal/stream.mm` 的 `cudaEventSynchronize`），与 CUDA 上一样。一个位置的一趟因此从 31.0 ms 变为 28.5 ms。
   - **router 先走。** 一层的 router 和它的专家的输入，读的是这一层的 mixer（注意力或 Gated DeltaProduct）之前的残差流。所以在 Mac 上它们在 mixer 之前启动（`models/mistral_large5/recipe.cu`）；主机等分数、选专家、开始读缺的专家时，GPU 有 mixer 和共享专家可做。没有任何值因此改变。1、2、4、8 个位置的一趟现在用 27.5、31.7、39.1、56.6 ms，之前是 31.0、35.5、43.1、61.5。用与 M1 一样大的检查点，缓存放下 15% 的专家时，一个 token 用 85 到 89 ms，之前是 90 到 94。
   - **草稿头**（`mtp.cu`）也让 router 在注意力之前启动，而且等 GPU 的次数更少：草稿 token 的 embedding 现在与读它的那一层一起提交。一趟确认过的行只写进草稿层的缓存，与预填时一样，因为这一层为它们算出的其他东西没有人读。这一步用 0.3 ms，之前是 1.2；缓存放下 15% 的专家时，之前是 5.2 到 5.6，因为那时还要读专家，现在不用了。按引擎的规则做草稿、其中 54.6% 正确时，每秒 54.0 个 token，之前是 46.3；不带草稿头是 36.4（随机权重，专家全部在缓存里）。
   - **用不上的做法。** 一趟里 GPU 现在有 97% 的时间在忙，剩下的在两趟之间。所以 GPU 端的专家缓存查找已经没有什么可省。Metal 4 的 queue 在引擎里试过：一趟用两种 queue 都是 31.0 ms；加上等待时提交之后，是 28.4 对 28.5。移植不用它。
   - **检查。** 每个输出都与之前逐位相同（`metal/test_model.py`）。`metal/test_streams.cpp` 检查主机等一个 event 时，排在它的 record 之后的启动会开始执行，包括这个 event 轮流记录在两个 stream 上、或者在等待之前就已经结束的情况；还检查一个线程在启动时，其他线程可以等待。有意放进去的 26 个错误，测试全部找得出。只影响时间的改动，比如 router 与 mixer 的先后，测试不检查。
2. 解码核函数，达到阶段 0 第 5 项的门槛。**已完成**（步骤 5.2，在 macOS 27.3.1 上测的）：先是各个乘积，然后是注意力和它的 key 的选择。
   - **一列。** 大矩阵乘一列，与 GPU 读这个矩阵一样快。18528 × 3072 的 BF16 乘积读到 344 GiB/s，12288 × 3072 的 MXFP8 乘积读到 330，而只读的核函数是 344（3.1 节）。被选中的专家的乘积与它的只读核函数一样快（3.6 节）。主要靠两点：每行 8 个线程，每个线程负责 4 个 lane；4 个或 8 个 32 值的块的 load 一起发出。小矩阵的时间花在等自己的 load 上：BF16 的 512 × 3072 用 19 µs，156 GiB/s。
   - **几列。** 有了草稿头，这一点就重要了：一趟默认最多 4 个位置。这时花时间的不是矩阵，而是各列的 load：一个 GPU 核每周期最多从自己的缓存里取 64 字节，由它的全部线程分享（[metal-benchmarks](https://github.com/philipturner/metal-benchmarks)）。现在一个 quad-group 的 4 个线程（它们算 4 行的同一些 lane）各读一列的四分之一，再传给其他线程（`metal/ops/gemv.h`）。这两个矩阵的 4 列和 8 列用的时间，BF16 是一列的 1.02 和 1.16 倍（之前是 1.04 和 1.43 倍），MXFP8 是 1.25 和 2.25 倍（之前是 1.55 和 2.7 倍）。M1 输出头的 MXFP6 拷贝，一列用 1.7 ms，4 列 2.6 ms，8 列 5.1 ms（之前 4 列 4.0 ms、8 列 7.9 ms）；BF16 输出头用 4.4 到 4.9 ms，所以 6 列以内这份拷贝更快。
   - **处理一行的核函数**（一行 3072 个值，比如读残差流和各个归一化）以前用 7 到 10 µs，现在用 4 到 5 µs：这里也是让 load 一起发出（`metal/ops/row.h`）。
   - **注意力。** 原来 16 个头各自把所有 key 读一遍，有 2,048 个 key 的一个位置用 0.135 ms。现在一个 SIMD-group 在 GPU 的矩阵上一次算出 32 个 key 对全部头的 logit，论证与第 3 项相同：它算 32 个 lane 中 8 个的和，再按解码的顺序相加。value 的加权和是按 key 的顺序做的一条链，这本来就是矩阵乘积。三次启动之间传递 logit 和概率（`metal/stream.mm` 的 `mtl_scratch`）。一个位置用 0.044 ms；4 个位置用 0.076 ms，原来是 0.27；32 个位置用 0.34 ms，原来是 1.6。key 很少时（一个位置约 175 个以内）原来的核函数更快，继续用它；GPU 的舍入方式不同时，也用它。
   - **选择它的 key。** top k 原来只在一个 GPU 核里运行，把全部分数读 10 遍。现在每个 threadgroup 负责 4,096 个 key：分三轮，用直方图数出第 2,048 大的分数的 11、11、10 位，然后各自把选中的 key 写在前面那些 threadgroup 的后面。几个位置一起时，分数也在矩阵上算。一个位置从 32,700 个 key 里打分并选择，用 0.06 ms，原来是 0.16；4 个位置用 0.07 ms，原来是 0.21。从 262,000 个 key 里选，一个位置用 0.41 ms，原来是 1.15，这时花的就是读这些 key 的时间。一个位置的 key 不超过 2,048 个时，不为选择启动任何东西。
   - **一趟。** 用 M1 的 72 个子层、随机权重，专家全部在缓存里时，在文本开头，一趟 1、2、4、8 个位置用 31.3、35.7、43.2、61.2 ms，这一步之前的核函数用 32.9、39.4、50.2、71.5 ms。在 2,300 个位置之后，用 32.1、36.4、44.1、62.9 ms，原来是 34.5、41.3、52.0、74.7 ms。（轮流测，中间留出停顿让 GPU 的时钟恢复。）省下的时间大部分来自各个乘积；注意力和 key 的选择在 2,300 个位置之后每趟省下 1.2 到 2.3 ms，在开头几乎不省。专家的乘积在 1 个位置的一趟里占 3.0 ms，在 4 个位置的一趟里占 9.6 ms。
   - **检查。** 每个输出的比特都与以前相同。有意放进去的 99 个错误，测试找得出 97 个；另外 2 个不改变任何结果。注意力的两种做法也在引擎里对比过，用的是发布版的 2,048 个 key（`metal/test_model.py` 的 `long`）。
3. 基于 `simdgroup_matrix` 的预填。CUDA 的 tensor core 预填把每个对齐的 32 个乘积块精确地按整数相加（`kernels_ml5_xtc.cu`、`ops/prefill_xsum.cu`）。Metal 版本需要自己对累加做出论证，并用专门构造来击穿它的输入去测，而不是假定它成立。**已完成**（步骤 5.3），包括被选中的专家的乘积和稠密矩阵的乘积；这里没有整数求和。论证分两部分。在测过的这台 Mac 上，SIMD-group 矩阵的乘积就是一个 lane 所做的融合运算链（3.3 节）。但 Metal 没有说矩阵的哪个元素在哪个 lane 里，所以一个 SIMD-group 不能为一个输出存放 32 个 lane 各自的和。这里它为最多 32 列乘 32 行的一片输出一次算出同一个 lane 的和，然后 32 个 lane 的和按解码相加的顺序相加（`metal/ops/matrix.h`）。所以每个输出的比特都与解码的相同。第一部分 Metal 并不保证，因此引擎在第一次做这种乘积之前先问 GPU：`metal/ops/matrix.metal` 把 98,304 个元素与这条链对比。只要有一个不同，引擎就在 stderr 上说明，并改用步骤 3.1g 的核函数做预填。列数少的乘积也由它们来做：步骤 5.2 让它们变快之后，是 BF16 矩阵不到 64 列、MXFP8 矩阵不到 48 列时，以及专家的列每 16 列一组之后剩下的 1 到 4 列（第二个矩阵是 1 到 6 列）。设了 `STBL_ML5_PF_XTC=0` 则全部由它们来做。专门构造来击穿论证的输入里，lane 随机配对，两两抵消：剩下的只有舍入误差，加法的顺序从中看得出来。有意放进这一步的 70 个错误，测试找得出 69 个；剩下的一个去掉了一处 barrier，在这块 GPU 上看不出差别。`metal/test_model.py` 还在不用矩阵函数的情况下跑一遍预填的测试，并让引擎自己对比专家的两种核函数再跑一遍（`STBL_ML5_PF_XTC=2`）。256 列时，较大的稠密矩阵的乘积达到 4.5 到 4.8 TFLOPS（一次 `fma` 算两次运算），是之前的 1.8 到 2.0 倍；每个专家 32 列时，专家的乘积达到 4.0 到 4.2，是之前的 1.7 到 2.0 倍。（视觉塔的乘积，步骤 4.3，达到 6.7 到 7.0：它们把所有项放在一条链里相加。）注意力和 key 的选择用解码的核函数，步骤 5.2 让它们变快了：专家全部在缓存里、前面已有 2,048 个位置时，512、2,048、4,096 个位置的预填在 GPU 满时钟下每个位置用 3.4、3.1、3.0 ms，原来是 3.6、3.3、3.3 ms。预填一个位置用多少时间，在第 1 项的那些小模型上测过，每趟 2,048 个位置，专家全部在缓存里：一个 Gated DeltaProduct 0.033 ms，一个注意力 0.037 ms，一个稠密 FFN 0.032 ms，一个 MoE 0.051 ms；MoE 像 M1 那样有 512 个专家时，最多再多 0.006 ms。照此计算，M1 的 72 个子层每个位置要 2.9 ms，用步骤 3.1g 的核函数则要 6.6 ms（同一天测的；两个数都是算出来的）。一个要用到全部 14,336 个专家的提示词要读 44.6 GiB，按 6.1 GiB/s 是 7.3 s：这段时间 GPU 现在能处理约 2,500 个位置。
4. 校准（`core/calib.cu`）、对照 swap 与内存压力的缓存估算、预取深度，以及读与计算的重叠（第 3.4 节：16 个读线程在跑时，GPU 慢了约 4%）。**已完成**（步骤 5.4），只有一点例外：哪个预取深度最好，要用 M1 自己的权重才看得出来。下面的时间都是在 macOS 27.3.1 上测的，用的检查点与 M1 一样大（72 个子层，其中 28 层各有 512 个专家，`--ctx` 32768），但权重随机：一个 token 选中的专家与真实文本的不同。
   - **校准**与 Linux 上一样：第一次载入时用 1 秒测出硬盘和 GPU 的速度，写进 `calib.json`。硬盘的型号，以及它读写过的字节数，来自 I/O Registry（`metal/proc.cpp`）；引擎靠这个字节数看出这段时间里别的程序是否也在用硬盘。测的这台 Mac 在随机位置读整个专家是 6.6 GB/s，引擎由此得出的预取深度是 17 或 18。用随机权重时，深度 10 也一样快。
   - **解码。** 缓存里有 2,100 个专家（15%）时，一个 token 原来用 128 到 133 ms，其中 GPU 只有 30% 的时间有事做。启动要等到下一次 record 才提交，所以缓存里已有的专家，以及已经读进来的专家，都要等这一层的最后一次读完成才开始算，而这时 GPU 已经自己关掉了（第 3.5 节）。现在主机每次等读盘时，都把已经启动的提交出去，并让 GPU 保持开着（`mtl_host_waits`，在 `core/moe_sched.cu` 里调用）。在途的预取块也从最多 8 个改为最多 4 个：硬盘照样忙，而一层正在等的块能早到 0.9 ms。现在一个 token 用 91 到 94 ms。
   - **预填。** 在 GPU 算一层的同时，一趟可以先读下一层的专家，前提是它从缓存里借来的槽（它的池）放得下这两层的专家。Mac 的缓存小，四分之一放不下，所以读盘和 GPU 只能轮流工作。现在这个池在 Mac 上最多占缓存的一半，正在算的这一层将要还回的槽也算作空位（`core/prefill.cu` 的 `pf_fit`，以及 `core/prefill_pass.cu`）。提前读的专家如果后来用不上，还没开始读的就取消。缓存同样大时，2,048 个位置的预填每个位置用 3.7 ms，原来是 4.5 ms；1,024 个位置时用 5.4 到 5.7 ms，原来是 6.6 到 6.9 ms；512 个位置时用 9.5 到 10.0 ms，原来是 10.7 ms。专家全部在缓存里时，2,048 个位置的预填每个位置用 2.9 到 3.0 ms。一趟 4,096 个位置时，GPU 本来就一直忙，没有收益。
   - **缓存的大小。** 可用内存为 20 到 21 GiB 时，`run` 的默认值留出 4.1 GiB，缓存放下 19 到 21% 的专家，一个 token 用 77 到 78 ms。留出 8 GiB 时，缓存放下 12 到 14%，一个 token 用 92 到 100 ms。留出 3 GiB 时，一次放下 22%，另一次 27%，一个 token 用 75 和 64 ms，但第二次运行中内存压力从正常变成了警告。这些运行都没有引起换出。所以默认值不变（第 9 节问题 8）。
   - **检查。** `metal/test_streams.cpp` 检查主机等待时启动确实开始执行，GPU 也保持开着。`metal/test_model.py` 检查没有一个比特改变，并从引擎自己的记录里检查预填读了哪些专家、什么时候读的（`ahead`），以及校准测了什么、怎么用（`calibration`）。有意放进去的 27 个错误，这些测试和 `metal/test_library.py` 找得出 22 个。其余的里，有三个让池占用过多的槽，这可能让预填以错误结束，但缓存里要有特定的内容，没有测试能造出来；一个只影响速度；一个只在进程结束的那一刻才有区别。
5. 调过的常数，每个都写明是在哪台 Mac 上调的。**已完成**（步骤 5.5），只剩速度检查：它要等维护者对协议的答复（阶段 0 第 9 项）和 M1 自己的权重。所有常数都是在第 3 节那台 M2 Max 上调的，它的 SSD 是 1 TB；代码里每个数旁边都写明了这台机器。核函数的常数是怎么定的，见第 2 和第 3 项。引擎的开关是每次拿两个值轮流测的，在 macOS 27.3.1 上，用 M1 的 72 个子层和随机权重：
   - **`STBL_URING_PF`**，在途的预取块数：4，CUDA 上是 8（第 4 项）。3 个时一样快，2、5、6 个时稍慢，8 个时慢一成。
   - **`STBL_PF_MIN`**，从多少个位置起逐层预填：16，CUDA 上是 64。比它短的按每趟 8 个位置喂进去。专家全部在缓存里时，按趟喂 16 个位置要 1.2 倍的时间，64 个要 2.1 倍。缓存放下 15% 的专家时，16 个位置两种喂法差不多，64 个位置按趟喂要 1.55 到 2.25 倍的时间。不管哪种喂法，之后的 token 出得一样快。聊天时打的一句话往往就这么短。
   - **一趟里多一个位置要花多少时间**，即草稿规则在测到第一趟之前的假设（`STBL_VPRIOR_AS`，由 `models/mistral_large5/load.cu` 的 `ml5_rule_defaults` 设置）。规则只验证值得在一趟里占一个位置的草稿。它原来假设这个位置只花从内存读它的专家的时间，2.6 ms；专家全部在缓存里时，这是对的。缓存只放下 15% 时，多一个位置让一趟长 64 ms，因为它的专家要从 SSD 读。现在，不在缓存里的那部分专家，有四分之一按从 SSD 读来算，速度取校准测出来的：在这个例子里多 31 ms。30 个 token 的回答，每秒 token 数在旧假设、新假设和不带草稿时分别是 9.4、11.5、12.2；100 个 token 的回答是 9.7、12.2、11.3。缓存放下一半专家时，30 个 token 的回答是 8.8、11.7、13.3，放下 86% 时是 27.7、30.5、30.6。（草稿的正确率与 `mtp.cu` 为 M1 记录的相同，54.6%。）所以用随机权重时，除非专家全部在缓存里，草稿带来的好处很小。真实文本会有多少专家不在缓存里，要用 M1 自己的权重来测。
   - **保持不变的。** `STBL_PF_SUB`，预填每次处理 256 个位置：512 个能省 4% 的时间，再多就没有好处了；但它的 buffer 更大，3.1 GiB 的缓存里，一趟只放得下 3,481 个位置，而不是 5,126 个，而每一趟都要重新读它的专家。规则对草稿头每一步的初始估价，3.1 和 2.6 ms，来自 DGX Spark：在这里，专家全部在缓存里时会稳定在 2.8，放下 15% 时在 6.3 到 6.5；但在对规则的模拟里，换别的初始值，速度最多只差 0.5%。
   - **速度检查的脚本能运行了。** 在这之前，`scripts/bench_suite.py` 在 Mac 上载入模型时就会停止。它让引擎测量 GPU 读权重和专家缓存 8 个槽的速度（`STBL_BW_PROBE=2`，写在每个结果旁边），而这个读没有 Metal 版本。现在有了（`metal/ops/bw_probe.metal`），读 256 MiB 是 361 到 374 GB/s；同样多的字节作为矩阵乘以一列时，读的速度是 368。8 个槽一共只有 27 MB，所以别的程序使用 GPU 会影响这个数：四次载入是 397 到 457 GB/s，第五次是 91。`metal/test_launch.cpp` 检查核函数的每个线程只读自己的值、一个不漏，并把速度与乘法的相比；`metal/test_model.py` 用一个两轮的样本运行这个脚本，把它的 token 与普通解码的对比（`suite`）。有意放进去的 10 个错误，测试每个都找得出。
   - **检查。** 这些数都不改变任何输出。`metal/test_model.py` 检查缓存里的专家多和少时规则的假设（`prior`），以及从多少个位置起逐层预填；它的对比现在从 16 个位置的预填开始，也包括草稿头的状态。有意放进去的 12 个错误，测试每个都找得出。

*退出标准：* README 里的速度检查，在阶段 0 第 9 项的 macOS 协议下运行，每个数字旁边都写明机器和模型。

### 阶段 6：更多模型与格式（每个 L）

每个 PR 一个模型，按 CONTRIBUTING 的要求，顺序按模型大小和已经写好的核函数来排。派生副本放最后。第一个是 Qwen4-35B-A3B，[docs/qwen4-metal.zh-CN.md](qwen4-metal.zh-CN.md) 是它的计划，也写明已经做了什么、检查了什么。

### 步骤与依赖关系

下面的步骤就是上面各阶段的条目。条目里的几个部分如果能各自开始或结束，就拆开（2.1a 与 2.1b、核函数分组 3.1a 到 3.1g、0.9a 与 0.9b）；一个阶段的退出标准，只要有别的步骤在等它，就单独算一步（E1、E3a、E3b）。编号是条目的编号，不是工作的先后顺序：2.2 要等 2.4，3.3 要等 3.4。这是对顺序的提议，依据是计划和对代码的阅读，没有任何测量。

从 A 指向 B 的箭头表示 B 要从 A 的结果出发：A 没做完，B 就不能开始，或者不能做完。只画出、也只列出其他箭头推不出来的箭头，所以一个步骤列出的是它最后要等的东西，它同时也要等那些东西所等的一切。图把计划分成三部分来画，某张图里的灰色虚线框是另一张图里的步骤。圆角框是阶段 0 的预研，六边形收尾一个阶段或检查它，颜色是阶段。

**图 1。** 阶段 0 到 2：预研、主机端和 shim。

```mermaid
flowchart LR
    n0_1(["0.1 指针模型<br/>与驻留"])
    n0_2(["0.2 CPU 在 event<br/>处能看到什么"])
    n0_3(["0.3 每层的往返"])
    n0_4(["0.4 与 CUDA<br/>比特是否一致<br/>(DGX Spark)"])
    n0_5(["0.5 4 位解码<br/>吞吐"])
    n0_6(["0.6 最低版本"])
    n0_7(["0.7 GPU 时间上限"])
    n0_8(["0.8 Threadgroup<br/>内存审查"])
    n0_9a(["0.9a 官方<br/>参考数据<br/>(DGX Spark)"])
    n0_9b(["0.9b macOS<br/>速度协议"])
    n0_10(["0.10 内存限制"])
    n0_11(["0.11 核函数清单<br/>与向量<br/>(DGX Spark)"])
    n1_1["1.1 Darwin 构建<br/>与 stub shim"]
    n1_2["1.2 macOS<br/>doctor"]
    n1_3["1.3 读盘模块"]
    n1_4["1.4 内存估算"]
    n1_5["1.5 POSIX 缺口"]
    n1_6["1.6 主机端文件里的<br/>设备代码"]
    n1_7["1.7 像素<br/>不一致"]
    nE1{{"E1 主机端<br/>能在 Mac 上跑<br/>(CUDA 工具链)"}}
    n2_1a["2.1a shim<br/>内存"]
    n2_1b["2.1b stream、event<br/>与错误"]
    n2_4["2.4 Metal 库的<br/>构建与 canary"]
    n2_2["2.2 launch<br/>辅助函数"]
    n2_5["2.5 预算的<br/>强制执行"]
    n2_3{{"2.3 shim 测试<br/>与测试框架"}}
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

**图 2。** 阶段 3：M1 的结果正确。

```mermaid
flowchart LR
    n2_3{{"2.3 shim 测试<br/>与测试框架"}}
    n0_11(["0.11 核函数清单<br/>与向量<br/>(DGX Spark)"])
    n0_4(["0.4 与 CUDA<br/>比特是否一致<br/>(DGX Spark)"])
    n0_8(["0.8 Threadgroup<br/>内存审查"])
    n1_6["1.6 主机端文件里的<br/>设备代码"]
    nE1{{"E1 主机端<br/>能在 Mac 上跑<br/>(CUDA 工具链)"}}
    n2_5["2.5 预算的<br/>强制执行"]
    n0_7(["0.7 GPU 时间上限"])
    n0_9a(["0.9a 官方<br/>参考数据<br/>(DGX Spark)"])
    n3_2["3.2 核函数<br/>测试框架"]
    n3_1a["3.1a 公共函数<br/>与转换"]
    n3_1b["3.1b 残差、norm、<br/>逐元素"]
    n3_1c["3.1c 稠密乘积、<br/>router、输出头"]
    n3_1d["3.1d Gated<br/>DeltaProduct"]
    n3_1e["3.1e 稀疏 MQA、<br/>DSA indexer"]
    n3_1f["3.1f 被选专家<br/>(解码)"]
    n3_1g["3.1g 预填形式"]
    n3_4["3.4 M1 在 Mac 上<br/>解码"]
    n3_3["3.3 Mac 上的<br/>逐层预填"]
    nE3a{{"E3a 相同比特：<br/>预填、验证、<br/>解码"}}
    nE3b{{"E3b 与官方实现<br/>对比"}}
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

**图 3。** 阶段 4 到 6：`run` 与 `serve`、速度、更多模型。

```mermaid
flowchart LR
    nE3a{{"E3a 相同比特：<br/>预填、验证、<br/>解码"}}
    n3_3["3.3 Mac 上的<br/>逐层预填"]
    nE3b{{"E3b 与官方实现<br/>对比"}}
    n0_3(["0.3 每层的往返"])
    n3_4["3.4 M1 在 Mac 上<br/>解码"]
    n0_5(["0.5 4 位解码<br/>吞吐"])
    n3_1c["3.1c 稠密乘积、<br/>router、输出头"]
    n3_1f["3.1f 被选专家<br/>(解码)"]
    n3_1g["3.1g 预填形式"]
    n0_9b(["0.9b macOS<br/>速度协议"])
    n4_1["4.1 会话<br/>与采样"]
    n4_2["4.2 草稿头"]
    n4_3["4.3 图片"]
    n4_4{{"4.4 安装步骤、<br/>全新克隆"}}
    n5_1["5.1 往返"]
    n5_2["5.2 解码核函数<br/>达到门槛"]
    n5_3["5.3 基于 simdgroup_matrix<br/>的预填"]
    n5_4["5.4 校准、缓存、<br/>预取"]
    n5_5{{"5.5 调过的常数、<br/>速度检查"}}
    n6_1["6.1 更多模型"]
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

各步骤及其所等的东西。最后一列写这一步在哪里做。

| 步骤 | 内容 | 需要 | 在哪里做 |
|---|---|---|---|
| 0.1 | 第 5.3 节的指针模型，能不能配合约 25 GiB 的缓存、每块最大 18.72 GiB 的 buffer 工作？一个 command buffer 能用多少个 buffer？ | — | Mac |
| 0.2 | event 信号之前写的数据，在流里后面的工作仍在运行时，CPU 看到 event 后是否可见？shim 在 `cudaEventRecord` 处遵守的规则。 | — | Mac |
| 0.3 | 第一版移植接受每层 0.12 到 0.21 ms，还是先做 GPU 端的专家缓存查找？ | 0.2 | Mac |
| 0.4 | M1 调用的库函数里，哪些在 DGX Spark 和 Mac 上跑出相同的比特？ | — | Mac 与 DGX Spark |
| 0.5 | 4 位解码核函数只达到只读核函数的 34% 到 37%（第 3.6 节）：把它提到 70% 的门槛，或者用计数器数据解释这个上限。 | — | Mac |
| 0.6 | 最低的 macOS、Xcode、Metal 语言版本和 GPU family；只装 Command Line Tools 时 `makeLibrary(source:)` 能不能用。 | — | Mac |
| 0.7 | 一个 command buffer 最长能跑多久，macOS 才会把它停掉；切分预填的规则。 | — | Mac |
| 0.8 | M1 路径上的核函数请求的动态共享内存，与 32 KiB 对照。 | — | 读源码 |
| 0.9a | 官方实现对每个 prompt 跑两次，再用同样的 prompt 跑 `main`：参考文件。 | — | DGX Spark |
| 0.9b | 提出 Mac 上速度检查的冷启动协议的那个 issue。 | — | 一个 issue |
| 0.10 | 超过工作集会怎样；`currentAllocatedSize` 是否跟着 shim 走；哪些计数器能说明还有多少空闲；M1 的固定部分。 | 0.1 | Mac；超过工作集的那部分要用内存更多的 Mac |
| 0.11 | 在 CUDA 构建上用阶段 3 第 4 项的设置跑一次 M1：它启动的入口及其形状，以及每个的输入与输出，作为测试向量。 | — | DGX Spark |
| 1.1 | `Makefile` 的 Darwin 分支；shim 头文件，其中的 GPU 调用会带着清楚的报错失败；仅主机端的程序能构建。 | — | Mac |
| 1.2 | macOS 版 `stblarge doctor`，带阶段 1 第 2 项的检查，以及 `docs/doctor.md` 里的 macOS 小节。 | 0.6, 0.10, 1.1 | Mac |
| 1.3 | 第 5.3 节的读盘模块，带一个把每个字节与文件对比的测试。 | — | Mac |
| 1.4 | 用空闲内存和工作集代替 `MemAvailable`；第 5.4 节的预算。 | 0.10, 1.1 | Mac |
| 1.5 | `posix_fadvise`、`O_DIRECT`、`cpu_set_t`、`MAP_POPULATE`、`STATX_DIOALIGN`，以及 `serve.py` 和 `scripts/bench_suite.py` 里的 `/proc`。 | 1.1 | Mac |
| 1.6 | `core/leaf.cu`、`core/sample.cu` 和 `models/mistral_large5/prefill.cu`（从 3.4 起还有 `p7c.cu`）的设备代码在 macOS 上去掉；相关入口在 4.2、4.1、5.3 之前会带着清楚的报错失败。 | 1.1 | Mac |
| 1.7 | `test_mistral_images.py` 里不一致的图：弄清原因并修好，或者写明这是 macOS 的差异。 | — | Mac |
| E1 | 库能构建并加载；`doctor` 和 `list` 给出结论；仅 CPU 的测试通过；读盘模块的测试通过；`scripts/cmp_build.sh` 发现 CUDA 构建没变。 | 1.2, 1.3, 1.4, 1.5, 1.6, 1.7 | Mac；`scripts/cmp_build.sh` 要有 CUDA 工具链 |
| 2.1a | 分配、CPU 指针与 GPU 地址之间的对应表、锁页主机内存、`cudaMemcpy` 和 `cudaMemset`。 | 0.1, 1.1 | Mac |
| 2.1b | stream、event、错误（带 `CK()` 打印的名字）和引擎做的设备查询。 | 0.2, 1.1 | Mac |
| 2.4 | 离线构建 `.metal` 文件（`fp contract(off)` 和 safe math）、启动时载入库，以及 canary 核函数。 | 0.6, 1.1 | Mac |
| 2.2 | 找到 pipeline、转换指针、设置参数并 dispatch。 | 2.1a, 2.1b, 2.4 | Mac |
| 2.5 | shim 对占用计数，超出预算的分配带着点明选项的信息失败。 | 2.1a, 1.4 | Mac |
| 2.3 | 对每个 shim 函数各有一个对照 CPU 的测试；用 event 排序的两个 stream；指针表核函数；每条错误路径；带与不带构建参数的 canary 核函数；`numpy` 与 `ctypes` 的测试框架。 | 2.2 | Mac |
| 3.2 | double 精度的 CPU 参考，以及 0.11 的向量的加载器。 | 2.3, 0.11 | Mac |
| 3.1a | `ops/common.cuh` 的 Metal 对应物（BF16 舍入、按 CUDA 的 lane 顺序做 SIMD-group 求和、除法与平方根、按 0.4 的结果处理库函数）；E4M3、E8M0、BF16 的转换，对全部编码和全部 2^32 个 float 做测试。 | 3.2, 0.4 | Mac |
| 3.1b | 10 个入口：`stbl_ml5_read`、`_write`、`_layernorm`、`_rmsn`、`_add_rmsn`、`_qdq`、`_act`、`_add`、`_mx_weight`、`_mx_pack`。 | 3.1a | Mac |
| 3.1c | `stbl_ml5_mx_gemv` 和 `_mx_gemv_strided`，以及 0.11 列出的共享 BF16 乘积、router 和输出头。 | 3.1a | Mac |
| 3.1d | 5 个入口：`stbl_ml5_gdp_conv`、`_gdp_prep`、`_gdp_rec`、它的预填形式 `_gdp_rec_pf`、`_gdp_out`。 | 3.1a | Mac |
| 3.1e | 5 个入口：`stbl_ml5_kv_write`、`_idx_post`、`_idx_select`、`_idx_select_at`、`_attn`。 | 3.1a | Mac |
| 3.1f | 2 个入口：`stbl_ml5_xgemv` 和 `_xsum`；它们的参数结构最多放 16 个矩阵、每个 8 列，指针是 GPU 地址。 | 3.1a | Mac |
| 3.1g | 7 个入口：`stbl_ml5_attn_mh`、`_idx_score_t`、`_gemm_pf`、`_mx_gemm_pf`、`_xpf`、`_pf_scatter`、`_xsum_pre`；以及 3 个共享入口：`stbl_pf_embed`、用于 BF16 的 `stbl_pf_strided`（router）、`stbl_pf_mat_bytes`。tensor core 形式 `_xtc_limbs` 和 `_xtc` 在 5.3 之前会带着清楚的报错失败。 | 3.1c, 3.1d, 3.1e, 3.1f, 0.8, 1.6 | Mac |
| 3.4 | 载入并解码文本，用 `STBL_GRAPH=0`、`STBL_PDL=0`、`STBL_DSPARK=0`、`STBL_ML5_PF_XTC=0` 和 `STBL_CALIB=0`，不带图片。 | E1, 2.5, 3.1b, 3.1c, 3.1d, 3.1e, 3.1f | Mac |
| 3.3 | 一次的所有位置先过完一层再过下一层，按 0.7 的规则切成若干段。 | 3.4, 3.1g, 0.7 | Mac |
| E3a | 预填、验证和解码，对同样的位置给出相同的比特，不管一批有几个位置。 | 3.3 | Mac |
| E3b | `scripts/compare.py` 与官方实现对比；如果 0.4 以比特一致告终，也与 `main` 对比；附上原始数据。 | 3.3, 0.9a | Mac |
| 4.1 | `run` 和 `serve` 里的会话与采样，带上 `core/sample.cu` 的 4 个核函数（`serve.py` 的 Sampler 在 GPU 上的那一部分）。 | E3a | Mac |
| 4.2 | 草稿头（`mtp.cu`），带上 `core/leaf.cu` 的 3 个核函数。 | E3a | Mac |
| 4.3 | 图片：视觉塔的核函数（`kernels_vision.cu`，6 个核函数）和它的主机端代码（`vision_tower.cpp`、`vision_pre.py`）；`docs/images.md` 里加一条 macOS 说明。它还要等 1.7 的像素和 0.8 的审查，3.3 已经隐含了这两项。 | 3.3 | Mac |
| 4.4 | 写进 README 的安装步骤（由维护者来写）；从全新的克隆开始，一次 `stblarge run` 和一次 `stblarge serve` 能用。 | 4.1, 4.2, 4.3, E3b | Mac |
| 5.1 | 每层的往返，按 0.3 的结论处理。 | 0.3, 3.4 | Mac |
| 5.2 | 4 位解码核函数和稠密乘积，达到 0.5 的门槛。 | 0.5, 3.1c, 3.1f | Mac |
| 5.3 | 基于 `simdgroup_matrix` 的预填，自己对精确性做论证，并用专门构造来击穿它的输入去测；它取代 3.1g 里的 tensor core 形式。 | 3.1g | Mac |
| 5.4 | Mac 上的 `core/calib.cu`、对照 swap 与内存压力的缓存估算、预取深度，以及读与计算的重叠。 | 3.4 | Mac |
| 5.5 | 调过的常数，每个都写明是在哪台 Mac 上调的；README 里的速度检查，在 macOS 协议下运行。 | 5.1, 5.2, 5.3, 5.4, 0.9b, E3b, 4.2 | Mac |
| 6.1 | 每个 PR 一个模型；派生副本放最后。 | 4.4 | Mac |

箭头说明了什么：

- 13 个步骤什么都不用等，可以马上开始：0.1、0.2、0.4、0.5、0.6、0.7、0.8、0.9a、0.9b、0.11、1.1、1.3、1.7。其中只有 0.4、0.9a 和 0.11 需要 DGX Spark。
- 最长的链有 13 步，例如 0.1、2.1a、2.2、2.3、3.2、3.1a、3.1b 到 3.1f 中的一个、3.4、3.3、E3a、4.1、4.4、6.1。
- 核函数分组 3.1b 到 3.1f 互不等待：每组只等 3.1a。3.4 等这五组全部做完，3.1g（预填形式）等 3.1c 到 3.1f。
- 阶段 2 不用等阶段 1 结束。2.1a、2.1b 和 2.4 只需要 1.1 以及预研 0.1、0.2 和 0.6；2.5 还需要 1.4。
- 5.2 和 5.3 针对单个核函数：5.2 需要 0.5、3.1c 和 3.1f，5.3 需要 3.1g。两者都不用等整个模型（3.4）。
- 4.1 和 4.2 等 E3a，因为会话和草稿都依赖比特相同。4.3 等 3.3，不等那些检查。
- 4.4 等 E3b，所以安装步骤要等与官方实现的对比，也就是要等需要 DGX Spark 的 0.9a。

## 7. 每一步怎么检查

| 检查什么 | 怎么检查 | 在哪里做 |
|---|---|---|
| 一个核函数 | 仓库里的一个测试（`stbl/metal/test_*.py`，以及各模型核函数旁的测试）：核函数对照 CPU 上同样的算术（`metal/harness.py`），逐位相同，库函数也包括在内，旁边再放一个 double 的和；也对照 CUDA 核函数的参考向量，只用 IEEE 运算的核函数要逐位相同，每个库函数用以末位单位（ULP）计的界，来自阶段 0 第 4 项。 | Mac |
| 构建参数 | 一个 canary 核函数，在 contraction 或 fast math 打开时它的结果会变。 | Mac |
| 最低的 macOS | 主机端代码按它编译：用了更新的调用又没有加判断，构建就会停下。`stbl/test_backends.py` 检查 Makefile 和 `doctor` 写的是同一个版本。 | Mac |
| 权重 | 载入之后，缓存槽里的字节与文件的字节逐层相等（`metal/test_weights.cpp`）。不量化，不调整。 | Mac |
| 内存限制 | `--cache-max-gib` 取两个大小，再改 `--reserve` 和 `--ctx`：token 逐位相同，shim 占用的字节不超出预算（`metal/test_model.py`）。超出预算的分配会带着点明该改哪个选项的信息失败。 | Mac |
| Mac 构建与它自己比 | 同样的位置，预填、验证和解码给出相同的比特，不管批怎么分；保存再载入的状态也一样；`run` 和 `serve` 的回答就是这些比特给出的 token，对图片也是（`metal/test_model.py`）。 | Mac |
| Mac 与官方实现比 | `scripts/compare.py`，用阶段 0 第 9 项的参考文件：第一个不同的 token，以及每一步 logits 的最大差和 KL 散度。结果拿官方实现自己与自己的差异来衡量（技术报告第 5.6 节）。分支的原始 `SAMPLE.ids.json` 和 `SAMPLE.json` 作为附件，这是 CONTRIBUTING 对 `main` 在该硬件上跑不了的情形所要求的。prompt 用 `scripts/prompts_train.json`，不用那 13 个样本。 | Mac，参考数据要用 DGX Spark |
| Mac 与 `main` 比 | 如果阶段 0 第 4 项以比特一致告终：同样的 prompt 在 DGX Spark 和 Mac 上各跑一遍，logits 逐位比较。 | Mac 和 DGX Spark |
| CUDA 构建 | `metal/test_cuda_build.py`：make 在 Linux 上执行的命令，以及它们读取的文件，与 `main` 的对比。`scripts/cmp_build.sh`：改动前后，主机端代码逐条指令对比，每个核函数的 SASS 也逐个对比。 | 前者 Mac；后者要有 CUDA 工具链，不需要 GPU |
| Python 一侧 | CONTRIBUTING 里仅 CPU 的测试。 | Mac |
| 速度 | README 里的速度检查，用 macOS 协议。 | Mac |
| 用户的路径 | 一份全新的克隆，按 README 的步骤，一次 `stblarge run`。 | Mac |

## 8. 风险

| 风险 | 已知情况 | 怎么应对 |
|---|---|---|
| 每层一次主机端往返 | 每次 0.15 ms；对 M1 是每个 token 4.1 ms，相当于百分之三的未命中（阶段 0 第 3 项）。从步骤 5.1 起，GPU 在这段时间里有事可做：没有专家未命中时，一趟里它有 97% 的时间在忙。 | 阶段 5 第 1 项 |
| SSD 比 Spark 的慢 | 6.2 对 11.35 GiB/s，只测了一台 Mac | 缓存和预取更重要；阶段 0 第 3 项的上限会说明重要多少。`doctor` 像现在这样报告读速度。 |
| 内存 | 工作集是 32 GiB 里的 24.96 GiB。非专家权重、KV 缓存和专家缓存必须装得下，而 swap 会与 SSD 读取争抢带宽。 | 第 5.4 节；阶段 0 第 10 项；阶段 1 第 4 项；阶段 5 第 4 项。 |
| 指针模型与驻留 | 一个核函数通过地址表读了 64,000 块 buffer。核函数拿到错误的地址时会用 0 去计算，没有任何报告。 | 阶段 0 第 1 项：launcher 检查每个指针。核函数的测试对比每一个输出。 |
| CPU 能看到什么，什么时候看到 | 只有放在 command buffer 末尾的信号，才会在后面的工作还在跑时就到（第 3.5 节）。 | 阶段 0 第 2 项：record 结束 command buffer |
| 舍入 | Metal 不特别指定就按 fast math 编译。库函数在末位上可能与 CUDA 的不一致。 | 编译参数和 canary（第 5.3 节）；阶段 0 第 4 项 |
| 32 KiB 的 threadgroup 内存 | M1 的 CUDA 核函数有 6 个用得更多。它们都有了 Metal 的做法，最多用 17.5 KB。 | 阶段 0 第 8 项 |
| 会被 macOS 停掉的 GPU 工作 | threadgroup 跑 30 ms 或更久的启动，有一些被停掉了。由短 threadgroup 组成的长 command buffer，试到 0.5 s 都没有被停（3.8 节）。 | 阶段 0 第 7 项：threadgroup 最多 3 ms。command buffer 最多 64 次启动（阶段 3 第 3 项） |
| 工具链 | 测的这台 Mac 有 Xcode 27.2 及其 Metal 工具链。系统自带的 Python 是 3.9.6，而项目要求 3.12。 | 阶段 0 第 6 项；`doctor` 指出缺的是哪一块 |
| 只有一台机器 | 只测了一台 32 GiB 的 M2 Max 和一块 SSD。其他芯片、内存大小和 SSD 都没有测。 | 最低要求在阶段 0 第 6 项里定，每个调过的常数都写明是哪台 Mac。 |
| 模型本身还没有跑过 | 一个有它的各种层、权重随机的小模型能解码，并与 PyTorch 写的参考实现一致（阶段 3 第 4 项）。M1 的 63 GB 不在测的这台 Mac 上。 | E3b |

## 9. 给维护者的问题

1. shim 这个做法能接受吗：主机端代码不变，在 macOS 上当 C++ 编译；核函数是新的 Metal 文件；`Makefile` 里加一个 Darwin 分支；共享文件里含设备代码的地方，加简短的条件编译？
2. Mac 上的速度检查，用阶段 0 第 9 项的协议可以吗？冷启动与 DGX Spark 上的相同。新的地方是：构建之后先跑一个不计数的样本，每个样本之前要停顿，最后把第一个样本再跑一次，以及数字旁边要写明的内容。这需要开一个 issue（CONTRIBUTING，“Same measurement”）。
3. 在 Mac 上，与官方实现对比、并参照官方自己的差异，够不够满足“Same output”？有 DGX Spark 的人可以来生成参考文件吗？如果阶段 0 第 4 项显示比特一致，`main` 的比特能不能作为标准？
4. macOS 上的构建可以要求有带 Metal 工具链的 Xcode 吗？其实可以不要：引擎可以在载入时用 macOS 自带的编译器编译核函数，第一次用 1.3 s（阶段 0 第 6 项）。那样只要 Command Line Tools 就够了。应该总是这样做，还是只在没有工具链时这样做？
5. 以 macOS 15 和 M1 的 GPU 家族作为最低要求合适吗（阶段 0 第 6 项）？这是代码所需要的，但只在 macOS 26.6.2 和 27.3.1 的 M2 Max 上试过。
6. NemoChonk 是合适的第一个模型吗？它最小，而且不需要副本。
7. macOS 上的安装步骤需要 Python 3.12 或更新，而系统自带的是 3.9.6。README 该指向哪个来源（Homebrew、python.org、uv）？
8. Mac 默认该给引擎多少内存？计划从 Metal 的工作集和系统的空闲内存出发，并留出 DGX Spark 上 `run` 留的 4.1 GiB 留白。在测的这台 Mac 上，这刚好够：用一个与 M1 一样大的检查点，内存压力一直正常，也没有换出；只留 3 GiB 时，两次里有一次变成了警告（阶段 5 第 4 项）。`serve` 默认一共留出 15 GiB 空闲，内存只有 32 GiB 时这太多了：可用 21 GiB 时，M1 大小的模型没有载入，因为按 `serve` 默认的 `--ctx` 65536，光它的权重和 buffer 就占 7.6 GiB；有一次可用 13.7 GiB，不加 `--reserve 0`，连步骤 3.4 的小模型也没有载入。macOS 上 `serve` 该少留一些吗？草稿头的 1.1 GiB 本来可以放专家，内存再小也该默认打开它吗？用随机权重时，除非专家全部在缓存里，它带来的好处很小（阶段 5 第 5 项）；要看用 M1 自己的权重时它能带来多少收益。

## 10. 建议的文件布局

已经有的：

```
stbl/metal/
  shim/                  cuda_runtime.h, cuda.h, cuda_bf16.h, cuda_fp8.h：主机端代码用到的 CUDA 调用；darwin_compat.h 和
                         linux/io_uring.h：用到的 Linux 接口
  metal_runtime.mm       GPU、核函数库与其中的 pipeline、canary
  mem_runtime.mm         buffer 与它们的对应表、预算、专家缓存可以拿的内存
  stream.mm              stream 和 event，以及排在它们顺序里的拷贝和填充，后者的核函数在 runtime.metal
  cuda_shim.cpp          其余的 CUDA 调用：错误、设备、内存，以及被拒绝的那些
  reader.cpp, proc.cpp   用 pread 实现的 io_uring 系统调用；引擎向 /proc 和 /sys 要的内容
  img_area.cpp           OpenCV 的 INTER_AREA，比特与它的 Linux 构建相同
  launch.h, launch.cpp   Metal 核函数的 launch()，以及对参数的检查
  ops/common.h, math.h   核函数共用的部分：ops/common.cuh 的辅助函数，以及库函数
  ops/gemv.h             一个矩阵与任意多列的乘积，权重可以是任何格式；gemv_mx6.h：其中 MXFP6 的权重
  ops/matrix.h           GPU 的 SIMD-group 矩阵上的乘积，比特与其他核函数相同，前提是 GPU 这样舍入
  ops/row.h              一个 threadgroup 处理一行值时的读和写
  ops/argmax.h           几个 argmax 的合并
  ops/*.metal, ops/*.mm  共享核函数与它们的 launcher，C 函数与 stbl/ops/*.cu 相同：act_quant、argmax、bw_probe、
                         draft_screen、embed、expert_cols、gemv_fp8_b128、gemv_mx6、gemv_n、head_bf16、head_screen、moe_sum_w、
                         router_sigmoid、router_softmax、swiglu_bf16；
                         以及 core/leaf.cu 和 core/sample.cu 的核函数
  gen_stubs.sh           为每个还没有 Metal 版本的入口生成一个会抛出错误的函数
  canary.metal           检查编译参数和 quad-group 线程的核函数
  test_*.py, test_*.cpp  测试；test_programs.py 构建并运行其中的 C++ 程序，harness.py 供核函数的测试使用，
                         test_drive.h 是读盘的测试要向 macOS 问的内容，small_model.py 和 small_qwen.py 生成
                         整个模型的测试所用的检查点
stbl/models/mistral_large5/
  kernels_*.metal, *.mm  NemoChonk 的核函数，每个文件对应同名的 .cu 文件，以及它们的 launcher：ml5
                         （含 kernels_ml5_pf.cu 的核函数）、ml5_mx、mtp、vision
stbl/models/qwen4_exp/
  kernels_vision.*       写入一个序列里图片各行的核函数，NemoChonk 也用它
  kernels_hc.*, kernels_misc.*, kernels_gdn.*, kernels_qsa.*, kernels_ple.*, kernels_bf16x.*, kernels_nvfp4.*, kq_dense_dev.h
                         到目前为止 Qwen4-35B-A3B 的核函数（docs/qwen4-metal.zh-CN.md），以及它们共用的部分
  kernels_off.mm         这个模型里不需要核函数的部分
stbl/models/glm5_next/
  kernels_misc.*         它的 FP8 专家的激活，Qwen4-35B-A3B 的 FP8 专家也用它
stbl/Makefile            一个 Darwin 分支；Linux 的规则不动
stbl/backends.py         后端表：CUDA、Metal
stbl/doctor.py, serve.py, vision_mem.py
                         macOS 分支
```

核函数部分的提议：

```
stbl/metal/ops/*.metal, ops/*.mm                         一次运行会用到的其他共享核函数
```

Makefile 的 Darwin 分支会收进这些目录里的每个 `.metal` 和 `.mm`。
