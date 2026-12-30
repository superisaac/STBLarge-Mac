<!-- docs/qwen4-metal.md is this page in English: change them together. -->
# Metal 上的 Qwen4-35B-A3B：计划

本文是让 Qwen4-35B-A3B（`qwen4_moe`）在 Apple 芯片的 Mac 上运行的计划，也就是 [docs/metal.zh-CN.md](metal.zh-CN.md) 的步骤 6.1 用在这一个模型上。那份文档讲的移植方法（Metal 上的 CUDA runtime、读盘模块、内存、CONTRIBUTING 的规则、核函数怎么检查）在这里同样适用，不再重复。**目前只做完了步骤 1、2、3a 和 3b。** 引擎在 Mac 上仍然只能跑 NemoChonk（那份文档里叫 M1），`run` 和 `serve` 遇到这个模型会报错拒绝。

**计划从 BF16 发布版开始，不是从 FP8 发布版开始。** 为什么这样定，又为什么接着很快就做 FP8，见[第 2 节](#2-用哪个发布版先-bf16再-fp8)。

每个数字都写明来历。“测的这台 Mac”是一台 Apple M2 Max，32 GiB 内存，macOS 27.3.1。各种大小读自发布文件的文件头，没有下载任何权重。“算出来的”是指由这些数字推算。其余都是计划。一个步骤做完后，它那一节会改写成实际做了什么、检查了什么。

| 步骤 | 内容 | 规模 | 需要 | 状态 |
|---|---|---|---|---|
| 1 | 注册这个模型，开关取适合 Mac 的值，不需要核函数的入口给出回答 | S | — | 已完成 |
| 2 | 一个权重随机的小检查点，以官方代码作它的参考 | M | 1 | 已完成 |
| 3a | 核函数：残差流的混合、共享专家 | M | — | 已完成 |
| 3b | 核函数：线性注意力 | M | — | 已完成 |
| 3c | 核函数：稀疏注意力和它的 indexer | L | — | 未开始 |
| 3d | 核函数：n-gram 表的行 | S | — | 未开始 |
| 3e | 核函数：router、BF16 专家、输出头 | M | — | 未开始 |
| 4 | 文本，一次一个位置，与参考对比 | M | 2, 3a 到 3e | 未开始 |
| 5 | 预填；预填、验证和解码给出相同的比特 | M | 4 | 未开始 |
| 6 | `run`、`serve`、`doctor` | S | 5 | 未开始 |
| 7 | FP8 发布版 | M | 6 | 未开始 |
| 8 | 用发布的权重第一次运行 | S | 6，用 FP8 还要 7；先决定下载哪个 | 未开始 |
| 9 | 速度 | L | 5；先做哪一项看 8 | 未开始 |
| 10 | 草稿头 | M | 5 | 未开始 |
| 11 | 图片 | M | 5 | 未开始 |
| 12 | BF16 发布版的 F11 副本 | M | 6 | 未开始 |

S、M、L 只用来在各步骤之间比较大小，不是日期。编号就是建议的先后顺序。每一步做什么，见[第 7 节](#7-各个步骤)。

## 1. 目标与范围

`stblarge run Qwen/Qwen4-35B-A3B` 和 `stblarge serve Qwen/Qwen4-35B-A3B` 在 Mac 上能像在 DGX Spark 上一样回答：先做文本，以后再加上草稿头和图片。主机端代码仍是引擎自己的，为 macOS 编译；权重保持发布版的精确比特。

**NemoChonk 照旧能跑。** 两个模型在同一个库里，引擎按检查点的 config.json 里的 `model_type` 选用 recipe。从步骤 1 起，两个 recipe 都已注册，NemoChonk 的测试照旧通过。两个模型共用 `stbl/metal/ops` 里的 launcher 和核函数，步骤 1 改了其中三个 launcher：`router_sigmoid.mm`、`gemv_n.mm` 和 `head_screen.mm`。所以每一步之后都要跑 NemoChonk 的测试（第 8 节）。

不在本计划里的：

- Qwen3.8-Flash-Next（`qwen4_exp`）。它用同一份 recipe，尺寸不同；它的 4 位发布版还要另写核函数。
- 大于 1 的 `serve --parallel`、集群模式和 `STBL_PF_FAST`。
- 较早的副本 `f12` 和 `f12res`。对这个模型，`model.json` 列的是 `f11` 的那两份。

## 2. 用哪个发布版：先 BF16，再 FP8

引擎能跑的是 BF16 发布版：`stbl/models/qwen4_moe/model.json` 写的就是它，这个模型的其他格式 recipe 都不读。官方另外还有一个 FP8 发布版。下表列出这两个，中间一列是 BF16 发布版加上引擎在 Linux 上为它生成的副本：

| | BF16 | BF16 加上 F11 副本 | FP8 |
|---|---|---|---|
| 仓库 | `Qwen/Qwen4-35B-A3B`，c93e56b | 同左 | `Qwen/Qwen4-35B-A3B-FP8`，96ea0a8 |
| Linux 上的引擎 | 能跑 | 能跑，副本生成之后就是默认 | 不读 |
| 下载 | 113.6 GB | 113.6 GB | 60.2 GB |
| 占用硬盘 | 113.6 GB | 163 GB；下载和转换一共要有约 264 GB 空闲（README） | 60.2 GB |
| 专家（不算共享专家），连同草稿头的 | 66.0 GB | 46.8 GB | 33.0 GB |
| 一个专家 | 6.00 MiB | 约 4.25 MiB | 3.00 MiB |
| n-gram 表，留在硬盘上 | 41.0 GB | 41.0 GB | 20.5 GB |
| 文本要用的其他权重，在内存里 | 5.4 GiB | 约 4.6 GiB | 5.4 GiB |
| 一个 token 的 320 个专家全都不在缓存里时，要读 | 1.88 GiB，302 ms | 1.33 GiB，214 ms | 0.94 GiB，151 ms |
| 10 GiB 的缓存放得下 | 17% 的专家 | 24% | 33% |
| 假如每个专家被用到的机会相同，一个 token 的读盘时间 | 252 ms | 164 ms | 101 ms |

最后三行是按测的这台 Mac 的 SSD 速度 6.2 GiB/s 算出来的；它读 1、2、4 MiB 的块是 6.0 到 6.2。10 GiB 的缓存是对这台 Mac 有约 21 GiB 可用内存时的估计。真实文本多半会偏重某些专家，那样能在缓存里找到的就比最后一行假设的多。多多少，现在不知道。

**FP8 发布版里只有两样东西是 FP8：** 一是专家，存成 E4M3 编码，每个 128 × 128 的块有一个 fp32 的缩放系数；二是 n-gram 表，也是 E4M3 编码，整张表只有一个缩放系数。BF16 发布版的其他 1,256 个张量，在里面都有同名的，类型和形状也相同（没有比较数值）。所以本计划的核函数两个发布版都能用，只有专家的乘积、乘积之间的激活和表行的转换除外。

FP8 还缺下面这些，在任何平台上都是（读代码得出）：

- recipe 要求一层的专家是两个合并在一起的 BF16 张量。FP8 发布版里，每个专家有三个矩阵，各带自己的缩放系数。引擎为 GLM-5.3-Flash 读的就是这种布局（`stbl/models/glm5_next/load.cu` 和 `experts.cu`），它的乘积也有 CUDA 核函数。
- 按官方的算法，这些乘积的输入也要量化成 FP8，每 128 个值一组。Transformers 5.27.1 只在 CUDA GPU 或 XPU 上这样算；没有这两种设备时，它在载入时就把权重转成 BF16。所以 Mac 上的参考要自己来做这套算术。
- 没有引擎在 Linux 上的运行结果可以对照。

**顺序就是这样来的。** 步骤 1 到 6 用 BF16 把文本跑通，用的是权重随机的小检查点，什么都不用下载。步骤 7 加上 FP8，步骤 8 才第一次用发布的权重运行。在 32 GiB 的 Mac 上，那一次用 FP8 更合适：下载只有约一半，每次未命中只读一半，缓存放得下的专家多一倍。BF16 仍然是对照的标准，因为它既能与官方实现比，也能与 Linux 上的引擎比。

## 3. 这个模型的各项数字

| | |
|---|---|
| 层 | 40 层，每层先是一个注意力，然后是一个 MoE。三层线性注意力（gated delta net，保存的是矩阵，不保存过去的位置）之后是一层稀疏注意力（由 indexer 选出最多 2,051 个过去的位置）：一共 30 层和 10 层 |
| 残差流 | 4 条，每条 2,048 个值。一层的两半各自开始之前，先把它们混合成一条；这一半的输出再写回全部 4 条 |
| 专家 | 每层 256 个，一个位置用其中 8 个；另有一个共享专家 |
| n-gram 表的行 | 第二层从一张大表里取 16 行加进来，取哪些行由最后 2 个和最后 3 个 token 决定：每个位置在 BF16 里是 4 KB，在 FP8 里是 2 KB |
| 草稿头 | 一层稀疏注意力，带它自己的 256 个专家；一次最多 7 个草稿 |
| 图片 | 一个 27 层的视觉塔，0.83 GiB |
| `--ctx` 32768 时的状态 | 0.89 GiB：每个稀疏注意力层 80 MB，草稿头的也算在内；其他层每层 2.5 MB（算出来的） |

对测的这台 Mac，这意味着：

- **GPU。** 专家全部在内存里时，它为一个 token 读的权重，BF16 是 6.2 GiB，FP8 是 5.3 GiB。按只读的核函数的 344 GiB/s，这要 18 ms 和 15 ms：不用草稿时，最多约每秒 55 个和 65 个 token（算出来的）。
- **往返。** CPU 每层要看一次 router 选了哪些专家：40 次 0.15 ms，一个 token 6 ms（由 docs/metal.zh-CN.md 第 3.5 节的数字算出来的）。
- **n-gram 表的行。** 读一个 token 的 16 行用 0.44 ms（中位数；十次里有一次是 0.74 ms 或更久），读 5 个位置的一趟所要的 80 行用 1.2 ms。测的时候用 16 个线程，绕过页缓存读 4 KiB 的块，位置随机，读的是其他文件，共 24.9 GiB。用 32 个线程时，硬盘每秒给出 196,000 行，所以 4,096 个位置的预填要为它的 65,536 行等约 0.3 s。走页缓存时一样快，但每一行会在那里留下 15 KiB。
- **预填。** 长 prompt 的一趟几乎会用到每一个专家：BF16 要读 60 GiB，用 9.7 s；FP8 要读 30 GiB，用 4.8 s（算出来的）。
- **专家全部放进内存。** FP8 约要 39 GiB，BF16 约要 69 GiB，其中 1.5 GiB 是各种 buffer，不带图片（算出来的）。专家缓存是一块 Metal buffer。如果别的 Mac 允许使用的内存比例与测的这台相同，也就是一共 78%、一块 buffer 58%，那么 FP8 要一台 64 GiB 的 Mac，BF16 要一台 128 GiB 的。

## 4. 已经有的

- Metal 上的 CUDA runtime、读盘模块、内存限制、校准、会话与采样：NemoChonk 已经在用。
- BF16 矩阵与 1 到 8 列的乘积、embedding、argmax，以及输出头和草稿头的筛选，连同它们的 MXFP6 和 MXFP4 拷贝。
- 文本的核函数要调用的库函数：exp、log1p、exp2 和 1/sqrt。只有 sqrt 是新的。
- recipe 的主机端代码：它能为 macOS 编译和链接，从步骤 1 起这个 recipe 在 macOS 上已经注册。
- 生成 F11 副本的转换程序能在 Mac 上构建。还没有用它们转换过东西。

## 5. 还缺的

刚注册这个 recipe 时，有 178 个入口（主机端代码用来启动核函数的 C 函数）没有 Metal 版本；不注册时是 126 个。步骤 1 写了其中 16 个，步骤 3 到目前写了 11 个，还剩 151 个。其中大多数属于其他模型、4 位的发布版，或者只有 CUDA 才有的形式。从 recipe 的代码看，BF16 的文本需要这 178 个里的 40 个，本计划一共需要 63 个。这份清单是否完整，到步骤 4 就会知道：调用一个缺少的入口会报错，并说出它的名字。

| 分组 | 入口 | 步骤 |
|---|---|---|
| 不需要核函数：各种大小、关着的形式、只需要记下来的设置、在 CPU 上算的一张表（17 个） | `stbl_qw_shape_ok`、`_gdn_rec_row`、`_mxfp8_xq_bytes`、`_gate1_default`、`_gate1_on`、`_qsa_par_default`、`_qsa_par_on`、`_qsa_par_pf`、`_qsa_par_forget`、`_pf_xbatch_default`、`_pf_xbatch`、`_xpipe_forget`、`_shpipe_forget`；`stbl_router_softmax_set`、`stbl_hb_open`、`stbl_hb_close`、`stbl_rope_table_il` | 1，已完成 |
| 残差流的混合、共享专家（7 个） | `stbl_qw_hc_norm`、`_hc_lowrank_act`、`_hc_mix`、`_hc_combine`、`_hc_combine_norm`、`_shared_act`、`_shared_gate` | 3a，已完成 |
| 线性注意力（4 个） | `stbl_qw_gdn_conv`、`_gdn_prep`、`_gdn_rec`、`_gdn_out` | 3b，已完成 |
| 稀疏注意力和它的 indexer（6 个） | `stbl_qw_qk_post`、`_kv_write`、`_qsa_attn`、`_idx_post`、`_idx_pool`、`_idx_select` | 3c |
| n-gram 表的行（2 个） | `stbl_qw_ngram_bf16`、`_ple` | 3d |
| 专家（3 个） | `stbl_qw_expert_bf16_gemv`、`stbl_swiglu2_bf16`、`stbl_moe_sum_wx` | 3e |
| 预填（1 个） | `stbl_qw_nvfp4_scatter` | 5 |
| 草稿头（2 个） | `stbl_qw_rms1p`、`stbl_bf16_to_f32_async` | 10 |
| 图片（15 个） | `stbl_qv_*` | 11 |
| F11 副本（6 个） | `stbl_gemv_f11`、`stbl_f11_decode`、`stbl_f11_cols`、`stbl_qw_f11w_m`、`_f11w_pair`、`_f11rd_cols` | 12 |

还有三个函数不在这个数里，因为调用它们的是共享的 launcher，而不是主机端代码：`stbl_rs_take`，即 router 的 softmax；`stbl_hb_gemv` 和 `stbl_hb_screen`，即 BF16 的输出头。从步骤 1 起，Metal 的 launcher 也会调用它们。`stbl_hb_gemv` 不需要自己的核函数，已经写完；另外两个在步骤 3e 之前会报错。

## 6. 各项决定

| 问题 | 决定 | 理由 |
|---|---|---|
| 按谁的算术来算？ | recipe 自己为 BF16 发布版准备的那一套，`kQwRoundHf`：Transformers 怎么算就怎么算 | 引擎在 CUDA 上跑的就是它 |
| 稀疏注意力用哪种形式？ | `sdpa`，官方的默认形式：key 每 128 个一块，概率在第二个乘积之前舍入到 BF16。每个乘积都是对 k = 0、1、2…… 的一串融合运算 | CUDA 的 tensor core 按什么顺序相加，没有公开的说明。NemoChonk 的视觉塔也是这样处理的（docs/metal.zh-CN.md，步骤 4.3）。另一种形式 `eager` 没有这样的乘积，但它会把分数舍入到 BF16，而默认形式不会 |
| 求和按什么顺序？ | 与同名的 CUDA 核函数相同，两个核函数的顺序不一样时也各按各的：`stbl_qw_hc_norm` 和 `stbl_qw_hc_combine_norm` 把同样的平方按两种顺序相加 | 比特由它决定 |
| 输出头里分数相同时选谁？ | logits 舍入到 BF16，相同的里面 token id 最小的胜出，与 CUDA 上一样。筛选会留下与最大值相差一个 BF16 步长以内的每一行，再为它自己的舍入加上余量 | Metal 不能指定舍入方向，而 CUDA 的筛选用到了这一点 |
| 注册哪些模型类型？ | 只有 `qwen4_moe` | 本计划不检查 `qwen4_exp` |
| n-gram 表放在哪里？ | 留在硬盘上（`STBL_QW_ENGRAM_MEM=0`），读它的行时绕过页缓存 | recipe 如果发现内存够用，会把这 41 GB 载入到一块 buffer 里 |
| RoPE 表 | 在 CPU 上用 double 算（`STBL_QW_ROPE_HOST=1`） | 这样在每台 Mac 上都相同。1,048,576 个位置的 67,108,864 个值里，有 253 个是 Transformers 在 CPU 上算出的值在 BF16 里的相邻数，第一个在位置 4,498 |
| 在几种 CUDA 核函数之间做选择的开关 | 关掉：`STBL_QW_GR_SEL`、`STBL_QW_F11_MERGE`、`STBL_QW_SHGU`、`STBL_QW_QSA_PAR`、`STBL_QW_PF_XBATCH` 和 `STBL_DIRECT_SLOT`，对这个发布版它们默认都是打开的 | 它们改变的是 CUDA 上的速度，不是结果。`STBL_QW_GR_SEL` 还会在每次载入时给核函数计时 |
| 停顿时猜专家（`STBL_SPEC_PF`，对这个发布版默认打开） | 步骤 9 之前关掉 | NemoChonk 没有这个功能，所以它从来没有在 Mac 上跑过 |
| F11 副本 | 步骤 12 之前，在 Mac 上既不生成也不读取 | 只要硬盘有空间，`run` 和 `serve` 默认就会生成它们 |

## 7. 各个步骤

```mermaid
flowchart LR
    n1["1 主机端<br/>与开关"]
    n2["2 小检查点<br/>与参考"]
    n3a["3a 残差流<br/>的混合"]
    n3b["3b 线性<br/>注意力"]
    n3c["3c 稀疏注意力<br/>与 indexer"]
    n3d["3d n-gram<br/>表的行"]
    n3e["3e router、专家、<br/>输出头"]
    n4["4 文本，<br/>一次一个位置"]
    n5{{"5 预填；<br/>比特相同"}}
    n6["6 run 与 serve"]
    n7["7 FP8<br/>发布版"]
    n8{{"8 用发布的权重<br/>第一次运行"}}
    n9["9 速度"]
    n10["10 草稿头"]
    n11["11 图片"]
    n12["12 F11 副本"]
    n1 --> n2
    n2 --> n4
    n3a --> n4
    n3b --> n4
    n3c --> n4
    n3d --> n4
    n3e --> n4
    n4 --> n5
    n5 --> n6
    n6 --> n7
    n6 --> n8
    n7 --> n8
    n5 --> n9
    n8 --> n9
    n5 --> n10
    n5 --> n11
    n6 --> n12
    classDef kern fill:#fbe3e3,stroke:#c0504d,color:#111111
    classDef text fill:#eee4f7,stroke:#7b5ea7,color:#111111
    classDef more fill:#dff2f2,stroke:#2a8c8c,color:#111111
    class n3a,n3b,n3c,n3d,n3e kern
    class n1,n2,n4,n5,n6 text
    class n7,n8,n9,n10,n11,n12 more
```

### 步骤 1：主机端（S）

**已完成。** 做了这些：

1. `stbl/core/registry.cu` 在 macOS 上注册 `qwen4_moe`。`stbl/backends.py` 的 Metal 那一行要到步骤 6 才列出它，所以在那之前 `run` 和 `serve` 仍然拒绝它，测试则直接打开引擎的库。
2. 各个开关取第 6 节的值，写在 recipe 自己文件的 `__APPLE__` 块里。它们只在载入这个模型时起作用，不影响别的模型；用户自己设过的值保持不变。
3. 那 17 个不需要核函数的入口里，有 16 个给出回答：在 recipe 的 `kernels_misc.mm`、`kernels_gdn.mm` 和 `kernels_off.mm` 里，以及 `stbl/metal/ops` 的 `router_softmax.mm` 和 `head_bf16.mm` 里。第 17 个 `stbl_rope_table_il` 不会被调用，因为那张表在 CPU 上算。Metal 没有的形式是关着的，要求打开就报错。载入时只接受这个模型的尺寸。
4. 三个共享的 launcher 会先问这个模型是不是要用它自己的算术：`router_sigmoid.mm` 问 softmax，`gemv_n.mm` 和 `head_screen.mm` 问 BF16 的 logits。整个输出头的乘积已经会舍入到 BF16。softmax 和输出头的筛选在步骤 3e 之前会报错，这样就不会算出别的东西来代替。
5. 读 n-gram 表的行时绕过页缓存，读的是它们所在的 4 KiB 的块：一次前向用一个环，预填用 32 个线程（CUDA 上是 16 个，而且经过页缓存）。同样的读，如果不对齐到 4 KiB 的倍数，硬盘就要读整个 16 KiB 的页。

*检查：* `stbl/metal/test_qwen.cpp` 检查发布版的配置（五层）、各个开关、哪些会被拒绝、softmax 的各个 stream，以及输出头的乘积。`stbl/metal/test_reader.cpp` 用两种办法各读 2,000 行：字节与文件相同，硬盘读的也不超过它们所在的块。故意放进代码拷贝里的 44 个错误，测试都能发现。NemoChonk 的测试照旧通过，`stbl/metal/test_cuda_build.py` 发现 CUDA 构建没变。载入后的模型也是这样读它的行，这一点由步骤 2 检查。

### 步骤 2：小检查点与它的参考（M）

**已完成。** 做了这些：

1. **检查点**（`stbl/metal/small_qwen.py`）有五层（线性、带 n-gram 行的线性、线性、稀疏、线性），再加上草稿头的那一层；张量的名字和形状与发布版相同，权重随机，有 12,288 个 token，n-gram 表有 321,536 行。载入的代码要求每层正好有 256 个专家，不能更少，也就是每层 1.5 GiB。为了省硬盘，第一层之后各层的专家都放在第一层那个文件的克隆里（APFS），其中每个矩阵再换掉一个 4 KiB 的块，这样没有两个专家有相同的矩阵。文件一共 10.4 GB，占硬盘 2.4 GB，生成它们用 5 s。
2. **参考**（`ref/run_ref_qwen4_moe.py`）是 Transformers 自己的 `qwen4_moe`，在 CPU 上跑；试过的是 5.27.1 版。它给出每一层之后的残差流、router 的 logits、选中的专家和最后的 logits；所有位置可以一次前向算完，也可以一次只算几个，每一层还可以从给定的残差流开始。因果卷积由它自己来算，因为 torch 在 CPU 上算一次 BF16 的卷积要 0.26 s，位置再少也一样。200 个位置，一次一个，用 5.4 s。
3. **多接近才算够近？** 官方代码算多个位置和算一个位置用的是两种公式，注意力也有两种形式。`stbl/metal/test_qwen_model.py` 逐层比较它们，每一层都从同样的残差流开始；在每个位置上，用差的均方根除以残差流的均方根。一次一个位置时最多差 0.69%，87% 到 91% 的值相同。注意力换成另一种形式时，稀疏层最多差 0.59%，其他层没有这种注意力。一层选中的专家不同的位置，200 个里最多有 17 个；在这些位置上，router 的第 8 名和第 9 名的分数在 BF16 里都是同一个数，或者是相邻的两个数。步骤 4 的尺度就由此而来：选中的专家相同时，最多差 1%；只有在那两个分数这样接近的地方，才可以选中不同的专家。如果两种公式各自从自己的残差流算下去，五层之后平均相差 3.2%，200 个位置里有 9 个的最佳 token 不同。所以每一层都从同样的残差流重新开始比较，NemoChonk 的测试也是这样做的。

*检查：* 引擎能载入这个检查点，`stbl/metal/test_weights.cpp` 把引擎里的内容与文件逐字节对比：主干和草稿头的各个张量、专家缓存里的 1,536 个专家，以及 embedding 的行。文件里的张量没有一个漏掉。512 个位置的 n-gram 行与文件相同，1 到 8 个位置的前向和预填都是这样；它们绕过页缓存，硬盘读的也不超过它们所在的块。Transformers 自己的载入代码能在检查点里找到前四层的所有张量，算出的 logits 与参考的逐位相同；参考的卷积也与 torch 的逐位相同，换成能显出相加顺序的输入也一样。故意放进代码拷贝里的 39 个错误，测试都能发现。NemoChonk 的测试照旧通过。

### 步骤 3：核函数（3a 到 3e）

每一组是一个 `.metal` 文件和它的 launcher，放在同名的 `.cu` 文件旁边。它的测试把每个输出与 numpy 里同样的算术逐位比较，和 NemoChonk 的一样。各组互不等待。

- **3a，残差流的混合与共享专家（M）。已完成。** `kernels_hc.cu` 和 `kernels_misc.cu` 的 7 个入口：对四条流的 8,192 个值做归一化、各个门，以及写回。recipe 的核函数共用的部分在 `kq_dense_dev.h` 里。它求和时先加相邻的线程，与 CUDA 上这个模型的核函数一样，而不像 NemoChonk 的那样先加相隔 16 个的。这些核函数只为这个模型的尺寸和跟随 Transformers 的形式而写，要求别的就会报错。*检查：* `stbl/metal/test_qwen_kernels.py` 用最多 512 个位置，把每个输出与 numpy 逐位比较，再与用 double 算的公式比较。其中一些输入是专门造的，能显出一个和的最后一位，以及它的相加顺序；平时这些会被舍入到 BF16 盖住。故意放进代码拷贝里、会改变结果的 49 个错误，测试都能发现。
- **3b，线性注意力（M）。已完成。** `kernels_gdn.cu` 的 4 个入口：一个跨 4 个位置的卷积；把一个位置要对 32 个 128 × 128 矩阵做的事写成一条记录；逐个位置更新这些矩阵的递推；以及后面的门。一趟里留下来的位置，到下一趟才写进这些矩阵，这样被拒绝的草稿不会留下痕迹。*检查：* 方法与 3a 相同；卷积最多用 40 个位置，记录和门最多用 200 个，递推最多用上一趟的 8 个位置加 37 个新位置。故意放进代码拷贝里的 56 个错误，测试都能发现。
- **3c，稀疏注意力和它的 indexer（L）。** `kernels_qsa.cu` 的 6 个入口。indexer 给每 4 个位置的一组打分，取最好的 512 组，再加上末尾剩下的位置；分数相同时，靠前的组胜出。注意力核函数在 CUDA 上用 38,784 字节的共享内存（从源码里数出来的），而 Metal 的 threadgroup 内存最多 32 KiB。所以 Metal 的核函数一次处理的行少一些，结果不会因此改变。
- **3d，n-gram 表的行（S）。** `kernels_ple.cu` 的 2 个入口：把这些行变成一个向量，经过一个门，再经过一个卷积，卷积读的是往前数第 0、3、6、9 个位置。
- **3e，router、专家与输出头（M）。** 256 个专家的 softmax；最多 16 个专家、每个 1 到 8 列的乘积，它们的激活和求和；以及输出头，它要舍入到 BF16（`stbl/ops` 的 `router_softmax.cu`、`swiglu_bf16.cu`、`moe_sum_w.cu` 和 `head_bf16.cu`，以及 recipe 的 `kernels_bf16x.cu`）。

每一组的*退出标准：* 它的测试通过，并且在这里写明，故意在代码的拷贝里放进多少个错误，测试能发现其中多少个。

### 步骤 4：文本（M）

不用草稿头（`STBL_DSPARK=0`），不带图片，开关按第 6 节来。`STBL_DUMP` 会写出每一层之后的残差流。把它们、选中的专家和 logits 与参考对比。然后把一次 1 到 8 个位置的结果与一次一个位置的对比，撤回一些位置之后也要比。

*退出标准：* 每一层与参考的接近程度，不比参考与它自己的差；同样的 token，不管怎么喂进去，都给出相同的比特。

### 步骤 5：预填（M）

CUDA 的批量形式关掉时，引擎的逐层预填就用解码的核函数来算专家。它还需要一个核函数，用来拷贝行。这里有两件新的事。线性注意力一次启动最多处理 256 个位置，所以要测它最长的 threadgroup 用多久，不能超过 3 ms（docs/metal.zh-CN.md，阶段 0 第 7 项）。测试还要用超过 2,051 个位置的文本，因为从那里开始，indexer 才会真的舍去一些位置。

*退出标准：* 同样的位置，预填、验证和解码给出相同的比特，不管批怎么分；保存再载入的状态也一样。

### 步骤 6：`run`、`serve` 和 `doctor`（S）

1. `stbl/backends.py` 的 Metal 那一行列出 `qwen4_moe`。
2. 在 Mac 上，`run` 和 `serve` 不生成 F11 副本。
3. 引擎不读的格式，在下载之前就拒绝。现在不是这样：FP8 发布版的 `model_type` 也是这一个，`model_registry.entry` 会把它的 config.json 当成这个模型的。从代码看，`run` 会先下载 60 GB，然后载入失败。
4. 小检查点配上一个与发布版形式相同的 tokenizer，这样测试才能启动 `run` 和 `serve`。

*退出标准：* 两者回答的 token 都是引擎的 logits 给出的那些，贪心和采样都是；几个会话轮流进行时、重启之后也都是。

### 步骤 7：FP8 发布版（M）

1. recipe 照读 GLM-5.3-Flash 专家的办法来读它的专家。除了第一层，每一层以及草稿头里，一个专家的三个矩阵在文件里都是一个接一个，所以读一次 3 MiB 就能全部拿到。缩放系数留在内存里：每个专家 768 字节，一共 8 MB。
2. 核函数：把输入按 128 个值一组量化（`stbl_act_quant_b128`）、按 128 一块做乘积（`stbl_gemv_fp8b_cols`）、激活连同它的量化（`stbl_glm_swiglu_q`），以及表行乘以它的缩放系数。Metal 上最接近的是 NemoChonk 的 MXFP8 乘积，编码相同，块的大小是 32。
3. `model.json` 为 `quant_method` 等于 `fp8` 的情形加一个变体，和 DeepSeek-V4.1 的一样。
4. 参考用 PyTorch 做同样的算术。

*退出标准：* 步骤 4 到 6 的测试，用一个 FP8 的小检查点也能通过。

### 步骤 8：用发布的权重第一次运行（S）

它需要下载，FP8 是 60 GB，BF16 是 114 GB，要先决定下不下、下哪个。它测的是随机权重给不出的东西：有多少专家能在缓存里找到、每秒多少个 token，以及内存压力。它也会显示回答是否合理。BF16 与官方实现的对比（docs/metal.zh-CN.md，步骤 E3b）需要在 DGX Spark 上生成的参考文件。

### 步骤 9：速度（L）

先做哪一项由步骤 8 决定。候选的有：

- **读盘**，在 32 GiB 的 Mac 上占一个 token 的大部分时间。引擎会提前读下一层的专家，停顿时还会猜要用哪些（`STBL_SPEC_PF`）：两者都要在这里测。
- **往返**，一个 token 6 ms。docs/metal.zh-CN.md 的步骤 5.1 让 NemoChonk 的 router 在注意力之前启动。这里做不到，因为 router 读的那条混合流是在注意力之后才算出来的。另一条路是在 GPU 上查找专家缓存。
- **乘积**，门槛与 docs/metal.zh-CN.md 的相同：只读的核函数速度的 70%。
- **预填的乘积**，改用 GPU 的矩阵函数，与那里的步骤 5.3 一样。
- **草稿规则的初始估价**，现在的值来自 DGX Spark，与那里的步骤 5.5 一样要重新调。

### 步骤 10：草稿头（M）

它的那一层用步骤 3 的核函数和第 5 节列的两个来跑。它的筛选要读的那些输出头拷贝，已经有 Metal 版本。

*退出标准：* 用不用草稿，不管怎么设置，token 和 logits 都相同。

### 步骤 11：图片（M）

视觉塔和图片所占位置的 15 个入口。它的注意力核函数最多用 24.6 KB 的 threadgroup 内存（从源码里数出来的），放得下。

*退出标准：* 视觉塔的每一级都与 Transformers 自己的对比过；带图片的文本，不管怎么喂进去，都给出相同的比特。

### 步骤 12：F11 副本（M）

F11 把 BF16 的值无损地存成约 11 位。它适合想要 BF16 发布版的比特、又想少读一些的人；FP8 读得更少。

*退出标准：* 用副本与不用副本，比特相同。

## 8. 每一步怎么检查

与 [docs/metal.zh-CN.md 第 7 节](metal.zh-CN.md#7-每一步怎么检查)相同。这个模型特有的是：

| 检查什么 | 怎么检查 |
|---|---|
| 一个核函数 | 对照 numpy，逐位相同；用发布版的形状，1 到 8 列，输入里要有 0、最大的和最小的值 |
| 小模型 | 逐层对照 Transformers 自己在 CPU 上的代码，差异不超出那份代码与它自己的差异 |
| Mac 构建与它自己比 | 预填、验证和解码给出相同的比特，2,051 个位置以内和以上都要测 |
| FP8 | 全部 256 个编码；输入的量化对照 numpy；整个模型对照我们自己写的参考 |
| NemoChonk | 每一步之后，它的测试都不加改动地通过，因为两个模型共用 `stbl/metal/ops` |
| CUDA 构建 | `stbl/metal/test_cuda_build.py` |

## 9. 风险

| 风险 | 已知情况 | 怎么应对 |
|---|---|---|
| 在 32 GiB 的 Mac 上，读盘占大部分时间 | 假如每个专家被用到的机会相同，一个 token 要 101 到 252 ms（第 2 节）。真实文本有多少能在缓存里找到，不知道 | 第一次真实运行之前先做 FP8；步骤 8 先测，步骤 9 再调 |
| 注意力的比特与 CUDA 的不同 | CUDA 的 tensor core 按什么顺序相加，没有公开的说明 | 与官方代码对比，和 NemoChonk 的视觉塔一样 |
| 32 KiB 的 threadgroup 内存 | 有一个文本核函数在 CUDA 上用得更多；其他要写的核函数，除了乘积，最多约 5 KB（从源码得出） | 一次处理的行少一些 |
| 用随机权重的测试漏掉错误 | 官方代码自己的两种公式，在 200 个位置里也有 9 个选了不同的 token（步骤 2） | 残差流逐层比较；核函数逐位比较 |
| FP8 发布版没有东西可以对照 | 引擎在 Linux 上不读它，Transformers 只在 CUDA GPU 或 XPU 上算它 | 我们自己写的参考；第 10 节的问题 2 |
| 停顿时猜专家的功能从来没有在 Mac 上跑过 | 它用到第二个 stream。`stbl/metal/test_streams.cpp` 测过这样的 stream，但还没有模型这样用过它们 | 步骤 9 之前关掉；打开之后，开与不开的比特要相同 |

## 10. 待决的问题

1. 步骤 8 下载哪个发布版，什么时候下载？对 32 GiB 的 Mac，建议用 FP8，60 GB。
2. recipe 可以只在 macOS 上读 FP8 发布版吗，还是在 CUDA 上也要能跑？后者需要有 DGX Spark 的人来做。
3. FP8 能跑之后，还要不要做步骤 12？F11 副本保持 BF16 发布版的比特，但与它一起要占 163 GB 的硬盘，每次未命中要读的是 FP8 的 1.4 倍。

## 11. 建议的文件布局

```
stbl/models/qwen4_exp/
  kernels_hc.*, kernels_misc.*, kernels_gdn.*
                         已经有了：.metal 和 .mm 文件，放在同名的 .cu 文件旁边（步骤 3a 和 3b）
  kernels_qsa.*, kernels_ple.*, kernels_bf16x.*
                         步骤 3c 到 3e 的
  kq_dense_dev.h         已经有了：这些核函数共用的部分
  kernels_nvfp4.*        步骤 5 的那个核函数
  kernels_off.mm         已经有了：关着的那些形式（步骤 1）
  kernels_vision.*       已经有了，里面有一个核函数；视觉塔的在步骤 11 加进来
stbl/models/glm5_next/kernels_misc.*
                         步骤 7 的激活
stbl/metal/ops/          router_softmax.*、swiglu_bf16.*、moe_sum_w.*、head_bf16.*（步骤 3e；router_softmax.mm 和 head_bf16.mm 已经有了），
                         gemv_fp8_b128.*（步骤 7），gemv_f11.*（步骤 12）
stbl/metal/test_qwen.cpp 步骤 1 的检查，已经有了
stbl/metal/small_qwen.py, test_qwen_model.py, test_drive.h
                         已经有了：小检查点、整个模型的测试，以及读盘的测试要向 macOS 问的内容
stbl/metal/test_qwen_kernels.py
                         核函数的测试，已经有了
ref/run_ref_qwen4_moe.py 参考，已经有了
```

Makefile 的 Darwin 分支已经会收进这些目录里的每个 `.metal` 和 `.mm`。
