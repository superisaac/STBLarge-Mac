<!-- docs/qwen4-metal.zh-CN.md is this page in 简体中文: change them together. -->
# Qwen4-35B-A3B on Metal: the plan

This is the plan to run Qwen4-35B-A3B (`qwen4_moe`) on Apple-silicon Macs: step 6.1 of [docs/metal.md](metal.md) for one model. What that file says about the port (the CUDA runtime on Metal, the reader, the memory, the rules of CONTRIBUTING, how a kernel is checked) holds here too and is not repeated. **Steps 1 to 7 and 10 are built so far:** `stblarge run` and `stblarge serve` answer text on a Mac, with the draft head and without it, from small checkpoints, which have this model's layers and random weights, in the form of the BF16 release or of the FP8 one. The released weights have not run on a Mac yet (step 8). NemoChonk, the first model there, is M1 in that file.

**The plan starts from the BF16 release, not from the FP8 one.** [Section 2](#2-which-release-bf16-first-then-fp8) says why, and why FP8 comes soon after.

Each number says where it comes from. "The measured Mac" is an Apple M2 Max with 32 GiB of memory and macOS 27.3.1. The sizes were read from the headers of the released files; no weights were downloaded. "Arithmetic" means worked out from such numbers. Everything else is a plan. When a step is done, its text is rewritten as what was built and checked.

| Step | What | Size | Needs | State |
|---|---|---|---|---|
| 1 | The model is registered, the switches have their values for a Mac, and what needs no kernel answers | S | — | Done |
| 2 | A small checkpoint with random weights, and the official code as its reference | M | 1 | Done |
| 3a | Kernels: the mixing of the streams, the shared expert | M | — | Done |
| 3b | Kernels: the linear attention | M | — | Done |
| 3c | Kernels: the sparse attention and its indexer | L | — | Done |
| 3d | Kernels: the n-gram rows | S | — | Done |
| 3e | Kernels: the router, the experts in BF16, the output head | M | — | Done |
| 4 | Text, one position after the other, against the reference | M | 2, 3a to 3e | Done |
| 5 | The prefill; the same bits from prefill, verification and decode | M | 4 | Done |
| 6 | `run`, `serve`, `doctor` | S | 5 | Done |
| 7 | The FP8 release | M | 6 | Done |
| 8 | The first run with released weights | S | 6, for FP8 also 7; a decision on the download | Not started |
| 9 | Speed | L | 5; what comes first, 8 | Not started |
| 10 | The draft head | M | 5 | Done |
| 11 | Images | M | 5 | Not started |
| 12 | The F11 copies of the BF16 release | M | 6 | Not started |

S, M and L compare the steps with each other. They are not dates. The numbers are the proposed order. [Section 7](#7-the-steps) says what each step holds.

## 1. Goal and scope

`stblarge run Qwen/Qwen4-35B-A3B` and `stblarge serve Qwen/Qwen4-35B-A3B` answer on a Mac as they do on a DGX Spark: text first, later also with the draft head and with images. The host code stays the engine's own, compiled for macOS, and the weights keep the bits of the release.

**NemoChonk goes on running as it does now.** Both models are in the same library, and the engine chooses the recipe by the `model_type` in the checkpoint's config.json. Both recipes are registered since step 1, and NemoChonk's tests pass as before. The two models share the launchers and kernels of `stbl/metal/ops`, and step 1 changed three of these launchers: `router_sigmoid.mm`, `gemv_n.mm` and `head_screen.mm`. So NemoChonk's tests run after each step (section 8).

Not in this plan:

- Qwen3.8-Flash-Next (`qwen4_exp`), which runs the same recipe at other sizes. Its 4-bit releases need kernels of their own.
- `serve --parallel` above 1, which is refused on a Mac (step 6), the cluster mode and `STBL_PF_FAST`.
- The older copies `f12` and `f12res`. For this model `model.json` lists the `f11` ones.

## 2. Which release: BF16 first, then FP8

The engine runs the BF16 release, and on a Mac also the official FP8 one, since step 7. Here are both, and between them the BF16 release with the copies that the engine makes of it on Linux:

| | BF16 | BF16 with its F11 copies | FP8 |
|---|---|---|---|
| Repository | `Qwen/Qwen4-35B-A3B`, c93e56b | the same | `Qwen/Qwen4-35B-A3B-FP8`, 96ea0a8 |
| The engine on Linux | runs it | runs it, the default once the copies are made | does not read it |
| Download | 113.6 GB | 113.6 GB | 60.2 GB |
| On the drive | 113.6 GB | 163 GB; about 264 GB must be free for the download and the conversion (README) | 60.2 GB |
| The routed experts, with the draft head's | 66.0 GB | 46.8 GB | 33.0 GB |
| One expert | 6.00 MiB | about 4.25 MiB | 3.00 MiB |
| The n-gram table, which stays on the drive | 41.0 GB | 41.0 GB | 20.5 GB |
| The other weights for text, in memory | 5.4 GiB | about 4.6 GiB | 5.4 GiB |
| A token that finds none of its 320 experts in the cache reads | 1.88 GiB, 302 ms | 1.33 GiB, 214 ms | 0.94 GiB, 151 ms |
| A cache of 10 GiB holds | 17% of the experts | 24% | 33% |
| Reads for a token if all experts were used equally often | 252 ms | 164 ms | 101 ms |

The last three rows are arithmetic with the 6.2 GiB/s of the measured Mac's SSD, which gives 6.0 to 6.2 for pieces of 1, 2 and 4 MiB. A cache of 10 GiB is an estimate for that Mac with about 21 GiB available. Real text is expected to use some experts more often than others, and then more of them are found in the cache than the last row assumes. How many is not known.

**Only two things in the FP8 release are FP8:** the routed experts, as E4M3 codes with an fp32 scale for each block of 128 × 128, and the n-gram table, as E4M3 codes with one scale. The other 1,256 tensors of the BF16 release are in it under the same names, with the same types and shapes (the values were not compared). So the kernels of this plan serve both releases, except the products of the experts, the activation between them and the conversion of the table's rows.

What FP8 lacked before step 7, and on Linux lacks still (from reading the code):

- The recipe expected a layer's experts as two merged BF16 tensors. The FP8 release has three matrices for each expert, each with its scales. The engine reads that layout for GLM-5.3-Flash (`stbl/models/glm5_next/load.cu` and `experts.cu`), and has CUDA kernels for its products.
- Officially, the input of each of these products is quantized to FP8 too, in groups of 128 values. Transformers 5.27.1 does so on a CUDA GPU or an XPU only. Without one it turns the weights into BF16 when it loads them. A reference on a Mac has to do this arithmetic itself.
- There is no run of the engine on Linux to compare with. That is so still.

**Hence the order.** Steps 1 to 6 brought the text path up in BF16, on a small checkpoint with random weights and without any download. Step 7 added FP8, and step 8 is the first run with released weights. For that run FP8 is the better choice on a Mac with 32 GiB: half the download, half the reading for each miss, and twice the share of the experts in the cache. BF16 remains the yardstick, because it can be compared with the official implementation and with the engine on Linux.

## 3. The model in numbers

| | |
|---|---|
| Layers | 40, each an attention and then a MoE. Three layers with linear attention (a gated delta net, which keeps a matrix and no past positions) are followed by one with sparse attention (an indexer chooses at most 2,051 past positions): 30 and 10 in all |
| Streams | 4 of 2,048 values. Before each half of a layer they are mixed into one, and the half's output is written back into all four |
| Experts | 256 in a layer, 8 of them for a position, and a shared one |
| n-gram rows | The second layer adds 16 rows of a large table, chosen by the last 2 and the last 3 tokens: 4 KB for a position in BF16, 2 KB in FP8 |
| Draft head | A layer with sparse attention and 256 experts of its own; up to 7 drafts at a time |
| Images | A tower of 27 layers, 0.83 GiB |
| State at `--ctx` 32768 | 0.89 GiB: 80 MB for each layer with sparse attention, the draft head's included, and 2.5 MB for each of the others (arithmetic) |

What follows on the measured Mac:

- **The GPU.** With every expert in memory it reads 6.2 GiB for a token in BF16 and 5.3 GiB in FP8. At the 344 GiB/s of a kernel that only reads, this takes 18 and 15 ms: at most about 55 and 65 tokens a second without drafts (arithmetic).
- **The round trips.** The CPU looks at the router's choice once a layer: 40 times 0.15 ms, 6 ms for a token (arithmetic from docs/metal.md, section 3.5).
- **The n-gram rows.** Reading the 16 rows of a token took 0.44 ms (median; 0.74 ms or more in one of ten), and the 80 rows of a pass of 5 positions 1.2 ms. This was measured with 16 threads that read blocks of 4 KiB past the page cache, at random places of 24.9 GiB of other files. With 32 threads the drive gave 196,000 rows a second, so a prefill of 4,096 positions waits about 0.3 s for its 65,536 rows. Through the page cache the rows came as fast, but each left 15 KiB there.
- **The prefill.** A pass over a long prompt uses nearly every expert: 60 GiB of reads and 9.7 s in BF16, 30 GiB and 4.8 s in FP8 (arithmetic).
- **Every expert in memory.** That takes about 39 GiB in FP8 and 69 GiB in BF16, with 1.5 GiB for buffers and without images (arithmetic). The cache is one Metal buffer. If other Macs allow the same shares of their memory as the measured one, 78% in all and 58% for one buffer, it takes a Mac with 64 GiB for FP8 and one with 128 GiB for BF16.

## 4. What is there already

- The CUDA runtime on Metal, the reader, the memory limits, the calibration, sessions and sampling: in use with NemoChonk.
- The products of BF16 matrices with 1 to 8 columns, the embedding, the argmax, and the screens of the output head and of the draft head with their MXFP6 and MXFP4 copies.
- The library functions that the text kernels call: exp, log1p, exp2 and 1/sqrt. Only sqrt is new.
- The recipe's host code: it compiles and links for macOS, where the recipe is registered since step 1.
- The converters of the F11 copies build on a Mac. Nothing was converted with them.

## 5. What is missing

When the recipe was registered, 178 entry points (the C functions through which the host code starts its kernels) had no Metal version; without it there were 126. Step 1 wrote 16 of them, step 3 wrote 22, steps 5 and 7 one each and step 10 two, so 136 are left. Most belong to other models, to the 4-bit releases or to forms that only CUDA has. Text in BF16 needs 40 of the 178, as steps 4 and 5 showed: a call of a missing entry point fails with its name, and none was called. From reading the recipe, everything in this plan needs 63, and FP8 four more, three of which the host code on a Mac calls only since step 7.

| Group | Entry points | Step |
|---|---|---|
| No kernel needed: sizes, forms that are off, settings that are only kept, a table made on the CPU (17) | `stbl_qw_shape_ok`, `_gdn_rec_row`, `_mxfp8_xq_bytes`, `_gate1_default`, `_gate1_on`, `_qsa_par_default`, `_qsa_par_on`, `_qsa_par_pf`, `_qsa_par_forget`, `_pf_xbatch_default`, `_pf_xbatch`, `_xpipe_forget`, `_shpipe_forget`; `stbl_router_softmax_set`, `stbl_hb_open`, `stbl_hb_close`, `stbl_rope_table_il` | 1, done |
| The mixing of the streams, the shared expert (7) | `stbl_qw_hc_norm`, `_hc_lowrank_act`, `_hc_mix`, `_hc_combine`, `_hc_combine_norm`, `_shared_act`, `_shared_gate` | 3a, done |
| The linear attention (4) | `stbl_qw_gdn_conv`, `_gdn_prep`, `_gdn_rec`, `_gdn_out` | 3b, done |
| The sparse attention and its indexer (6) | `stbl_qw_qk_post`, `_kv_write`, `_qsa_attn`, `_idx_post`, `_idx_pool`, `_idx_select` | 3c, done |
| The n-gram rows (2) | `stbl_qw_ngram_bf16`, `_ple` | 3d, done |
| The experts (3) | `stbl_qw_expert_bf16_gemv`, `stbl_swiglu2_bf16`, `stbl_moe_sum_wx` | 3e, done |
| The prefill (1) | `stbl_qw_nvfp4_scatter` | 5, done |
| The experts in FP8 (4) | `stbl_act_quant_b128`, `stbl_qa128_floats`, `stbl_gemv_fp8b_cols`, `stbl_glm_swiglu_q` | 7, done |
| The draft head (2) | `stbl_qw_rms1p`, `stbl_bf16_to_f32_async` | 10, done |
| Images (15) | `stbl_qv_*` | 11 |
| The F11 copies (6) | `stbl_gemv_f11`, `stbl_f11_decode`, `stbl_f11_cols`, `stbl_qw_f11w_m`, `_f11w_pair`, `_f11rd_cols` | 12 |

Three more functions are not in the count, because the shared launchers call them and not the host code: `stbl_rs_take`, the router's softmax, and `stbl_hb_gemv` and `stbl_hb_screen`, the output head in BF16. Metal's launchers ask them since step 1, and since step 3e all three are complete.

## 6. Decisions

| Question | Decision | Reason |
|---|---|---|
| Whose arithmetic? | The recipe's own table for BF16 releases, `kQwRoundHf`: what Transformers computes | It is what the engine runs on CUDA |
| Which form of the sparse attention? | `sdpa`, the official default: keys in blocks of 128, the probabilities rounded to BF16 before the second product. Each product is a chain of fused operations over k = 0, 1, 2, … | In which order CUDA's tensor cores add is not documented. NemoChonk's image tower took the same way (docs/metal.md, step 4.3). The other form, `eager`, has no such product, but it rounds the scores to BF16, which the default does not |
| In which order are sums added? | As in the CUDA kernel of the same name, also where two of them differ: `stbl_qw_hc_norm` and `stbl_qw_hc_combine_norm` add the same squares in two orders | The bits depend on it |
| Ties in the output head | The logits are rounded to BF16, and of equal ones the lowest token id wins, as on CUDA. The screen keeps every row within one BF16 step and a margin for its own rounding | Metal cannot round in a given direction, which CUDA's screen uses |
| Which model types? | `qwen4_moe` alone | `qwen4_exp` is not checked by this plan |
| Where is the n-gram table? | On the drive (`STBL_QW_ENGRAM_MEM=0`), its rows read past the page cache | Where the recipe finds enough memory it would load the 41 GB into one buffer |
| The RoPE table | Made on the CPU in double precision (`STBL_QW_ROPE_HOST=1`) | It is the same on every Mac. Of its 67,108,864 values for 1,048,576 positions, 253 are the BF16 neighbours of those that Transformers computes on the CPU, the first at position 4,498 |
| Switches that choose between CUDA kernels | Off: `STBL_QW_GR_SEL`, `STBL_QW_F11_MERGE`, `STBL_QW_SHGU`, `STBL_QW_QSA_PAR`, `STBL_QW_PF_XBATCH` and `STBL_DIRECT_SLOT`, all on by default for this release | They change the speed on CUDA, not the results. `STBL_QW_GR_SEL` would also time kernels at each load |
| The guess during a stall (`STBL_SPEC_PF`, on by default for this release) | Off until step 9 | NemoChonk has no such guess, so it has never run on a Mac |
| The F11 copies | Neither made nor read on a Mac before step 12 | `run` and `serve` make them by default where the drive has room |

## 7. The steps

```mermaid
flowchart LR
    n1["1 Host side<br/>and switches"]
    n2["2 Small checkpoint<br/>and reference"]
    n3a["3a Mixing of<br/>the streams"]
    n3b["3b Linear<br/>attention"]
    n3c["3c Sparse attention<br/>and indexer"]
    n3d["3d n-gram<br/>rows"]
    n3e["3e Router, experts,<br/>output head"]
    n4["4 Text, one position<br/>after the other"]
    n5{{"5 Prefill;<br/>equal bits"}}
    n6["6 run and serve"]
    n7["7 The FP8<br/>release"]
    n8{{"8 First run with<br/>released weights"}}
    n9["9 Speed"]
    n10["10 Draft head"]
    n11["11 Images"]
    n12["12 F11 copies"]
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

### Step 1: the host side (S)

**Done.** What was built:

1. `stbl/core/registry.cu` registers `qwen4_moe` on macOS. The metal row of `stbl/backends.py` lists it since step 6. Until then `run` and `serve` refused it, and the tests opened the library directly.
2. The switches have the values of section 6, set in `__APPLE__` blocks of the recipe's own files. They hold while this model loads, and for no other model. A value that the user has set is kept.
3. 16 of the 17 entry points without a kernel answer: in `kernels_misc.mm`, `kernels_gdn.mm` and `kernels_off.mm` of the recipe, and in `router_softmax.mm` and `head_bf16.mm` of `stbl/metal/ops`. The 17th, `stbl_rope_table_il`, is not called, because the table is made on the CPU. A form that Metal does not have is off, and asking for it is an error. The load takes the sizes of this model and no others.
4. Three shared launchers ask first whether the model wants its own arithmetic: `router_sigmoid.mm` for the softmax, `gemv_n.mm` and `head_screen.mm` for logits in BF16. The product of the whole output head is rounded to BF16 since this step. The softmax and the head's screen came with step 3e and threw an error until then, so nothing else was computed in their place.
5. The n-gram rows are read past the page cache, as the blocks of 4 KiB around them: on a ring for a forward, by 32 threads for a prefill (16 on CUDA, which reads them through the page cache). Off a multiple of 4 KiB the same read makes the drive read a whole page of 16 KiB.

*Checked:* `stbl/metal/test_qwen.cpp` checks the release's configuration at five layers, the switches, what is refused, the softmax's streams and the head's product. `stbl/metal/test_reader.cpp` reads 2,000 rows each way: the bytes are the file's, and the drive reads no more than the blocks around them. The tests find all of the 44 faults that were put into copies of the code on purpose. NemoChonk's tests pass as before, and `stbl/metal/test_cuda_build.py` finds the CUDA build unchanged. Step 2 checks that a loaded model reads its rows this way.

### Step 2: a small checkpoint and its reference (M)

**Done.** What was built:

1. **The checkpoint** (`stbl/metal/small_qwen.py`) has five layers (linear, linear with n-gram rows, linear, sparse, linear) and the draft head's, with the names and shapes of the release, random weights, 12,288 tokens and a table of 321,536 rows. The loader takes 256 experts in a layer and no fewer, which is 1.5 GiB a layer. To save space on the drive, the experts of each layer after the first are in a clone of the first one's file (APFS), in which every matrix gets a block of 4 KiB of its own. So no two experts have a matrix in common. The files have 10.4 GB and take 2.4 GB of the drive. They are made in 5 s.
2. **The reference** (`ref/run_ref_qwen4_moe.py`) is Transformers' own `qwen4_moe` on the CPU; version 5.27.1 was tried. It gives the streams after every layer, the router's logits, the experts and the logits, for all positions in one forward or for a few at a time, and each layer can start from given streams. It computes the causal convolutions itself, because one of torch's takes 0.26 s in BF16 on the CPU, however few the positions. 200 positions, one at a time, take 5.4 s.
3. **How close is close enough?** The official code computes several positions by one formula and a single position by another, and it has two forms of the attention. The order in which it adds is no part of it at all, for torch's libraries choose it. So the reference can also take its sums from the last value to the first (`--backwards`; not those of the experts' products and of the attention). `stbl/metal/test_qwen_model.py` compares all of these layer by layer, each layer starting from the same streams. It takes the root mean square of the difference over that of the streams, at each position. One position at a time is at most 0.69% off, and 87 to 91% of the values are the same. The other form of the attention is at most 0.59% off in the sparse layer, the only one that has it. With its sums backwards the official code is furthest from itself: in the five layers 0.30 to 0.58% on average and at most 1.07%, and only 41 to 60% of the values are the same. One value that comes out as its neighbour in BF16 is enough for that. In the first layer it was one of the 8,192 of a norm; it changed 129 of the 2,048 values that the linear attention reads, and through these the attention's matrices, which forget it only over the next positions. A layer takes other experts at up to 17 of the 200 positions, and at each of them the router's eighth and ninth scores are at most two steps of BF16 apart. Hence the measure for step 4, on the same streams: where a layer takes the same experts, the engine is on average at most a quarter further from the official code than that is from itself backwards, and at its worst position at most half as much again. It takes other experts only where those two scores are that close. When each formula goes on from its own streams, the two are 3.2% apart on average after five layers, and the best token is another one at 9 of the 200 positions. So the comparison starts anew at every layer, as NemoChonk's does.

*Checked:* the engine loads the checkpoint, and `stbl/metal/test_weights.cpp` compares what it holds with the files, byte for byte: the tensors of the trunk and of the draft head, the 1,536 experts in the cache, and the rows of the embedding. It leaves out no tensor of the files. The n-gram rows of 512 positions are the file's, in forwards of 1 to 8 positions and in a prefill. They come past the page cache, and the drive reads no more than the blocks around them. Transformers' own loader finds all tensors of the first four layers in the checkpoint and gives the reference's logits bit for bit, and the reference's convolutions have the bits of torch's, also for inputs whose sum shows in which order it was made. The tests find all of the 39 faults that were put into copies of the code on purpose. NemoChonk's tests pass as before.

### Step 3: the kernels (3a to 3e)

Each group is a `.metal` file and its launcher beside the `.cu` file of the same name. Its tests compare every output with the same arithmetic in numpy, bit for bit, as NemoChonk's do. The groups do not wait for each other.

- **3a, the mixing of the streams and the shared expert (M). Done.** 7 entry points of `kernels_hc.cu` and `kernels_misc.cu`: norms over the 8,192 values of the four streams, the gates, and the write-back. `kq_dense_dev.h` has what the recipe's kernels share. Its sums add neighbouring threads first, as CUDA's kernels for this model do, and not those 16 apart, as NemoChonk's do. The kernels are made for the sizes of this model and for the forms that follow Transformers, and a call that asks for others is an error. *Checked:* `stbl/metal/test_qwen_kernels.py` compares every output with numpy, for up to 512 positions, and also with the formula in double precision. Some of its inputs are made to show the last bit of a sum and the order of its additions, which the rounding to BF16 hides otherwise. The tests find all of the 49 faults that change a result and were put into copies of the code on purpose.
- **3b, the linear attention (M). Done.** 4 entry points of `kernels_gdn.cu`: a convolution over 4 positions, the record of what a position does to 32 matrices of 128 × 128, the recurrence that updates these matrices position by position, and the gate behind it. The positions that a pass keeps go into the matrices only with the next pass, so that rejected drafts leave no trace. *Checked:* like 3a, the convolution for up to 40 positions, the records and the gate for up to 200, and the recurrence for up to 8 positions of the pass before and 37 new ones. The tests find all of the 56 faults that were put into copies of the code on purpose.
- **3c, the sparse attention and its indexer (L). Done.** 6 entry points of `kernels_qsa.cu`. The indexer scores groups of 4 positions and takes the best 512 and the rest at the end; of equal groups the earlier wins. The attention kernel takes 38,784 bytes of shared memory on CUDA (counted in the source), and Metal allows 32 KiB of threadgroup memory. Metal's takes 13,412 bytes: a threadgroup works for one query head at one position, and reads the keys and the values where they lie in the cache. So the 8 heads that share keys and values each read them for themselves; what that costs is for steps 5 and 9 to measure, and another division of the work would change no bit. *Checked:* like 3a, at positions up to 32,767: the choice among up to 8,192 groups, with scores that are equal or 0, and the attention over 1 to 2,051 keys. Products that cancel each other show the order in which it adds. The tests find all of the 80 faults that were put into copies of the code on purpose.
- **3d, the n-gram rows (S). Done.** 2 entry points of `kernels_ple.cu`: the rows become a vector, which goes through a gate and a convolution over the positions 0, 3, 6 and 9 back. *Checked:* like 3a, for up to 20 positions in one call, which the launcher divides so that no position overwrites a row of the ring that an earlier one still reads, and the gate for up to 200. The tests find all of the 37 faults that were put into copies of the code on purpose.
- **3e, the router, the experts and the output head (M). Done.** The softmax over 256 experts, the products of up to 16 experts with 1 to 8 columns each, their activation and their sum, and the output head with its rounding to BF16 (`router_softmax.cu`, `swiglu_bf16.cu`, `moe_sum_w.cu` and `head_bf16.cu` of `stbl/ops`, and the recipe's `kernels_bf16x.cu`). Launches on a stream wait for each other, so all matrices of a call with the same number of columns are one launch. On the measured Mac the two products of the 8 experts of one position take 158 µs in this way, and 195 µs with a launch for each matrix. The head's screen uses NemoChonk's kernels, two of them in a form for logits in BF16: it keeps every row whose logit may round to the greatest one. *Checked:* like 3a, the router for up to 200 rows, the sum for up to 40 positions, and an output head of 20,000 rows in which many logits are equal. The tests find all of the 70 faults that were put into copies of the code on purpose.

*Exit*, for each group: its tests pass, and it is written here how many faults, put into copies of the code on purpose, they find.

### Step 4: text (M)

**Done**, without the draft head (`STBL_DSPARK=0`) and without images, with the switches of section 6. The engine's code runs as it is with the kernels of step 3. `stbl/metal/test_qwen_model.py` checks on the small checkpoint:

1. **Against the reference.** The engine writes the streams after each layer (`STBL_DUMP`) and the experts (`STBL_DUMP_ROUTES`) of 200 positions, and each layer of the reference starts from these streams. In the five layers the engine is 0.30 to 0.58% off on average, and at most 1.11%; the official code with its sums backwards is 0.28 to 0.58% off itself on the same streams, and at most 1.07%. Of three texts that were compared, none had a layer that was further off than step 2 allows. The engine takes other experts at 8 to 17 positions of a layer. That is more than the official code backwards does, by the positions where the eighth and the ninth score are equal: there the engine takes the expert with the lower number, as torch's `topk` does on CUDA, and on the CPU `topk` takes either. The logits are at most 0.22% off, and the best token is the same at all 200 positions.
2. **Against itself.** 1 to 8 positions at once give the bits of one at a time, with and without logits, after a new start, and after 1 to 7 of 8 positions were taken back.
3. **With other settings.** So do a cache of 65 experts, the smallest that the engine takes; one of 129 with the experts read ahead, the smallest for that; the embedding's rows read from the drive; what the recipe chooses by itself; and a cache that holds every expert of two layers. With the screen of the output head (`STBL_HEAD_SCREEN=1`, on by default with the draft head), a pass without logits gives the token of the largest logit, the first one where several are equal.

The tests find all of the 24 faults that were put into copies of the host's code on purpose. NemoChonk's tests pass as before.

### Step 5: the prefill (M)

**Done.** The engine's layer-wise prefill computes the experts with the decode kernels when CUDA's batched form is off, so its code runs as it is. It needed one more kernel (`kernels_nvfp4.metal`), which copies the experts' rows to their places.

*Checked* by `stbl/metal/test_qwen_model.py` on the small checkpoint, with random weights:

1. Prefills of 16 to 2,180 positions, and 8 positions after each, have the bits of one position at a time. So do prefills in pieces of 50 positions instead of 256, also after 1 to 8 positions of the pass before, whose records the linear attention takes into its matrices only then. From position 2,051 on the indexer leaves positions out; there 1 to 8 positions at once have these bits too.
2. 8 random programs of single positions, passes of up to 8 with some of them taken back, prefills and new starts, each on an engine with another cache and other settings: every logit has the same bits.
3. A state that was saved goes on with the same bits, also in an engine with another `--ctx` and a smaller cache: one after a pass of which positions were taken back, and one at position 2,061, where the indexer's keys count.

The tests find all of the 27 faults that were put into copies of the prefill and of the list of what a state holds. NemoChonk's tests pass as before.

*Measured* on the M2 Max, with the GPU at its full clock for the second: the recurrence of the linear attention takes 1.8 ms for 256 positions in one launch, so no threadgroup runs for more than the 3 ms of docs/metal.md (Phase 0 item 7). The sparse attention over 2,048 keys takes 1.1 ms for one position and 2.2 ms for 8, which is what the prefill gives it at a time. That is slow for what it computes, because each of the 16 heads adds in one chain after the other, and it is one of the candidates of step 9.

### Step 6: `run`, `serve` and `doctor` (S)

**Done.** What was built:

1. The metal row of `stbl/backends.py` lists `qwen4_moe`, and with it what the Metal engine does not have for this model: until step 10 the draft head, and images, the copies and sequence slots. The programs ask for that before they start something (`backends.lacks`).
2. So, until step 10, `run` and `serve` started without the draft head where `STBL_DSPARK` is not set, and the README's speed check (`scripts/bench_suite.py`) decoded one token a pass, as with `SUITE_NOSPEC=1`. The programs make no F11 copies, and `doctor` misses none. A request with an image is a 400, and `serve --parallel` above 1 is an error, each with the reason.
3. A release in a format that the engine does not read is refused by its config.json, before its weights are downloaded, on Linux too. The FP8 release has the same `model_type`, and so it was taken for this one: from reading the code, `run` would have downloaded 60 GB, and the load would have failed. Now the BF16 release is a variant in `model.json`, and `model_registry.entry` chooses among variants by the `quant_method`.
4. The small checkpoint has a tokenizer in the release's form.

*Checked:* `stbl/metal/test_qwen_model.py` starts the programs with the small checkpoint and a cache of 2 GiB, which holds 341 of its 1,280 experts. `run` and `serve` answer with the tokens that the engine's logits give, one position after the other: greedy and sampled, whole and streamed, in three conversations by turns and after a restart. So do the two turns of a sample of the speed check. The CPU tests check what each program asks and says, as on Linux and as on a Mac. The tests find all of the 15 faults that were put into copies of the code on purpose. NemoChonk's tests pass as before.

### Step 7: the FP8 release (M)

**Done**, on macOS alone (question 2 of section 10). What was built:

1. **The experts** (`experts_fp8.cu` and `experts_fp8_pf.cu` of the recipe). An expert is three matrices of 1 MiB, read as GLM-5.3-Flash's are. Their scales are elsewhere in the file and stay in memory: 768 bytes for an expert, 8 MB in all.
2. **The kernels.** The quantization of the input in groups of 128 values and the products (`gemv_fp8_b128.*` of `stbl/metal/ops`), the activation with the quantization of its output (`kernels_misc.*` of `stbl/models/glm5_next`), and the rows of the table times their scale (`kernels_ple.*`). CUDA's file has two forms of the product. Metal has the one whose order of additions can be read in the source; the other adds with the tensor cores, in an order that is not documented, and asking for it is an error. On the measured Mac the two products of the 8 experts of one position take 91 µs, against 158 µs in BF16.
3. **The release** is a variant in `model.json`, chosen by the `quant_method` `fp8`. On Linux it is refused before its download, as before: the CUDA row of `stbl/backends.py` says that this format is lacking.
4. **The small checkpoint and the reference** have the form of this release, too: 5.6 GB in files that take 1.6 GB of the drive. The reference runs Transformers' own FP8 modules. Only the kernel that these call, which is for a CUDA GPU or an XPU, is replaced by its formulas in PyTorch. Its source leaves open in which order the 128 products of a block are added, so the reference adds them exactly and rounds once.

*Checked:* `stbl/metal/test_qwen_kernels.py` compares the kernels with numpy, bit for bit, among them all 256 codes, blocks whose scale is tiny or 0, and products that cancel each other, which shows the order of the additions. `stbl/metal/test_weights.cpp` compares what a loaded model holds with the files, as in step 2. The tests of steps 4 to 6 pass with the small FP8 checkpoint as well (`stbl/metal/test_qwen_model.py --fp8`): in the five layers the engine is 0.29 to 0.68% off the reference on average and at most 1.09%, and the reference with its sums backwards 0.31 to 0.67% off itself, at most 1.14%. The logits are at most 0.24% off, and the best token is the same at all 200 positions. Prefill, verification and decode give the same bits, and `run` and `serve` answer with the tokens of the logits. Transformers itself computes this checkpoint on a Mac without rounding the inputs of the products to FP8, and is on average at most 0.60% off the reference in a layer. The tests find all of the 48 faults that were put into copies of the code on purpose. NemoChonk's tests pass as before.

### Step 8: the first run with released weights (S)

It needs the download, 60 GB for FP8 or 114 GB for BF16, and a decision to make it. It measures what random weights cannot show: how many experts are found in the cache, the tokens per second, and the memory pressure. It also shows whether the answers make sense. The comparison of BF16 with the official implementation (docs/metal.md, step E3b) needs reference files from a DGX Spark.

### Step 9: speed (L)

Step 8 decides what comes first. The candidates:

- **The reads**, most of a token's time on a Mac with 32 GiB. The engine reads the next layer's experts ahead, and during a stall it guesses them (`STBL_SPEC_PF`): both are to be measured here.
- **The round trips**, 6 ms for a token. Step 5.1 of docs/metal.md starts NemoChonk's routers before the attention. Here that is not possible, because the router reads a mix that is made after the attention. A lookup of the cache on the GPU is the alternative.
- **The products**, at the bar of docs/metal.md: 70% of the rate of a kernel that only reads.
- **The sparse attention**, 1.1 ms in each of its 10 layers for a position with 2,048 keys (step 5). The blocks of 128 keys can be computed at the same time, and the 8 heads that share keys and values can read them once.
- **The prefill's products** on the GPU's matrix functions, as in step 5.3 there.
- **The draft rule's first prices**, which come from a DGX Spark, as in step 5.5 there.

### Step 10: the draft head (M)

**Done**, for both releases. What was built:

1. **Two kernels**: the norm of what goes into the layer (`stbl_qw_rms1p`, in `kernels_misc.*`), and an embedding row that comes from the drive (`stbl_bf16_to_f32_async`, in `embed.*` of `stbl/metal/ops`). The others of the layer are those of step 3, and the screens that score its drafts were there already.
2. **The experts of the FP8 release** in this layer. The drafts read them as the trunk reads its own.
3. **The programs** draft by default, up to 7 tokens at a time as on CUDA. `STBL_DSPARK=0` turns that off.

*Checked:* `stbl/metal/test_qwen_kernels.py` and `test_ops.py` compare the two kernels with numpy, bit for bit. `stbl/metal/test_qwen_model.py` checks on both small checkpoints:

1. **The layer, row by row, against Transformers' own** from the same inputs: the 78 to 87 rows of a text, and the 48 of the drafts after the first, each of which goes on from the row before it. The recipe takes one norm for the four streams of a position, and with `STBL_QW_MTP_HNORM=1` one for each, as Transformers does; both are compared. Rows are left out where the router's 8th and 9th scores are at most two steps of BF16 apart, because the two may take different experts there; 49 to 52 of the text's rows and 28 to 35 of the others are compared. The streams are at most 0.69% off on average and 0.94% at the worst row, and the reference with its sums backwards is 0.71% and 0.98% off itself. All 56 drafts of each run are the most likely token of the BF16 output head; the head that scores them has fewer bits.
2. **The same tokens and logits as without drafts**, bit for bit: 7 at a time or fewer, scored on every row of the output head, with either norm, and with embedding rows and experts that come from the drive.
3. **The same state of the draft head** after 300 positions, whatever way the engine came there.
4. **The programs.** `run`, `serve` and the speed check give the same answers with the draft head as without it.

The tests find all of the 19 faults that were put into copies of the code on purpose. NemoChonk's tests of its draft head and of the programs pass as before. How often a draft is right, and so how much faster an answer comes, is for steps 8 and 9 to show: the small checkpoint is made so that its drafts are often right, for the tests to have some that are kept.

### Step 11: images (M)

The 15 entry points of the tower and of the positions that an image takes. Its attention kernels hold at most 24.6 KB of threadgroup memory (counted in the source), so they fit.

*Exit:* each stage of the tower against Transformers' own, and a text with images gives the same bits however it is fed.

### Step 12: the F11 copies (M)

F11 stores the BF16 values in about 11 bits without loss. It is for those who want the bits of the BF16 release with fewer reads; FP8 reads less.

*Exit:* the same bits with the copies as without them.

## 8. How each step is checked

As in [docs/metal.md, section 7](metal.md#7-how-each-step-is-checked). What is particular to this model:

| What | Check |
|---|---|
| A kernel | Against numpy, bit for bit, in the release's shapes, with 1 to 8 columns and with zeros, the largest and the smallest values |
| The small model | Layer by layer against Transformers' own code on the CPU, within what that code differs from itself |
| The Mac build with itself | The same bits from prefill, verification and decode, below and above 2,051 positions |
| FP8 | All 256 codes; the quantization of the inputs against numpy; the model against a reference of our own |
| NemoChonk | Its tests pass unchanged after each step, for the two models share `stbl/metal/ops` |
| The CUDA build | `stbl/metal/test_cuda_build.py` |

## 9. Risks

| Risk | What is known | What is done about it |
|---|---|---|
| The reads take most of the time on a Mac with 32 GiB | 101 to 252 ms for a token if all experts were used equally often (section 2). The share that real text finds in the cache is not known | FP8 before the first real run; step 8 measures before step 9 tunes |
| The attention does not have CUDA's bits | The order in CUDA's tensor cores is not documented | The comparison with the official code, as for NemoChonk's image tower |
| A test with random weights hides an error | The official code's own two formulas choose another token at 9 of 200 positions (step 2) | The streams are compared layer by layer; the kernels bit for bit |
| Nothing to compare the FP8 release with | The engine does not read it on Linux, and Transformers rounds the inputs of its products to FP8 on a CUDA GPU or an XPU only | Transformers' modules with a kernel of our own as the reference (step 7); question 2 |
| The guess during a stall has never run on a Mac | It uses a second stream of launches. `stbl/metal/test_streams.cpp` tests such streams, but no model has used them for it | Off until step 9, then the same bits with and without it |

## 10. Open questions

1. Which release is downloaded for step 8, and when? The recommendation for a Mac with 32 GiB is FP8, 60 GB.
2. The recipe reads the FP8 release on macOS alone (step 7). May that stay so, or is it to run on CUDA too? The second needs someone with a DGX Spark.
3. Is step 12 still wanted, now that FP8 runs? The F11 copies keep the bits of the BF16 release, but take 163 GB on the drive with it and read 1.4 times as much as FP8 for each miss.

## 11. Proposed files

```
stbl/models/qwen4_exp/
  kernels_hc.*, kernels_misc.*, kernels_gdn.*, kernels_qsa.*, kernels_ple.*, kernels_bf16x.*
                         there already: .metal and .mm files beside the .cu files of these names (step 3)
  kq_dense_dev.h         there already: what these kernels share
  kernels_nvfp4.*        there already: the kernel of step 5
  experts_fp8.cu, experts_fp8_pf.cu
                         there already: the experts of the FP8 release, on macOS alone (step 7)
  kernels_off.mm         there already: the forms that are off (step 1)
  kernels_vision.*       there already with one kernel; the tower's come in step 11
stbl/models/glm5_next/kernels_misc.*
                         there already: the activation of step 7
stbl/metal/ops/          there already: router_softmax.*, swiglu_bf16.*, moe_sum_w.*, gemv_fp8_b128.* and head_bf16.mm, whose kernels are in
                         head_screen.metal; gemv_f11.* comes in step 12
stbl/metal/test_qwen.cpp the checks of step 1, there already
stbl/metal/small_qwen.py, test_qwen_model.py, test_drive.h
                         there already: the small checkpoint, the tests of the whole model, and what the tests of the reads ask macOS
stbl/metal/test_qwen_kernels.py
                         the tests of the kernels, there already
ref/run_ref_qwen4_moe.py the reference, there already
```

The Makefile's Darwin branch takes in every `.metal` and `.mm` file of these directories already.
