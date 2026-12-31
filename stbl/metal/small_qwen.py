"""A small checkpoint for the tests of Qwen4-35B-A3B (docs/qwen4-metal.md, step 2): its layers in their official shapes, with random
weights, but five of them, few tokens and a small n-gram table, and the draft head's layer. It has the files of the BF16 release that the
engine and the reference (ref/run_ref_qwen4_moe.py) read: config.json, the shards and their index, and a tokenizer of the release's form.

    python3 stbl/metal/small_qwen.py DIR       files of 10.4 GB that take 2.4 GB of the drive; needs numpy and a drive with APFS

    import small_qwen
    small_qwen.make(DIR, pattern="LNLSL", vocab=12288, seed=1)
    small_qwen.cut(DIR, TO, layers)            the same without the layers from this one on: links to its files

pattern: a letter for each layer. L has linear attention, S sparse attention, and N linear attention and before it the n-gram rows; the
engine takes one N, and not as the first layer. A layer has 256 experts, no fewer, for the engine takes no other number: 1.5 GiB. To save
space each layer's experts are in a clone of the first one's file, of which APFS stores only what differs: 8 KiB of every expert, so that no
two are alike.
"""
import ctypes
import json
import math
import os
import sys

import numpy as np

from small_model import Shard, bf16

HC, D, LOW = 4, 2048, 256  # the streams, their width, and what a mix of them goes through
H = HC * D
EXPERTS, INTER = 256, 512
PARTS, HEADS = 128, 16  # the n-gram table's parts, and the rows of a position
TEXT = "model.language_model."
# the release's added tokens from the id vocab - 276 on, by their ids
SPECIAL = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
           "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
           "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
           "<think>", "</think>")
WORDS = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def config(pattern, vocab, base):
    """The release's config.json for these layers and tokens, without the vision tower. Its special tokens are the last 276 here, too."""
    end = vocab - 276
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"], "image_token_id": end + 12, "language_model_only": False, "model_type": "qwen4_moe",
        "text_config": {
            "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": end, "dtype": "bfloat16", "eos_token_id": end,
            "full_attention_interval": 4, "hc_count": HC, "hc_lowrank": LOW, "head_dim": 256, "heads_per_ngram": HEADS // 2, "hidden_act": "silu",
            "hidden_size": D, "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
            "indexer_n_heads": 4, "initializer_range": 0.02,
            "layer_types": ["full_attention" if c == "S" else "linear_attention" for c in pattern], "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128, "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_value_head_dim": 128,
            "make_ngram_vocab_size_divisible_by": 512, "mamba_ssm_dtype": "float32", "max_position_embeddings": 1048576,
            "model_type": "qwen4_moe_text", "moe_intermediate_size": INTER,
            "mtp": {"hybrid": True, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": None, "num_hidden_layers": 1,
                    "rope_theta": 10000000},
            "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False, "ngram_size": 3, "ngram_vocab_size_base": base,
            "num_attention_heads": 16, "num_experts": EXPERTS, "num_experts_per_tok": 8, "num_hidden_layers": len(pattern),
            "num_key_value_heads": 2, "output_gate_type": "sigmoid", "output_router_logits": False, "pad_token_id": None,
            "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": D, "ple_layer_ids": [pattern.index("N") + 1],
            "rms_norm_eps": 1e-06,
            "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                                "rope_type": "default"},
            "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": INTER, "split_ngram_parts": PARTS, "tie_word_embeddings": False,
            "use_cache": True, "vocab_size": vocab},
        "tie_word_embeddings": False, "transformers_version": "5.26.0.dev0", "video_token_id": end + 13, "vision_end_token_id": end + 10,
        "vision_start_token_id": end + 9}


def tokenizer(vocab):
    """The files of the release's tokenizer that the engine reads, for these tokens: the 256 bytes, pairs of them up to the special tokens, and
    these. As in the release the ids behind them have no text."""
    end = vocab - 276
    shown = [*range(33, 127), *range(161, 173), *range(174, 256)]  # (the bytes that stand for themselves; the others are the characters from 256 on)
    letters = sorted(map(chr, shown), key=lambda c: not "a" <= c <= "z") + [chr(256 + i) for i in range(256 - len(shown))]
    pairs = [(a, b) for a in letters for b in letters][: end - 256]
    level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    split = {"type": "Split", "pattern": {"Regex": WORDS}, "behavior": "Isolated", "invert": False}
    plain = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
    return {
        "tokenizer-compat/tokenizer.json": {
            "version": "1.0", "truncation": None, "padding": None, "added_tokens": [{"id": end + i, "content": t, **plain} for i, t in enumerate(SPECIAL)],
            "normalizer": None, "pre_tokenizer": {"type": "Sequence", "pretokenizers": [split, level]}, "post_processor": None, "decoder": level,
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": False,
                      "byte_fallback": False, "ignore_merges": False, "vocab": {t: i for i, t in enumerate(letters + [a + b for a, b in pairs])},
                      "merges": [f"{a} {b}" for a, b in pairs]}},
        "tokenizer_config.json": {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "tokenizer_class": "Qwen4Tokenizer"},
        "generation_config.json": {"bos_token_id": end, "do_sample": True, "eos_token_id": [end + 2, end], "pad_token_id": end, "temperature": 1.0,
                                   "top_k": 20, "top_p": 0.95}}


def write(d, files):
    for name, content in files.items():
        path = os.path.join(d, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(content, f)


def primes(n, count):
    """The first `count` primes from n on, the sizes of the n-gram table's 16 heads"""
    return [p for p in range(n, 2 * n) if all(p % q for q in range(2, math.isqrt(p) + 1))][:count]


class Experts:
    """The files of the layers' experts, whose two matrices are one tensor each for all of them, as in the release"""

    HEAD = 1000  # bytes before the tensors, for names of any layer. The release's experts do not begin at a multiple of 4 KiB either
    MATRICES = ("down_proj", D, INTER, -2), ("gate_up_proj", 2 * INTER, D, -4)  # rows, columns, and the values are between +-2^this

    def __init__(self, g):
        self.g, self.first = g, None
        r = np.arange(1 << 16)  # a random BF16 value: 1 bit for the sign, 7 for the mantissa, and of the other 8 the zeros in front lower
        zeros = 8 - np.ceil(np.log2((r >> 7 & 255) + 1)).astype(int)  # the exponent, which spreads the values evenly
        self.values = {top: (r & 0x807F | 126 + top - zeros << 7).astype(np.uint16) for _, _, _, top in self.MATRICES}

    def random(self, n, top):
        return self.values[top][np.frombuffer(self.g.bytes(2 * n), np.uint16)].data

    def head(self, at):
        head, end = {}, 0
        for name, rows, k, _ in self.MATRICES:
            head[at + name] = {"dtype": "BF16", "shape": [EXPERTS, rows, k], "data_offsets": [end, end + 2 * EXPERTS * rows * k]}
            end += 2 * EXPERTS * rows * k
        return (self.HEAD - 8).to_bytes(8, "little") + json.dumps(head).encode().ljust(self.HEAD - 8), list(head)

    def write(self, path, at):
        """The experts of the layer whose names begin with `at`; returns the tensors' names"""
        head, names = self.head(at)
        if self.first is None:
            self.first = path
            with open(path, "wb") as f:
                f.write(head)
                for _, rows, k, top in self.MATRICES:
                    for _ in range(EXPERTS):
                        f.write(self.random(rows * k, top))
            return names
        if os.path.exists(path):
            os.remove(path)
        if ctypes.CDLL(None, use_errno=True).clonefile(os.fsencode(self.first), os.fsencode(path), 0):
            raise OSError(ctypes.get_errno(), "cannot be a clone of the first layer's experts, which needs a drive with APFS", path)
        with open(path, "r+b") as f:
            f.write(head)
            start = self.HEAD
            for _, rows, k, top in self.MATRICES:
                for _ in range(EXPERTS):  # one of the file's blocks of 4 KiB that this expert has for itself
                    end = start + 2 * rows * k
                    f.seek(int(self.g.integers(-(-start // 4096), end // 4096)) * 4096)
                    f.write(self.random(2048, top))
                    start = end
        return names


def make(d, pattern="LNLSL", vocab=12288, seed=1):
    g, base = np.random.default_rng(seed), 20000
    os.makedirs(d, exist_ok=True)
    where, files, count, shard, experts = {}, 0, 2 * len(pattern) + 4, None, Experts(g)

    def path():
        nonlocal files
        files += 1
        return os.path.join(d, f"model-{files:05d}-of-{count:05d}.safetensors")

    def begin():
        nonlocal shard
        shard = Shard(path())

    def end():
        shard.close()
        where.update({name: os.path.basename(shard.path) for name in shard.head})

    def vector(name, n, mean, dev):
        shard.put(name, bf16(mean + dev * g.standard_normal(n, np.float32)), "BF16")

    def matrix(name, rows, k, size, more=0):  # the products of a row of ones and minus ones have `size` as their standard deviation
        w = g.standard_normal((rows, k), np.float32) * np.float32(size / k**0.5) + more
        shard.put(name + ".weight", bf16(w), "BF16")
        return w

    def taps(name, channels):  # a convolution's, one position's the largest
        shard.put(name + ".weight", bf16(g.standard_normal((channels, 1, 4), np.float32) * np.float32([0.2, 0.3, 0.5, 1])), "BF16")

    def residual(at, inject=True):  # the norms of the layers multiply by 1 + weight
        vector(at + "hc_norm.weight", H, 0, 0.1)
        matrix(at + "input_mix_weight_down", LOW, H, 4)
        matrix(at + "input_mix_weight_up", H, LOW, 2)
        if inject:
            matrix(at + "block_inject_weight", HC, H, 4)

    def linear(at):
        for name, rows in ("in_proj_qkv", 8192), ("in_proj_z", 4096), ("in_proj_a", 32), ("in_proj_b", 32):
            matrix(at + name, rows, D, 2)
        taps(at + "conv1d", 8192)
        shard.put(at + "A_log", bf16(g.uniform(-3, 0, 32)), "BF16")
        shard.put(at + "dt_bias", bf16(g.uniform(-2, 1, 32)), "BF16")
        vector(at + "norm.weight", 128, 1, 0.1)  # (this one multiplies by its weight)
        matrix(at + "out_proj", D, 4096, 2)

    def sparse(at):
        for name, rows in ("q_proj", 8192), ("k_proj", 512), ("v_proj", 512), ("indexer.index_qk_proj", 640):
            matrix(at + name, rows, D, 2)
        matrix(at + "o_proj", D, 4096, 4)
        for name, n, mean in ("q_norm", 256, 1), ("k_norm", 256, 0), ("indexer.q_layernorm", 128, 0), ("indexer.k_layernorm", 128, 0):
            vector(at + name + ".weight", n, mean, 0.1)

    def ngrams(at):
        matrix(at + "key_proj", H, D, 2)
        matrix(at + "value_proj", D, D, 2)
        for name in "norm_key", "norm_query", "norm_conv":
            vector(at + name + ".weight", H, 0, 0.1)
        taps(at + "conv1d", H)
        sizes = primes(base, HEADS)
        for name, v in (("layer_multipliers", [2 * int(x) + 1 for x in g.integers(0, 2**62 // vocab, 3)]),  # times a token below 2^63
                        ("ngram_heads_vocab_sizes", sizes), ("ngram_heads_offsets", np.cumsum([0] + sizes[:-1]))):
            shard.put(at + "ple_embedding." + name, np.array(v, np.int64), "I64")
        rows = -(-sum(sizes) // 512) * 512 // PARTS
        for i in range(PARTS):
            shard.put(at + f"ple_embedding.ngram_embedding.shard_{i}.weight", bf16(g.standard_normal((rows, D // HEADS), np.float32)), "BF16")

    def layer(at, kind):
        begin()
        if kind == "N":
            ngrams(at + "ple.")
        residual(at + "attn_hyper_connection.")
        sparse(at + "self_attn.") if kind == "S" else linear(at + "linear_attn.")
        residual(at + "mlp_hyper_connection.")
        matrix(at + "mlp.gate", EXPERTS, D, 3)
        for name, rows, k, size in ("gate_proj", INTER, D, 2), ("up_proj", INTER, D, 2), ("down_proj", D, INTER, 4):
            matrix(at + "mlp.shared_expert." + name, rows, k, size)
        matrix(at + "mlp.shared_expert_gate", 1, D, 2)
        end()
        name = path()
        where.update(dict.fromkeys(experts.write(name, at + "mlp.experts."), os.path.basename(name)))

    begin()
    embeddings = matrix(TEXT + "embed_tokens", vocab, D, D**0.5)
    # Each token makes another one likely after it: that one's row of the output head has a share of the first one's embedding, of which
    # the last hidden state still has some, and that of the draft head more. So it has the best logit at two of three positions.
    before = np.random.default_rng(seed).permutation(vocab)
    matrix("lm_head", vocab, D, 4, embeddings[before] * np.float32(1.8 / D**0.5))
    residual(TEXT + "hyper_connection_mixer.", False)
    end()
    for i, kind in enumerate(pattern):
        layer(TEXT + f"layers.{i}.", kind)
    layer("mtp.layers.0.", "S")
    begin()  # what the draft head has besides its layer
    vector("mtp.pre_fc_norm_embedding.weight", D, 0, 0.1)
    vector("mtp.pre_fc_norm_hidden.weight", H, 0, 0.1)
    matrix("mtp.fc_embedding", D, D, 1, 0.6 * np.eye(D, dtype=np.float32))
    matrix("mtp.fc_hidden", D, D, 1)
    residual("mtp.hyper_connection_mixer.", False)
    end()
    assert files == count
    write(d, {"model.safetensors.index.json": {"metadata": {}, "weight_map": where}, "config.json": config(pattern, vocab, base), **tokenizer(vocab)})


def cut(d, to, layers):
    with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
        c = json.load(f)
    with open(os.path.join(d, "model.safetensors.index.json"), encoding="utf-8") as f:
        where = json.load(f)["weight_map"]
    c["text_config"].update(num_hidden_layers=layers, layer_types=c["text_config"]["layer_types"][:layers])
    where = {name: file for name, file in where.items() if not name.startswith(TEXT + "layers.") or int(name.split(".")[3]) < layers}
    os.makedirs(to, exist_ok=True)
    for file in set(where.values()):
        os.symlink(os.path.join(os.path.realpath(d), file), os.path.join(to, file))
    write(to, {"model.safetensors.index.json": {"metadata": {}, "weight_map": where}, "config.json": c, **tokenizer(c["text_config"]["vocab_size"])})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    make(sys.argv[1])
