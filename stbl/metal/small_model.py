"""A small checkpoint for the tests of a whole model (docs/metal.md, step 3.4): the layers of NemoChonk-Nano-95B-A7B in their official
shapes, with random weights, but few blocks, experts and tokens, and a vision tower of few layers. It has the files of the release that
the engine, `stblarge run` and `stblarge serve`, and the reference (ref/run_ref_nemochonk.py) read: params.json, tekken.json, the shards
and their index.

    python3 stbl/metal/small_model.py DIR       1.9 GB, in a few seconds; needs numpy

    import small_model
    small_model.make(DIR, pattern="M*EMEMEM-", experts=32, vocab=12288, topk=16, seed=1, tower=2, data=None)

pattern: hybrid_layer_pattern, M a GDP mixer, * a sparse attention, each followed by E (MoE), - (dense) or no FFN. The default has each
kind of block, 3 MoE layers, and an attention that chooses among the positions from the 17th on (dsa.topk, 2048 in the release).
experts: 20 at least, for the engine ranks that many of a layer (twice those that a token takes). data: so many of a layer's experts have
weights of their own, and the others share these, which keeps a checkpoint of many experts small; the engine reads such a file, the
reference does not. tower: the vision tower's layers.
"""
import base64
import itertools
import json
import os
import sys

import numpy as np

RELEASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "testdata", "NemoChonk-Nano-95B-A7B-Preview")


def bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


class Shard:
    """A safetensors file, written tensor by tensor: the header is known at the end, so the data waits in a file of its own"""

    def __init__(self, path):
        self.path, self.head, self.at = path, {}, 0
        self.data = open(path + ".data", "wb")

    def put(self, name, a, dtype):
        a = np.ascontiguousarray(a)
        self.head[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [self.at, self.at + a.nbytes]}
        self.data.write(a.data)
        self.at += a.nbytes

    def close(self):
        self.data.close()
        h = json.dumps(self.head).encode()
        h += b" " * (-len(h) % 8)
        with open(self.path, "wb") as out, open(self.path + ".data", "rb") as data:
            out.write(len(h).to_bytes(8, "little") + h)
            while part := data.read(1 << 24):
                out.write(part)
        os.remove(self.path + ".data")


def tokenizer(vocab):
    """A tekken.json of `vocab` tokens: the release's special tokens under their ids, its pattern, its model settings and its image settings
    (what the tests of the chat format hold of its file), then the 256 bytes, and pairs and triples of them."""
    with open(os.path.join(RELEASE, "chat_ids.json"), encoding="utf-8") as f:
        fix = json.load(f)
    n = max(fix["special"].values()) + 1
    letters = bytes(range(97, 123)) + b" "
    order = letters + bytes(b for b in range(256) if b not in letters)
    text = itertools.chain.from_iterable(itertools.product(order, repeat=k) for k in (1, 2, 3))
    return {"config": {**fix["config"], "default_vocab_size": vocab, "default_num_special_tokens": n},
            "vocab": [{"rank": i, "token_bytes": base64.b64encode(bytes(t)).decode(), "token_str": bytes(t).decode(errors="replace")}
                      for i, t in enumerate(itertools.islice(text, vocab - n))],
            "special_tokens": [{"rank": i, "token_str": t, "is_control": True} for t, i in fix["special"].items()],
            "model_settings_builder": fix["model_settings_builder"], "image": fix["image"]}


def make(d, pattern="M*EMEMEM-", experts=32, vocab=12288, topk=16, seed=1, tower=2, data=None):
    g = np.random.default_rng(seed)
    with open(os.path.join(RELEASE, "params.json"), encoding="utf-8") as f:
        p = json.load(f)
    D = p["dim"]
    p["n_layers"], p["hybrid_layer_pattern"], p["vocab_size"], p["moe"]["num_experts"] = len(pattern), pattern, vocab, experts
    p["dsa"]["topk"], p["dsa"]["sharing"] = topk, ",".join("full" if c == "*" else "off" for c in pattern)
    p["mtp"]["dsa"]["topk"], p["vision_encoder"]["num_hidden_layers"] = topk, tower
    os.makedirs(d, exist_ok=True)
    where, shard, files = {}, None, 0

    def begin():
        nonlocal shard, files
        files += 1
        shard = Shard(os.path.join(d, f"consolidated-{files:05d}.safetensors"))

    def end():
        shard.close()
        where.update({name: os.path.basename(shard.path) for name in shard.head})

    def vector(name, n, mean, dev):
        shard.put(name, bf16(mean + dev * g.standard_normal(n, np.float32)), "BF16")

    def matrix(name, rows, k, size=1.0, more=0):  # the products of a normed row have about `size` as their standard deviation
        w = g.standard_normal((rows, k), np.float32) * np.float32(size / k**0.5) + more
        shard.put(name + ".weight", bf16(w), "BF16")
        return w

    def mxfp8(name, rows, k, more=0):  # BF16 values, and for each 32 the power of two that takes the largest to at most 448
        w = g.standard_normal((rows, k), np.float32) * np.float32(k**-0.5) + more
        shard.put(name + ".weight", bf16(w), "BF16")
        shard.put(name + ".qscale_weight", bf16(np.exp2(np.ceil(np.log2(np.abs(w.reshape(rows, k // 32, 32)).max(-1) / 448)))), "BF16")

    def connection(at, kind):
        vector(f"{at}{kind}_connection.reader.read_logit", 3, 0, 1)
        vector(f"{at}{kind}_connection.writer.write_logit", 3, 0, 1)
        vector(f"{at}{kind}_connection.writer.discount.retention_logit", 3, 0, 2)
        vector(f"{at}{kind}_norm.weight", D, 1, 0.1)

    def attention(at):
        for name, rows, k in ("wq", 4096, D), ("wk", 256, D), ("wv", 256, D), ("wo", D, 4096), ("indexer.wq_b", 512, D):
            mxfp8(at + "attention." + name, rows, k)
        matrix(at + "attention.indexer.wk", 128, D)
        matrix(at + "attention.indexer.weights_proj", 4, D)
        for name, n in ("q_input_norm", D), ("k_norm", 128):
            vector(at + f"attention.indexer.{name}.weight", n, 1, 0.1)
            vector(at + f"attention.indexer.{name}.bias", n, 0, 0.1)

    def moe(at):
        vector(at + "shortcut_moe_pre_norm.weight", D, 1, 0.1)
        mxfp8(at + "shared_experts.w1", 4096, D)
        mxfp8(at + "shared_experts.w2", D, 4096)
        matrix(at + "routed_expert_down_proj", 768, D)
        matrix(at + "routed_expert_up_proj", D, 768)
        vector(at + "routed_expert_norm.weight", 768, 1, 0.1)
        matrix(at + "gate", experts, D, 1.5)
        vector(at + "router_biases", experts, 0, 0.05)
        for e in range(experts):  # MXFP4: any code is a value, and the scales are the exponents of 2^-6 and 2^-5, or 2^-8 and 2^-7
            for name, rows, k, low in ("w1", 4096, 768, 121), ("w2", 768, 4096, 119):
                if data and e >= data:
                    for end in "weight", "weight_scale":
                        shard.head[at + f"experts.{e}.{name}.{end}"] = shard.head[at + f"experts.{e % data}.{name}.{end}"]
                    continue
                shard.put(at + f"experts.{e}.{name}.weight", np.frombuffer(g.bytes(rows * k // 2), np.uint8).reshape(rows, k // 2), "U8")
                shard.put(at + f"experts.{e}.{name}.weight_scale", g.integers(low, low + 2, (rows, k // 32), np.uint8), "U8")

    begin()
    embeddings = matrix("tok_embeddings", vocab, D, D**0.5)
    # Each token makes another one likely after it: that one's row of the output head has a share of the first one's embedding, of which
    # the last hidden state still has some, and that of the draft head more. So the drafts are right about half of the time.
    before = np.random.default_rng(seed).permutation(vocab)
    matrix("output", vocab, D, 4, embeddings[before] * np.float32(1.4 / D**0.5))
    vector("norm.weight", D, 1, 0.1)
    vector("wide_residual_readout.read_logit", 3, 0, 1)
    end()
    for s, kind in enumerate(pattern):
        at = f"layers.{s}."
        if kind in "M*":
            mixer = at  # an MoE's tensors sit on the sublayer of the mixer before it
            begin()
            connection(at, "attention")
        if kind == "M":
            for name, rows in ("wq", 3072), ("wk", 9216), ("wv", 4608), ("wo_gate", 1536), ("w_decay", 24), ("w_beta", 72):
                matrix(at + "attention." + name, rows, D)
            for name, rows in ("q", 3072), ("k", 9216), ("v", 4608):
                shard.put(at + f"attention.{name}_conv1d.weight", bf16(g.standard_normal((rows, 4), np.float32) * np.float32([0.2, 0.3, 0.5, 1])), "BF16")
            shard.put(at + "attention.decay.A_log", bf16(g.uniform(-3, 0, 24)), "BF16")
            shard.put(at + "attention.decay.dt_bias", bf16(g.uniform(-2, 1, 24)), "BF16")
            vector(at + "attention.o_norm.weight", 1536, 1, 0.1)
            matrix(at + "attention.wo", D, 1536)
        elif kind == "*":
            attention(at)
        elif kind == "-":
            connection(at, "ffn")
            mxfp8(at + "ffn.ffn.w1", 12288, D)
            mxfp8(at + "ffn.ffn.w2", D, 12288)
        elif kind == "E":
            connection(mixer, "ffn")
            vector(mixer + "shortcut_moe_reader.read_logit", 3, 0, 1)
            moe(mixer)
        if s + 1 == len(pattern) or pattern[s + 1] in "M*":
            end()
    begin()  # the draft head
    attention("mtp_layers.0.")
    moe("mtp_layers.0.")
    for name in "mtp_norm_e", "mtp_norm_h", "mtp_norm", "mtp_layers.0.attention_norm", "mtp_layers.0.ffn_norm":
        vector(name + ".weight", D, 1, 0.1)
    mxfp8("mtp_linear", D, 2 * D, 0.6 * np.eye(D, 2 * D, dtype=np.float32))
    end()
    begin()  # the vision tower
    v = p["vision_encoder"]
    V, inner, patch = v["hidden_size"], v["intermediate_size"], v["patch_size"]
    shard.put("vision_encoder.patch_conv.weight", bf16(g.standard_normal((V, 3, patch, patch), np.float32) * np.float32((3 * patch**2) ** -0.5)), "BF16")
    vector("vision_encoder.ln_pre.weight", V, 1, 0.1)
    for i in range(tower):
        at = f"vision_encoder.transformer.layers.{i}."
        for name in "attention_norm", "ffn_norm":
            vector(at + name + ".weight", V, 1, 0.1)
        for name, rows, k, size in (("attention.wq", V, V, 2), ("attention.wk", V, V, 1), ("attention.wv", V, V, 1), ("attention.wo", V, V, 1),
                                    ("feed_forward.w1", inner, V, 1), ("feed_forward.w3", inner, V, 1), ("feed_forward.w2", V, inner, 2)):
            matrix(at + name, rows, k, size)
    vector("pre_mm_projector_norm.weight", V, 1, 0.1)
    matrix("patch_merger.merging_layer", V, v["spatial_merge_size"] ** 2 * V)
    matrix("vision_language_adapter.w_in", D, V)
    matrix("vision_language_adapter.w_out", D, D, 1.7)
    end()
    with open(os.path.join(d, "consolidated.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {}, "weight_map": where}, f)
    for name, text in ("params.json", p), ("tekken.json", tokenizer(vocab)):
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            json.dump(text, f)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    make(sys.argv[1])
