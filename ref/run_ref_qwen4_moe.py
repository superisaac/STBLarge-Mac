"""Official reference for Qwen4-35B-A3B in BF16 (Qwen/Qwen4-35B-A3B @ c93e56b), text only, on the CPU: the streams after every layer, the
experts that each layer takes, and the logits.

The arithmetic is Transformers' own (models/qwen4_moe/modeling_qwen4_moe.py as installed; written with 5.27.1): Qwen4MoeForCausalLM, built
without weights and given the checkpoint's by name ("model.X" is the checkpoint's "model.language_model.X"). They are mapped from the files,
so a forward reads the experts that it needs and no others. Two things are done here instead of there:
  - the n-gram table, one tensor to the model and 128 in the checkpoint, is read row by row;
  - the causal convolutions (causal_conv1d_fn and causal_conv1d_update), of which torch computes one in a quarter of a second on a CPU in
    BF16, however few the positions: here the same products are added in fp32, the oldest position's first, and rounded to BF16 once.
    That gives torch's bits (stbl/metal/test_qwen_model.py).

usage: run_ref_qwen4_moe.py OUT.npz --ckpt DIR --ids 1,2,3 [--step N] [--attn eager] [--backwards]
  OUT.npz: streams [layers][positions][8192] and logits [positions][vocab], BF16 values in fp32; experts and weights [layers][positions][8],
    the best expert first; router [layers][positions][256], its logits.
  --step N: N positions in a forward and the cache in between, instead of all positions in one. The official code computes the linear
    attention of one position and that of several by different formulas, so this shows how far the reference is from itself.
  --backwards: most of its sums go from the last value to the first. Their order is no part of the official code, for torch's libraries choose
    it, so this shows how far from the reference another right implementation can be.
"""
import argparse
import contextlib
import itertools
import json
import os
import sys
import types

import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import configuration_qwen4_moe as C
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

BF = torch.bfloat16


def conv(x, weight, bias=None, activation=None, dilation=1, **_):
    """causal_conv1d_fn: each channel of x [1][channels][positions] with its taps, `dilation` positions apart, the last one at the position"""
    n, taps, out = x.shape[-1], weight.shape[-1], 0
    x = torch.nn.functional.pad(x.float(), ((taps - 1) * dilation, 0))
    for t in range(taps):
        out = out + x[..., t * dilation : t * dilation + n] * weight[:, t, None].float()
    return M.ACT2FN[activation](out.to(BF)) if activation else out.to(BF)


def conv_step(x, state, weight, bias=None, activation=None):
    """causal_conv1d_update: the same after the positions in `state`, which takes the new ones"""
    n, x = x.shape[-1], torch.cat([state, x], -1)
    state.copy_(x[..., -state.shape[-1] :])
    return conv(x, weight, bias, activation)[..., -n:]


OFFICIAL = M.causal_conv1d_fn, M.causal_conv1d_update  # (for the test that compares them with these)
M.causal_conv1d_fn, M.causal_conv1d_update = conv, conv_step


@contextlib.contextmanager
def backwards():
    """The sums of the products and of the norms (Qwen4MoeTextRMSNorm) go from the last value to the first. Those of the experts' products, of the
    attention and of the gated norm stay as they are."""
    linear, norm = torch.nn.functional.linear, M.Qwen4MoeTextRMSNorm._norm
    torch.nn.functional.linear = lambda x, weight, bias=None: linear(x.flip(-1), weight.flip(-1), bias)
    M.Qwen4MoeTextRMSNorm._norm = lambda self, x: norm(self, x.flip(-1)).flip(-1)
    try:
        yield
    finally:
        torch.nn.functional.linear, M.Qwen4MoeTextRMSNorm._norm = linear, norm


class Rows(torch.nn.Module):
    """The n-gram table, from its parts"""

    def __init__(self, parts):
        super().__init__()
        self.parts, self.weight = parts, torch.empty(0)  # (its caller asks where the weight is)

    def forward(self, ids):
        n = len(self.parts[0])
        return torch.stack([self.parts[i // n][i % n] for i in ids.flatten().tolist()]).view(*ids.shape, -1)


def mapped(path):
    """The tensors of a safetensors file, mapped"""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    for name, t in head.items():
        kind = {"BF16": np.int16, "I64": np.int64}[t["dtype"]]
        x = torch.from_numpy(np.memmap(path, kind, "c", 8 + n + t["data_offsets"][0], tuple(t["shape"])))
        yield name, x.view(BF) if kind is np.int16 else x


class Model:
    def __init__(self, ckpt, attn="sdpa"):
        with open(os.path.join(ckpt, "model.safetensors.index.json"), encoding="utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        have = dict(itertools.chain.from_iterable(mapped(os.path.join(ckpt, s)) for s in shards))
        self.cfg = C.Qwen4MoeConfig.from_pretrained(ckpt).text_config
        self.cfg._attn_implementation = attn
        torch.set_default_dtype(BF)
        with torch.device("meta"):
            net = self.net = M.Qwen4MoeForCausalLM(self.cfg).eval()
        torch.set_default_dtype(torch.float32)
        net.model.rotary_emb = M.Qwen4MoeTextRotaryEmbedding(self.cfg)
        for name, mod in list(net.named_modules()):
            if isinstance(mod, M.Qwen4MoeTextNGramEmbedding):
                table = name.replace("model.", "model.language_model.", 1) + ".ngram_embedding.shard_{}.weight"
                mod.ngram_embedding = Rows([have[table.format(i)] for i in range(self.cfg.split_ngram_parts)])
        net.load_state_dict({k: have[k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k] for k in net.state_dict()},
                            assign=True)

    @torch.no_grad()
    def run(self, tokens, step=0, streams=None, back=False):
        """The outputs of the file's head for these tokens. streams [layers][positions][8192]: each layer starts from these of the layer before
        it, and the logits are made from the last ones, so that what a layer's roundings change does not grow in the next ones. back: --backwards."""
        layers, got, at = self.net.model.layers, types.SimpleNamespace(streams=[], experts=[], weights=[], router=[]), 0

        def begin(layer):
            def hook(_, args):
                x = args[0]
                return (torch.from_numpy(streams[layer - 1][None, at : at + x.shape[1]]).to(x), *args[1:])

            return hook

        def end(_, args, out):
            got.streams.append(out[0].float().numpy())

        def route(_, args, out):
            for to, x in zip((got.router, got.weights, got.experts), out):
                to.append((x.float() if x.is_floating_point() else x).numpy())

        hooks = [h for x in layers for h in (x.register_forward_hook(end), x.mlp.gate.register_forward_hook(route))]
        if streams is not None:
            hooks += [x.register_forward_pre_hook(begin(i)) for i, x in enumerate([*layers, self.net.model.hyper_connection_mixer]) if i]
        logits, cache = [], DynamicCache(config=self.cfg)
        try:
            with backwards() if back else contextlib.nullcontext():
                for at in range(0, len(tokens), step or len(tokens)):
                    part = torch.tensor([tokens[at : at + (step or len(tokens))]])
                    logits.append(self.net(input_ids=part, cache=cache, use_cache=True).logits[0].float().numpy())
        finally:
            for h in hooks:
                h.remove()
        for name, x in vars(got).items():  # (a forward's layers follow each other)
            setattr(got, name, np.stack([np.concatenate(x[i :: len(layers)]) for i in range(len(layers))]))
        got.logits = np.concatenate(logits)
        return got


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--backwards", action="store_true")
    a = ap.parse_args()
    np.savez(a.out, **vars(Model(a.ckpt, a.attn).run([int(t) for t in a.ids.split(",")], a.step, back=a.backwards)))


if __name__ == "__main__":
    sys.exit(main())
