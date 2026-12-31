"""Official reference for Qwen4-35B-A3B (Qwen/Qwen4-35B-A3B @ c93e56b, and in FP8 Qwen/Qwen4-35B-A3B-FP8 @ 96ea0a8), text only, on the CPU: the
streams after every layer, the experts that each layer takes, and the logits. Model.drafts computes the draft head's layer, too.

The arithmetic is Transformers' own (models/qwen4_moe/modeling_qwen4_moe.py as installed; written with 5.27.1): Qwen4MoeForCausalLM, built
without weights and given the checkpoint's by name ("model.X" is the checkpoint's "model.language_model.X"). They are mapped from the files,
so a forward reads the experts that it needs and no others. Some things are done here instead of there:
  - the n-gram table, one tensor to the model and 128 in the checkpoint, is read row by row;
  - the causal convolutions (causal_conv1d_fn and causal_conv1d_update), of which torch computes one in a quarter of a second on a CPU in
    BF16, however few the positions: here the same products are added in fp32, the oldest position's first, and rounded to BF16 once.
    That gives torch's bits (stbl/metal/test_qwen_model.py);
  - the products of the FP8 release's experts. The modules are Transformers' (integrations/finegrained_fp8.py), but the kernel that they call
    is for CUDA and XPU alone (kernels-community/finegrained-fp8, version 4). fp8_products does what its source says. That leaves open in which
    order the 128 products of a block are added: here their sum is exact and rounded once.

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
from transformers import FineGrainedFP8Config
from transformers.cache_utils import DynamicCache
from transformers.integrations import finegrained_fp8 as F
from transformers.modeling_layers import MtpLayerHC
from transformers.models.qwen4_moe import configuration_qwen4_moe as C
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

BF, FP8 = torch.bfloat16, torch.float8_e4m3fn
KINDS = {"BF16": (np.int16, BF), "I64": (np.int64, torch.int64), "F32": (np.float32, torch.float32), "F8_E4M3": (np.uint8, FP8)}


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


def fp8_products(x, weight, scales, offsets, tokens_per_expert=None, block_size=None):
    """matmul_grouped of the FP8 kernel: the rows of x [n][k], which are sorted by their experts and end at offsets[e] for expert e, with the
    matrix of their expert, codes weight[e] [rows][k] and a scale for each block of 128 x 128"""
    out, start = [], 0
    for e, end in enumerate(offsets.tolist()):
        if start == end:
            continue
        a = x[start:end].float().unflatten(-1, (-1, 128))
        s = a.abs().amax(-1) / 448
        a = (a / s.clamp(min=1e-12)[..., None]).to(FP8).double()
        dots = torch.einsum("abk,wbk->baw", a, weight[e].double().unflatten(-1, (-1, 128))).float()  # (a sum of such products is exact in fp64)
        y = 0
        for dot, a_s, w_s in zip(dots, s.T, scales[e].repeat_interleave(128, 0).T):  # block after block
            y = y + dot * a_s[:, None] * w_s
        out.append(y.to(x.dtype))
        start = end
    return torch.cat(out)


F._FINEGRAINED_FP8 = F.FineGrainedFP8(None, None, fp8_products)  # (what its loader would set)


class Joined(list):
    """A tensor of every expert, each from the tensors [expert][part] that the checkpoint has for it"""

    def __getitem__(self, e):
        return torch.cat(super().__getitem__(e))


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
    """The n-gram table, from its parts, and in FP8 its scale (FP8Embedding)"""

    def __init__(self, parts, scale=None):
        super().__init__()
        self.parts, self.scale, self.weight = parts, scale, torch.empty(0)  # (its caller asks where the weight is)

    def forward(self, ids):
        n = len(self.parts[0])
        rows = torch.stack([self.parts[i // n][i % n] for i in ids.flatten().tolist()]).view(*ids.shape, -1)
        return rows if self.scale is None else rows.to(self.scale.dtype) * self.scale


def mapped(path):
    """The tensors of a safetensors file, mapped"""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    for name, t in head.items():
        kind, as_ = KINDS[t["dtype"]]
        yield name, torch.from_numpy(np.memmap(path, kind, "c", 8 + n + t["data_offsets"][0], tuple(t["shape"]))).view(as_)


def official(name):
    """The checkpoint's name for a tensor or a module of Qwen4MoeForCausalLM"""
    return name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name


def drafter(name):
    """And for one of MtpLayerHC (Transformers' conversion_mapping.py)"""
    for its, theirs in (("mtp_block.", "layers.0."), ("enorm", "pre_fc_norm_embedding"), ("hnorm", "pre_fc_norm_hidden"), ("e_proj", "fc_embedding"),
                        ("h_proj", "fc_hidden"), ("hyper_", "hyper_")):
        if name.startswith(its):
            return "mtp." + theirs + name[len(its) :]
    return name


class Model:
    def __init__(self, ckpt, attn="sdpa"):
        with open(os.path.join(ckpt, "model.safetensors.index.json"), encoding="utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        have = dict(itertools.chain.from_iterable(mapped(os.path.join(ckpt, s)) for s in shards))
        whole = C.Qwen4MoeConfig.from_pretrained(ckpt)
        self.cfg = whole.text_config
        self.cfg._attn_implementation = attn
        fp8 = getattr(whole, "quantization_config", None)
        self.net = self.built(lambda: M.Qwen4MoeForCausalLM(self.cfg), official, have, fp8)
        self.net.model.rotary_emb = M.Qwen4MoeTextRotaryEmbedding(self.cfg)
        self.mtp = self.built(lambda: MtpLayerHC(self.cfg.get_mtp_config(), M.Qwen4MoeTextDecoderLayer, M.Qwen4MoeTextRMSNorm,
                                                 M.Qwen4MoeTextGatedResidual, 0), drafter, have, fp8)

    def built(self, make, theirs, have, fp8):
        """The module that make() makes, with the tensors that the checkpoint has for it by the names that theirs() gives"""
        torch.set_default_dtype(BF)
        with torch.device("meta"):
            net = make().eval()
        torch.set_default_dtype(torch.float32)
        if fp8:
            skip = [name for name, _ in net.named_modules() if theirs(name) in fp8["modules_to_not_convert"]]
            F.replace_with_fp8_linear(net, skip, FineGrainedFP8Config(**fp8), pre_quantized=True)
        for name, mod in list(net.named_modules()):
            at = theirs(name) + "."
            if isinstance(mod, M.Qwen4MoeTextNGramEmbedding):
                table = at + "ngram_embedding."
                parts = [have[table + f"shard_{i}.weight"] for i in range(self.cfg.split_ngram_parts)]
                mod.ngram_embedding = Rows(parts, have[table + "weight_scale"] if fp8 else None)
            if isinstance(mod, F.FP8Experts):
                mod.config._experts_implementation = "grouped_mm"
                for to, names in ("gate_up_proj", ("gate_proj", "up_proj")), ("down_proj", ("down_proj",)):
                    for ending, kind in ("", "weight"), ("_scale_inv", "weight_scale_inv"):
                        delattr(mod, to + ending)
                        setattr(mod, to + ending, Joined([have[f"{at}{e}.{x}.{kind}"] for x in names] for e in range(mod.num_experts)))
        net.load_state_dict({k: have[theirs(k)] for k in net.state_dict()}, assign=True)
        return net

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

    @torch.no_grad()
    def drafts(self, tokens, streams, each=False, back=False):
        """The draft head's layer for the positions from the first one on: streams [positions][8192], those after the last layer for a position of
        the text and those that the layer gave for the position before it for a draft, and the token that follows each. Its streams, what the
        output head gets [positions][2048], and the router's logits. each: a norm for each of the streams that go in, as Transformers has it. The
        engine has one for them all (STBL_QW_MTP_HNORM in mtp.cu). The positions are the engine's: Transformers' are larger by one."""
        got, at = types.SimpleNamespace(), torch.arange(len(tokens))[None]
        self.mtp.hnorm.group_size = self.cfg.hidden_size if each else None
        hooks = (self.mtp.mtp_block.register_forward_hook(lambda _, args, out: setattr(got, "streams", out[0].float().numpy())),
                 self.mtp.mtp_block.mlp.gate.register_forward_hook(lambda _, args, out: setattr(got, "router", out[0].float().numpy())))
        x, embeds = torch.from_numpy(streams)[None].to(BF), self.net.model.embed_tokens(torch.tensor([tokens]))
        mask = M.create_compression_mask(config=self.mtp.config, inputs_embeds=embeds, attention_mask=None)
        try:
            with backwards() if back else contextlib.nullcontext():
                got.out = self.mtp(embeds, x, self.net.model.rotary_emb(embeds, at), mask, at, None)[0].float().numpy()
        finally:
            for h in hooks:
                h.remove()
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
