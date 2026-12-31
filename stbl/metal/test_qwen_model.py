"""Qwen4-35B-A3B on Metal, a whole model (docs/qwen4-metal.md): a small checkpoint with the layers of the release and random weights
(small_qwen.py), and Transformers' own code on the CPU as its reference (ref/run_ref_qwen4_moe.py).

  official    the reference itself: Transformers loads the checkpoint, too, and computes the same; and how far the official code's own forms
              are from each other, and it from itself when its sums run backwards
  reference   the engine's streams after every layer, the experts that it takes and its logits, against the reference: they have to be as near
              to it as it is to itself when its sums run backwards
  batches     1 to 8 positions at once, rollbacks and a new start, against one position at a time: the same bits
  settings    the same with other sizes of the expert cache and with other ways to read the experts

  python3 stbl/metal/test_qwen_model.py [NAME...]    needs numpy, torch and transformers (5.27.1 was tried)
  STBL_SMALL_QWEN=DIR                                a checkpoint of small_qwen.py that is there already
"""
import tempfile
import types

import small_qwen
from harness import *
from test_model import Engine, size

sys.path.insert(0, os.path.join(os.path.dirname(STBL), "ref"))
CKPT = os.environ.get("STBL_SMALL_QWEN", "")
VOCAB, END = 12288, 12012  # the tokens of the checkpoint, and the one that ends a text


def text(n, seed):
    """Tokens at random, some of which end a text: the n-gram rows of the tokens after one of these do not see what is before it"""
    g = np.random.default_rng(seed)
    t = g.integers(0, END, n)
    t[g.integers(0, n, n // 30)] = END
    return t.tolist()


def engine(slots=300, path=None, ctx=256, **settings):
    """The engine for text alone. What the recipe chooses by the memory that is free is given, so that every run does the same (None: it chooses)."""
    settings = {"STBL_DSPARK": "0", "STBL_PREFETCH": "0", "STBL_LOOKAHEAD": "0", "STBL_WAVE": "0", "STBL_EMBED_RESIDENT": "1", **settings}
    return Engine(ctx, slots, path or CKPT, **{k: v for k, v in settings.items() if v is not None})


def compare(name, got, want, own=None, most=0.01):
    """Layer by layer, each of which started from the same streams: how far the streams of a position are off, where both took the same experts.
    They may take others only where the last expert's score and the first one's behind it are at most two steps of BF16 apart. own: what this
    gave for the official code against itself, and then the measure: a quarter more on average, and half as much again at the worst position."""
    seen = []
    for il, (a, b, r) in enumerate(zip(got.streams, want.streams, want.router)):
        other = np.array([set(x) != set(y) for x, y in zip(got.experts[il], want.experts[il])])
        last, behind = -np.sort(-r, -1)[:, 7:9].T
        close = last - behind <= 2 * np.exp2(np.floor(np.log2(np.abs(last))) - 7)
        off = (size(a - b) / size(b))[~other]
        mean, worst = (1.25 * own[il][0], 1.5 * own[il][1]) if own else (most, most)
        more = f"; other experts at {other.sum()} of {len(r)} positions" if other.any() else ""
        say(f"{name}: layer {il}", off.mean() <= mean and off.max() <= worst and not (other & ~close).any(),
            f"{off.mean():.2%} off on average, at most {off.max():.2%}, {(a == b).mean():.0%} of the values are the same{more}")
        seen.append((off.mean(), off.max()))
    return seen


def cancelling(dilation):
    """Inputs [1][8192][12] of a causal convolution and its taps [8192][4]. At the last position two of the four products cancel each other, so
    that what is left of the sum shows in which order they were added."""
    import torch

    x, w, c = values(8192, 12, lo=-12, hi=12), values(8192, 4, lo=-12, hi=12), np.arange(8192)
    a, b = rng.permuted(np.tile(np.arange(4), (8192, 1)), axis=1)[:, :2].T
    x[c, 11 - (3 - b) * dilation], w[c, b] = x[c, 11 - (3 - a) * dilation], -w[c, a]
    return torch.from_numpy(x[None]).to(torch.bfloat16), torch.from_numpy(w).to(torch.bfloat16)


def test_official():
    import run_ref_qwen4_moe as ref
    import torch
    import transformers

    transformers.logging.set_verbosity_error(), transformers.logging.disable_progress_bar()
    tokens = text(200, 1)
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:  # (four layers, for it holds them all in memory: a kind of each)
        small_qwen.cut(CKPT, d, 4)
        net, info = ref.M.Qwen4MoeForCausalLM.from_pretrained(d, dtype=torch.bfloat16, output_loading_info=True)
        lost = [*info["missing_keys"], *info["mismatched_keys"]]
        say("Transformers finds all its tensors in the checkpoint", not lost, lost or "")
        with torch.no_grad():
            logits = net(input_ids=torch.tensor([tokens])).logits[0].float().numpy()
        del net
        same("  and computes the logits of the reference", ref.Model(d).run(tokens).logits, logits)
    x, w = cancelling(3)
    say("the n-gram rows' convolution has torch's bits", torch.equal(ref.OFFICIAL[0](x, w, None, dilation=3), ref.conv(x, w, None, dilation=3)))
    x, w = cancelling(1)
    say("and so has the linear attention's", torch.equal(ref.OFFICIAL[0](x, w, None, "silu"), ref.conv(x, w, None, "silu")))
    a, b = x[..., 8:11].clone(), x[..., 8:11].clone()
    one = ref.OFFICIAL[1](x[..., 11:], a, w, None, "silu"), ref.conv_step(x[..., 11:], b, w, None, "silu")
    say("  and that of one position after three others", torch.equal(*one) and torch.equal(a, b))
    model = ref.Model(CKPT)
    whole = model.run(tokens)
    again = model.run(tokens, 0, whole.streams)
    say("from its own streams each layer computes the same", all(np.array_equal(getattr(again, k), v) for k, v in vars(whole).items()))
    steps = model.run(tokens, 1, whole.streams)
    compare("one position at a time", steps, whole)
    same("  and from the same last streams the same logits", steps.logits, whole.logits)
    compare("the attention's other form", ref.Model(CKPT, "eager").run(tokens, 0, whole.streams), whole)
    compare("its sums backwards", model.run(tokens, 0, whole.streams, back=True), whole, most=0.015)


def test_reference():
    import run_ref_qwen4_moe as ref

    tokens = text(200, 1)
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        e = engine(STBL_DUMP=d + "/streams", STBL_DUMP_ROUTES=d + "/experts")
        after, logits = e.step(tokens)
        e.close()
        got = types.SimpleNamespace(**{k: np.fromfile(f"{d}/{k}", t).reshape(len(tokens), 5, -1).transpose(1, 0, 2)
                                       for k, t in (("streams", "<f4"), ("experts", "<i4"))})
    say("the greedy token is the one of the largest logit", after == logits.argmax(1).tolist())
    same("the logits are rounded to BF16", logits, bf16r(logits))
    e = engine()
    same("without the dumps the same logits", e.step(tokens)[1], logits)
    e.close()
    model = ref.Model(CKPT)
    whole = model.run(tokens, 0, got.streams)
    own = compare("the reference and itself, its sums backwards", model.run(tokens, 0, got.streams, back=True), whole, most=0.015)
    for how, want in ("one position at a time", model.run(tokens, 1, got.streams)), ("all positions at once", whole):
        compare(f"the engine and the reference, {how}", got, want, own)
        off = size(logits - want.logits) / size(want.logits)
        say("  the logits", off.max() <= 0.005, f"at most {off.max():.2%} off, {(logits == want.logits).mean():.0%} of the values are the same, and the "
            f"best token at {(logits.argmax(1) == want.logits.argmax(1)).sum()} of {len(tokens)} positions")


def test_batches():
    tokens = text(120, 2)
    e = engine()
    after, logits = e.step(tokens)
    lib.stbl_reset(e.m)
    say("a new start, without logits: the same tokens", [lib.stbl_step(e.m, t, None) for t in tokens] == after)
    for n in range(1, 9):
        lib.stbl_reset(e.m)
        parts = [e.step_n(tokens[i : i + n]) for i in range(0, len(tokens), n)]
        same(f"{n} positions at once", np.concatenate([p[1] for p in parts]), logits)
        say("  the greedy tokens", sum([p[0] for p in parts], []) == after)
        lib.stbl_reset(e.m)
        say("  and without logits", sum([e.step_n(tokens[i : i + n], False)[0] for i in range(0, len(tokens), n)], []) == after)
    for keep in range(1, 8):
        lib.stbl_reset(e.m)
        e.step_n(tokens[:8]), e.step_n(tokens[8:16])
        got = e.step_n(tokens[16 : 16 + keep] + [END, *range(5, 12)][: 8 - keep])[1]  # (what is taken back ends a text)
        same(f"{keep} positions and {8 - keep} others at once", got[:keep], logits[16 : 16 + keep])
        lib.stbl_rollback(e.m, keep)
        same("  the others taken back, the positions after them", e.step(tokens[lib.stbl_pos(e.m) :])[1], logits[16 + keep :])
    e.close()


def test_settings():
    tokens = text(64, 3)
    e = engine()
    want = e.step(tokens)[1]
    e.close()
    e = engine(STBL_HEAD_SCREEN="1")  # (where logits are not asked for; the draft head turns it on)
    for n in 1, 8:
        lib.stbl_reset(e.m)
        got = sum([e.step_n(tokens[i : i + n], False)[0] for i in range(0, len(tokens), n)], [])
        say(f"the output head's screen, {n} at once: the first of the largest logits", got == want.argmax(1).tolist())
    e.close()
    ahead = "STBL_PREFETCH", "STBL_LOOKAHEAD", "STBL_WAVE"
    for name, slots, settings in (("the smallest cache", 65, {}), ("experts read ahead, the smallest cache for it", 129, dict.fromkeys(ahead, "1")),
                                  ("the embedding's rows from the drive", 300, {"STBL_EMBED_RESIDENT": "0"}),
                                  ("what the recipe chooses", 700, dict.fromkeys([*ahead, "STBL_EMBED_RESIDENT"]))):
        e = engine(slots, **settings)
        for n in 1, 5, 8:
            lib.stbl_reset(e.m)
            same(f"{name}: {n} at once", np.concatenate([e.step_n(tokens[i : i + n])[1] for i in range(0, len(tokens), n)]), want)
        e.close()
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        small_qwen.cut(CKPT, d, 2)
        got = []
        for slots in 200, 700:  # (experts from the drive, and a cache that holds all 512)
            e = engine(slots, d)
            got.append(np.concatenate([e.step(tokens)[1]] + [e.step_n(tokens[:8])[1]]))
            e.close()
        same("two layers, whose experts all fit into the cache", got[1], got[0])


if __name__ == "__main__":
    for k in [k for k in os.environ if k.startswith("STBL_")]:
        del os.environ[k]
    os.environ["STBL_CALIB"] = "0"  # (else each load would write into the user's calib.json)
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        if not CKPT:
            CKPT = d
            small_qwen.make(d)
        tests(globals())
