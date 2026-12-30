"""Qwen4-35B-A3B on Metal, a whole model (docs/qwen4-metal.md): a small checkpoint with the layers of the release and random weights
(small_qwen.py), and Transformers' own code on the CPU as its reference (ref/run_ref_qwen4_moe.py).

  official    the reference itself: Transformers loads the checkpoint, too, and computes the same; and how far the official code's own forms
              are from each other, which is how near the engine has to come to them

  python3 stbl/metal/test_qwen_model.py [NAME...]    needs numpy, torch and transformers (5.27.1 was tried)
  STBL_SMALL_QWEN=DIR                                a checkpoint of small_qwen.py that is there already
"""
import tempfile

import small_qwen
from harness import *

sys.path.insert(0, os.path.join(os.path.dirname(STBL), "ref"))
CKPT = os.environ.get("STBL_SMALL_QWEN", "")
VOCAB, END = 12288, 12012  # the tokens of the checkpoint, and the one that ends a text


def text(n, seed):
    """Tokens at random, some of which end a text: the n-gram rows of the tokens after one of these do not see what is before it"""
    g = np.random.default_rng(seed)
    t = g.integers(0, END, n)
    t[g.integers(0, n, n // 30)] = END
    return t.tolist()


def size(x):
    """The root mean square of each row"""
    return np.sqrt((x.reshape(len(x), -1).astype(np.float64) ** 2).mean(1))


def compare(name, got, want, most=0.01):
    """Layer by layer, each of which started from the same streams: how far the streams of a position are off, where both took the same experts.
    They may take others only where the last expert's score and the first one's behind it are the same number of BF16, or neighbours."""
    for il, (a, b, r) in enumerate(zip(got.streams, want.streams, want.router)):
        other = np.array([set(x) != set(y) for x, y in zip(got.experts[il], want.experts[il])])
        last, behind = -np.sort(-r, -1)[:, 7:9].T
        tie = last - behind <= np.exp2(np.floor(np.log2(np.abs(last))) - 7)
        off = (size(a - b) / size(b))[~other]
        more = f"; other experts at {other.sum()} of {len(r)} positions" if other.any() else ""
        say(f"{name}: layer {il}", off.max() <= most and not (other & ~tie).any(),
            f"at most {off.max():.2%} off, {(a == b).mean():.0%} of the values are the same{more}")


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


if __name__ == "__main__":
    for k in [k for k in os.environ if k.startswith("STBL_")]:
        del os.environ[k]
    os.environ["STBL_CALIB"] = "0"  # (else each load would write into the user's calib.json)
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        if not CKPT:
            CKPT = d
            small_qwen.make(d)
        tests(globals())
