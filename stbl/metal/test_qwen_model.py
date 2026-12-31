"""Qwen4-35B-A3B on Metal, a whole model (docs/qwen4-metal.md): a small checkpoint with the layers of the release and random weights
(small_qwen.py), and Transformers' own code on the CPU as its reference (ref/run_ref_qwen4_moe.py).

  official    the reference itself: Transformers loads the checkpoint, too, and computes the same; and how far the official code's own forms
              are from each other, and it from itself when its sums run backwards
  reference   the engine's streams after every layer, the experts that it takes and its logits, against the reference: they have to be as near
              to it as it is to itself when its sums run backwards
  batches     1 to 8 positions at once, rollbacks and a new start, against one position at a time: the same bits
  settings    the same with other sizes of the expert cache and with other ways to read the experts
  prefill     the layer-wise prefill, of other lengths and in other pieces, against one position at a time, also past the 2,051 positions
              from which on the sparse attention leaves some out
  mixed       random programs of all of these, on engines with other settings: every logit has the same bits
  sessions    a state saved and loaded again, also by an engine with other settings: the same bits from there on
  run         `stblarge run` prints the answer that the engine's logits give, one position after the other
  serve       `stblarge serve`: so do its answers, greedy and sampled, in several conversations by turns, and after a restart
  suite       so do the samples of scripts/bench_suite.py, the README's speed check
  refused     what the programs say of what a Mac does not have for this model yet, and of a release that the engine does not read

  python3 stbl/metal/test_qwen_model.py [--fp8] [NAME...]    needs numpy, torch and transformers (5.27.1 was tried)
  --fp8                                                      the checkpoint has the form of the FP8 release. The reference computes the
                                                             products of its experts itself, and `official` needs accelerate, too
  STBL_SMALL_QWEN=DIR                                        a checkpoint of small_qwen.py that is there already
"""
import json
import tempfile
import types

import small_qwen
import test_model as shared
from harness import *
from test_model import Engine, size, wander

sys.path.insert(0, os.path.join(os.path.dirname(STBL), "ref"))
CKPT = os.environ.get("STBL_SMALL_QWEN", "")
VOCAB, END = 12288, 12012  # the tokens of the checkpoint, and the one that ends a text
FP8 = "--fp8" in sys.argv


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
        off = (size(a - b) / size(b))[~other] if not other.all() else np.array([np.inf])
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
        config = ref.C.Qwen4MoeConfig.from_pretrained(d)
        if FP8:
            config.text_config.quantization_config = config.quantization_config  # (the class for text alone looks for it there)
        net, info = ref.M.Qwen4MoeForCausalLM.from_pretrained(d, config=config.text_config, dtype=torch.bfloat16, output_loading_info=True)
        lost = [name for kind in ("missing", "mismatched", "unexpected") for name in info[kind + "_keys"]]
        say("Transformers finds all its tensors in the checkpoint, and no others", not lost, lost[:9] or "")
        if FP8:  # (without a CUDA GPU or an XPU it makes BF16 of the experts' matrices, and does not round their inputs to FP8)
            model = ref.Model(d)
            whole, model.net = model.run(tokens), net
            compare("  and computes nearly the same without its FP8 kernel", model.run(tokens, 0, whole.streams), whole, most=0.05)
            del model
        else:
            with torch.no_grad():
                logits = net(input_ids=torch.tensor([tokens])).logits[0].float().numpy()
            same("  and computes the logits of the reference", ref.Model(d).run(tokens).logits, logits)
        del net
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


def test_prefill():
    tokens = text(2200, 4)
    e = engine(500, ctx=2304)
    after, logits = e.step(tokens)

    def check(name, n):  # n positions from where the engine is, and 8 after them, which need all that the prefill left
        at = lib.stbl_pos(e.m) + n
        token, last = e.prefill(tokens[at - n : at])
        same(name, np.concatenate([last[None], e.step_n(tokens[at : at + 8])[1]]), logits[at - 1 : at + 8])
        say("  the greedy token", token == after[at - 1])

    for n in 16, 23, 63, 64, 255, 256, 257, 500, 2050, 2051, 2052, 2180:  # (256 positions at a time)
        lib.stbl_reset(e.m)
        check(f"a prefill of {n} positions and 8 after it", n)
    for n in range(1, 9):  # at once, past the positions that the sparse attention takes all
        lib.stbl_reset(e.m)
        e.prefill(tokens[:2040])
        got = [e.step_n(tokens[i : i + n])[1] for i in range(2040, 2040 + 8 * n, n)]
        same(f"past 2,051 positions, {n} at once", np.concatenate(got), logits[2040 : 2040 + 8 * n])
    e.close()
    e = engine(500, ctx=2304, STBL_PF_SUB="50")
    for keep in 1, 5, 8:  # the linear attention takes the last positions' records into its state when it is known how many of them stay
        lib.stbl_reset(e.m)
        e.step_n(tokens[:8]), e.step_n(tokens[8 : 8 + keep] + [5] * (8 - keep)), lib.stbl_rollback(e.m, keep)
        check(f"50 positions at a time: after 8 positions and {keep} of another 8, a prefill of 120", 120)
        check("  and one of 150 after that", 150)
        check("  and one of 20", 20)
        check("  and one of 1,800", 1800)
    e.close()


def test_mixed(programs=8, seed=6):
    g, tokens = np.random.default_rng(seed), text(700, 5)
    e = engine(ctx=len(tokens))
    logits = e.step(tokens)[1]
    e.close()
    for k in range(programs):
        slots = int(g.integers(200, 700))
        settings = {"STBL_PF_SUB": str(g.integers(8, 257)), "STBL_PREFILL_MAX": str(g.integers(30, 700)), "STBL_PF_AHEAD": str(g.choice([64, 512])),
                    **{k: str(g.integers(2)) for k in ("STBL_PREFETCH", "STBL_LOOKAHEAD", "STBL_WAVE", "STBL_EMBED_RESIDENT")}}
        e = engine(slots, ctx=len(tokens), **settings)
        calls = wander(e, tokens, logits, int(g.integers(20, 400)), g)
        lib.stbl_reset(e.m)
        calls.update(wander(e, tokens, logits, len(tokens), g))
        e.close()
        say(f"program {k}: {slots} slots, " + ", ".join(f"{a[5:]} {b}" for a, b in settings.items()), calls["other logits"] == 0,
            ", ".join(f"{b} {a}" for a, b in calls.items()))


def test_sessions():
    tokens, other = text(2170, 7), text(90, 8)
    e, f = engine(ctx=2304), engine(200, ctx=len(tokens))  # (f: the shortest --ctx for the tokens)
    logits = e.step(tokens[:240])[1]
    lib.stbl_reset(e.m)

    def on(x):
        """x goes on with 8 positions at once, a prefill of 92 and 4 single positions: the logits of all but the prefill's first 91"""
        at = lib.stbl_pos(x.m)
        return np.concatenate([x.step_n(tokens[at : at + 8])[1], x.prefill(tokens[at + 8 : at + 100])[1][None], x.step(tokens[at + 100 : at + 104])[1]])

    states = []
    for what, run in (("21 positions, one after the other", lambda at: e.step(tokens[at : at + 21])),
                      ("3 of 8 positions at once, the others taken back", lambda at: (e.step_n(tokens[at : at + 3] + [5] * 5), lib.stbl_rollback(e.m, 3))),
                      ("a prefill of 176", lambda at: e.prefill(tokens[at : at + 176])),
                      ("one up to position 2,061, past those that the sparse attention takes all", lambda at: e.prefill(tokens[at:2061]))):
        run(lib.stbl_pos(e.m))
        at = lib.stbl_pos(e.m)
        states.append((what, e.save(), on(e)))
        if at + 104 <= len(logits):
            same("a run goes on after its state was saved", states[-1][2], logits[[*range(at, at + 8), *range(at + 99, at + 104)]])
    for what, state, after in states:
        for name, x in ("the same engine", e), ("one of another --ctx and with fewer slots", f):
            lib.stbl_reset(x.m)
            x.prefill(other), x.step_n(other[:5])
            x.load(state)
            say(f"the state after {what} ({state.nbytes / 2**20:.1f} MiB), loaded by {name}: saved again, the same bytes", (x.save() == state).all())
            same("  after another sequence, the positions that follow", on(x), after)
    e.close(), f.close()
    say("closed models leave no buffer", lib.mtl_allocated() == 0, f"{lib.mtl_allocated():,} bytes")


# ---- the programs, with the tests that NemoChonk's have, and without the draft head, which Metal does not have for this model yet
CACHE = {"STBL_CACHE_MAX_GIB": "2"}  # 341 of the 1,280 experts, and 682 in FP8, so that they come from the drive, too
WAYS = (("without the draft head", CACHE),)


def test_run():
    shared.test_run(lambda: engine(ctx=1024), WAYS, range(END))


def test_serve():
    shared.test_serve(lambda: engine(ctx=1024), WAYS)


def test_suite():
    shared.test_suite(lambda: engine(ctx=1024), **CACHE)


def test_refused():
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:

        def told(*args):
            """The exit status of `stblarge` with these arguments, and what it wrote"""
            log = os.path.join(d, "log")
            open(log, "w").close()
            p = shared.program(d, *args)
            out = p.communicate()[0].decode()
            with open(log, encoding="utf-8") as f:
                return p.returncode, out + f.read()

        _, text = told("doctor", CKPT)
        for row, want in ("engine", "Picked: Metal"), ("model", "qwen4_moe at "), ("copies", "qwen4_moe reads its checkpoint as is"):
            line = next((x for x in text.splitlines() if re.match(rf"\w+ +{row}  ", x)), "")
            say(f"`stblarge doctor`: {row}", line.startswith("ok ") and want in line, line)
        status, text = told("convert", CKPT)
        say("`stblarge convert` makes no copies", status == 0 and "needs no copies" in text and not glob.glob(CKPT.rstrip("/") + ".*"), text.strip())
        status, text = told("serve", CKPT, "--port", "0", "--parallel", "2")
        say("`stblarge serve --parallel 2`", status == 1 and "the Metal engine has no sequence slots for qwen4_moe yet" in text, text.strip()[-200:])
        other = os.path.join(d, "Qwen4-35B-A3B-GPTQ")
        small_qwen.cut(CKPT, other, 2)
        with open(os.path.join(other, "config.json"), encoding="utf-8") as f:
            c = json.load(f)
        small_qwen.write(other, {"config.json": {**c, "quantization_config": {"quant_method": "gptq"}}})
        status, text = told("run", other, "-p", "a")
        say("`stblarge run` with a release in another format", status == 1 and "no variant for" in text and "'gptq'" in text and "stbl:" not in text,
            text.strip()[-300:])
        with shared.server(d, **CACHE) as (ask, _):
            status, r = ask("/v1/chat/completions", max_tokens=4, messages=[{"role": "user", "content": [
                {"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}])
            say("an image", status == 400 and "the Metal engine takes this model's text only" in json.dumps(r), r)


if __name__ == "__main__":
    for k in [k for k in os.environ if k.startswith("STBL_")]:
        del os.environ[k]
    os.environ["STBL_CALIB"] = "0"  # (else each load would write into the user's calib.json)
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        if not CKPT:
            CKPT = d
            small_qwen.make(d, fp8=FP8)
        with open(os.path.join(CKPT, "config.json"), encoding="utf-8") as f:
            assert ("quantization_config" in json.load(f)) == FP8, "a checkpoint of the other release"
        shared.CKPT = CKPT
        sys.argv = [a for a in sys.argv if a != "--fp8"]
        tests(globals())
