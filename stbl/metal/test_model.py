"""NemoChonk on Metal (docs/metal.md, steps 3.3, 3.4 and 4.1 to 4.3): the engine loads a small checkpoint with the model's layers and
random weights (small_model.py), and prefills and decodes text and images with it.

  reference   the streams after every block, and the logits, against the reference in PyTorch (ref/run_ref_nemochonk.py) on the CPU
  batches     1 to 8 positions at once, rollbacks and a new start, against one position at a time: the same bits
  prefill     the layer-wise prefill, of other lengths, in other passes and pieces, against the same
  ahead       the same when it reads experts for the next layer, and which ones it reads (step 5.4)
  long        an attention with the release's 2,048 keys, for few of them and past the position from which on it chooses them, with and
              without the GPU's matrix functions (step 5.2)
  switches    `prefill` without the GPU's matrix functions, as on a GPU that rounds these in another way, and with both kernels for the
              experts and the engine's own comparison (STBL_ML5_PF_XTC, step 5.3)
  mixed       random programs of all of these, on engines with other settings: every logit has the same bits (step E3a)
  drafter     the draft head's layer against the reference's
  drafts      text with the draft head, by its settings: the same tokens and logits as without
  draft_states  the draft head's state is the same after steps, passes, prefills and a load, with and without images
  prior       what a pass costs by the draft rule before one is timed, with more and with fewer of the experts in the cache (step 5.5)
  tower       each stage of the vision tower against the official model's formulas in PyTorch, for images of three sizes
  images      a text with images that give the embeddings of other tokens has the logits of the text with those, whatever way it is fed
  sessions    a state saved and loaded again, also by an engine with other settings: the same bits from there on; a warmed expert cache
  sampling    serve.py's Sampler picks the same tokens from the GPU's candidates as from the logits
  run         `stblarge run` prints the answer that the engine's logits give, one position after the other
  serve       `stblarge serve`: so do its answers, greedy and sampled, in several conversations by turns, and after a restart
  pictures    the same for `serve` and `run` with images
  suite       so do the samples of scripts/bench_suite.py, the README's speed check, and it writes down their speed and the GPU's
  memory      other sizes of the expert cache and of --ctx: the same bits, and the buffers within the limit
  calibration what the first load measures of the drive and the GPU, how the next ones use it, and what `stblarge doctor` says of it

  python3 stbl/metal/test_model.py [NAME...]    needs numpy, torch and safetensors; pictures also pillow and opencv-python-headless
  STBL_SMALL_MODEL=DIR                          a checkpoint of small_model.py that is there already
"""
import base64
import collections
import contextlib
import fcntl
import functools
import http.client
import importlib.util
import io
import itertools
import json
import signal
import socket
import subprocess
import tempfile
import threading
import time

import small_model
from harness import *

CKPT = os.environ.get("STBL_SMALL_MODEL", "")
TOKENS = [int(t) for t in np.random.default_rng(3).integers(0, 1024, 48)]


class Engine:
    """The model, opened with settings (STBL_*) of its own"""

    def __init__(self, ctx=256, slots=65, path=None, **settings):
        os.environ.update(settings)
        err = ctypes.create_string_buffer(4096)
        self.m = lib.stbl_open((path or CKPT).encode(), ctx, slots, err, len(err))
        for k in settings:
            del os.environ[k]
        if not self.m:
            raise RuntimeError(err.value.decode())
        self.vocab = lib.stbl_vocab(self.m)

    def _did(self, r):
        if r < 0:
            raise RuntimeError(lib.stbl_error(self.m).decode())
        return r

    def step(self, tokens):
        """One position after the other: the greedy tokens after them and the logits [positions][vocab]"""
        logits = np.empty((len(tokens), self.vocab), np.float32)
        return [self._did(lib.stbl_step(self.m, t, logits[i].ctypes.data)) for i, t in enumerate(tokens)], logits

    def step_n(self, tokens, ask=True):
        """The same with all the positions in one pass; the tokens alone if the logits are not asked for"""
        logits, after = np.empty((len(tokens), self.vocab), np.float32) if ask else None, np.empty(len(tokens), np.int32)
        self._did(lib.stbl_step_n(self.m, (ctypes.c_int * len(tokens))(*tokens), len(tokens), logits.ctypes.data if ask else None, after.ctypes.data))
        return after.tolist(), logits

    def prefill(self, tokens):
        """The same through the layer-wise prefill, which from 16 positions on (STBL_PF_MIN) takes them all through a layer before the next one:
        the greedy token after the last position and its logits"""
        logits = np.empty(self.vocab, np.float32)
        return self._did(lib.stbl_prefill(self.m, (ctypes.c_int * len(tokens))(*tokens), len(tokens), logits.ctypes.data)), logits

    def draft(self, token, prices=None):
        """The draft head's tokens after `token`, which follows the last position; with prices (a, s) only as many as are worth it when a
        pass of n positions takes a + s n seconds"""
        ids, sure = np.empty(8, np.int32), np.empty(8, np.float32)
        if prices is None:
            n = lib.stbl_draft(self.m, token, ids.ctypes.data, sure.ctypes.data)
        else:
            n = lib.stbl_draft_auto(self.m, token, ids.ctypes.data, sure.ctypes.data, *prices, 0.0)
        return ids[: self._did(n)].tolist()

    def save(self):
        """The state of the sequence so far, as stbl_state_load takes it"""
        state = np.empty(lib.stbl_state_size(self.m), np.uint8)
        self._did(lib.stbl_state_save(self.m, state.ctypes.data, state.nbytes))
        return state

    def load(self, state):
        self._did(lib.stbl_state_load(self.m, state.ctypes.data, state.nbytes))

    def close(self):
        lib.stbl_close(self.m)


def ref_model():
    """ref/run_ref_nemochonk.py, and its model of the checkpoint on the CPU"""
    spec = importlib.util.spec_from_file_location("ref", os.path.join(os.path.dirname(STBL), "ref", "run_ref_nemochonk.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    ref.DEV = "cpu"
    return ref, ref.Model(CKPT)


@contextlib.contextmanager
def watched_topk(tell):
    """While the reference chooses, of the experts (scores [positions][experts]) and of an attention's positions (scores [positions up to
    its own]): tell(scores, how clear the choice was). That is the distance between the last one that it takes and the first one that it
    leaves, over the best score."""
    import torch

    topk = torch.topk

    def watched(x, k, **kw):
        if x.shape[-1] > k:
            v = torch.sort(x.float(), dim=-1, descending=True).values.numpy()
            tell(x, (v[..., k - 1] - v[..., k]) / np.abs(v[..., 0]))
        return topk(x, k, **kw)

    torch.topk = watched
    try:
        yield
    finally:
        torch.topk = topk


def reference(streams):
    """The reference's streams after each block [blocks][positions][3][dim], made from the engine's before it, and its logits. What one
    block's roundings change is not carried to the next one so, where it would grow. And for each block and position how clear the
    reference's choices were."""
    import torch

    ref, model = ref_model()
    model.keep_h = True  # for the logits of every position
    out, clear = [], np.ones((len(model.blocks), len(TOKENS)))
    last = iter([w for _, _, ffn, _ in model.blocks for w in ([True] if ffn is None else [False, True])])  # does a write end its block?
    write = ref.wr_write

    def forced_write(S, *a):
        S = write(S, *a)
        if next(last):
            out.append(S.float().numpy().transpose(1, 0, 2))
            S = torch.from_numpy(streams[len(out) - 1].transpose(1, 0, 2).copy()).to(torch.bfloat16)
        return S

    def tell(x, gap):
        of = clear[len(out)] if x.dim() == 2 else clear[len(out), len(x) - 1 : len(x)]
        of[...] = np.minimum(of, gap)

    ref.wr_write = forced_write
    with watched_topk(tell):
        model.forward(TOKENS)
    kinds = [{"M": "GDP", "*": "attention"}[mixer] + {None: "", "-": ", dense", "E": ", MoE"}[ffn] for mixer, _, ffn, _ in model.blocks]
    return kinds, np.stack(out), ref.head_logits(model.h, model.ck.get("output.weight")).numpy(), clear


def size(x):
    """The root mean square of each row"""
    return np.sqrt((x.reshape(len(x), -1).astype(np.float64) ** 2).mean(1))


def test_reference():
    path = os.path.join(tempfile.mkdtemp(prefix="stbl-test-"), "streams")
    e = Engine(STBL_ML5_DUMP=path)
    after, logits = e.step(TOKENS)
    e.close()
    say("the greedy token is the one of the largest logit", after == logits.argmax(1).tolist())
    e = Engine()
    same("without STBL_ML5_DUMP the same logits", e.step(TOKENS)[1], logits)
    e.close()
    # each block of each position: its number and the position's, and the three streams
    dump = np.fromfile(path, np.dtype([("block", "<i4"), ("position", "<i4"), ("streams", "<f4", (3, 3072))]))
    os.remove(path)
    os.rmdir(os.path.dirname(path))
    streams = dump["streams"].reshape(len(TOKENS), -1, 3, 3072).transpose(1, 0, 2, 3)
    say("the dump has every block of every position", (dump["block"] == np.tile(np.arange(len(streams)), len(TOKENS))).all() and
        (dump["position"] == np.repeat(np.arange(len(TOKENS)), len(streams))).all())
    kinds, want, wanted_logits, clear = reference(streams)
    # The two add in other orders. So a few values of a block come out as the next number of BF16 or E4M3, and with them, a little, all that is
    # made of them; most where the largest value of a scale's block is one of them. The reference is as far from itself, and at the same
    # positions, when its sums run backwards: up to 2.2% of a stream's size. Where a choice is a tie, the two may choose differently.
    for b, kind in enumerate(kinds):
        off, tie = size(streams[b] - want[b]) / size(want[b]), clear[b] < 1e-5
        say(f"block {b} ({kind}) against the reference", off[~tie].max() < 0.03 and tie.sum() <= 3,
            f"{(streams[b] == want[b]).mean():.0%} of the values are the same; the streams of a position are at most {off[~tie].max():.1%} off"
            + (f" ({tie.sum()} positions with a tie left out)" if tie.any() else ""))
    near("the logits against the reference", logits, wanted_logits, 2e-3)
    say("  and the largest one's token", (logits.argmax(1) == wanted_logits.argmax(1)).all())


def test_batches():
    e = Engine()
    after, logits = e.step(TOKENS)
    lib.stbl_reset(e.m)
    say("a new start, without logits: the same tokens", [lib.stbl_step(e.m, t, None) for t in TOKENS] == after)
    for n in range(1, 9):
        lib.stbl_reset(e.m)
        parts = [e.step_n(TOKENS[i : i + n]) for i in range(0, len(TOKENS), n)]
        same(f"{n} positions at once", np.concatenate([p[1] for p in parts]), logits)
        say("  the greedy tokens", sum([p[0] for p in parts], []) == after)
    for keep in 1, 4, 7:
        lib.stbl_reset(e.m)
        e.step_n(TOKENS[:8]), e.step_n(TOKENS[8:16])
        got = e.step_n(TOKENS[16 : 16 + keep] + [5] * (8 - keep))[1]
        same(f"{keep} positions and {8 - keep} others at once", got[:keep], logits[16 : 16 + keep])
        lib.stbl_rollback(e.m, keep)
        same("  the others taken back, the positions after them", e.step(TOKENS[lib.stbl_pos(e.m) :])[1], logits[16 + keep :])
    e.close()


def test_prefill():
    tokens = [int(t) for t in np.random.default_rng(4).integers(0, 1024, 508)]
    e = Engine(512, 450)
    after, logits = e.step(tokens)

    def check(name, n):  # n positions from where the engine is, and 8 after them, which need all that the prefill left
        at = lib.stbl_pos(e.m) + n
        token, last = e.prefill(tokens[at - n : at])
        same(name, np.concatenate([last[None], e.step_n(tokens[at : at + 8])[1]]), logits[at - 1 : at + 8])
        say("  the greedy token", token == after[at - 1])

    for n in 16, 23, 63, 64, 255, 256, 257, 500:  # (256 positions at a time, and the experts' work in groups of 2,048 positions and ranks)
        lib.stbl_reset(e.m)
        check(f"a prefill of {n} positions and 8 after it", n)
    e.close()
    e = Engine(512, 400, STBL_PF_SUB="50")
    for keep in 1, 5, 8:  # the Gated DeltaProduct takes the last positions' records into its state when it is known how many of them stay
        lib.stbl_reset(e.m)
        e.step_n(tokens[:8]), e.step_n(tokens[8 : 8 + keep] + [5] * (8 - keep)), lib.stbl_rollback(e.m, keep)
        check(f"50 positions at a time: after 8 positions and {keep} of another 8, a prefill of 120", 120)
        check("  and one of 150 after that", 150)
        check("  and one of 20", 20)
    e.close()
    for text, slots, settings in (("100 positions a pass", 400, {"STBL_PREFILL_MAX": "100"}),
                                  ("a cache of 65 experts, which leaves room for passes of fewer positions", 65, {})):
        e = Engine(512, slots, **settings)
        check(f"{text}: a prefill of 500 positions and 8 after it", 500)
        e.close()
    for slots in 65, 80, 90, 130:  # (test_ahead has more of it)
        e = Engine(512, slots, STBL_PF_AHEAD="64")
        for n in 500, 200, 20:
            lib.stbl_reset(e.m)
            check(f"reads ahead with a cache of {slots} experts: a prefill of {n} positions and 8 after it", n)
        e.close()
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        for n, how, passes in (15, "in passes of at most 8", 2), (16, "layer by layer", 0):  # (every pass leaves an F in the trace)
            trace = os.path.join(d, str(n))
            e = Engine(256, 96, STBL_TRACE=trace)
            e.prefill(tokens[:n])
            e.close()
            with open(trace) as f:
                did = [line.split()[1] for line in f]
            say(f"{n} positions are taken {how}", did.count("F") == passes and len(did) > 90, f"{did.count('F')} passes")


def test_long():
    """The checkpoint once more, but its attention has the release's 2,048 keys (dsa.topk)"""
    tokens = [int(t) for t in np.random.default_rng(5).integers(0, 1024, 2100)]
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        for name in os.listdir(CKPT):
            if name != "params.json":
                os.symlink(os.path.join(os.path.abspath(CKPT), name), os.path.join(d, name))
        with open(os.path.join(CKPT, "params.json"), encoding="utf-8") as f:
            p = json.load(f)
        p["dsa"]["topk"] = p["mtp"]["dsa"]["topk"] = 2048
        with open(os.path.join(d, "params.json"), "w", encoding="utf-8") as f:
            json.dump(p, f)
        for sub, whole in ("256", 2052), ("100", 2060):  # (one of the prefill's pieces has positions on both sides of the limit)
            e = Engine(2112, 450, d, STBL_PF_SUB=sub)
            lib.mtl_matrices_off(1)
            few = e.step(tokens[:200])[1]
            lib.stbl_reset(e.m)
            e.prefill(tokens[:2040])
            state = e.save()
            many = e.step(tokens[2040:2072])[1]
            lib.mtl_matrices_off(0)
            for n in 1, 3, 8:  # (from 64 keys on for 8 positions, and from 175 on for one, the attention takes the matrix functions)
                lib.stbl_reset(e.m)
                parts = [e.step_n(tokens[i : min(i + n, 200)]) for i in range(0, 200, n)]
                same(f"the first 200 positions, {n} at once", np.concatenate([p[1] for p in parts]), few)
            for n in 1, 3, 5, 8:
                lib.stbl_reset(e.m)
                e.load(state)
                parts = [e.step_n(tokens[i : min(i + n, 2072)]) for i in range(2040, 2072, n)]
                same(f"past 2,048 positions, {n} at once", np.concatenate([p[1] for p in parts]), many)
            lib.stbl_reset(e.m)
            last = e.prefill(tokens[:whole])[1]
            same(f"a prefill of {whole}, {sub} positions at a time, and 8 after it", np.concatenate([last[None], e.step_n(tokens[whole : whole + 8])[1]]),
                 many[whole - 2041 : whole - 2032])
            e.close()


def test_ahead():
    """From 512 positions on (STBL_PF_AHEAD) a prefill reads the experts that the next layer will likely need while the GPU computes a layer.
    With many experts and few positions some of these turn out to be of no use."""
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        small_model.make(d, "MEMEMEME", experts=128, data=32)
        tokens, trace = [int(t) for t in np.random.default_rng(4).integers(0, 1024, 108)], os.path.join(d, "trace")
        settings = {"STBL_TRACE": trace, "STBL_PREFETCH": "0", "STBL_PF_AHEAD": "16", "STBL_PF_MIN": "16"}

        def events(kinds):
            """What the engine did, in its order: [(kind, layer, expert)]"""
            with open(trace) as f:
                return [(k, int(layer), int(x)) for _, k, layer, x in map(str.split, f) if k in kinds]

        e = Engine(256, 512, d, **settings)
        logits = e.step(tokens)[1]
        e.close()
        took, at = [], 0
        for k, layer, x in events("FHM"):  # position x begins; an expert that it takes was in the cache, or was not
            if k == "F":
                at = x
            else:
                took.append((at, layer, x))
        for slots in 300, 400, 460:  # the pool has no room to read ahead, room for 43 experts, and for 88
            for n in 16, 40, 100:
                e = Engine(256, slots, d, **settings)
                last = e.prefill(tokens[:n])[1]
                same(f"a cache of {slots} experts: a prefill of {n} positions and 8 after it", np.concatenate([last[None], e.step_n(tokens[n : n + 8])[1]]),
                     logits[n - 1 : n + 8])
                lib.stbl_reset(e.m)
                same("  a new start", e.step(tokens)[1], logits)
                keys, routed = np.empty(512, np.uint64), len({t[1:] for t in took})
                held = lib.stbl_cache_keys(e.m, keys.ctypes.data, len(keys))
                say("  after which every slot of the cache is in use", held == min(slots, routed), f"{held} of {slots}, for {routed} experts")
                e.close()
                if slots == 300:
                    continue
                did = list(itertools.takewhile(lambda v: v[0] != "F", events("DYF")))  # by the prefill: D when a read begins, Y when it has ended
                first, end = [{v[:2]: i for i, v in order} for order in (reversed(list(enumerate(did))), enumerate(did))]
                say("  a layer's reads begin before the last one of the layer before it has ended", all(first["D", i + 1] < end["Y", i] for i in range(3)))
                if slots == 400:  # (43 are fewer than any layer needs, so each has others to read once its routing is known)
                    of_use = {t[1:] for t in took if t[0] < n}
                    say("  and none that is of no use begins once that is known", all(did[end["D", i]][1:] in of_use for i in range(4)))


def test_switches():
    for xtc, how in ("0", "without the GPU's matrix functions"), ("2", "with the experts' products made in both ways"):
        run = f"import test_model\ntest_model.lib.mtl_matrices_off({int(xtc == '0')})\ntest_model.tests(vars(test_model))"
        p = subprocess.run([sys.executable, "-c", run, "prefill"], cwd=os.path.join(STBL, "metal"),
                           env={**os.environ, "STBL_SMALL_MODEL": CKPT, "STBL_ML5_PF_XTC": xtc}, capture_output=True, text=True)
        bad = [line for line in p.stdout.splitlines() if not line.startswith("ok  ")][:-1]
        say(f"the prefill's tests {how}", p.returncode == 0 and not bad, "\n".join(bad) or f"exit status {p.returncode}")
        found = [tuple(map(int, line)) for line in re.findall(r"differing outputs: w1 (\d+) of (\d+), w2 (\d+) of (\d+)", p.stderr)]
        if xtc == "2":
            n = [sum(line) for line in zip(*found)]
            say("  the engine's comparison finds no difference", len(found) > 100 and n[0] == n[2] == 0, f"{len(found)} batches, {n} values")
        else:
            say("  no batch is compared", not found)


def wander(e, tokens, logits, stop, g):
    """Goes on to position `stop` by steps, passes and prefills, as g draws them: how many there were of each, and how many positions got
    other logits than these"""
    calls = collections.Counter({"other logits": 0, "steps": 0, "at once": 0, "taken back": 0, "prefills": 0})
    while (at := lib.stbl_pos(e.m)) < stop:
        left, kind = len(tokens) - at, g.integers(4)
        if kind == 0:  # one position after the other
            n = min(left, int(g.integers(1, 6)))
            got, calls["steps"] = e.step(tokens[at : at + n])[1], calls["steps"] + n
        elif kind == 1 and left >= 16:
            n = min(left, int(2 ** g.uniform(4, 8.25)))
            got, calls["prefills"] = e.prefill(tokens[at : at + n])[1][None], calls["prefills"] + 1
        else:  # several at once, as a draft is verified: the last ones may be others, which are taken back
            n = min(left, int(g.integers(1, 9)))
            more = int(g.integers(0, 9 - n)) if at + 8 <= len(tokens) else 0
            got = e.step_n(tokens[at : at + n] + [int(t) for t in g.integers(0, 1024, more)])[1][:n]
            calls["at once"] += 1
            if more:
                lib.stbl_rollback(e.m, n)
                calls["taken back"] += 1
        calls["other logits"] += int((got.view(np.uint32) != logits[at + n - len(got) : at + n].view(np.uint32)).any(1).sum())
    return calls


def test_mixed(programs=12, seed=6):
    g = np.random.default_rng(seed)
    tokens = [int(t) for t in g.integers(0, 1024, 600)]
    e = Engine(len(tokens))
    logits = e.step(tokens)[1]
    e.close()
    for k in range(programs):
        slots = int(g.integers(65, 450))
        settings = {"STBL_PF_SUB": str(g.integers(8, 257)), "STBL_PREFILL_MAX": str(g.integers(30, 600)), "STBL_PF_AHEAD": str(g.choice([64, 512]))}
        e = Engine(len(tokens), slots, **settings)
        calls, starts = collections.Counter(), int(g.integers(1, 3))
        for start in range(starts):
            lib.stbl_reset(e.m)
            calls.update(wander(e, tokens, logits, len(tokens) if start == starts - 1 else int(g.integers(20, 400)), g))
        e.close()
        say(f"program {k}: {slots} slots, " + ", ".join(f"{a[5:]} {b}" for a, b in settings.items()), calls["other logits"] == 0,
            ", ".join(f"{b} {a}" for a, b in calls.items()))


def pictured(text, places):
    """A text with images, each given by its first position, its rows and their length. A row is positions that take their embeddings from
    the image, then a token. What the images give here are the embeddings of the text's own tokens, so that all must come out as for the text.
    The text with the rows' last tokens, the tokens as the engine gets them with images, and what gives an engine the images."""
    import torch

    table = ref_model()[1].ck.get("tok_embeddings.weight").view(torch.int16).numpy().view(np.uint16)
    text, shown, rows = list(text), list(text), []
    for at, h, w in places:
        for row in range(h):
            shown[at : at + w] = [10] * w  # [IMG]
            text[at + w] = shown[at + w] = 12 if row < h - 1 else 13  # [IMG_BREAK], [IMG_END]
            rows.append((at, table[text[at : at + w]]))
            at += w + 1

    def show(e):
        err = ctypes.create_string_buffer(512)
        lib.stbl_qv_mm_cut(e.m, 0)
        for at, row in rows:
            if lib.stbl_qv_mm_add(e.m, 3072, 3, 2, 0, 0, at, 1, 1, len(row), row.ctypes.data, err, 512):
                raise RuntimeError(err.value.decode())

    return text, shown, show


def test_images():
    """The images' positions in the language model"""
    g, stats = np.random.default_rng(15), (ctypes.c_longlong * 8)()
    text, shown, show = pictured(g.integers(38, 1024, 600).tolist(), [(3, 1, 1), (9, 2, 5), (40, 12, 9), (163, 4, 70), (450, 5, 3), (590, 1, 9)])
    e = Engine(600, 300)
    logits = e.step(text)[1]
    lib.stbl_reset(e.m)
    say("the tokens without the images: other logits", (e.step(shown[:12])[1] != logits[:12]).any(1).tolist() == [False] * 3 + [True] * 9)
    os.environ["STBL_QV_MM_CHECK"] = "1"  # the engine reads each row back that it wrote
    try:
        lib.stbl_reset(e.m), show(e)
        same("with them, one position after the other: the text's", e.step(shown)[1], logits)
        lib.stbl_qv_mm_stats(e.m, stats)
        say("  the rows in the engine's streams are the images'", list(stats[2:5]) == [shown.count(10), 0, shown.count(10)], f"{stats[4]} rows, {stats[3]} values differ")
        lib.stbl_reset(e.m)
        e.prefill(shown[:100])
        lib.stbl_qv_mm_done(e.m, 100)  # what the images before it gave is not needed any more
        same("a prefill that ends in an image, and one from there", e.prefill(shown[100:300])[1][None], logits[299:300])
        lib.stbl_reset(e.m)
        try:
            e.step(shown[:12])
            what = "taken"
        except RuntimeError as x:
            what = str(x)
        say("the first image again, which the engine does not have any more: refused", "fed without its features" in what, what)
        for k in range(4):
            lib.stbl_reset(e.m), show(e)
            calls = wander(e, shown, logits, 600, g)
            say(f"program {k}", calls["other logits"] == 0, ", ".join(f"{b} {a}" for a, b in calls.items()))
        lib.stbl_qv_mm_stats(e.m, stats)
        say("  the rows in the engine's streams are the images'", stats[3] == 0 and stats[2] == stats[4] > 0, f"{stats[4]} rows, {stats[3]} values differ")
    finally:
        del os.environ["STBL_QV_MM_CHECK"]
    e.close()
    say("a closed model leaves no buffer of theirs", lib.mtl_allocated() == 0)


def with_drafts(e, tokens, logits, stop, prices=None, ask=False):
    """Goes on to position `stop` of a text whose tokens are the most likely ones, in passes over the next token and the drafts after it,
    as serve.py does: the drafts up to the first wrong one stay. How many did in each pass, and in how many places a pass gave other
    tokens or logits than those of one position after the other. If the logits are not asked for: the largest one, and those of a
    position's draft and of another token."""
    g, kept, wrong = np.random.default_rng(1), [], 0
    while (at := lib.stbl_pos(e.m)) < stop:
        drafts = e.draft(tokens[at], prices and prices(g))[: stop - at - 1]
        after, got = e.step_n(tokens[at : at + 1] + drafts, ask)
        k = 0
        while k < len(drafts) and drafts[k] == after[k]:
            k += 1
        want = logits[at : at + k + 1]
        if ask:
            wrong += (got[: k + 1] != want).any(1).sum()
        else:
            top, some = np.empty(8, np.float32), np.empty(16, np.float32)
            rows = np.repeat(np.arange(k + 1, dtype=np.int32), 2)
            which = np.int32([t for j in range(k + 1) for t in ((drafts + [7])[j], g.integers(len(want[0])))])
            if lib.stbl_top1(e.m, top.ctypes.data) == len(after):  # (-1 with STBL_HEAD_SCREEN=0)
                e._did(lib.stbl_logit_at(e.m, len(rows), rows.ctypes.data, which.ctypes.data, some.ctypes.data))
                wrong += (top[: k + 1] != want.max(1)).sum() + (some[: len(rows)] != want[rows, which]).sum()
        wrong += after[: k + 1] != tokens[at + 1 : at + k + 2]
        e._did(lib.stbl_rollback(e.m, k + 1))
        kept.append(k)
    return kept, wrong


def test_drafter():
    """Every row that the draft head's layer computes, against the reference from the same hidden states"""
    import torch

    path = os.path.join(tempfile.mkdtemp(prefix="stbl-test-"), "rows")
    e = Engine(256, 128, STBL_DSPARK="1", STBL_ML5_MTP_TRACE=path)
    e.prefill([int(t) for t in np.random.default_rng(11).integers(0, 1024, 64)])
    token, drafts = e.step(TOKENS[:3])[0][-1], []
    for _ in range(12):
        drafts.append(e.draft(token))
        after = e.step_n([token] + drafts[-1])[0]
        k = next((k for k, t in enumerate(drafts[-1]) if t != after[k]), 3)
        lib.stbl_rollback(e.m, k + 1)
        token = after[k]
    e.close()
    with open(path, "rb") as f:
        data = f.read()
    os.remove(path)
    os.rmdir(os.path.dirname(path))
    ref, model = ref_model()
    model.get, ref.mxfp4_weight = functools.cache(model.get), functools.cache(ref.mxfp4_weight)  # (reading and unpacking the experts is most of the work)
    mtp, at, rounds, seen = ref.MtpDrafter(model), 0, iter(drafts), {"the text's": [], "a first draft's": [], "a later draft's": []}
    same_token, below = 0, []
    while at < len(data):  # a call of the layer: its first position, the rows, their kind (0, or 1 + the draft's number), their tokens, h, and what came out
        p0, n, kind = np.frombuffer(data, "<i4", 3, at)
        ids = np.frombuffer(data, "<i4", n, at + 12).tolist()
        h, out = np.frombuffer(data, "<f4", 2 * n * 3072, at + 12 + 4 * n).reshape(2, n, 3072)
        at += 12 + 4 * n + 8 * n * 3072
        want = mtp.layer(int(p0), ids, torch.from_numpy(h.copy()).to(torch.bfloat16)).float().numpy()
        seen[list(seen)[min(kind, 2)]] += (size(out - want) / size(want)).tolist()
        if kind:
            drafted = next(rounds) if kind == 1 else drafted
            logits = mtp.head(torch.from_numpy(out.copy()).to(torch.bfloat16))[0].numpy()
            same_token += logits.argmax() == drafted[kind - 1]
            below.append(logits.max() - logits[drafted[kind - 1]])
    # Most rows have the same bits. In some a rounding tips a scale, which changes the row by about 2%, or one of the 16 positions or the 10
    # experts that it takes: scores of 0 are often equal. With its sums taken backwards the reference leaves itself in the same rows.
    off = np.array(sum(seen.values(), []))
    say("the rows against the reference", (off == 0).mean() > 0.4 and (off < 0.03).mean() > 0.8 and off.max() < 0.4,
        f"{', '.join(f'{sum(o == 0 for o in v)} of {len(v)} of {k}' for k, v in seen.items())} have the same bits; {(off < 0.03).sum()} of all are at most 3% off, the others {off.max():.0%}")
    # (the draft's output head has fewer bits than the reference's)
    say("a draft is the reference's most likely token, or one next to it", same_token >= 0.9 * len(below) and max(below) < 1,
        f"{same_token} of {len(below)} are; the logits of the others are at most {max(below):.2f} smaller")


DRAFTS = (  # how a pass gets its drafts; whether all the logits are asked for; whether the draft rule has prices; settings
    ("three drafts a pass", False, False, {}),
    ("three drafts a pass, and all the logits asked for", True, False, {}),
    ("as many drafts as are worth it", False, True, {}),
    ("the same, with the drafts of the whole MXFP6 head beside them", False, True, {"STBL_DS_SCREEN": "2", "STBL_HEAD_SCREEN": "2"}),
    ("the same, with too many candidates for the drafts", False, True, {"STBL_DS_SCREEN_C": "9"}),
    ("the same, without the screens", False, True, {"STBL_DS_SCREEN": "0", "STBL_HEAD_SCREEN": "0"}),
    ("the same, by the BF16 head alone", False, True, {"STBL_DS_HEAD8": "0"}),
    ("up to seven drafts a pass", False, True, {"STBL_MTP_DRAFTS": "7"}))


def test_drafts(engine=lambda **s: Engine(256, 100, **s), start=None, ways=DRAFTS):
    """engine: opens one with these settings for 256 positions; start: the first 40 tokens. (The tests of another model give their own.)"""
    start = start or [int(t) for t in np.random.default_rng(12).integers(0, 1024, 40)]
    e = engine()
    after, logits = e.step(start)
    tokens, logits = start + after[-1:], [logits]
    while len(tokens) < 256:
        after, more = e.step(tokens[-1:])
        tokens, logits = tokens + after, logits + [more]
    e.close()
    logits = np.concatenate(logits)
    for text, ask, prices, settings in ways:
        e = engine(STBL_DSPARK="1", **settings)
        e.step_n(start[:8], False), e.step(start[8:11]), e.step_n(start[11:16], False), e.step_n(start[16:24], False), e.step(start[24:])
        # what a pass takes by the draft rule's reckoning: from a price at which no draft is worth it to one for all of them, also when other
        # programs use the GPU (the rule sets it against the time that the draft head takes)
        kept, wrong = with_drafts(e, tokens, logits, 250, (lambda g: (10 ** g.uniform(-3.5, 0), 10 ** g.uniform(-4, -2.5))) if prices else None, ask)
        stats = np.zeros(9, np.uint64)
        lib.stbl_head_screen_stats(e.m, 0, stats.ctypes.data)
        e.close()
        say(f"{text}: the tokens and logits of one position after the other", wrong == 0 and stats[8] == 0 and sum(kept) > 20,
            f"210 tokens in {len(kept)} passes, {sum(kept)} of them drafts; {wrong} wrong" + (f"; {stats[7]} of {stats[6]} passes needed the whole head" if stats[6] else ""))


def test_draft_states(engine=lambda **s: Engine(400, 300, **s), text=None, part=300 * (128 + 132) + 3073, newest=True,
                      more=(("8 rows of the draft head at a time", {"STBL_ML5_MTP_PF": "0"}),)):
    """Whatever way the engine came to a position, the draft head has the same state there. (So has the trunk, or its logits would differ, but
    for old rows in the convolution's rings, which nothing reads again.) The tests of another model give their own `engine`, which opens one with
    these settings for 400 positions; `text`, 400 tokens (none: some, also with images); `part`, the numbers of a state after 300 positions that are
    the draft head's (here of each position 256 BF16 and 132 float, and the newest one's h); `newest`: whether it has that of the newest position
    without a draft, too; and `more` settings for prefills."""
    g = np.random.default_rng(13)
    forms = [("", text, None)]
    if not text:
        text, shown, show = pictured(g.integers(0, 1024, 400).tolist(), [(2, 3, 9), (60, 2, 15), (124, 1, 1), (190, 7, 14), (297, 1, 2)])
        forms = ("", text, None), (", with images", shown, show)
    tokens = text

    def ended(e):  # the drafts from there, and the draft head's part of the state
        d, s = e.draft(tokens[lib.stbl_pos(e.m)]), e.save()
        n = next(n for n in range(5, 512) if s[-8 * n - 8 :][:8].tobytes() == n.to_bytes(8, "little"))  # (then the draft rule's numbers, after their count)
        return d, s[: -8 * n - 8][-part * 4 :]

    def one(e):
        e.step(tokens[:300])

    def several(e):
        while (at := lib.stbl_pos(e.m)) < 300:
            n = min(300 - at, int(g.integers(1, 9)))
            more = int(g.integers(0, 9 - n))
            e.step_n(tokens[at : at + n] + [5] * more, False)
            lib.stbl_rollback(e.m, n)

    def drafts_between(e):
        while (at := lib.stbl_pos(e.m)) < 300:
            d = e.draft(tokens[at]) if at > 1 and tokens[at] != 10 and g.integers(3) else [1, 2]  # (drafts follow a token that the model chose)
            e.step_n(tokens[at : at + 1] + d, False)
            lib.stbl_rollback(e.m, 1)

    def prefills(e):
        e.prefill(tokens[:100])
        e.draft(tokens[100])
        e.step_n(tokens[100:103] + [5] * 4, False), lib.stbl_rollback(e.m, 3)
        e.prefill(tokens[103:290])
        e.step(tokens[290:292])
        e.step_n(tokens[292:300], False)

    def short(e):
        while (at := lib.stbl_pos(e.m)) < 300:
            e.prefill(tokens[at : min(at + int(g.integers(9, 64)), 300)])

    def loaded(e):
        e.prefill(tokens[:70])
        e.step_n(tokens[70:73] + [5] * 4, False), lib.stbl_rollback(e.m, 3)
        if not newest:
            e.draft(tokens[73])
        state = e.save()
        lib.stbl_reset(e.m)
        e.step(tokens[200:210])
        e.load(state)
        e.step_n(tokens[73:80], False)
        e.prefill(tokens[80:300])

    first = None
    for how, way, settings in (("one position after the other", one, {}), ("up to 8 at once, some of them taken back", several, {}),
                               ("with drafts between", drafts_between, {}), ("by prefills", prefills, {}),
                               *((f"by prefills, {name}", prefills, settings) for name, settings in more),
                               ("by prefills of at most 90 positions, 40 at a time", prefills, {"STBL_PREFILL_MAX": "90", "STBL_PF_SUB": "40"}),
                               ("by prefills of 9 to 63 positions", short, {}), ("from a saved state", loaded, {})):
        for form, tokens, images in forms:
            e = engine(STBL_DSPARK="1", **settings)
            if images:
                images(e)
            way(e)
            d, state = ended(e)
            first = first or (d, state)
            say(f"300 positions {how}{form}: the same drafts, and the same state of the draft head",
                d == first[0] and (state == first[1]).all(), f"{d}, {(state != first[1]).sum()} of {len(state)} bytes differ")
            e.close()


def test_prior():
    """What a pass of n positions takes, a + s n, by the draft rule before one is timed (ml5_rule_defaults in load.cu). Each further one reads 10
    experts in each of 3 layers from memory, and a part of those that a small cache does not hold from the SSD: with STBL_CALIB=0 at 240 and at
    10.72 GB/s (core/calib.h)."""
    sys.path.insert(0, STBL)
    import run

    reads, names, first = 3 * 10 * 3342336, ("STBL_VPRIOR_AS", "STBL_VPRIOR_SCALE", "STBL_VPRIOR_HOLD"), None
    for slots in 200, 128, 127, 96, 65:  # (the draft head has 32 experts too)
        e = Engine(256, slots, STBL_DSPARK="1")
        (a, s), scale, hold = run.prior_given(), run.c_switch(names[1]), run.c_switch(names[2])
        e.close()
        first, away = first or a, max(1 - slots / 128, 0)
        say(f"a cache of {slots} for the 128 experts: what a pass reads", a == first > 0 and abs(s - reads / 240e9 - away / 4 * reads / 10.72e9) < 1e-6,
            f"{a * 1e3:.3f} + {s * 1e3:.3f} n ms")
        say("  scaled to what the passes take, and the slope kept until three widths are timed", scale and hold)
    say("a closed model leaves none of it", not any(map(run.c_env, names)))


def ref_tower(px, stages, settings, get):
    """Each stage of the vision tower, from the engine's before it, by the official model's steps (PixtralForConditionalGeneration in Mistral's
    vLLM fork, as vision.h describes them): each step in double, its result rounded to BF16."""
    import torch
    import torch.nn.functional as F

    def bf(x):
        return x.to(torch.bfloat16).double()

    def weight(name):
        return get(name + ".weight").double()

    def linear(x, name):
        return bf(F.linear(x, weight(name)))

    def norm(x, name, eps=1e-5):
        return bf(x / torch.sqrt(x.square().mean(-1, keepdim=True) + eps) * weight(name))

    stages = [torch.from_numpy(f32(s)).double() for s in stages]
    size, heads = settings["patch_size"], settings["num_attention_heads"]
    x = F.conv2d(torch.from_numpy(f32(px))[None].double(), weight("vision_encoder.patch_conv"), stride=size)[0]
    h, w = x.shape[1:]
    yield bf(x.flatten(1).T)
    yield norm(stages[0], "vision_encoder.ln_pre")
    turns = settings["rope_theta"] ** (-torch.arange(0, 128, 2).double() / 128)
    angles = torch.cat([torch.outer(torch.arange(h).double(), turns[::2])[:, None].expand(h, w, 32),
                        torch.outer(torch.arange(w).double(), turns[1::2])[None].expand(h, w, 32)], -1).reshape(h * w, 64)
    for i in range(settings["num_hidden_layers"]):
        at, x = f"vision_encoder.transformer.layers.{i}.", stages[1 + i]
        n = norm(x, at + "attention_norm")
        q, k, v = (linear(n, at + "attention." + m).view(h * w, heads, 128).transpose(0, 1) for m in ("wq", "wk", "wv"))
        q, k = (bf(torch.view_as_real(torch.view_as_complex(a.reshape(heads, h * w, 64, 2)) * torch.polar(torch.ones_like(angles), angles)).flatten(2)) for a in (q, k))
        x = bf(x + linear(bf(F.scaled_dot_product_attention(q, k, v)).transpose(0, 1).flatten(1), at + "attention.wo"))
        n = norm(x, at + "ffn_norm")
        yield bf(x + linear(bf(bf(F.silu(linear(n, at + "feed_forward.w1"))) * linear(n, at + "feed_forward.w3")), at + "feed_forward.w2"))
    yield norm(stages[-5], "pre_mm_projector_norm")
    yield linear(F.unfold(stages[-4].T.view(1, -1, h, w), 2, stride=2)[0].T, "patch_merger.merging_layer")
    yield bf(F.gelu(linear(stages[-3], "vision_language_adapter.w_in"), approximate="tanh"))
    yield linear(stages[-2], "vision_language_adapter.w_out")


def test_tower():
    """The vision tower: every stage against the official model's formulas, and its memory"""
    _, model = ref_model()
    with open(os.path.join(CKPT, "params.json")) as f:
        settings = json.load(f)["vision_encoder"]
    V, layers, err, g = settings["hidden_size"], settings["num_hidden_layers"], ctypes.create_string_buffer(512), np.random.default_rng(14)
    names = ["the patches' projection", "the norm after it", *(f"layer {i}" for i in range(layers)), "the norm before the merger", "the merger", "GELU", "the features"]
    need, live = (ctypes.c_longlong * 4)(), (ctypes.c_longlong * 4)()
    held = lib.mtl_allocated()
    t = lib.stbl_mv_open(CKPT.encode(), err, 512)
    say("the tower opens", bool(t), err.value.decode())
    for h, w in (28, 28), (56, 84), (924, 896):  # 4 and 24 patches, and 4,224, whose attention is computed in parts
        patches, tokens = h * w // 14**2, h * w // 28**2
        say(f"an image of {w} x {h}", lib.stbl_mv_need_bytes(CKPT.encode(), tokens, need, err, 512) == 0, err.value.decode())
        px, dump, out = bf16(g.normal(size=(3, h, w))), np.empty(need[3], np.uint16), np.empty((tokens, 3072), np.uint16)
        did = lib.stbl_mv_encode(t, px.ctypes.data, h, w, out.ctypes.data, dump.ctypes.data, err, 512)
        lib.stbl_mv_live(live)
        say("  it is encoded, and its workspace had the size that was told", did == 0 and lib.stbl_mv_last_ws(t) == need[1] and live[0] == need[0],
            f"{need[1] / 2**20:.1f} MiB {err.value.decode()}")
        shapes = [(patches, V)] * (layers + 3) + [(tokens, V), (tokens, 3072), (tokens, 3072)]
        ends = np.cumsum([a * b for a, b in shapes])
        stages = [part.reshape(s) for part, s in zip(np.split(dump, ends[:-1]), shapes)]
        # In a layer the roundings of one step tip some of the next one's: with errors of 2^-24 before each of its roundings the reference
        # itself has other values for 60% of a layer's, and rows up to 0.5% off. The other stages are a step or two.
        for name, got, want in zip(names, stages, ref_tower(px, stages, settings, model.ck.get)):
            off, alike = (size(f32(got) - want.numpy()) / size(want.numpy())).max(), (f32(got) == want.numpy()).mean()
            say(f"  {name}", off < 0.01 if name.startswith("layer") else off < 0.002 and alike > 0.99,
                f"{alike:.2%} of the values are the same; the rows are at most {off:.2%} off")
        say("  the features are the last stage", (out == stages[-1]).all())
        again = np.empty_like(out)
        lib.stbl_mv_encode(t, px.ctypes.data, h, w, again.ctypes.data, None, err, 512)
        say("  once more, without the stages: the same", (again == out).all())
    for h, w in (30, 28), (28, 1568), (0, 28):
        say(f"an image of {w} x {h} is refused", lib.stbl_mv_encode(t, px.ctypes.data, h, w, out.ctypes.data, None, err, 512) == -1, err.value.decode())
    lib.stbl_mv_close(t)
    lib.stbl_mv_live(live)
    say("a closed tower leaves no buffer", list(live) == [0] * 4 and lib.mtl_allocated() == held, list(live))


def test_sessions():
    g = np.random.default_rng(7)
    tokens, other = [[int(t) for t in g.integers(0, 1024, n)] for n in (320, 90)]
    e = Engine(512, 96)
    logits = e.step(tokens)[1]
    lib.stbl_reset(e.m)
    e.step(tokens[:21])
    states = [("21 positions, one after the other", e.save())]
    e.step_n(tokens[21:24] + [5] * 5), lib.stbl_rollback(e.m, 3)
    states += [("3 more of 8 at once", e.save())]
    e.prefill(tokens[24:200])
    states += [("a prefill of 176 more", e.save())]
    same("a run goes on after its state was saved", e.step_n(tokens[200:208])[1], logits[200:208])
    f = Engine(len(tokens), 65)  # (also the shortest --ctx for the tokens)
    for what, state in states:
        for name, x in ("the same engine", e), ("one of another --ctx and with fewer slots", f):
            lib.stbl_reset(x.m)
            x.prefill(other), x.step_n(other[:5])
            x.load(state)
            say(f"the state after {what} ({state.nbytes / 2**20:.1f} MiB), loaded by {name}: saved again, the same bytes", (x.save() == state).all())
            at = lib.stbl_pos(x.m)
            got = [x.step_n(tokens[at : at + 8])[1], x.prefill(tokens[at + 8 : at + 100])[1][None], x.step(tokens[at + 100 : at + 104])[1]]
            same("  after another sequence, the positions that follow", np.concatenate(got), np.concatenate([logits[at : at + 8], logits[at + 99 : at + 104]]))
    e.close(), f.close()
    # what serve.py does with the expert cache at its exit and after its start
    e = Engine(slots=96)
    logits = e.step(TOKENS[:4])[1]
    keys = np.empty(96, np.uint64)
    keys = keys[: lib.stbl_cache_keys(e.m, keys.ctypes.data, len(keys))]
    e.close()
    for slots in 96, 65:
        e = Engine(slots=slots)
        n = lib.stbl_cache_warm(e.m, keys.ctypes.data, len(keys))
        say(f"a cache of {slots} slots takes what it can of {len(keys)} experts before the first token", n == min(len(keys), slots), f"{n}")
        same("  the same logits", e.step(TOKENS[:4])[1], logits)
        hits, misses = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_stats(e.m, ctypes.byref(hits), ctypes.byref(misses))
        say("  with all of them there, no token waits for one", misses.value == 0 or n < len(keys), f"{hits.value} hits, {misses.value} misses")
        e.close()


def test_sampling():
    sys.path.insert(0, STBL)
    import serve

    for text, settings in ("the whole head", {}), ("the draft head there, so the screened head", {"STBL_DSPARK": "1"}):
        e, g = Engine(**settings), np.random.default_rng(8)
        cap = lib.stbl_sample_gpu(e.m, 0, None, 0, 0, 1.0, 0, None, None, None, None, None)
        say(f"{text}: the model can give a pick's candidates", cap > 0)
        cnt, info, tok, y, u = np.zeros(8, np.int32), np.zeros(4, np.int32), np.zeros((8, cap), np.int32), np.zeros((8, cap), np.float32), np.zeros((8, cap))
        for n in range(1, 9):
            for T, k, p in (1, 0, 1), (0.3, 0, 1), (0.8, 40, 0.95):
                s = serve.Sampler(T, k, p, int(g.integers(2**63)), n % 3)
                at, logits, after = lib.stbl_pos(e.m) + np.arange(1, n + 1), np.empty((n, e.vocab), np.float32), np.empty(n, np.int32)
                e._did(lib.stbl_step_n(e.m, (ctypes.c_int * n)(*g.integers(0, 1024, n).tolist()), n, None, after.ctypes.data))
                e._did(lib.stbl_sample_gpu(e.m, n, at.ctypes.data, s.seed, s.choice, s.T, s.k, *(a.ctypes.data for a in (cnt, tok, y, u, info))))
                e._did(lib.stbl_sample_logits(e.m, n, logits.ctypes.data))
                picks = [(s.pick_from(tok[j, :c], y[j, :c], u[j, :c]), s.pick(logits[j], int(at[j]))) for j, c in enumerate(cnt[:n])]
                say(f"{n} positions, T {T}" + (f", top_k {k}, top_p {p}" if k else ""), all(a == b for a, b in picks) and (logits.argmax(1) == after).all(),
                    f"{cnt[:n].min()} to {cnt[:n].max()} candidates, from {['the screen', 'the whole head'][min(info[0], 1)]}; the tokens {[a for a, _ in picks]}")
        e.close()
        say("a closed model leaves no buffer", lib.mtl_allocated() == 0)


# ---- the programs, each in a process of its own


def program(d, *args, **settings):
    """`stblarge` with these arguments and settings (STBL_*); what it writes stays in d"""
    env = {**os.environ, "HOME": d, "XDG_STATE_HOME": d, "STBL_IMAGE_INSTALL": "0", **settings}
    with open(os.path.join(d, "log"), "ab") as log:
        return subprocess.Popen([sys.executable, os.path.join(STBL, "cli.py"), *args], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log)


def frontend():
    """The tokenizer and the chat format as both programs use them"""
    sys.path.insert(0, STBL)
    import model_registry
    import run

    return run.Tok(CKPT), model_registry.Format(CKPT)


def answer(e, ids, n, end, sampler=None, show=lambda: None):
    """The at most n tokens that follow ids, up to one of `end`: each the most likely one, or the one that serve.py's Sampler draws, by the
    logits after all those before it, which the engine takes one after the other. show: gives the engine the images of ids"""
    lib.stbl_reset(e.m), show()
    logits, out = e.step(ids)[1][-1], []
    while True:
        out.append(int(logits.argmax() if sampler is None else sampler.pick(logits, lib.stbl_pos(e.m))))
        if len(out) == n or out[-1] in end:
            return out
        logits = e.step(out[-1:])[1][0]


WAYS = ("with the draft head", {}), ("without it", {"STBL_DSPARK": "0"})


def prompts(seed):
    g = np.random.default_rng(seed)
    while True:
        yield " ".join("".join(chr(97 + int(c)) for c in g.integers(0, 26, g.integers(1, 9))) for _ in range(g.integers(3, 15)))


def test_run(engine=lambda: Engine(1024, 96), ways=WAYS, shown=range(38, 12288)):
    """engine: opens one whose logits the answers have to follow; ways: the settings of the program; shown: the tokens that are text. (The
    tests of another model give their own.)"""
    tok, chat = frontend()
    e = engine()
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        tried = 0
        for text in itertools.islice(prompts(9), 100):
            ids = chat.encode_ids([{"role": "user", "content": text}])
            want = answer(e, ids, 24, tok.eos_ids)
            if not set(want) <= set(shown):
                continue  # (a special token, which `run` does not show as text)
            how, settings = ways[tried]
            p = program(d, "run", CKPT, "-p", text, "-n", "24", "--ctx", "1024", "--state-dir", d, **settings)
            out = p.communicate()[0].decode()
            say(f"run {how}: the answer to a prompt of {len(ids)} tokens", p.returncode == 0 and out == tok.decode(want) + "\n", f"{out!r}, exit status {p.returncode}")
            if (tried := tried + 1) == len(ways):
                break
        else:
            say("of 100 answers there is one of text alone for each way", False)
    e.close()


@contextlib.contextmanager
def server(d, **settings):
    """`stblarge serve` on a port of its own, until the block ends: how to ask it (the status and the answer; a request without
    content is a GET), and how to stop it"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = program(d, "serve", CKPT, "--port", str(port), "--ctx", "1024", "--state-dir", d, "--reserve", "0", **settings)

    def ask(path, **request):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("POST" if request else "GET", path, json.dumps(request) if request else None)
        r = c.getresponse()
        body = r.read()
        c.close()
        if request.get("stream"):
            return r.status, [json.loads(line[6:]) for line in body.decode().split("\n") if line.startswith("data: {")]
        return r.status, json.loads(body)

    def stop():
        p.send_signal(signal.SIGTERM)
        return p.wait(30)

    try:
        status = 0
        while status != 200:
            if p.poll() is not None:
                raise RuntimeError("the server ended: " + open(os.path.join(d, "log")).read()[-2000:])
            time.sleep(0.05)
            with contextlib.suppress(OSError):  # (it does not listen yet)
                status = ask("/health")[0]
        yield ask, stop
    finally:
        p.kill(), p.wait(), p.stdout.close()


def test_serve(engine=lambda: Engine(1024, 96), ways=WAYS):
    tok, chat = frontend()
    import serve

    e, g, text = engine(), np.random.default_rng(10), prompts(11)
    for how, settings in ways:
        system = {"role": "system", "content": " ".join(next(text) for _ in range(3))}
        with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
            with server(d, **settings) as (ask, stop):
                told = {"a": [], "b": [], "c": []}  # conversations by turns: the server saves the state of one and loads the other's
                for turn, (who, n) in enumerate([("a", 90), ("b", 5), ("c", 200), ("a", 3), ("b", 70), ("a", 1), ("c", 9)]):
                    new = [int(t) for t in g.integers(38, 1024, n)]
                    _, r = ask("/v1/stbl/turn", conversation_id=who, ids=new, max_tokens=10, new=not told[who])
                    want = answer(e, told[who] + new, 10, tok.eos_ids)
                    say(f"serve {how}: turn {turn + 1}, {n} tokens more in the conversation {who} of {len(told[who])}", r["ids"] == want, f"{r['ids']}")
                    told[who] += new + want + ([] if want[-1] in tok.eos_ids else [tok.eos_token_id])
                for T, k, p in (0, 0, 1), (1, 0, 1), (0.7, 40, 0.9):  # chats, which go on with other words
                    messages = [system]
                    for turn in range(3):
                        messages += [{"role": "user", "content": next(text)}]
                        ids, seed = chat.encode_ids(messages), int(g.integers(2**31))
                        asked = dict(messages=messages, max_tokens=12, temperature=T, top_p=p, seed=seed, stbl_ids=True, **{"top_k": k} if k else {})
                        _, r = ask("/v1/chat/completions", **asked)
                        st, want = r["stbl"], answer(e, ids, 12, tok.eos_ids, serve.Sampler(T, k, p, seed) if T else None)
                        rounds = st.get("sample_gpu", {}).get("rounds", 0)
                        say(f"  T {T}{f', top_k {k}, top_p {p}' if k else ''}: the answer to a chat of {len(ids)} tokens ({st['how']})",
                            st["ids"] == want and rounds == (st["passes"] if T else 0), f"{st['ids']}, {len(want)} tokens in {st['passes']} passes, {rounds} of them picked on the GPU")
                        _, parts = ask("/v1/chat/completions", stream=True, **asked)
                        say("  streamed, the same", parts[-1]["stbl"]["ids"] == want, f"{len(parts)} parts")
                        messages += [{"role": "assistant", "content": r["choices"][0]["message"]["content"] or "a"}]
                status = stop()
                say("  it ends when it is told to", status == 0, f"exit status {status}")
                with open(os.path.join(d, "log")) as log:
                    there = how == "with the draft head"  # (either model says so when it loads one)
                    say(f"  the draft head was {'' if there else 'not '}there", bool(re.search("MTP draft head|STBL_MTP_DRAFTS", log.read())) == there)
            with server(d, **settings) as (ask, stop):
                messages = [system, {"role": "user", "content": next(text)}]
                ids = chat.encode_ids(messages)
                _, r = ask("/v1/chat/completions", messages=messages, max_tokens=12, stbl_ids=True)
                say(f"  started again, a chat of {len(ids)} tokens ({r['stbl']['how']})", r["stbl"]["ids"] == answer(e, ids, 12, tok.eos_ids), f"{r['stbl']['ids']}")
                for _ in range(100):
                    if (warmed := ask("/v1/stbl/stats")[1]["warmed"]) > 0:
                        break
                    time.sleep(0.1)
                say("  it reads the experts again that it had in its cache", warmed > 0, f"{warmed}")
                stop()
    e.close()


def test_pictures():
    """The same with images"""
    from PIL import Image

    tok, chat = frontend()
    import model_registry
    import serve

    vision = model_registry.vision_module(CKPT)
    e, g, text = Engine(1024, 96), np.random.default_rng(16), prompts(17)
    seen = vision.Images(CKPT, lib, e.m)
    seen.set_ctx(1024)

    def file(w, h, kind):
        f = io.BytesIO()
        Image.fromarray(g.integers(0, 256, (h // 8 + 1, w // 8 + 1, 3), np.uint8)).resize((w, h)).save(f, kind)
        return f.getvalue()

    def part(data, kind="png"):
        return {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64," + base64.b64encode(data).decode()}}

    def said(*parts):
        return {"role": "user", "content": [*parts, {"type": "text", "text": next(text)}]}

    def want(messages, n, sampler=None):  # the tokens of these messages, and the answer to them
        images = seen.prepare(vision.sources(messages))
        ids = seen.expand(chat.encode_ids(messages), images)

        def show():
            seen.sync([])
            if images:
                seen.feed(seen.spans(ids, images), images)

        return ids, answer(e, ids, n, tok.eos_ids, sampler, show)

    a, b, c = part(file(300, 200, "PNG")), part(file(90, 41, "JPEG"), "jpeg"), part(file(1700, 500, "PNG"))  # 88, 8 and 55 x 17 positions for features
    say("what the Mac has available decides whether an image has room", 0 < seen.pool.free() < lib.mtl_available() < os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        f"{seen.pool.free() / 2**30:.2f} GiB")
    vision.VM.AVAILABLE, keep = lambda: vision.VM.GUARD + 1024 * 4096 + 2**27, vision.VM.AVAILABLE
    try:
        want([said(a)], 1)
        what = "taken"
    except ValueError as x:
        what = str(x)
    vision.VM.AVAILABLE = keep
    say("  none for the tower: refused, with the option that makes room", "opening the vision tower" in what and "--reserve" in what, what)
    for how, settings in ("with the draft head", {}), ("without it", {"STBL_DSPARK": "0"}):
        with tempfile.TemporaryDirectory(prefix="stbl-test-") as d, server(d, **settings) as (ask, stop):
            one, two = [said(a)], [{"role": "user", "content": next(text)}]  # two conversations by turns
            for turn, (messages, T, more) in enumerate(((one, 0, None), (two, 0, None), (one, 0, said()), (two, 1, said(b, a)), (one, 1, said(b)), (two, 0, said()))):
                messages += [more] if more else []
                seed = int(g.integers(2**31))
                ids, tokens = want(messages, 12, serve.Sampler(T, 0, 1, seed) if T else None)
                _, r = ask("/v1/chat/completions", messages=messages, max_tokens=12, temperature=T, seed=seed, stbl_ids=True)
                say(f"serve {how}: turn {turn + 1}, T {T}, the answer to a chat of {len(ids)} tokens, {ids.count(10)} of them of images ({r['stbl']['how']})",
                    r["stbl"]["ids"] == tokens, f"{r['stbl']['ids']}")
                messages += [{"role": "assistant", "content": r["choices"][0]["message"]["content"] or "a"}]
            for what, messages in (("in a system message", [{"role": "system", "content": [a]}, said()]), ("that is none", [said(part(b"text"))]),
                                   ("by its address", [said({"type": "image_url", "image_url": {"url": "https://127.0.0.1/a.png"}})]), ("too long for --ctx", [said(c), said(c)])):
                status, r = ask("/v1/chat/completions", messages=messages, max_tokens=2)
                say(f"  an image {what} is refused", status == 400, f"{status} {r.get('error', r)}")
            status = stop()
            say("  it ends when it is told to", status == 0, f"exit status {status}")
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        path = os.path.join(d, "a picture.png")
        with open(path, "wb") as f:
            f.write(base64.b64decode(a["image_url"]["url"].split(",")[1]))
        tokens = [0]
        while min(tokens) < 38:  # (as in test_run)
            message = said(a)
            ids, tokens = want([message], 24)
        p = program(d, "run", CKPT, "-p", message["content"][1]["text"], "--image", path, "-n", "24", "--ctx", "1024", "--state-dir", d)
        out = p.communicate()[0].decode()
        say(f"run: the answer to a prompt with an image, of {len(ids)} tokens", p.returncode == 0 and out == tok.decode(tokens) + "\n", f"{out!r}, exit status {p.returncode}")
    seen.close(), e.close()
    say("a closed tower and model leave no buffer", lib.mtl_allocated() == 0)


def test_suite(engine=lambda: Engine(1024, 96), **settings):
    tok, _ = frontend()
    e, g, context, turns, want = engine(), np.random.default_rng(12), [], [], []
    for n in 100, 30:  # two turns: the second one's tokens follow the first answer and its end
        turns.append(g.integers(38, 1000, n).tolist())
        context += turns[-1]
        want.append(answer(e, context, 40, tok.eos_ids))
        context += want[-1] + [tok.eos_token_id] * (want[-1][-1] not in tok.eos_ids)
    e.close()
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        os.mkdir(os.path.join(d, "inputs"))
        with open(os.path.join(d, "inputs", "chat.json"), "w") as f:
            json.dump({"cat": "orig", "turns": [{"ids": t} for t in turns], "tokens": 40}, f)

        def suite(*args):  # (machine_state counts the runs since the Mac started, in /tmp: these are none)
            code = "import bench_suite; bench_suite.machine_state = dict; bench_suite.main()"
            return subprocess.run([sys.executable, "-c", code, *args, "--bench", d, "--model", CKPT], cwd=os.path.join(os.path.dirname(STBL), "scripts"),
                                  env={**os.environ, "HOME": d, **settings}, capture_output=True, text=True)

        p = suite("run", os.path.join(d, "out"), "chat")
        say("a sample of two turns runs", p.returncode == 0, p.stdout.strip().split("\n")[-1] if p.returncode == 0 else p.stderr[-500:])
        if p.returncode:
            return
        r, ids = (json.load(open(os.path.join(d, "out", "chat" + end))) for end in (".json", ".ids.json"))
        say("  its tokens are those of one position after the other", ids["gen_ids"] == want)
        say("  each turn has its speed", [t["prefill_tokens"] for t in r["turns"]] == [100, 32] and min(t["decode_tok_s"] for t in r["turns"]) > 0,
            [t["decode_tok_s"] for t in r["turns"]])
        size, *speed = (r["machine"][k] for k in ("resident_gb", "resident_gbps", "slot_gbps"))
        say("  how fast the GPU read the weights and the cache at the load", 0.5 < size < 2 and speed[0] > 10, f"{size} GB at {speed[0]} GB/s, slots at {speed[1]}")
        table = suite("summary", os.path.join(d, "out")).stdout
        say("  and the table of all samples has it", "| chat | orig | 2 | 132 |" in table and "Combined mean (1/13 samples" in table, table.strip().split("\n")[-1])


def test_memory():
    e = Engine()
    logits = e.step(TOKENS)[1]
    e.close()
    say("a closed model leaves no buffer", lib.mtl_allocated() == 0)
    for text, ctx, slots, settings in (("every expert in the cache", 256, 96, {}), ("the smallest --ctx for the tokens", len(TOKENS), 65, {}),
                                       ("a --ctx of 32768", 32768, 65, {}), ("an expert cache of at most 0.25 GiB", 256, 0, {"STBL_CACHE_MAX_GIB": "0.25"}),
                                       ("one that may take what is there", 256, 0, {}), ("less 1 GiB (--reserve 1)", 256, 0, {"STBL_CACHE_RESERVE_GIB": "1"}),
                                       ("the draft head too", 256, 0, {"STBL_DSPARK": "1"})):
        e = Engine(ctx, slots, **settings)
        held = lib.mtl_allocated()
        same(f"{text}: the same logits", e.step(TOKENS)[1], logits)
        say("  the buffers", held <= lib.mtl_allocated() <= lib.mtl_budget(), f"{lib.mtl_allocated() / 2**30:.2f} of {lib.mtl_budget() / 2**30:.2f} GiB")
        e.close()
    whole = lib.mtl_budget()
    for text, gib, slots, why in (("the trunk", 0.5, 65, "cudaErrorMemoryAllocation"), ("the cache", 1.1, 0, "not enough memory for the expert cache")):
        lib.mtl_set_budget(int(gib * 2**30))
        try:
            Engine(256, slots).close()
            what = "opened"
        except RuntimeError as x:
            what = str(x)
        say(f"a limit of {gib} GiB leaves no room for {text}: refused, and all of it given back", why in what and lib.mtl_allocated() == 0, what)
    lib.mtl_set_budget(whole)


def test_calibration():
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        path, dev = os.path.join(d, "calib.json"), os.stat(CKPT).st_dev
        env = {**os.environ, "STBL_SMALL_MODEL": CKPT, "STBL_STATE_DIR": d}
        del env["STBL_CALIB"]

        def load():
            """Loads the model in another process: what the load says, and calib.json's only entry"""
            p = subprocess.run([sys.executable, "-c", "import test_model; test_model.Engine().close()"], cwd=os.path.join(STBL, "metal"), env=env,
                               capture_output=True, text=True)
            (key, v), = json.load(open(path)).items()
            return p.stderr, key.split(" | "), v

        log, key, v = load()
        drives = re.findall(r'"Product Name"\s*=\s*"([^"]*)"', subprocess.run(["ioreg", "-rlw0", "-c", "IOBlockStorageDevice"], capture_output=True, text=True).stdout)
        number, _, name = key[1].partition(" ")
        say("the first load measures", "calib measured in" in log and min(v["disk_gbps"], v["t0_ms"], v["b_dev_gbps"], v["wake_us"]) > 0, v)
        say("  for this host, drive and GPU", key[0] == socket.gethostname() and number == f"{os.major(dev)}:{os.minor(dev)}" and name in drives and len(key) == 3,
            " | ".join(key[1:]))
        n = 1
        while v["provisional"] and n < 4:  # (something else used the drive, or its speed changed: then the next load measures again)
            (_, _, v), n = load(), n + 1
        say("  by the drive's own count of bytes nothing else used it", "not readable" not in log and not v["provisional"], f"{n} loads")
        v.update(disk_gbps=3.21, provisional=0)
        with open(path, "w") as f:
            f.write("{\n" + json.dumps(" | ".join(key)) + ": " + json.dumps(v) + "\n}\n")
        log, _, w = load()
        say("the next one takes the numbers of the file", "D 3.21 GB/s" in log and "PREFETCH 8," in log and "calib measured" not in log and w == v)
        out = subprocess.run([sys.executable, os.path.join(STBL, "cli.py"), "doctor", CKPT], env=env, capture_output=True, text=True).stdout
        say("`stblarge doctor` finds them", re.search(r"read speed.*D 3\.21 GB/s", out) is not None, next((x for x in out.splitlines() if "read speed" in x), out[-300:]))
        env["STBL_CALIB"], end = "redo", threading.Event()

        def write():  # past the page cache, about 0.4 GB/s
            fd = os.open(os.path.join(d, "other"), os.O_RDWR | os.O_CREAT)
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            for i in range(4000):
                if end.wait(0.002):
                    break
                os.pwrite(fd, bytes(1 << 20), (i % 64) << 20)
            os.close(fd)

        other = threading.Thread(target=write)
        other.start()
        log, _, w = load()
        end.set(), other.join()
        say("measured again beside a program that writes, the numbers are provisional", "the drive was busy" in log and w["provisional"] == 1, w)
        del env["STBL_CALIB"]
        say("  and the next load measures again", "calib redone" in load()[0])


if __name__ == "__main__":
    for k in [k for k in os.environ if k.startswith("STBL_")]:
        del os.environ[k]
    os.environ["STBL_CALIB"] = "0"  # (else each load would write into the user's calib.json)
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        if not CKPT:
            CKPT = d
            small_model.make(d)
        tests(globals())
