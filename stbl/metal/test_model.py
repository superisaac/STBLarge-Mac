"""NemoChonk on Metal (docs/metal.md, steps 3.3, 3.4 and 4.1): the engine loads a small checkpoint with the model's layers and random
weights (small_model.py), and prefills and decodes text with it.

  reference   the streams after every block, and the logits, against the reference in PyTorch (ref/run_ref_nemochonk.py) on the CPU
  batches     1 to 8 positions at once, rollbacks and a new start, against one position at a time: the same bits
  prefill     the layer-wise prefill, of other lengths, in other passes and pieces, against the same
  mixed       random programs of all of these, on engines with other settings: every logit has the same bits (step E3a)
  sessions    a state saved and loaded again, also by an engine with other settings: the same bits from there on; a warmed expert cache
  sampling    serve.py's Sampler picks the same tokens from the GPU's candidates as from the logits
  run         `stblarge run` prints the answer that the engine's logits give, one position after the other
  serve       `stblarge serve`: so do its answers, greedy and sampled, in several conversations by turns, and after a restart
  memory      other sizes of the expert cache and of --ctx: the same bits, and the buffers within the limit

  python3 stbl/metal/test_model.py [NAME...]    needs numpy, torch and safetensors
  STBL_SMALL_MODEL=DIR                          a checkpoint of small_model.py that is there already
"""
import contextlib
import http.client
import importlib.util
import json
import signal
import socket
import subprocess
import tempfile
import time

import small_model
from harness import *

CKPT = os.environ.get("STBL_SMALL_MODEL", "")
TOKENS = [int(t) for t in np.random.default_rng(3).integers(0, 1024, 48)]


class Engine:
    """The model, opened with settings (STBL_*) of its own"""

    def __init__(self, ctx=256, slots=65, **settings):
        os.environ.update(settings)
        err = ctypes.create_string_buffer(4096)
        self.m = lib.stbl_open(CKPT.encode(), ctx, slots, err, len(err))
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

    def step_n(self, tokens):
        """The same with all the positions in one pass"""
        logits, after = np.empty((len(tokens), self.vocab), np.float32), np.empty(len(tokens), np.int32)
        self._did(lib.stbl_step_n(self.m, (ctypes.c_int * len(tokens))(*tokens), len(tokens), logits.ctypes.data, after.ctypes.data))
        return after.tolist(), logits

    def prefill(self, tokens):
        """The same through the layer-wise prefill, which from 64 positions on takes them all through a layer before the next one: the
        greedy token after the last position and its logits"""
        logits = np.empty(self.vocab, np.float32)
        return self._did(lib.stbl_prefill(self.m, (ctypes.c_int * len(tokens))(*tokens), len(tokens), logits.ctypes.data)), logits

    def save(self):
        """The state of the sequence so far, as stbl_state_load takes it"""
        state = np.empty(lib.stbl_state_size(self.m), np.uint8)
        self._did(lib.stbl_state_save(self.m, state.ctypes.data, state.nbytes))
        return state

    def load(self, state):
        self._did(lib.stbl_state_load(self.m, state.ctypes.data, state.nbytes))

    def close(self):
        lib.stbl_close(self.m)


def reference(streams):
    """The reference's streams after each block [blocks][positions][3][dim], made from the engine's before it, and its logits. What one
    block's roundings change is not carried to the next one so, where it would grow. And for each block and position how clear the
    reference's choices were, of the experts and of the attention's positions: the distance between the last one that it takes and the
    first one that it leaves, over the best score."""
    import torch

    spec = importlib.util.spec_from_file_location("ref", os.path.join(os.path.dirname(STBL), "ref", "run_ref_nemochonk.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    ref.DEV = "cpu"
    model = ref.Model(CKPT)
    model.keep_h = True  # for the logits of every position
    out, clear = [], np.ones((len(model.blocks), len(TOKENS)))
    last = iter([w for _, _, ffn, _ in model.blocks for w in ([True] if ffn is None else [False, True])])  # does a write end its block?
    write, topk = ref.wr_write, torch.topk

    def forced_write(S, *a):
        S = write(S, *a)
        if next(last):
            out.append(S.float().numpy().transpose(1, 0, 2))
            S = torch.from_numpy(streams[len(out) - 1].transpose(1, 0, 2).copy()).to(torch.bfloat16)
        return S

    def watched_topk(x, k, **kw):
        if x.shape[-1] > k:
            v = torch.sort(x.float(), dim=-1, descending=True).values.numpy()
            of = clear[len(out)] if x.dim() == 2 else clear[len(out), len(x) - 1 : len(x)]  # the router: every position; the attention: the newest
            of[...] = np.minimum(of, (v[..., k - 1] - v[..., k]) / np.abs(v[..., 0]))
        return topk(x, k, **kw)

    ref.wr_write, torch.topk = forced_write, watched_topk
    try:
        model.forward(TOKENS)
    finally:
        torch.topk = topk
    kinds = [{"M": "GDP", "*": "attention"}[mixer] + {None: "", "-": ", dense", "E": ", MoE"}[ffn] for mixer, _, ffn, _ in model.blocks]
    return kinds, np.stack(out), ref.head_logits(model.h, model.ck.get("output.weight")).numpy(), clear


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
    # made of them. The reference is as far from itself when its sums run backwards: up to 0.9% of a stream's size, and 1.2% when its
    # library functions are wrong in the last place. Where a choice is a tie, the two may choose differently.
    size = lambda x: np.sqrt((x.astype(np.float64) ** 2).mean((1, 2)))
    for b, kind in enumerate(kinds):
        off, tie = size(streams[b] - want[b]) / size(want[b]), clear[b] < 1e-5
        say(f"block {b} ({kind}) against the reference", off[~tie].max() < 0.02 and tie.sum() <= 3,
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

    for n in 64, 255, 256, 257, 500:  # (256 positions at a time, and the experts' work in groups of 2,048 positions and ranks)
        lib.stbl_reset(e.m)
        check(f"a prefill of {n} positions and 8 after it", n)
    e.close()
    e = Engine(512, 400, STBL_PF_SUB="50")
    for keep in 1, 5, 8:  # the Gated DeltaProduct takes the last positions' records into its state when it is known how many of them stay
        lib.stbl_reset(e.m)
        e.step_n(tokens[:8]), e.step_n(tokens[8 : 8 + keep] + [5] * (8 - keep)), lib.stbl_rollback(e.m, keep)
        check(f"50 positions at a time: after 8 positions and {keep} of another 8, a prefill of 120", 120)
        check("  and one of 150 after that", 150)
    e.close()
    for text, slots, settings in (("100 positions a pass", 400, {"STBL_PREFILL_MAX": "100"}),
                                  ("a cache of 65 experts, which leaves room for passes of fewer positions", 65, {})):
        e = Engine(512, slots, **settings)
        check(f"{text}: a prefill of 500 positions and 8 after it", 500)
        e.close()


def test_mixed(programs=12, seed=6):
    g = np.random.default_rng(seed)
    tokens = [int(t) for t in g.integers(0, 1024, 600)]
    e = Engine(len(tokens))
    logits = e.step(tokens)[1]
    e.close()
    for k in range(programs):
        slots = int(g.integers(65, 450))
        settings = {"STBL_PF_SUB": str(g.integers(8, 257)), "STBL_PREFILL_MAX": str(g.integers(30, 600))}
        e = Engine(len(tokens), slots, **settings)
        calls, wrong, starts = {"steps": 0, "at once": 0, "taken back": 0, "prefills": 0}, 0, int(g.integers(1, 3))
        for start in range(starts):
            lib.stbl_reset(e.m)
            stop = len(tokens) if start == starts - 1 else int(g.integers(20, 400))
            while (at := lib.stbl_pos(e.m)) < stop:
                left, kind = len(tokens) - at, g.integers(4)
                if kind == 0:  # one position after the other
                    n = min(left, int(g.integers(1, 6)))
                    got, calls["steps"] = e.step(tokens[at : at + n])[1], calls["steps"] + n
                elif kind == 1 and left >= 64:
                    n = int(g.integers(64, min(left, 300) + 1))
                    got, calls["prefills"] = e.prefill(tokens[at : at + n])[1][None], calls["prefills"] + 1
                else:  # several at once, as a draft is verified: the last ones may be others, which are taken back
                    n = min(left, int(g.integers(1, 9)))
                    more = int(g.integers(0, 9 - n)) if at + 8 <= len(tokens) else 0
                    got = e.step_n(tokens[at : at + n] + [int(t) for t in g.integers(0, 1024, more)])[1][:n]
                    calls["at once"] += 1
                    if more:
                        lib.stbl_rollback(e.m, n)
                        calls["taken back"] += 1
                wrong += (got.view(np.uint32) != logits[at + n - len(got) : at + n].view(np.uint32)).any(1).sum()
        e.close()
        say(f"program {k}: {slots} slots, " + ", ".join(f"{a[5:]} {b}" for a, b in settings.items()), wrong == 0,
            f"{wrong} positions have other logits; " + ", ".join(f"{b} {a}" for a, b in calls.items()))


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

    e, g = Engine(), np.random.default_rng(8)
    cap = lib.stbl_sample_gpu(e.m, 0, None, 0, 0, 1.0, 0, None, None, None, None, None)
    say("the model can give a pick's candidates", cap > 0)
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
                f"{cnt[:n].min()} to {cnt[:n].max()} candidates; the tokens {[a for a, _ in picks]}")
    e.close()
    say("a closed model leaves no buffer", lib.mtl_allocated() == 0)


# ---- the programs, each in a process of its own


def program(d, *args):
    """`stblarge` with these arguments; what it writes stays in d"""
    env = {**os.environ, "HOME": d, "XDG_STATE_HOME": d, "STBL_IMAGE_INSTALL": "0"}
    with open(os.path.join(d, "log"), "ab") as log:
        return subprocess.Popen([sys.executable, os.path.join(STBL, "cli.py"), *args], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log)


def frontend():
    """The tokenizer and the chat format as both programs use them"""
    sys.path.insert(0, STBL)
    import model_registry
    import run

    return run.Tok(CKPT), model_registry.Format(CKPT)


def answer(e, ids, n, end, sampler=None):
    """The at most n tokens that follow ids, up to one of `end`: each the most likely one, or the one that serve.py's Sampler draws, by the
    logits after all those before it, which the engine takes one after the other"""
    lib.stbl_reset(e.m)
    logits, out = e.step(ids)[1][-1], []
    while True:
        out.append(int(logits.argmax() if sampler is None else sampler.pick(logits, lib.stbl_pos(e.m))))
        if len(out) == n or out[-1] in end:
            return out
        logits = e.step(out[-1:])[1][0]


def prompts(seed):
    g = np.random.default_rng(seed)
    while True:
        yield " ".join("".join(chr(97 + int(c)) for c in g.integers(0, 26, g.integers(1, 9))) for _ in range(g.integers(3, 15)))


def test_run():
    tok, chat = frontend()
    e = Engine(1024, 96)
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        tried = 0
        for text in prompts(9):
            ids = chat.encode_ids([{"role": "user", "content": text}])
            want = answer(e, ids, 24, tok.eos_ids)
            if min(want) < 38:
                continue  # (a special token, which `run` does not show as text)
            p = program(d, "run", CKPT, "-p", text, "-n", "24", "--ctx", "1024", "--state-dir", d)
            out = p.communicate()[0].decode()
            say(f"run: the answer to a prompt of {len(ids)} tokens", p.returncode == 0 and out == tok.decode(want) + "\n", f"{out!r}, exit status {p.returncode}")
            if (tried := tried + 1) == 2:
                break
    e.close()


@contextlib.contextmanager
def server(d):
    """`stblarge serve` on a port of its own, until the block ends: how to ask it (the status and the answer; a request without
    content is a GET), and how to stop it"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = program(d, "serve", CKPT, "--port", str(port), "--ctx", "1024", "--state-dir", d, "--reserve", "0")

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


def test_serve():
    import serve

    tok, chat = frontend()
    e, g, text = Engine(1024, 96), np.random.default_rng(10), prompts(11)
    system = {"role": "system", "content": " ".join(next(text) for _ in range(3))}
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        with server(d) as (ask, stop):
            told = {"a": [], "b": [], "c": []}  # conversations by turns: the server saves the state of one and loads the other's
            for turn, (who, n) in enumerate([("a", 90), ("b", 5), ("c", 200), ("a", 3), ("b", 70), ("a", 1), ("c", 9)]):
                new = [int(t) for t in g.integers(38, 1024, n)]
                _, r = ask("/v1/stbl/turn", conversation_id=who, ids=new, max_tokens=10, new=not told[who])
                want = answer(e, told[who] + new, 10, tok.eos_ids)
                say(f"serve: turn {turn + 1}, {n} tokens more in the conversation {who} of {len(told[who])}", r["ids"] == want, f"{r['ids']}")
                told[who] += new + want + ([] if want[-1] in tok.eos_ids else [tok.eos_token_id])
            for T, k, p in (0, 0, 1), (1, 0, 1), (0.7, 40, 0.9):  # chats, which go on with other words
                messages = [system]
                for turn in range(3):
                    messages += [{"role": "user", "content": next(text)}]
                    ids, seed = chat.encode_ids(messages), int(g.integers(2**31))
                    asked = dict(messages=messages, max_tokens=12, temperature=T, top_p=p, seed=seed, stbl_ids=True, **{"top_k": k} if k else {})
                    _, r = ask("/v1/chat/completions", **asked)
                    st, want = r["stbl"], answer(e, ids, 12, tok.eos_ids, serve.Sampler(T, k, p, seed) if T else None)
                    on_gpu = st.get("sample_gpu", {}).get("rounds", 0)
                    say(f"serve: T {T}{f', top_k {k}, top_p {p}' if k else ''}: the answer to a chat of {len(ids)} tokens ({st['how']})",
                        st["ids"] == want and on_gpu == (len(want) - 1 if T else 0), f"{st['ids']}, {on_gpu} of them picked on the GPU")
                    _, parts = ask("/v1/chat/completions", stream=True, **asked)
                    say("  streamed, the same", parts[-1]["stbl"]["ids"] == want, f"{len(parts)} parts")
                    messages += [{"role": "assistant", "content": r["choices"][0]["message"]["content"] or "a"}]
            status = stop()
            say("serve: ends when it is told to", status == 0, f"exit status {status}")
        with server(d) as (ask, stop):
            messages = [system, {"role": "user", "content": next(text)}]
            ids = chat.encode_ids(messages)
            _, r = ask("/v1/chat/completions", messages=messages, max_tokens=12, stbl_ids=True)
            say(f"serve: started again, a chat of {len(ids)} tokens ({r['stbl']['how']})", r["stbl"]["ids"] == answer(e, ids, 12, tok.eos_ids), f"{r['stbl']['ids']}")
            for _ in range(100):
                if (warmed := ask("/v1/stbl/stats")[1]["warmed"]) > 0:
                    break
                time.sleep(0.1)
            say("  it reads the experts again that it had in its cache", warmed > 0, f"{warmed}")
            stop()
    e.close()


def test_memory():
    e = Engine()
    logits = e.step(TOKENS)[1]
    e.close()
    say("a closed model leaves no buffer", lib.mtl_allocated() == 0)
    for text, ctx, slots, settings in (("every expert in the cache", 256, 96, {}), ("the smallest --ctx for the tokens", len(TOKENS), 65, {}),
                                       ("a --ctx of 32768", 32768, 65, {}), ("an expert cache of at most 0.25 GiB", 256, 0, {"STBL_CACHE_MAX_GIB": "0.25"}),
                                       ("one that may take what is there", 256, 0, {}), ("less 1 GiB (--reserve 1)", 256, 0, {"STBL_CACHE_RESERVE_GIB": "1"})):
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


if __name__ == "__main__":
    for k in [k for k in os.environ if k.startswith("STBL_")]:
        del os.environ[k]
    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        if not CKPT:
            CKPT = d
            small_model.make(d)
        tests(globals())
