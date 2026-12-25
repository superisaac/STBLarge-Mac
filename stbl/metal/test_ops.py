"""The shared kernels on Metal (metal/ops/*.metal; docs/metal.md, Phase 3 item 1): every entry point against the same arithmetic in numpy,
bit for bit, and beside it the formula in double; and the sampler of core/sample.cu against serve.py's (step 4.1).
  python3 stbl/metal/test_ops.py [NAME...]    all tests, or those whose names begin so
"""
from harness import *


def test_gemv():
    for r, k, ns in ((1, 32, (1, 8)), (3, 96, (1, 2, 3)), (72, 3072, range(1, 9)), (130, 768, range(1, 9)), (18528, 64, (1, 3)), (7, 12288, (1, 5))):
        w, x = take_back(values(r, k)), twice(floats(8, k))
        dw, dx = dev(bf16(w)), dev(x)
        want = dots(w, x)
        for n in ns:
            y, b = room((n, r)), room((n, r))
            lib.stbl_gemv_bf16_n(y, dw, dx, k, r, k, 0, 0, n, None)
            lib.stbl_gemv_bf16_n(b, dw, dx, k, r, k, 1, 0, n, None)
            sync()
            same(f"gemv_bf16_n, {r} x {k}, {n} columns", y, want[:n])
            same("  rounded to BF16", b, bf16r(want[:n]))
        product("  in double", y, w, x[:n])
    # one column by its own entry point, and a matrix and columns that begin at any value
    w, x = take_back(values(20, 96)), twice(values(3, 96))
    dw, dx = dev((1 + 20 * 96,), np.uint16), dev((1 + 3 * 101,))
    dw.np[1:] = bf16(w).reshape(-1)
    for c in range(3):
        dx.np[1 + c * 101 :][:96] = x[c]
    y, one = room((3, 20)), room(20)
    lib.stbl_gemv_bf16_n(y, dw.at(1), dx.at(1), 101, 20, 96, 0, 0, 3, None)
    lib.stbl_gemv_bf16(one, dw.at(1), dx.at(1), 20, 96, 0, 0, None)
    sync()
    same("gemv_bf16_n, 101 values from column to column, none of the addresses a multiple of 4", y, dots(w, x))
    same("gemv_bf16", one, dots(w, x)[0])
    # each 8 rows with their own part of the columns
    w, x = take_back(values(44, 64)), twice(values(12, 64)).reshape(2, 6 * 64)
    y = room((2, 44))
    lib.stbl_gemv_bf16_n(y, dev(bf16(w)), dev(x), 6 * 64, 44, 64, 0, 8, 2, None)
    sync()
    same("gemv_bf16_n, groups of 8 rows", y, np.concatenate([dots(w[g : g + 8], x[:, g * 8 :][:, :64]) for g in range(0, 44, 8)], 1))
    say("gemv_multi leaves the launches to its caller", lib.stbl_gemv_multi(0, 2, None, None, None, None, None, None, 64, 64, 1, None) == 0)


def test_strided():
    """The prefill's products: any number of columns, which lie apart in x and in y"""
    for r, k, n, group in ((130, 3072, 37, 0), (512, 96, 256, 0), (3, 64, 6, 0), (1, 32, 1, 0), (44, 64, 11, 8)):
        parts = (r + group - 1) // group if group else 1
        w, x = take_back(values(r, k)), np.concatenate([twice(floats(n, k)) for _ in range(parts)] + [np.full((n, 5), 1e3, np.float32)], 1)
        want = np.concatenate([dots(w[g * group :][: group or r], x[:, g * k :][:, :k]) for g in range(parts)], 1)
        for rounded in (0, 1):
            y = room((n, r + 3))
            whole = y.np.copy()
            whole[:, :r] = bf16r(want) if rounded else want
            lib.stbl_pf_strided(y, dev(bf16(w)), 1, None, dev(x), x.shape[1], r + 3, r, k, n, rounded, group, None)
            sync()
            same(f"pf_strided, {r} x {k}, {n} columns{f', groups of {group} rows' if group else ''}{', rounded to BF16' if rounded else ''}", y, whole)


def test_embed():
    table = np.arange(5 * 3072, dtype=np.uint16).reshape(5, 3072)  # (no NaN among these codes)
    h = room((3, 3072))
    lib.stbl_embed(h, dev(table), 3, 3072, 3, None)
    sync()
    same("embed, a row into three streams", h, np.stack([f32(table[3])] * 3))
    tokens = np.int32([4, 0, 0, 2])
    for name, t, d in (("the rows of tokens", tokens, 3072), ("the first rows", None, 3072), ("rows of 700 values", tokens, 700)):
        rows = table.reshape(-1)[: 5 * d].reshape(5, d)
        h = room((4, 3, d))
        lib.stbl_pf_embed(h, dev(rows), None if t is None else dev(t), d, 3, 4, None)
        sync()
        same(f"pf_embed, {name} into three streams each", h, np.repeat(f32(rows[np.arange(4) if t is None else t])[:, None], 3, 1))


def test_sigmoid():
    x = np.concatenate([np.linspace(-110, 110, 70001), rng.standard_normal(30000), [0.0, -0.0, np.inf, -np.inf, 1e-40]]).astype(np.float32)
    want = flush(1 / (1 + expf(-x)))
    h, s = room(x.size, pinned=True), room(x.size)
    s.np[...] = x
    lib.stbl_sigmoid_to(h, s, x.size, None)
    lib.stbl_sigmoid(s, x.size, None)
    sync()
    same("sigmoid_to, into pinned memory", h, want)
    same("sigmoid", s, want)
    exact = 1 / (1 + np.exp(-np.clip(x.astype(np.float64), -700, 700)))
    near("  in double", s, exact, 2.0**-22, np.maximum(exact, 2.0**-104))


class StblSgpu(ctypes.Structure):  # core/sample.h
    _fields_ = ([("model", ctypes.c_void_p), ("fwd", ctypes.c_uint64)] + [(f, ctypes.c_void_p) for f in ("logits", "cb", "head", "x", "pos")] +
                [("seed", ctypes.c_uint64), ("choice", ctypes.c_uint64), ("T", ctypes.c_double)] +
                [(f, ctypes.c_int) for f in ("V", "dim", "n", "maxpos", "cap", "topk", "full", "hb")] + [("st", ctypes.c_void_p)])


def candidates(model, logits, at, T, k, seed, choice, cap=4096):
    """stbl_sgpu_run on full logits (a Mem [n][V]): for each row its candidates in the order of the tokens, their logits and their u"""
    n, V = logits.np.shape
    q = StblSgpu(model=model, logits=logits.ptr, pos=at.ctypes.data, seed=seed, choice=choice, T=T, V=V, n=n, maxpos=8, cap=cap, topk=k, full=1)
    cnt, info = np.zeros(n, np.int32), np.zeros(4, np.int32)
    tok, y, u = np.zeros((n, cap), np.int32), np.zeros((n, cap), np.float32), np.zeros((n, cap))
    lib.stbl_sgpu_run(ctypes.byref(q), cnt.ctypes.data, tok.ctypes.data, y.ctypes.data, u.ctypes.data, info.ctypes.data)
    order = [np.argsort(t[:c]) for t, c in zip(tok, cnt)]
    say("  what it says of them", info.tolist() == [1, cnt.sum(), cnt.sum(), cnt.max()]) or print(info, cnt)
    return [(tok[j, o], y[j, o], u[j, o]) for j, o in enumerate(order)]


def noise(seed, choice, t, V):
    """The noise of serve.py's Sampler for the tokens at position t: its u, and -ln(-ln u) in float32 as sg_gumbel computes it"""
    w = np.random.Philox(key=np.array([seed, choice], np.uint64), counter=np.array([0, t, 0, 0], np.uint64)).random_raw(V)
    return (w >> np.uint64(11)) * 2.0**-53, gumbel(w)


def gumbel(w):
    q, unit = w >> np.uint64(11), np.float32(2.0**-53)
    a = np.where(q > 1 << 52, -log1pf(-((1 << 53) - q).astype(np.float32) * unit), -logf(np.maximum(q, 1).astype(np.float32) * unit))
    return np.where(q == 0, np.float32(-np.inf), -logf(a))


def expected(y, g, T, k):
    """The candidates among logits y with noise g, as core/sample.cu bounds them: those whose upper bound reaches the greatest lower bound,
    or with top_k the k-th greatest of the 512 warps' greatest logits"""
    if k:
        most = np.full(512, -np.inf, np.float32)
        np.maximum.at(most, np.arange(len(y)) // 4 % 16384 // 32, y)
        return np.flatnonzero(y >= np.sort(most)[-k])
    x = y * np.float32(1 / T)
    e = np.float32(2.0**-16) * (1 + np.abs(x) + np.abs(g))
    with np.errstate(invalid="ignore"):  # (-inf + inf)
        return np.flatnonzero(x + g + e >= np.nanmax(x + g - e))


def test_sample():
    """The sampler of core/sample.cu on full logits: the same candidates as in numpy, and serve.py's Sampler picks the same token among
    them as from all the logits"""
    sys.path.insert(0, STBL)
    import serve

    w = np.concatenate([rng.integers(0, 2**64, 1 << 20, np.uint64), np.uint64([1 << 11, 3 << 11, (1 << 63) - 1, 1 << 63, (1 << 63) + 2048, 2**64 - 1, 2**64 - 4096])])
    exact = -np.log(-np.log((w >> np.uint64(11)) * 2.0**-53))
    near("the noise in float32 is within 2^-21 (1 + |g|) of serve's", gumbel(w), exact, 2.0**-21, 1 + np.abs(exact))
    for model, (V, n) in enumerate(((262144, 8), (4096, 2), (4001, 8), (70, 1)), 1):
        plain = floats(n, V, lo=-2, hi=2)
        plain[:, ::7] = values(n, (V + 6) // 7, lo=-2, hi=2)  # BF16 values: many are equal
        plain[:, 5::9] = -np.inf
        logits = dev((n, V))
        for T, k, p, tie in (1, 0, 1, False), (0.31, 0, 1, True), (1.9, 0, 1, True), (1, 1, 1, False), (0.7, 40, 0.9, False), (1.3, 128, 1, False):
            if k >= V:
                continue  # (the Sampler takes only a top_k below the number of tokens)
            seed, choice, at = int(rng.integers(0, 2**64, dtype=np.uint64)), int(rng.integers(0, 4)), rng.integers(0, 2**40, n)
            u, g = map(np.stack, zip(*(noise(seed, choice, int(t), V) for t in at)))
            logits.np[...] = plain
            if tie:  # some 3000 tokens whose scores are as near to each other as the bounds are wide
                some = np.arange(0, V, max(V // 3000, 1))
                logits.np[:, some] = T * (60 - g[:, some].astype(np.float64)) * (1 + rng.uniform(-(2.0**-14), 2.0**-14, (n, len(some))))
            what = f"T {T}" + (f", top_k {k}" if k else "") + (f", top_p {p}" if p < 1 else "") + (", scores that nearly tie" if tie else "")
            print(f"     {V} tokens at {n} positions, {what}")
            got = candidates(model, logits, at, T, k, seed, choice)
            want = [expected(logits.np[j], g[j], T, k) for j in range(n)]
            same("sampling: the candidates", np.concatenate([c[0] for c in got]), np.concatenate(want).astype(np.int32))
            same("  their logits", np.concatenate([c[1] for c in got]), np.concatenate([logits.np[j, v] for j, v in enumerate(want)]))
            same("  their noise", np.concatenate([c[2] for c in got]), np.concatenate([u[j, v] for j, v in enumerate(want)]))
            s = serve.Sampler(T, k, p, seed, choice)
            picks = [(s.pick_from(*c), s.pick(y, int(t)), s.pick_all(y, int(t))) for c, y, t in zip(got, logits.np, at)]
            say("  serve's Sampler picks the same token among them", all(a == b == c for a, b, c in picks), f"{[c[0] for c in picks]}")

tests(globals())
