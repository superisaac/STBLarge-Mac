"""The shared kernels on Metal (metal/ops/*.metal; docs/metal.md, Phase 3 item 1): every entry point against the same arithmetic in numpy,
bit for bit, and beside it the formula in double.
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


tests(globals())
