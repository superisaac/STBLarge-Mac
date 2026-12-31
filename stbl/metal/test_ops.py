"""The shared kernels on Metal (metal/ops/*.metal; docs/metal.md, Phase 3 item 1): every entry point against the same arithmetic in numpy,
bit for bit, and beside it the formula in double; and the sampler of core/sample.cu against serve.py's (step 4.1).
  python3 stbl/metal/test_ops.py [NAME...]    all tests, or those whose names begin so
"""
from harness import *


def test_gemv():
    for r, k, ns in ((1, 32, (1, 8)), (3, 96, (1, 2, 3)), (6, 416, range(1, 9)), (72, 3072, range(1, 9)), (130, 768, range(1, 9)), (18528, 64, (1, 3)),
                     (7, 12288, (1, 5))):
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
    # each few rows with their own part of the columns (in groups of 3 or 6 the threads of a quad have different ones)
    for k, group in (64, 8), (416, 4), (416, 3), (64, 6):
        parts = (44 + group - 1) // group
        w, x = take_back(values(44, k)), twice(values(2 * parts, k)).reshape(2, parts * k)
        y = room((2, 44))
        lib.stbl_gemv_bf16_n(y, dev(bf16(w)), dev(x), parts * k, 44, k, 0, group, 2, None)
        sync()
        same(f"gemv_bf16_n, {k} values, groups of {group} rows", y, np.concatenate([dots(w[g * group :][:group], x[:, g * k :][:, :k]) for g in range(parts)], 1))
    say("gemv_multi leaves the launches to its caller", lib.stbl_gemv_multi(0, 2, None, None, None, None, None, None, 64, 64, 1, None) == 0)


def test_strided():
    """The prefill's products: any number of columns, which lie apart in x and in y"""
    for r, k, n, group in ((130, 3072, 37, 0), (512, 96, 256, 0), (3, 64, 6, 0), (1, 32, 1, 0), (44, 64, 11, 8), (45, 416, 9, 0), (45, 416, 17, 6)):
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


def test_matrices():
    n = lib.mtl_matrices(0, None)
    say("the GPU's matrix functions add as the kernels need it (metal/ops/matrix.h)", n == 0, f"{n} of 98304 elements are others")
    n = lib.mtl_matrices(1, None)
    say("  and the comparison sees another order", n > 98304 // 8, f"{n} are others")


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
    h = room(3072)
    lib.stbl_embed_dev(h, dev(table), dev(np.int32([4])), 3072, None)
    sync()
    same("embed_dev, the row of a token in device memory", h, f32(table[4]))
    codes = np.arange(65536, dtype=np.uint16)
    codes = codes[codes & 0x7F80 != 0x7F80]  # (no NaN)
    for n in 700, len(codes):
        h = room(n)
        lib.stbl_bf16_to_f32_async(h, dev(codes), ctypes.c_size_t(n), None)
        sync()
        same(f"bf16_to_f32_async, {n} values", h, f32(codes[:n]))


def test_act_quant():
    """FP8 activations: values over the whole range of BF16 and of float32, with the largest one of a block at and beside a power of two
    times 448, and blocks of 0"""
    x = np.concatenate([values(300, 32, lo=-120, hi=120), floats(300, 32), np.zeros((2, 32), np.float32)])
    x[:200, 3] = 448 * np.exp2(np.arange(-100, 100)).astype(np.float32)
    x[:200, 4:] = np.minimum(np.abs(x[:200, 4:]), np.abs(x[:200, 3:4])) * np.sign(x[:200, 4:])
    x[50:150, 3] = np.nextafter(x[50:150, 3], np.float32([0, np.inf])[np.arange(100) % 2])
    amax = np.maximum(np.abs(x).max(1, keepdims=True), np.float32(1e-4))
    s = pow2_ceil(amax * np.float32(1 / 448))
    want = bf16r(E4M3[e4m3(x / s)] * s)
    y, z = room(x.shape), dev(x)
    lib.stbl_act_quant_fp8_to(y, z, x.size, None)
    lib.stbl_act_quant_fp8(z, x.size, None)
    sync()
    same("act_quant_fp8_to", y, want)
    same("act_quant_fp8, in place", z.np, want)


def top2(v, i):
    """The lowest of the indices i of the greatest of the values v, that value, and the greatest of the others"""
    order = np.lexsort((i, -v))
    return int(i[order[0]]), v[order[:2]] if len(v) > 1 else np.append(v, np.float32(-np.inf))


def test_argmax():
    for n in 1, 2, 255, 4001, 262144:
        for what in "distinct values", "many equal", "all -inf but one":
            row, bias = floats(n), floats(n, lo=-3, hi=1)
            if what == "many equal":
                row, bias = np.minimum(np.rint(row), 3), np.rint(bias)
            elif what != "distinct values":
                row[: n - 1] = -np.inf
            out, vals, one, pv, pi, pv2 = room(1, np.int32), room(2), room(1, np.int32), dev(256), dev(256, np.int32), dev(256)
            r, b = dev(row), dev(bias)
            lib.stbl_argmax2_add(out, vals, r, b, n, pv, pi, pv2, None)
            lib.stbl_argmax_add(one, r, b, n, pv, pi, None)
            sync()
            at, two = top2(row + bias, np.arange(n))
            same(f"argmax2_add, {n} values, {what}: the two greatest", vals, two)
            say("  and where", out.np[0] == at == one.np[0], f"{at}")


# ---- the copies of an output head, and its screens


def mx6_of(w):
    """The E2M3 codes nearest to the rows w, ties to even, and the scales, one for each 32 values; what they stand for"""
    b = w.reshape(len(w), -1, 32)
    scale = np.minimum(pow2_ceil(np.maximum(np.abs(b).max(2), np.float32(7.5 * 2.0**-126)) / np.float32(7.5)), np.float32(2.0**113))
    levels = np.concatenate([np.arange(16) / 8, np.arange(8, 16) / 4, np.arange(8, 16) / 2])
    m = np.minimum(np.abs(b) / scale[..., None], 7.5).astype(np.float64)
    above = np.minimum(np.searchsorted(levels, m), 31)
    below = np.maximum(above - 1, 0)
    up, down = levels[above] - m, m - levels[below]
    code = np.where((up < down) | ((up == down) & (above % 2 == 0)), above, below)
    code = code | ((b < 0) & (code > 0)) << 5
    return code.reshape(w.shape), scale, (levels[code & 31] * np.where(code & 32, -1, 1) * scale[..., None]).astype(np.float32).reshape(w.shape)


def mx6_read(q6, rows, k):
    """The codes and scales in a copy, by the places that metal/ops/gemv_mx6.h gives"""
    n = rows * k
    lo, hi = q6[: n // 2].view(np.uint32).reshape(rows, k // 128, 8, 2), q6[n // 2 : n // 4 * 3].view(np.uint32).reshape(rows, k // 128, 8)
    code = np.empty((rows, k // 128, 4, 8, 4), np.int64)
    for u in range(4):
        for e in range(4):
            c = lo[..., u // 2] >> (8 * (u % 2) + 4 * (e // 2) + 16 * (e % 2)) & 15
            h = hi >> (u + 8 * (e // 2) + 16 * (e % 2))
            code[:, :, u, :, e] = c | (h & 1) << 4 | (h >> 4 & 1) << 5
    return code.reshape(rows, k), e8m0(q6[n // 4 * 3 :]).reshape(rows, k // 32)


def head(rows, k):
    """BF16 rows as those of an output head: the values of a block of 32 lie apart by up to a factor of 1000, the blocks by up to 2^20; some
    blocks are 0"""
    w = values(rows, k, lo=-10, hi=0) * np.exp2(rng.integers(-10, 11, (rows, k // 32, 1)).repeat(32, 2)).reshape(rows, k).astype(np.float32)
    w.reshape(-1, 32)[:: 37] = 0
    return w


def bound(name, got, d, a, b, n):
    """|d| + gamma (|a| + |b|) for the rows' roundings n, in double: a bound must not be below it, nor much above"""
    norm = lambda v: np.sqrt((v.astype(np.float64) ** 2).sum(1))
    nu = n * 2.0**-24
    exact = norm(d) + nu / (1 - nu) * (norm(a) + norm(b))
    got = got.np.astype(np.float64)
    say(name, (got >= exact).all() and (got <= exact * (1 + 1e-4) + 2e-16).all(), f"at most {np.max(got / np.maximum(exact, 1e-300)[()]) - 1:.1e} of it more")


def test_mx6():
    for rows, k in (1, 512), (130, 1024), (300, 3072), (9, 128), (0, 256):
        w = take_back(head(rows, k)) if rows else f32(np.arange(1 << 16, dtype=np.uint16).reshape(-1, k))  # every number of BF16
        rows, whole = len(w), rows == 0
        if whole:
            w = flush(np.where(np.isfinite(w), w, 0))  # (the GPU takes subnormal numbers as 0)
        code, scale, q = mx6_of(w)
        dw, q6 = dev(bf16(w)), room(lib.stbl_mx6_bytes(rows, k), np.uint8)
        lib.stbl_quant_mx6(q6, dw, rows, k, None)
        sync()
        got = mx6_read(q6.np, rows, k)
        same(f"quant_mx6, {'every BF16 number' if whole else f'{rows} x {k}'}: the codes", got[0], code)
        same("  the scales", got[1], scale)
        if whole:
            continue
        cb = room(rows)
        lib.stbl_head_bound_mx6(cb, dw, q6, rows, k, None)
        sync()
        bound("head_bound_mx6", cb, w.astype(np.float64) - q, w, q, k // 32 + 5)
        if k % 512:
            say("gemv_mx6_n leaves such rows to its caller", lib.stbl_gemv_mx6_n(cb, q6, dev(8 * k), k, rows, k, 1, None) == 0)
            continue
        x = np.pad(twice(floats(8, k)), ((0, 0), (0, 4)))
        dx, want = dev(x), dots(q, x[:, :k])
        for n in range(1, 9):
            y = room((n, rows))
            say(f"gemv_mx6_n, {rows} x {k}, {n} columns", lib.stbl_gemv_mx6_n(y, q6, dx, k + 4, rows, k, n, None) == 1)
            sync()
            same("  the products", y, want[:n])
        y = room(rows // 64 * 32)
        if y.np.size:
            say("gemv_mx6_v", lib.stbl_gemv_mx6_v(y, q6, dx, y.np.size, rows, k, None) == 1 and lib.stbl_gemv_mx6_v(y, q6, dx, 31, rows, k, None) == 0)
            sync()
            same(f"  the first {y.np.size} rows alone", y, want[0, : y.np.size])


def mxfp4_dots(w, scale, x):
    """[columns][rows]: rows of 32-value blocks w (E2M1) with their scales times each x, in the additions of stbl_gemv_mxfp4_cols_split: 16
    values behind the 16 before them, then the pairs 8, 4, 2 and 1 apart, and the blocks in their order"""
    b, out = w.reshape(len(w), -1, 32), []
    for c in x.reshape(len(x), -1, 32):
        p = fma(c[:, 16:], b[..., 16:], c[:, :16] * b[..., :16])
        for o in (8, 4, 2, 1):
            p = p[..., :o] + p[..., o:]
        out.append(np.add.accumulate(p[..., 0] * scale, 1, np.float32)[:, -1])
    return bf16r(np.stack(out))


def test_mxfp4():
    for rows, k, cols in (1, 32, (1,)), (130, 96, (3, 1, 8)), (300, 3072, (1, 2, 5)), (65, 4096, (8, 4)):
        codes, scales, xs, ys, wants, W, S, X, Y = [], [], [], [], [], [], [], [], []
        for nc in cols:
            c, s = rng.integers(0, 256, (rows, k // 2), np.uint8), rng.integers(115, 125, (rows, k // 32), np.uint8)
            x = twice(floats(nc, k))
            c[1::2, k // 128 * 32 : k // 128 * 64], s[1::2, k // 128 * 2 : k // 128 * 4] = c[1::2, : k // 128 * 32] ^ 0x88, s[1::2, : k // 128 * 2]
            w = FP4[np.stack([c & 15, c >> 4], 2).reshape(rows, k)]
            wants.append(mxfp4_dots(w, e8m0(s), x))
            codes.append(dev(c)), scales.append(dev(s)), xs.append(dev(x)), ys.append(room((nc, rows)))
            W, S = W + [codes[-1].ptr], S + [scales[-1].ptr]
            X, Y = X + [xs[-1].at(i) if i < nc else None for i in range(8)], Y + [ys[-1].at(i) if i < nc else None for i in range(8)]
        lists = [(ctypes.c_void_p * len(v))(*v) for v in (W, S, X, Y)]
        lib.stbl_gemv_mxfp4_cols_split(lists[0], lists[1], (ctypes.c_int * len(cols))(*cols), lists[2], lists[3], len(cols), rows, k, None)
        sync()
        for nc, y, want in zip(cols, ys, wants):
            same(f"gemv_mxfp4_cols_split, {rows} x {k}, {nc} columns", y, want)


def test_norm():
    for k in 32, 512, 3072:
        x = np.concatenate([floats(5, k), np.zeros((1, k), np.float32)])
        out = room(6)
        lib.stbl_norm_ru(out, dev(x), 6, k, None)
        sync()
        exact, got = np.sqrt((x.astype(np.float64) ** 2).sum(1)), out.np.astype(np.float64)
        say(f"norm_ru, {k} values", (got >= exact).all() and (got <= exact * (1 + 1e-5) + 2e-16).all())


def test_head_screen():
    """The rows that may be the greatest, and which one is, against all the rows"""
    rows, k, cap = 20000, 512, 4096
    w = values(rows, k, lo=-6, hi=-3)
    w[rows // 2 :] = w[: rows // 2]  # each logit twice
    w[:50] += bf16r(floats(k, lo=-9, hi=-7))  # and some that are near to each other
    w = bf16r(w)
    q = mx6_of(w)[2]
    x = floats(8, k, lo=-2, hi=2)
    x[5] = w[7] * 60  # a clear winner
    for j, r in (6, 11), (7, 12000):  # the difference of a row and its copy: |y - z| is all that the bound allows
        x[j] = (w[r] - q[r]) * 1000
    dw, dx, q6, cb = dev(bf16(w)), dev(x), dev(lib.stbl_mx6_bytes(rows, k), np.uint8), dev(rows)
    y, z, xn = dev((8, rows)), dev((8, rows)), dev(8)
    lib.stbl_quant_mx6(q6, dw, rows, k, None), lib.stbl_head_bound_mx6(cb, dw, q6, rows, k, None), lib.stbl_norm_ru(xn, dx, 8, k, None)
    lib.stbl_gemv_bf16_n(y, dw, dx, k, rows, k, 0, 0, 8, None), lib.stbl_gemv_mx6_n(z, q6, dx, k, rows, k, 8, None)
    sync()
    part = np.abs(y.np.astype(np.float64) - z.np) / (cb.np.astype(np.float64) * xn.np[:, None])
    say("each logit lies within the bound around the copy's score", part.max() <= 1, f"at most {part.max():.4f} of it away; {part[6, 11]:.4f} at the row whose own error x is")
    # the ends of the bounds as the kernels round them
    ends = [fma(s * cb.np, xn.np[:, None], z.np) for s in (np.float32(-1), np.float32(1))]
    ends = [e + s * (np.abs(e) * np.float32(2.0**-20) + np.float32(1e-30)) for e, s in zip(ends, np.float32([-1, 1]))]
    want = [np.flatnonzero(ends[1][j] >= ends[0][j].max()) for j in range(8)]
    for n in 1, 3, 8:
        scr, out = dev(lib.stbl_head_screen_scratch(n, cap), np.uint8), room((n, 4), np.int32)
        lib.stbl_head_screen(out, z, cb, dw, dx, rows, k, n, cap, scr, None)
        sync()
        best = y.np[:n].argmax(1)  # (the first of equal ones)
        top = np.stack([best, [len(c) for c in want[:n]], y.np[np.arange(n), best].view(np.int32), np.zeros(n)], 1).astype(np.int32)
        same(f"head_screen, {n} positions, {[len(c) for c in want[:n]]} candidates of {rows}: the greatest, their number, its logit", out, top)
    count, cand, val = (ctypes.c_void_p() for _ in range(3))
    lib.stbl_head_screen_sel(z, cb, dx, rows, k, 8, cap, scr, None, *(ctypes.byref(p) for p in (count, cand, val)))
    lib.stbl_head_screen_fin(out, val, dw, dx, k, cand, cand, count, 8, cap, None)
    sync()
    at = lambda p, dtype, size: np.frombuffer(scr.np.tobytes(), dtype, size, p.value - scr.ptr)
    cand, val = at(cand, np.int32, 8 * cap).reshape(8, cap), at(val, np.float32, 8 * cap).reshape(8, cap)
    say("head_screen_sel: the candidates", all(sorted(cand[j, : len(want[j])]) == want[j].tolist() for j in range(8)))
    same("head_screen_fin: their logits", np.concatenate([val[j, : len(c)] for j, c in enumerate(want)]), np.concatenate([y.np[j, cand[j, : len(c)]] for j, c in enumerate(want)]))
    lib.stbl_head_screen(out, z, cb, dw, dx, rows, k, 8, 2, scr, None)
    sync()
    say("with room for 2 candidates: their number, and a greatest one only where they fit",
        all(o[1] == len(c) and (o[0] == t if len(c) <= 2 else o[0] == 0x7FFFFFFF) for o, c, t in zip(out.np, want, y.np.argmax(1))))
    # made-up scores: the greatest lower end in the last of the parts, and rows that both of its and their own spare 2^-20 make candidates
    n = 16384
    z, cb = dev(np.full((1, n), 0.5, np.float32)), dev(np.zeros(n, np.float32))
    z.np[0, -1], z.np[0, 1000:4000], z.np[0, 5000:6000] = 1, 1 - 1.5 * 2.0**-20, 1 - 2.5 * 2.0**-20
    lib.stbl_head_screen(out, z, cb, dw, dx, n, k, 1, cap, scr, None)
    sync()
    near = np.r_[1000:4000, n - 1]
    say(f"{len(near)} candidates by the spare room alone", out.np[0, 1] == len(near) and out.np[0, 0] == near[y.np[0, near].argmax()], f"{out.np[0, 1]}")


def test_draft_screen():
    """The drafts' head: its MXFP4 copy, and the two greatest scores by the screen against all the scores"""
    rows, k, cap = 20000, 512, 4096
    w = values(rows, k, lo=-9, hi=-3)
    w.reshape(-1, 32)[::37] = 0
    w[rows // 2 :] = w[: rows // 2]
    w[16300:16302] = values(1, k, lo=-6, hi=-3)
    dw, q6, codes, s4, cb = dev(bf16(w)), dev(lib.stbl_mx6_bytes(rows, k), np.uint8), room((rows, k // 2), np.uint8), room((rows, k // 32), np.uint8), room(rows)
    lib.stbl_quant_mx6(q6, dw, rows, k, None), lib.stbl_quant_mx4(codes, s4, q6, None, rows, k, None), lib.stbl_ds_bound(cb, q6, None, codes, s4, rows, k, None)
    sync()
    q = mx6_of(w)[2]
    b = q.reshape(rows, -1, 32)
    scale = pow2_ceil(np.maximum(np.abs(b).max(2), np.float32(6 * 2.0**-126)) * np.float32(1 / 6))
    m = np.minimum(np.abs(b) / scale[..., None], 6)
    m = np.where(m < 2, np.rint(m * 2) / 2, np.where(m < 4, np.rint(m), np.rint(m / 2) * 2))
    c = np.searchsorted(FP4[:8], m) | ((b < 0) & (m > 0)) << 3
    same("quant_mx4: the codes", codes, (c[..., ::2] | c[..., 1::2] << 4).astype(np.uint8).reshape(rows, -1))
    same("  the scales", e8m0(s4.np), scale)
    v = (FP4[c] * scale[..., None]).reshape(rows, k)
    bound("ds_bound", cb, q.astype(np.float64) - v, q, v, k // 32 + 8)
    x = floats(6, k, lo=-2, hi=2)
    x[3] = 0  # every score is the bias
    x[4] = w[16300] * 60  # two clear winners, which one block of a kernel sees
    x[5] = (q[11] - v[11]) * 1000  # the difference of a row and its copy: their scores differ by all that the bound allows
    dx, xn, bias = dev(x), dev(6), dev(floats(rows, lo=-4, hi=0))
    bias.np[rows // 2 :] = bias.np[: rows // 2]
    lib.stbl_norm_ru(xn, dx, 6, k, None)
    one = ctypes.c_void_p * 1
    for j in range(6):
        for n, share in (rows, 0.1), (rows, 0.0), (rows, 1.0), (6400, 0.1):
            a, full, out, vals, count, scr = dev(n), dev(n), room(1, np.int32), room(2), room(1, np.int32), dev(lib.stbl_ds_screen_scratch(cap), np.uint8)
            lib.stbl_gemv_mxfp4_cols_split(one(codes.ptr), one(s4.ptr), (ctypes.c_int * 1)(1), one(dx.at(j)), one(a.ptr), 1, n, k, None)
            lib.stbl_gemv_mx6_v(full, q6, dx.at(j), n, rows, k, None)
            if n == rows:
                lib.stbl_ds_screen(out, vals, count, a, bias, cb, q6, None, dx.at(j), xn.at(j), share, n, k, cap, scr, None)
            else:
                lib.stbl_ds_screen_v(out, vals, count, a, bias, cb, q6, dx.at(j), xn.at(j), share, n, rows, k, cap, scr, None)
            sync()
            X, s, S = np.float32(share) * xn.np[j], a.np + bias.np[:n], full.np + bias.np[:n]
            if share == 1:
                part = np.abs(a.np.astype(np.float64) - full.np) / np.maximum(cb.np[:n].astype(np.float64) * xn.np[j], 1e-30)
                say(f"column {j}: the scores of the copies differ by at most the bound", part.max() <= (1.01 if j == 5 else 1), f"{part.max():.4f} of it")
            cand = np.flatnonzero(fma(cb.np[:n], X, s) >= np.sort(fma(-cb.np[:n], X, s))[-2])
            what = f"ds_screen, column {j}, {n} rows, a window of {share} of the bound: {len(cand)} candidates"
            if len(cand) > cap:
                say(what + ", too many", count.np[0] == len(cand))
                continue
            at, two = top2(S[cand], cand)
            say(what, count.np[0] == len(cand) and out.np[0] == at, f"token {at}")
            same("  the two greatest scores", vals, two)
            if share == 1:
                say("  they are those of all the rows", (at, *two) == (S.argmax(), *top2(S, np.arange(n))[1]))


def test_leaf():
    """The runner-up of a draft (core/leaf.cu): the token with the second-greatest score, from the scores and from a screen's candidates"""
    leaf, V, cap = lib.stbl_leaf_new(1.0, 0, 0, 8, None), 5000, 4096
    row, bias = dev(floats(V)), dev(floats(V))
    for what, k in (("distinct scores", 0), ("the second score three times", 1), ("the greatest score twice", 2)):
        s = row.np + bias.np
        order = np.argsort(-s)
        if k:
            for r in order[2:4] if k == 1 else order[1:2]:
                row.np[r], bias.np[r] = row.np[order[1 if k == 1 else 0]], bias.np[order[1 if k == 1 else 0]]
            s = row.np + bias.np
        at, two = top2(s, np.arange(V))
        want = min(r for r in np.flatnonzero(s == two[1]) if r != at)
        cand = np.sort(rng.choice(np.flatnonzero(s < two[1]), 700, False))
        cand = rng.permutation(np.concatenate([cand, np.flatnonzero(s >= two[1])])).astype(np.int32)
        scr, ids, top, cnt = dev(2 * 64 + 2 * cap), dev(np.int32([at])), dev(two), dev(np.int32([len(cand)]))
        scr.np[128 : 128 + len(cand)] = s[cand]
        scr.np[128 + cap : 128 + cap + len(cand)] = cand.view(np.float32)
        for exact in 1, 0:
            lib.stbl_leaf_round(leaf, 100)
            lib.stbl_leaf_note(leaf, 0, 0.5, float(two[0] - two[1]))
            lib.stbl_leaf_id2(leaf, 0, exact, row, bias, V, scr, cap, cnt, top, ids, None)
            hung = lib.stbl_leaf_choose(leaf, 1, 1e9, 1, 0.0, 1.0, None)
            got = [ctypes.c_int() for _ in range(4)]
            lib.stbl_leaf_get(leaf, *(ctypes.byref(g) for g in got))
            say(f"leaf: {what}, from {'all the scores' if exact else 'the candidates'}", hung == 1 and got[2].value == want, f"token {got[2].value}")
    sizes = [int(n) for n in rng.integers(1, 40000, 130)]
    src, dst = [dev(floats(n)) for n in sizes], [room(n) for n in sizes]
    pointers = lambda v: (ctypes.c_void_p * len(v))(*(m.ptr for m in v))
    lib.stbl_leaf_copy(leaf, pointers(dst), pointers(src), (ctypes.c_size_t * len(sizes))(*sizes), len(sizes), None)
    sync()
    say(f"leaf_copy, {len(sizes)} rows", all((d.np == s.np).all() and all((m == 0xA5).all() for m in d.margins) for d, s in zip(dst, src)))
    lib.stbl_leaf_free(leaf)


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
