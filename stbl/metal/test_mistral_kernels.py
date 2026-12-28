"""NemoChonk-Nano's kernels on Metal (models/mistral_large5/*.metal; docs/metal.md, Phase 3 item 1): every entry point against the same
arithmetic in numpy, bit for bit, and beside it the formula in double, within what the roundings of the result allow.
  python3 stbl/metal/test_mistral_kernels.py [NAME...]    all tests, or those whose names begin so
"""
from harness import *

D = 3072  # the model's width
F3 = struct("Ml5F3", [("v", ctypes.c_float * 3)])
XArgs = struct("Ml5XArgs", [("w", ctypes.c_uint64 * 16), ("s", ctypes.c_uint64 * 16), ("nc", ctypes.c_int * 16), ("x", ctypes.c_uint64 * 128),
                            ("y", ctypes.c_uint64 * 128)])
SumW = struct("Ml5SumW", [("w", ctypes.c_float * 128)])
XpfArgs = struct("Ml5XpfArgs", [("w", ctypes.c_uint64 * 64), ("s", ctypes.c_uint64 * 64), ("q0", ctypes.c_int * 64), ("cnt", ctypes.c_int * 64),
                                ("x", ctypes.c_uint64), ("xrow", ctypes.c_uint64), ("ldx", ctypes.c_int), ("y", ctypes.c_uint64), ("ldy", ctypes.c_int)])
HALF = 2.0**-8 * 1.0001  # half a unit of BF16, relative, and the float32 arithmetic before the rounding
TINY = 2.0**-126 / HALF  # with it as the least scale an error of 2^-126 is allowed: smaller results are 0


def rows(n, d):
    """n rows of BF16 values. Of five in a row the first is an ordinary one, then come zeros, a single value, numbers whose squares are
    large, and numbers whose squares are 0 to the GPU."""
    x = values(n, d)
    x[1::5] = 0
    x[2::5, np.arange(d) != d // 2] = 0
    x[3::5] *= np.float32(2.0**40)
    x[4::5] *= np.float32(2.0**-70)
    return x


def middles(*shape):
    """Numbers of 1 to 256 in the middle of two BF16 values. A result that comes beside one shows the last bit of the arithmetic before
    the rounding to BF16, which hides it in all but one of 65,536 others."""
    return np.ldexp(rng.integers(128, 256, shape) + 0.5, rng.integers(-7, 1, shape))


def column(k):
    """A row of float32 values of which every third is full, and the others are 0 but for the 12 values of one thread, whose additions
    then make the sum of the squares."""
    x = np.zeros((1, D), np.float32)
    at = slice(None) if k % 3 == 0 else slice(int(rng.integers(256)), None, 256)
    x[:, at] = floats(*x[:, at].shape, lo=-2)
    return x


def f3(v):
    return F3((ctypes.c_float * 3)(*map(float, v)))


def threads(x, n=256):
    """x with zeros behind each row, up to a multiple of n values"""
    return np.concatenate([x, np.zeros(x.shape[:-1] + (-x.shape[-1] % n,), np.float32)], -1)


def bf16r64(x):
    """float64 x rounded to 8 bits, ties to even"""
    m, e = np.frexp(x)
    return np.ldexp(np.rint(m * 256), e - 8)


# ---- MXFP8 blocks ----


def mx_exp(b):
    """The exponent of each block of 32 (the last axis): amax / 448, rounded up to a power of two by its bits"""
    u = flush(np.abs(b).max(-1) / np.float32(448)).view(np.uint32).astype(np.int64)
    return np.minimum((u >> 23) + (u & 0x7FFFFF != 0), 254)


def mx_qdq(v):
    b = v.reshape(-1, 32)
    e = mx_exp(b)[:, None]
    q = E4M3[e4m3(flush(b).astype(np.float64) * 2.0 ** (127 - e))]
    return flush(np.where(e == 0, np.copysign(0, b), q * 2.0 ** (e - 127)).astype(np.float32)).reshape(v.shape)


def blocks():
    """Blocks of 32 values: magnitudes over the whole range of BF16, amax at and beside 448 times a power of two, ties, zeros of both signs"""
    b = values(6000, 32, lo=-12, hi=0) * np.exp2(rng.integers(-110, 120, (6000, 1))).astype(np.float32)
    s = np.exp2(np.arange(-100, 100)).astype(np.float32)[:, None]
    edge = values(600, 32, lo=-14, hi=8)
    edge[:, 7] = np.repeat(np.float32([448, 446, 450]), 200)
    ties = np.float32([448] + [(m + 0.5) * 2.0**k for k in range(-9, 6) for m in (8, 11)] + [-0.0])[None] * s
    few = np.zeros((64, 32), np.float32)
    few[np.arange(64), np.arange(64) % 32] = np.where(np.arange(64) < 32, 1, -3)
    return np.concatenate([b, edge * np.tile(s, (3, 1)), ties, np.zeros((2, 32), np.float32), np.full((1, 32), -0.0, np.float32), few,
                           values(64, 32) * np.float32(2.0**-126)]).astype(np.float32)


def test_qdq():
    v = blocks()
    x = (rng.standard_normal((500, 32)) * 3).astype(np.float32)
    x[:200, 9] = np.nextafter(np.float32(448), np.float32([0, 1000]))[np.arange(200) % 2] * np.exp2(np.arange(-100, 100)).astype(np.float32)
    for name, v in (("blocks", v), ("one block", v[:1]), ("float32 values", x)):
        out = room(v.shape)
        lib.stbl_ml5_qdq(out, dev(v), v.size, None)
        sync()
        same(f"qdq, {name}", out, mx_qdq(v))
    near("qdq in double: within half a step of E4M3 at the block's exponent", out.np, v, 1.0001 * 16, 2.0 ** (mx_exp(v) - 127.0)[:, None])


def test_weight():
    # every BF16 code, in blocks with scales of 2^-24 to 2^7
    w = np.arange(65536, dtype=np.uint16).reshape(64, 1024)
    qs = np.exp2(rng.integers(-24, 8, (64, 32))).astype(np.float32)
    s, x = np.repeat(qs, 32, 1), f32(w)
    d = room(w.shape, np.uint16)
    d.np[...] = w
    lib.stbl_ml5_mx_weight(d, dev(qs), 64, 1024, None)
    sync()
    with np.errstate(invalid="ignore", over="ignore"):
        code = np.where(np.isnan(x), 0xFE, e4m3(flush(x) / s))  # (CUDA's fmaxf makes -448 of a NaN)
    served = bf16(E4M3[code] * s)
    same("mx_weight, all BF16 codes", d, served)
    codes, exps = room(w.shape, np.uint8), room(qs.shape, np.uint8)
    bad = lib.stbl_ml5_mx_pack(codes, exps, d, dev(qs), 64, 1024, None)
    say("mx_pack: every served value is a code times the scale", bad == 0, bad)
    same("mx_pack, codes", codes, code.astype(np.uint8))
    same("mx_pack, exponents", exps, (qs.view(np.uint32) >> 23).astype(np.uint8))
    same("mx_pack, code x 2^e", bf16(E4M3[codes.np] * np.repeat(e8m0(exps.np), 32, 1)), served)
    # as the checkpoint's own values: the ones that are no code times the scale are counted
    bad = lib.stbl_ml5_mx_pack(codes, exps, dev(w), dev(qs), 64, 1024, None)
    x[np.isnan(x)] = 1e30
    say("mx_pack counts the values that are not", bad == (w != served).sum() and bad > 1000, f"{bad} of {w.size}")
    for r, k in ((1, 32), (5, 96)):  # fewer values than threads
        d, e = room((r, k), np.uint8), room((r, k // 32), np.uint8)
        bad = lib.stbl_ml5_mx_pack(d, e, dev(bf16(np.full((r, k), 1.5))), dev(np.ones((r, k // 32), np.float32)), r, k, None)
        same(f"mx_pack, {r} x {k}", d, np.full((r, k), 0x3C, np.uint8))
    for e in 246, 247:  # the products take scales of up to 2^119 (mxfp8x4 in metal/ops/common.h); with a larger one the engine is to keep the BF16 weights
        s = np.full((2, 3), 2.0 ** (e - 127), np.float32)
        bad = lib.stbl_ml5_mx_pack(room((2, 96), np.uint8), room((2, 3), np.uint8), dev(bf16(np.repeat(s, 32, 1) * 1.5)), dev(s), 2, 96, None)
        say(f"mx_pack, scales of 2^{e - 127}", bad == (0 if e == 246 else 192), f"{bad} of 192 values not given back")


def mx_matrix(r, k):
    """The codes and exponents of an MXFP8 matrix, whose rows can take back what they add (harness.take_back), and its values"""
    codes = rng.integers(0, 256, (r, k), np.uint8)
    codes[codes & 127 == 127] = 5  # (no NaN)
    half = k // 64
    exps = np.concatenate([rng.integers(100, 135, (r, half), np.uint8)] * 2 + [rng.integers(100, 135, (r, k // 32 - 2 * half), np.uint8)], 1)
    take_back(codes, lambda c: c ^ 128)
    return codes, exps, E4M3[codes] * np.repeat(e8m0(exps), 32, 1)


def test_products():
    for r, k, ns in ((1, 32, (1, 8)), (5, 96, (1, 2, 3)), (6, 224, range(1, 9)), (72, 3072, range(1, 9)), (130, 4096, (1, 4)), (3072, 64, (1, 2))):
        codes, exps, w = mx_matrix(r, k)
        x = twice(mx_qdq(values(8, k)) if r % 2 else floats(8, k))  # (the model's are MXFP8)
        dc, de, dw, dx = dev(codes), dev(exps), dev(bf16(w)), dev(x)
        want = bf16r(dots(w, x))
        for n in ns:
            y, s, b = room((n, r)), room((n, r)), room((n, r))
            lib.stbl_ml5_mx_gemv(y, dc, de, dx, r, k, n, None)
            lib.stbl_ml5_mx_gemv_strided(s, dc, de, dx, r, k, n, None)
            lib.stbl_gemv_bf16_n(b, dw, dx, k, r, k, 1, 0, n, None)
            sync()
            same(f"mx_gemv, {r} x {k}, {n} columns", y, want[:n])
            same("  strided", s, want[:n])
            same("  on the BF16 matrix of the same values", b, want[:n])
        product("  in double", y, w, x[:n], 1 + HALF)
    # the prefill's: any number of columns, which lie apart in x and in y
    for r, k, n in ((130, 3072, 37), (512, 96, 256), (20, 64, 6), (1, 32, 1)):
        codes, exps, w = mx_matrix(r, k)
        x = np.concatenate([twice(floats(n, k)), np.full((n, 32), 1e3, np.float32)], 1)
        y, b = room((n, r + 3)), room((n, r + 3))
        want = y.np.copy()
        want[:, :r] = bf16r(dots(w, x[:, :k]))
        lib.stbl_ml5_mx_gemm_pf(y, dev(codes), dev(exps), dev(x), k + 32, r + 3, r, k, n, None)
        lib.stbl_ml5_gemm_pf(b, dev(bf16(w)), dev(x), k + 32, r + 3, r, k, n, None)
        sync()
        same(f"mx_gemm_pf, {r} x {k}, {n} columns", y, want)
        same("  gemm_pf on the BF16 matrix of the same values", b, want)


def clean(m):
    say("  nothing beside the copies' room", all((a == 0xA5).all() for a in m.margins))


def test_gemm_mat():
    """The prefill's products on SIMD-group matrices, with room for the copies of the columns and of some tiles of 32 rows at a time"""
    for r, k, n, tiles in ((132, 3072, 89, 5), (64, 256, 268, 1), (33, 768, 64, 1), (100, 1024, 104, 3), (1, 256, 67, 1), (40, 6144, 83, 9), (33, 768, 48, 1)):
        codes, exps, w = mx_matrix(r, k)
        x, (a, b) = twice(floats(n, k)), paired()
        x.reshape(n, -1, 32)[..., b] = x.reshape(n, -1, 32)[..., a]
        exps[::4] = 120  # (sums of about one size)
        codes.reshape(r, -1, 32)[::4, :, b] = codes.reshape(r, -1, 32)[::4, :, a] ^ 128
        w = E4M3[codes] * np.repeat(e8m0(exps), 32, 1)
        want = np.full((n, r + 3), room(1).np[0])
        want[:, :r] = bf16r(dots(w, x))
        x = np.concatenate([x, np.full((n, 32), 1e3, np.float32)], 1)
        copies = room(((n + 7) // 8 * 8 * k * 4 + tiles * 64 * k,), np.uint8)
        for name, weights in (("MXFP8", (dev(codes), dev(exps))), ("BF16", (dev(bf16(w)), None)))[: 1 + (n >= 64)]:
            y = room((n, r + 3))
            did = lib.stbl_ml5_gemm_mat(y, *weights, dev(x), k + 32, r + 3, r, k, n, copies, copies.np.size, None)
            sync()
            say(f"gemm_mat, {name}, {r} x {k}, {n} columns, {tiles * 32} rows at a time", did == 1)
            same("  the outputs", y, want)
            clean(copies)
        product("  in double", y.np[:, :r], w, x[:, :k], 1 + HALF)
    w, x, y, copies = dev(np.zeros((32, 512), np.uint16)), dev((64, 512)), room((64, 32)), room((64 * 256 * 4 + 64 * 256,), np.uint8)
    for name, e, k, n, short in (("63 columns", None, 256, 63, 0), ("47 of MXFP8 weights", w, 256, 47, 0), ("rows of 96 values", None, 96, 64, 0),
                                 ("a byte of room too few", None, 256, 64, 1)):
        say(f"gemm_mat, {name}: left to the other kernels", lib.stbl_ml5_gemm_mat(y, w, e, x, k, 32, 32, k, n, copies, copies.np.size - short, None) == 0)
    sync()
    same("  which find the output as it was", y, np.full((64, 32), room(1).np[0]))


def test_act():
    for inter, cnt, more in ((4096, 3, 4096), (32, 1, 0), (96, 5, 32)):
        h = rows(cnt, inter + more)
        h[0, : inter // 2] = np.linspace(-20, 90, inter // 2, dtype=np.float32)
        t = np.maximum(16 * tanhf(flush(h[:, :inter]) * np.float32(0.0625)), 0)
        a = bf16r(flush(t * t))
        for q in (0, 1):
            out = room((cnt, inter + 64))
            want = out.np.copy()
            lib.stbl_ml5_act(out, inter + 64, dev(h), inter + more, inter, cnt, q, None)
            sync()
            want[:, :inter] = mx_qdq(a) if q else a
            same(f"act, {cnt} x {inter}{', quantized' if q else ''}", out, want)
            if not q:
                x = flush(h[:, :inter]).astype(np.float64)
                near("  in double", out.np[:, :inter], np.maximum(16 * np.tanh(x / 16), 0) ** 2, HALF, np.maximum(np.tanh(np.abs(x) / 16) ** 2 * 256, TINY))
    h = (16 * np.arctanh(np.sqrt(np.minimum(middles(5, 4096), 250.5)) / 16)).astype(np.float32)
    t, out = 16 * tanhf(h * np.float32(0.0625)), room(h.shape)
    lib.stbl_ml5_act(out, 4096, dev(h), 4096, 4096, 5, 0, None)
    sync()
    same("act, to the last bit", out, bf16r(t * t))


# ---- Gated DeltaProduct ----

H, K, V, C = 24, 128, 64, 16896  # heads, the width of a key and of a value; the convolution's channels (q | k | v)
VALS, DECAY, REC = 3 * K, 3 * (K + V), 3 * (K + V) + 4  # a head's record: 3 keys, 3 values, the decay, 3 betas


def silu(x):
    return flush(x / (1 + expf(-x)))


def silu_inverse(y):
    """x with silu(x) = y >= 1, in double"""
    x = y
    for _ in range(80):
        x = y * (1 + np.exp(-x))
    return x


def words(*v):
    return dev(np.array(v, np.int32))


def test_gdp_conv():
    ldg = C + 32
    g, w = values(80, ldg, lo=-4, hi=2), values(C, 4, lo=-3, hi=1)
    dw, ring = dev(w), room((16, C))
    ring.np[...] = 1e3  # (so that a read of a row that nobody wrote shows)

    def x(q):
        return g[q, :C] if q >= 0 else np.zeros(C, np.float32)

    def conv(p, taps=4):
        a = flush(x(p - 3) * w[:, 0])
        for t in range(1, taps):
            a = flush(a + flush(x(p - 3 + t) * w[:, t]))
        return a

    p = 0
    for n in (1, 1, 2, 3, 8, 1, 40, 4, 1):
        out = room((n, C))
        lib.stbl_ml5_gdp_conv(out, ring, dev(g[p : p + n]), ldg, dw, words(p, 9, 9), C, 16, n, None)
        sync()
        same(f"gdp_conv, positions {p} to {p + n - 1}", out, np.stack([bf16r(silu(conv(q))) for q in range(p, p + n)]))
        terms = np.stack([np.stack([x(q - 3 + t).astype(np.float64) * w[:, t] for t in range(4)]) for q in range(p, p + n)])
        a = terms.sum(1)
        want = a / (1 + np.exp(-a))
        near("  in double", out, want, 1, HALF * np.abs(want) + 2.0**-20 * np.abs(terms).sum(1) + 1e-37)
        p += n
    last = np.zeros((16, C), np.float32)
    for q in range(p - 16, p):
        last[q % 16] = g[q, :C]
    same("  the ring holds the last 16 positions", ring, last)
    g[p, :C] = (silu_inverse(middles(C)) - conv(p, 3)) / w[:, 3]
    out = room((1, C))
    lib.stbl_ml5_gdp_conv(out, ring, dev(g[p : p + 1]), ldg, dw, words(p, 0, 0), C, 16, 1, None)
    sync()
    same("gdp_conv, to the last bit", out, bf16r(silu(conv(p)))[None])


def unit(x):
    return flush(x / np.sqrt(block_sum(flush(x * x)) + np.float32(1e-6))[..., None])


def records(conv, ab, A_log, dt_bias):
    """The records [n][H][REC] and the scaled queries [n][H][K] of n positions"""
    n = len(conv)
    q, k, v = conv[:, : H * K].reshape(n, H, K), conv[:, H * K : 4 * H * K].reshape(n, H, 3, K), conv[:, 4 * H * K :].reshape(n, H, 3 * V)
    x = ab[:, :H] + dt_bias
    decay = expf(-expf(A_log) * np.where(x > 20, x, log1pf(expf(np.minimum(x, 20)))))
    betas = flush(1 / (1 + expf(-ab[:, H : 4 * H].reshape(n, H, 3))))
    return np.concatenate([unit(k).reshape(n, H, 3 * K), v, decay[..., None], betas], 2), flush(unit(q) * np.float32(0.08838834764831845))


def some_records(n):
    return records(values(n, C, lo=-6, hi=2), values(n, 4 * H, lo=-3, hi=2), *rng.uniform((-1, -4), (0, 1), (H, 2)).astype(np.float32).T)


def test_gdp_prep():
    n, ldg = 5, 4 * H + 32
    conv = np.concatenate([rows(n * 4 * H, K).reshape(n, -1), values(n, 3 * H * V)], 1)
    ab, A_log, dt_bias = values(n, ldg, lo=-4, hi=4), rng.uniform(-1, 2, H).astype(np.float32), rng.uniform(-5, 5, H).astype(np.float32)
    ab[0, :H] = np.linspace(-120, 60, H)
    ab[1, H : 4 * H] = np.linspace(-120, 120, 3 * H)
    want, want_q = records(conv, ab, A_log, dt_bias)
    for par in (0, 1):
        rec, qn = (room((n, H, REC)), room((n, H, REC))), room((n, H, K))
        rest = rec[par].np.copy()
        lib.stbl_ml5_gdp_prep(rec[0], rec[1], qn, dev(conv), dev(ab), ldg, dev(A_log), dev(dt_bias), words(7, 7, par), n, None)
        sync()
        same(f"gdp_prep, the records behind parity {par}", rec[1 - par], want)
        same("  the other ones are as they were", rec[par], rest)
        same("  the queries", qn, want_q)
    k = conv[:, H * K : 4 * H * K].reshape(n, H, 3, K).astype(np.float64)
    k /= np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    near("  in double: the keys", rec[0].np[..., :VALS], k.reshape(n, H, -1), 2.0**-21, np.maximum(np.abs(k.reshape(n, H, -1)), 1e-30))
    e = np.exp(A_log.astype(np.float64)) * np.logaddexp(0, ab[:, :H].astype(np.float64) + dt_bias)
    near("  the decays", rec[0].np[..., DECAY], np.exp(-e), 2.0**-21, (1 + e) * np.exp(-e) + 1e-32)
    b = 1 / (1 + np.exp(-ab[:, H : 4 * H].astype(np.float64)))
    near("  the betas", rec[0].np[..., DECAY + 1 :], b.reshape(n, H, 3), 2.0**-21, np.maximum(b.reshape(n, H, 3), 1e-32))


def gdp_step(s, r):
    """The state [H][V][K] after one more record of each head [H][REC]"""
    s = flush(s * r[:, DECAY, None, None])
    for i in range(3):
        k = r[:, None, i * K : (i + 1) * K]
        u = flush(r[:, DECAY + 1 + i, None] * flush(r[:, VALS + i * V : VALS + (i + 1) * V] - dot(s, k)))
        s = flush(s + flush(u[..., None] * k))
    return s


def gdp_step64(s, r):
    r = r.astype(np.float64)
    s = s * r[:, DECAY, None, None]
    for i in range(3):
        k = r[:, None, i * K : (i + 1) * K]
        s = s + r[:, DECAY + 1 + i, None, None] * (r[:, VALS + i * V : VALS + (i + 1) * V, None] - (s * k).sum(-1, keepdims=True)) * k
    return s


def test_gdp_rec():
    def run(S, old, new, qn, o, par, pf):
        mem, n, other = room(S.shape), len(new), np.full((1, H, REC), 1e3, np.float32)  # (so that a read of the wrong records shows)
        mem.np[...] = S
        rec = [dev(old if len(old) else other), dev(other if pf or not n else new)]
        head, tail = (mem, *(rec[::-1] if par else rec)), (dev(qn), o, words(5, len(old), par), n, None)
        if pf:
            lib.stbl_ml5_gdp_rec_pf(*head, dev(new), *tail)
        else:
            lib.stbl_ml5_gdp_rec(*head, *tail)
        sync()
        return mem

    for fold, par, n, pf in ((0, 0, 1, 0), (1, 0, 1, 0), (1, 1, 1, 0), (3, 0, 5, 0), (8, 1, 8, 0), (2, 1, 0, 0), (0, 0, 3, 1), (2, 1, 37, 1)):
        S, old, (new, qn) = floats(H, V, K, lo=-10, hi=-2), some_records(8)[0][:fold], (a[:n] for a in some_records(40))
        o = room((n + 1, H, V))
        want, s, s64 = o.np.copy(), S, S.astype(np.float64)
        for r in old:
            s, s64 = gdp_step(s, r), gdp_step64(s64, r)
        kept, kept64, terms = s, s64, []
        for j in range(n):
            s, s64 = gdp_step(s, new[j]), gdp_step64(s64, new[j])
            want[j] = bf16r(dot(s, qn[j][:, None]))
            terms.append(s64 * qn[j][:, None])
        if pf:
            kept, kept64 = s, s64
        mem = run(S, old, new, qn, o, par, pf)
        same(f"gdp_rec{'_pf' if pf else ''}, {fold} records of parity {par}, then {n} positions", o, want)
        same("  the state", mem, kept)
        near("  in double: the state", mem, kept64, 2.0**-19)
        if n:
            terms = np.stack(terms)
            near("  what it reads from it", o.np[:n], terms.sum(-1), 1, HALF * np.abs(terms.sum(-1)) + 2.0**-18 * np.abs(terms).sum(-1))
    # with a value row of each head whose result comes beside the middle of two BF16 values
    S, (new, qn), o, want = floats(H, V, K, lo=-10, hi=-2), some_records(8), room((8, H, V)), []
    s = S
    for j in range(8):
        s = gdp_step(s, new[j])
        v = dot(s, qn[j][:, None])
        qn[j] *= (middles(H) / np.abs(v).max(1))[:, None]
        want.append(bf16r(dot(s, qn[j][:, None])))
    run(S, new[:0], new, qn, o, 0, 0)
    same("gdp_rec, to the last bit", o, np.stack(want))


def test_gdp_out():
    def gated(o, z):
        x = flush(o * silu(z)).reshape(-1, H, V)
        return flush(x * rsqrtf(block_sum(flush(x * x)) / np.float32(V) + np.float32(1e-5))[..., None]).reshape(-1, H * V)

    ldz = H * V + 64
    for n in (1, 8):
        o, z, w, y = rows(n * H, V).reshape(n, -1), values(n, ldz, lo=-4, hi=4), values(H * V, lo=-2, hi=2), room((n, H * V))
        lib.stbl_ml5_gdp_out(y, dev(o), dev(z), ldz, dev(w), 1e-5, n, None)
        sync()
        same(f"gdp_out, {n} positions", y, bf16r(flush(gated(o, z[:, : H * V]) * w)))
        z = z[:, : H * V].astype(np.float64)
        relative("  in double", y, norm64((o * (z / (1 + np.exp(-z)))).reshape(n, H, V), 1, np.float32(1e-5)).reshape(n, -1) * w)
    got, want = [], []
    for _ in range(12):
        o, z = values(1, H * V), values(1, H * V, lo=-4, hi=3)
        x = gated(o, z)
        w = (middles(H * V) / x[0].astype(np.float64)).astype(np.float32)
        got.append(room((1, H * V)))
        want.append(bf16r(x * w))
        lib.stbl_ml5_gdp_out(got[-1], dev(o), dev(z), H * V, dev(w), 1e-5, 1, None)
    sync()
    same("gdp_out, to the last bit", np.stack([g.np for g in got]), np.stack(want))


# ---- the sparse MQA and its indexer ----

AH, AD, IH, ID, IROW = 16, 256, 4, 128, 132  # heads and their width, the indexer's, and a key's row there (codes, scale, padding)


def pow2_up(amax):
    """amax / 448 rounded up to a power of two by its bits"""
    return ((flush(amax / np.float32(448)).view(np.uint32) + 0x7FFFFF) & 0x7F800000).view(np.float32)


def fp8_code(v, sc):
    """The E4M3 value nearest to v / sc, a power of two (0: 0)"""
    return E4M3[e4m3(flush(v * np.where(sc == 0, np.float32(0), 1 / np.where(sc == 0, np.float32(1), sc))))]


def fp8(b):
    """The codes of blocks b (the last axis) and their scales"""
    sc = pow2_up(np.abs(b).max(-1, keepdims=True))
    return fp8_code(b, sc), sc


def test_kv_write():
    n, ldq = 6, AH * AD + 2 * AD + 32
    qkv, b = values(n, ldq), rows(n * 4, 128)
    qkv[:, AH * AD : AH * AD + 2 * AD] = b.reshape(n, 2 * AD)
    kv = room((20, 2 * AD), np.uint16)
    want = kv.np.copy()
    lib.stbl_ml5_kv_write(kv, dev(qkv), ldq, words(11, 9, 9), n, None)
    sync()
    code, sc = fp8(b)
    want[11 : 11 + n] = bf16(flush(code * sc)).reshape(n, 2 * AD)
    same("kv_write", kv, want)
    near("  within half a step of E4M3 at the block's scale", f32(kv.np[11 : 11 + n]).reshape(-1, 128), b, 16.001, np.maximum(sc, 2.0**-100))


def index_key(x, w, b):
    """The LayerNorm of a key, before it is rounded"""
    c = x - (block_sum(x) / np.float32(ID))[..., None]
    r = rsqrtf(block_sum(flush(c * c)) / np.float32(ID) + np.float32(1e-6))
    return flush(flush(flush(c * r[..., None]) * w) + b)


def test_idx_post():
    n = 10
    k, weights, x, w, b = rows(n, ID), values(n, IH), rows(n * IH, ID), values(ID, lo=-2, hi=2), values(ID, lo=-4, hi=0)
    ik, iqq, wq = room((20, IROW)), room((n, IH, ID)), room((n, IH))
    want = ik.np.copy()
    lib.stbl_ml5_idx_post(ik, iqq, wq, dev(x), dev(np.concatenate([k, weights], 1)), dev(w), dev(b), words(3, 9, 9), n, None)
    sync()
    want[3 : 3 + n, : ID + 1] = np.concatenate(fp8(bf16r(index_key(k, w, b))), 1)
    code, sc = fp8(x)
    same("idx_post, the keys and their scales", ik, want)
    same("  the queries", iqq, code.reshape(n, IH, ID))
    same("  the heads' weights", wq, flush(flush(weights * sc.reshape(n, IH)) * np.float32(0.044194173824159216)))
    y = k.astype(np.float64) - k.astype(np.float64).mean(-1, keepdims=True)
    y = y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-6) * w + b
    near("  in double: within a step of E4M3", ik.np[3 : 3 + n, :ID] * ik.np[3 : 3 + n, ID:][:, :1], y, 17, ik.np[3 : 3 + n, ID:][:, :1])
    # keys of scale 1 beside the middle of two BF16 values of which the lower one is the middle of two E4M3 values and is rounded down
    ik = room((40, IROW))
    want = ik.np.copy()
    for p in range(40):
        k, w = values(1, ID), values(ID, lo=-2, hi=1)
        t = np.ldexp(8.5 + 2 * rng.integers(0, 4, ID) + 1 / 32, rng.integers(-4, 5, ID)) * rng.choice((-1, 1), ID)
        t[0] = 400
        b = (t - index_key(k, w, np.float32(0))[0]).astype(np.float32)
        want[p, : ID + 1] = np.concatenate(fp8(bf16r(index_key(k, w, b))), 1)[0]
        lib.stbl_ml5_idx_post(ik, iqq, wq, dev(x), dev(np.concatenate([k, weights[:1]], 1)), dev(w), dev(b), words(p, 9, 9), 1, None)
    sync()
    same("idx_post, to the last bit", ik, want)
    say("  (all of scale 1)", (want[:, ID] == 1).all())


def index_scores(ik, iqq, wq):
    """The scores [n][keys] of all keys for the queries of n positions"""
    d, tot = np.zeros((len(iqq), IH, len(ik)), np.float32), np.float32(0)
    for i in range(ID):
        d = fma(iqq[:, :, None, i], ik[None, None, :, i], d)
    for h in range(IH):
        tot = flush(tot + flush(wq[:, h, None] * np.maximum(d[:, h], 0)))
    return flush(ik[:, ID] * tot)


def index(ctx, n):
    """Index keys, and the queries of n positions. Of the keys some are there twice, and some give the score 0; to every fifth position all do."""
    codes = np.delete(np.arange(256), (127, 255))
    ik, iqq = np.zeros((ctx, IROW), np.float32), E4M3[rng.choice(codes, (n, IH, ID))]
    ik[:, :ID] = E4M3[rng.choice(codes, (ctx, ID))]
    ik[:, ID] = np.exp2(rng.integers(-12, -4, ctx))
    ik[ctx // 5 :: 7] = ik[: len(ik[ctx // 5 :: 7])]
    ik[3::11, :ID] = 0
    wq = values(n, IH, lo=-12, hi=-4)
    wq[4::5] = 0
    return ik, iqq, wq


def test_idx_select():
    for ctx, topk, p, j0, n in ((5000, 2048, 2045, 0, 6), (5000, 2048, 4990, 3, 7), (5000, 64, 60, 0, 40), (5000, 1, 0, 1, 3), (5000, 1000, 4999, 0, 1),
                                (5000, 4999, 4998, 0, 2), (20011, 2048, 20000, 0, 11), (600, 300, 290, 0, 140), (140003, 2048, 140000, 0, 3)):
        ik, iqq, wq = index(ctx, n)
        sc, sel = room((n, ctx)), room((n, topk), np.int32)
        want, keys = sc.np.copy(), sel.np.copy()
        if j0:
            lib.stbl_ml5_idx_select_at(sel, sc, dev(ik), dev(iqq), dev(wq), words(p, 9, 9), j0, topk, ctx, n, None)
        else:
            lib.stbl_ml5_idx_select(sel, sc, dev(ik), dev(iqq), dev(wq), words(p, 9, 9), topk, ctx, n, None)
        sync()
        s = index_scores(ik, iqq, wq)
        ties = 0
        for j in range(n):
            m = p + j0 + j + 1  # the position's keys
            if m > topk:
                want[j, :m] = s[j, :m]
                order = np.argsort(-s[j, :m], kind="stable")  # (of equal scores the lower keys first)
                keys[j] = np.sort(order[:topk])
                ties += s[j, order[topk - 1]] == s[j, order[topk]]
        same(f"idx_select, the best {topk} keys for {n} positions from {p + j0}: the scores", sc, want)
        same(f"  the keys ({ties} times equal scores on both sides of the limit)", sel, keys)
        sc.np[...] = room(sc.np.shape).np
        lib.mtl_matrices_off(1)
        lib.stbl_ml5_idx_score_t(sc, dev(ik), dev(iqq), dev(wq), words(p, 9, 9), j0, topk, ctx, n, None)
        lib.mtl_matrices_off(0)
        sync()
        same("  the scores without the matrix functions", sc, want)
    d = np.maximum(np.einsum("nhi,ki->nhk", iqq.astype(np.float64), ik[:, :ID].astype(np.float64)), 0)
    size = np.einsum("nhi,ki->nhk", np.abs(iqq).astype(np.float64), np.abs(ik[:, :ID]).astype(np.float64))
    near("  in double: the scores", s, np.einsum("nh,nhk->nk", wq.astype(np.float64), d) * ik[:, ID], 2.0**-19,
         np.einsum("nh,nhk->nk", np.abs(wq).astype(np.float64), size) * ik[:, ID] + 1e-30)


def attention(q, k, v):
    """The 16 heads [16][256] of a query on nk keys and values [nk][256], before they are rounded"""
    d = np.zeros((AH, len(k), 32), np.float32)
    for e in range(8):
        d = fma(q[:, None, e::8], k[None, :, e::8], d)
    lg = flush(warp_sum(d) * np.float32(0.0625))
    e, s, acc = expf(lg - lg.max(-1, keepdims=True)), np.float32(0), np.zeros((AH, AD), np.float32)
    for part in np.moveaxis(threads(e).reshape(AH, -1, 256), 1, 0):
        s = s + part
    pr = flush(e / block_sum(s)[:, None])
    for i in range(len(k)):
        acc = fma(pr[:, i, None], v[i], acc)
    return acc


def attention64(q, k, v):
    q, k, v = (x.astype(np.float64) for x in (q, k, v))
    lg = q @ k.T / 16
    pr = np.exp(lg - lg.max(-1, keepdims=True))
    pr /= pr.sum(-1, keepdims=True)
    return pr @ v, pr @ np.abs(v)


def cache(ctx, rows):
    """A key and value cache. The second half of the given rows has the keys of the first, and their values with the signs changed in every
    other dim: the rounding errors of the additions are all that is left of it there."""
    kv, m = bf16(values(ctx, 2 * AD, lo=-6, hi=2)), len(rows) // 2
    kv[rows[m : 2 * m], :AD] = kv[rows[:m], :AD]
    kv[rows[m : 2 * m], AD + 1 :: 2] = kv[rows[:m], AD + 1 :: 2] ^ 0x8000
    return kv


def test_attn():
    """By three launches on SIMD-group matrices, and by the one launch that serves for few keys and without the matrix functions"""
    ctx, ldq = 5000, AH * AD + 2 * AD
    for topk, p, n in ((2048, 0, 40), (2048, 255, 3), (2048, 2046, 4), (2048, 4990, 2), (64, 62, 9), (43, 3000, 40), (2048, 60, 8), (2048, 1000, 1)):
        sel = np.sort(np.stack([rng.permutation(min(p + j + 1, ctx))[:topk] if p + j >= topk else np.zeros(topk, np.int64) for j in range(n)]), 1)
        rows = [sel[j] if p + j >= topk else np.arange(p + j + 1) for j in range(n)]
        kv, q = cache(ctx, rows[-1]), values(n, ldq, lo=-6, hi=2)
        for mat in True, False:
            out = room((n, AH, AD))
            if not mat: q[::2] *= np.float32(1.1)  # (not BF16, so that the products are not exact: the matrices take BF16 queries only)
            lib.mtl_matrices_off(not mat)
            (lib.stbl_ml5_attn_mh if mat else lib.stbl_ml5_attn)(out, dev(q), ldq, dev(kv), dev(sel.astype(np.int32)), words(p, 9, 9), topk, n, None)
            lib.mtl_matrices_off(0)
            sync()
            part = [(q[j, : AH * AD].reshape(AH, AD), f32(kv[rows[j], :AD]), f32(kv[rows[j], AD:])) for j in range(n)]
            same(f"attn{'_mh' if mat else ''}, {n} positions from {p}, at most {topk} keys", out, np.stack([bf16r(attention(*x)) for x in part]))
            want, size = (np.stack(x) for x in zip(*(attention64(*x) for x in part)))
            near("  in double", out, want, 1, HALF * np.abs(want) + 2.0**-17 * size)
    # which of the two stbl_ml5_attn takes: queries that are no BF16 values tell them apart
    kv, q = cache(ctx, np.arange(200)), values(1, ldq, lo=-6, hi=2) * np.float32(1.1)
    for topk, off, plain in (174, 0, True), (175, 0, False), (175, 1, True):
        out = room((1, AH, AD))
        lib.mtl_matrices_off(off)
        lib.stbl_ml5_attn(out, dev(q), ldq, dev(kv), None, words(topk - 1, 9, 9), topk, 1, None)
        lib.mtl_matrices_off(0)
        sync()
        want = bf16r(attention(q[0, : AH * AD].reshape(AH, AD), f32(kv[:topk, :AD]), f32(kv[:topk, AD:])))
        say(f"attn, 1 position with {topk} keys{', no matrix functions' if off else ''}: by {'one launch' if plain else 'three'}",
            (out.np.view(np.uint32) == want.view(np.uint32)).all() == plain)


# ---- the routed experts ----


def fp4(codes):
    """The values of MXFP4 codes [rows][k / 2], two a byte, the low bits' first"""
    return FP4[np.stack([codes & 15, codes >> 4], -1)].reshape(len(codes), -1)


def xgemv(codes, scales, x):
    """Every row of a matrix times a column: lane l takes the 32-value blocks l, l + 32, .., each one's sum an FMA chain from 0."""
    nb = scales.shape[1]
    w, x, d = fp4(codes).reshape(-1, nb, 32), x.reshape(nb, 32), np.zeros((len(codes), nb), np.float32)
    for i in range(32):
        d = fma(x[None, :, i], w[:, :, i], d)
    d, s = threads(d, 32), threads(e8m0(scales), 32)
    return warp_sum(chain(d, s))


def test_xgemv():
    for rows, k, nc in ((4096, 768, (1,) * 8), (768, 4096, (1, 3, 1, 1, 2)), (4096, 768, (2, 0, 1)), (50, 1056, (0, 1, 8, 2, 7, 1, 0, 3, 5, 4, 1, 2, 6, 1, 1, 8)),
                        (33, 96, (3, 1)), (1, 32, (2, 1))):
        nm, nb = len(nc), k // 32
        w = np.concatenate([rng.integers(0, 256, (nm, rows, k // 2), np.uint8), rng.integers(100, 135, (nm, rows, nb), np.uint8)], -1)
        codes, scales = w[..., : k // 2], w[..., k // 2 :]
        x = np.stack([mx_qdq(values(8, k)) if j % 3 == 0 else floats(8, k) for j in range(nm)])  # (the model's are MXFP8)
        dw, ds, dx, y = dev(codes), dev(scales), dev(x), room((nm, 8, rows))
        want, a = y.np.copy(), XArgs()
        for j in range(nm):
            a.w[j], a.s[j], a.nc[j] = dw.at(j), ds.at(j), nc[j]
            for c in range(nc[j]):
                a.x[j * 8 + c], a.y[j * 8 + c] = dx.at(j, c), y.at(j, c)
                want[j, c] = xgemv(codes[j], scales[j], x[j, c])
        lib.stbl_ml5_xgemv(a, nm, rows, k, None)
        sync()
        same(f"xgemv, {rows} x {k}, columns {' '.join(map(str, nc))}", y, want)
        j = int(np.argmax(nc))
        product("  in double", y.np[j, : nc[j]], fp4(codes[j]) * np.repeat(e8m0(scales[j]), 32, 1).astype(np.float64), x[j, : nc[j]])


def test_xpf():
    some = tuple(map(int, rng.integers(0, 9, 64)))
    for rows, k, cnt, shared in ((4096, 768, (5, 1, 2), 1), (768, 4096, (1, 3), 0), (50, 1056, some, 1), (33, 96, some[:9], 0), (1, 32, (1,), 1)):
        ne, nb, q = len(cnt), k // 32, sum(cnt)
        w = np.concatenate([rng.integers(0, 256, (ne, rows, k // 2), np.uint8), rng.integers(100, 135, (ne, rows, nb), np.uint8)], -1)
        codes, scales = w[..., : k // 2], w[..., k // 2 :]
        x = np.concatenate([floats(q, k), np.full((q, 32), 1e3, np.float32)], 1)
        row = rng.integers(0, q, q) if shared else np.arange(q)  # (several pairs of one input row, or each pair its own)
        dw, ds, dx, dr, y = dev(codes), dev(scales), dev(x), dev(row.astype(np.int32)), room((q, rows + 3))
        want, a, at = y.np.copy(), XpfArgs(x=dx.ptr, xrow=dr.ptr if shared else 0, ldx=k + 32, y=y.ptr, ldy=rows + 3), 0
        for g in range(ne):
            a.w[g], a.s[g], a.q0[g], a.cnt[g] = dw.at(g), ds.at(g), at, cnt[g]
            for c in range(at, at + cnt[g]):
                want[c, :rows] = xgemv(codes[g], scales[g], x[row[c], :k])
            at += cnt[g]
        lib.stbl_ml5_xpf(a, ne, max(cnt), rows, k, None)
        sync()
        same(f"xpf, {rows} x {k}, {ne} experts, {q} columns", y, want)


def test_xtc():
    """The same on SIMD-group matrices, from a copy of the columns that takes 1.5 of them a pair"""
    some = tuple(map(int, rng.integers(0, 21, 64)))
    for rows, k, cnt, shared, lo, hi in ((64, 768, (40, 17, 9, 5, 3, 16, 1), 1, 100, 135), (96, 4096, (25, 6, 12, 2), 0, 100, 135), (32, 96, some, 1, 100, 135),
                                         (32, 800, (24, 8), 0, 1, 230), (160, 1056, (33, 7), 1, 100, 135), (32, 224, (13, 7), 0, 1, 230), (32, 64, (5,) * 64, 1, 100, 135),
                                         (32, 32, (3200, 9), 0, 100, 135)):
        ne, nb, q = len(cnt), k // 32, sum(cnt)
        codes, scales = rng.integers(0, 256, (ne, rows, k // 2), np.uint8), rng.integers(lo, hi, (ne, rows, nb), np.uint8)
        x = mx_qdq(values(q, k)) if q % 2 else values(q, k, lo=-20)  # (where a block's sum depends on the order of its 32 terms)
        a, b = paired(min(nb, 32))  # the lanes, of which each takes every 32nd block
        for lane, other in zip(a, b):
            n = len(range(other, nb, 32))
            codes.reshape(ne, rows, nb, 16)[:, ::4, other::32] = codes.reshape(ne, rows, nb, 16)[:, ::4, lane::32][:, :, :n] ^ 0x88
            scales[:, ::4, other::32] = scales[:, ::4, lane::32][:, :, :n]
            x.reshape(q, nb, 32)[:, other::32] = x.reshape(q, nb, 32)[:, lane::32][:, :n]
        x = np.concatenate([x, np.full((q, 32), 1e3, np.float32)], 1)
        row = rng.integers(0, q, q) if shared else np.arange(q)
        dw, ds, dx, dr, y, old, copies = dev(codes), dev(scales), dev(x), dev(row.astype(np.int32)), room((q, rows + 3)), room((q, rows + 3)), room((q * 3 * k,), np.uint8)
        want, a, at = y.np.copy(), XpfArgs(x=dx.ptr, xrow=dr.ptr if shared else 0, ldx=k + 32, y=y.ptr, ldy=rows + 3), 0
        for g in range(ne):
            a.w[g], a.s[g], a.q0[g], a.cnt[g] = dw.at(g), ds.at(g), at, cnt[g]
            for c in range(at, at + min(cnt[g], 40)):
                want[c, :rows] = xgemv(codes[g], scales[g], x[row[c], :k])
            at += cnt[g]
        lib.stbl_ml5_xtc_limbs(copies, None, dx, dr if shared else None, k + 32, k, q, None, None)
        lib.stbl_ml5_xtc(a, ne, max(cnt), rows, k, copies, None, 0, None)
        a.y = old.ptr
        lib.stbl_ml5_xpf(a, ne, max(cnt), rows, k, None)
        sync()
        name = f"xtc, {rows} x {k}, {ne} experts, {q} columns"
        if max(cnt) <= 40:
            same(name, y, want)
        same("  as xpf" if max(cnt) <= 40 else f"{name}: as xpf", y, old.np)
        clean(copies)


def test_xsum():
    for n, K, dim in ((1, 10, 768), (8, 16, 768), (3, 5, 100)):
        eo, w, out = floats(n * K, dim), floats(n * K, lo=-6, hi=0), room((n, dim))
        a = SumW()
        a.w[: n * K] = w.tolist()
        lib.stbl_ml5_xsum(out, dev(eo), a, n, K, dim, None)
        sync()
        acc, part = np.float32(0), (w[:, None] * eo).reshape(n, K, dim)
        for r in range(K):
            acc = acc + part[:, r]
        same(f"xsum, {n} positions, {K} experts, {dim} values", out, acc)
        # the prefill's two steps: the products of the pairs, in any order, into their rows, and their sum
        q, eo2, out = rng.permutation(n * K), room((n * K, dim)), room((n, dim))
        lib.stbl_ml5_pf_scatter(eo2, dev(eo[q]), dev(q.astype(np.int32)), dev(w[q]), n * K, dim, None)
        lib.stbl_ml5_xsum_pre(out, eo2, n, K, dim, None)
        sync()
        same("  pf_scatter", eo2, part.reshape(n * K, dim))
        same("  xsum_pre", out, acc)
        part = part.astype(np.float64)
        near("  in double", out, part.sum(1), (K + 1) * 2.0**-24, np.abs(part).sum(1))


# ---- the residual and the norms ----


def rms(x, eps):
    """rsqrt(sum x^2 / D + eps)"""
    return rsqrtf(block_sum(chain(threads(x), threads(x), 256)) / np.float32(x.shape[-1]) + np.float32(eps))[:, None]


def norm(x, w, eps):
    return bf16r(x * rms(x, eps) * w)


def norm64(x, w, eps):
    x = np.asarray(x, np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def relative(name, out, want):
    near(name, out, want, HALF, np.maximum(np.abs(want), TINY))


def test_read():
    for d, n in ((D, 7), (96, 3), (3500, 2)):
        S, f, w = np.stack([rows(n, d) for _ in range(3)], 1), values(3, lo=-1, hi=1), values(d, lo=-2, hi=2)
        out = room((n, d))
        lib.stbl_ml5_read(out, dev(S), f3(f), dev(w), 1e-5, d, n, None)
        sync()
        mix = np.float32(0)
        for t in range(3):
            mix = fma(f[t], S[:, t], mix)
        same(f"read, {n} x {d}", out, norm(bf16r(mix), w, 1e-5))
        relative("  in double", out, norm64(bf16r64(np.einsum("t,ntd->nd", f.astype(np.float64), S.astype(np.float64))), w, np.float32(1e-5)))
    got, want = [], []
    for _ in range(12):
        S = values(1, 3, D) * np.float32([1, 2**-14, 2**-14])[:, None]
        x = bf16r(S.sum(1))
        w = (middles(D) / (x[0] * rms(x, 1e-5)[0].astype(np.float64))).astype(np.float32)
        got.append(room((1, D)))
        want.append(norm(x, w, 1e-5))
        lib.stbl_ml5_read(got[-1], dev(S), f3((1, 1, 1)), dev(w), 1e-5, D, 1, None)
    sync()
    same("read, to the last bit", np.stack([g.np for g in got]), np.stack(want))


def test_write():
    for d, n in ((D, 7), (96, 3)):
        S, u, wr, ret = np.stack([rows(n, d) for _ in range(3)], 1), rows(n, d), values(3, lo=-1, hi=1), values(3, lo=-1, hi=1)
        out = room(S.shape)
        out.np[...] = S
        lib.stbl_ml5_write(out, dev(u), f3(wr), f3(ret), d, n, None)
        sync()
        a, b = u[:, None] * wr[None, :, None], S * ret[None, :, None]
        same(f"write, {n} x 3 x {d}", out, bf16r(a + b))
        near("  in double", out, a.astype(np.float64) + b, HALF, np.maximum(np.abs(a.astype(np.float64)) + np.abs(b), TINY))
    S = values(4, 3, D)
    u = ((middles(4, D) - S[:, 0] * ret[0].astype(np.float64)) / wr[0]).astype(np.float32)
    out = room(S.shape)
    out.np[...] = S
    lib.stbl_ml5_write(out, dev(u), f3(wr), f3(ret), D, 4, None)
    sync()
    same("write, to the last bit", out, bf16r(u[:, None] * wr[None, :, None] + S * ret[None, :, None]))


def centred(x):
    """x less the mean of its row"""
    s = np.float32(0)
    for part in np.moveaxis(threads(x).reshape(len(x), -1, 256), 1, 0):
        s = s + part
    return x - (block_sum(s) / np.float32(x.shape[-1]))[:, None]


def test_layernorm():
    for d, n in ((D, 7), (300, 3), (3500, 2)):
        x, w, b = rows(n, d), values(d, lo=-2, hi=2), values(d, lo=-4, hi=0)
        out = room((n, d))
        lib.stbl_ml5_layernorm(out, dev(x), dev(w), dev(b), 1e-6, d, n, None)
        sync()
        c = centred(x)
        same(f"layernorm, {n} x {d}", out, bf16r(c * rms(c, 1e-6) * w + b))
        y = x.astype(np.float64)
        y -= y.mean(-1, keepdims=True)
        y = y / np.sqrt((y * y).mean(-1, keepdims=True) + np.float32(1e-6)) * w
        near("  in double", out, y + b, HALF, np.abs(y) + np.abs(b))
    got, want = [], []
    for k in range(90):
        x, w = column(k) + np.float32(k % 9), values(D, lo=-2, hi=2)
        c = centred(x)
        y = c * rms(c, 1e-6) * w
        b = (middles(D) - y[0]).astype(np.float32)
        got.append(room((1, D)))
        want.append(bf16r(y + b))
        lib.stbl_ml5_layernorm(got[-1], dev(x), dev(w), dev(b), 1e-6, D, 1, None)
    sync()
    same("layernorm, to the last bit", np.stack([g.np for g in got]), np.stack(want))


def test_rmsn():
    for d, n in ((D, 7), (768, 6), (4096, 1), (300, 3), (3500, 2)):
        a, b, c = (rows(n, d) + rng.standard_normal((n, d)).astype(np.float32) * 1e-3 for _ in range(3))  # (not BF16: rin rounds them)
        w = values(d, lo=-2, hi=2)
        x, wide = dev(np.concatenate([a, b], 1)), 2 * d
        for rin in (1, 0):
            rnd, rnd64 = (bf16r, bf16r64) if rin else (lambda v: v, lambda v: v)
            out = room((n, d + 32))
            want = out.np.copy()
            lib.stbl_ml5_rmsn(out, d + 32, x, wide, dev(w), 1e-5, d, n, rin, None)
            sync()
            want[:, :d] = norm(rnd(a), w, 1e-5)
            same(f"rmsn, {n} x {d}, rin {rin}", out, want)
            relative("  in double", out.np[:, :d], norm64(rnd(a), w, np.float32(1e-5)))
            for more in (None, c):
                s = rnd(rnd(a) + b)
                s = s if more is None else rnd(s + c)
                out, res = room((n, d)), room((n, d))
                lib.stbl_ml5_add_rmsn(out, res, dev(a), dev(b), None if more is None else dev(c), dev(w), 1e-5, d, n, rin, None)
                sync()
                same(f"add_rmsn of {2 if more is None else 3}, {n} x {d}, rin {rin}", out, norm(s, w, 1e-5))
                same("  the residual", res, s)
            out = room((n, d))
            lib.stbl_ml5_add_rmsn(out, None, dev(a), dev(b), dev(c), dev(w), 1e-5, d, n, rin, None)
            sync()
            same("  without a residual to keep", out, norm(s, w, 1e-5))
    got, want = [], []
    for k in range(90):
        x = column(k)
        w = (middles(D) / np.where(x[0] == 0, 1, x[0] * rms(x, 1e-5)[0].astype(np.float64))).astype(np.float32)
        got.append(room((1, D)))
        want.append(norm(x, w, 1e-5))
        lib.stbl_ml5_rmsn(got[-1], D, dev(x), D, dev(w), 1e-5, D, 1, 0, None)
    sync()
    same("rmsn, to the last bit", np.stack([g.np for g in got]), np.stack(want))


def test_add():
    for n in (1, 1000, 7 * D):
        a, b = rows(1, n)[0], values(n)
        out = room(n)
        lib.stbl_ml5_add(out, dev(a), dev(b), n, None)
        sync()
        same(f"add, {n}", out, a + b)


tests(globals())
