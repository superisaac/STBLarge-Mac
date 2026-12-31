"""Qwen4-35B-A3B's kernels on Metal (models/qwen4_exp/*.metal; docs/qwen4-metal.md, step 3): every entry point against the same arithmetic in
numpy, bit for bit, and beside it the formula in double, within what the roundings of the result allow.
  python3 stbl/metal/test_qwen_kernels.py [NAME...]    all tests, or those whose names begin so
"""
from harness import *

HC, D = 4, 2048  # the streams and their width
HF, WB_HF = 1, 2  # `mode` for the forms that follow Transformers


FINITE = f32(np.arange(65536, dtype=np.uint16)[np.arange(65536) & 0x7F80 != 0x7F80])  # all BF16 values but infinities and NaN: 255 x 256


def sigmoid64(x):
    """In double; 0 for x < -87.4, where the kernels' is below 2^-126"""
    s = 1 / (1 + np.exp(-np.asarray(x, np.float64)))
    return np.where(s < 2.0**-126, 0, s)


def silu64(x):
    """In double; 0 for x < -88.7, where e^-x is no number of float32"""
    x = np.asarray(x, np.float64)
    return np.where(x < np.float32(-88.72283), 0, x / (1 + np.exp(-np.maximum(x, -100))))


def bfly_sum(v):
    """The sum of the threads of a block (the last axis) as kq_dense_dev.h adds them: neighbours first, within the warps and over them"""
    while v.shape[-1] > 1:
        v = v[..., ::2] + v[..., 1::2]
    return v[..., 0]


# ---- the mixing of the streams ----

COLUMNS = np.arange(D).reshape(8, 256)  # [i][thread]: the i-th column whose square a thread of hc_norm adds
PACKS = np.arange(D).reshape(256, 8).T  # and of hc_combine_norm


def inv_rms(x, order):
    """1 / rms of each row of x, whose squares are added in this order"""
    s = np.float32(0)
    for at in order:
        s = flush(s + flush(x[..., at] * x[..., at]))
    return rsqrtf(flush(bfly_sum(s) * np.float32(1 / x.shape[-1])) + np.float32(1e-6))[..., None]


def norm(x, w, order):
    return bf16r(flush(flush(x * inv_rms(x, order)) * (1 + w)))


def norm_in_double(name, got, x, w):
    relative(name, got, norm64(x, 1 + w.astype(np.float64), 1e-6))


def few(n, order):
    """For the last bit of a norm: n rows in which few values make the sum of the squares, so that it shows their order: every other one, those
    of a thread, one of each lane of a warp, or one of a lane of each warp"""
    x = np.zeros((n, order.size), np.float32)
    for k, row in enumerate(x):
        i, t = rng.integers(len(order)), rng.integers(order.shape[1])
        at = (rng.permutation(order.size)[: order.size // 2], order[:, t], order[i, t // 32 * 32 :][:32], order[i, t % 32 :: 32])[k // HC % 4]
        row[at] = floats(len(at), lo=-1, hi=1)
    return x


def beside(x, w, order):
    """x with every 0 replaced by a small value for which x / rms (1 + w) comes beside the middle of two BF16 values"""
    small, m = x == 0, middles(*x.shape) * 2.0**-24
    for _ in range(3):  # (they change the sum a little)
        x = np.where(small, (m / (inv_rms(x, order).astype(np.float64) * (1 + w))).astype(np.float32), x)
    return x


def test_norm():
    for n in (1, 3, 8, 200):
        x, w, out = rows(n * HC, D).reshape(n, HC, D), values(HC, D, lo=-8, hi=2), room((n, HC, D))
        w[:, 5] = -1
        lib.stbl_qw_hc_norm(out, dev(x), dev(bf16(w)), n, D, HF, None)
        sync()
        same(f"hc_norm, {n} positions", out, norm(x, w, COLUMNS))
        norm_in_double("  in double", out, x, w)
    w = values(HC, D, lo=-8, hi=-1)
    x, out = beside(few(32 * HC, COLUMNS).reshape(32, HC, D), w, COLUMNS), room((32, HC, D))
    lib.stbl_qw_hc_norm(out, dev(x), dev(bf16(w)), 32, D, HF, None)
    sync()
    same("hc_norm, to the last bit", out, norm(x, w, COLUMNS))


def test_rms1p():
    for dim in D, HC * D:  # (the draft head's: a row of the embedding, and the four streams of a position together)
        order = np.arange(dim).reshape(-1, 256)
        for n in 1, 3, 8:
            x, w, out = rows(n, dim), values(dim, lo=-8, hi=2), room((n, dim))
            w[5] = -1
            lib.stbl_qw_rms1p(out, dev(x), dev(bf16(w)), n, dim, HF, None)
            sync()
            same(f"rms1p, {n} rows of {dim}", out, norm(x, w, order))
            norm_in_double("  in double", out, x, w)
        w = values(dim, lo=-8, hi=-1)
        x, out = beside(few(32, order), w, order), room((32, dim))
        lib.stbl_qw_rms1p(out, dev(x), dev(bf16(w)), 32, dim, HF, None)
        sync()
        same("  to the last bit", out, norm(x, w, order))


def test_lowrank_act():
    for n, k, d in ((255, 256, FINITE), (3, 100, values(300, lo=-6, hi=6)), (64, 256, floats(64 * 256, lo=-6, hi=6))):
        out = room((n, k))
        lib.stbl_qw_hc_lowrank_act(out, dev(d.reshape(n, k)), n, k, HF, None)
        sync()
        s = bf16r(flush(d * np.float32(0.25)))
        same(f"hc_lowrank_act, {n} x {k}", out, bf16r(silu(s)).reshape(n, k))
        relative("  in double", out.np.reshape(-1), silu64(flush(s)))


def mix(N, G):
    x = np.float32(0)
    for s in range(HC):
        x = flush(x + bf16r(flush(bf16r(sigmoid(G[:, s])) * N[:, s])))
    return bf16r(flush(x * np.float32(0.25)))


def test_mix():
    for n in (1, 3, 8, 200):
        N, G, l = rows(n * HC, D).reshape(n, HC, D), values(n, HC, D, lo=-6, hi=4), values(n, HC, lo=-8, hi=9)
        G[:, :, :256] = np.linspace(-130, 130, 256, dtype=np.float32)
        x, inj, final = room((n, D)), room((n, HC)), room((n, D))
        lib.stbl_qw_hc_mix(x, inj, dev(N), dev(G), dev(l), n, D, HF, None)
        lib.stbl_qw_hc_mix(final, None, dev(N), dev(G), None, n, D, HF, None)
        sync()
        same(f"hc_mix, {n} positions", x, mix(N, G))
        p = N * sigmoid64(G)
        near("  in double", x, p.mean(1), 3 * HALF, np.maximum(np.abs(p).mean(1), TINY))
        same("  the factors of the write-back", inj, 2 * bf16r(sigmoid(bf16r(l * np.float32(0.25)))))
        relative("  in double", inj, 2 * sigmoid64(l / 4))
        same("  the final mixer, which has none", final, mix(N, G))
    # two of the four products cancel each other, and the other two are small: what is left of the sum shows its order
    n, c = 8, np.arange(D)
    a, b = rng.permuted(np.tile(np.arange(HC), (D, 1)), axis=1)[:, :2].T
    N, G, l = values(n, HC, D, lo=-24, hi=-18), values(n, HC, D, lo=-2, hi=2), floats(n, HC, lo=-1, hi=4)
    N[:, a, c] = values(n, D, lo=-1, hi=1)
    N[:, b, c], G[:, b, c] = -N[:, a, c], G[:, a, c]
    x, inj = room((n, D)), room((n, HC))
    lib.stbl_qw_hc_mix(x, inj, dev(N), dev(G), dev(l), n, D, HF, None)
    sync()
    same("hc_mix, the order of the streams", x, mix(N, G))
    same("  factors from numbers that are not of BF16", inj, 2 * bf16r(sigmoid(bf16r(l * np.float32(0.25)))))


def write_back(X, o, inj):
    return bf16r(flush(X + bf16r(flush(o[:, None] * inj[..., None]))))


def test_combine():
    for n in (1, 3, 8, 200):
        X, o, inj = rows(n * HC, D).reshape(n, HC, D), rows(n, D), values(n, HC, lo=-6, hi=1)
        out, own = room(X.shape), room(X.shape)
        own.np[...] = X
        lib.stbl_qw_hc_combine(out, dev(X), dev(o), dev(inj), n, D, WB_HF, None)
        lib.stbl_qw_hc_combine(own, own, dev(o), dev(inj), n, D, WB_HF, None)
        sync()
        same(f"hc_combine, {n} positions", out, write_back(X, o, inj))
        p = o[:, None].astype(np.float64) * inj[..., None]
        near("  in double", out, X + p, 2 * HALF, np.maximum(np.abs(X) + np.abs(p), TINY))
        same("  in place", own, write_back(X, o, inj))


def test_combine_norm():
    for n in (1, 3, 8, 512):
        X, o, inj, w = rows(n * HC, D).reshape(n, HC, D), rows(n, D), values(n, HC, lo=-6, hi=1), values(HC, D, lo=-8, hi=2)
        if n == 512:  # few values make the sum of the squares: it shows its order at one of 65,536 values where it changes the last bit of 1 / rms
            X = few(n * HC, PACKS).reshape(n, HC, D)
            X, o = bf16r(np.where(X == 0, values(*X.shape, lo=-16, hi=-12), X)), o * np.float32(2.0**-14)
        out, N, own, N2 = (room(X.shape) for _ in range(4))
        own.np[...] = X
        for a, b, x in (out, N, dev(X)), (own, N2, own):
            lib.stbl_qw_hc_combine_norm(a, b, x, dev(o), dev(inj), dev(bf16(w)), n, D, WB_HF, 0, None)
        sync()
        x = write_back(X, o, inj)
        same(f"hc_combine_norm, {n} positions: the streams", out, x)
        same("  their norm", N, norm(x, w, PACKS))
        norm_in_double("  in double", N, x, w)
        say("  in place", np.array_equal(own.np, out.np) and np.array_equal(N2.np, N.np))


# ---- the shared expert ----


def test_shared():
    for n, k, g in ((255, 256, FINITE), (3, 100, values(300, lo=-6, hi=6)), (8, 512, values(4096, lo=-6, hi=6))):
        g, u, out = g.reshape(n, k), values(n, k, lo=-8, hi=0), room((n, k))
        lib.stbl_qw_shared_act(out, dev(g), dev(u), n, k, HF, None)
        sync()
        same(f"shared_act, {n} x {k}", out, bf16r(flush(bf16r(silu(g)) * u)))
        near("  in double", out, silu64(flush(g)) * u, 2 * HALF, np.maximum(np.abs(silu64(flush(g)) * u), TINY))
    for n in (1, 3, 8, 200):
        sh, sg, out = rows(n, D), values(n, lo=-6, hi=7), room((n, D))
        out.np[...] = sh
        lib.stbl_qw_shared_gate(out, out, dev(sg), n, D, HF, None)
        sync()
        same(f"shared_gate, {n} positions, in place", out, bf16r(flush(bf16r(sigmoid(sg))[:, None] * sh)))
        p = sh * sigmoid64(sg)[:, None]
        near("  in double", out, p, 2 * HALF, np.maximum(np.abs(p), TINY))


# ---- the linear attention ----

KH, VH, HD, C = 16, 32, 128, 8192  # key heads, value heads, a head's width, the convolution's channels (q | k | v)
QK, REC = KH * HD, KH * HD + VH * (HD + 2)  # a position's record: k [16][128], then each value head's v [128], g and beta
RING = 11  # rows of the convolution's ring in a decode


def test_gdn_conv():
    x, w = values(80, C, lo=-4, hi=2), values(C, 4, lo=-3, hi=1)
    dw, ring = dev(bf16(w)), room((RING, C))
    ring.np[...] = 1e3  # (so that a read of a row that nobody wrote shows)

    def terms(p):
        return np.stack([x[p - 3 + t] * w[:, t] if p - 3 + t >= 0 else np.zeros(C, np.float32) for t in range(4)])

    def conv(p):
        s = np.float32(0)
        for term in terms(p):
            s = flush(s + flush(term))
        return bf16r(silu(bf16r(s)))

    p = 0
    for n, write in ((1, 1), (1, 1), (2, 1), (3, 0), (3, 1), (8, 1), (1, 1), (4, 0), (4, 1), (1, 1), (40, 1)):
        out, before = room((n, C)), ring.np.copy()
        lib.stbl_qw_gdn_conv(out, ring, dev(x[p : p + n]), dw, n, p, RING, write, VH, HF, None)
        sync()
        same(f"gdn_conv, positions {p} to {p + n - 1}", out, np.stack([conv(q) for q in range(p, p + n)]))
        parts = np.stack([terms(q).astype(np.float64) for q in range(p, p + n)])
        near("  in double", out, silu64(parts.sum(1)), 1, 2.2 * HALF * np.abs(parts).sum(1) + 1e-37)
        if not write:
            same("  the ring is as it was", ring, before)
            continue
        p += n
    last = np.zeros((RING, C), np.float32)
    for q in range(p - RING, p):
        last[q % RING] = x[q]
    same("  the ring holds the last positions", ring, last)
    # a sum beside the middle of two BF16 values shows its last bit, and one of which two products cancel each other the order of the rest
    half, c = C // 2, np.arange(C)
    a, b = rng.permuted(np.tile(np.arange(4), (C, 1)), axis=1)[:, :2].T
    x[p - 3 : p + 1] = values(4, C, lo=-12, hi=12)
    x[p - 3 + b, c], w2 = x[p - 3 + a, c], w.copy()
    w2[c, b] = -w2[c, a]
    w[half:] = w2[half:]
    x[p, :half] = ((middles(half) - terms(p)[:3].astype(np.float64).sum(0)[:half]) / w[:half, 3]).astype(np.float32)
    ring.np[(p - 3 + np.arange(3)) % RING] = x[p - 3 : p]
    out = room((1, C))
    lib.stbl_qw_gdn_conv(out, ring, dev(x[p : p + 1]), dev(bf16(w)), 1, p, RING, 1, VH, HF, None)
    sync()
    same("gdn_conv, to the last bit", out, conv(p)[None])


def unit(v):
    """The rows of v [..][128] over their lengths, whose lanes add 4 squares each"""
    s = np.float32(0)
    for e in range(4):
        s = flush(s + flush(v[..., 32 * e : 32 * e + 32] ** 2))
    return flush(v * rsqrtf(bfly_sum(s) + np.float32(1e-6))[..., None])


def records(qkv, a, b, A_log, dt_bias):
    """The records [n][REC] and the queries [n][16][128] of n positions"""
    n, x = len(qkv), a + dt_bias
    soft = np.where(x <= 20, log1pf(expf(np.minimum(x, 20))), x)
    heads = np.concatenate([qkv[:, 2 * QK :].reshape(n, VH, HD), flush(-expf(A_log) * soft)[..., None], bf16r(sigmoid(b))[..., None]], -1)
    return (np.concatenate([unit(qkv[:, QK : 2 * QK].reshape(n, KH, HD)).reshape(n, -1), heads.reshape(n, -1)], 1),
            flush(unit(qkv[:, :QK].reshape(n, KH, HD)) * np.float32(0.0883883461356163)))


def some_records(n):
    return records(values(n, C, lo=-6, hi=2), values(n, VH, lo=-3, hi=2), values(n, VH, lo=-3, hi=2),
                   *bf16r(rng.uniform((-3, -2), (0, 1), (VH, 2)).astype(np.float32)).T)


def test_gdn_prep():
    for n in (1, 5, 8, 200):
        qkv = np.concatenate([rows(n * 2 * KH, HD).reshape(n, -1), values(n, VH * HD)], 1)
        a, b, A_log, dt_bias = values(n, VH, lo=-4, hi=5), values(n, VH, lo=-4, hi=7), values(VH, lo=-3, hi=1), values(VH, lo=-3, hi=2)
        a[0] = bf16r(np.linspace(-120, 120, VH, dtype=np.float32))
        want, want_q = records(qkv, a, b, A_log, dt_bias)
        rec, qn = room((n, REC)), room((n, KH, HD))
        lib.stbl_qw_gdn_prep(rec, qn, dev(qkv), dev(a), dev(b), dev(bf16(A_log)), dev(bf16(dt_bias)), n, VH, HF, 0, None)
        sync()
        same(f"gdn_prep, {n} positions: the records", rec, want)
        same("  the queries", qn, want_q)
        keys, heads = qkv[:, QK : 2 * QK].reshape(-1, HD).astype(np.float64), rec.np[:, QK:].reshape(n, VH, HD + 2)
        keys /= np.sqrt((keys**2).sum(-1, keepdims=True) + 1e-6)
        near("  in double: the keys", rec.np[:, :QK].reshape(-1, HD), keys, 2.0**-21, np.maximum(np.abs(keys), 1e-30))
        g = -np.exp(A_log.astype(np.float64)) * np.logaddexp(0, a.astype(np.float64) + dt_bias)
        near("  g", heads[..., HD], g, 2.0**-20, np.maximum(np.abs(g), 1e-30) * (1 + 2.0**-3 * np.abs(a)))
        relative("  beta", heads[..., HD + 1], sigmoid64(b))


def gdn_dot(s, k):
    t, p = np.float32(0), flush(s * k)
    for e in range(16):
        t = flush(t + p[..., 8 * e : 8 * e + 8])
    return bfly_sum(t)


def gdn_step(s, r, dot=gdn_dot, exp=expf):
    """The matrices [32][128][128] after one more record"""
    k, heads = np.repeat(r[:QK].reshape(KH, 1, HD), VH // KH, 0), r[QK:].reshape(VH, HD + 2)
    s = flush(s * exp(heads[:, HD])[:, None, None])
    d = flush((heads[:, :HD] - dot(s, k)) * heads[:, HD + 1 :])
    return flush(s + flush(d[..., None] * k))


def gdn_step64(s, r):
    return gdn_step(s, r.astype(np.float64), lambda s, k: (s * k).sum(-1), np.exp)


def test_gdn_rec():
    def run(S, old, new, qn, o, commit, write):
        mem = room(S.shape)
        mem.np[...] = S
        lib.stbl_qw_gdn_rec(mem, dev(old) if len(old) else None, len(old), dev(new) if len(new) else None, dev(qn) if len(new) else None, o,
                            len(new), commit, write, VH, 0, None, -1, -1)
        sync()
        return mem

    for fold, n, commit, write in ((0, 1, 0, 1), (1, 1, 0, 1), (3, 5, 0, 1), (8, 8, 0, 1), (2, 0, 0, 1), (2, 3, 0, 0), (0, 3, 1, 1), (2, 37, 1, 1)):
        S, old, (new, qn) = floats(VH, HD, HD, lo=-10, hi=-2), some_records(8)[0][:fold], (a[:n] for a in some_records(40))
        o = room((n + 1, VH, HD))
        want, s, s64 = o.np.copy(), S, S.astype(np.float64)
        for r in old:
            s, s64 = gdn_step(s, r), gdn_step64(s64, r)
        kept, kept64, terms = (s, s64, []) if write else (S, S, [])
        for j in range(n):
            s, s64, q = gdn_step(s, new[j]), gdn_step64(s64, new[j]), np.repeat(qn[j], VH // KH, 0)[:, None]
            want[j] = bf16r(gdn_dot(s, q))
            terms.append(s64 * q)
        if commit:
            kept, kept64 = s, s64
        mem = run(S, old, new, qn, o, commit, write)
        kind = ", which stay" if commit else "" if write else ", nothing written"
        same(f"gdn_rec, {fold} positions of the last forward, then {n}{kind}", o, want)
        same("  the matrices", mem, kept)
        near("  in double", mem, kept64, 2.0**-18)
        if n:
            terms = np.stack(terms)
            near("  the outputs", o.np[:n], terms.sum(-1), 1, HALF * np.abs(terms.sum(-1)) + 2.0**-17 * np.abs(terms).sum(-1))
    # queries for which one of a head's outputs comes beside the middle of two BF16 values
    S, (new, qn), o, want = floats(VH, HD, HD, lo=-10, hi=-2), some_records(8), room((8, VH, HD)), []
    s = S
    for j in range(8):
        s = gdn_step(s, new[j])
        v = gdn_dot(s, np.repeat(qn[j], VH // KH, 0)[:, None])
        qn[j] *= (middles(KH) / np.abs(v[:: VH // KH]).max(1))[:, None]
        want.append(bf16r(gdn_dot(s, np.repeat(qn[j], VH // KH, 0)[:, None])))
    run(S, new[:0], new, qn, o, 0, 1)
    same("gdn_rec, to the last bit", o, np.stack(want))


def test_gdn_out():
    def gated(o, z, w):
        x = o.reshape(-1, VH, HD)
        r = rsqrtf(flush(bfly_sum(flush(x * x)) * np.float32(1 / HD)) + np.float32(1e-6))[..., None]
        return bf16r(flush(bf16r(flush(bf16r(flush(x * r)) * w)) * sigmoid(z).reshape(x.shape))).reshape(o.shape)

    for n in (1, 8, 200):
        o, z, w, y = rows(n * VH, HD).reshape(n, -1), values(n, VH * HD, lo=-4, hi=7), values(HD, lo=-2, hi=2), room((n, VH * HD))
        lib.stbl_qw_gdn_out(y, dev(o), dev(z), dev(bf16(w)), n, VH, HF, None)
        sync()
        same(f"gdn_out, {n} positions", y, gated(o, z, w))
        want = (norm64(o.reshape(-1, VH, HD), w, 1e-6).reshape(n, -1)) * sigmoid64(z)
        near("  in double", y, want, 3 * HALF, np.maximum(np.abs(want), TINY))
    one = np.arange(HD)[None]
    x, z, w, y = beside(few(64 * VH, one), 0, one).reshape(64, -1), values(64, VH * HD, lo=-4, hi=3), values(HD, lo=-2, hi=2), room((64, VH * HD))
    lib.stbl_qw_gdn_out(y, dev(x), dev(z), dev(bf16(w)), 64, VH, HF, None)
    sync()
    same("gdn_out, to the last bit", y, gated(x, z, w))


# ---- the sparse attention and its indexer ----

SDPA = 2  # `mode` for the attention's form
QH, KVH, QD, CAP = 16, 2, 256, 2064  # query heads, heads of keys and values, their width; how many positions a row of `sel` holds
IH, ID, TOP = 4, 128, 512  # the indexer's heads and their width, the groups of 4 positions that it chooses
EACH = {k: np.arange(k)[None] for k in (QD, ID)}  # the order of a sum to which each thread brings one value
ANGLES = np.arange(32768)[:, None] * 1e7 ** (-np.arange(32) / 32)
CS = np.concatenate([np.cos(ANGLES), np.sin(ANGLES)], 1).astype(np.float32)  # [position][cos 32 | sin 32]


def turn(x, p):
    """Rows of BF16 values whose first 64 are turned to the positions p"""
    c, s = bf16r(CS[p, :32]), bf16r(CS[p, 32:])
    a, b = x[..., :32], x[..., 32:64]

    def two(u, v):
        return bf16r(flush(bf16r(flush(u)) + bf16r(flush(v))))

    return np.concatenate([two(a * c, -b * s), two(b * c, a * s), x[..., 64:]], -1)


def turned_in_double(name, got, x, w, p):
    """The rows of x over their rms, times 1 + w, turned to the positions p, in double"""
    x = norm64(x, 1 + w.astype(np.float64), 1e-6)
    a, b, c, s = x[..., :32], x[..., 32:64], CS[p, :32].astype(np.float64), CS[p, 32:].astype(np.float64)
    size = np.concatenate([np.abs(a * c) + np.abs(b * s), np.abs(b * c) + np.abs(a * s), np.abs(x[..., 64:])], -1)
    near(name, got, np.concatenate([a * c - b * s, b * c + a * s, x[..., 64:]], -1), 4 * HALF, np.maximum(size, TINY))


def test_qk_post():
    def run(name, x, k, wq, wk, p0):
        n, p = len(x), np.arange(p0, p0 + len(x))[:, None]
        raw = np.concatenate([x, floats(n, QH, QD)], -1)
        q, gate, key = room((n, QH, QD)), room((n, QH, QD)), room((n, KVH, QD))
        lib.stbl_qw_qk_post(q, gate, key, dev(raw), dev(k), dev(bf16(wq)), dev(bf16(wk)), dev(CS), p0, n, QH, SDPA, None, -1, 0)
        sync()
        same(f"qk_post, {name}: the queries", q, turn(norm(x, wq, EACH[QD]), p))
        same("  their gates", gate, raw[..., QD:])
        same("  the keys", key, turn(norm(k, wk, EACH[QD]), p))
        return q, key, p

    for n, p0 in (1, 0), (3, 1000), (8, 32760):
        x, k = rows(n * QH, QD).reshape(n, QH, QD), rows(n * KVH, QD).reshape(n, KVH, QD)
        wq, wk = values(QD, lo=-8, hi=2), values(QD, lo=-8, hi=2)
        wq[70] = -1
        q, key, p = run(f"positions {p0} to {p0 + n - 1}", x, k, wq, wk, p0)
        turned_in_double("  in double", q, x, wq, p)
        turned_in_double("  the keys", key, k, wk, p)
    wq, wk = values(QD, lo=-8, hi=-1), values(QD, lo=-8, hi=-1)
    run("to the last bit", *(beside(few(64 * h, EACH[QD]), w, EACH[QD]).reshape(64, h, QD) for h, w in ((QH, wq), (KVH, wk))), wq, wk, 100)


def test_kv_write():
    kc, vc = room((64, KVH, QD), np.uint16), room((64, KVH, QD), np.uint16)
    want_k, want_v = kc.np.copy(), vc.np.copy()
    for p0, n in (0, 1), (1, 3), (56, 8), (2, 1):
        k, v = floats(n, KVH, QD), middles(n, KVH, QD).astype(np.float32)
        lib.stbl_qw_kv_write(kc, vc, dev(k), dev(v), p0, n, 0, 0, None)
        want_k[p0 : p0 + n], want_v[p0 : p0 + n] = bf16(k), bf16(v)
    sync()
    same("kv_write: the keys", kc, want_k)
    same("  the values, each in the middle of two of BF16", vc, want_v)


def test_idx_post():
    def run(name, x, w, p0):
        n, p = len(x), np.arange(p0, p0 + len(x))[:, None]
        k, iq, ik = floats(n, ID), room((n, IH, ID)), room((p0 + n + 1, ID), np.uint16)
        want = ik.np.copy()
        want[p0 : p0 + n] = bf16(k)
        lib.stbl_qw_idx_post(iq, ik, dev(np.concatenate([x.reshape(n, -1), k], 1)), dev(bf16(w)), dev(CS), p0, n, 0, None, -1, 0)
        sync()
        same(f"idx_post, {name}: the queries", iq, turn(norm(x, w, EACH[ID]), p))
        same("  the keys", ik, want)
        return iq, p

    for n, p0 in (1, 0), (3, 1000), (8, 32760):
        x, w = rows(n * IH, ID).reshape(n, IH, ID), values(ID, lo=-8, hi=2)
        iq, p = run(f"positions {p0} to {p0 + n - 1}", x, w, p0)
        turned_in_double("  in double", iq, x, w, p)
    w = values(ID, lo=-8, hi=-1)
    run("to the last bit", beside(few(256 * IH, EACH[ID]), w, EACH[ID]).reshape(256, IH, ID), w, 100)


def test_idx_pool():
    def mean(k):
        s = np.float32(0)
        for t in range(4):
            s = flush(s + k[:, t])
        return bf16r(flush(s * np.float32(0.25)))

    k = rows(4 * 600, ID).reshape(600, 4, ID)
    # from group 300 on two of the four keys cancel each other, and the other two are small: what is left of the sum shows its order
    c = np.arange(300 * ID)
    a, b = rng.permuted(np.tile(np.arange(4), (c.size, 1)), axis=1)[:, :2].T
    y = values(c.size, 4, lo=-24, hi=-18)
    y[c, a] = values(c.size, lo=-1, hi=1)
    y[c, b] = -y[c, a]
    k[300:] = y.reshape(300, ID, 4).swapaxes(1, 2)
    ik, w = dev(bf16(k.reshape(-1, ID))), values(ID, lo=-8, hi=2)
    for g0, count in (0, 1), (1, 2), (37, 563):
        gk, g = room((count, ID)), np.arange(g0, g0 + count)
        lib.stbl_qw_idx_pool(gk, ik, dev(bf16(w)), dev(CS), g0, count, 0, None)
        sync()
        x = mean(k[g])
        same(f"idx_pool, groups {g0} to {g0 + count - 1}", gk, turn(norm(x, w, EACH[ID]), 4 * g))
        turned_in_double("  in double", gk, x, w, 4 * g)


def group_scores(q, gk):
    """[group]: the sum over the 4 heads of max(q.k, 0) / sqrt(128). A warp makes a head's product, each lane from 4 values."""
    s, tot = np.float32(0), np.float32(0)
    for e in range(0, ID, 32):
        s = flush(s + flush(q[:, None, e : e + 32] * gk[:, e : e + 32]))
    for head in np.maximum(bfly_sum(s), np.float32(0)):
        tot = flush(tot + head)
    return flush(tot * np.float32(0.0883883461356163))


def test_idx_select():
    def run(name, p0, n, q, gk):
        G, gcap = (p0 + n) // 4, len(gk) + 3
        sel, nsel, score = room((n, CAP), np.int32), room(n, np.int32), room((n, gcap))
        want, want_n, want_s = sel.np.copy(), nsel.np.copy(), score.np.copy()
        for j in range(n):
            p = p0 + j
            whole = (p + 1) // 4
            s = group_scores(q[j], gk[:whole])
            if G > TOP:
                want_s[j, :whole] = s
            groups = np.sort(np.lexsort((np.arange(whole), -s))[:TOP])
            at = np.concatenate([(4 * groups[:, None] + np.arange(4)).reshape(-1), np.arange(4 * whole, p + 1)])
            want[j, : len(at)], want_n[j] = at, len(at)
        lib.stbl_qw_idx_select(sel, nsel, score, gcap, dev(q), dev(gk), p0, n, CAP, 0, None, -1, 0)
        sync()
        same(f"idx_select, {name}: the positions", sel, want)
        same("  how many", nsel, want_n)
        same("  the scores", score, want_s)

    gk = values(8192, ID, lo=-4, hi=1)
    for p0, n in (0, 8), (900, 1), (2043, 8), (2051, 1), (4090, 8), (8188, 4), (32760, 8):
        run(f"positions {p0} to {p0 + n - 1}", p0, n, values(n, IH, ID, lo=-4, hi=1), gk)
    q = values(8, IH, ID, lo=-4, hi=1)
    run("scores of many sizes", 20000, 8, q, gk * np.exp2(rng.integers(-30, 30, (8192, 1))).astype(np.float32))
    run("40 keys for all the groups", 20000, 8, q, gk[rng.integers(0, 40, 8192)])
    few_ = np.where(rng.random((8192, 1)) < 0.03, np.float32(1), np.float32(-1)) * np.abs(gk)
    run("most scores 0", 20000, 8, np.abs(q), few_)


def softmax(q, K, tok):
    """What the attention's keys weigh for the heads of one position: y goes through the blocks of 128 positions. bf16(p) [16][keys]; for each
    block where its keys end and how much a new largest y takes from what was before, [16]; the sum of all p, [16]"""
    y = np.zeros((QH, len(tok)), np.float32)
    for d in range(QD):
        y = fma(q[:, d, None], K[:, :, d].T, y)
    y = flush(flush(y * np.float32(0.0625)) * np.float32(1.4426950408889634))
    ends, rises, P = [*(np.nonzero(np.diff(tok // 128))[0] + 1), len(tok)], [], np.zeros_like(y)
    m, s = np.full(QH, -np.inf, np.float32), np.zeros(QH, np.float32)
    for i0, i1 in zip([0, *ends], ends):
        before, m = m, np.maximum(m, y[:, i0:i1].max(1))
        rises.append(np.where(before < m, exp2f(before - m), np.float32(1)))
        s = flush(s * rises[-1])
        p, column = exp2f(y[:, i0:i1] - m[:, None]), np.zeros((QH, 128), np.float32)
        P[:, i0:i1], column[:, tok[i0:i1] % 128] = bf16r(p), p
        lanes = np.float32(0)
        for c in np.moveaxis(column.reshape(QH, 4, 4, 4, 2), (2, 4), (0, 1)).reshape(8, QH, 4, 4):  # [columns of a lane][head][warp][lane]
            lanes = lanes + c
        for w in ((lanes[..., 0] + lanes[..., 1]) + (lanes[..., 2] + lanes[..., 3])).T:
            s = s + w
    return P, ends, rises, s


def attend(q, gate, K, V, tok, p):
    """The outputs [16][256] of position p from the keys and values [keys][16][256] of the positions tok, as torch's sdpa has them"""
    P, ends, rises, s = softmax(q, K, tok)
    D, inv = np.zeros((QH, QD), np.float32), (1 / s)[:, None]
    for i0, i1, r in zip([0, *ends], ends, rises):
        O, r = np.zeros_like(D), r[:, None]
        for i in range(i0, i1):
            O = fma(P[:, i, None], V[i], O)
        own = tok[i0] // 128 == p // 128
        D = fma(inv, O, flush(flush(inv * r) * D)) if own else fma(r, D, O)
    if not own:
        D = flush(inv * D)
    return bf16r(flush(bf16r(D) * bf16r(sigmoid(gate))))


def test_qsa_attn():
    heads = np.arange(QH) // (QH // KVH)

    def some(p, groups):
        """The positions of these groups of 4, and those behind the last whole one"""
        return np.concatenate([(4 * np.sort(groups)[:, None] + np.arange(4)).reshape(-1), np.arange((p + 1) // 4 * 4, p + 1)]).astype(np.int32)

    def run(name, p0, toks, q, gate, K, V, double=True):
        """K, V [positions][2][256], of which only the rows in toks are used"""
        n, used = len(toks), np.unique(np.concatenate(toks))
        sel = np.full((n, CAP), len(K), np.int32)
        for row, tok in zip(sel, toks):
            row[: len(tok)] = tok
        kc, vc = np.full((2, len(K) + 1, KVH, QD), 0x7FC0, np.uint16)  # (NaN where nothing is chosen)
        kc[used], vc[used] = bf16(K[used]), bf16(V[used])
        o = room((n, QH, QD))
        lib.stbl_qw_qsa_attn(o, dev(q), dev(gate), dev(kc), dev(vc), dev(sel), dev(np.array([len(t) for t in toks], np.int32)), p0, n, QH, 0,
                             SDPA, 0, 1, None, None, -1, 0)
        sync()
        same(f"qsa_attn, {name}", o, np.stack([attend(q[j], gate[j], K[t][:, heads], V[t][:, heads], t, p0 + j) for j, t in enumerate(toks)]))
        if not double:
            return
        want, size = np.zeros((2, n, QH, QD))
        for j, t in enumerate(toks):
            y = np.einsum("hd,khd->hk", q[j], K[t][:, heads], dtype=np.float64) / 16
            y = np.exp(y - y.max(1, keepdims=True))
            y /= y.sum(1, keepdims=True)
            want[j], size[j] = (np.einsum("hk,khd->hd", y, v) * sigmoid64(gate[j]) for v in (V[t][:, heads], np.abs(V[t][:, heads])))
        near("  in double", o, want, 4.2 * HALF, np.maximum(size, TINY))

    def inputs(n, length):
        return (values(n, QH, QD, lo=-3, hi=1), values(n, QH, QD, lo=-3, hi=3), *(values(length, KVH, QD, lo=-3, hi=1) for _ in range(2)))

    for p0, n in (0, 8), (124, 8), (2047, 2):
        run(f"positions {p0} to {p0 + n - 1}, all before them", p0, [np.arange(p0 + j + 1, dtype=np.int32) for j in range(n)], *inputs(n, p0 + n))
    for name, p0, lo, hi in ("512 groups of 8176", 32705, 0, 8176), ("none in the last block", 32703, 40, 8160), ("none in the first", 5000, 40, 1250):
        toks = [some(p0 + j, rng.permutation(np.arange(lo, hi))[:TOP]) for j in range(2 if "last" not in name else 1)]
        run(f"{name}, positions {p0} to {p0 + len(toks) - 1}", p0, toks, *inputs(len(toks), p0 + len(toks)))
    # products that cancel each other: of the second half of a head's values, and of the second half of a block's keys. What is left are the
    # rounding errors, which show the order of the additions.
    q, gate, K, V = inputs(1, 384)
    q, K = q * 256, K * 256
    q[..., 128:], K[..., 128:] = q[..., :128], -K[..., :128]
    run("the order of the products of q and k", 383, [np.arange(384, dtype=np.int32)], q, gate, K, V, double=False)
    q, gate, K, V = inputs(1, 384)
    for b in range(0, 384, 128):
        K[b + 64 : b + 128], V[b + 64 : b + 128] = K[b : b + 64], -V[b : b + 64]
    run("the order of the products of p and v", 383, [np.arange(384, dtype=np.int32)], q, gate, K, V, double=False)
    # values that bring D beside the middle of two BF16 values, by four of the keys: for each column in one of the heads that share them
    d, k, p = np.arange(QD), np.arange(KVH)[:, None], 1023
    for turns in range(24):
        q, _, K, V = inputs(1, p + 1)
        groups = rng.permutation(192 if turns % 3 else 224)[: rng.integers(5, 80)]
        if turns % 2:  # keys in the last block, too, where the position itself is
            groups = np.append(groups, 224 + rng.permutation(32)[: rng.integers(1, 9)])
        tok = some(p, groups)
        P, ends, rises, s = softmax(q[0], K[tok][:, heads], tok)
        block = np.searchsorted(ends, np.arange(len(tok)), side="right")
        later = np.stack([np.prod(np.asarray(rises, np.float64)[b + 1 :], 0) for b in range(len(ends))])
        weigh = P.astype(np.float64).T * later[block] / s  # [key][head]
        V[...], rest = 0, middles(KVH, QD)
        for i in rng.permutation(len(tok))[:4]:
            w = weigh[i][k * 8 + d % 8]
            V[tok[i]] = bf16r(np.where(w > 0, rest / np.where(w > 0, w, 1), 0).astype(np.float32))
            rest = rest - w * V[tok[i]]
        where = f"{len(tok)} keys in {len(ends)} blocks" + (", the position's own among them" if turns % 2 else "")
        run(f"to the last bit, {where}", p, [tok], q, np.full((1, QH, QD), 30, np.float32), K, V, double=False)


# ---- the n-gram layer ----

RING_U = 17  # rows of the convolution's ring: 9 positions back and 8 of a pass


def through(X, key, val, wk, wq):
    """What the streams' gates let through of the values: [n][4][D]"""
    p, dot = bf16r(flush(norm(key, wk, COLUMNS) * norm(X, wq, COLUMNS))), np.float32(0)
    for at in COLUMNS:
        dot = flush(dot + p[..., at])
    g = bf16r(flush(bf16r(bfly_sum(dot)) * (1 / np.float32(D**0.5))))
    root = bf16r(np.sqrt(np.maximum(np.abs(g), bf16r(np.float32(1e-6)))))
    return bf16r(flush(bf16r(sigmoid(root * np.sign(g)))[..., None] * val[:, None]))


def through_in_double(X, key, val, wk, wq):
    """The same in double: the middle of what it may be, and how far it may be off. Where the product is small its root shows every error."""
    k, q = (norm64(x, 1 + w.astype(np.float64), 1e-6) for x, w in ((key, wk), (X, wq)))
    g, off = (k * q).sum(-1) / D**0.5, 12 * HALF * np.sqrt((k * q * k * q).sum(-1) / D) + 3 * HALF * np.abs((k * q).sum(-1)) / D**0.5
    lo, hi = (sigmoid64(np.sign(x) * np.sqrt(np.maximum(np.abs(x), 1e-6)))[..., None] for x in (g - off, g + off))
    return (lo + hi) / 2 * val[:, None], ((hi - lo) / 2 + 3 * HALF * hi) * np.abs(val[:, None])


def test_ple():
    wk, wq, wu = (values(HC, D, lo=-8, hi=1) for _ in range(3))
    w = values(HC * D, 4, lo=-3, hi=1)
    ring, U = room((RING_U, HC, D)), np.zeros((9, HC, D), np.float32)  # (positions -9 .. -1)
    ring.np[...] = 1e3  # (so that a read of a row that nobody wrote shows)
    weights = [dev(bf16(x)) for x in (wk, wq, wu, w)]

    def run(X, key, val, p0):
        n = len(X)
        x, v = room(X.shape), room(X.shape)
        x.np[...], v.np[...] = X, key
        lib.stbl_qw_ple(x, v, dev(val), *weights, ring, RING_U, p0, n, 1, D, HF, None, -1, 0)
        sync()
        return x, v

    def conv(U, w):
        """What the convolution adds to the last positions of U, all but the first 9"""
        s = np.float32(0)
        for i in range(4):
            s = flush(s + flush(U[3 * i : len(U) - 9 + 3 * i] * w.reshape(HC, D, 4)[..., i]))
        return bf16r(silu(bf16r(s)))

    p = 0
    for n in 1, 1, 3, 8, 1, 20, 2:
        X, key, val = rows(n * HC, D).reshape(n, HC, D), rows(n * HC, D)[::-1].reshape(n, HC, D), rows(n, D)
        x, v = run(X, key, val, p)
        V = through(X, key, val, wk, wq)
        U = np.concatenate([U, norm(V, wu, COLUMNS)])
        act = conv(U[-9 - n :], w)
        same(f"ple, positions {p} to {p + n - 1}: what the gates let through", v, V)
        mid, off = through_in_double(X, key, val, wk, wq)
        near("  in double", v, mid, 1, np.maximum(off, 2.0**-126))
        same("  the streams", x, bf16r(flush(X + bf16r(flush(V + act)))))
        near("  in double", x, X.astype(np.float64) + V + act, 2 * HALF, np.maximum(np.abs(X) + np.abs(V) + np.abs(act), TINY))
        p += n
    last = np.zeros((RING_U, HC, D), np.float32)
    for q in range(p - RING_U, p):
        last[q % RING_U] = U[9 + q]
    same("  the ring holds the last positions", ring, last)
    parts = np.stack([U[3 * i : len(U) - 9 + 3 * i].astype(np.float64) * w.reshape(HC, D, 4)[..., i] for i in range(4)])
    near("  the convolutions in double", conv(U, w), silu64(parts.sum(0)), 1, 2.2 * HALF * np.abs(parts).sum(0) + 1e-37)
    # a convolution of which two products cancel each other shows the order of the rest
    c = np.arange(HC * D)
    a, b = rng.permuted(np.tile(np.arange(4), (HC * D, 1)), axis=1)[:, :2].T
    u, w2 = values(4, HC * D, lo=-12, hi=12), w.copy()
    u[b, c], w2[c, b] = u[a, c], -w2[c, a]
    p, weights[3] = 100, dev(bf16(w2))
    ring.np[(p - 9 + 3 * np.arange(3)) % RING_U] = u[:3].reshape(3, HC, D)
    X, key, val = np.zeros((1, HC, D), np.float32), rows(HC, D)[None], rows(1, D)
    x, v = run(X, key, val, p)
    s = np.float32(0)
    U = [*u[:3].reshape(3, HC, D), norm(v.np[0], wu, COLUMNS)]
    for i in range(4):
        s = flush(s + flush(U[i] * w2.reshape(HC, D, 4)[..., i]))
    same("ple, the order of the convolution", x, bf16r(flush(v.np + bf16r(silu(bf16r(s)))))[:])
    # products of key and stream that cancel each other: what is left of their sum are the rounding errors, which show the order of the additions
    # (with weights so large that it is more than the 1e-6 which |g| is at least)
    a, b = rng.permutation(D).reshape(2, -1)
    X, key = (values(8, HC, D, lo=-8, hi=8) for _ in range(2))
    w2 = [values(HC, D, lo=8, hi=12) for _ in range(2)]
    for x, y in ((X, -X), (key, key), *zip(w2, w2)):
        x[..., b] = y[..., a]
    weights[:2], val = [dev(bf16(x)) for x in w2], rows(8, D)
    same("ple, the order of the gates' products", run(X, key, val, 0)[1], through(X, key, val, *w2))
    # products of key and stream beside the middle of two BF16 values, by three of their columns: these show their last bit. (The rows' rms is
    # about 1 and the weights are 0, so the norms are the rows.)
    n = 200
    weights[:2] = [dev(bf16(np.zeros((HC, D))))] * 2
    X = rng.standard_normal((n, HC, D))
    key = rng.standard_normal((n, HC, D)) + rng.uniform(0.02, 0.4, (n, HC, 1)) * X
    X, key = (bf16r((x / np.sqrt((x * x).mean(-1, keepdims=True))).astype(np.float32)) for x in (X, key))
    X[..., :3], key[..., :3] = 1, 0
    s = bf16r(X * key).astype(np.float64).sum(-1)
    step = np.exp2(np.floor(np.log2(np.abs(s))) - 7)
    rest = (np.floor(s / step) + 0.5) * step - s
    for i in range(3):
        key[..., i] = bf16r(rest.astype(np.float32))
        rest -= key[..., i]
    val = values(n, D)
    same("ple, to the last bit of the gates' products", run(X, key, val, 0)[1], through(X, key, val, *np.zeros((2, HC, D), np.float32)))


def test_ngram_bf16():
    for n in 1, 8, 33:
        c, e = rng.integers(0, 0x7F80, (n, D)).astype(np.uint16) | rng.integers(0, 2, (n, D)).astype(np.uint16) << 15, room((n, D))
        lib.stbl_qw_ngram_bf16(e, dev(c), n, D, None)
        sync()
        same(f"ngram_bf16, {n} positions", e, f32(c))


def test_ngram_fp8():
    codes = np.arange(256, dtype=np.uint8)[np.arange(256) & 0x7F != 0x7F]  # (without NaN)
    for n, scale in (1, 1.0), (8, 0.01123046875), (33, 3.265625):  # (a BF16 value in the release: some products are in the middle of two)
        c, e = rng.choice(codes, (n, D)), room((n, D))
        c[0, : len(codes)] = codes
        lib.stbl_qw_ngram_fp8(e, dev(c), scale, n, D, None)
        sync()
        same(f"ngram_fp8, {n} positions, a scale of {scale}", e, bf16r(E4M3[c] * np.float32(scale)))


# ---- the router, the experts and the output head ----


def test_router():
    """The router's softmax over 256 experts, on a stream that has it (metal/ops/router_softmax.metal)"""
    lib.stbl_router_softmax_set(None, 256, 1)  # (kernels.h: STBL_RS_TORCH)
    for n in (1, 3, 8, 200):
        x = floats(n, 256, lo=-6, hi=3) * np.float32([1, 0.001, 8])[np.arange(n) % 3, None]  # (all alike, and some so far apart that p is 0)
        h, own = room((n, 256), pinned=True), room((n, 256))
        own.np[...] = x
        lib.stbl_sigmoid_to(h, dev(x), n * 256, None)
        lib.stbl_sigmoid(own, n * 256, None)
        sync()
        v, s = bf16r(x), np.float32(0)
        e = expf(v - v.max(1, keepdims=True))
        for i in range(0, 256, 32):
            s = s + e[:, i : i + 32]
        want = flush(e / warp_sum(s)[:, None])
        same(f"the router's softmax, {n} rows", h, want)
        same("  in place", own, want)
        d = v.astype(np.float64) - v.max(1, keepdims=True)
        p = np.exp(d) / np.exp(d).sum(1, keepdims=True)
        near("  in double", h, p, 2.0**-21, np.maximum(p * (1 - d / 8), 2.0**-104))
    lib.stbl_router_softmax_set(None, 0, 0)


def test_experts():
    """The products of several experts with their own columns, which lie anywhere"""
    for r, k, cols in (1024, 2048, (1,) * 8), (2048, 512, (3, 1, 8, 0, 2, 5, 4, 7, 6, 1, 1, 8, 2, 1, 3, 1)), (20, 96, (8, 2, 8)), (7, 32, (1, 4)), (1, 64, (3,)):
        w, x, n = [take_back(values(r, k)) for _ in cols], twice(floats(sum(cols), k)), sum(cols)
        at_x, at_y = rng.permutation(n).tolist(), rng.permutation(n).tolist()
        dw, dx = [dev(bf16(m)) for m in w], dev((n, k + 5))
        dx.np[at_x, :k] = x
        first = np.cumsum((0,) + cols).tolist()
        X, Y = ((ctypes.c_void_p * (8 * len(cols)))() for _ in range(2))
        products = np.concatenate([dots(m, x[a : a + c]) for m, a, c in zip(w, first, cols) if c])
        for rounded in 1, 0:
            y = room((n, r + 3))
            want = y.np.copy()
            want[at_y, :r] = bf16r(products) if rounded else products
            for j, c in enumerate(cols):
                for i in range(c):
                    X[8 * j + i], Y[8 * j + i] = dx.at(at_x[first[j] + i]), y.at(at_y[first[j] + i])
            W = (ctypes.c_void_p * len(cols))(*(m.ptr for m in dw))
            took = lib.stbl_qw_expert_bf16_gemv(W, (ctypes.c_int * len(cols))(*cols), X, Y, len(cols), r, k, rounded, None)
            sync()
            same(f"qw_expert_bf16_gemv, {len(cols)} experts of {r} x {k}, {n} columns{', rounded to BF16' if rounded else ''}", y, want)
            say("  it took them", took == 1)
        product("  in double", y.np[at_y[: cols[0]], :r], w[0], x[: cols[0]])
    # what it leaves to its caller, before anything runs: other widths, more columns or experts than a launch has, columns too far apart
    near_, far = (ctypes.c_void_p * 136)(*[dx.ptr] * 136), (ctypes.c_void_p * 8)(dx.ptr, dx.ptr + 2**34)
    asked = {"rows of 48 values": (1, 1, 48, near_), "9 columns": (9, 1, 64, near_), "17 experts": (1, 17, 64, near_), "no expert": (1, 0, 64, near_),
             "2^32 values between two columns": (2, 1, 64, far)}
    y = room((n, r + 3))
    want = y.np.copy()
    left = [lib.stbl_qw_expert_bf16_gemv((ctypes.c_void_p * 17)(*[dw[0].ptr] * 17), (ctypes.c_int * 17)(*[c] * 17), p, (ctypes.c_void_p * 136)(*[y.ptr] * 136), m, r, width, 1, None)
            for c, m, width, p in asked.values()]
    sync()
    same("  the rest it leaves to its caller", y, want)
    say("  and says so", left == [0] * len(asked), left)


def test_swiglu():
    for n, k, limit in (255, 256, 0), (3, 512, 0), (40, 100, 1.5):
        gu, mid = values(n, 2, k, lo=-8, hi=5), room((n, k))
        if n == 255:
            gu[:, 0], gu[:, 1] = FINITE.reshape(n, k), values(n, k, lo=-8, hi=0)
        lib.stbl_swiglu2_bf16(mid, dev(gu), n, k, limit, None)
        sync()
        g, u = gu[:, 0], gu[:, 1]
        if limit:
            g, u = np.minimum(g, np.float32(limit)), np.clip(u, np.float32(-limit), np.float32(limit))
        same(f"swiglu2_bf16, {n} x {k}{f', within {limit}' if limit else ''}", mid, bf16r(flush(bf16r(silu(g)) * u)))
        p = silu64(flush(g)) * u
        near("  in double", mid, p, 2 * HALF, np.maximum(np.abs(p), TINY))


def test_expert_sum():
    """The sum of the routed experts' outputs: this model's 4 sums of terms in BF16, and the other ways that moe_sum_wx has"""
    ways = [(1, 8, D, 4, 3, 1), (8, 8, D, 4, 3, 1), (40, 8, D, 4, 3, 1)] + [(5, 10, 300, lanes, flags, flags != 1) for lanes in (1, 3, 8) for flags in range(4)]
    for n, K, d, lanes, flags, with_shared in ways:
        e, w, order = values(n, K, d, lo=-24, hi=-18), rng.uniform(0.01, 1, (n, K)).astype(np.float32), np.argsort(rng.random((n, K)), 1)
        # two of a position's terms cancel each other, and the rest is small: what is left of the sum shows its order
        j = np.arange(n)
        a, b = np.argsort(rng.random((n, K)), 1)[:, :2].T
        e[j, order[j, a]] = values(n, d, lo=-1, hi=1)
        e[j, order[j, b]], w[j, b] = -e[j, order[j, a]], w[j, a]
        shared, s = values(n, d, lo=-26, hi=-18) if with_shared else None, np.zeros((lanes, n, d), np.float32)
        terms = np.stack([e[j, order[:, t]] for t in range(K)])
        for t in range(K):
            x, v = terms[t], w[:, t, None]
            s[t % lanes] = flush(s[t % lanes] + (bf16r(flush(x * bf16r(v))) if flags & 1 else flush(x * v)))
        want = s[0]
        for more in s[1:]:
            want = flush(want + more)
        want = bf16r(want) if flags & 2 else want
        want = bf16r(flush(want + shared) if with_shared else want)
        W, order = w.ctypes.data, order.astype(np.int32)
        outs = [room((n, d)) for _ in range(2)]
        for out, wide, short in (outs[0], dev(e), None), (outs[1], None, dev(bf16(e))):
            lib.stbl_moe_sum_wx(out, wide, short, dev(shared) if with_shared else None, W, order.ctypes.data, n, K, d, lanes, flags, None)
        sync()
        same(f"moe_sum_wx, {n} positions, {K} experts, {lanes} sums, flags {flags}{', and the shared expert' if with_shared else ''}", outs[0], want)
        same("  from outputs in BF16", outs[1], want)
        p = terms.astype(np.float64) * w.T[..., None]
        extra, two = shared if with_shared else np.zeros((n, d)), 2 * np.abs(p).max(0)
        near("  in double", outs[0], p.sum(0) + extra, 1, 3.1 * HALF * (np.abs(p).sum(0) - two + np.abs(extra)) + 2.0**-22 * two)


def test_head():
    """An output head whose logits are rounded to BF16, where many are equal: the lowest row of the greatest, by all the rows and by the screen"""
    r, k = 20000, 512
    w, x = values(r, k, lo=-6, hi=-3), floats(8, k, lo=-2, hi=2)
    for row in range(301, 340):  # rows that hardly differ
        w[row] = w[300] * np.where(rng.random(k) < 0.05, np.float32(1 + 2.0**-7), np.float32(1))
    w = bf16r(w)
    w[r // 2 :] = w[: r // 2]
    x[5:7] = w[300] * np.float32([[60], [0.3]])
    dw, dx, q6, cb, xn, y, z = dev(bf16(w)), dev(x), dev(lib.stbl_mx6_bytes(r, k), np.uint8), dev(r), dev(8), room((8, r)), dev((8, r))
    lib.stbl_quant_mx6(q6, dw, r, k, None), lib.stbl_head_bound_mx6(cb, dw, q6, r, k, None), lib.stbl_norm_ru(xn, dx, 8, k, None)
    lib.stbl_gemv_mx6_n(z, q6, dx, k, r, k, 8, None)
    lib.stbl_hb_open(dw, r, k)
    lib.stbl_gemv_bf16_n(y, dw, dx, k, r, k, 0, 0, 8, None)
    sync()
    exact = dots(w, x)
    same("the output head's logits are rounded to BF16", y, bf16r(exact))

    def screen(what, z, cb, cap=4096):
        """The candidates [n][r]: the rows whose upper ends reach the least number that rounds to the BF16 value of the greatest lower end"""
        n = len(z.np)
        lo, hi = (fma(s * cb.np, xn.np[:n, None], z.np) for s in np.float32([-1, 1]))
        lo, hi = (e + s * (np.abs(e) * np.float32(2.0**-20) + np.float32(1e-30)) for e, s in zip((lo, hi), np.float32([-1, 1])))
        top = lo.max(1)
        unit = flush((top.view(np.uint32) & 0x7F800000).view(np.float32) * np.float32(2.0**-7))
        cand = hi >= (top - np.where(top > 0, unit, 2 * unit))[:, None]
        number = cand.sum(1)
        logits = np.where(cand & (number <= cap)[:, None], y.np[:n], np.float32(-np.inf))
        best = np.where(number <= cap, logits.argmax(1), 0x7FFFFFFF)  # (argmax: the first of equal ones)
        scr, out = room(lib.stbl_head_screen_scratch(n, cap), np.uint8), room((n, 4), np.int32)
        lib.stbl_head_screen(out, z, cb, dw, dx, r, k, n, cap, scr, None)
        sync()
        same(f"its screen, {what}: {number.tolist()} candidates", out, np.stack([best, number, logits.max(1).view(np.int32), np.zeros(n)], 1).astype(np.int32))
        return cand, best

    for n in 1, 3, 8:
        best = screen(f"{n} positions", dev(z.np[:n]), cb)[1]
        say("  which finds the greatest of all the rows", np.array_equal(best, y.np[:n].argmax(1)))
    say("  where the exact logits have another one", (best != exact.argmax(1)).any(), f"at {(best != exact.argmax(1)).sum()} of 8 positions")
    screen("room for 50", z, cb, 50)
    # made-up scores without errors: rows up to 3 units of BF16 below the greatest one, which is above 0, below, or beside a power of two
    top = np.float32([1.5, 1, 1 - 2.0**-24, 2.0**-100, 0, -1, -1.5, -2 + 2.0**-23])
    z.np[...], cb.np[...] = -100, 0
    z.np[:, 5000:5301] = top[:, None] - np.float32([1, 1, 0.5, 2.0**-100, 2.0**-126, 1, 1, 1])[:, None] * np.linspace(0, 3 * 2.0**-7, 301)
    cand = screen("made-up scores", z, cb)[0]
    say("  with all rows that round to the greatest", cand[bf16r(z.np) == bf16r(top)[:, None]].all(), f"{(bf16r(z.np) == bf16r(top)[:, None]).sum(1).tolist()}")
    lib.stbl_hb_close(dw)


# ---- the experts of the FP8 release ----


def fp8(x):
    """x [n][k] as the products take it: for each 128 values the codes over their scale, and behind all codes the scales. (Bytes, and the scales)"""
    b = x.reshape(len(x), -1, 128)
    s = flush(np.abs(b).max(-1) * np.float32(1 / 448))
    c = e4m3(b / np.maximum(s, np.float32(1e-12))[..., None])
    return np.concatenate([c.reshape(len(x), -1), s.view(np.uint8).reshape(len(x), -1)], 1), s


def fp8_inputs(n, k):
    """Rows whose blocks have every kind of value: ordinary ones, with a scale of 1 also those in the middle of two codes, one value alone, none, and
    values so small that the scale is not taken"""
    x = floats(n, k, lo=-12, hi=4)
    b = x.reshape(-1, 128)
    codes = np.sort(np.abs(E4M3[np.isfinite(E4M3)]))
    middle = (codes[1:] + codes[:-1]).astype(np.float32) / 2
    b[1::6] = rng.choice(middle, b[1::6].shape) * rng.choice(np.float32([-1, 1]), b[1::6].shape)
    b[1::6, 0] = 448
    b[2::6, np.arange(128) != 77] = 0
    b[3::6] = np.float32(-0.0)
    b[4::6] *= np.float32(2.0**-40)
    return x


def test_fp8_quant():
    for n, k in (1, 128), (3, 512), (40, 2048):
        x, wide = fp8_inputs(n, k), room((n, 2 * k), np.uint8)
        dx = dev((n, k + 7))
        dx.np[:, :k] = x
        want = wide.np.copy()
        want[:, : k + k // 32], s = fp8(x)
        lib.stbl_act_quant_b128(wide, k // 2, dx, k + 7, k, n, None)
        sync()
        same(f"act_quant_b128, {n} x {k}", wide, want)
        say("  its bytes", lib.stbl_qa128_floats(k) * 4 == k + k // 32)
        # (the codes are over a scale of at least 1e-12, and the scale beside them is the smaller one: as in the official code, such values shrink)
        s = s.reshape(-1, 1).astype(np.float64)
        b = x.reshape(-1, 128) * s / np.maximum(s, 1e-12)
        near("  in double", E4M3[wide.np[:, :k]].reshape(-1, 128) * s, b, 1, np.maximum(np.abs(b) / 15.99, s / 1023 + 1e-300))


def fp8_dots(w, ws, x, xs):
    """[columns][rows]: the codes w [rows][k] and x [columns][k], a scale ws for each block of 128 x 128, and xs for 128 values. The products in a
    block are added in pairs, those 8 apart first, then 4, 2, 1, 16, 32 and 64 apart; its sum times its scales goes to that of the blocks before it."""
    t = np.zeros((len(x), len(w)), np.float32)
    for b in range(w.shape[1] // 128):
        p = (E4M3[x[:, None, b * 128 : b * 128 + 128]] * E4M3[w[None, :, b * 128 : b * 128 + 128]]).reshape(t.shape + (8, 16))
        for o in 8, 4, 2, 1:
            p = p[..., :o] + p[..., o:]
        p = p[..., 0]
        for _ in range(3):
            p = p[..., ::2] + p[..., 1::2]
        t = fma(flush(p[..., 0] * xs[:, b, None]), ws[np.arange(len(w)) // 128, b], t)
    return t


def fp8_codes(*shape, lo, hi):
    """Random codes of both signs, whose magnitudes are those of the codes from lo to hi"""
    return rng.integers(lo, hi + 1, shape, np.uint8) | rng.choice(np.uint8([0, 0x80]), shape)


def test_fp8_experts():
    """The products of several experts with their own columns, which lie anywhere. In each block 16 large products cancel each other in pairs, and in
    every other row and column the second half of the blocks takes away what the first one adds: what is left shows the order of the additions, and
    each fma."""
    for r, k, cols in (512, 2048, (1,) * 16), (2048, 512, (3, 1, 8, 0, 2, 5, 4, 7, 6, 1, 1, 8, 2, 1, 3, 1)), (128, 512, (8, 2, 8)), (256, 1024, (4,) * 20):
        n, blocks, first = sum(cols), k // 128, np.cumsum((0,) + cols).tolist()
        x, xs = fp8_codes(n, k, lo=0, hi=0x27), np.exp2(rng.uniform(-10, -4, (n, blocks))).astype(np.float32)
        w = [fp8_codes(r, k, lo=0, hi=0x27) for _ in cols]
        ws = [np.exp2(rng.uniform(-14, -8, (r // 128, blocks))).astype(np.float32) for _ in cols]
        for b in range(blocks):
            at = rng.permutation(128)[:16] + b * 128
            for m, minus in (x, 0), *((m, 0x80) for m in w):
                m[:, at] = fp8_codes(len(m), 16, lo=0x68, hi=0x7E)  # (from 64 to 448, and the others are below 1/4)
                m[:, at[8:]] = m[:, at[:8]] ^ minus
        x[1::2, k // 2 :], xs[1::2, blocks // 2 :] = x[1::2, : k // 2], xs[1::2, : blocks // 2]
        for m, s in zip(w, ws):
            m[1::2, k // 2 :], s[:, blocks // 2 :] = m[1::2, : k // 2] ^ 0x80, s[:, : blocks // 2]
        at_x, at_y = rng.permutation(n).tolist(), rng.permutation(n).tolist()
        dw, dx = [dev(np.concatenate([m.reshape(-1), s.reshape(-1).view(np.uint8)])) for m, s in zip(w, ws)], dev((n, k + k // 32 + 12), np.uint8)
        dx.np[at_x, :k], dx.np[at_x, k : k + k // 32] = x, xs.view(np.uint8).reshape(n, -1)
        X, Y = ((ctypes.c_void_p * (8 * len(cols)))() for _ in range(2))
        products = np.concatenate([fp8_dots(m, s, x[a : a + c], xs[a : a + c]) for m, s, a, c in zip(w, ws, first, cols) if c])
        for rounded in 1, 0:
            y = room((n, r + 3))
            want = y.np.copy()
            want[at_y, :r] = bf16r(products) if rounded else products
            for j, c in enumerate(cols):
                for i in range(c):
                    X[8 * j + i], Y[8 * j + i] = dx.at(at_x[first[j] + i]), y.at(at_y[first[j] + i])
            W, N = (ctypes.c_void_p * len(cols))(*(m.ptr for m in dw)), (ctypes.c_int * len(cols))(*cols)
            took = lib.stbl_gemv_fp8b_cols(W, N, X, Y, len(cols), r, k, rounded, 0, None)
            sync()
            same(f"gemv_fp8b_cols, {len(cols)} experts of {r} x {k}, {n} columns{', rounded to BF16' if rounded else ''}", y, want)
            say("  it took them", took == 1)
        c = cols[0]
        a, b = E4M3[x[:c]] * np.repeat(xs[:c], 128, 1).astype(np.float64), E4M3[w[0]] * np.repeat(np.repeat(ws[0], 128, 0), 128, 1).astype(np.float64)
        near("  in double", y.np[at_y[:c], :r], a @ b.T, 1, (blocks + 9) * 2.0**-24 * (np.abs(a) @ np.abs(b).T))


def test_fp8_swiglu():
    for n, k, ld, limit in (255, 256, 256, np.inf), (3, 512, 515, np.inf), (40, 128, 130, 1.5):
        g, u, mid = values(n, ld, lo=-8, hi=5), values(n, ld, lo=-8, hi=5), room((n, 4 * ld), np.uint8)
        if n == 255:
            g[:], u[:] = FINITE.reshape(n, k), values(n, k, lo=-8, hi=0)
        want, lim = mid.np.copy(), np.float32(limit)
        lib.stbl_glm_swiglu_q(mid, dev(g), dev(u), ld, n, k, limit, None)
        sync()
        g, u = np.minimum(g[:, :k], lim), np.clip(u[:, :k], -lim, lim)
        y = bf16r(flush(bf16r(silu(g)) * u))
        want[:, : k + k // 32] = fp8(y)[0]
        same(f"glm_swiglu_q, {n} x {k}{f', within {limit}' if limit < 9 else ''}", mid, want)


if __name__ == "__main__":
    tests(globals())
