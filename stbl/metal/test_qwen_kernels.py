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


if __name__ == "__main__":
    tests(globals())
