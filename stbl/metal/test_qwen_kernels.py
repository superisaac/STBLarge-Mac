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


if __name__ == "__main__":
    tests(globals())
