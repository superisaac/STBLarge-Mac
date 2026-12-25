"""The kernels of NemoChonk-Nano's images on Metal (docs/metal.md, Phase 4 item 3): those of its vision tower
(models/mistral_large5/kernels_vision.metal) and the one that writes a sequence's image rows, against the same arithmetic in numpy, bit for
bit, and beside it the formula in double, within what the roundings of the result allow.
  python3 stbl/metal/test_vision_kernels.py [NAME...]    all tests, or those whose names begin so

The bits rest on how the GPU adds the products of its SIMD-group matrices, which metal/test_math.cpp tries.
"""
from harness import *

BITS, RES, GELU, SWIGLU, QKV = range(5)  # vision.h's kinds of a product
SL2 = np.float32(np.float64(np.float32(1 / np.sqrt(128.0))) * 1.4426950408889634074)


def codes(m):
    """BF16 values as device memory"""
    return dev(bf16(m))


# ---- gathers ----


def test_patches():
    for h, w, ps, kc in ((2, 4, 14, 592), (3, 5, 14, 588), (1, 1, 2, 16), (6, 2, 7, 200)):
        px = rng.integers(0, 65536, (4, h * ps, w * ps)).astype(np.uint16)  # (and values behind the three colours' that are nobody's)
        x = room((h * w, kc), np.uint16)
        lib.stbl_mv_patches(x, dev(px), h * ps, w * ps, ps, kc, None)
        sync()
        want = np.zeros((h * w, kc), np.uint16)
        want[:, : 3 * ps * ps] = px[:3].reshape(3, h, ps, w, ps).transpose(1, 3, 0, 2, 4).reshape(h * w, -1)
        same(f"the patches of {w} x {h} squares of {ps} pixels, in rows of {kc}", x, want)


def test_merge():
    for hp, wp, dim, m in ((4, 6, 256, 2), (2, 2, 512, 2), (6, 9, 64, 3), (2, 10, 2048, 2)):
        x = rng.integers(0, 65536, (hp, wp, dim)).astype(np.uint16)
        y = room((hp // m * (wp // m), dim * m * m), np.uint16)
        lib.stbl_mv_merge(y, dev(x), hp, wp, dim, m, None)
        sync()
        want = x.reshape(hp // m, m, wp // m, m, dim).transpose(0, 2, 4, 1, 3).reshape(y.np.shape)
        same(f"the merger's input from {wp} x {hp} patches, {m} x {m} at a time", y, want)


def test_embed_rows():
    for n, dim, hc in ((1, 3072, 3), (7, 3072, 3), (5, 100, 1)):
        src = rng.integers(0, 65536, (n, dim)).astype(np.uint16)
        src[(src & 0x7F80) == 0x7F80] &= 0x807F  # (no NaN)
        x = room((n, hc, dim))
        lib.stbl_qv_embed_rows(x, dev(src), n, dim, hc, None)
        sync()
        same(f"{n} image rows of {dim} features, {hc} copies", x, np.repeat(f32(src)[:, None], hc, 1))


# ---- the norm ----


def test_rmsnorm():
    eps = np.float32(1e-5)
    for n, dim in ((1, 2048), (37, 2048), (3, 256), (4, 128), (2, 3072)):
        x, w = values(n, dim, lo=-12, hi=6) * np.exp2(rng.integers(-60, 40, (n, 1))).astype(np.float32), values(dim, lo=-2, hi=1)
        x[1::4] = 0
        lanes = np.concatenate([x, np.zeros((n, -dim % 256), np.float32)], 1)
        with np.errstate(over="ignore"):
            r = rsqrtf(block_sum(chain(lanes, lanes, 256)) / np.float32(dim) + eps)
        want = bf16(flush(flush(x * r[:, None]) * w))
        for place in ("", ", in place"):
            y = room((n, dim), np.uint16)
            y.np[...] = bf16(x)
            lib.stbl_mv_rmsnorm(y, y if place else codes(x), codes(w), n, dim, eps, None)
            sync()
            same(f"the norm of {n} rows of {dim}{place}", y, want)
        exact = x / np.sqrt((x.astype(np.float64) ** 2).mean(1, keepdims=True) + 1e-5) * w
        near(f"and in double", f32(y.np), exact, 1, 2.0**-8 * 1.001 * np.abs(exact) + 2.0**-120)


# ---- the products ----


def sums(x, w):
    """[rows of x][rows of w]: the chain of the fused products over k = 0, 1, 2, ..."""
    c = np.zeros((len(x), len(w)), np.float32)
    for k in range(x.shape[1]):
        c = fma(x[:, None, k], w[None, :, k], c)
    return c


def gelu(x):
    x3 = flush(flush(x * x) * x)
    return bf16r(np.float32(0.5) * x * (1 + tanhf(np.float32(0.7978845608028654) * fma(np.float32(0.044715), x3, x))))


def silu(x):
    with np.errstate(over="ignore"):
        return bf16r(x / (1 + expf(-x)))


def rope_table(side, half=64):
    a = rng.uniform(0, 2 * np.pi, (side, half))
    return np.stack([np.cos(a), np.sin(a)], -1).astype(np.float32)


def rotate(v, cs):
    """v [..., hd]: the pairs times c + s i, cs [..., hd / 2, 2]"""
    a, b, c, s = v[..., 0::2], v[..., 1::2], cs[..., 0], cs[..., 1]
    return np.stack([bf16r(fma(a, c, -(b * s))), bf16r(fma(a, s, b * c))], -1).reshape(v.shape)


def patch_places(n, side):
    return np.stack([rng.integers(0, side, n), rng.integers(0, side, n)], 1).astype(np.int32)


def by_patch(cs, rc):
    """[patches][hd / 2][2]: the first half of the pairs turns with the patch's row, the second with its column"""
    half = cs.shape[1]
    return np.concatenate([cs[rc[:, 0], : half // 2], cs[rc[:, 1], half // 2 :]], 1)


def epilogue(kind, c, y, rc, cs, heads):
    """What a product leaves, from its sums c [n][rows]"""
    v, n = bf16r(c), len(c)
    if kind == RES:
        return bf16(y + v)
    if kind == GELU:
        return bf16(gelu(v))
    if kind == SWIGLU:
        g = v.reshape(n, -1, 2, 8)
        return bf16(silu(g[:, :, 0]) * g[:, :, 1]).reshape(n, -1)
    if kind == QKV:
        p = v.reshape(n, 3, heads, -1)
        p[:, :2] = rotate(p[:, :2], by_patch(cs, rc)[:, None, None])
        return bf16(p.transpose(1, 2, 0, 3))
    return bf16(v)


def linear(name, kind, n, rows, k, heads=0, clean=False):
    """One call against numpy. clean: ordinary numbers; else every other row of w takes back what its first half added, so that only the
    roundings are left, which show the order of the additions."""
    x, w = values(n, k, lo=-4, hi=2), values(rows, k, lo=-4, hi=2)
    if not clean:
        x, w = twice(x), take_back(w)
    rc, cs = patch_places(n, 9), rope_table(9)
    y0 = values(n, rows, lo=-12, hi=4)
    y = room({SWIGLU: (n, rows // 2), QKV: (3, heads, n, 128)}.get(kind, (n, rows)), np.uint16)
    if kind == RES:
        y.np[...] = bf16(y0)
    lib.stbl_mv_linear(kind, y, codes(x), codes(w), rows, k, n, dev(rc), dev(cs), heads, 128, None)
    sync()
    c = sums(x, w)
    same(f"{name}: {n} rows of {k} values by {rows}", y, epilogue(kind, c, y0, rc, cs, heads))
    if clean and kind == BITS:
        product("and in double", f32(y.np), w, x, 1 + 2.0**-8 * 1.001)


def test_products():
    # (a block has 64 positions and 64 rows, and takes 16 values of k at a time)
    for n, rows, k in ((1, 16, 16), (64, 64, 32), (65, 80, 592), (130, 144, 64), (31, 208, 1024), (5, 2048, 2048)):
        linear("the sums", BITS, n, rows, k)
    linear("the sums", BITS, 100, 96, 512, clean=True)
    linear("added to the stream", RES, 70, 144, 256)
    linear("added to the stream", RES, 3, 2048, 64, clean=True)


def test_gelu():
    linear("GELU", GELU, 70, 144, 256)
    linear("GELU", GELU, 3, 3072, 64, clean=True)
    # every BF16 value from 2^-20 to 2^20 as a sum: w has a single 1 in each row
    x = np.arange(0x3580, 0x4980, dtype=np.uint16)
    x = np.concatenate([x, x | 0x8000]).reshape(-1, 64)
    y = room(x.shape, np.uint16)
    lib.stbl_mv_linear(GELU, y, dev(x), codes(np.eye(64, dtype=np.float32)), 64, 64, len(x), None, None, 0, 0, None)
    sync()
    same("GELU of every BF16 value", y, bf16(gelu(f32(x))))
    v = f32(x).astype(np.float64)
    want = 0.5 * v * (1 + np.tanh(np.sqrt(2 / np.pi) * (v + 0.044715 * v**3)))
    near("and in double", f32(y.np), want, 1, 2.0**-8 * 1.001 * np.abs(want) + 2.0**-23 * np.abs(v))


def test_swiglu():
    linear("gates and ups", SWIGLU, 70, 144, 256)
    linear("gates and ups", SWIGLU, 3, 4096, 64, clean=True)
    x = np.arange(0x3580, 0x4980, dtype=np.uint16)
    x = np.concatenate([x, x | 0x8000]).reshape(-1, 64)
    w = np.zeros((128, 64), np.float32)  # row r: x's value r as a gate, then 1 (x's last column) as its up
    x[:, 63] = bf16(np.float32(1))
    for r in range(64):
        w[r // 8 * 16 + r % 8, r] = w[r // 8 * 16 + 8 + r % 8, 63] = 1
    y = room(x.shape, np.uint16)
    lib.stbl_mv_linear(SWIGLU, y, dev(x), codes(w), 128, 64, len(x), None, None, 0, 0, None)
    sync()
    same("the gate of every BF16 value", y, bf16(silu(f32(x))))
    v = f32(x).astype(np.float64)
    with np.errstate(over="ignore"):
        want = v / (1 + np.exp(-v))
    near("and in double", f32(y.np), want, 1, 2.0**-8 * 1.001 * np.abs(want) + 2.0**-121)  # (e^-x is infinite from x = -88.8 on)


def test_qkv():
    linear("q, k and v with their rotation", QKV, 70, 768, 256, heads=2)
    linear("q, k and v with their rotation", QKV, 5, 6144, 64, heads=16, clean=True)
    # pairs that are turned onto an axis: what is left there of two products is their roundings. Each row of w has a single 1.
    n, x = 70, values(70, 128, lo=-4, hi=2)
    a, b = x[:, 0::2], x[:, 1::2]
    cs = np.where(np.arange(64)[:, None] % 2, np.stack([b, a], -1), np.stack([-a, b], -1)) / np.hypot(a, b)[..., None]
    y, w = room((3, 1, n, 128), np.uint16), np.tile(np.eye(128, dtype=np.float32), (3, 1))
    rc = np.repeat(np.arange(n, dtype=np.int32)[:, None], 2, 1)
    lib.stbl_mv_linear(QKV, y, codes(x), codes(w), 384, 128, n, dev(rc), dev(cs.astype(np.float32)), 1, 128, None)
    sync()
    same("pairs turned onto an axis", y, epilogue(QKV, np.tile(x, (1, 3)), None, rc, cs.astype(np.float32), 1))


# ---- the attention ----


def attention(q, k, v):
    """The online softmax over the keys in tiles of 32, for the rows q of one head: BF16 codes"""
    n = len(k)
    s = sums(q, k)
    o, mx, l = np.zeros_like(q), np.full(len(q), -np.inf, np.float32), np.zeros(len(q), np.float32)
    for at in range(0, n, 32):
        t = np.full((len(q), 32), -np.inf, np.float32)
        t[:, : min(32, n - at)] = s[:, at : at + 32]
        m = np.maximum(mx, t.max(1))
        scale = exp2f((mx - m) * SL2)
        p = exp2f(fma(t, SL2, -(m * SL2)[:, None]))
        four = np.zeros((len(q), 2, 4), np.float32)
        for i in range(4):
            four = four + p.reshape(-1, 2, 4, 4)[:, :, i]
        half = (four[..., 0] + four[..., 1]) + (four[..., 2] + four[..., 3])
        l, mx = fma(l, scale, half[:, 0] + half[:, 1]), m
        o, p = flush(o * scale[:, None]), bf16r(p)
        for i in range(min(32, n - at)):
            o = fma(p[:, i, None], v[at + i], o)
    return bf16(o * (1 / l)[:, None])


def packed(heads, n, hi=0.0):
    """q, k and v whose largest scores come at places all over the keys, so that the sums are scaled again and again"""
    p = values(3, heads, n, 128, lo=-4, hi=hi)
    p[1] *= np.exp2(np.sort(rng.uniform(-3, 1, (heads, n, 1)), 1)).astype(np.float32)
    return bf16r(p)


def in_double(p, h, rows):
    s = p[0, h, rows].astype(np.float64) @ p[1, h].astype(np.float64).T / np.sqrt(128)
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True) @ p[2, h].astype(np.float64)


def test_attention():
    for n, heads, hi in ((1, 2, 0), (31, 1, 1), (32, 1, 2), (33, 3, 1), (64, 1, 1), (65, 2, 0), (200, 3, 1), (330, 1, 3)):
        p = packed(heads, n, hi)
        o = room((n, heads, 128), np.uint16)
        lib.stbl_mv_attention(o, codes(p), n, heads, None)
        sync()
        same(f"the attention of {n} rows, {heads} heads", o, np.stack([attention(p[0, h], p[1, h], p[2, h]) for h in range(heads)], 1))
        want = np.stack([in_double(p, h, slice(None)) for h in range(heads)], 1)
        near("and in double", f32(o.np), want, 2.0**-7)  # (of the largest value: p has 8 bits)


def test_attention_parts():
    # above 4,096 rows: launches over parts of the keys, for as many rows at a time as the memory for their sums allows
    n, heads = 4150, 2
    p = packed(heads, n, 1)
    pack = codes(p)
    some = np.unique(np.r_[0:3, 62:66, 1022:1026, 2046:2050, 4094:4098, 4147:4150, rng.integers(0, n, 12)])
    want = np.stack([attention(p[0, h, some], p[1, h], p[2, h]) for h in range(heads)], 1)
    whole = None
    for rows in (64, 1024, 1500, 2 * n):
        tmp, o = room((rows * heads * 130,)), room((n, heads, 128), np.uint16)
        lib.stbl_mv_attention_in(o, pack, n, heads, tmp, rows * heads * 520, None)
        sync()
        if whole is None:
            same(f"{len(some)} of {n} rows, in parts", o.np[some], want)
            whole = o.np.copy()
        same(f"all of them, the sums of {rows} rows at a time", o, whole)
        say("nothing was written behind the memory for the sums", all((m == 0xA5).all() for m in tmp.margins))


def test_attention_check():
    # what test_mistral_vision.py attn asks of the CUDA kernel
    out, err = (ctypes.c_longlong * 2)(), ctypes.create_string_buffer(512)
    for n, heads in ((1, 2), (4, 16), (63, 4), (200, 3), (1000, 2), (3025, 1)):
        rc = lib.stbl_mv_attn_check(n, heads, 7 + n, out, err, 512)
        say(f"stbl_mv_attn_check of {n} rows, {heads} heads", rc == 0 and out[0] <= 20000, f"off by at most {out[0] / 1e6:.6f} {err.value.decode()}")


if __name__ == "__main__":
    tests(globals())
