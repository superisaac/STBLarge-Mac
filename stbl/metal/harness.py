"""What the tests of the Metal kernels are written with, in numpy: the library's C functions with the argument types of its headers,
memory of the GPU as arrays, the number formats that numpy has no type for, and the kernels' arithmetic with their roundings and their
order of additions, so that a kernel can be compared with the CPU bit for bit. Memory and streams are the engine's own calls (the cuda*
functions of metal/shim, which have C linkage), so the library needs no entry points for tests.

    from harness import *
    x, y = dev(values), room((4, 256), np.float32)      # .np is the memory itself: the CPU and the GPU share it
    lib.stbl_ml5_add(y, x, x.at(1), 1024, None)         # (None: stream 0)
    sync()
    same("a sum", y, want)                              # also that nothing was written before and behind y
    done()
"""
import ctypes
import glob
import os
import re
import sys

import numpy as np

STBL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_dll = ctypes.CDLL(os.path.join(STBL, "libstbl-metal.dylib"))

# ---- the functions ----

_TYPES = {"void": None, "int": ctypes.c_int, "unsigned": ctypes.c_uint, "float": ctypes.c_float, "double": ctypes.c_double, "long": ctypes.c_long,
          "size_t": ctypes.c_size_t, "int64_t": ctypes.c_int64, "uint64_t": ctypes.c_uint64, "uint32_t": ctypes.c_uint32,
          "unsigned long long": ctypes.c_ulonglong}


def struct(name, fields):
    """Declares a struct of the headers, so that functions can take it, by value or by reference."""
    _TYPES[name] = type(name, (ctypes.Structure,), {"_fields_": fields})
    return _TYPES[name]


def _type(text, name):
    t = re.sub(r"\b(const|enum|struct)\b", " ", text)
    base = " ".join(re.sub(r"[*&]", " ", t).split())
    if "*" in t:
        return ctypes.c_char_p if base == "char" else ctypes.c_void_p
    if text.lstrip().startswith("enum "):
        return ctypes.c_int
    if base not in _TYPES:
        raise TypeError(f"{name}: declare the type {base} first (harness.struct)")
    return ctypes.POINTER(_TYPES[base]) if "&" in t else _TYPES[base]


def _prototypes():
    out = {}
    for path in sorted(sum((glob.glob(os.path.join(STBL, d, "*.h")) for d in (".", "core", "models/*", "metal", "metal/shim", "metal/ops")), [])):
        text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", open(path, encoding="utf-8").read(), flags=re.S)
        _TYPES.update({t: ctypes.c_int for t in re.findall(r"typedef enum \w*\s*\{[^}]*\}\s*(\w+)\s*;", text)})
        _TYPES.update({t: ctypes.c_void_p for t in re.findall(r"typedef struct \w+\s*\*\s*(\w+)\s*;|typedef void \(\*(\w+)\)", text) for t in t if t})
        _TYPES.update({t: _TYPES[b] for b, t in re.findall(r"typedef ([\w ]+?) (\w+)\s*;", text) if b in _TYPES})
        for ret, name, args in re.findall(r"\b((?:const\s+|unsigned\s+(?:long\s+long\s+)?)?\w*\s*\**)\s*\b((?:stbl_|cuda[A-Z]|cu[A-Z]|mtl_)\w*)\s*\(([^()]*)\)\s*;", text):
            args = [re.sub(r" ?=.*|\[\w*\]", lambda m: "*" if m[0][0] == "[" else "", " ".join(a.split())) for a in args.split(",")]
            out.setdefault(name, (ret, [a for a in args if a and a != "void"]))
    return out


class _Library:
    """The C functions by name, each with the argument types that its header declares: numbers and pointers cannot be mixed up."""

    def __init__(self):
        self._declared = _prototypes()

    def __getattr__(self, name):
        if name not in self._declared:
            raise AttributeError(f"no header declares {name}")
        ret, args = self._declared[name]
        f = getattr(_dll, name)
        f.restype = _type(ret, name)
        f.argtypes = [_type(re.sub(r"\b\w+(\**)$", r"\1", a) if re.search(r"[\s*&]\w+\**$", a) else a, name) for a in args]
        setattr(self, name, f)
        return f


lib = _Library()


def ck(e):
    if e:
        raise RuntimeError(lib.cudaGetErrorString(e).decode())


def sync():
    """Waits for the GPU: what the kernels wrote is in the arrays then."""
    ck(lib.cudaDeviceSynchronize())


# ---- memory ----


class Mem:
    """Device memory (or pinned memory), as an array of the CPU (np) and as an argument of the library's functions."""

    def __init__(self, shape, dtype, pinned=False, margin=0):
        dtype = np.dtype(dtype)
        n, p = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize, ctypes.c_void_p()
        ck((lib.cudaMallocHost if pinned else lib.cudaMalloc)(ctypes.byref(p), max(n + 2 * margin, 1)))
        self.base, self.ptr, self.pinned = p.value, p.value + margin, pinned
        cpu = self.base if pinned else lib.mtl_gpu_to_cpu(self.base)
        whole = np.frombuffer((ctypes.c_char * (n + 2 * margin)).from_address(cpu), np.uint8)
        self.np = whole[margin : margin + n].view(dtype).reshape(shape)
        self.margins = whole[:margin], whole[margin + n :]

    def at(self, *index):
        """The address of an element, or of a row when fewer indices are given."""
        return self.ptr + sum(i * s for i, s in zip(index, self.np.strides))

    @property
    def _as_parameter_(self):
        return ctypes.c_void_p(self.ptr)

    def free(self):  # (not when the object goes: a view of np may live on)
        self.np = self.margins = None
        ck((lib.cudaFreeHost if self.pinned else lib.cudaFree)(self.base))


def dev(a, dtype=None, pinned=False):
    """Device memory with the values of an array; dev(shape, dtype): zeros."""
    if isinstance(a, tuple) or np.isscalar(a):
        m = Mem(a, dtype or np.float32, pinned)
        m.np[...] = 0
    else:
        a = np.asarray(a, dtype)
        m = Mem(a.shape, a.dtype, pinned)
        m.np[...] = a
    return m


def room(shape, dtype=np.float32, pinned=False):
    """Device memory for what a kernel writes: all of its bytes are 0xa5, and those of a margin on either side, which same() and near()
    look at when they are given the memory itself. A value that a kernel leaves out shows, and so does one that it writes elsewhere."""
    m = Mem(shape, dtype, pinned, margin=16384)
    for a in (*m.margins, m.np.reshape(-1).view(np.uint8)):
        a[...] = 0xA5
    return m


# ---- number formats ----


def bf16(x):
    """The codes (uint16) of the BF16 values nearest to float32 x, ties to even."""
    x = np.asarray(x, np.float32)
    u = x.view(np.uint32)
    return np.where(np.isnan(x), 0x7FC0, (u + 0x7FFF + (u >> 16 & 1)) >> 16).astype(np.uint16)


def f32(c):
    """The values (float32) of BF16 codes."""
    return (np.asarray(c, np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16r(x):
    """float32 x rounded to BF16."""
    return f32(bf16(x))


def _e4m3_table():
    c = np.arange(256)
    e, m = c >> 3 & 15, c & 7
    v = np.where(e == 0, m * 2.0**-9, (8 + m) * 2.0 ** (e - 10.0))
    v[e * 8 + m == 127] = np.nan
    return np.where(c < 128, v, -v).astype(np.float32)


E4M3 = _e4m3_table()  # the values of the E4M3 codes
FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)  # and of the E2M1 codes


def e4m3(x):
    """The codes (uint8) of the E4M3 values nearest to float32 x, ties to even, saturating at +-448; NaN: 0x7f."""
    x = np.asarray(x, np.float32)
    a = np.minimum(np.abs(np.where(np.isnan(x), 0, x)).astype(np.float64), 448.0)
    e = np.where(a < 2.0**-6, -6, np.frexp(a)[1] - 1)  # the exponent of a's binade, -6 below the normal numbers
    c = np.rint(a / 2.0 ** (e - 3)).astype(np.int64) + (e + 6) * 8
    return np.where(np.isnan(x), 0x7F, np.minimum(c, 126) | np.signbit(x) * 0x80).astype(np.uint8)


def e8m0(c):
    """The values of scale bytes as the kernels take them: the exponent field of a float32."""
    return (np.asarray(c, np.uint8).astype(np.uint32) << 23).view(np.float32)


def pow2_ceil(x):
    """The power of two at or above each float32 x > 0."""
    return ((np.asarray(x, np.float32).view(np.uint32) + 0x7FFFFF) & 0x7F800000).view(np.float32)


# ---- the kernels' arithmetic, bit for bit ----


def flush(x):
    """The GPU's float32 operations take numbers below 2^-126 as 0, those that they are given and those that they would give."""
    return np.where(np.abs(x) < 2.0**-126, np.copysign(np.zeros_like(x), x), x)


def fma(a, b, c):
    """a * b + c in float32 with one rounding. The product is exact in float64; the sum there is rounded to odd, so that the rounding to
    float32 behind it gives the nearest number."""
    p, c = flush(np.asarray(a, np.float32)).astype(np.float64) * flush(np.asarray(b, np.float32)), flush(np.asarray(c, np.float32)).astype(np.float64)
    with np.errstate(invalid="ignore"):  # (of infinities)
        s = np.asarray(p + c)
        t = s - p
        rest = (p - (s - t)) + (c - t)  # s + rest is the exact sum
    u = s.view(np.int64)
    u = u + np.where(np.isfinite(s) & (rest != 0) & (u & 1 == 0), np.where((rest > 0) == (s > 0), 1, -1), 0)
    return flush(u.view(np.float64)).astype(np.float32)


def _poly(x, *c):
    p = np.float32(float.fromhex(c[0]))
    for v in c[1:]:
        p = fma(p, x, np.float32(float.fromhex(v)))
    return p


_LN2 = np.float32(float.fromhex("0x1.62e4p-1")), np.float32(float.fromhex("0x1.7f7d1cp-20"))


def expf(x):
    """The library functions of the kernels, as metal/ops/math.h has them."""
    x = np.asarray(x, np.float32)
    a = np.clip(x, -90, 90)
    n = np.rint(a * np.float32(1.44269504))
    r = fma(n, -_LN2[1], fma(n, -_LN2[0], a))
    y = 1 + fma(r * r, _poly(r, "0x1.98f678p-13", "0x1.6cbd3ap-10", "0x1.11143p-7", "0x1.55553cp-5", "0x1.555554p-3", "0x1p-1"), r)
    with np.errstate(over="ignore"):
        y = np.ldexp(y, np.nan_to_num(n).astype(np.int32))
    return np.where(x > np.float32(88.72283), np.float32(np.inf), np.where(x < np.float32(-87.33654), np.float32(0), y))


def exp2f(x):
    x = np.asarray(x, np.float32)
    a = np.clip(x, -130, 130)
    n = np.rint(a)
    f = a - n
    y = fma(f, _poly(f, "0x1.4c2054p-13", "0x1.5fc206p-10", "0x1.3b2176p-7", "0x1.c6ada8p-5", "0x1.ebfbe6p-3", "0x1.62e432p-1"), np.float32(1))
    with np.errstate(over="ignore"):
        y = np.ldexp(y, np.nan_to_num(n).astype(np.int32))
    return np.where(x >= 128, np.float32(np.inf), np.where(x < -126, np.float32(0), y))


def tanhf(x):
    x = np.asarray(x, np.float32)
    a = np.clip(x, -1, 1)
    p = _poly(a * a, "-0x1.750f06p-8", "0x1.51f8cep-6", "-0x1.b835a4p-5", "0x1.1106f6p-3", "-0x1.555532p-2")
    return np.where(np.abs(x) < 0.625, fma(a * (a * a), p, a), np.copysign(1 - 2 / (expf(np.minimum(np.abs(x), 60) * 2) + 1), x))


def _log_parts(n, f):
    s = f / (2 + f)
    z, h = s * s, np.float32(0.5) * f * f
    q = _poly(z, "0x1.ee9b3p-3", "0x1.23e042p-2", "0x1.999c0cp-2", "0x1.555554p-1")
    n = n.astype(np.float32)
    return fma(n, _LN2[0], f - (h - fma(s, fma(q, z, h), n * _LN2[1])))


def log1pf(y):
    y = np.asarray(y, np.float32)
    n = (y + 1).view(np.int32) - np.float32(0.75).view(np.int32) >> 23
    t = ((127 - n) << 23).view(np.float32)
    return _log_parts(n, fma(y, t, t - 1))


def logf(x):
    x = np.asarray(x, np.float32)
    n = x.view(np.int32) - np.float32(0.75).view(np.int32) >> 23
    return _log_parts(n, (x.view(np.int32) - (n << 23)).view(np.float32) - 1)


def rsqrtf(x):
    """1 / sqrt(x), correctly rounded: metal/test_math.cpp tries this way to it on all floats."""
    return (1 / np.sqrt(flush(np.asarray(x, np.float32)).astype(np.float64))).astype(np.float32)


def sigmoid(x):
    """torch's sigmoid and silu as the kernels compute them"""
    return flush(1 / (1 + expf(-x)))


def silu(x):
    return flush(x / (1 + expf(-x)))


def warp_sum(v):
    """The sum of 32 lanes (the last axis) as ops/common.cuh's warp_sum adds them: those 16 apart first, then 8, 4, 2 and 1."""
    for o in (16, 8, 4, 2, 1):
        v = v[..., :o] + v[..., o:]
    return v[..., 0]


def block_sum(v):
    """The sum of the threads of a block (the last axis): each warp's warp_sum, then those in their order, from 0."""
    t = np.float32(0)
    for w in np.moveaxis(warp_sum(v.reshape(v.shape[:-1] + (-1, 32))), -1, 0):
        t = t + w
    return t


def chain(x, w, lanes=32):
    """Each lane's sum of products: lane l adds x[l] w[l], x[l + lanes] w[l + lanes], ... with an fma each, from 0."""
    x, w = np.broadcast_arrays(x, w)
    assert x.shape[-1] % lanes == 0
    s = np.zeros(x.shape[:-1] + (lanes,), np.float32)
    for i in range(0, x.shape[-1], lanes):
        s = fma(x[..., i : i + lanes], w[..., i : i + lanes], s)
    return s


def dot(x, w):
    """The product of a row and a column as a warp computes it."""
    return warp_sum(chain(x, w))


def dots(w, x):
    """[columns][rows]: every row of w times every row of x."""
    return np.stack([dot(c[None], w) for c in x])


# ---- inputs ----

rng = np.random.default_rng(31)


def values(*shape, lo=-8, hi=4):
    """BF16 values of both signs, their magnitudes from 2^lo to 2^hi"""
    return bf16r((np.exp2(rng.uniform(lo, hi, shape)) * rng.choice((-1, 1), shape)).astype(np.float32))


def floats(*shape, lo=-8, hi=4):
    """The same with all the bits of a float32, so that their products are not exact"""
    return values(*shape, lo=lo, hi=hi) * rng.uniform(1, 2, shape).astype(np.float32)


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


def take_back(w, minus=np.negative):
    """The second half of every other row of a matrix becomes the first one with the signs changed. With twice() of the columns each lane
    then takes away what it added, and only the rounding errors of the additions are left: they show their order, and each fma."""
    half = w.shape[1] // 64 * 32
    if half:
        w[1::2, half : 2 * half] = minus(w[1::2, :half])
        w[1::2, 2 * half :] = 0
    return w


def twice(x):
    half = x.shape[1] // 64 * 32
    x[:, half : 2 * half] = x[:, :half]
    return x


def paired(lanes=32):
    """Pairs of lanes at random, as two arrays. Where the lanes b hold what the lanes a do with the other sign, all the lanes' sums cancel, and
    only the rounding errors of the tree that adds them are left, which show its order."""
    p = rng.permutation(lanes)
    return p[: lanes // 2], p[lanes // 2 : lanes // 2 * 2]


# ---- results ----

HALF = 2.0**-8 * 1.0001  # half a unit of BF16, relative, and the float32 arithmetic before the rounding
TINY = 2.0**-126 / HALF  # with it as the least scale an error of 2^-126 is allowed: smaller results are 0
_failed = 0


def say(name, ok, detail=""):
    global _failed
    _failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + str(detail) if detail != '' else ''}", flush=True)
    return ok


def _inside(got):
    """The values of an array or of a Mem, and whether the margins of the latter are as room() left them"""
    if not isinstance(got, Mem):
        return np.asarray(got), True
    return got.np, all((a == 0xA5).all() for a in got.margins)


def same(name, got, want):
    """Bit for bit."""
    (got, clean), want = _inside(got), np.asarray(want)
    if not clean:
        return say(name, False, "something was written outside of the output")
    if got.shape != want.shape or got.dtype != want.dtype:
        return say(name, False, f"{got.dtype}{got.shape}, expected {want.dtype}{want.shape}")
    u = f"u{got.dtype.itemsize}"
    bad = np.ascontiguousarray(got).view(u) != np.ascontiguousarray(want).view(u)
    n = int(bad.sum())
    if not n:
        return say(name, True, f"{got.size} values")
    i = tuple(int(k[0]) for k in np.nonzero(bad))
    return say(name, False, f"{n} of {got.size} values differ, the first at {i}: {got[i]!r}, expected {want[i]!r}")


def near(name, got, want, tol, scale=None):
    """Within tol times scale (by default the largest magnitude of want)."""
    got, clean = _inside(got)
    if not clean:
        return say(name, False, "something was written outside of the output")
    got, want = got.astype(np.float64), np.asarray(want, np.float64)
    err = np.abs(got - want)
    worst = float(np.max(err / (np.maximum(np.max(np.abs(want)), 1e-300) if scale is None else scale))) if got.size else 0.0
    return say(name, bool(worst <= tol), f"the largest error is {worst:.2e}, allowed {tol:.1e}")


def norm64(x, w, eps):
    """The rows of x over their root mean square, times w, in double"""
    x = np.asarray(x, np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def relative(name, out, want):
    """Each value within the rounding of its own to BF16"""
    near(name, out, want, HALF, np.maximum(np.abs(want), TINY))


def product(name, got, w, x, scale=1):
    """The products of matrix w and the columns x against double: within the roundings of the longest chain of additions, and scale times
    a result."""
    w, x = w.astype(np.float64), x.astype(np.float64)
    want = x @ w.T
    near(name, got, want, 1, (w.shape[1] / 32 + 6) * 2.0**-24 * (np.abs(x) @ np.abs(w).T) + (scale - 1) * np.abs(want) + 1e-37)


def tests(names):
    """Runs the functions test_* of the module, or those whose names begin with one of the arguments, and ends the program."""
    all_of_them = {name[5:]: f for name, f in names.items() if name.startswith("test_")}
    for a in sys.argv[1:]:
        if not any(name.startswith(a) for name in all_of_them):
            sys.exit(f"no test begins with {a}: there are {', '.join(all_of_them)}")
    for name, f in all_of_them.items():
        if len(sys.argv) < 2 or name.startswith(tuple(sys.argv[1:])):
            f()
    done()


def done():
    name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    print(f"{name}: {_failed} failed")
    sys.exit(1 if _failed else 0)
