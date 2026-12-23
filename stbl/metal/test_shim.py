"""The calls of the CUDA shim that the programs test_memory, test_streams and test_launch do not make (docs/metal.md, step 2.3): the
errors' names, the device, the calls that this build refuses; and metal/harness.py, with which the kernels are tested. On a Mac, from
the top of the repository:

    python3 stbl/metal/test_shim.py
"""
import ctypes
import os
import re
import subprocess
import tempfile
from fractions import Fraction

import harness
from harness import *

NOT_SUPPORTED = 801


class Said:
    """What the library writes to stderr meanwhile."""

    def __enter__(self):
        self.file, self.old = tempfile.TemporaryFile(), os.dup(2)
        os.dup2(self.file.fileno(), 2)
        return self

    def __exit__(self, *_):
        os.dup2(self.old, 2), os.close(self.old)
        self.file.seek(0)
        self.text = self.file.read().decode(errors="replace")


def every_function_is_tested():
    text = "".join(open(os.path.join(STBL, "metal/shim", f)).read() for f in ("cuda_runtime.h", "cuda.h"))
    names = set(re.findall(r"^(?:cudaError_t|CUresult|const char \*)\s*((?:cuda|cu)[A-Z]\w*)\(", text, re.M))
    names.discard("cudaFuncSetAttribute")  # declared only: a kernel file that calls it is not in this build
    here = os.path.join(STBL, "metal")
    tests = "".join(open(os.path.join(here, f)).read() for f in os.listdir(here) if re.fullmatch(r"test_\w+\.(py|cpp)", f))
    missing = sorted(n for n in names if not re.search(rf"\b{n}\b", tests))
    say(f"a test calls each of the shim's {len(names)} functions", len(names) > 50 and not missing, " ".join(missing))


def errors():
    text = open(os.path.join(STBL, "metal/shim/cuda_runtime.h")).read()
    codes = {n: int(v) for n, v in re.findall(r"\b(cuda(?:Success|Error\w+)) = (\d+)", text)}
    wrong = [n for n, v in codes.items() if (lib.cudaGetErrorName(v), lib.cudaGetErrorString(v)) != (n.encode(),) * 2]
    say(f"cudaGetErrorName and cudaGetErrorString give the names of the {len(codes)} errors", len(codes) == 10 and not wrong, " ".join(wrong))
    say("and a text for a number that is none of them", b"unknown" in lib.cudaGetErrorName(12345))
    with Said():
        lib.cudaGraphLaunch(None, None)
    got = [lib.cudaPeekAtLastError(), lib.cudaPeekAtLastError(), lib.cudaGetLastError(), lib.cudaGetLastError(), lib.cudaPeekAtLastError()]
    say("cudaGetLastError takes the error away, cudaPeekAtLastError does not", got == [NOT_SUPPORTED] * 3 + [0, 0], got)


def device():
    n = ctypes.c_int(7)
    ok = lib.cudaGetDevice(ctypes.byref(n)) == 0 and n.value == 0
    prop = ctypes.create_string_buffer(256 + 8 + 4 * 4)  # cudaDeviceProp
    ok = ok and lib.cudaGetDeviceProperties(prop, 0) == 0
    total, free, all_ = int.from_bytes(prop.raw[256:264], "little"), ctypes.c_size_t(), ctypes.c_size_t()
    ok = ok and lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(all_)) == 0
    say("the device is number 0 and has a name", ok and prop.value == lib.mtl_device_name() and len(prop.value) > 4, prop.value.decode())
    ram = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    say("its memory is Metal's working set, a part of the Mac's", 0 < free.value <= all_.value == total < ram, f"{total / 2**30:.2f} of {ram / 2**30:.0f} GiB")
    v = ctypes.c_int(7)
    say("kernels do not reach pageable memory", lib.cudaDeviceGetAttribute(ctypes.byref(v), 88, 0) == 0 and v.value == 0)
    with Said() as said:
        e = lib.cudaDeviceGetAttribute(ctypes.byref(v), 38, 0)
    say("another attribute is refused by name", e == NOT_SUPPORTED and "cudaDeviceGetAttribute" in said.text)
    a, b = ctypes.c_int(7), ctypes.c_int(7)
    say("streams have one priority", lib.cudaDeviceGetStreamPriorityRange(ctypes.byref(a), ctypes.byref(b)) == 0 and (a.value, b.value) == (0, 0))


def streams():
    st, ev = ctypes.c_void_p(), ctypes.c_void_p()
    ck(lib.cudaStreamCreateWithPriority(ctypes.byref(st), 1, 0))
    ck(lib.cudaEventCreateWithFlags(ctypes.byref(ev), 2))
    m = dev((1000,), np.uint8)
    ck(lib.cudaMemsetAsync(m, 5, 1000, st))
    ck(lib.cudaEventRecordWithFlags(ev, st, 0))
    ck(lib.cudaEventSynchronize(ev))
    say("a stream with a priority and an event with flags work as the others do", bool((m.np == 5).all()))
    ck(lib.cudaStreamDestroy(st)), ck(lib.cudaEventDestroy(ev))
    m.free()


def refused():
    out = lambda: ctypes.byref(ctypes.c_uint64(7))
    graph = {"cudaStreamBeginCapture": (None, 0), "cudaStreamEndCapture": (None, out()), "cudaGraphInstantiate": (out(), None, 0), "cudaGraphLaunch": (None, None),
             "cudaGraphDestroy": (None,), "cudaGraphExecDestroy": (None,)}
    wrong = []
    for name, args in graph.items():
        with Said() as said:
            e = getattr(lib, name)(*args)
        if e != NOT_SUPPORTED or f"{name} is not supported on macOS" not in said.text:
            wrong.append(name)
    say(f"the {len(graph)} calls on graphs are refused, each by name", not wrong, " ".join(wrong))
    v = ctypes.c_int(7)
    say("no stream is capturing", lib.cudaStreamIsCapturing(None, ctypes.byref(v)) == 0 and v.value == 0)
    memory = {"cuMemGetAllocationGranularity": (out(), None, 0), "cuMemAddressReserve": (out(), 1, 0, 0, 0), "cuMemAddressFree": (0, 1), "cuMemCreate": (out(), 1, None, 0),
              "cuMemRelease": (0,), "cuMemMap": (0, 1, 0, 0, 0), "cuMemUnmap": (0, 1), "cuMemSetAccess": (0, 1, None, 1)}
    wrong = [name for name, args in memory.items() if getattr(lib, name)(*args) != NOT_SUPPORTED]
    say(f"the {len(memory)} calls on virtual memory are refused", not wrong, " ".join(wrong))


def formats():
    """The harness's own conversions, against the definitions of the formats."""
    c = np.arange(65536, dtype=np.uint16)
    c = c[~np.isnan(f32(c))]
    same("each BF16 value is its own nearest", bf16(f32(c)), c)
    lo = c[(c & 0x7FFF) < 0x7F7F]  # each value and the next one away from 0
    a = f32(lo).view(np.uint32)
    same("between two BF16 values the nearest is taken, and the even one from the middle", np.stack([bf16((a + d).view(np.float32)) for d in (0x7FFF, 0x8000, 0x8001)]),
         np.stack([lo, lo + (lo & 1), lo + 1]).astype(np.uint16))
    k = np.arange(256, dtype=np.uint8)
    say("E4M3: the largest value is 448, the smallest 2^-9, the smallest normal one 2^-6", E4M3[0x7E] == 448 and E4M3[1] == 2**-9 and E4M3[8] == 2**-6 and np.isnan(E4M3[[0x7F, 0xFF]]).all())
    num = k[(k & 0x7F) != 0x7F]
    same("each E4M3 value is its own nearest", e4m3(E4M3[num]), num)
    lo = num[(num & 0x7F) < 0x7E]
    mid = (E4M3[lo] + E4M3[lo + 1]) / 2
    same("between two E4M3 values the nearest is taken, and the even one from the middle",
         np.stack([e4m3(np.nextafter(mid, np.float32(0))), e4m3(mid), e4m3(np.nextafter(mid, np.copysign(np.float32(np.inf), mid)))]),
         np.stack([lo, lo + (lo & 1), lo + 1]).astype(np.uint8))
    same("E4M3 saturates at 448", e4m3(np.float32([449, 1e30, np.inf, -480, -np.inf])), np.uint8([0x7E, 0x7E, 0x7E, 0xFE, 0xFE]))


def arithmetic():
    """The harness's fma and sums, against exact arithmetic."""

    def nearest(q):  # the float32 nearest to a Fraction, ties to even; below 2^-126: 0
        if abs(q) < Fraction(2) ** -126:
            return np.float32(0)
        e = max(q.numerator.bit_length() - q.denominator.bit_length() - 25, -149)
        while abs(q) / Fraction(2) ** e >= 2**24:
            e += 1
        return np.float32(float(round(q / Fraction(2) ** e) * Fraction(2) ** e))

    rng = np.random.default_rng(1)
    n = 4000
    u = lambda lo, hi: ((rng.integers(0, 2, n) << 31 | rng.integers(127 + lo, 127 + hi, n) << 23 | rng.integers(0, 1 << 23, n)).astype(np.uint32)).view(np.float32)
    a, b = u(-20, 20), u(-20, 20)
    ab = (a.astype(np.float64) * b).astype(np.float32)
    c, m = u(-40, 40), rng.integers(1, 1000, n) * 2.0**-23
    half = (np.spacing(np.abs(c)) / 2 * (1 + m)).astype(np.float32)  # times 1 - m: c and a half of its last place, less 2^-46 m^2 of that
    sets = {"any": (a, b, c), "that nearly cancel": (a, b, -ab), "that miss the middle of two floats by a hair": (half, np.float32(1 - m), c),
            "at the bottom of the range": (u(-80, -60), u(-66, -46), u(-126, -122))}
    for name, (x, y, z) in sets.items():
        want = np.array([nearest(Fraction(float(p)) * Fraction(float(q)) + Fraction(float(r))) for p, q, r in zip(x, y, z)], np.float32)
        same(f"fma of numbers {name}", fma(x, y, z) + np.float32(0), want + np.float32(0))
    say("(which two roundings get wrong)", bool(((half.astype(np.float64) * np.float32(1 - m) + c).astype(np.float32) != fma(half, np.float32(1 - m), c)).any()))
    x, w = rng.normal(size=(50, 256)).astype(np.float32), bf16r(rng.normal(size=(50, 256)).astype(np.float32))
    lanes = [[Fraction(0)] * 32 for _ in range(50)]
    for r in range(50):
        for i in range(256):
            lanes[r][i % 32] = Fraction(float(nearest(lanes[r][i % 32] + Fraction(float(x[r, i])) * Fraction(float(w[r, i])))))
        for o in (16, 8, 4, 2, 1):
            lanes[r] = [Fraction(float(nearest(lanes[r][k] + lanes[r][k ^ o]))) for k in range(32)]
    same("a product of a row and a column, as a warp adds it", dot(x, w), np.float32([float(v[0]) for v in lanes]))
    say("where every lane has the same sum", all(len(set(v)) == 1 for v in lanes))
    near("it is the product", dot(x, w), (x.astype(np.float64) * w).sum(1), 2.0**-20)
    x = np.concatenate([rng.uniform(-87, 88, 20000), rng.normal(size=20000)]).astype(np.float32)
    for f, exact, v, most in ((expf, np.exp, x, 1), (tanhf, np.tanh, x / 10, 1.34), (log1pf, np.log1p, np.abs(x), 1), (rsqrtf, lambda v: 1 / np.sqrt(v), np.abs(x), 0.5000001)):
        want = exact(v.astype(np.float64))
        units = float((np.abs(f(v) - want) / np.spacing(np.abs(want).astype(np.float32))).max())
        say(f"{f.__name__} is within {most} units in the last place", units <= most, f"{units:.4f}")


def the_harness():
    a, b = dev(np.arange(12, dtype=np.float32).reshape(3, 4)), dev((3, 4))
    ck(lib.cudaMemcpy(b.at(1), a.at(2), 16, 3))
    sync()
    same("memory of the GPU as an array", b.np, np.float32([[0] * 4, [8, 9, 10, 11], [0] * 4]))
    h = dev((4,), np.int32, pinned=True)
    p = ctypes.c_void_p()
    ck(lib.cudaHostGetDevicePointer(ctypes.byref(p), h, 0))
    say("pinned memory has an address on both sides", h.ptr >= 1 << 44 and p.value < 1 << 40 and lib.mtl_gpu_to_cpu(p.value) == h.ptr)
    try:
        lib.cudaMemset(a, 1.5, 4)
        ok = False
    except ctypes.ArgumentError:
        ok = True
    say("an argument of another type than the header's is refused", ok)
    for m in (a, b, h):
        m.free()


for test in (every_function_is_tested, errors, device, streams, refused, formats, arithmetic, the_harness):
    test()
done()
