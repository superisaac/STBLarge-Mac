"""The compiler flags of the Metal kernels (docs/metal.md, step 2.4): the canary kernel gives IEEE's results as stbl/Makefile builds
it, and others without its flags; the 4 threads of a quad are 4 lanes in a row, as metal/ops/gemv.h needs it (step 5.2); a library whose
kernels are missing or find something else loads, does not start the GPU, and says why when the engine asks for it. On a Mac with Xcode's
Metal toolchain, from the top of the repository:

    make -C stbl && python3 stbl/metal/test_canary.py
"""
import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
STBL = os.path.dirname(HERE)
LIB = os.path.join(STBL, "libstbl-metal.dylib")
FAILED = []


def say(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def xcrun(*args):
    r = subprocess.run(["xcrun", "-sdk", "macosx", *args], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"xcrun {' '.join(args)}: {r.stderr.strip()}")


def build(d, name, flags, change=None):
    air, lib = os.path.join(d, name + ".air"), os.path.join(d, name + ".metallib")
    source = os.path.join(HERE, "canary.metal")
    if change:
        text = open(source).read()
        assert text.count(change[0]) == 1
        source = os.path.join(d, name + ".metal")
        open(source, "w").write(text.replace(*change))
    xcrun("metal", *flags, "-c", source, "-o", air)
    xcrun("metallib", air, "-o", lib)
    return lib


def main():
    if not os.path.exists(LIB):
        sys.exit(f"{LIB} is not there: make -C {STBL}")
    lib = ctypes.CDLL(LIB)
    lib.mtl_canary.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    err = ctypes.create_string_buffer(512)

    def canary(path):
        r = lib.mtl_canary(path and path.encode(), err, 512)
        return r if r >= 0 else err.value.decode()

    r = canary(None)
    say("the library's kernels: IEEE sums, no fused multiply-add, the precise functions", r == 0, str(r))
    flags = re.search(r"^MTL_FLAGS = (.*)$", open(os.path.join(STBL, "Makefile")).read(), re.M)[1].split()
    math = {"-fno-fast-math", "-ffp-contract=off"}
    say("the Makefile has both flags", math <= set(flags), " ".join(flags))
    rest = [f for f in flags if f not in math]
    with tempfile.TemporaryDirectory() as d:
        for name, extra, want in (("both", sorted(math), 0), ("fast", ["-ffp-contract=off"], 4 | 8 | 16), ("fused", ["-fno-fast-math"], 1),
                                  ("none", [], 1 | 2 | 4 | 8 | 16)):
            r = canary(build(d, name, rest + extra))
            say(f"canary.metal with {' '.join(extra) or 'neither flag'}", r == want, f"{r}, expected {want}")

        # what a GPU would answer whose quads had other lanes: 2 in a row and the 2 that are 16 further
        r = canary(build(d, "quads", flags, ("q != lane % 4", "q != lane % 2 + lane / 16 * 2")))
        say("the threads of a quad are looked at", r == 32, f"{r}, expected 32")

        code = ("import ctypes, sys\nl = ctypes.CDLL(sys.argv[1])\nprint('loaded')\nl.cudaGetErrorString.restype = ctypes.c_char_p\n"
                "a = ctypes.c_int()\nr = l.cudaDeviceGetStreamPriorityRange(ctypes.byref(a), ctypes.byref(a))\nprint(r, l.cudaGetErrorString(r).decode())")
        copy = shutil.copy(LIB, d)
        run = lambda: subprocess.run([sys.executable, "-c", code, copy], capture_output=True, text=True).stdout.strip().split("\n")  # noqa: E731
        out = run()
        say("without its kernels the library loads, and the first GPU call names the missing file",
            out[0] == "loaded" and out[-1].startswith("3 cudaErrorInitializationError") and "libstbl.metallib" in out[-1], out[-1].replace(d, "DIR"))
        shutil.copy(os.path.join(d, "none.metallib"), os.path.join(d, "libstbl.metallib"))
        out = run()
        say("kernels built without the flags are refused", out[-1].startswith("3 ") and "floating-point flags" in out[-1], out[-1])
        shutil.copy(os.path.join(d, "quads.metallib"), os.path.join(d, "libstbl.metallib"))
        out = run()
        say("so is a GPU with other quads", out[-1].startswith("3 ") and "quad" in out[-1], out[-1])
        shutil.copy(os.path.join(STBL, "libstbl.metallib"), d)
        out = run()
        say("with its kernels beside it the copy starts", out[-1] == "0 cudaSuccess", out[-1])
    print(f"test_canary: {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
