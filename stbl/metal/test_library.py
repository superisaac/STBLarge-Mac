"""The Metal library as it is built (docs/metal.md, steps 1.1 and 1.6): it loads with every symbol bound, defines each function of
stbl.h itself, refuses a model it does not run with an error that names the ones it runs, and sets the switches that have another
default on macOS. On a Mac, from the top of the repository:

    make -C stbl && python3 stbl/metal/test_library.py
"""
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile

STBL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, STBL)
import backends  # noqa: E402

ROW = next(b for b in backends.BACKENDS if b["name"] == "metal")
LIB = os.path.join(STBL, ROW["lib"])
FAILED = []


def say(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def child(code, **env):
    """code run in a new process that has loaded the library as lib; its output"""
    pre = f"import ctypes, os\nlib = ctypes.CDLL({LIB!r}, os.RTLD_NOW)\n"
    r = subprocess.run([sys.executable, "-c", pre + code], capture_output=True, text=True, env={**os.environ, **env})
    return (r.stdout + r.stderr).strip()


def main():
    if not os.path.exists(LIB):
        sys.exit(f"{LIB} is not there: make -C {STBL}")
    lib = ctypes.CDLL(LIB, os.RTLD_NOW)
    say("the library loads with every symbol bound", True)

    und = {s[1:] for s in subprocess.run(["nm", "-gju", LIB], capture_output=True, text=True).stdout.split()}
    left = sorted(s for s in und if s.startswith("stbl_") or s.startswith("cuda") or s.startswith("cuMem"))
    say("it leaves no engine or CUDA name undefined", not left, " ".join(left[:8]))

    header = re.sub(r"//[^\n]*", "", open(os.path.join(STBL, "stbl.h")).read())
    api = sorted(set(re.findall(r"\b(stbl_[a-z0-9_]+)\s*\(", header)))
    stubs = set(re.findall(r"^void (stbl_[a-z0-9_]+)\(", open(os.path.join(STBL, "build", "metal", "stubs.cpp")).read(), re.M))
    missing = [f for f in api if not hasattr(lib, f)]
    say(f"the {len(api)} functions of stbl.h are defined", len(api) > 40 and not missing, " ".join(missing))
    say("none of them is a function that only throws", not stubs & set(api), " ".join(sorted(stubs & set(api))))

    lib.stbl_open.argtypes, lib.stbl_open.restype = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int], ctypes.c_void_p
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"model_type": "deepseek_v41", "architectures": ["DeepseekV41ForCausalLM"]}, f)
        err = ctypes.create_string_buffer(512)
        m = lib.stbl_open(d.encode(), 1024, 0, err, 512)
        e = err.value.decode()
        say("a model without Metal kernels is refused, and the error names the ones that run",
            not m and "deepseek_v41" in e and all(t in e for t in ROW["models"]) and "qwen4_exp" not in e, e.replace(d, "DIR"))

    get = "libc = ctypes.CDLL(None); libc.getenv.restype = ctypes.c_char_p\nprint(*[libc.getenv(k) for k in (b'STBL_GRAPH', b'STBL_CALIB', b'STBL_ML5_PF_XTC')])"
    clean = {k: "" for k in ()}
    for k in ("STBL_GRAPH", "STBL_CALIB", "STBL_ML5_PF_XTC"):
        os.environ.pop(k, None)
    out = child(get, **clean).splitlines()[-1]
    say("the switches with another default on macOS are set", out == "b'0' b'0' b'0'", out)
    out = child(get, STBL_CALIB="1").splitlines()[-1]
    say("and a value that is set already stays", out == "b'0' b'1' b'0'", out)

    print(f"test_library: {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
