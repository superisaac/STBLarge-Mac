"""The tests of the Metal backend that are programs, stbl/metal/test_*.cpp: they include stbl/model.cu to reach what is in the
engine's anonymous namespace. Builds them (make -C stbl build/metal/test_NAME) and runs them, each with a directory of its own, in which
the test of the models' weights finds the checkpoints of small_model.py and small_qwen.py. On a Mac, from the top of the repository:

    python3 stbl/metal/test_programs.py             all of them
    python3 stbl/metal/test_programs.py reader      stbl/metal/test_reader.cpp alone
"""
import glob
import os
import subprocess
import sys
import tempfile

STBL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    if sys.platform != "darwin":
        sys.exit("test_programs: these tests need a Mac")
    there = sorted(os.path.basename(p)[len("test_"):-len(".cpp")] for p in glob.glob(os.path.join(STBL, "metal", "test_*.cpp")))
    names = sys.argv[1:] or there
    if set(names) - set(there):
        sys.exit("test_programs: there are " + ", ".join(there))
    r = subprocess.run(["make", "-C", STBL, "-j8"] + [f"build/metal/test_{n}" for n in names], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"test_programs: the build failed\n{r.stdout[-2000:]}{r.stderr[-6000:]}")
    failed = []
    for n in names:
        # (a name that Spotlight skips: it reads new files into the page cache, where the reader's test looks)
        with tempfile.TemporaryDirectory(prefix="stbl-test-", suffix=".noindex") as d:
            if n == "weights":
                import small_model  # (these two need numpy)
                import small_qwen

                small_model.make(os.path.join(d, "nemochonk"))
                small_qwen.make(os.path.join(d, "qwen"))
                small_qwen.make(os.path.join(d, "qwen-fp8"), fp8=True)
            r = subprocess.run([os.path.join(STBL, "build", "metal", f"test_{n}"), d], stderr=subprocess.PIPE, text=True, errors="replace")
        if r.returncode:
            print(r.stderr[-4000:], file=sys.stderr)
            print(f"test_{n}: exit status {r.returncode}")
            failed.append(n)
    print(f"test_programs: {len(names) - len(failed)} of {len(names)} passed" + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
