"""The expert reader on macOS (docs/metal.md, step 1.3): builds stbl/metal/test_reader.cpp, which drives the engine's own reader
(core/io_uring.cu over metal/reader.cpp) and compares every byte that lands with the files, and runs it. On a Mac, from the top of
the repository:

    python3 stbl/test_reader_mac.py
"""
import os
import subprocess
import sys
import tempfile

STBL = os.path.dirname(os.path.abspath(__file__))
PROGRAM = "build/metal/test_reader"


def main():
    if sys.platform != "darwin":
        sys.exit("test_reader_mac: this test needs a Mac")
    r = subprocess.run(["make", "-C", STBL, "-j8", PROGRAM], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"test_reader_mac: {PROGRAM} was not built\n{r.stdout[-2000:]}{r.stderr[-4000:]}")
    with tempfile.TemporaryDirectory(prefix="stbl-reader-") as d:
        r = subprocess.run([os.path.join(STBL, PROGRAM), d], stderr=subprocess.PIPE, text=True)
    if r.returncode:
        print(r.stderr[-4000:], file=sys.stderr)
    return 1 if r.returncode else 0


if __name__ == "__main__":
    sys.exit(main())
