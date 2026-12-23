"""macOS pread + F_NOCACHE reader test (Phase 1 step 1.3; docs/metal.md section 5.3).
Loads the Metal dylib (libstbl-metal.dylib must be built first) and calls
stbl_test_pread_nocache() to verify that reading with F_NOCACHE returns the same bytes as a
plain cached read, across a range of piece sizes, offsets and file sizes.

Run from stbl/:
  make libstbl-metal.dylib   # only needed once
  python3 test_reader_mac.py
"""
import ctypes, os, struct, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
LIB  = os.path.join(HERE, "libstbl-metal.dylib")

FAILED = []

def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


# ---- load the library -------------------------------------------------------

if not os.path.exists(LIB):
    print(f"test_reader_mac: {LIB} not found (run: make -C {HERE} libstbl-metal.dylib)", file=sys.stderr)
    sys.exit(2)

try:
    lib = ctypes.CDLL(LIB)
except OSError as e:
    print(f"test_reader_mac: cannot load {LIB}: {e}", file=sys.stderr)
    sys.exit(2)

lib.stbl_test_pread_nocache.restype  = ctypes.c_char_p
lib.stbl_test_pread_nocache.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64]


# ---- helpers ----------------------------------------------------------------

PIECE = 2 << 20  # 2 MiB — the reader's natural piece size

def make_file(tmp, name, size, pattern="counter"):
    """Create a binary file of `size` bytes with a known pattern."""
    path = os.path.join(tmp, name)
    if pattern == "counter":
        # Byte at position i = (i * 251 + 7) % 256 — avoids trivial 0x00 / 0xff patterns
        chunk = bytes((i * 251 + 7) % 256 for i in range(min(size, 65536)))
        with open(path, "wb") as f:
            written = 0
            while written < size:
                n = min(len(chunk), size - written)
                f.write(chunk[:n])
                written += n
    elif pattern == "random":
        import random
        rng = random.Random(42)
        with open(path, "wb") as f:
            f.write(bytes(rng.randint(0, 255) for _ in range(size)))
    return path


def call(path, piece_bytes, npieces, start_off=0):
    r = lib.stbl_test_pread_nocache(path.encode(), piece_bytes, npieces, start_off)
    return None if r is None else r.decode()


# ---- tests ------------------------------------------------------------------

TMP = tempfile.mkdtemp(prefix="stbl-reader-")

# 1. One 2 MiB piece from a 2 MiB file
p = make_file(TMP, "a_2m.bin", PIECE)
e = call(p, PIECE, 1)
check("one 2 MiB piece from a 2 MiB file: bytes match", e is None, e)

# 2. Five 2 MiB pieces from a 10 MiB file
p = make_file(TMP, "b_10m.bin", 5 * PIECE)
e = call(p, PIECE, 5)
check("five consecutive 2 MiB pieces from 10 MiB file: bytes match", e is None, e)

# 3. Mid-file offset: start at the second piece
e = call(p, PIECE, 2, PIECE)
check("two 2 MiB pieces starting at offset 2 MiB: bytes match", e is None, e)

# 4. Small piece (4 KiB, the page size on Apple Silicon)
p4 = make_file(TMP, "c_32k.bin", 32 * 4096)
e = call(p4, 4096, 8)
check("eight 4 KiB pieces from 128 KiB file: bytes match", e is None, e)

# 5. Non-power-of-two piece size (131072 + 1 bytes)
odd = make_file(TMP, "d_odd.bin", 10 * (131073))
e = call(odd, 131073, 10)
check("ten 131073-byte pieces: bytes match", e is None, e)

# 6. Large file, pieces at power-of-two offsets
large = make_file(TMP, "e_large.bin", 20 * PIECE, pattern="random")
for start_piece in [0, 3, 7, 15, 19]:
    e = call(large, PIECE, 1, start_piece * PIECE)
    check(f"piece at offset {start_piece * 2} MiB of 40 MiB file: bytes match", e is None, e)

# 7. File path with spaces
sp = make_file(TMP, "f with spaces.bin", PIECE)
e = call(sp, PIECE, 1)
check("path with spaces: bytes match", e is None, e)

# ---- result -----------------------------------------------------------------

print(f"test_reader_mac: {len(FAILED)} failed" if FAILED else "test_reader_mac: all passed")
sys.exit(1 if FAILED else 0)
