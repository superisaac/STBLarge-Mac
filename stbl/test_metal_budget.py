"""Phase 2 step 2.5: budget enforcement test.

Loads libstbl-metal.dylib via ctypes and exercises the MTL allocator's budget limit.
Run from the stbl/ directory after `make libstbl-metal.dylib`:

    python3 test_metal_budget.py

Exit 0 on success, 1 on failure.
"""
import ctypes
import os
import sys

DYLIB = os.path.join(os.path.dirname(__file__), "libstbl-metal.dylib")
if not os.path.exists(DYLIB):
    sys.exit(f"FAIL: {DYLIB} not found — build it first with: make libstbl-metal.dylib")

lib = ctypes.CDLL(DYLIB)

# -- bind allocator C API --------------------------------------------------------
lib.mtl_set_budget.argtypes = [ctypes.c_size_t]
lib.mtl_set_budget.restype  = None
lib.mtl_budget.argtypes     = []
lib.mtl_budget.restype      = ctypes.c_size_t
lib.mtl_allocated.argtypes  = []
lib.mtl_allocated.restype   = ctypes.c_size_t
lib.mtl_malloc.argtypes     = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
lib.mtl_malloc.restype      = ctypes.c_int
lib.mtl_free.argtypes       = [ctypes.c_void_p]
lib.mtl_free.restype        = ctypes.c_int

lib.mtl_mem_info.argtypes   = [ctypes.POINTER(ctypes.c_size_t)] * 2
lib.mtl_mem_info.restype    = ctypes.c_int

MiB = 1 << 20
budget_mib = 64


def metal_free():
    """What Metal itself says is left of the working set."""
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    assert lib.mtl_mem_info(ctypes.byref(free), ctypes.byref(total)) == 0
    return free.value


free_before = metal_free()

# ---- set a small budget --------------------------------------------------------
lib.mtl_set_budget(budget_mib * MiB)
assert lib.mtl_budget() == budget_mib * MiB, "mtl_budget() did not reflect mtl_set_budget()"

# ---- allocate within budget (40 MiB) -------------------------------------------
p1 = ctypes.c_void_p(0)
rc = lib.mtl_malloc(ctypes.byref(p1), 40 * MiB)
assert rc == 0 and p1.value, f"40 MiB alloc failed (rc={rc})"
used_after_first = lib.mtl_allocated()
assert used_after_first >= 40 * MiB, f"mtl_allocated() = {used_after_first} < 40 MiB"

# ---- allocate at the limit (24 MiB, total 64 MiB, right at budget) -------------
p2 = ctypes.c_void_p(0)
rc = lib.mtl_malloc(ctypes.byref(p2), 24 * MiB)
assert rc == 0 and p2.value, f"24 MiB alloc at boundary failed (rc={rc})"

# ---- allocation that exceeds the budget must fail (1 MiB over) -----------------
p3 = ctypes.c_void_p(0)
print("Expecting budget-exceeded message on stderr:")
rc = lib.mtl_malloc(ctypes.byref(p3), 1 * MiB)
assert rc != 0 and not p3.value, \
    f"Over-budget alloc should have failed; rc={rc} ptr={p3.value}"
print("OK: over-budget allocation was rejected")

# ---- used bytes must not have changed ------------------------------------------
used_after_reject = lib.mtl_allocated()
assert used_after_reject == lib.mtl_budget(), \
    f"mtl_allocated() changed after rejected alloc: {used_after_reject}"

# ---- free and verify total drops -----------------------------------------------
lib.mtl_free(p1)
lib.mtl_free(p2)
assert lib.mtl_allocated() == 0, \
    f"mtl_allocated() not 0 after all frees: {lib.mtl_allocated()}"
assert metal_free() >= free_before - MiB, \
    f"the freed buffers are still allocated: {(free_before - metal_free()) // MiB} MiB"
print("OK: the freed buffers are gone in Metal's own count too")

print(f"PASS: budget enforcement works ({budget_mib} MiB budget)")
