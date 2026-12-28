# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Sums, minima and maxima of a parallel loop in 64-bit types, and i32 minima and maxima.

Each thread keeps a partial result and adds it to the destination at the end
of the task. On CUDA the 32 threads of a full warp first combine their
partials and one atomic operation follows; with fewer than 32 active threads
(a block of 8 here) every thread does its own. Both must give the same result
as the CPU: integers, minima and maxima exactly, f64 sums within the rounding
error of a sum in any order.

A block size on CUDA is a multiple of 32 or a power of two below it, so a
block has only full warps or is one partial warp. A warp whose threads run no
iteration (n not a multiple of 32) still takes part with the identity.

The full grid is 64 blocks, so the largest size is above one pass of it for
every block size used here.
"""

import math
import re

import numpy as np
import pytest

import taichi as ti
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda]
FULL_GRID = 64
# A full warp, several warps per block, and fewer than a warp.
BLOCKS = [32, 128, 8]
SIZES = [0, 1, 31, 32, 33, 65, 1000, FULL_GRID * 128 + 77]
# Sets both 32-bit halves and carries between them in a sum.
STEP = 2**33 + 1

DTYPES = [(ti.i64, np.int64), (ti.u64, np.uint64), (ti.f64, np.float64)]


def _values(np_dtype, n, seed):
    """n distinct values in a random order."""
    rng = np.random.default_rng(seed)
    i = np.arange(n, dtype=np.int64)
    if np_dtype == np.int64:
        v = (i + 1) * STEP * np.where(i % 2 == 0, 1, -1)
    elif np_dtype == np.uint64:
        # Half of them at or above 2**63: a signed comparison would order them wrongly.
        v = (i.astype(np.uint64) + np.uint64(1)) * np.uint64(STEP) + np.where(i % 2 == 1, np.uint64(2**63), np.uint64(0))
    else:
        v = rng.standard_normal(n) * np.exp2(rng.integers(-20, 20, n))
    return rng.permutation(v).astype(np_dtype)


def _initial(np_dtype):
    """Starting values of the sum, minimum, maximum and difference. They are not
    the identities, so the result of an empty loop shows that no thread changed them."""
    if np_dtype == np.uint64:
        return 3, 2**63 + 5, 2**63 + 5, 11
    if np_dtype == np.int64:
        return 3, 7, 7, 11
    return 0.25, 7.0, 7.0, 0.5


def _wrap(x, np_dtype):
    if np_dtype == np.uint64:
        return x % 2**64
    if np_dtype == np.int64:
        return (x + 2**63) % 2**64 - 2**63
    return x


def _expected_int(np_dtype, values, initial):
    s0, lo0, hi0, d0 = initial
    ints = [int(x) for x in values]
    total = sum(ints)
    return _wrap(s0 + total, np_dtype), min([lo0] + ints), max([hi0] + ints), _wrap(d0 - total, np_dtype)


def _check_sum(got, values, s0, eps):
    """got against the exact sum, within the error bound of a sum in any order."""
    exact = math.fsum([s0] + [float(x) for x in values])
    bound = 2 * (len(values) + 1) * eps * (abs(s0) + float(np.sum(np.abs(np.asarray(values, dtype=np.float64)))))
    assert abs(got - exact) <= bound, (got, exact, bound)


def _check(np_dtype, got, values, initial):
    if np_dtype == np.float64:
        eps = np.finfo(np.float64).eps
        _check_sum(got[0], values, initial[0], eps)
        assert got[1] == min([initial[1]] + [float(x) for x in values])
        assert got[2] == max([initial[2]] + [float(x) for x in values])
        _check_sum(got[3], -values, initial[3], eps)
    else:
        assert tuple(int(x) for x in got) == _expected_int(np_dtype, values, initial)


def _make_kernels(dtype, block, n_const=0):
    """Fields and three kernels that each reduce into all four fields in one loop:
    the bound is a run-time scalar, an array shape, or the constant n_const."""
    fields = tuple(ti.field(dtype, shape=()) for _ in range(4))
    s, lo, hi, d = fields

    @ti.kernel
    def reduce_runtime(a: ti.types.ndarray(dtype=dtype, ndim=1), n: ti.i32):
        ti.loop_config(block_dim=block)
        for i in range(n):
            s[None] += a[i]
            ti.atomic_min(lo[None], a[i])
            ti.atomic_max(hi[None], a[i])
            d[None] -= a[i]

    @ti.kernel
    def reduce_shape(a: ti.types.ndarray(dtype=dtype, ndim=1)):
        ti.loop_config(block_dim=block)
        for i in range(a.shape[0]):
            s[None] += a[i]
            ti.atomic_min(lo[None], a[i])
            ti.atomic_max(hi[None], a[i])
            d[None] -= a[i]

    @ti.kernel
    def reduce_literal(a: ti.types.ndarray(dtype=dtype, ndim=1)):
        ti.loop_config(block_dim=block)
        for i in range(n_const):
            s[None] += a[i]
            ti.atomic_min(lo[None], a[i])
            ti.atomic_max(hi[None], a[i])
            d[None] -= a[i]

    return fields, reduce_runtime, reduce_shape, reduce_literal


def _run(kernel, fields, initial, *args):
    for f, v in zip(fields, initial):
        f[None] = v
    kernel(*args)
    return tuple(f[None] for f in fields)


def _ndarray(dtype, values):
    a = ti.ndarray(dtype, shape=max(len(values), 1))
    if len(values):
        a.from_numpy(values)
    return a


@pytest.mark.parametrize("dtype,np_dtype", DTYPES)
@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("n", SIZES)
@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID)
def test_sum_min_max(dtype, np_dtype, block, n):
    fields, reduce_runtime, reduce_shape, reduce_literal = _make_kernels(dtype, block, n)
    values = _values(np_dtype, n, seed=n)
    a = _ndarray(dtype, values)
    initial = _initial(np_dtype)
    runs = [_run(reduce_runtime, fields, initial, a, n), _run(reduce_literal, fields, initial, a)]
    # The loop over a.shape[0] needs an array of length n; length 0 is not allowed.
    if n:
        runs.append(_run(reduce_shape, fields, initial, a))
    for got in runs:
        _check(np_dtype, got, values, initial)


@pytest.mark.parametrize("dtype,np_dtype", DTYPES[:2])
@pytest.mark.parametrize("block", [32, 128])
@pytest.mark.parametrize("n", [100, FULL_GRID * 32 + 77])
@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID)
def test_integer_wraparound(dtype, np_dtype, block, n):
    # The extreme values of the type, and sums that wrap around many times.
    if np_dtype == np.int64:
        special = [2**63 - 1, -(2**63), 0, -1, 1]
        rest = [2**62 + k * STEP for k in range(1, n - len(special) + 1)]
    else:
        special = [2**64 - 1, 0, 1, 2**63]
        rest = [2**63 + k * STEP for k in range(1, n - len(special) + 1)]
    values = np.random.default_rng(6).permutation(np.array(special + rest, dtype=np_dtype))
    fields, reduce_runtime, _, _ = _make_kernels(dtype, block)
    initial = (5, 5, 5, 5)
    got = _run(reduce_runtime, fields, initial, _ndarray(dtype, values), n)
    _check(np_dtype, got, values, initial)


@pytest.mark.parametrize("case", ["negative", "extreme", "equal", "all_lowest", "all_largest"])
@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("n", [1, 33, FULL_GRID * 32 + 77])
@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID)
def test_i32_min_max(case, block, n):
    lowest, largest = -(2**31), 2**31 - 1
    rng = np.random.default_rng(8)
    if case == "negative":
        values = rng.integers(-(10**9), -1, n)
    elif case == "extreme":
        values = rng.integers(-5, 5, n)
        values[0] = lowest
        values[-1] = largest
    else:
        values = np.full(n, {"equal": -3, "all_lowest": lowest, "all_largest": largest}[case])
    values = values.astype(np.int32)
    fields, reduce_runtime, _, _ = _make_kernels(ti.i32, block)
    a = _ndarray(ti.i32, values)
    # Starting values that every element replaces or equals, and some that may win.
    for lo, hi in ((largest, lowest), (-3, -3)):
        got = _run(reduce_runtime, fields, (0, lo, hi, 0), a, n)
        assert got[1:3] == (min(lo, int(values.min())), max(hi, int(values.max()))), got


@pytest.mark.parametrize("block", [32, 128])
@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID)
def test_f64_exact_sum(block):
    # Integer values below 2**53: every partial sum is exact in any order.
    n = FULL_GRID * block + 77
    values = _values(np.int64, n, seed=1).astype(np.float64) / STEP * 3
    fields, reduce_runtime, _, _ = _make_kernels(ti.f64, block)
    got = _run(reduce_runtime, fields, (0.0, 0.0, 0.0, 0.0), _ndarray(ti.f64, values), n)
    total = float(np.sum(values))
    assert got == (total, min(0.0, float(values.min())), max(0.0, float(values.max())), -total)


@pytest.mark.parametrize(
    "n,nan_at",
    [(1, [0]), (33, [0]), (33, [1]), (33, [32]), (1000, [0, 1, 31, 500, 999])],
)
@pytest.mark.parametrize("block", [32, 8])
@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID, fast_math=False)
def test_f64_nan(n, nan_at, block):
    # What the engine does with a NaN element, on CPU and CUDA alike:
    # - A sum (and a difference) is NaN: each addition propagates it.
    # - A minimum or maximum ignores it. In the loop, ti.atomic_min/max on a
    #   thread's partial is lowered to llvm.minnum/maxnum (demote_atomics,
    #   codegen_llvm.cpp, visit(BinaryOpStmt)), which return the other operand
    #   when one is NaN. The partial starts at the finite largest or lowest
    #   value, so it never becomes NaN, and neither the combination within the
    #   warp nor the atomic operation on the result sees a NaN.
    # The positions put a NaN in the first lane of a warp, in another lane,
    # and in the first lane of the second block.
    values = _values(np.float64, n, seed=4)
    values[nan_at] = np.nan
    finite = [float(x) for x in values if not math.isnan(x)]
    fields, reduce_runtime, _, _ = _make_kernels(ti.f64, block)
    got = _run(reduce_runtime, fields, (0.25, 7.0, -7.0, 0.5), _ndarray(ti.f64, values), n)
    assert math.isnan(got[0]) and math.isnan(got[3]), got
    assert got[1] == min([7.0] + finite), got
    assert got[2] == max([-7.0] + finite), got


@pytest.mark.parametrize("block", [32, 8])
@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID, fast_math=False)
def test_f64_inf(block):
    # fast_math assumes no infinities, so it is off here.
    n = 100
    values = _values(np.float64, n, seed=7)
    finite = [float(x) for x in values]
    fields, reduce_runtime, _, _ = _make_kernels(ti.f64, block)
    values[3] = np.inf
    got = _run(reduce_runtime, fields, (0.25, 7.0, -7.0, 0.5), _ndarray(ti.f64, values), n)
    rest = finite[:3] + finite[4:]
    assert got == (math.inf, min([7.0] + rest), math.inf, -math.inf)
    values[50] = -np.inf
    got = _run(reduce_runtime, fields, (0.25, 7.0, -7.0, 0.5), _ndarray(ti.f64, values), n)
    assert math.isnan(got[0]) and math.isnan(got[3]) and got[1:3] == (-math.inf, math.inf), got


@pytest.mark.parametrize("dtype,np_dtype", DTYPES + [(ti.i32, np.int32), (ti.f32, np.float32)])
@pytest.mark.parametrize("block", [32, 128])
@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID)
def test_local_sums_in_one_kernel(dtype, np_dtype, block):
    # Two loops reducing into kernel-local variables, and one loop with two.
    n = 1000
    if np_dtype in (np.int32, np.float32):
        av = np.arange(1, n + 1, dtype=np_dtype)
        bv = (np.arange(n, dtype=np_dtype) * 3 + 2).astype(np_dtype)
    else:
        av = _values(np_dtype, n, seed=2)
        bv = _values(np_dtype, n, seed=3)
    a = _ndarray(dtype, av)
    b = _ndarray(dtype, bv)

    @ti.kernel
    def sums(a: ti.types.ndarray(dtype=dtype, ndim=1), b: ti.types.ndarray(dtype=dtype, ndim=1)) -> ti.types.vector(4, dtype):
        sa = ti.cast(0, dtype)
        sb = ti.cast(0, dtype)
        ti.loop_config(block_dim=block)
        for i in range(n):
            sa += a[i]
        ti.loop_config(block_dim=block)
        for i in range(n):
            sb += b[i]
        lo = a[0]
        hi = b[0]
        ti.loop_config(block_dim=block)
        for i in range(n):
            ti.atomic_min(lo, a[i])
            ti.atomic_max(hi, b[i])
        return ti.Vector([sa, sb, lo, hi])

    got = sums(a, b)
    if np_dtype in (np.float64, np.float32):
        eps = np.finfo(np_dtype).eps
        _check_sum(float(got[0]), av, 0.0, eps)
        _check_sum(float(got[1]), bv, 0.0, eps)
        assert float(got[2]) == float(av.min()) and float(got[3]) == float(bv.max())
    else:
        want = [_wrap(sum(int(x) for x in av), np_dtype), _wrap(sum(int(x) for x in bv), np_dtype), int(av.min()), int(bv.max())]
        assert [int(x) for x in got] == want


@pytest.mark.parametrize("dtype,np_dtype", DTYPES)
@pytest.mark.parametrize("leaf", ["bitmasked", "pointer"])
@pytest.mark.parametrize("block", [32, 64])
@pytest.mark.parametrize("n", [0, 1, 33, 1000])
@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID)
def test_struct_for(dtype, np_dtype, leaf, block, n):
    # A sparse leaf: the struct-for visits the n active cells only, and every
    # thread of a block finishes its reductions after each list element.
    cap = 4096
    x = ti.field(dtype)
    getattr(ti.root, leaf)(ti.i, cap).place(x)
    fields = tuple(ti.field(dtype, shape=()) for _ in range(4))
    s, lo, hi, d = fields
    values = _values(np_dtype, n, seed=5)
    stride = cap // max(n, 1)

    @ti.kernel
    def fill(a: ti.types.ndarray(dtype=dtype, ndim=1)):
        for i in range(n):
            x[i * stride] = a[i]

    @ti.kernel
    def reduce():
        ti.loop_config(block_dim=block)
        for i in x:
            s[None] += x[i]
            ti.atomic_min(lo[None], x[i])
            ti.atomic_max(hi[None], x[i])
            d[None] -= x[i]

    fill(_ndarray(dtype, values))
    initial = _initial(np_dtype)
    _check(np_dtype, _run(reduce, fields, initial), values, initial)


# Atomic instruction each of these reductions ends with on CUDA, as PTX. Integer
# minima and maxima are hardware atomics; f64 minima and maxima are a
# compare-and-swap loop.
_PTX_ATOMIC = {
    ("f64", "add"): r"\.add\.f64\b",
    ("i64", "add"): r"\.add\.[us]64\b",
    ("u64", "add"): r"\.add\.[us]64\b",
    ("i32", "min"): r"\.min\.s32\b",
    ("i32", "max"): r"\.max\.s32\b",
    ("i64", "min"): r"\.min\.s64\b",
    ("i64", "max"): r"\.max\.s64\b",
    ("u64", "min"): r"\.min\.u64\b",
    ("u64", "max"): r"\.max\.u64\b",
    ("f64", "min"): r"\.cas\.b64\b",
    ("f64", "max"): r"\.cas\.b64\b",
}


@test_utils.test(arch=[ti.cuda])
def test_ptx_combines_warp(tmp_path, monkeypatch):
    # Each reduction is alone in its kernel, so each is checked on its own: its
    # PTX shuffles within the warp, and ends with the atomic of the table above.
    # ti.init runs again after the change of directory, so that every PTX file
    # it and the kernels write lands in tmp_path.
    monkeypatch.chdir(tmp_path)
    ti.init(arch=ti.cuda, enable_fallback=False, device_memory_GB=0.3, print_kernel_asm=True, offline_cache=False)
    dtypes = {"f64": ti.f64, "i32": ti.i32, "i64": ti.i64, "u64": ti.u64}

    def make(name, op):
        dtype = dtypes[name]
        r = ti.field(dtype, shape=())

        def kernel(a: ti.types.ndarray(dtype=dtype, ndim=1)):
            for i in range(a.shape[0]):
                if ti.static(op == "add"):
                    r[None] += a[i]
                if ti.static(op == "min"):
                    ti.atomic_min(r[None], a[i])
                if ti.static(op == "max"):
                    ti.atomic_max(r[None], a[i])

        kernel.__name__ = kernel.__qualname__ = f"nw_red_{name}_{op}"
        return ti.kernel(kernel)

    # All fields exist before the first launch.
    kernels = {case: make(*case) for case in _PTX_ATOMIC}
    for (name, op), kernel in kernels.items():
        kernel(ti.ndarray(dtypes[name], shape=64))
    texts = [p.read_bytes().rstrip(b"\0").decode() for p in tmp_path.glob("taichi_kernel_nvptx_*.ptx")]
    for (name, op), atomic in _PTX_ATOMIC.items():
        ptx = "\n".join(text for text in texts if f"nw_red_{name}_{op}" in text)
        assert ptx, f"no PTX for {name} {op} in {tmp_path}"
        assert "shfl.sync.down" in ptx, f"{name} {op}: no warp shuffle; PTX in {tmp_path}"
        assert re.search(r"\b(?:atom|red)(?:\.\w+)*" + atomic, ptx), f"{name} {op}: no {atomic}; PTX in {tmp_path}"
