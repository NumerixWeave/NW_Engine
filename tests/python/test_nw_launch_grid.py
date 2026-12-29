# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Range-fors whose bounds are known only at run time.

On CUDA the launcher sizes the grid of such a loop from the kernel arguments
when each bound is a constant, an i32 scalar argument or one axis of an array
shape, and uses the full grid otherwise. The results must not depend on it.

The full grid is set to 64 blocks of 32 threads here, so that a loop can be
longer than one pass of the full grid without being large.
"""

import os
import pathlib

import numpy as np
import pytest

import taichi as ti
from taichi.nw import linalg as la
from taichi.profiler.kernel_profiler import get_default_kernel_profiler
from tests import test_utils

BLOCK = 32
FULL_GRID = 64
FULL = BLOCK * FULL_GRID
# Empty, one, around one block, some blocks, around the full grid, above it.
SIZES = [0, 1, BLOCK - 1, BLOCK, BLOCK + 1, 1000, FULL, FULL + 1, 2 * FULL + 5]
ARCHS = [ti.cpu, ti.cuda]
OLD_MTIME_NS = 1_000_000_000 * 10**9


def _blocks(n):
    return min(FULL_GRID, max(1, -(-n // BLOCK)))


def _range_for_grids(call):
    """(grid, block) of every range-for task launched by call()."""
    profiler = get_default_kernel_profiler()
    profiler.clear_info()
    call()
    profiler._update_records()
    return [(r.grid_size, r.block_size) for r in profiler._traced_records if "range_for" in r.name]


@pytest.mark.parametrize("dtype,np_dtype", [(ti.f32, np.float32), (ti.f64, np.float64), (ti.i32, np.int32)])
@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID)
def test_reductions(dtype, np_dtype):
    @ti.kernel
    def sum_shape(a: ti.types.ndarray(dtype=dtype, ndim=1)) -> dtype:
        s = ti.cast(0, dtype)
        ti.loop_config(block_dim=BLOCK)
        for i in range(a.shape[0]):
            s += a[i]
        return s

    @ti.kernel
    def sum_scalar(a: ti.types.ndarray(dtype=dtype, ndim=1), n: ti.i32) -> dtype:
        s = ti.cast(0, dtype)
        ti.loop_config(block_dim=BLOCK)
        for i in range(n):
            s += a[i]
        return s

    @ti.kernel
    def max_shape(a: ti.types.ndarray(dtype=dtype, ndim=1)) -> dtype:
        m = ti.cast(-5, dtype)
        ti.loop_config(block_dim=BLOCK)
        for i in range(a.shape[0]):
            ti.atomic_max(m, a[i])
        return m

    @ti.kernel
    def max_scalar(a: ti.types.ndarray(dtype=dtype, ndim=1), n: ti.i32) -> dtype:
        m = ti.cast(-5, dtype)
        ti.loop_config(block_dim=BLOCK)
        for i in range(n):
            ti.atomic_max(m, a[i])
        return m

    for n in SIZES:
        a = np.arange(1, n + 1, dtype=np_dtype)
        # Sums stay below 2^24, so they are exact in f32 too.
        total = n * (n + 1) // 2
        largest = n if n > 0 else -5
        assert sum_shape(a) == total
        assert max_shape(a) == largest
        # The array is longer than the loop: entries past n must not count.
        longer = np.arange(1, n + 8, dtype=np_dtype)
        assert sum_scalar(longer, n) == total
        assert max_scalar(longer, n) == largest


@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID)
def test_every_index_is_visited_once():
    @ti.kernel
    def over_shape(a: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        ti.loop_config(block_dim=BLOCK)
        for i in range(a.shape[0]):
            a[i] += 1

    @ti.kernel
    def over_scalar(a: ti.types.ndarray(dtype=ti.i32, ndim=1), n: ti.i32):
        ti.loop_config(block_dim=BLOCK)
        for i in range(n):
            a[i] += 1

    for n in SIZES:
        a = np.zeros(n, dtype=np.int32)
        over_shape(a)
        assert (a == 1).all()

        a = np.zeros(n + 8, dtype=np.int32)
        over_scalar(a, n)
        assert (a[:n] == 1).all()
        assert (a[n:] == 0).all()

        if n > 0:
            b = ti.ndarray(ti.i32, shape=n)
            b.fill(0)
            over_shape(b)
            assert (b.to_numpy() == 1).all()


@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID)
def test_run_time_begin():
    @ti.kernel
    def mark(a: ti.types.ndarray(dtype=ti.i32, ndim=1), offset: ti.i32, begin: ti.i32, end: ti.i32):
        ti.loop_config(block_dim=BLOCK)
        for i in range(begin, end):
            a[i + offset] += 1

    offset = 8
    for begin, end in [(0, 0), (5, 5), (7, 3), (-4, 60), (3, 3 + BLOCK), (3, 1000), (5, FULL + 6), (-8, 2 * FULL)]:
        a = np.zeros(2 * FULL + 16, dtype=np.int32)
        expected = np.zeros_like(a)
        expected[begin + offset : max(begin, end) + offset] = 1
        mark(a, offset, begin, end)
        assert (a == expected).all()


@test_utils.test(arch=ARCHS, saturating_grid_dim=FULL_GRID)
def test_computed_bound():
    # The bound is not an argument, although it starts as one.
    @ti.kernel
    def mark(a: ti.types.ndarray(dtype=ti.i32, ndim=1), n: ti.i32):
        m = n
        m = 2 * m + 1
        ti.loop_config(block_dim=BLOCK)
        for i in range(m):
            a[i] += 1

    for n in [0, 1, 31, 500, FULL]:
        a = np.zeros(2 * FULL + 8, dtype=np.int32)
        mark(a, n)
        assert (a[: 2 * n + 1] == 1).all()
        assert (a[2 * n + 1 :] == 0).all()


def _check_grid_follows_the_arguments():
    @ti.kernel
    def over_shape(a: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        ti.loop_config(block_dim=BLOCK)
        for i in range(a.shape[0]):
            a[i] += 1

    @ti.kernel
    def over_second_axis(a: ti.types.ndarray(dtype=ti.i32, ndim=2)):
        ti.loop_config(block_dim=BLOCK)
        for j in range(a.shape[1]):
            a[0, j] += 1

    @ti.kernel
    def over_array(a: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        ti.loop_config(block_dim=BLOCK)
        for i in a:
            a[i] += 1

    @ti.kernel
    def over_scalars(a: ti.types.ndarray(dtype=ti.i32, ndim=1), begin: ti.i32, end: ti.i32):
        ti.loop_config(block_dim=BLOCK)
        for i in range(begin, end):
            a[i] += 1

    for n in SIZES:
        a = np.zeros(n, dtype=np.int32)
        assert _range_for_grids(lambda: over_shape(a)) == [(_blocks(n), BLOCK)]
        assert _range_for_grids(lambda: over_array(a)) == [(_blocks(n), BLOCK)]
        b = np.zeros((3, n), dtype=np.int32)
        assert _range_for_grids(lambda: over_second_axis(b)) == [(_blocks(n), BLOCK)]
        c = np.zeros(n + 3, dtype=np.int32)
        assert _range_for_grids(lambda: over_scalars(c, 3, n + 3)) == [(_blocks(n), BLOCK)]
    c = np.zeros(8, dtype=np.int32)
    assert _range_for_grids(lambda: over_scalars(c, 7, 3)) == [(1, BLOCK)]


@test_utils.test(arch=ti.cuda, saturating_grid_dim=FULL_GRID, kernel_profiler=True, advanced_optimization=True)
def test_grid_follows_the_arguments():
    _check_grid_follows_the_arguments()


# Without the algebraic simplification the bound of a loop over an array keeps
# its multiplication by 1.
@test_utils.test(arch=ti.cuda, saturating_grid_dim=FULL_GRID, kernel_profiler=True, advanced_optimization=False)
def test_grid_without_advanced_optimization():
    _check_grid_follows_the_arguments()


@test_utils.test(
    arch=ti.cuda, saturating_grid_dim=FULL_GRID, default_gpu_block_dim=BLOCK, kernel_profiler=True, default_fp=ti.f64
)
def test_grid_of_the_field_reductions():
    """The reductions of ti.nw.linalg loop over the length of a field view."""
    out, outs = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=2)
    for n in (1, BLOCK + 1, 1000, FULL + 1):
        x, y, z = (ti.field(ti.f64, shape=n) for _ in range(3))
        x.fill(1.0)
        y.fill(2.0)
        for call in (
            lambda: la.dot_into(out, x, y),
            lambda: la.norm_into(out, x),
            lambda: la.max_abs_into(out, x),
            lambda: la.multi_dot_into(outs, x, (x, y)),
            lambda: la.mul_and_dot_into(out, z, x, y),
        ):
            # The first call may also run the kernels that set up new fields.
            call()
            assert _range_for_grids(call) == [(_blocks(n), BLOCK)]


@test_utils.test(arch=ti.cuda, saturating_grid_dim=FULL_GRID, kernel_profiler=True)
def test_each_loop_has_its_own_grid():
    @ti.kernel
    def two_loops(a: ti.types.ndarray(dtype=ti.i32, ndim=1), b: ti.types.ndarray(dtype=ti.i32, ndim=1), n: ti.i32):
        ti.loop_config(block_dim=BLOCK)
        for i in range(a.shape[0]):
            a[i] += 1
        ti.loop_config(block_dim=BLOCK)
        for i in range(n):
            b[i] += 1

    a = np.zeros(1000, dtype=np.int32)
    b = np.zeros(100, dtype=np.int32)
    assert _range_for_grids(lambda: two_loops(a, b, 40)) == [(_blocks(1000), BLOCK), (_blocks(40), BLOCK)]
    assert (a == 1).all()
    assert (b[:40] == 1).all() and (b[40:] == 0).all()


@test_utils.test(arch=ti.cuda, saturating_grid_dim=FULL_GRID, kernel_profiler=True)
def test_grid_of_a_computed_bound_is_full():
    @ti.kernel
    def mark(a: ti.types.ndarray(dtype=ti.i32, ndim=1), n: ti.i32):
        ti.loop_config(block_dim=BLOCK)
        for i in range(2 * n + 1):
            a[i] += 1

    # The cast changes the type, so the bound is not the argument itself.
    @ti.kernel
    def mark_i64(a: ti.types.ndarray(dtype=ti.i32, ndim=1), n: ti.i64):
        ti.loop_config(block_dim=BLOCK)
        for i in range(ti.cast(n, ti.i32)):
            a[i] += 1

    a = np.zeros(8, dtype=np.int32)
    assert _range_for_grids(lambda: mark(a, 2)) == [(FULL_GRID, BLOCK)]
    assert _range_for_grids(lambda: mark_i64(a, 5)) == [(FULL_GRID, BLOCK)]
    assert (a == [2, 2, 2, 2, 2, 0, 0, 0]).all()


@test_utils.test(arch=[ti.cuda, ti.vulkan, ti.amdgpu])
def test_negative_block_dim_is_rejected():
    @ti.kernel
    def mark(n: ti.i32):
        ti.loop_config(block_dim=-BLOCK)
        for i in range(n):
            pass

    with pytest.raises(Exception, match="v >= 0"):
        mark(1)


@ti.kernel
def _cached_probe(a: ti.types.ndarray(dtype=ti.i32, ndim=1), begin: ti.i32):
    ti.loop_config(block_dim=BLOCK)
    for i in range(begin, a.shape[0]):
        a[i] += 1


def test_grid_of_a_cached_kernel(tmp_path):
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("backend not available")
    cache = pathlib.Path(tmp_path) / "cache"

    def run(n, begin):
        ti.init(
            arch=ti.cuda,
            enable_fallback=False,
            offline_cache=True,
            offline_cache_file_path=str(cache),
            saturating_grid_dim=FULL_GRID,
            kernel_profiler=True,
        )
        try:
            a = np.zeros(n, dtype=np.int32)
            grids = _range_for_grids(lambda: _cached_probe(a, begin))
            assert (a[:begin] == 0).all() and (a[begin:] == 1).all()
        finally:
            ti.reset()
        return grids

    assert run(100, 0) == [(_blocks(100), BLOCK)]
    files = sorted(cache.glob("*.tic"))
    assert files
    for path in files:
        os.utime(path, ns=(OLD_MTIME_NS, OLD_MTIME_NS))
    assert run(1000, 300) == [(_blocks(700), BLOCK)]
    # The second run loaded the kernel: a compiled one is written again.
    assert all(path.stat().st_mtime_ns == OLD_MTIME_NS for path in files)
