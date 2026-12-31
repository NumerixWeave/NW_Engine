# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Kernel cache entries of kernels that call real functions.

The key of such a kernel holds the body of every real function that it reaches,
and the order in which the kernel calls them.
"""

import pytest

import taichi as ti
from tests.python import test_nw_cuda_jit_stats as probe

# The architectures that support real functions; see test_function.py.
ARCHS = ["cpu", "cuda"]


@pytest.fixture(params=ARCHS)
def arch(request):
    probe._arch_param(request.param)
    return request.param


@pytest.fixture(params=[False, True], ids=["memory", "disk"])
def program(request, arch, tmp_path):
    """A program with an empty cache of its own, with the offline cache off and on."""
    ti.init(
        arch=getattr(ti, arch),
        enable_fallback=False,
        offline_cache=request.param,
        offline_cache_file_path=str(tmp_path / "cache"),
        cuda_stack_limit=4096,
        gdb_trigger=False,
    )
    yield
    ti.reset()


def test_kernels_that_call_different_functions(program):
    def make(constant):
        @ti.real_func
        def add(x: ti.i32) -> ti.i32:
            return x + constant

        @ti.kernel
        def run() -> ti.i32:
            return add(1)

        return run

    runs = [make(1), make(2)]
    assert [run() for run in runs] == [2, 3]


def test_kernels_that_call_two_functions_in_another_order(program):
    x = ti.field(ti.i32, shape=())

    @ti.real_func
    def add():
        x[None] += 5

    @ti.real_func
    def triple():
        x[None] *= 3

    @ti.kernel
    def add_first():
        add()
        triple()

    @ti.kernel
    def triple_first():
        triple()
        add()

    results = []
    for run in (add_first, triple_first):
        x[None] = 1
        run()
        results.append(x[None])
    assert results == [18, 8]


def test_function_built_inside_the_function_that_it_calls(program):
    """`odd` is built while the body of `even` is not finished, and is then called by a kernel
    of its own. The two pairs differ in `even` only."""

    def make(constant):
        @ti.real_func
        def even(n: ti.i32) -> ti.i32:
            if n <= 0:
                return constant
            else:
                return odd(n - 1)

        @ti.real_func
        def odd(n: ti.i32) -> ti.i32:
            if n <= 0:
                return 0
            else:
                return even(n - 1)

        @ti.kernel
        def run_even() -> ti.i32:
            return even(2)

        @ti.kernel
        def run_odd() -> ti.i32:
            return odd(1)

        return run_even, run_odd

    results = []
    for constant in (5, 7):
        run_even, run_odd = make(constant)
        # The first call decides which of the two functions is built first.
        results.append((run_even(), run_odd()))
    assert results == [(5, 5), (7, 7)]


# `first` and `second` have one body and `swapped` another, so there are two entries.
_SCRIPT = """
import sys
import taichi as ti

ti.init(arch=getattr(ti, sys.argv[1]), enable_fallback=False,
        offline_cache=True, offline_cache_file_path=sys.argv[2])

@ti.real_func
def shift(x: ti.i32) -> ti.i32:
    return x + CONSTANT

@ti.real_func
def triple(x: ti.i32) -> ti.i32:
    return x * 3

@ti.kernel
def first(x: ti.i32) -> ti.i32:
    return triple(shift(x))

@ti.kernel
def second(x: ti.i32) -> ti.i32:
    return triple(shift(x))

@ti.kernel
def swapped(x: ti.i32) -> ti.i32:
    return shift(triple(x))

assert first(1) == second(1) == 3 * (1 + CONSTANT)
assert swapped(1) == 3 + CONSTANT
ti.reset()
"""


def test_unchanged_functions_hit_the_cache(tmp_path, monkeypatch, arch):
    def run(constant):
        monkeypatch.setattr(probe, "_SCRIPT", _SCRIPT.replace("CONSTANT", str(constant)))
        (line,) = probe._run(tmp_path, arch, tmp_path / "cache", "1")
        stats = probe._parse(line)
        # `second` finds the entry of `first` in memory.
        assert stats["cache_memory_hits"] >= 1
        assert stats["cache_disk_failures"] == 0
        return stats["cache_misses"], stats["cache_files_written"], stats["cache_disk_hits"]

    assert run(2) == (2, 2, 0)
    assert run(2) == (0, 0, 2)
    assert run(4) == (2, 2, 0)
    assert run(2) == (0, 0, 2)
