# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""CUDA launches look a task function up once and keep its handle."""

import ctypes
import os
import re

import numpy as np
import pytest

import taichi as ti
from tests import test_utils

N = 64
TASKS = 5


def _lookups(capfd, call):
    """How many functions the driver was asked for during call()."""
    if os.name == "nt":
        pytest.skip("the C library's output buffer is not flushed this way on Windows")
    libc = ctypes.CDLL(None)
    ti.profiler.clear_scoped_profiler_info()
    call()
    libc.fflush(None)
    capfd.readouterr()
    ti.profiler.print_scoped_profiler_info()
    libc.fflush(None)
    text = re.sub(r"\x1b\[[\d;]*m", "", capfd.readouterr().out)
    # An empty capture must not pass for "no lookups".
    assert "[Profiler thread" in text
    return sum(int(n) for n in re.findall(r"cuda_module_get_function +\[(\d+) x", text))


def _five_tasks():
    x = ti.field(ti.f64, shape=N)
    t = ti.field(ti.f64, shape=())

    # Parallel and serial tasks alternate and each reads what the one before
    # wrote, so a wrong handle or order gives a wrong result.
    @ti.kernel
    def run(a: ti.i32):
        for i in range(N):
            x[i] = i + a
        t[None] = x[3]
        for i in range(N):
            x[i] = 2 * x[i] + t[None]
        t[None] += x[5]
        for i in range(N):
            x[i] -= t[None]

    return x, run


def _expected(a):
    return 2.0 * np.arange(N) - a - 13


@test_utils.test(arch=ti.cuda, default_fp=ti.f64)
def test_repeated_launches_look_nothing_up(capfd):
    x, run = _five_tasks()

    def first():
        run(1)
        ti.sync()

    def repeated():
        for a in range(10):
            run(a)
            ti.sync()

    assert _lookups(capfd, first) >= TASKS
    np.testing.assert_array_equal(x.to_numpy(), _expected(1))
    assert _lookups(capfd, repeated) == 0
    np.testing.assert_array_equal(x.to_numpy(), _expected(9))


@test_utils.test(arch=ti.cuda, default_fp=ti.f64)
def test_handles_are_not_kept_across_programs(capfd):
    for a in range(3):
        ti.reset()
        ti.init(arch=ti.cuda, default_fp=ti.f64)
        x, run = _five_tasks()
        assert _lookups(capfd, lambda: run(a)) >= TASKS
        run(a + 1)
        np.testing.assert_array_equal(x.to_numpy(), _expected(a + 1))
