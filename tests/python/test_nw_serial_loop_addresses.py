# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""x[i] in one iteration of a serial loop is another place than x[i] in the next.

Each kernel has an `if` between the accesses, so that the compiler compares
accesses of different parts of the loop body, also across the end of an
iteration. The expected values are those of the same steps in plain Python.
"""

import numpy as np
import pytest

import taichi as ti
from tests import test_utils

N = 5
ARCHS = [ti.cpu, ti.cuda]


def _run_both(steps, first, **arguments):
    """Runs |steps| as a kernel and on NumPy arrays, on fields of N values."""
    fields = [ti.field(ti.f32, shape=N) for _ in range(3)]
    arrays = [np.full(N, value, np.float32) for value in first]
    for field, array in zip(fields, arrays):
        field.from_numpy(array)
    body = ti.func(steps)

    @ti.kernel
    def run(flag: ti.i32):
        for _ in range(1):
            body(fields[0], fields[1], fields[2], flag)

    for flag in (0, 1):
        run(flag)
        steps(*arrays, flag)
        for field, array in zip(fields, arrays):
            np.testing.assert_array_equal(field.to_numpy(), array)


def _load_after_a_store_of_another_iteration(x, y, z, flag):
    x[0] = 7
    for i in range(3):
        x[i] = 7
        if flag:
            z[0] = 1
        y[i] = x[0]
        x[i] = 5


def _store_read_in_the_next_iteration(x, y, z, flag):
    for i in range(2):
        y[i] = x[i]
        x[1] = 7
        if flag:
            z[0] = 1
        x[i] = 5
    x[1] = 9


def _store_read_two_iterations_later(x, y, z, flag):
    for i in range(3):
        y[i] = x[i]
        x[i + 2] = 10 + i
        if flag:
            z[i] = x[i + 1]
        x[i] = 3
    x[2] = 1
    x[3] = 1
    x[4] = 1


def _same_place_in_every_iteration(x, y, z, flag):
    for i in range(4):
        x[2] = i
        if flag:
            z[i] = 1
        y[i] = x[2]
        x[2] = -1


def _nested_loops(x, y, z, flag):
    for i in range(2):
        for j in range(3):
            y[j] += x[i + j]
            x[2] = 4
            if flag:
                z[j] = x[j]
            x[i + j] = 6
        x[0] = 8


def _while_loop(x, y, z, flag):
    i = 0
    while i < 3:
        j = i
        y[j] = x[j]
        x[2] = 7
        if flag:
            z[0] = 1
        x[j] = 5
        i += 1
    x[2] = 9


STEPS = [
    _load_after_a_store_of_another_iteration,
    _store_read_in_the_next_iteration,
    _store_read_two_iterations_later,
    _same_place_in_every_iteration,
    _nested_loops,
    _while_loop,
]


@pytest.mark.parametrize("steps", STEPS, ids=lambda f: f.__name__.strip("_"))
@test_utils.test(arch=ARCHS)
def test_field_in_a_serial_loop(steps):
    _run_both(steps, (3, 0, 0))


@test_utils.test(arch=ARCHS)
def test_local_vector_in_a_serial_loop():
    x = ti.Vector.field(N, ti.f32, shape=2)
    x.from_numpy(np.arange(1, 2 * N + 1, dtype=np.float32).reshape(2, N))
    y = ti.Vector.field(N, ti.f32, shape=2)

    @ti.kernel
    def run(flag: ti.i32):
        for e in x:
            s = x[e] * 1.0
            r = s * 0.0
            for i in range(N - 1):
                r[i] = s[i] + s[0]
                s[i + 1] = r[i]
                if flag:
                    s[0] = 2.0
                s[i] = 5.0
            y[e] = r + s

    for flag in (0, 1):
        run(flag)
        s = x.to_numpy()
        r = s * 0
        for i in range(N - 1):
            r[:, i] = s[:, i] + s[:, 0]
            s[:, i + 1] = r[:, i]
            if flag:
                s[:, 0] = 2
            s[:, i] = 5
        np.testing.assert_array_equal(y.to_numpy(), r + s)


@test_utils.test(arch=ARCHS)
def test_serialized_loop_at_the_top_level():
    x, y, z = (ti.field(ti.f32, shape=N) for _ in range(3))
    x.fill(3)

    @ti.kernel
    def run(flag: ti.i32):
        ti.loop_config(serialize=True)
        for i in range(2):
            y[i] = x[i]
            x[1] = 7
            if flag:
                z[0] = 1
            x[i] = 5
        x[1] = 9

    run(1)
    assert y.to_numpy().tolist() == [3, 7, 0, 0, 0]
    assert x.to_numpy().tolist() == [5, 9, 3, 3, 3]


@test_utils.test(arch=ARCHS)
def test_loop_in_a_real_function():
    x, y, z = (ti.field(ti.f32, shape=N) for _ in range(3))
    x.fill(3)

    @ti.real_func
    def steps(flag: ti.i32):
        for i in range(2):
            y[i] = x[i]
            x[1] = 7
            if flag:
                z[0] = 1
            x[i] = 5
        x[1] = 9

    @ti.kernel
    def run(flag: ti.i32):
        steps(flag)

    run(1)
    assert y.to_numpy().tolist() == [3, 7, 0, 0, 0]
    assert x.to_numpy().tolist() == [5, 9, 3, 3, 3]
