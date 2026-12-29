# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Fields and ndarrays that a kernel and a real function called by it both access.

The kernel's stores must stay where the function can read them, and what the
function stores must not be mistaken for a certain or an impossible store.
"""

import numpy as np
import pytest

import taichi as ti
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda]


@pytest.mark.parametrize("taken", [0, 1])
@test_utils.test(arch=ARCHS)
def test_function_reads_store_overwritten_later(taken):
    """The branch puts the second store in another block of the control flow."""
    x = ti.field(ti.f32, shape=())
    m = ti.Matrix.field(2, 2, ti.f32, shape=3)
    out = ti.field(ti.f32, shape=6)

    @ti.real_func
    def read_scalar() -> ti.f32:
        return x[None]

    @ti.real_func
    def read_through_call() -> ti.f32:
        return read_scalar() + 1.0

    @ti.real_func
    def read_component(i: ti.i32, a: ti.i32) -> ti.f32:
        return 10.0 * m[i][1, 0] + m[i][a, 1]

    @ti.kernel
    def run(c: ti.i32, i: ti.i32, a: ti.i32):
        x[None] = 1.0
        out[0] = read_scalar()
        if c == 1:
            out[5] += 1.0
        x[None] = 2.0
        out[1] = read_through_call()
        if c == 1:
            out[5] += 1.0
        x[None] = 3.0
        m[i] = ti.Matrix([[1.0, 2.0], [3.0, 4.0]])
        out[2] = read_component(i, a)
        if c == 1:
            out[5] += 1.0
        m[i][1, 0] = 5.0
        m[i][a, 1] = 6.0
        out[3] = read_component(i, a)
        if c == 1:
            out[5] += 1.0
        m[i] = ti.Matrix([[7.0, 8.0], [9.0, 10.0]])
        out[4] = x[None]

    run(taken, 1, 0)
    np.testing.assert_array_equal(out.to_numpy(), [1, 3, 32, 56, 3, 4 * taken])
    np.testing.assert_array_equal(m.to_numpy()[1], [[7, 8], [9, 10]])


@pytest.mark.parametrize("taken", [0, 1])
@test_utils.test(arch=ARCHS)
def test_function_reads_ndarray_store_overwritten_later(taken):
    a = ti.ndarray(ti.f32, shape=4)
    out = ti.field(ti.f32, shape=2)

    @ti.real_func
    def read(a: ti.types.ndarray(dtype=ti.f32, ndim=1), i: ti.i32) -> ti.f32:
        return a[i]

    @ti.kernel
    def run(a: ti.types.ndarray(dtype=ti.f32, ndim=1), c: ti.i32, i: ti.i32):
        a[i] = 1.0
        out[0] = read(a, i)
        if c == 1:
            out[1] = 1.0
        a[i] = 2.0

    run(a, taken, 2)
    np.testing.assert_array_equal(out.to_numpy(), [1, taken])
    np.testing.assert_array_equal(a.to_numpy(), [0, 0, 2, 0])


@pytest.mark.parametrize("stores", [0, 1])
@test_utils.test(arch=ARCHS)
def test_function_may_store_or_not(stores):
    x = ti.field(ti.f32, shape=())
    out = ti.field(ti.f32, shape=3)

    @ti.real_func
    def store(c: ti.i32) -> ti.i32:
        if c == 1:
            x[None] = 7.0
        return 0

    @ti.kernel
    def run(c: ti.i32):
        x[None] = 1.0
        if c < 5:
            out[2] = 1.0
        store(c)
        out[0] = x[None]
        x[None] = 2.0
        store(c)
        if c < 5:
            out[2] += 1.0
        out[1] = x[None]

    run(stores)
    np.testing.assert_array_equal(out.to_numpy(), [7, 7, 2] if stores else [1, 2, 2])


@test_utils.test(arch=ARCHS)
def test_function_updates_neighbouring_cell():
    """Iteration i and the function called by iteration i - 1 both add to cell i."""
    n = 1 << 16
    x = ti.field(ti.f32, shape=n + 1)
    m = ti.Matrix.field(2, 2, ti.f32, shape=n + 1)

    @ti.real_func
    def add(i: ti.i32) -> ti.i32:
        x[i] += 1.0
        m[i][1, 0] += 1.0
        return 0

    @ti.kernel
    def run():
        for i in range(n):
            x[i] += 2.0
            m[i] += ti.Matrix([[1.0, 2.0], [3.0, 4.0]])
            add(i + 1)

    run()
    expected = np.full(n + 1, 3.0)
    expected[0], expected[n] = 2, 1
    np.testing.assert_array_equal(x.to_numpy(), expected)
    expected_m = np.tile([[1.0, 2.0], [3.0, 4.0]], (n + 1, 1, 1))
    expected_m[n] = 0
    expected_m[1:, 1, 0] += 1
    np.testing.assert_array_equal(m.to_numpy(), expected_m)


@test_utils.test(arch=ARCHS)
def test_function_with_emptied_branches_in_two_kernels():
    """Optimizing the function frees the branches that the first kernel still saw."""
    x = ti.field(ti.f32, shape=())
    out = ti.field(ti.f32, shape=4)

    @ti.real_func
    def add(c: ti.i32) -> ti.f32:
        unused = 0.0
        if c > 0:
            unused = x[None] * 2.0
        if c > 1:
            other = ti.Vector([1.0, 2.0])
            other[c % 2] = x[None]
        x[None] += 1.0
        return x[None]

    @ti.kernel
    def first(c: ti.i32):
        x[None] = 10.0
        out[0] = add(c)
        if c > 0:
            x[None] = 20.0
        out[1] = x[None]

    @ti.kernel
    def second(c: ti.i32):
        x[None] = 30.0
        if c > 0:
            out[2] = add(c)
        x[None] = 40.0
        add(c)
        out[3] = x[None]

    first(0)
    second(2)
    np.testing.assert_array_equal(out.to_numpy(), [11, 11, 31, 41])
    first(2)
    second(0)
    np.testing.assert_array_equal(out.to_numpy(), [11, 20, 31, 41])


@test_utils.test(arch=ARCHS)
def test_recursive_functions():
    x = ti.field(ti.i32, shape=())
    y = ti.field(ti.i32, shape=2)
    out = ti.field(ti.i32, shape=4)

    @ti.real_func
    def count(n: ti.i32) -> ti.i32:
        if n == 0:
            return y[1]
        unused = 0
        if n > 2:
            unused = y[0]
        x[None] += 1
        return count(n - 1) + 1

    @ti.kernel
    def run(c: ti.i32):
        x[None] = 5
        y[1] = 100
        out[0] = count(4)
        if c == 1:
            out[3] = 1
        out[1] = x[None]
        x[None] = 7
        y[1] = 200
        out[2] = count(1)

    for _ in range(2):
        run(1)
        np.testing.assert_array_equal(out.to_numpy(), [104, 9, 201, 1])
        assert x[None] == 8


@pytest.mark.parametrize("taken", [0, 1])
@test_utils.test(arch=ARCHS)
def test_arguments_by_reference_and_by_value(taken):
    out = ti.field(ti.f32, shape=8)

    @ti.real_func
    def double(a: ti.ref(ti.f32), c: ti.i32) -> ti.f32:
        old = a
        if c == 1:
            a = old * 2.0
        return old

    @ti.real_func
    def total(m: ti.types.matrix(2, 2, ti.f32)) -> ti.f32:
        return m[0, 0] + 10.0 * m[0, 1] + 100.0 * m[1, 0] + 1000.0 * m[1, 1]

    @ti.kernel
    def run(c: ti.i32, i: ti.i32):
        a = 3.0
        out[0] = double(a, c)
        if c < 5:
            out[7] = 1.0
        out[1] = a
        a = 4.0
        out[2] = double(a, c)
        if c < 5:
            out[7] += 1.0
        a = 9.0

        m = ti.Matrix([[1.0, 2.0], [3.0, 4.0]])
        out[3] = double(m[1, 0], c)
        out[4] = double(m[i, 1], c)
        if c < 5:
            out[7] += 1.0
        out[5] = total(m)
        m = ti.Matrix([[5.0, 6.0], [7.0, 8.0]])
        out[6] = total(m) + a

    run(taken, 1)
    factor = 1 + taken
    expected = [3, 3 * factor, 4, 3, 4, 21 + 300 * factor + 4000 * factor, 8765 + 9, 3]
    np.testing.assert_array_equal(out.to_numpy(), expected)


@test_utils.test(arch=ARCHS, require=ti.extension.quant)
def test_bit_struct_with_a_member_that_is_not_unique():
    """Members of one bit struct, of which one is read at a fixed index by all iterations."""
    n = 16
    qi8 = ti.types.quant.int(8, True)
    fields = [ti.field(qi8) for _ in range(4)]
    bitpack = ti.BitpackedFields(max_num_bits=32)
    bitpack.place(*fields)
    ti.root.dense(ti.i, n).place(bitpack)
    a, b, shared, d = fields
    seen = ti.field(ti.i32, shape=n)

    @ti.kernel
    def run():
        for i in range(n):
            a[i] = i
            b[i] = i + 1
            d[i] = i + 2
            seen[i] = shared[3]

    shared[3] = 42
    run()
    for i in range(n):
        assert (a[i], b[i], d[i], seen[i]) == (i, i + 1, i + 2, 42)
    assert shared[3] == 42
