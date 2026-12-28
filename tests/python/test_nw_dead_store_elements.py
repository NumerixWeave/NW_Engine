# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""A store of a whole local matrix is kept if only entries are read after it.

The entries are read before an `if` and again after the store. The compiler
then forms their addresses once, before the `if`, and the part of the kernel
with the store sees accesses through addresses from another part.
"""

import numpy as np
import pytest

import taichi as ti
from tests import test_utils

N = 6
SCALARIZE = pytest.mark.parametrize("scalarize", [True, False])
ARCHS = [ti.cpu, ti.cuda]


def _setup(scalarize):
    ti.lang.impl.current_cfg().real_matrix_scalarize = scalarize
    values = np.arange(1, 3 * N + 1, dtype=np.float32).reshape(N, 3)
    x = ti.Vector.field(3, ti.f32, shape=N)
    x.from_numpy(values)
    column = ti.field(ti.i32, shape=N)
    column.from_numpy(np.arange(N, dtype=np.int32) % 3)
    return x, column, values


def _products(s):
    return np.stack([s[:, 0] * s[:, 1], s[:, 1] * s[:, 2], s[:, 2] * s[:, 0]], axis=1)


@SCALARIZE
@test_utils.test(arch=ARCHS)
def test_store_after_an_if(scalarize):
    x, column, values = _setup(scalarize)
    picked = ti.field(ti.f32, shape=N)
    scale = ti.field(ti.f32, shape=N)
    out = ti.Vector.field(3, ti.f32, shape=N)

    @ti.kernel
    def run():
        for i in x:
            s = x[i] * 1.0
            picked[i] = s[column[i]]
            total = s[0] + s[1] + s[2]
            c = 0.0
            if total > 20.0:
                c = total
            scale[i] = c
            s = s - ti.Vector([1.0, 2.0, 3.0]) * c
            out[i] = ti.Vector([s[0] * s[1], s[1] * s[2], s[2] * s[0]])

    run()
    total = values.sum(axis=1)
    c = np.where(total > 20, total, 0)
    np.testing.assert_allclose(scale.to_numpy(), c)
    np.testing.assert_allclose(picked.to_numpy(), values[np.arange(N), np.arange(N) % 3])
    np.testing.assert_allclose(out.to_numpy(), _products(values - np.outer(c, [1, 2, 3])), rtol=1e-6)


@SCALARIZE
@test_utils.test(arch=ARCHS)
def test_stores_inside_and_after_branches(scalarize):
    x, column, values = _setup(scalarize)
    out = ti.Vector.field(3, ti.f32, shape=(3, N))

    @ti.kernel
    def run():
        for i in x:
            s = x[i] * 1.0
            first = s[0] + s[1] * 2 + s[2] * 4 + s[column[i]]
            if first > 30.0:
                s = s * 2.0
                out[0, i] = ti.Vector([s[0], s[1], s[2]])
            else:
                s = s + 1.0
                out[0, i] = ti.Vector([s[2], s[1], s[0]])
            out[1, i] = ti.Vector([s[1], s[2], s[0]])
            s = s * s
            out[2, i] = ti.Vector([s[0], s[1], s[2]])

    run()
    first = values @ np.array([1, 2, 4]) + values[np.arange(N), np.arange(N) % 3]
    large = (first > 30)[:, None]
    s = np.where(large, values * 2, values + 1)
    np.testing.assert_allclose(out.to_numpy()[0], np.where(large, s, s[:, ::-1]))
    np.testing.assert_allclose(out.to_numpy()[1], s[:, [1, 2, 0]])
    np.testing.assert_allclose(out.to_numpy()[2], s * s)


@SCALARIZE
@test_utils.test(arch=ARCHS)
def test_stores_in_a_loop(scalarize):
    x, column, values = _setup(scalarize)
    out = ti.Vector.field(3, ti.f32, shape=N)

    @ti.kernel
    def run():
        for i in x:
            s = x[i] * 1.0
            total = s[0] + s[1] + s[2] + s[column[i]]
            for k in range(3):
                if total > 25.0:
                    total = total - 1.0
                s = s + ti.Vector([1.0, 2.0, 3.0]) * total
                total = s[0] - s[1] + s[2]
            out[i] = ti.Vector([s[0], s[1], s[2] + total])

    run()
    s = values.copy()
    total = s.sum(axis=1) + s[np.arange(N), np.arange(N) % 3]
    for _ in range(3):
        total = np.where(total > 25, total - 1, total)
        s = s + np.outer(total, [1, 2, 3])
        total = s[:, 0] - s[:, 1] + s[:, 2]
    s[:, 2] += total
    np.testing.assert_allclose(out.to_numpy(), s, rtol=1e-6)


@SCALARIZE
@test_utils.test(arch=ARCHS)
def test_entry_written_before_the_whole_is_read(scalarize):
    x, column, values = _setup(scalarize)
    out = ti.Vector.field(3, ti.f32, shape=(2, N))

    @ti.kernel
    def run():
        for i in x:
            s = x[i] * 1.0
            total = s[0] + s[1] + s[2] + s[column[i]]
            if total > 25.0:
                total = 25.0
            s[0] = total
            s[1] += total
            out[0, i] = s
            s = s * 3.0
            s[2] = total
            out[1, i] = s * 1.0

    run()
    total = np.minimum(values.sum(axis=1) + values[np.arange(N), np.arange(N) % 3], 25)
    s = np.stack([total, values[:, 1] + total, values[:, 2]], axis=1)
    np.testing.assert_allclose(out.to_numpy()[0], s)
    s = s * 3
    s[:, 2] = total
    np.testing.assert_allclose(out.to_numpy()[1], s)


@pytest.mark.parametrize("dtype", ["f32", "f64"])
@test_utils.test(arch=ARCHS, require=ti.extension.data64)
def test_constant_indices_only(dtype):
    dt = getattr(ti, dtype)
    values = np.arange(1, 3 * N + 1, dtype=np.float64).reshape(N, 3)
    x = ti.Vector.field(3, dt, shape=N)
    x.from_numpy(values.astype(dtype.replace("f", "float")))
    out = ti.field(dt, shape=N)
    three = ti.Vector([1.0, 2.0, 3.0], dt=dt)

    @ti.kernel
    def run():
        for i in x:
            s = x[i] * 1.0
            total = s[0] + s[1] + s[2]
            c = ti.cast(0.0, dt)
            if total > 20.0:
                c = total
            s = s - three * c
            out[i] = s[0] * s[1] + s[2]

    run()
    total = values.sum(axis=1)
    s = values - np.outer(np.where(total > 20, total, 0), [1, 2, 3])
    np.testing.assert_allclose(out.to_numpy(), s[:, 0] * s[:, 1] + s[:, 2], rtol=1e-6)


@test_utils.test(arch=ARCHS)
def test_whole_store_between_entries_of_an_earlier_address():
    """An entry written before the whole store is not read any more, or is read in between."""
    x, column, values = _setup(True)
    out = ti.Vector.field(3, ti.f32, shape=(2, N))

    @ti.kernel
    def run(read_between: ti.template()):
        for i in x:
            s = x[i] * 1.0
            total = s[0] + s[1] + s[2] + s[column[i]]
            if total > 25.0:
                total = 25.0
            s[1] = total
            s[2] += 1.0
            between = 0.0
            if ti.static(read_between):
                between = s[1] + s[column[i]]
            s = x[i] * 2.0
            row = ti.static(int(read_between))
            out[row, i] = ti.Vector([s[0] + between, s[1], s[2]])

    run(False)
    run(True)
    rows = np.arange(N)
    total = np.minimum(values.sum(axis=1) + values[rows, rows % 3], 25)
    s = np.stack([values[:, 0], total, values[:, 2] + 1], axis=1)
    expected = values * 2
    np.testing.assert_allclose(out.to_numpy()[0], expected)
    expected[:, 0] += total + s[rows, rows % 3]
    np.testing.assert_allclose(out.to_numpy()[1], expected)


@pytest.mark.parametrize("read_before", [True, False])
@pytest.mark.parametrize("layout", ["SOA", "AOS"])
@test_utils.test(arch=ARCHS)
def test_field_entry_with_a_runtime_index_before_the_first_entry(layout, read_before):
    """The address of x[i][k] is formed from the place of x[i][0], which is not a tensor."""
    x = ti.Vector.field(3, ti.f32, shape=3, layout=getattr(ti.Layout, layout))
    k = ti.field(ti.i32, shape=3)
    count = ti.field(ti.i32, shape=3)
    k.from_numpy(np.array([2, 1, 0], np.int32))
    x.fill(9)

    @ti.kernel
    def run():
        for i in range(3):
            if ti.static(read_before):
                if x[i][k[i]] > 0:
                    count[i] = 1
            x[i][k[i]] = 1.0
            x[i][0] = 2.0

    run()
    np.testing.assert_array_equal(x.to_numpy(), [[2, 9, 1], [2, 1, 9], [2, 9, 9]])
    assert count.to_numpy().tolist() == [int(read_before)] * 3
