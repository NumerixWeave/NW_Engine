# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Kernels that access a whole matrix and its components through different pointers.

A whole matrix, a component with a constant index, a component with a run-time
index and a member scalar field are different kinds of pointers into the same
memory. The optimisation passes must neither treat two of them as one pointer
(the address of a matrix is also the address of its first component) nor treat
them as unrelated memory. A NumPy model runs the same accesses in order and
gives the expected values. All values are small integers, so f32 is exact.

Before the pointers were told apart, some of these kernels ended the process.
Run the file with one process per test (pytest-xdist) to compare such a build.
"""

import itertools
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi as ti
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda]

READS = ("whole", "const", "runtime", "member")
STORES = ("whole", "init", "const", "runtime", "member")
WRITES = STORES + ("rmw", "add_whole", "add_const", "add_runtime", "add_member")

DTYPES = (ti.f32, ti.f64)


def _is_member(kind):
    return "member" in kind


class Accesses:
    """The accesses above to a field or ndarray of matrices, and their NumPy model."""

    def __init__(self, storage, shape, dtype, cells):
        self.storage, self.shape, self.dtype, self.cells = storage, shape, dtype, cells
        self.components = list(np.ndindex(*shape))
        self.reads = [k for k in READS if storage != "ndarray" or not _is_member(k)]
        self.stores = [k for k in STORES if storage != "ndarray" or not _is_member(k)]
        self.writes = [k for k in WRITES if storage != "ndarray" or not _is_member(k)]

        if storage == "ndarray":
            self.x = ti.ndarray(self.matrix_type(), shape=cells)
        else:
            self.x = self.field(cells, ti.Layout.AOS if storage == "aos" else ti.Layout.SOA)
        self.v = self.field(cells, ti.Layout.AOS)
        self.x_model = np.arange(cells * len(self.components), dtype=np.float64).reshape(cells, *shape) + 1
        self.v_model = self.x_model % 7 + 2
        np_type = np.float32 if dtype == ti.f32 else np.float64
        self.x.from_numpy(self.x_model.astype(np_type))
        self.v.from_numpy(self.v_model.astype(np_type))
        self._define_functions()

    def matrix_type(self):
        if len(self.shape) == 1:
            return ti.types.vector(self.shape[0], self.dtype)
        return ti.types.matrix(*self.shape, self.dtype)

    def field(self, cells, layout):
        if len(self.shape) == 1:
            return ti.Vector.field(self.shape[0], self.dtype, shape=cells, layout=layout)
        return ti.Matrix.field(*self.shape, self.dtype, shape=cells, layout=layout)

    def argument_type(self):
        """The annotation under which a kernel takes self.x."""
        return ti.types.ndarray(dtype=self.matrix_type(), ndim=1) if self.storage == "ndarray" else ti.template()

    def _define_functions(self):
        shape, dtype, components, v = self.shape, self.dtype, self.components, self.v
        vector = len(shape) == 1
        rows, cols = (shape[0], 1) if vector else shape
        # Two-dimensional indices for both; a vector ignores the second.
        padded = [(c + (0,))[:2] for c in components]
        first, last = padded[0], padded[-1]
        members, first_member, last_member = None, None, None
        if self.storage != "ndarray":
            members = [self.x.get_scalar_field(*c) for c in components]
            first_member, last_member = members[0], members[-1]

        @ti.func
        def get(x: ti.template(), c, i: ti.template(), j: ti.template()):
            value = ti.cast(0, dtype)
            if ti.static(vector):
                value = x[c][i]
            else:
                value = x[c][i, j]
            return value

        @ti.func
        def put(x: ti.template(), c, i: ti.template(), j: ti.template(), value):
            if ti.static(vector):
                x[c][i] = value
            else:
                x[c][i, j] = value

        @ti.func
        def add(x: ti.template(), c, i: ti.template(), j: ti.template(), value):
            if ti.static(vector):
                x[c][i] += value
            else:
                x[c][i, j] += value

        @ti.func
        def read(kind: ti.template(), x: ti.template(), c, a, b):
            """All components, or for "runtime" component (a, b) alone, as a flat vector."""
            r = ti.Vector.zero(dtype, len(components))
            if ti.static(kind == "whole"):
                m = x[c]
                for k in ti.static(range(len(components))):
                    if ti.static(vector):
                        r[k] = m[padded[k][0]]
                    else:
                        r[k] = m[padded[k][0], padded[k][1]]
            elif ti.static(kind == "const"):
                for k in ti.static(range(len(components))):
                    r[k] = get(x, c, padded[k][0], padded[k][1])
            elif ti.static(kind == "runtime"):
                r[0] = get(x, c, a, b)
            elif ti.static(kind == "member"):
                for k in ti.static(range(len(components))):
                    r[k] = members[k][c]
            return r

        @ti.func
        def write(kind: ti.template(), s: ti.template(), x: ti.template(), c, a, b):
            if ti.static(kind == "whole"):
                x[c] = v[c] * s
            elif ti.static(kind == "init"):
                if ti.static(vector):
                    x[c] = ti.Vector([10.0 * s + i for i in range(rows)], dtype)
                else:
                    x[c] = ti.Matrix([[10.0 * s + i * cols + j for j in range(cols)] for i in range(rows)], dtype)
            elif ti.static(kind == "rmw"):
                x[c] = x[c] + v[c] * s
            elif ti.static(kind == "const"):
                put(x, c, first[0], first[1], 100.0 * s)
                put(x, c, last[0], last[1], 100.0 * s + 1)
            elif ti.static(kind == "runtime"):
                put(x, c, a, b, 1000.0 * s)
            elif ti.static(kind == "member"):
                first_member[c] = 200.0 * s
                last_member[c] = 200.0 * s + 1
            elif ti.static(kind == "add_whole"):
                x[c] += v[c] * s
            elif ti.static(kind == "add_const"):
                add(x, c, first[0], first[1], 3.0 * s)
                add(x, c, last[0], last[1], 4.0 * s)
            elif ti.static(kind == "add_runtime"):
                add(x, c, a, b, 5.0 * s)
            elif ti.static(kind == "add_member"):
                first_member[c] += 6.0 * s
                last_member[c] += 7.0 * s

        self.read, self.write = read, write

    def read_model(self, kind, c, index):
        r = np.zeros(len(self.components))
        if kind == "runtime":
            r[0] = self.x_model[c][index]
        else:
            r[:] = self.x_model[c].ravel()
        return r

    def write_model(self, kind, s, c, index):
        m, v = self.x_model[c], self.v_model[c]
        first, last = self.components[0], self.components[-1]
        if kind == "whole":
            m[...] = v * s
        elif kind == "init":
            m[...] = 10 * s + np.arange(m.size).reshape(m.shape)
        elif kind in ("rmw", "add_whole"):
            m[...] += v * s
        elif kind == "const":
            m[first], m[last] = 100 * s, 100 * s + 1
        elif kind == "runtime":
            m[index] = 1000 * s
        elif kind == "member":
            m[first], m[last] = 200 * s, 200 * s + 1
        elif kind == "add_const":
            m[first] += 3 * s
            m[last] += 4 * s
        elif kind == "add_runtime":
            m[index] += 5 * s
        elif kind == "add_member":
            m[first] += 6 * s
            m[last] += 7 * s
        else:
            raise ValueError(kind)


def _run_time_indices(shape):
    """The first component, which shares the address of the matrix, the last one, and one never named."""
    if len(shape) == 1:
        return [(0,), (shape[0] - 1,), (1,)]
    return [(0, 0), (shape[0] - 1, shape[1] - 1), (0, 1)]


def _pad(index):
    return (tuple(index) + (0,))[:2]


def _compare(labels, got, expected, acc):
    wrong = [
        f"{label}: got {g.tolist()}, expected {e.tolist()}"
        for label, g, e in zip(labels, got, expected)
        if not np.array_equal(g, e)
    ]
    assert not wrong, "\n".join(wrong)
    np.testing.assert_array_equal(acc.x.to_numpy(), acc.x_model)


# Pairs rather than a full product, to bound the number of kernels.
_configurations = [
    pytest.param("aos", (2, 3), ti.f32, id="aos-2x3-f32"),
    pytest.param("aos", (3,), ti.f64, id="aos-3-f64"),
    pytest.param("soa", (2, 3), ti.f64, id="soa-2x3-f64"),
    pytest.param("ndarray", (2, 3), ti.f32, id="ndarray-2x3-f32"),
    pytest.param("ndarray", (3,), ti.f64, id="ndarray-3-f64"),
]
_storages = [("aos", ti.f32), ("soa", ti.f64), ("ndarray", ti.f32)]


@pytest.mark.parametrize("read_kind", READS)
@pytest.mark.parametrize("storage,shape,dtype", _configurations)
@test_utils.test(arch=ARCHS)
def test_read_write_read(storage, shape, dtype, read_kind):
    """The second read must see the write in between, whichever pointers the three use."""
    if storage == "ndarray" and _is_member(read_kind):
        pytest.skip("ndarrays have no member fields")
    cases = [(w, r) for w in WRITES for r in READS]
    acc = Accesses(storage, shape, dtype, len(cases))
    cases = [(w, r) for w, r in cases if w in acc.writes and r in acc.reads]
    out = ti.field(dtype, shape=(len(cases), 3, len(acc.components)))
    read, write = acc.read, acc.write

    @ti.kernel
    def run(x: acc.argument_type(), base: ti.i32, a: ti.i32, b: ti.i32):
        for n in ti.static(range(len(cases))):
            c = base + n
            r0 = read(read_kind, x, c, a, b)
            write(cases[n][0], 1, x, c, a, b)
            r1 = read(read_kind, x, c, a, b)
            r2 = read(cases[n][1], x, c, a, b)
            for k in ti.static(range(len(acc.components))):
                out[n, 0, k] = r0[k]
                out[n, 1, k] = r1[k]
                out[n, 2, k] = r2[k]

    for index in _run_time_indices(shape):
        run(acc.x, 0, *_pad(index))
        expected = np.zeros(out.shape)
        for n, (write_kind, other_read) in enumerate(cases):
            expected[n, 0] = acc.read_model(read_kind, n, index)
            acc.write_model(write_kind, 1, n, index)
            expected[n, 1] = acc.read_model(read_kind, n, index)
            expected[n, 2] = acc.read_model(other_read, n, index)
        labels = [f"{read_kind}, {w}, {read_kind}, {r} at {index}" for w, r in cases]
        _compare(labels, out.to_numpy(), expected, acc)


@pytest.mark.parametrize("in_branch", [False, True])
@pytest.mark.parametrize("read_kind", READS)
@pytest.mark.parametrize("storage,shape,dtype", _configurations)
@test_utils.test(arch=ARCHS)
def test_write_write_read(storage, shape, dtype, read_kind, in_branch):
    """The read must see both writes: neither may be dropped, and only the last value may be forwarded."""
    if storage == "ndarray" and _is_member(read_kind):
        pytest.skip("ndarrays have no member fields")
    if in_branch and len(shape) == 1:
        pytest.skip("branches are covered with matrices")
    cases = [(w1, w2) for w1 in STORES for w2 in WRITES]
    acc = Accesses(storage, shape, dtype, len(cases))
    cases = [(w1, w2) for w1, w2 in cases if w1 in acc.stores and w2 in acc.writes]
    out = ti.field(dtype, shape=(len(cases), len(acc.components)))
    read, write = acc.read, acc.write

    @ti.kernel
    def run(x: acc.argument_type(), base: ti.i32, a: ti.i32, b: ti.i32, taken: ti.i32):
        for n in ti.static(range(len(cases))):
            c = base + n
            write(cases[n][0], 1, x, c, a, b)
            if ti.static(in_branch):
                if taken == 1:
                    write(cases[n][1], 2, x, c, a, b)
            else:
                write(cases[n][1], 2, x, c, a, b)
            r = read(read_kind, x, c, a, b)
            for k in ti.static(range(len(acc.components))):
                out[n, k] = r[k]

    for index, taken in itertools.product(_run_time_indices(shape), (0, 1) if in_branch else (1,)):
        run(acc.x, 0, *_pad(index), taken)
        expected = np.zeros(out.shape)
        for n, (w1, w2) in enumerate(cases):
            acc.write_model(w1, 1, n, index)
            if taken:
                acc.write_model(w2, 2, n, index)
            expected[n] = acc.read_model(read_kind, n, index)
        labels = [f"{w1}, {w2}, {read_kind} at {index}, taken={taken}" for w1, w2 in cases]
        _compare(labels, out.to_numpy(), expected, acc)


@pytest.mark.parametrize("read_kind", READS)
@pytest.mark.parametrize("storage,shape,dtype", _configurations)
@test_utils.test(arch=ARCHS)
def test_read_and_write_in_inner_loop(storage, shape, dtype, read_kind):
    """A value kept in a local variable over the inner loop must not miss a write through another pointer."""
    if storage == "ndarray" and _is_member(read_kind):
        pytest.skip("ndarrays have no member fields")
    cells, steps = 5, 3
    acc = Accesses(storage, shape, dtype, cells)
    kinds = acc.writes
    out = ti.field(dtype, shape=(len(kinds), cells, len(acc.components)))
    read, write = acc.read, acc.write

    @ti.kernel
    def run(x: acc.argument_type(), a: ti.i32, b: ti.i32):
        for w in ti.static(range(len(kinds))):
            for i in range(cells):
                # Reading before the loop places the pointers outside it.
                total = read(read_kind, x, i, a, b)
                for step in range(steps):
                    total += read(read_kind, x, i, a, b)
                    write(kinds[w], 1, x, i, a, b)
                    if (i + step) % 2 == 0:
                        write(kinds[w], 2, x, i, a, b)
                total += read(read_kind, x, i, a, b)
                for k in ti.static(range(len(acc.components))):
                    out[w, i, k] = total[k]

    for index in _run_time_indices(shape):
        run(acc.x, *_pad(index))
        expected = np.zeros(out.shape)
        for w, kind in enumerate(kinds):
            for i in range(cells):
                total = acc.read_model(read_kind, i, index)
                for step in range(steps):
                    total += acc.read_model(read_kind, i, index)
                    acc.write_model(kind, 1, i, index)
                    if (i + step) % 2 == 0:
                        acc.write_model(kind, 2, i, index)
                expected[w, i] = total + acc.read_model(read_kind, i, index)
        labels = [f"{read_kind}, {kind} at {index}" for kind in kinds]
        _compare(labels, out.to_numpy(), expected, acc)


def _run_writes_in_own_tasks(storage, shape, dtype):
    """Reads of every kind around one kind of write per task, so that no other write of the task hides it."""
    cells = 4
    acc = Accesses(storage, shape, dtype, cells)
    reads, writes = acc.reads, acc.writes
    out = ti.field(dtype, shape=(len(writes), len(reads), cells, 2, len(acc.components)))
    read, write = acc.read, acc.write

    @ti.kernel
    def run(x: acc.argument_type(), a: ti.i32, b: ti.i32):
        for w in ti.static(range(len(writes))):
            for r in ti.static(range(len(reads))):
                for i in range(cells):
                    before = read(reads[r], x, i, a, b)
                    write(writes[w], r + 1, x, i, a, b)
                    after = read(reads[r], x, i, a, b)
                    for k in ti.static(range(len(acc.components))):
                        out[w, r, i, 0, k] = before[k]
                        out[w, r, i, 1, k] = after[k]

    index = _run_time_indices(shape)[1]
    run(acc.x, *_pad(index))
    expected = np.zeros(out.shape)
    for w, r, i in np.ndindex(len(writes), len(reads), cells):
        # The model runs the tasks in order: all cells of one (w, r) before the next.
        expected[w, r, i, 0] = acc.read_model(reads[r], i, index)
        acc.write_model(writes[w], r + 1, i, index)
        expected[w, r, i, 1] = acc.read_model(reads[r], i, index)
    labels = [f"{r}, {w}, {r} at {index}" for w in writes for r in reads]
    got = out.to_numpy()
    _compare(labels, got.reshape(len(labels), -1), expected.reshape(len(labels), -1), acc)


@pytest.mark.parametrize("storage,shape,dtype", _configurations)
@test_utils.test(arch=ARCHS)
def test_write_in_its_own_task(storage, shape, dtype):
    """A place that a task writes only through another pointer must not count as read-only."""
    _run_writes_in_own_tasks(storage, shape, dtype)


@pytest.mark.parametrize("storage,dtype", _storages)
@test_utils.test(arch=[ti.cpu, ti.cuda], real_matrix_scalarize=False)
def test_write_in_its_own_task_without_scalarization(storage, dtype):
    """The code generator itself resolves the components of a whole matrix, stored at the alignment of one."""
    _run_writes_in_own_tasks(storage, (2, 3), dtype)


@test_utils.test(arch=ARCHS)
def test_reductions_of_matrix_and_component():
    """Whole and component updates of one accumulator, which thread-local reductions must not mix up."""
    n = 1000
    both = ti.Matrix.field(2, 2, ti.f32, shape=())
    run_time = ti.Matrix.field(2, 2, ti.f32, shape=())
    component = ti.Matrix.field(2, 2, ti.f32, shape=())
    cells = ti.Matrix.field(2, 2, ti.f32, shape=4)
    local = ti.Matrix.field(2, 2, ti.f32, shape=())

    @ti.kernel
    def run():
        unit = ti.Matrix([[1.0, 2.0], [3.0, 4.0]])
        for i in range(n):
            both[None] += unit
            both[None][0, 0] += 1.0
        for i in range(n):
            run_time[None] += unit
            run_time[None][i % 2, 1] += 1.0
        for i in range(n):
            component[None][1, 0] += 1.0
        for i in range(n):
            cells[i % 4][0, 0] += 1.0
        m = ti.Matrix([[0.0, 0.0], [0.0, 0.0]])
        for i in range(n):
            m += unit
            m[0, 1] += 1.0
            m[i % 2, 0] += 1.0
        local[None] = m

    run()
    total = n * np.array([[1, 2], [3, 4]])
    np.testing.assert_array_equal(both.to_numpy(), total + [[n, 0], [0, 0]])
    np.testing.assert_array_equal(run_time.to_numpy(), total + [[0, n // 2], [0, n // 2]])
    np.testing.assert_array_equal(component.to_numpy(), [[0, 0], [n, 0]])
    np.testing.assert_array_equal(cells.to_numpy(), [[[n // 4, 0], [0, 0]]] * 4)
    np.testing.assert_array_equal(local.to_numpy(), total + [[n // 2, n], [n // 2, 0]])


@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_component_atomics_activate_sparse_cells():
    n = 32
    fields = [ti.Matrix.field(2, 2, ti.f32) for _ in range(4)]
    for x in fields:
        ti.root.pointer(ti.i, n // 4).dense(ti.i, 4).place(x)
    const_own, const_shared, run_time_own, run_time_shared = fields

    @ti.kernel
    def run(a: ti.i32, b: ti.i32):
        for i in range(n // 2):
            const_own[i][1, 0] += i + 1.0
        for i in range(n):
            const_shared[i // 2][1, 0] += 1.0
        for i in range(n // 2):
            run_time_own[i][a, b] += i + 1.0
        for i in range(n):
            run_time_shared[i // 2][a, b] += 1.0

    run(1, 0)
    own, shared = np.zeros((n, 2, 2)), np.zeros((n, 2, 2))
    own[: n // 2, 1, 0] = np.arange(n // 2) + 1
    shared[: n // 2, 1, 0] = 2
    for x, expected in zip(fields, (own, shared, own, shared)):
        np.testing.assert_array_equal(x.to_numpy(), expected)


@pytest.mark.parametrize("storage", ["aos", "soa"])
@test_utils.test(arch=ARCHS)
def test_whole_and_component_updates_by_neighbouring_iterations(storage):
    """Two iterations update one component of a cell, so both updates must stay atomic."""
    n = 1 << 16
    acc = Accesses(storage, (2, 2), ti.f32, n + 1)
    x, member = acc.x, acc.x.get_scalar_field(1, 1)
    start = acc.x_model % 8
    x.from_numpy(start.astype(np.float32))

    @ti.kernel
    def run(a: ti.i32, b: ti.i32):
        for i in range(n):
            x[i + 1] += ti.Matrix([[1.0, 2.0], [3.0, 4.0]])
            x[i][0, 0] += 1.0
            member[i] += 2.0
        for i in range(n):
            x[i + 1][a, b] += 1.0
            x[i][0, 1] += 1.0

    run(0, 1)
    expected = start.copy()
    expected[1:] += [[1, 2], [3, 4]]
    expected[:-1] += [[1, 0], [0, 2]]
    expected[1:, 0, 1] += 1
    expected[:-1, 0, 1] += 1
    np.testing.assert_array_equal(x.to_numpy(), expected)


@pytest.mark.parametrize("layout", [ti.Layout.AOS, ti.Layout.SOA])
@test_utils.test(arch=ARCHS)
def test_gradient_with_run_time_index_in_inner_loop(layout):
    """The adjoint pass adds to one component through a constant and a run-time index in the same loop."""
    cells = 3
    x = ti.Matrix.field(2, 2, ti.f64, shape=cells, layout=layout, needs_grad=True)
    loss = ti.field(ti.f64, shape=(), needs_grad=True)
    values = np.arange(4.0 * cells).reshape(cells, 2, 2) + 1
    x.from_numpy(values)

    @ti.kernel
    def run():
        for q in range(cells):
            for a in range(2):
                loss[None] += x[q][a, 0] * x[q][1, 0]

    # loss = sum over q of (x00 + x10) x10
    run()
    assert loss[None] == ((values[:, 0, 0] + values[:, 1, 0]) * values[:, 1, 0]).sum()
    loss.grad[None] = 1.0
    run.grad()
    expected = np.zeros_like(values)
    expected[:, 0, 0] = values[:, 1, 0]
    expected[:, 1, 0] = values[:, 0, 0] + 2 * values[:, 1, 0]
    np.testing.assert_array_equal(x.grad.to_numpy(), expected)


@pytest.mark.parametrize("layout", [ti.Layout.AOS, ti.Layout.SOA])
@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=ARCHS)
def test_index_known_after_simplification(dtype, layout):
    """An index held in a variable becomes a constant only after the pointer to its component is built."""
    x = ti.Matrix.field(3, 3, dtype, shape=1, layout=layout)
    out = ti.field(dtype, shape=(9, 3))
    values = np.arange(9).reshape(3, 3) + 1
    x.from_numpy(values[None].astype(np.float32 if dtype == ti.f32 else np.float64))

    @ti.kernel
    def run():
        for k in ti.static(range(9)):
            a = k // 3
            b = k % 3
            m = x[0]
            s = x[0][a, b]
            x[0] = ti.Matrix([[10.0 * k + 3 * i + j for j in range(3)] for i in range(3)], dtype)
            t = x[0][a, b]
            out[k, 0] = s
            out[k, 1] = t
            out[k, 2] = m[2, 2]

    run()
    expected = np.zeros((9, 3))
    for k in range(9):
        previous = values if k == 0 else 10 * (k - 1) + np.arange(9).reshape(3, 3)
        expected[k] = previous[k // 3, k % 3], 10 * k + k, previous[2, 2]
    np.testing.assert_array_equal(out.to_numpy(), expected)


@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=ARCHS)
def test_local_matrix_used_by_two_tasks(dtype):
    """A local matrix that a later task reads lives in a global temporary, whole and by component."""
    seen = ti.field(dtype, shape=4)
    out = ti.field(dtype, shape=(3, 4))
    whole = ti.Matrix.field(2, 2, dtype, shape=2)

    @ti.kernel
    def run(a: ti.i32, b: ti.i32, scale: ti.i32):
        m = ti.Matrix([[1.0 * scale, 2.0 * scale], [3.0 * scale, 4.0 * scale]], dtype)
        for i in range(4):
            seen[i] = m[0, 1] + m[1, 1] + i
        r0 = m[a, b]
        m[1, 1] = 50.0
        r1 = m[a, b]
        m[a, b] = 70.0
        r2 = m[1, 1]
        copy = m
        m[0, 0] = 90.0
        r3 = m[a, b]
        whole[0] = copy
        whole[1] = m
        out[0, 0] = r0
        out[0, 1] = r1
        out[0, 2] = r2
        out[0, 3] = r3

    for a, b in np.ndindex(2, 2):
        run(a, b, 1)
        m = np.array([[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_array_equal(seen.to_numpy(), 6.0 + np.arange(4))
        expected = [m[a, b]]
        m[1, 1] = 50
        expected.append(m[a, b])
        m[a, b] = 70
        expected.append(m[1, 1])
        copy = m.copy()
        m[0, 0] = 90
        expected.append(m[a, b])
        np.testing.assert_array_equal(out.to_numpy()[0], expected)
        np.testing.assert_array_equal(whole.to_numpy(), [copy, m])


@pytest.mark.parametrize("storage,dtype", _storages)
@test_utils.test(arch=ARCHS)
def test_elements_that_may_be_equal(storage, dtype):
    """x[i] and x[j] may be the same element, so a write through one can change a component of the other."""
    acc = Accesses(storage, (2, 3), dtype, 2)
    out = ti.field(dtype, shape=5)

    @ti.kernel
    def run(x: acc.argument_type(), i: ti.i32, j: ti.i32, a: ti.i32, b: ti.i32):
        x[i][0, 0] = 1.0
        x[j][0, 0] = 2.0
        r0 = x[i][0, 0]
        m = x[i]
        x[j][1, 2] = 30.0
        n = x[i]
        x[i][a, b] = 4.0
        x[j][a, b] = 5.0
        r3 = x[i][a, b]
        x[i][0, 1] = 6.0
        k = x[j]
        x[i][0, 1] = 7.0
        out[0] = r0
        out[1] = m[1, 2]
        out[2] = n[1, 2]
        out[3] = r3
        out[4] = k[0, 1]

    for i, j in np.ndindex(2, 2):
        a, b = 1, 1
        x = acc.x_model
        run(acc.x, i, j, a, b)
        x[i][0, 0] = 1
        x[j][0, 0] = 2
        expected = [x[i][0, 0], x[i][1, 2]]
        x[j][1, 2] = 30
        expected.append(x[i][1, 2])
        x[i][a, b] = 4
        x[j][a, b] = 5
        expected.append(x[i][a, b])
        x[i][0, 1] = 6
        expected.append(x[j][0, 1])
        x[i][0, 1] = 7
        np.testing.assert_array_equal(out.to_numpy(), expected)
        np.testing.assert_array_equal(acc.x.to_numpy(), x)


@pytest.mark.parametrize("whole_first", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=ARCHS)
def test_reverse_mode(dtype, whole_first):
    x = ti.Matrix.field(2, 2, dtype, shape=1, needs_grad=True)
    loss = ti.field(dtype, shape=(), needs_grad=True)
    x[0] = [[2.0, 3.0], [5.0, 7.0]]

    @ti.kernel
    def run():
        for q, a in ti.ndrange(1, 2):
            if ti.static(whole_first):
                m = x[q]
                loss[None] += x[q][a, 0] * m[0, 0]
            else:
                s = x[q][a, 0]
                m = x[q]
                loss[None] += s * m[0, 0]

    # loss = (x00 + x10) x00
    run()
    assert loss[None] == 14.0
    loss.grad[None] = 1.0
    run.grad()
    np.testing.assert_array_equal(x.grad.to_numpy()[0], [[9.0, 0.0], [2.0, 0.0]])


_SCRIPT = textwrap.dedent(
    """
    import sys
    import taichi as ti

    ti.init(arch=getattr(ti, sys.argv[1]), enable_fallback=False, offline_cache=False)
    x = ti.Matrix.field(2, 2, ti.f32, shape=1)
    out = ti.field(ti.f32, shape=2)
    x[0] = [[2, 3], [5, 7]]

    @ti.kernel
    def run():
        for q, a in ti.ndrange(1, 2):
            s = x[q][a, 0]
            m = x[q]
            out[a] = s * m[1, 1]

    run()
    print("values", out[0], out[1])
    """
)


@pytest.mark.parametrize("arch", [name for name in ("cpu", "cuda") if getattr(ti, name) in test_utils.expected_archs()])
def test_component_then_whole_does_not_end_the_process(tmp_path, arch):
    """In a process of its own: a failure in a compile worker thread cannot be caught."""
    # A file, not a -c command: Taichi reads the source of a kernel from its file.
    script = tmp_path / "case.py"
    script.write_text(_SCRIPT)
    result = subprocess.run([sys.executable, str(script), arch], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "values 14.0 35.0" in result.stdout
