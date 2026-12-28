# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Errors that a compile worker thread finds are Python errors of the call.

The tasks of a kernel are lowered and compiled in worker threads (or, with
num_compile_threads=0, in the calling one). A failed kernel leaves nothing
behind: it fails again when called again, and other kernels compile and run.
"""

import numpy as np
import pytest

import taichi as ti
from tests import test_utils


def _check_that_kernels_still_compile():
    y = ti.field(ti.i32, shape=8)

    @ti.kernel
    def fill(k: ti.i32):
        for i in y:
            y[i] = i * k
        for i in y:
            y[i] += 1

    fill(3)
    np.testing.assert_array_equal(y.to_numpy(), np.arange(8) * 3 + 1)


def _check_code_generation_error():
    """The error leaves a function of the module with blocks that have no end."""
    x = ti.field(ti.i16, shape=8)
    y = ti.field(ti.i32, shape=8)

    # The LLVM backends have no absolute value of 16-bit integers.
    @ti.kernel
    def in_if():
        for i in y:
            y[i] = i
        for i in x:
            if x[i] < 5:
                x[i] = ti.abs(x[i])
        for i in y:
            y[i] += 1

    @ti.kernel
    def in_while():
        for i in y:
            y[i] = i
        for i in x:
            while x[i] < 5:
                x[i] = ti.abs(x[i])
        for i in y:
            y[i] += 1

    @ti.real_func
    def absolute(i: ti.i32):
        if x[i] < 5:
            x[i] = ti.abs(x[i])

    @ti.kernel
    def in_real_function():
        for i in y:
            absolute(i)
            y[i] += 1

    for unsupported in (in_if, in_while, in_real_function):
        for _ in range(2):
            with pytest.raises(RuntimeError, match="Not supported"):
                unsupported()
    assert (y.to_numpy() == 0).all()
    _check_that_kernels_still_compile()


@test_utils.test(arch=[ti.cpu, ti.cuda], num_compile_threads=4)
def test_code_generation_error_in_worker_thread():
    _check_code_generation_error()


@test_utils.test(arch=[ti.cpu, ti.cuda], num_compile_threads=0)
def test_code_generation_error_in_calling_thread():
    _check_code_generation_error()


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_syntax_error_in_a_func_of_a_real_function():
    """An error of the body is reported by every later call, from any kernel."""

    @ti.func
    def early(a):
        if a > 0:
            return a
        return -a

    @ti.real_func
    def inner(a: ti.i32) -> ti.i32:
        return early(a)

    @ti.real_func
    def outer(a: ti.i32) -> ti.i32:
        return inner(a) + 1

    def kernel_of(target):
        @ti.kernel
        def run() -> ti.i32:
            return target(3)

        return run

    first, other = kernel_of(outer), kernel_of(outer)
    for kernel in (first, first, other, kernel_of(inner)):
        with pytest.raises(ti.TaichiSyntaxError, match="Return inside non-static if/for is not supported"):
            kernel()
    _check_that_kernels_still_compile()


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_error_in_a_called_real_function():
    """A real function is lowered once, so its error is kept for later calls."""
    x = ti.field(ti.i32, shape=8)

    @ti.real_func
    def inner(i: ti.i32):
        # A cell of a dense node is always active, and the query is an error.
        if ti.is_active(x.parent(), [i]):
            x[i] += 1

    @ti.real_func
    def outer(i: ti.i32):
        inner(i)

    @ti.kernel
    def call_outer():
        for i in range(8):
            outer(i)

    @ti.kernel
    def call_inner():
        for i in range(8):
            inner(i)

    for _ in range(3):
        for kernel in (call_outer, call_inner):
            with pytest.raises(ti.TaichiTypeError, match="ti.is_active only works on"):
                kernel()
    assert (x.to_numpy() == 0).all()
    _check_that_kernels_still_compile()


@test_utils.test(require=ti.extension.bls, num_compile_threads=4)
def test_pass_error_in_worker_thread():
    """Block-local storage rejects a field that the loop stores to."""
    x, y = ti.field(ti.i32), ti.field(ti.i32)
    ti.root.pointer(ti.i, 4).dense(ti.i, 8).place(x, y)

    @ti.kernel
    def store():
        ti.block_local(y)
        for i in x:
            y[i] = x[i]

    x[3] = 1
    for _ in range(2):
        with pytest.raises(RuntimeError, match="BLS with write accesses is not supported"):
            store()
    _check_that_kernels_still_compile()


@test_utils.test(arch=ti.cuda, num_compile_threads=4)
def test_mesh_pass_error_in_worker_thread():
    """The patch-local cache rejects a vector attribute before its pass has applied its changes."""
    from tests.python.test_mesh import _grid, _patched_metadata

    conn, order, nodes = _grid("hex", 3)
    builder = ti.lang.mesh._TetMesh()
    builder.cells.place({"s": ti.f32})
    builder.verts.place({"a": ti.f32, "x": ti.types.vector(3, ti.f32)})
    model = builder.build(ti.Mesh.generate_meta(_patched_metadata(conn, order, nodes, 8)))

    @ti.kernel
    def gather():
        ti.mesh_local(model.verts.a, model.verts.x)
        for c in model.cells:
            for j in range(c.verts.size):
                c.s += c.verts[j].a + c.verts[j].x.sum()

    @ti.kernel
    def gather_uncached():
        for c in model.cells:
            for j in range(c.verts.size):
                c.s += c.verts[j].a + c.verts[j].x.sum()

    for _ in range(2):
        with pytest.raises(RuntimeError, match="holds scalar attributes only"):
            gather()
    model.verts.a.fill(1.0)
    gather_uncached()
    np.testing.assert_array_equal(model.cells.s.to_numpy(), 8.0)
