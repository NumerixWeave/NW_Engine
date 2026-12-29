# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""A kernel call frees its launch context when it ends, and launches still queued keep their arguments."""

import gc
import time
import weakref
from contextlib import contextmanager

import numpy as np
import pytest

import taichi as ti
from taichi._lib import core as _ti_core
from taichi.nw import linalg as la
from tests import test_utils

_ARCHS = [ti.cpu, ti.cuda]


@contextmanager
def _contexts(monkeypatch):
    """Weak references to the launch contexts made inside the block, where the garbage collector is off."""
    made = []
    make = _ti_core.Kernel.make_launch_context

    def record(self):
        context = make(self)
        made.append(weakref.ref(context))
        return context

    enabled = gc.isenabled()
    gc.disable()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(_ti_core.Kernel, "make_launch_context", record)
            yield made
    finally:
        if enabled:
            gc.enable()


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("kind", ["number", "matrix", "struct", "argpack", "ndarray", "numpy", "numpy_fortran"])
def test_a_call_frees_its_launch_context(kind, monkeypatch):
    vec = ti.types.vector(3, ti.f32)
    pair = ti.types.struct(a=ti.f32, b=ti.i32)
    pack = ti.types.argpack(a=ti.f32, b=ti.i32)
    out = ti.field(ti.f32, shape=())

    @ti.kernel
    def number(a: ti.f32):
        out[None] = a

    @ti.kernel
    def matrix(a: vec):
        out[None] = a.sum()

    @ti.kernel
    def struct(a: pair):
        out[None] = a.a + a.b

    @ti.kernel
    def argpack(a: pack):
        out[None] = a.a + a.b

    @ti.kernel
    def array(a: ti.types.ndarray(dtype=ti.f32, ndim=2)):
        out[None] = a[0, 0] + a[1, 2]

    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    if kind == "ndarray":
        arg = ti.ndarray(ti.f32, shape=(2, 3))
        arg.from_numpy(values)
    else:
        arg = {
            "number": 5.0,
            "matrix": vec(1.0, 1.5, 2.5),
            "struct": pair(a=2.0, b=3),
            "argpack": pack(a=2.0, b=3),
            "numpy": values,
            "numpy_fortran": np.asfortranarray(values),
        }[kind]
    kernels = {"number": number, "matrix": matrix, "struct": struct, "argpack": argpack}
    kernel = kernels.get(kind, array)
    with _contexts(monkeypatch) as made:
        for _ in range(3):
            kernel(arg)
        assert len(made) == 3
        assert [context() for context in made] == [None] * 3
    assert out[None] == 5.0


@test_utils.test(arch=_ARCHS)
def test_a_call_with_a_result_frees_its_launch_context(monkeypatch):
    @ti.kernel
    def double(a: ti.i32) -> ti.i32:
        return 2 * a

    with _contexts(monkeypatch) as made:
        assert [double(i) for i in range(3)] == [0, 2, 4]
        assert [context() for context in made] == [None] * 3


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("stage", ["arguments", "launch"])
def test_a_call_that_raises_frees_its_launch_context(stage, monkeypatch):
    @ti.kernel
    def put(a: ti.f32, b: ti.i32):
        pass

    def fail(*args):
        raise RuntimeError("no launch")

    put(1.0, 2)
    with _contexts(monkeypatch) as made:
        if stage == "launch":
            monkeypatch.setattr(_ti_core.Program, "launch_kernel", fail)
        raised = False
        # pytest.raises would keep the traceback, and with it the frame of the call.
        try:
            put(1.0, 2 if stage == "launch" else "two")
        except Exception:  # pylint: disable=W0718
            raised = True
        monkeypatch.undo()
        assert raised
        assert len(made) == 1
        assert made[0]() is None


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_queued_launches_keep_their_own_numbers():
    """Launches wait behind a long kernel while the host reuses the memory their arguments came from.

    ``put`` makes a context per call, whose memory the next call can get.
    ``axpy`` writes the next number into the context it keeps.
    On CUDA the test is skipped, after its checks, if the launches took too
    long to show that the long kernel was still running at the last one.
    """
    n = 500
    shape = ti.types.matrix(4, 4, ti.f64)
    numbers = ti.field(ti.f64, shape=n)
    corners = ti.field(ti.f64, shape=n)
    sink = ti.field(ti.f64, shape=())
    x, y = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)

    @ti.kernel
    def slow(steps: ti.i32):
        for _ in range(1):
            z = 0.25
            for step in range(steps):
                z = 3.7 * z * (1.0 - z)
            sink[None] = z

    @ti.kernel
    def put(i: ti.i32, number: ti.f64, m: shape):
        numbers[i] = number
        corners[i] = m[3, 3]

    matrices = [shape([[float(-i)] * 4] * 4) for i in range(n)]
    x.fill(1.0)
    # Compile everything, and let axpy keep its context.
    slow(1)
    put(0, 0.0, matrices[0])
    for _ in range(3):
        la.axpy(0.0, x, y)
    ti.sync()

    steps, alone = 1 << 16, 0.0
    on_cuda = ti.lang.impl.current_cfg().arch == ti.cuda
    # Elsewhere a launch returns when its kernel has ended, so none waits.
    while on_cuda and alone < 1.0 and steps < 1 << 30:
        steps *= 2
        start = time.perf_counter()
        slow(steps)
        ti.sync()
        alone = time.perf_counter() - start

    start = time.perf_counter()
    slow(steps)
    for i in range(n):
        put(i, i + 0.5, matrices[i])
    put_time = time.perf_counter() - start
    np.testing.assert_array_equal(numbers.to_numpy(), np.arange(n) + 0.5)
    np.testing.assert_array_equal(corners.to_numpy(), -np.arange(n, dtype=np.float64))

    # A launch that read the number of a later one would make the sum larger.
    start = time.perf_counter()
    slow(steps)
    for i in range(n):
        la.axpy(float(i), x, y)
    axpy_time = time.perf_counter() - start
    np.testing.assert_array_equal(y.to_numpy(), [n * (n - 1) / 2] * 4)

    # The kernel cannot end in less than its time alone; half of it leaves room for a changing clock rate.
    if on_cuda and max(put_time, axpy_time) > alone / 2:
        pytest.skip(
            f"numbers are right, but launches may not have been queued: the long kernel takes {alone:.3f} s, "
            f"the launches took {put_time:.3f} s (put) and {axpy_time:.3f} s (axpy)"
        )
