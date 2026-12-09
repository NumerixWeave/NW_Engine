# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Native compensated summation steps (ti.nw._compensated).

The steps run as native bodies without fast-math flags, so a Kahan or Neumaier
fold through them gives the same bits as an exact emulation in NumPy, with
``fast_math`` on or off. The inputs are chosen so that a lost compensation is
visible: ``[1, t, t, ...]`` with ``t`` a quarter of the machine epsilon, whose
plain sequential sum is 1, and ``[1, 2**60, 1, -2**60]``, where Kahan's step
returns 0 and Neumaier's step returns the exact sum 2.

The same folds written as plain Taichi code are not tested under fast math:
their result depends on what the optimizer does with them.
"""

import math

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _compensated, _native
from tests import test_utils

NATIVE_ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f32, ti.f64]
METHODS = ["kahan", "neumaier"]


def _np(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _step(method):
    return _compensated.kahan_step if method == "kahan" else _compensated.neumaier_step


def _emulate(method, terms, np_dtype):
    """Return (sum, compensation, sum + compensation) of the fold, op by op in np_dtype."""
    s = np_dtype(0)
    c = np_dtype(0)
    for x in terms:
        x = np_dtype(x)
        if method == "kahan":
            y = x + c
            t = s + y
            c = y - (t - s)
        else:
            t = s + x
            c = c + (((s - t) + x) if abs(s) >= abs(x) else ((x - t) + s))
        s = t
    return np.array([s, c, s + c], dtype=np_dtype)


def _naive(terms, np_dtype):
    s = np_dtype(0)
    for x in terms:
        s = s + np_dtype(x)
    return s


def _terms(case, np_dtype):
    if case == "quarter_ulp":
        t = np_dtype(np.finfo(np_dtype).eps / 4)
        return np.array([1.0] + [t] * 511, dtype=np_dtype)
    big = 2.0**60
    return np.array([1.0, big, 1.0, -big], dtype=np_dtype)


def _init(arch, dtype, fast_math):
    if arch not in test_utils.expected_archs():
        pytest.skip("backend not available")
    ti.init(arch=arch, default_fp=dtype, fast_math=fast_math)


def _check_fold(method, case, np_dtype, result, terms):
    """result is [sum, compensation, total] read back from the device."""
    expected = _emulate(method, terms, np_dtype)
    assert result.dtype == np_dtype
    # Bit-for-bit equal to the emulation, compensation included.
    assert np.array_equal(result.view(np.uint8), expected.view(np.uint8)), (result, expected)
    exact = np_dtype(math.fsum(float(x) for x in terms))
    total = result[2]
    if case == "quarter_ulp":
        # The plain sum loses every small term; both compensated folds keep them.
        assert _naive(terms, np_dtype) == np_dtype(1)
        assert total != np_dtype(1)
        assert total == exact
    elif method == "neumaier":
        assert total == exact == np_dtype(2)
    else:
        # Kahan's step drops the compensation when the large term arrives.
        assert total == np_dtype(0) != exact


@pytest.mark.parametrize("policy", ["default", "inline"])
@pytest.mark.parametrize("case", ["quarter_ulp", "large_term"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("fast_math", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("arch", NATIVE_ARCHS)
def test_serial_fold_is_exact(arch, dtype, fast_math, method, case, policy):
    # "default" keeps each step a call; "inline" lets LLVM inline the body into
    # the fast-math kernel. Both must give the exact result.
    _init(arch, dtype, fast_math)
    previous = _native.set_inline_policy(policy)
    try:
        np_dtype = _np(dtype)
        data = _terms(case, np_dtype)
        terms = ti.field(dtype, shape=len(data))
        out = ti.field(dtype, shape=3)
        terms.from_numpy(data)
        step = _step(method)

        @ti.kernel
        def fold(n: ti.i32):
            for _ in range(1):
                s = ti.cast(0, dtype)
                c = ti.cast(0, dtype)
                for k in range(n):
                    s, c = step(s, c, terms[k])
                out[0] = s
                out[1] = c
                out[2] = s + c

        fold(len(data))
        _check_fold(method, case, np_dtype, out.to_numpy(), data)
    finally:
        _native.set_inline_policy(previous)
        ti.reset()


@pytest.mark.parametrize("case", ["quarter_ulp", "large_term"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("fast_math", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("arch", NATIVE_ARCHS)
def test_fold_in_serial_tail_of_parallel_kernel(arch, dtype, fast_math, method, case):
    # A parallel loop writes the partial values; the same kernel then folds
    # them in one thread, as a reduction over P partial sums does.
    _init(arch, dtype, fast_math)
    try:
        np_dtype = _np(dtype)
        data = _terms(case, np_dtype)
        terms = ti.field(dtype, shape=len(data))
        partial = ti.field(dtype, shape=len(data))
        out = ti.field(dtype, shape=3)
        terms.from_numpy(data)
        step = _step(method)

        @ti.kernel
        def reduce():
            for p in partial:
                partial[p] = terms[p]
            for _ in range(1):
                s = ti.cast(0, dtype)
                c = ti.cast(0, dtype)
                for p in range(partial.shape[0]):
                    s, c = step(s, c, partial[p])
                out[0] = s
                out[1] = c
                out[2] = s + c

        reduce()
        _check_fold(method, case, np_dtype, out.to_numpy(), data)
    finally:
        ti.reset()


@test_utils.test(arch=NATIVE_ARCHS)
def test_bad_operands_are_reported():
    x64 = ti.field(ti.f64, shape=())
    x32 = ti.field(ti.f32, shape=())
    v = ti.Vector.field(2, ti.f64, shape=())

    @ti.kernel
    def mixed():
        _compensated.neumaier_step(x64[None], x64[None], x32[None])

    @ti.kernel
    def vector():
        _compensated.kahan_step(x64[None], x64[None], v[None])

    @ti.kernel
    def arity():
        _native.insert("compensated_kahan_step", (x64[None], x64[None]), "kahan_step")

    with pytest.raises(ti.TaichiTypeError, match="mix element types"):
        mixed()
    with pytest.raises(ti.TaichiTypeError, match="must be a scalar"):
        vector()
    with pytest.raises(ti.TaichiTypeError, match="takes 3 operands"):
        arity()


@pytest.mark.parametrize("method", METHODS)
@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_steps_have_no_derivative(method):
    x = ti.field(ti.f64, shape=4, needs_grad=True)
    out = ti.field(ti.f64, shape=(), needs_grad=True)
    step = _step(method)

    @ti.kernel
    def fold():
        for _ in range(1):
            s = ti.cast(0, ti.f64)
            c = ti.cast(0, ti.f64)
            for k in range(4):
                s, c = step(s, c, x[k])
            out[None] = s + c

    fold()
    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        fold.grad()


@pytest.mark.parametrize("method", METHODS)
@test_utils.test(exclude=[ti.cpu, ti.cuda, ti.amdgpu], default_fp=ti.f64)
def test_steps_on_other_backends_raise(method):
    x = ti.field(ti.f64, shape=4)
    out = ti.field(ti.f64, shape=())
    step = _step(method)

    @ti.kernel
    def fold():
        s = ti.cast(0, ti.f64)
        c = ti.cast(0, ti.f64)
        for k in ti.static(range(4)):
            s, c = step(s, c, x[k])
        out[None] = s + c

    with pytest.raises(ti.TaichiSyntaxError, match="native implementation only"):
        fold()
