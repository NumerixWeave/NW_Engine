# Copyright 2026 Shmuel Osovski. Licensed under the Apache License, Version 2.0.
"""Adjugate inverse against row reduction and a left residual."""

import numpy as np
import pytest

import taichi as ti
from taichi.lang import impl
from taichi.nw import tensors as t
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases


def _evaluate(dtype, *, fast):
    fp = np.float32 if dtype == ti.f32 else np.float64
    eps = np.finfo(fp).eps
    A = ti.Matrix.field(3, 3, dtype, shape=())
    inv = ti.Matrix.field(3, 3, dtype, shape=2)
    det = ti.field(dtype, shape=2)
    status = ti.field(ti.i32, shape=2)

    @ti.func
    def positive(X):
        return t.inverse3_det(X, require_positive=True)

    @ti.kernel
    def run():
        inv[0], det[0], status[0] = t.inverse3_det(A[None])
        inv[1], det[1], status[1] = positive(A[None])

    assert (t.STATUS_OK, t.STATUS_NONFINITE, t.STATUS_SINGULAR) == (0, 2, 19)
    for case in cases("inverse3_det"):
        family = case["family"]
        if dtype == ti.f32 and family in ("small", "large", "overflow"):
            continue
        if family.endswith("64") and dtype != ti.f64:
            continue
        if family.endswith("32") and dtype != ti.f32:
            continue
        data = np.asarray(case["A"], dtype=fp)
        A.from_numpy(data)
        run()
        expected_det = float(case["det"])
        for strict, (B, d, code) in enumerate(zip(inv.to_numpy(), det.to_numpy(), status.to_numpy())):
            if family.startswith("underflow"):
                assert code == t.STATUS_SINGULAR and d == 0
            elif family.startswith("tiny"):
                # CUDA retains f64 subnormals. Other supported combinations
                # flush the determinant before taking the reciprocal.
                if dtype == ti.f64 and impl.current_cfg().arch == ti.cuda:
                    assert code == t.STATUS_NONFINITE
                    assert 0 < d.view(np.uint64) < 2**52
                else:
                    assert code == t.STATUS_SINGULAR and d == 0
            elif expected_det > float(np.finfo(fp).max):
                assert code == t.STATUS_NONFINITE and np.isposinf(d)
            else:
                np.testing.assert_allclose(d, expected_det, rtol=32*eps, atol=0)
                rejected = expected_det == 0 or (strict and expected_det < 0)
                assert code == (t.STATUS_SINGULAR if rejected else t.STATUS_OK)
            if code:
                np.testing.assert_array_equal(B, np.zeros((3, 3)))
            else:
                np.testing.assert_allclose(B, np.asarray(case["inverse"], float), rtol=32*eps, atol=0)
                # Componentwise absolute residual bound for these fixtures only.
                np.testing.assert_allclose(data @ B, np.eye(3), rtol=0, atol=32*eps)

    for value in (np.nan, np.inf, -np.inf):
        for i, j in np.ndindex(3, 3):
            data = np.eye(3, dtype=fp)
            data[i, j] = value
            A.from_numpy(data)
            run()
            assert np.all(status.to_numpy() == t.STATUS_NONFINITE)
            if not fast:
                assert not np.isfinite(det.to_numpy()).any()
            np.testing.assert_array_equal(inv.to_numpy(), np.zeros((2, 3, 3)))


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_inverse_precise(dtype):
    _evaluate(dtype, fast=False)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_inverse_fast(dtype):
    _evaluate(dtype, fast=True)


# Canonical quiet NaN bits and the unsigned view of each dtype.
_QUIET_NAN = {ti.f32: (np.uint32, 0x7FC00000), ti.f64: (np.uint64, 0x7FF8000000000000)}


def _failure_fill(dtype):
    fp = np.float32 if dtype == ti.f32 else np.float64
    bits, nan = _QUIET_NAN[dtype]
    A = ti.Matrix.field(3, 3, dtype, shape=())
    # Slot 0: on_failure omitted ("zero") or "nan"; slot 1: require_positive=True;
    # slot 2: require_positive=False and on_failure given explicitly.
    strict = (False, True, False)
    inv = {mode: ti.Matrix.field(3, 3, dtype, shape=3) for mode in ("zero", "nan")}
    det = {mode: ti.field(dtype, shape=3) for mode in ("zero", "nan")}
    status = {mode: ti.field(ti.i32, shape=3) for mode in ("zero", "nan")}

    # One kernel per mode, so neither result is computed from the other.
    def kernel(mode):
        B, d, code = inv[mode], det[mode], status[mode]

        @ti.kernel
        def run():
            X = A[None]
            if ti.static(mode == "zero"):
                B[0], d[0], code[0] = t.inverse3_det(X)
                B[1], d[1], code[1] = t.inverse3_det(X, require_positive=True, on_failure="zero")
                B[2], d[2], code[2] = t.inverse3_det(X, require_positive=False, on_failure="zero")
            else:
                B[0], d[0], code[0] = t.inverse3_det(X, on_failure="nan")
                B[1], d[1], code[1] = t.inverse3_det(X, require_positive=True, on_failure="nan")
                B[2], d[2], code[2] = t.inverse3_det(X, require_positive=False, on_failure="nan")

        return run

    runs = [kernel("zero"), kernel("nan")]
    inputs = []
    for case in cases("inverse3_det"):
        family = case["family"]
        if dtype == ti.f32 and family in ("small", "large", "overflow"):
            continue
        if family.endswith("64") and dtype != ti.f64 or family.endswith("32") and dtype != ti.f32:
            continue
        inputs.append(np.asarray(case["A"], dtype=fp))
    for value in (np.nan, np.inf, -np.inf):
        for i, j in np.ndindex(3, 3):
            data = np.eye(3, dtype=fp)
            data[i, j] = value
            inputs.append(data)

    # Status codes seen, failures and successes, for each require_positive.
    seen = {False: set(), True: set()}
    failures = {False: 0, True: 0}
    successes = {False: 0, True: 0}
    for data in inputs:
        A.from_numpy(data)
        for run in runs:
            run()
        code = status["zero"].to_numpy()
        np.testing.assert_array_equal(status["nan"].to_numpy(), code)
        np.testing.assert_array_equal(det["nan"].to_numpy().view(bits), det["zero"].to_numpy().view(bits))
        zero, filled = (inv[mode].to_numpy().view(bits) for mode in ("zero", "nan"))
        # The omitted keyword and an explicit "zero" give the same bits.
        np.testing.assert_array_equal(code[2], code[0])
        np.testing.assert_array_equal(zero[2], zero[0])
        for k in range(3):
            seen[strict[k]].add(int(code[k]))
            if code[k]:
                failures[strict[k]] += 1
                assert np.all(zero[k] == 0), zero[k]
                assert np.all(filled[k] == nan), [hex(x) for x in filled[k].ravel()]
            else:
                successes[strict[k]] += 1
                np.testing.assert_array_equal(filled[k], zero[k])
    # Every status class occurs, and both outcomes, with and without require_positive.
    for flag in (False, True):
        assert {t.STATUS_OK, t.STATUS_SINGULAR, t.STATUS_NONFINITE} <= seen[flag], (flag, seen[flag])
        assert failures[flag] and successes[flag], (flag, failures[flag], successes[flag])


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_failure_fill_precise(dtype):
    _failure_fill(dtype)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_failure_fill_fast(dtype):
    _failure_fill(dtype)


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("bad", ["shape", "dtype", "integer_flag", "runtime_flag",
                                 "fill_name", "fill_case", "fill_type", "runtime_fill"])
def test_invalid(bad):
    @ti.kernel
    def run(flag: ti.i32):
        if ti.static(bad == "shape"):
            t.inverse3_det(ti.Matrix.identity(ti.f32, 2))
        elif ti.static(bad == "dtype"):
            t.inverse3_det(ti.Matrix.identity(ti.i32, 3))
        elif ti.static(bad == "integer_flag"):
            t.inverse3_det(ti.Matrix.identity(ti.f32, 3), require_positive=1)
        elif ti.static(bad == "fill_name"):
            t.inverse3_det(ti.Matrix.identity(ti.f32, 3), on_failure="inf")
        elif ti.static(bad == "fill_case"):
            t.inverse3_det(ti.Matrix.identity(ti.f32, 3), on_failure="NaN")
        elif ti.static(bad == "fill_type"):
            t.inverse3_det(ti.Matrix.identity(ti.f32, 3), on_failure=None)
        elif ti.static(bad == "runtime_fill"):
            t.inverse3_det(ti.Matrix.identity(ti.f32, 3), on_failure=flag)
        else:
            t.inverse3_det(ti.Matrix.identity(ti.f32, 3), require_positive=flag)

    with pytest.raises(ti.TaichiTypeError, match="inverse3_det"):
        run(1)
