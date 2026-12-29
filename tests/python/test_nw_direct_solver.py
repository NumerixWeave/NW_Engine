# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Fixed-pattern CPU and CUDA direct solves and isolated invalid-call tests."""

import gc
import multiprocessing
import os
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import Mock, patch

import numpy as np
import pytest

import taichi as ti
from taichi._lib import core
from taichi.lang import impl
from taichi.lang.exception import TaichiRuntimeError, TaichiSyntaxError
from taichi.nw import _cudss, _direct, sparse
from taichi.nw.linalg import FieldLayoutError
from tests import test_utils


def _require_cudss():
    try:
        _cudss._load()
    except TaichiRuntimeError as exc:
        pytest.skip(f"cuDSS unavailable: {exc}")


@pytest.fixture(autouse=True)
def _check_cuda_library(req_arch):
    if req_arch == ti.cuda:
        _require_cudss()


def _array(data, dtype=ti.f64):
    host = np.asarray(data, {ti.f64: np.float64, ti.f32: np.float32, ti.i32: np.int32, ti.i64: np.int64}[dtype])
    result = ti.ndarray(dtype, host.shape)
    result.from_numpy(host)
    return result


def _dense(a, **kwargs):
    n = len(a)
    ptr = _array(np.arange(n + 1) * n, ti.i32)
    cols = _array(np.tile(np.arange(n), n), ti.i32)
    return sparse.DirectSolver(ptr, cols, n=n, **kwargs), _array(np.ravel(a))


def _eta(a, x, b):
    def norm(v):
        return np.linalg.norm(v, np.inf)

    return norm(b - a @ x) / (np.asarray(abs(a).sum(axis=1)).max() * norm(x) + norm(b))


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("family", ["general", "asymmetric_pattern", "symmetric"])
@pytest.mark.parametrize("scale", [1., 1e8, 1e11])
def test_family(family, scale):
    sp = pytest.importorskip("scipy.sparse")
    n = 1500
    symmetric = family == "symmetric"
    diagonal = np.full(n, 5.)
    if symmetric:
        diagonal[:6] *= -1
    a = sp.diags([-1., diagonal, -1. if symmetric else 2.], [-1, 0, 1], shape=(n, n), format="csr")
    if family == "asymmetric_pattern":
        a = a + sp.diags([0.25], [3], shape=a.shape, format="csr")
    a.sort_indices()
    ptr, cols = _array(a.indptr, ti.i32), _array(a.indices, ti.i32)
    kind = "symmetric" if symmetric else "general"
    rhs = np.random.default_rng(2026).normal(size=n)
    b, x = _array(rhs), _array(np.zeros(n))
    with sparse.DirectSolver(ptr, cols, n=n, matrix_type=kind) as solver:
        assert solver.analyse(_array(a.data)) == 0
        # The solver owns its pattern, even for the residual pass.
        for snapshot in (solver._ptr, solver._cols):
            assert isinstance(snapshot, type(ptr)) and snapshot.dtype == ti.i32
        ptr.fill(0)
        cols.fill(0)
        for update in range(3):
            if update == 1:
                a.data[0] = 0
                a.data *= scale
            elif update == 2:
                # Change the sign of the original pivot while retaining diagonal dominance.
                a.data[0] = -diagonal[0] * scale
            values = _array(a.data)
            phase = solver.refactorise if update else solver.factorise
            status = phase(values)
            if update == 1 and family != "asymmetric_pattern" and impl.current_cfg().arch == ti.cuda and status == 19:
                # A nonsingular matrix can still need pivot perturbation in the chosen ordering.
                diag = solver.diagnostics()
                assert diag["state"] == "failed" and diag["info"] == 0 and diag["npivots"] > 0, diag
                assert solver.analyse(values) == 0, solver.diagnostics()
                status = solver.factorise(values)
            assert status == 0, solver.diagnostics()
            assert solver.solve(b, x) == 0
            ref = sp.linalg.splu(a.tocsc()).solve(rhs)
            actual = x.to_numpy()
            np.testing.assert_allclose(a @ actual, a @ ref, rtol=0, atol=4e-14 * np.linalg.norm(rhs, np.inf))
            eta = _eta(a, actual, rhs)
            assert eta <= 4e-14
            diag = solver.diagnostics()
            assert diag["state"] == "factorised"
            assert diag["eta"] == pytest.approx(eta, abs=np.finfo(float).eps)
            assert diag["matrix_type"] == kind and diag["factor_bytes"] is None
            if impl.current_cfg().arch == ti.cuda:
                assert diag["backend"] == "cudss" and diag["cudss_version"][:2] == (1, 0)
                assert diag["cudss_path"] and diag["ir_steps"] == 1
                assert diag["info"] == diag["npivots"] == 0 and diag["lu_nnz"] > 0
                # Both the zero and positive first diagonal give a positive Schur complement.
                negative = 6 if update == 0 else 5
                assert diag["inertia"] == ((n - negative, negative) if symmetric else None)
            else:
                assert diag["backend"] == "eigen" and diag["inertia"] is None
            assert diag["nnz"] == a.nnz and diag["n"] == n
        assert all(t is not None and t >= 0 for t in diag["wall_times"].values())
    solver.close()
    assert solver.diagnostics()["state"] == "closed"


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_exact_and_reuse():
    sp = pytest.importorskip("scipy.sparse")
    for n in (3, 5):
        a = np.diag(np.arange(2., n + 2)) + np.diag(np.ones(n - 1), 1)
        a[-1, 0] = -2
        ref = sp.linalg.splu(sp.csc_matrix(a))
        first, values = _dense(a)
        second, other = _dense(2 * a)
        with first, second:
            for solver, data in ((first, values), (second, other)):
                assert solver.analyse(data) == 0
                assert solver.factorise(data) == 0
            x = _array(np.zeros(n))
            for target in (np.arange(n), np.arange(n)[::-1]):
                rhs = a @ target
                np.testing.assert_allclose(ref.solve(rhs), target, rtol=1e-14, atol=1e-14)
                b = _array(rhs)
                for solver, scale in ((first, 1), (second, 2)):
                    assert solver.solve(b, x) == 0
                    np.testing.assert_allclose(x.to_numpy(), target / scale, rtol=1e-14, atol=1e-14)
        count = impl.get_runtime().get_num_compiled_functions()
        if n == 3:
            warm = count
        else:
            assert count == warm


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_same_arrays_and_zero_slots(tmp_path):
    ptr, cols = _array([0, 2, 4], ti.i32), _array([0, 1, 0, 1], ti.i32)
    with sparse.DirectSolver(ptr, cols, n=2, matrix_type="symmetric") as first, sparse.DirectSolver(
        ptr, cols, n=2
    ) as second:
        values = _array([0, 1, 1, 0])
        other = _array([1, 0, 0, 1])
        b, x = _array([2, 3]), _array([0, 0])
        for solver, data in ((first, values), (second, other)):
            assert solver.analyse(data) == 0 and solver.factorise(data) == 0
        if impl.current_cfg().arch == ti.cpu:
            # The Matrix Market header includes Eigen's stored entry count.
            path = tmp_path / "pattern.mtx"
            first._backend.matrix.mmwrite(str(path))
            assert path.read_text().splitlines()[2].split() == ["2", "2", "4"]
        assert first.solve(b, x) == 0
        np.testing.assert_array_equal(x.to_numpy(), [3, 2])
        assert second.solve(b, x) == 0
        np.testing.assert_array_equal(x.to_numpy(), [2, 3])
        assert first.refactorise(other) == 0 and first.solve(b, x) == 0
        np.testing.assert_array_equal(x.to_numpy(), [2, 3])


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_checks():
    for check in (True, False):
        solver, values = _dense([[49.]], check=check, check_tol=0.)
        with solver:
            x = _array([-93])
            assert solver.analyse(_array([np.nan])) == 2
            assert solver.diagnostics()["state"] == "new"
            assert solver.analyse(values) == 0
            assert solver.factorise(_array([np.inf])) == 2
            assert solver.factorise(values) == 0
            # The adjacent f64 products straddle 27. Neither rounds to 27.
            assert solver.solve(_array([27]), x) == (23 if check else 0), solver.diagnostics()
            assert x[0] == pytest.approx(27 / 49, rel=1e-15, abs=0)
            eta = solver.diagnostics()["eta"]
            if check:
                assert eta > 0
            else:
                assert eta is None
            assert solver.solve(_array([0]), x) == 0 and x[0] == 0
            assert solver.solve(_array([np.nan]), x) == 2
            assert solver.refactorise(_array([np.nan])) == 2
            assert solver.diagnostics()["state"] == "failed"


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_empty():
    with sparse.DirectSolver(_array([0], ti.i32), None, n=0) as solver:
        assert solver.analyse(None) == 0
        assert solver.factorise(None) == 0
        assert solver.refactorise(None) == 0
        assert solver.solve(None, None) == 0
        assert solver.diagnostics()["eta"] == 0


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("scale", [1e-11, 1e-8, 1e8, 1e11])
def test_row_scales(scale):
    # A triangular system keeps each small pivot independent of the large row.
    base = np.array([[2., 1., 0.], [0., 3., 1.], [0., 0., 4.]])
    target = np.array([1., -2., 3.])
    solver, values = _dense(base)
    with solver:
        assert solver.analyse(values) == 0
        for factors in ([scale, 1., 1.], [scale] * 3):
            a = np.array(factors)[:, None] * base
            values.from_numpy(a.ravel())
            assert solver.factorise(values) == 0
            x = _array(np.zeros(3))
            assert solver.solve(_array(a @ target), x) == 0
            np.testing.assert_allclose(x.to_numpy(), target, rtol=1e-14, atol=0)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_rounding_sized_pivot():
    # One ulp breaks the rigid translation mode of a two-node spring.
    eps = np.finfo(float).eps
    a = np.array([[1., -1.], [-1., 1. + eps]])
    solver, values = _dense(a, matrix_type="symmetric")
    with solver:
        assert solver.analyse(values) == 0
        status = solver.factorise(values)
        if impl.current_cfg().arch == ti.cuda and status == 19:
            diag = solver.diagnostics()
            assert diag["info"] or diag["npivots"]
            return
        assert status == 0
        x = _array([0, 0])
        rhs = np.array([0., 1.])
        assert solver.solve(_array(rhs), x) == 0
        assert np.linalg.norm(x.to_numpy(), np.inf) >= 0.5 / eps
        assert _eta(a, x.to_numpy(), rhs) <= 4e-14


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("steps", [0, 1])
@pytest.mark.parametrize("field", [False, True])
def test_changed_values_detected(steps, field):
    with patch.object(_cudss, "_IR_STEPS", steps):
        solver, values = _dense(np.eye(2))
    if field:
        values = ti.field(ti.f64, shape=4)
        values.from_numpy(np.eye(2).ravel())
    with solver:
        assert solver.analyse(values) == solver.factorise(values) == 0

        @ti.kernel
        def overwrite(v: ti.types.ndarray(), value: ti.f64):
            v[0] = value

        x = _array([-93, -93])
        b = _array([1, 1])
        for value in (2., 1.25):
            if field:
                values[0] = value
            else:
                overwrite(values, value)
            assert solver.solve(b, x) == 23, solver.diagnostics()
            # Refinement can change x. Check against the live coefficients
            # and the cached norm of the identity used for factorisation.
            actual = x.to_numpy()
            refined = steps and impl.current_cfg().arch == ti.cuda
            np.testing.assert_array_equal(actual, [2 - value if refined else 1, 1])
            residual = abs(1 - value * actual[0])
            expected = residual / (max(abs(actual[0]), 1) + 1)
            assert expected > 4e-14
            assert solver.diagnostics()["eta"] == pytest.approx(expected, rel=1e-14, abs=0)


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_solve_reuses_checked_addresses_and_returns_norms():
    solver, values = _dense(np.diag([2., 4.]))
    with solver:
        assert solver.analyse(values) == solver.factorise(values) == 0
        pairs = [(_array([2, 8]), _array([0, 0])), (_array([6, 16]), _array([0, 0]))]
        with patch.object(_cudss, "_address", side_effect=AssertionError("duplicate pointer lookup")), patch.object(
            solver._norms, "to_numpy", side_effect=AssertionError("external array staging")
        ):
            for b, x in pairs:
                assert solver.solve(b, x) == 0
                assert solver.diagnostics()["eta"] == 0
        np.testing.assert_array_equal(pairs[0][1].to_numpy(), [1, 2])
        np.testing.assert_array_equal(pairs[1][1].to_numpy(), [3, 4])


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_collection_and_specialisations():
    runtime = impl.get_runtime()
    for kind in ("general", "symmetric"):
        for check in (True, False):
            solver, values = _dense(np.eye(2), matrix_type=kind, check=check)
            assert solver.analyse(values) == solver.factorise(values) == 0
            x = _array([0, 0])
            assert solver.solve(_array([2, 3]), x) == 0
            np.testing.assert_array_equal(x.to_numpy(), [2, 3])
            count = runtime.get_num_compiled_functions()
            if kind == "general" and check:
                warm = count
            elif kind == "general":
                assert count <= warm + 1
                both = count
            else:
                assert count == both
            ref = weakref.ref(solver)
            del solver
            gc.collect()
            assert ref() is None


def _misuse(group, cuda):
    backend = ti.cuda if cuda else ti.cpu
    ti.init(arch=backend, enable_fallback=False, offline_cache=False)
    ptr, cols = _array([0, 2, 4], ti.i32), _array([0, 1, 0, 1], ti.i32)
    s = sparse.DirectSolver(ptr, cols, n=2)
    v, b, x = _array([2, 0, 0, 4]), _array([2, 8]), _array([-93, -93])

    def invalid_calls(*calls):
        for call in calls:
            with pytest.raises(TaichiRuntimeError):
                call()

    def solve():
        return s.solve(b, x)

    def update():
        return s.refactorise(v)

    def factor():
        return s.factorise(v)

    def analyse():
        return s.analyse(v)

    if group == "order":
        assert s.diagnostics()["state"] == "new"
        invalid_calls(factor, update, solve)
        assert analyse() == 0 and s.diagnostics()["state"] == "analysed"
        invalid_calls(update, solve)
        assert analyse() == factor() == solve() == 0
        assert analyse() == 0 and s.diagnostics()["state"] == "analysed"
        invalid_calls(update, solve)
        assert factor() == solve() == 0
        assert s.analyse(_array([np.nan, 0, 0, 4])) == 2
        invalid_calls(factor, update, solve)
        s.close()
        invalid_calls(analyse, factor, update, solve, s.__enter__)
    elif group == "singular":
        singular = _array([1, 2, 1, 2])
        assert analyse() == 0
        for phase in (s.factorise, s.refactorise):
            assert phase(singular) == 19
            diag = s.diagnostics()
            assert diag["state"] == "failed"
            if cuda:
                assert diag["info"] or diag["npivots"]
            invalid_calls(solve, update)
            np.testing.assert_array_equal(x.to_numpy(), [-93, -93])
            assert factor() == 0 and solve() == 0
            np.testing.assert_array_equal(x.to_numpy(), [1, 2])
            x.fill(-93)
        assert s.factorise(singular) == 19
        assert analyse() == 0
        invalid_calls(update, solve)
        assert factor() == solve() == 0
        np.testing.assert_array_equal(x.to_numpy(), [1, 2])
        x.fill(-93)
        for end, indices, values in [(2, _array([0, 1], ti.i32), b), (0, None, None)]:
            s = sparse.DirectSolver(_array([0, end, end], ti.i32), indices, n=2)
            assert s.analyse(values) == 0
            assert s.factorise(values) == s.factorise(values) == 19
            invalid_calls(solve, update)
            np.testing.assert_array_equal(x.to_numpy(), [-93, -93])
    elif group == "zero_pivots":
        # Every row and column is present, but two rows need the same pivot.
        s = sparse.DirectSolver(_array([0, 1, 2, 4], ti.i32), _array([0, 0, 1, 2], ti.i32), n=3)
        data = _array([1, 2, 3, 4])
        assert s.analyse(data) == 0 and s.factorise(data) == 19
        s, data = _dense([[1, 0], [2, 0]])
        assert s.analyse(data) == 0 and s.factorise(data) == 19
        invalid_calls(solve, update)
        assert factor() == 0 and solve() == 0
        np.testing.assert_array_equal(x.to_numpy(), [1, 2])
    elif group == "nonfinite":
        assert analyse() == 0
        for phase in (s.factorise, s.refactorise):
            assert phase(_array([np.nan, 0, 0, 4])) == 2
            assert s.diagnostics()["state"] == "failed"
            invalid_calls(solve, update)
            np.testing.assert_array_equal(x.to_numpy(), [-93, -93])
            assert factor() == 0
    elif group == "interrupt":
        assert analyse() == factor() == 0
        if cuda:
            with patch.object(s._backend, "_read", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
                update()
            assert s.diagnostics()["state"] == "broken"
            invalid_calls(solve, update, factor)
            return
        with patch.object(s._backend, "solver", wraps=s._backend.solver) as eigen:
            eigen.info.side_effect = KeyboardInterrupt
            with pytest.raises(KeyboardInterrupt):
                s.refactorise(_array([1, 2, 1, 2]))
            eigen.factorize.assert_called_once()
            eigen.info.assert_called_once()
        assert s.diagnostics()["state"] == "broken"
        invalid_calls(solve, update, factor)
        np.testing.assert_array_equal(x.to_numpy(), [-93, -93])
    elif group == "pattern":
        for rows, columns in [
            ([1, 2, 4], [0, 1, 0, 1]), ([0, 3, 2], [0, 1]), ([0, 1, 3], [0, 1]),
            ([0, 2, 3], [1, 0, 1]), ([0, 2, 3], [0, 0, 1]), ([0, 1, 2], [-1, 1]), ([0, 1, 2], [0, 2]),
        ]:
            with pytest.raises(FieldLayoutError):
                sparse.DirectSolver(_array(rows, ti.i32), _array(columns, ti.i32), n=2)
        with pytest.raises(ValueError):
            sparse.DirectSolver(ptr, cols, n=2, matrix_type="spd")
        with pytest.raises(TypeError):
            sparse.DirectSolver(ptr, cols, 2)
        for tol in (-1, np.nan, np.inf):
            with pytest.raises(ValueError):
                sparse.DirectSolver(ptr, cols, n=2, check_tol=tol)
        for n in (True, 2.0):
            with pytest.raises(TypeError):
                sparse.DirectSolver(ptr, cols, n=n)
        with pytest.raises(ValueError):
            sparse.DirectSolver(ptr, cols, n=2**31 - 1)
        with pytest.raises(TypeError):
            sparse.DirectSolver(ptr, cols, n=2, check=1)
        with pytest.raises(ValueError):
            sparse.DirectSolver(ptr, cols, n=-1)
        for p in (np.array([0, 2, 4]), _array([0, 2, 4], ti.i64), _array([[0, 2, 4]], ti.i32), cols):
            with pytest.raises(FieldLayoutError):
                sparse.DirectSolver(p, cols, n=2)
    elif group == "operands":
        for bad in (np.ones(4), ti.field(ti.f64, shape=5), b, _array([[1, 2, 3, 4]]), cols):
            with pytest.raises(FieldLayoutError):
                s.analyse(bad)
        with pytest.raises(TypeError, match="f32"):
            s.analyse(_array([1, 2, 3, 4], ti.f32))
        assert analyse() == factor() == 0
        for bad in (v, cols, _array([[1, 2]]), np.ones(2)):
            with pytest.raises(FieldLayoutError):
                s.solve(bad, x)
            with pytest.raises(FieldLayoutError):
                s.solve(b, bad)
        with pytest.raises(FieldLayoutError):
            s.solve(b, b)
        diagonal = sparse.DirectSolver(_array([0, 1, 2], ti.i32), _array([0, 1], ti.i32), n=2)
        assert diagonal.analyse(b) == diagonal.factorise(b) == 0
        with pytest.raises(FieldLayoutError):
            diagonal.solve(x, b)
        with pytest.raises(TypeError, match="f32"):
            s.solve(_array([1, 2], ti.f32), x)
        with pytest.raises(TypeError, match="f32"):
            s.solve(b, _array([1, 2], ti.f32))
    elif group == "context":
        with ThreadPoolExecutor(1) as pool:
            invalid_calls(lambda: pool.submit(analyse).result())
        loss = ti.field(ti.f64, shape=(), needs_grad=True, needs_dual=True)
        param = ti.field(ti.f64, shape=(), needs_grad=True, needs_dual=True)
        for ctx in (ti.ad.Tape(loss=loss), ti.ad.FwdMode(loss=loss, param=param)):
            with ctx, pytest.raises(TaichiSyntaxError):
                analyse()
        for arch, error in [(core.Arch.vulkan, TaichiSyntaxError), (core.Arch.cuda, TaichiRuntimeError)]:
            with patch.object(impl, "current_cfg", return_value=type("Config", (), {"arch": arch})):
                with patch.object(ti.nw, "cuda_stream", return_value=1), pytest.raises(error):
                    sparse.DirectSolver(ptr, cols, n=2)
                if arch == core.Arch.cuda:
                    with patch.object(ti.nw, "cuda_stream", return_value=0), patch.object(
                        _cudss, "_context", side_effect=TaichiRuntimeError("CUDA context")
                    ), pytest.raises(error, match="CUDA context"):
                        sparse.DirectSolver(ptr, cols, n=2)
    elif group == "reset_failure":
        old = impl.get_runtime()
        close_all = _cudss.close_all

        def fail_after_cleanup():
            close_all()
            raise RuntimeError("destroy failed")

        with patch.object(_cudss, "close_all", side_effect=fail_after_cleanup):
            with pytest.warns(RuntimeWarning, match="cuDSS cleanup failed.*destroy failed") as warnings:
                ti.reset()
        assert len(warnings) == 1
        assert old.prog is None and impl.get_runtime().prog is None
        s.close()
    elif group == "reset":
        stale = ti.field(ti.f64, shape=4)
        stale_rhs = ti.field(ti.f64, shape=2)
        stale.fill(1.)
        assert analyse() == factor() == 0
        if cuda:
            assert s._backend.release.alive
        other, _ = _dense(np.eye(2))
        with pytest.raises(ValueError, match="original failure"), other:
            ti.reset()
            raise ValueError("original failure")
        if cuda:
            assert not s._backend.release.alive and not other._backend.release.alive
        other.close()
        invalid_calls(solve, s.diagnostics)
        s.close()
        s.close()
        ti.init(arch=backend, enable_fallback=False, offline_cache=False)
        invalid_calls(solve, lambda: sparse.DirectSolver(ptr, cols, n=2))
        fresh, values = _dense(np.eye(2))
        invalid_calls(lambda: fresh.analyse(v))
        invalid_calls(lambda: fresh.analyse(stale))
        ref = weakref.ref(s)
        del s
        gc.collect()
        assert ref() is None
        assert fresh.analyse(values) == fresh.factorise(values) == 0
        y = _array([0, 0])
        invalid_calls(lambda: fresh.solve(b, y), lambda: fresh.solve(y, x))
        invalid_calls(lambda: fresh.solve(stale_rhs, y), lambda: fresh.solve(y, stale_rhs))
        assert fresh.diagnostics()["state"] == "factorised"
        assert fresh.solve(_array([2, 8]), y) == 0
        np.testing.assert_array_equal(y.to_numpy(), [2, 8])
    elif group == "agreement":
        a = np.array([[2., 1., 0.], [0., 3., 1.], [-2., 0., 4.]])

        def result():
            solver, values = _dense(a)
            with solver:
                assert solver.analyse(values) == solver.factorise(values) == 0
                out = _array(np.zeros(3))
                assert solver.solve(_array([1., 2., 3.]), out) == 0
                return out.to_numpy()

        gpu = result()
        ti.reset()
        ti.init(arch=ti.cpu, enable_fallback=False, offline_cache=False)
        np.testing.assert_allclose(gpu, result(), rtol=1e-14, atol=1e-14)
    elif group == "exit":
        with patch.object(s._backend, "close", side_effect=RuntimeError("cleanup failure")):
            with pytest.raises(ValueError, match="original failure"), s:
                raise ValueError("original failure")
        assert s.diagnostics()["state"] == "closed"
    elif group == "broken":
        assert analyse() == 0
        with patch.object(s._backend, "factorise", side_effect=TaichiRuntimeError("backend error")):
            invalid_calls(factor)
        assert s.diagnostics()["state"] == "broken"
        invalid_calls(analyse, factor, update, solve)
        s.close()
    else:
        raise AssertionError(group)


@pytest.mark.parametrize(
    "group", ["order", "singular", "zero_pivots", "nonfinite", "interrupt", "pattern",
              "operands", "context", "reset", "reset_failure", "exit", "broken"]
)
@pytest.mark.parametrize("arch", [ti.cpu, ti.cuda])
def test_misuse(group, arch):
    if arch not in test_utils.expected_archs():
        pytest.skip(f"{arch} disabled")
    if arch == ti.cuda:
        _require_cudss()
    _run_child(group, arch == ti.cuda)


def test_cuda_cpu_agreement():
    if not {ti.cpu, ti.cuda}.issubset(test_utils.expected_archs()):
        pytest.skip("Requires both CPU and CUDA")
    _require_cudss()
    _run_child("agreement", True)


def _run_child(group, cuda):
    child = multiprocessing.get_context("spawn").Process(target=_misuse, args=(group, cuda))
    child.start()
    child.join(timeout=180)
    if child.is_alive():
        child.kill()
        child.join()
        pytest.fail(f"{group} timed out")
    assert child.exitcode == 0, group


def _random_csr(rng, n, density, empty_rows=(), zero_fraction=0.3):
    mask = rng.random((n, n)) < density
    mask[list(empty_rows)] = False
    ptr = np.concatenate([[0], np.cumsum(mask.sum(axis=1))]).astype(np.int32)
    cols = np.nonzero(mask)[1].astype(np.int32)
    values = rng.normal(size=len(cols))
    values[rng.random(len(cols)) < zero_fraction] = 0
    return ptr, cols, values


def _refreshed(ptr, cols, first, second, bulk):
    matrix = impl.get_runtime().prog.create_sparse_matrix(len(ptr) - 1, len(ptr) - 1, ti.f64, "col_major")
    with patch.object(_direct, "_SCATTER", bulk):
        matrix, slots, _ = _direct._refresh_csc_values(matrix, ptr, cols, _array(first), None)
        matrix, slots, path = _direct._refresh_csc_values(matrix, ptr, cols, _array(second), slots)
    return matrix, slots, path


def _stored(matrix, path):
    """Eigen's stored entry count and coordinates, explicit zeros included."""
    matrix.mmwrite(str(path))
    lines = path.read_text().splitlines()
    return int(lines[2].split()[2]), [tuple(int(v) - 1 for v in line.split()[:2]) for line in lines[3:]]


def _csc_coordinates(ptr, cols):
    rows = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    return sorted(zip(rows.tolist(), cols.tolist()), key=lambda rc: (rc[1], rc[0]))


def _needs_scatter():
    if not _direct._SCATTER:
        pytest.skip("this binary has no set_value_map")


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("case", ["unsymmetric", "empty_rows", "zeros", "one", "one_zero"])
def test_bulk_refresh_matches_per_entry(case, tmp_path):
    _needs_scatter()
    rng = np.random.default_rng(["unsymmetric", "empty_rows", "zeros", "one", "one_zero"].index(case))
    if case == "one":
        ptr, cols, first, second = np.array([0, 1], np.int32), np.array([0], np.int32), [0.], [3.5]
    elif case == "one_zero":
        ptr, cols, first, second = np.array([0, 1], np.int32), np.array([0], np.int32), [2.], [0.]
    else:
        n = 37
        empty = (0, 11, n - 1) if case == "empty_rows" else ()
        ptr, cols, first = _random_csr(rng, n, 0.15, empty)
        second = rng.normal(size=len(cols))
        if case == "zeros":
            second[rng.random(len(cols)) < 0.5] = 0
        if case == "unsymmetric":
            dense = np.zeros((n, n), bool)
            dense[np.repeat(np.arange(n), np.diff(ptr)), cols] = True
            assert (dense != dense.T).any()
    second = np.asarray(second, np.float64)
    bulk, _, bulk_path = _refreshed(ptr, cols, first, second, True)
    single, _, single_path = _refreshed(ptr, cols, first, second, False)
    assert (bulk_path, single_path) == ("bulk", "per_entry")
    expected = _csc_coordinates(ptr, cols)
    assert _stored(bulk, tmp_path / "bulk.mtx") == _stored(single, tmp_path / "single.mtx") == (len(cols), expected)
    rows = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    for row, col, value in zip(rows.tolist(), cols.tolist(), second.tolist()):
        assert bulk.get_element(row, col) == single.get_element(row, col) == value


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("bulk", [False, True])
def test_solver_refresh_path(bulk):
    if bulk:
        _needs_scatter()
    a = np.array([[4., 1., 0.], [0., 3., 2.], [1., 0., 5.]])
    rhs = np.array([1., 2., 3.])
    path = "bulk" if bulk else "per_entry"
    with patch.object(_direct, "_SCATTER", bulk):
        solver, values = _dense(a)
        with solver:
            b, x = _array(rhs), _array(np.zeros(3))
            assert solver.analyse(values) == 0
            assert solver._backend.refresh_path == "per_entry"
            assert solver.factorise(values) == 0 and solver._backend.refresh_path == path
            assert solver.solve(b, x) == 0
            np.testing.assert_allclose(x.to_numpy(), np.linalg.solve(a, rhs), rtol=1e-14)
            changed = _array(np.ravel(a * 2))
            assert solver.refactorise(changed) == 0 and solver._backend.refresh_path == path
            assert solver.solve(b, x) == 0
            np.testing.assert_allclose(x.to_numpy(), np.linalg.solve(2 * a, rhs), rtol=1e-14)


@test_utils.test(arch=ti.cpu)
def test_repeated_bulk_refresh_keeps_pattern_and_memory(tmp_path):
    """Detects memory kept across refreshes, such as a leaked copy per call.

    No native allocation counter is available, so this compares peak RSS:
    an allocation freed within the call, or growth below the earlier peak,
    is invisible here. The C++ refresh itself has no allocating call.
    """
    _needs_scatter()
    resource = pytest.importorskip("resource")
    rng = np.random.default_rng(11)
    ptr, cols, first = _random_csr(rng, 2000, 0.1)
    nnz = len(cols)
    matrix = impl.get_runtime().prog.create_sparse_matrix(2000, 2000, ti.f64, "col_major")
    matrix, slots, _ = _direct._refresh_csc_values(matrix, ptr, cols, _array(first), None)
    before = _stored(matrix, tmp_path / "before.mtx")
    updates = [rng.normal(size=nnz), np.zeros(nnz)]
    arrays = [_array(u) for u in updates]
    for values in arrays:
        assert _direct._refresh_csc_values(matrix, ptr, cols, values, slots)[0] is matrix
    unit = 1 if sys.platform == "darwin" else 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    for k in range(200):
        refreshed, cached, path = _direct._refresh_csc_values(matrix, ptr, cols, arrays[k % 2], slots)
        assert refreshed is matrix and cached is slots and path == "bulk"
    growth = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit - peak
    # 200 leaked copies of the values would add 200 * 8 * nnz bytes.
    assert growth < 2 * nnz
    assert _stored(matrix, tmp_path / "after.mtx") == before
    rows = np.repeat(np.arange(2000), np.diff(ptr))
    for slot in rng.integers(0, nnz, 50).tolist():
        assert matrix.get_element(int(rows[slot]), int(cols[slot])) == updates[1][slot]


def _compressed(prog, dtype, storage, entries):
    """A compressed Eigen matrix holding entries [(row, col, value)]."""
    matrix = prog.create_sparse_matrix(2, 2, dtype, storage)
    for row, col, value in entries:
        matrix.set_element(row, col, value)
    return type(matrix)(matrix)


_ENTRIES = [(0, 0, 1.), (0, 1, 2.), (1, 1, 3.)]


def _read(matrix):
    return [matrix.get_element(row, col) for row, col, _ in _ENTRIES]


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("storage", ["col_major", "row_major"])
def test_value_map_types_and_storage(dtype, storage):
    _needs_scatter()
    prog = impl.get_runtime().prog
    matrix = _compressed(prog, dtype, storage, _ENTRIES)
    # Eigen stores (0, 0), (0, 1), (1, 1) as 0, 1, 2 in both orders here;
    # a reversed source order makes the map nontrivial.
    offsets = np.array([2, 1, 0], np.int32)
    matrix.set_value_map(offsets)
    offsets[:] = 0  # the matrix keeps its own copy
    matrix.scatter_values(prog, _array([6., 5., 4.], dtype).arr)
    assert _read(matrix) == [4., 5., 6.]


@test_utils.test(arch=ti.cpu)
def test_value_map_on_an_empty_matrix():
    _needs_scatter()
    matrix = impl.get_runtime().prog.create_sparse_matrix(3, 3, ti.f64, "col_major")
    matrix.set_value_map(np.empty(0, np.int32))


def _value_map_child(group):
    ti.init(arch=ti.cpu, enable_fallback=False, offline_cache=False)
    prog = impl.get_runtime().prog
    matrix = _compressed(prog, ti.f64, "col_major", _ENTRIES)
    offsets = np.arange(3, dtype=np.int32)
    good = _array([4., 5., 6.])

    def rejected(error, call, *args):
        with pytest.raises(error):
            call(*args)
        assert _read(matrix) == [1., 2., 3.]

    if group == "map":
        unaligned = np.zeros(13, np.uint8)[1:].view(np.int32)
        assert unaligned.flags.c_contiguous and not unaligned.flags.aligned
        for mapping in (offsets[:2].copy(), np.append(offsets, 0).astype(np.int32),
                        np.array([0, 1, 3], np.int32), np.array([0, -1, 2], np.int32),
                        np.array([0, 1, 2**31 - 1], np.int32), np.array([0, 1, 1], np.int32),
                        offsets.reshape(1, 3), unaligned):
            rejected(ValueError, matrix.set_value_map, mapping)
        for mapping in (offsets.astype(np.int64), np.repeat(offsets, 2)[::2], offsets.tolist(), None):
            rejected(TypeError, matrix.set_value_map, mapping)
        # No map is set yet.
        rejected(ValueError, matrix.scatter_values, prog, good.arr)
        loose = prog.create_sparse_matrix(2, 2, ti.f64, "col_major")
        for row, col, value in _ENTRIES:
            loose.set_element(row, col, value)
        with pytest.raises(ValueError, match="compressed"):
            loose.set_value_map(offsets)
        matrix.set_value_map(offsets)
        # A rejected map keeps the previous one.
        rejected(ValueError, matrix.set_value_map, np.array([0, 0, 0], np.int32))
    elif group == "values":
        matrix.set_value_map(offsets)
        for values in (_array([4., 5.]), _array([4., 5., 6., 7.]), _array([4., 5., 6.], ti.f32),
                       _array([[4., 5., 6.]])):
            rejected(ValueError, matrix.scatter_values, prog, values.arr)
        rejected(ValueError, matrix.scatter_values, prog, None)
        rejected(ValueError, matrix.scatter_values, None, good.arr)
        single = _compressed(prog, ti.f32, "col_major", _ENTRIES)
        single.set_value_map(offsets)
        with pytest.raises(ValueError):
            single.scatter_values(prog, good.arr)
        assert _read(single) == [1., 2., 3.]
        # In-place addition can change the pattern and clears the map.
        twice = _compressed(prog, ti.f64, "col_major", _ENTRIES)
        twice.set_value_map(offsets)
        twice += matrix
        with pytest.raises(ValueError, match="value map"):
            twice.scatter_values(prog, good.arr)
    elif group == "expired":
        matrix.set_value_map(offsets)
        doomed = _array([4., 5., 6.])
        handle = doomed.arr
        del doomed
        gc.collect()
        rejected(ValueError, matrix.scatter_values, prog, handle)
    elif group == "foreign":
        # Keeping the old program alive keeps its ndarray at its address, so
        # the new program cannot reuse that address.
        old_prog, handle = prog, good.arr
        ti.reset()
        ti.init(arch=ti.cpu, enable_fallback=False, offline_cache=False)
        prog = impl.get_runtime().prog
        assert prog is not old_prog
        matrix = _compressed(prog, ti.f64, "col_major", _ENTRIES)
        matrix.set_value_map(offsets)
        rejected(ValueError, matrix.scatter_values, prog, handle)
        # The finalized program no longer vouches for its own ndarray.
        rejected(ValueError, matrix.scatter_values, old_prog, handle)
        good = _array([4., 5., 6.])
    else:
        raise AssertionError(group)
    matrix.set_value_map(offsets)
    matrix.scatter_values(prog, good.arr)
    assert _read(matrix) == [4., 5., 6.]


@pytest.mark.parametrize("group", ["map", "values", "expired", "foreign"])
def test_value_map_rejects_bad_operands(group):
    if ti.cpu not in test_utils.expected_archs():
        pytest.skip("CPU backend disabled")
    if not _direct._SCATTER:
        pytest.skip("this binary has no set_value_map")
    child = multiprocessing.get_context("spawn").Process(target=_value_map_child, args=(group,))
    child.start()
    child.join(timeout=180)
    if child.is_alive():
        child.kill()
        child.join()
        pytest.fail(f"{group} timed out")
    assert child.exitcode == 0, group


@test_utils.test(arch=ti.cpu)
def test_refresh_cost_at_a_million_nonzeros():
    _needs_scatter()
    n = 100_000
    shifts = np.array([0, 1, 7, 50, 333, 1000, 4000, 20000, 50000, 77777])
    cols = np.sort((np.arange(n)[:, None] + shifts) % n, axis=1).ravel().astype(np.int32)
    ptr = (np.arange(n + 1) * len(shifts)).astype(np.int32)
    nnz = len(cols)
    rng = np.random.default_rng(5)
    matrix = impl.get_runtime().prog.create_sparse_matrix(n, n, ti.f64, "col_major")
    start = time.perf_counter()
    matrix, slots, _ = _direct._refresh_csc_values(matrix, ptr, cols, _array(rng.normal(size=nnz)), None)
    insert = time.perf_counter() - start
    host = rng.normal(size=nnz)
    values = _array(host)
    bulk = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        assert _direct._refresh_csc_values(matrix, ptr, cols, values, slots)[2] == "bulk"
        bulk = min(bulk, time.perf_counter() - start)
    with patch.object(_direct, "_SCATTER", False):
        start = time.perf_counter()
        assert _direct._refresh_csc_values(matrix, ptr, cols, values, slots)[2] == "per_entry"
        single = time.perf_counter() - start
    print(f"\nrefresh at {nnz} nonzeros: bulk {bulk * 1e3:.2f} ms, per-entry {single * 1e3:.0f} ms, "
          f"first insertion {insert * 1e3:.0f} ms")
    assert bulk < single
    rows = np.repeat(np.arange(n), np.diff(ptr))
    for slot in rng.integers(0, nnz, 20).tolist():
        assert matrix.get_element(int(rows[slot]), int(cols[slot])) == host[slot]


def test_cudss_info_reset(monkeypatch):
    # Model sticky INFO independently of NPIVOTS on both numeric paths.
    backend = object.__new__(_cudss.CuDSS)
    backend.handle, backend.data, backend.matrix = object(), object(), object()
    backend.kind, backend.nnz, backend.diag = "general", 1, {}
    backend.lib = Mock()
    info = 68

    def reset(handle, data, key, ptr, size):
        nonlocal info
        assert (handle, data) == (backend.handle, backend.data)
        assert key == _cudss._ENUM["CUDSS_DATA_INFO"] and size == 4
        info = ptr._obj.value
        return 0

    def verify_reset(phase):
        nonlocal info
        assert info == 0
        if inject_error:
            info = 68

    backend.lib.cudssDataSet.side_effect = reset
    backend.lib.cudssMatrixSetValues.return_value = 0
    backend._read = lambda key, value: info if key == "CUDSS_DATA_INFO" else 0
    monkeypatch.setattr(_cudss, "_address", lambda values: 1)
    with patch.object(impl, "get_runtime"), patch.object(backend, "_execute", side_effect=verify_reset):
        inject_error = True
        assert backend.factorise(None) == 19
        assert backend.diag["info"] == 68 and backend.diag["npivots"] == 0
        inject_error = False
        assert backend.factorise(None) == 0
        info = 68
        assert backend.refactorise(None) == 0
        assert backend.diag["info"] == 0
    assert backend.lib.cudssDataSet.call_count == 3


def test_cudss_discovery(monkeypatch):
    _cudss._load_library.cache_clear()
    monkeypatch.delenv("TI_CUDSS_LIBRARY", raising=False)
    spec = Mock(submodule_search_locations=["/wheel"])
    with patch.object(_cudss.importlib.util, "find_spec", return_value=spec), patch.object(
        _cudss, "_open", side_effect=OSError("absent")
    ) as load:
        with pytest.raises(TaichiRuntimeError, match="nvidia-cudss-cu13"):
            _cudss._load()
        assert [args[0][0] for args in load.call_args_list] == ["/wheel/cu13/lib/libcudss.so.1", "libcudss.so.1"]
        load.reset_mock()
        monkeypatch.setenv("TI_CUDSS_LIBRARY", "/bad")
        with pytest.raises(TaichiRuntimeError, match="/bad"):
            _cudss._load()
        load.assert_called_once_with("/bad")


def test_cudss_local_preload(tmp_path):
    path = str(tmp_path / "libcudss.so.1")
    missing = OSError("missing dependency")
    with patch.object(_cudss.ct, "CDLL", side_effect=missing) as load, pytest.raises(OSError):
        _cudss._open(path)
    load.assert_called_once_with(path, mode=_cudss.ct.RTLD_LOCAL)

    blas = tmp_path / "libcublas.so.13"
    blas.touch()
    (tmp_path / "libcudss.so.1").touch()
    lib = Mock()
    with patch.object(_cudss.ct, "CDLL", side_effect=[missing, Mock(), Mock(), lib]) as load:
        assert _cudss._open(path) is lib
    assert [call.args[0] for call in load.call_args_list] == [path, str(blas), "libnvrtc.so.13", path]
    assert all(call.kwargs["mode"] == _cudss.ct.RTLD_LOCAL for call in load.call_args_list)


def test_cudss_abi(monkeypatch):
    monkeypatch.setenv("TI_CUDSS_LIBRARY", "/test")
    lib = Mock(spec=list(_cudss._SIGNATURES))

    def prop(key, out):
        out._obj.value = (1, 1, 0)[key]
        return 0

    lib.cudssGetProperty.side_effect = prop
    with patch.object(_cudss, "_open", return_value=lib):
        with pytest.raises(TaichiRuntimeError, match="1.0.x"):
            _cudss._load()
        del lib.cudssExecute
        with pytest.raises(TaichiRuntimeError, match="cudssExecute"):
            _cudss._load()


def test_cudss_cache(monkeypatch):
    monkeypatch.setenv("TI_CUDSS_LIBRARY", "/cached")
    lib = Mock()

    def prop(key, out):
        out._obj.value = (1, 0, 1)[key]
        return 0

    lib.cudssGetProperty.side_effect = prop
    try:
        with patch.object(_cudss, "_open", return_value=lib) as load:
            assert _cudss._load() == _cudss._load() == (lib, (1, 0, 1), "/cached")
            load.assert_called_once_with("/cached")
    finally:
        _cudss._load_library.cache_clear()


def _scaled_system():
    """Three displacements per node on a 20-cubed grid with 26 neighbours."""
    sp = pytest.importorskip("scipy.sparse")
    n = 20
    nodes = np.arange(n**3).reshape(n, n, n)
    size = 3 * nodes.size
    rows, cols, data = [], [], []

    def block(p, q, matrix):
        for i, j in zip(*np.nonzero(matrix)):
            rows.append(3 * p + i)
            cols.append(3 * q + j)
            data.append(np.full(p.shape, matrix[i, j]))

    for offset in np.ndindex(3, 3, 3):
        d = np.array(offset) - 1
        if tuple(d) <= (0, 0, 0):
            continue
        length2 = d @ d
        k = (np.outer(d, d) / length2 + 0.1 * np.eye(3)) / length2
        p = nodes[tuple(slice(max(0, -v), n - max(0, v)) for v in d)].ravel()
        q = nodes[tuple(slice(max(0, v), n - max(0, -v)) for v in d)].ravel()
        block(p, p, k)
        block(q, q, k)
        block(p, q, -k)
        block(q, p, -k)
    block(nodes.ravel(), nodes.ravel(), 0.05 * np.eye(3))
    a = sp.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols)))).tocsr()
    a = (a + a.T) * 0.5
    a.sort_indices()
    row = np.repeat(np.arange(size), np.diff(a.indptr))
    diagonal = np.flatnonzero(row == a.indices)
    rng = np.random.default_rng(2024)
    gamma = np.where(rng.random(size) < 0.15, 1., 0.1)
    first = rng.choice(size, 6, replace=False)
    second = rng.choice(np.setdiff1d(np.arange(size), first), 6, replace=False)

    def perturb(seed, small):
        g = np.random.default_rng(seed).uniform(-1, 1, a.nnz)
        g[diagonal] = 0
        values = a.data + gamma[row] * g * abs(a.data)
        values[diagonal[small]] = 1e-10 * np.median(a.data[diagonal])
        return values

    updated = perturb(2026, second)
    a.data = perturb(2025, first)
    return a, updated


@pytest.mark.run_in_serial
@test_utils.test(arch=ti.cuda, fast_math=False)
def test_cudss_refinement():
    a, updated = _scaled_system()
    n = a.shape[0]
    assert n == 24000
    rng = np.random.default_rng(777)
    rhs = [a @ rng.standard_normal(n), rng.standard_normal(n)]
    ptr, cols = _array(a.indptr, ti.i32), _array(a.indices, ti.i32)
    values, other, x = _array(a.data), _array(updated), _array(np.zeros(n))
    for steps in (1, 0):
        with patch.object(_cudss, "_IR_STEPS", steps), sparse.DirectSolver(ptr, cols, n=n) as solver:
            assert solver.analyse(values) == solver.factorise(values) == 0
            assert solver.solve(_array(rhs[0]), x) == 0
            assert solver.refactorise(other) == 0
            statuses = [solver.solve(_array(b), x) for b in rhs]
            if steps:
                assert statuses == [0, 0]
                assert solver.diagnostics()["eta"] <= 4e-14
            else:
                assert 23 in statuses


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_direct_field_combinations():
    a = np.diag(np.arange(2., 8.)) + np.eye(6, k=1)
    rhs = np.arange(1., 7.)

    def operands(data):
        flat = data.ravel()
        scalar = ti.field(ti.f64, shape=(2, flat.size // 2))
        vector = ti.Vector.field(3, ti.f64, shape=flat.size // 3)
        matrix = ti.Matrix.field(2, 3, ti.f64, shape=flat.size // 6)
        scalar.from_numpy(flat.reshape(2, -1))
        vector.from_numpy(flat.reshape(-1, 3))
        matrix.from_numpy(flat.reshape(-1, 2, 3))
        return _array(flat), scalar, vector, matrix

    expected = np.linalg.solve(a, rhs)
    matrices, inputs, outputs = operands(a), operands(rhs), operands(rhs)
    solver, _ = _dense(a)
    with solver:
        reference = None
        for values in matrices:
            assert solver.analyse(values) == solver.factorise(values) == 0
            for b in inputs:
                for x in outputs:
                    x.fill(-93)
                    assert solver.solve(b, x) == 0
                    actual = x.to_numpy().ravel()
                    if reference is None:
                        reference = actual
                    assert _eta(a, actual, rhs) <= 4e-14
                    for target in (expected, reference):
                        scale = np.linalg.norm(a, np.inf) * np.linalg.norm(actual, np.inf) + np.linalg.norm(rhs, np.inf)
                        # Each solution contributes its own residual to the difference.
                        bound = 4e-14 * scale + np.linalg.norm(rhs - a @ target, np.inf)
                        assert np.linalg.norm(a @ actual - a @ target, np.inf) <= bound


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("kind", ["general", "symmetric"])
def test_explicit_zero_row(field, kind):
    _check_explicit_zero_row(field, kind)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("kind", ["general", "symmetric"])
def test_explicit_zero_row_fast_math(field, kind):
    _check_explicit_zero_row(field, kind)


def _check_explicit_zero_row(field, kind):
    n = 40
    pattern = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= 2
    pattern[0, 2] = pattern[2, 0] = False
    rows, cols = np.nonzero(pattern)
    assert len(cols) == 192
    ptr = np.r_[0, pattern.sum(axis=1).cumsum()]
    good = np.where(rows == cols, 8., -1.)
    if kind == "general":
        good[rows < cols] = 0.5
        good[rows == 0] = [1., -1.]
    bad = good.copy()
    bad[rows == 17] = 0
    if kind == "symmetric":
        bad[cols == 17] = 0
    values = ti.field(ti.f64, shape=len(cols)) if field else ti.ndarray(ti.f64, shape=len(cols))
    with sparse.DirectSolver(_array(ptr, ti.i32), _array(cols, ti.i32), n=n, matrix_type=kind) as solver:
        values.from_numpy(bad)
        assert solver.analyse(values) == 19
        assert solver.diagnostics()["state"] == "new"
        b, x = _array(np.ones(n)), _array(np.full(n, -93.))
        nonfinite = bad.copy()
        nonfinite[0] = np.nan
        for phase in (solver.factorise, solver.refactorise):
            values.from_numpy(good)
            assert solver.analyse(values) == solver.factorise(values) == 0
            values.from_numpy(bad)
            assert phase(values) == 19
            diag = solver.diagnostics()
            assert diag["state"] == "failed"
            if solver._cuda:
                for key in ("info", "npivots", "inertia", "lu_nnz"):
                    assert diag[key] is None
            with pytest.raises(TaichiRuntimeError):
                solver.solve(b, x)
            with pytest.raises(TaichiRuntimeError):
                solver.refactorise(values)
            np.testing.assert_array_equal(x.to_numpy(), np.full(n, -93.))
            values.from_numpy(good)
            assert solver.analyse(values) == solver.factorise(values) == 0
            values.from_numpy(nonfinite)
            assert phase(values) == 2
        assert solver.analyse(values) == 2
        values.from_numpy(good)
        assert solver.analyse(values) == solver.factorise(values) == 0


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_direct_field_refactor():
    values = ti.field(ti.f64, shape=6)
    b = ti.Vector.field(3, ti.f64, shape=2)
    x = ti.field(ti.f64, shape=6)
    b.from_numpy(np.arange(1., 7.).reshape(2, 3))

    @ti.kernel
    def rewrite(scale: ti.f64):
        for i in values:
            values[i] = scale * (i + 1)

    with sparse.DirectSolver(_array(range(7), ti.i32), _array(range(6), ti.i32), n=6) as solver:
        rewrite(1.)
        assert solver.analyse(values) == solver.factorise(values) == 0
        with pytest.raises(FieldLayoutError, match="disjoint"):
            solver.solve(b, b)
        with pytest.raises(FieldLayoutError, match="overwrite"):
            solver.solve(b, values)
        assert solver.solve(b, x) == 0
        np.testing.assert_allclose(x.to_numpy(), np.ones(6), rtol=1e-14)
        addresses = [ti.nw.device_buffer(field).ptr for field in (values, b, x)]
        rewrite(2.)
        x.fill(-93)
        backend = solver._backend
        seen = []
        host_vector = _direct._host_vector

        def borrow(view):
            data = host_vector(view)
            seen.append(data.ctypes.data)
            return data

        with patch.object(_direct, "_host_vector", side_effect=borrow), patch.object(
            _cudss, "_call", wraps=_cudss._call
        ) as calls:
            assert solver.refactorise(values) == 0
            with patch.object(impl, "ndarray", side_effect=AssertionError("temporary ndarray")), patch.object(
                _direct.ScalarNdarray, "to_numpy", side_effect=AssertionError("host staging")
            ):
                assert solver.solve(b, x) == 0
        if solver._cuda:
            # All three cuDSS descriptors already exist after the first solve.
            bindings = [(args[1], args[2]) for args, _ in calls.call_args_list
                        if args[0] is backend.lib.cudssMatrixSetValues]
            values_ptr, b_ptr, x_ptr = addresses
            assert bindings == [(backend.matrix, values_ptr), (backend.x, x_ptr), (backend.b, b_ptr)]
            assert not seen
        else:
            assert backend.refresh_path == "bulk"
            assert sorted(seen) == sorted(addresses)
        assert ti.nw.device_buffer(x).ptr == addresses[2]
        np.testing.assert_allclose(x.to_numpy(), np.full(6, .5), rtol=1e-14)


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_direct_destroyed_values():
    builder = ti.FieldsBuilder()
    values = ti.field(ti.f64)
    builder.dense(ti.i, 4).place(values)
    tree = builder.finalize()
    values.from_numpy(np.eye(2).ravel())
    solver, replacement = _dense(2 * np.eye(2))
    b, x = _array([2, 8]), _array([-93, -93])
    with solver:
        assert solver.analyse(values) == solver.factorise(values) == 0
        tree.destroy()
        with pytest.raises(FieldLayoutError, match="values"):
            solver.solve(b, x)
        assert solver.diagnostics()["state"] == "factorised"
        np.testing.assert_array_equal(x.to_numpy(), [-93, -93])
        assert solver.refactorise(replacement) == solver.solve(b, x) == 0
        np.testing.assert_allclose(x.to_numpy(), [1, 4], rtol=1e-14)


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_direct_field_layouts():
    first, second = ti.field(ti.f64), ti.field(ti.f64)
    ti.root.dense(ti.i, 6).place(first, second)
    blocked = ti.field(ti.f64)
    ti.root.dense(ti.i, 2).dense(ti.i, 3).place(blocked)
    sparse_field = ti.field(ti.f64)
    ti.root.pointer(ti.i, 2).dense(ti.i, 3).place(sparse_field)
    single = ti.field(ti.f32, shape=6)
    invalid = (
        first, second, blocked, sparse_field,
        ti.field(ti.f64, shape=6, offset=1),
        ti.field(ti.f64, shape=5),
        ti.field(ti.i32, shape=6),
        ti.Vector.field(3, ti.f64, shape=2, layout=ti.Layout.SOA),
        ti.Matrix.field(2, 3, ti.f64, shape=1, layout=ti.Layout.SOA),
    )
    with sparse.DirectSolver(_array(range(7), ti.i32), _array(range(6), ti.i32), n=6) as solver:
        for bad in invalid:
            with pytest.raises(FieldLayoutError):
                solver.analyse(bad)
        with pytest.raises(TypeError, match="f32"):
            solver.analyse(single)
        unplaced = ti.field(ti.f64)
        with pytest.raises(FieldLayoutError):
            solver.analyse(unplaced)
        ti.root.dense(ti.i, 6).place(unplaced)
        unplaced.fill(1.)
        assert solver.analyse(unplaced) == 0


@test_utils.test(arch=ti.cpu)
def test_distributed_arguments():
    with pytest.raises(TypeError, match="go together.*mpiexec"):
        sparse.DirectSolver(None, None, n=2, rows=(0, 2))
    with pytest.raises(TaichiSyntaxError, match="need CUDA"):
        sparse.DirectSolver(None, None, n=2, rows=(0, 2), comm_layer="missing",
                            comm_host=1, comm_device=2, reduce_max=list)
    with pytest.raises(TaichiRuntimeError, match="communication layer"):
        _cudss.Distribution("/missing/libcudss_layer.so", 1, 2)
    d = Mock(size=2, rank=0, rows=(0, 2))
    for start in (1, 3):
        with pytest.raises(ValueError, match="overlapping"):
            _direct._partition(lambda v: v[:8] + [start, 4, 4, 2, 0, *v[5:8]],
                               d, 4, 2, False, "general", True, 0.)


@test_utils.test(arch=ti.cpu)
def test_distributed_gate():
    def peer(v):
        return [*v[:3], max(v[3], 2), 5., 2., 10.]

    with _direct._gate(peer, 0, "factorise") as result:
        result[0] = 23
    assert result == [19, 5., 2., 10.]
    with _direct._gate(peer, 0, "analyse") as result:
        result[0] = 2
    assert result[0] == 2
    solver = Mock(_anorm=5., _check=True, _tol=0.1)
    assert _direct.DirectSolver._error(solver, *result[1:]) == 23
    assert solver._eta == 0.25
    with pytest.raises(TaichiRuntimeError, match="rank 1"):
        with _direct._gate(lambda v: [*v[:2], 2, *v[3:]], 0, "solve"):
            pass
    with pytest.raises(TaichiRuntimeError, match="mismatched"):
        with _direct._gate(lambda v: [9, *v[1:]], 0, "solve"):
            pass


@test_utils.test(arch=ti.cpu, fast_math=False)
@pytest.mark.parametrize("blocks", [2, 4])
def test_distributed_residual(blocks):
    a = np.diag([4.] * 12) + np.eye(12, k=1) + np.eye(12, k=-1)
    x = np.arange(12, dtype=float)
    b = a @ x + np.arange(12) % 3
    for start in range(0, 12, 12 // blocks):
        stop = start + 12 // blocks
        local = a[start:stop]
        _, cols = np.nonzero(local)
        ptr = np.r_[0, np.cumsum(np.count_nonzero(local, axis=1))]
        lo, hi = _direct._column_hull((start, stop), cols)
        assert (lo, hi) == (max(0, start - 1), min(12, stop + 1))
        norms = ti.ndarray(ti.f64, 3)
        out = ti.ndarray(ti.f64, stop - start)
        _direct._owned_residual(_array(ptr, ti.i32), _array(cols, ti.i32),
                                _array(local[local != 0]), _array(b[start:stop]), out,
                                _array(x[lo:hi]), lo, start - lo, norms, True)
        np.testing.assert_array_equal(out.to_numpy(), x[start:stop])
        np.testing.assert_array_equal(norms.to_numpy(), [2, stop - 1, b[start:stop].max()])


@test_utils.test(arch=ti.cpu)
def test_distributed_automatic_release():
    solver = object.__new__(_direct._Distributed)
    solver._backend = Mock()
    destroy = Mock(return_value=0)
    solver._backend.local = [(destroy, 42)]
    solver._warning = weakref.finalize(solver, _direct._release_local, solver._backend.local)
    _cudss._distributed.add(solver)
    with pytest.warns(ResourceWarning, match=r"close\(\)"):
        _cudss.close_all()
    solver.close()
    assert solver._state == "closed"
    destroy.assert_called_once_with(42)
    solver._backend.stack.close.assert_not_called()
    solver._backend.close.assert_not_called()


@pytest.mark.parametrize("phase", ["solve", "close", "user"])
def test_distributed_local_exit(phase):
    solver = object.__new__(_direct._Distributed)
    solver._state = "new"
    solver._d = Mock(rank=0)
    solver._backend = Mock()
    solver._warning = weakref.finalize(solver, _direct._release_local, [])
    solver._reduce = reduce = Mock(side_effect=lambda v: [9, *v[1:]])
    solver._guard = Mock()
    with pytest.warns(ResourceWarning):
        if phase == "user":
            solver.__exit__(ValueError, ValueError(), None)
        else:
            with patch.object(impl, "get_runtime"), pytest.raises(TaichiRuntimeError, match="mismatched"):
                if phase == "close":
                    solver.close()
                else:
                    with solver._collect(phase):
                        pass
        solver.close()
    assert reduce.call_count == (0 if phase == "user" else 1)
    assert solver._state == "closed"


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_distributed_interrupt(interrupt):
    reduce = Mock(side_effect=list)
    with pytest.raises(interrupt):
        with _direct._gate(reduce, 1, "solve"):
            raise interrupt()
    assert reduce.call_args.args[0][2] == 2


@pytest.mark.parametrize("name,index", [("matrix_type", 5), ("check", 6), ("check_tol", 7)])
def test_distributed_option_agreement(name, index):
    def gather(v):
        v[8:] = [2, 4, 4, 2, 0, *v[5:8]]
        v[8 + index] = 1 - v[index]
        return v

    with pytest.raises(ValueError, match=name):
        _direct._partition(gather, Mock(size=2, rank=0, rows=(0, 2)), 4, 2, False, "general", True, 0.)


def test_direct_subclass_dispatch():
    class Custom(sparse.DirectSolver):
        def __init__(self, value):
            self.value = value

    assert Custom(42).value == 42
    with pytest.raises(TypeError, match="subclass"):
        Custom(42, rows=None)
    with pytest.raises(TypeError, match="callable"):
        sparse.DirectSolver(None, None, n=2, reduce_max=1)


@test_utils.test(arch=ti.cpu)
def test_host_threads_options():
    for value, error in ((0, ValueError), (-1, ValueError), (2**31, ValueError), (True, TypeError),
                         (2.0, TypeError), ("4", TypeError)):
        with pytest.raises(error, match="host_threads"):
            sparse.DirectSolver(None, None, n=0, host_threads=value)
        with pytest.raises(error, match="host_threads"):
            _direct._host_threads(value, True)
    for value in (1, 8, 2**31 - 1):
        _direct._host_threads(value, True)
    _direct._host_threads(None, False)
    # Eigen takes no thread count, so the CPU backend rejects the keyword.
    with pytest.raises(TaichiSyntaxError, match="host_threads needs CUDA"):
        sparse.DirectSolver(None, None, n=0, host_threads=4)
    solver = sparse.DirectSolver(_array([0], ti.i32), None, n=0, host_threads=None)
    assert "host_threads" not in solver.diagnostics()
    solver.close()


@test_utils.test(arch=ti.cpu)
def test_host_threads_distributed():
    cuda = Mock(arch=_direct._ti_core.Arch.cuda)
    keywords = dict(n=2, rows=(0, 2), comm_layer="missing", comm_host=1, comm_device=2)
    sent = []

    def alone(values):
        sent.append(list(values))
        return values

    def peer_failed(values):
        # Another rank reports a failure in the failure lane.
        sent.append(list(values))
        return [*values[:2], max(values[2], 2.), *values[3:]]

    with patch.object(_direct.impl, "current_cfg", return_value=cuda):
        # The rank given host_threads raises only after it has joined the reduction, and loads no layer.
        with patch.object(_cudss, "Distribution", side_effect=AssertionError("loaded")), pytest.raises(
            ValueError, match="one process only"
        ):
            sparse.DirectSolver(None, None, reduce_max=alone, host_threads=4, **keywords)
        assert len(sent) == 1 and sent[0][:3] == [0., 0., 1.]
        # A rank without the keyword learns of the other rank's failure from the same reduction.
        sent.clear()
        with patch.object(_cudss, "Distribution", return_value=Mock(rank=0, size=2)) as distribution, pytest.raises(
            TaichiRuntimeError, match="a rank failed in construct"
        ):
            sparse.DirectSolver(None, None, reduce_max=peer_failed, **keywords)
        assert len(sent) == 1 and sent[0][:3] == [0., 0., 0.]
        distribution.assert_called_once_with("missing", 1, 2)


def test_threading_layer_discovery(monkeypatch, tmp_path):
    monkeypatch.delenv("TI_CUDSS_THREADING_LIBRARY", raising=False)
    monkeypatch.delenv("CUDSS_THREADING_LIB", raising=False)
    with patch.object(_cudss.ct, "CDLL", side_effect=OSError("absent")) as load:
        with pytest.raises(TaichiRuntimeError, match="libcudss_mtlayer_gomp.so.1.*TI_CUDSS_THREADING_LIBRARY"):
            _cudss._threading_layer("/wheel/libcudss.so.1")
        assert [c.args[0] for c in load.call_args_list] == ["/wheel/libcudss_mtlayer_gomp.so.1",
                                                            "libcudss_mtlayer_gomp.so.1"]
        load.reset_mock()
        with pytest.raises(TaichiRuntimeError, match="absent"):
            _cudss._threading_layer("libcudss.so.1")
        assert [c.args[0] for c in load.call_args_list] == ["libcudss_mtlayer_gomp.so.1"]
        # A named layer is the only candidate; its failure is not covered by the search.
        for variable in ("CUDSS_THREADING_LIB", "TI_CUDSS_THREADING_LIBRARY"):
            load.reset_mock()
            monkeypatch.setenv(variable, "/named/" + variable)
            with pytest.raises(TaichiRuntimeError, match=variable):
                _cudss._threading_layer("/wheel/libcudss.so.1")
            load.assert_called_once_with("/named/" + variable, mode=_cudss.ct.RTLD_LOCAL)
        monkeypatch.setenv("TI_CUDSS_THREADING_LIBRARY", "")
        with pytest.raises(TaichiRuntimeError, match="TI_CUDSS_THREADING_LIBRARY is empty"):
            _cudss._threading_layer("/wheel/libcudss.so.1")
    monkeypatch.delenv("TI_CUDSS_THREADING_LIBRARY")
    with patch.object(_cudss.ct, "CDLL", return_value=Mock()):
        assert _cudss._threading_layer("/wheel/libcudss.so.1") == "/named/CUDSS_THREADING_LIB"
    # A relative name is resolved in the current directory of each construction, never reused from an earlier one.
    monkeypatch.setenv("TI_CUDSS_THREADING_LIBRARY", "lib/layer.so")
    for directory in (tmp_path, tmp_path / "other"):
        directory.mkdir(exist_ok=True)
        monkeypatch.chdir(directory)
        expected = os.path.join(os.getcwd(), "lib", "layer.so")
        with patch.object(_cudss.ct, "CDLL", return_value=Mock()) as load:
            assert _cudss._threading_layer("/wheel/libcudss.so.1") == expected
        load.assert_called_once_with(expected, mode=_cudss.ct.RTLD_LOCAL)
    monkeypatch.delenv("TI_CUDSS_THREADING_LIBRARY")
    monkeypatch.delenv("CUDSS_THREADING_LIB")
    with patch.object(_cudss.ct, "CDLL", side_effect=[OSError("absent"), Mock()]):
        assert _cudss._threading_layer("/wheel/libcudss.so.1") == "libcudss_mtlayer_gomp.so.1"


def _mock_cudss(fail=None):
    """A mock cuDSS that hands out distinct objects and records every destruction."""
    lib = Mock()
    for name in (*_cudss._SIGNATURES, *_cudss._THREADING_SIGNATURES):
        getattr(lib, name).return_value = 0
        getattr(lib, name).__name__ = name
    if fail == "missing":
        del lib.cudssSetThreadingLayer
    elif fail == "layer":
        lib.cudssSetThreadingLayer.return_value = 3
    created, destroyed, settings = [], [], []

    def create(out):
        out._obj.value = 0x1000 + len(created)
        created.append(out._obj.value)
        return 0

    def destroy(obj):
        destroyed.append(obj.value)
        return 0

    def config_set(config, key, value, size):
        settings.append((key, value._obj.value, size))
        return 5 if fail == "threads" and key == _cudss._ENUM["CUDSS_CONFIG_HOST_NTHREADS"] else 0

    lib.cudssCreate.side_effect = lib.cudssConfigCreate.side_effect = create
    lib.cudssDestroy.side_effect = lib.cudssConfigDestroy.side_effect = destroy
    lib.cudssConfigSet.side_effect = config_set
    return lib, created, destroyed, settings


def test_threading_layer_resources():
    layer = "/wheel/libcudss_mtlayer_gomp.so.1"

    def construct(lib):
        with patch.object(_cudss, "_load", return_value=(lib, (1, 0, 0), "/wheel/libcudss.so.1")), patch.object(
            _cudss, "_threading_layer", return_value=layer
        ) as find:
            backend = _cudss.CuDSS(None, None, 2, 2, "general", (None, None), host_threads=6)
        find.assert_called_once_with("/wheel/libcudss.so.1")
        return backend

    # The real release path runs; only the runtime, the stream query and the context check are replaced.
    with patch.object(_cudss.impl, "get_runtime"), patch("taichi.nw.cuda_stream", return_value=0), patch.object(
        _cudss, "_check_context"
    ):
        lib, created, destroyed, settings = _mock_cudss()
        backend = construct(lib)
        names = [c[0] for c in lib.mock_calls if c[0] in ("cudssCreate", "cudssSetThreadingLayer", "cudssSetStream",
                                                           "cudssConfigCreate", "cudssConfigSet")]
        assert names == ["cudssCreate", "cudssSetThreadingLayer", "cudssSetStream", "cudssConfigCreate",
                         "cudssConfigSet", "cudssConfigSet"]
        handle, name = lib.cudssSetThreadingLayer.call_args.args
        assert handle.value == created[0] and name == layer.encode()
        assert settings == [(_cudss._ENUM["CUDSS_CONFIG_IR_N_STEPS"], 1, 4),
                            (_cudss._ENUM["CUDSS_CONFIG_HOST_NTHREADS"], 6, 4)]
        assert backend.diag["host_threads"] == 6 and backend.diag["threading_layer"] == layer
        assert backend in _cudss._live and not destroyed
        backend.close()
        assert len(created) == 2 and destroyed == created[::-1] and backend not in _cudss._live
        # Each failure destroys every object created before it, the configuration before the handle.
        for fail, match, count in (("missing", "Missing cuDSS symbol in /wheel/libcudss.so.1.*cudssSetThreadingLayer",
                                    1), ("layer", "cudssSetThreadingLayer.*status 3", 1),
                                   ("threads", "cudssConfigSet returned status 5", 2)):
            lib, created, destroyed, settings = _mock_cudss(fail)
            with pytest.raises(TaichiRuntimeError, match=match):
                construct(lib)
            assert len(created) == count and destroyed == created[::-1], fail
            assert not any(live.lib is lib for live in _cudss._live)
        assert settings[-1][:2] == (_cudss._ENUM["CUDSS_CONFIG_HOST_NTHREADS"], 6)


@pytest.mark.run_in_serial
@test_utils.test(arch=ti.cuda, fast_math=False)
def test_cudss_host_threads():
    try:
        _cudss._threading_layer(_cudss._load()[2])
    except TaichiRuntimeError as exc:
        pytest.skip(f"cuDSS threading layer unavailable: {exc}")
    # The perturbed values are unsymmetric, so the general type.
    a, _ = _scaled_system()
    n = a.shape[0]
    rhs = np.random.default_rng(31).standard_normal(n)
    ptr, cols, values, b = _array(a.indptr, ti.i32), _array(a.indices, ti.i32), _array(a.data), _array(rhs)
    row_norm = np.asarray(abs(a).sum(axis=1)).max()
    # Solvers with different counts and one without stay live together, in both construction orders, so a
    # threaded handle created first or last cannot change the others; each round analyses all of them first.
    for order in ((None, 2, 6), (6, 2, None)):
        with ExitStack() as stack:
            solvers = [stack.enter_context(sparse.DirectSolver(ptr, cols, n=n, host_threads=t)) for t in order]
            for _ in range(2):
                for solver in solvers:
                    assert solver.analyse(values) == 0, solver.diagnostics()
                for threads, solver in zip(order, solvers):
                    x = _array(np.zeros(n))
                    assert solver.factorise(values) == 0, solver.diagnostics()
                    assert solver.solve(b, x) == 0
                    diag = solver.diagnostics()
                    assert diag["host_threads"] == threads and diag["eta"] <= 4e-14, (threads, diag)
                    assert (diag["threading_layer"] is None) == (threads is None)
                    assert diag["info"] == diag["npivots"] == 0
                    # The orderings may differ, so each solution is checked against A, not against the others.
                    x = x.to_numpy()
                    scale = row_norm * np.abs(x).max() + np.abs(rhs).max()
                    assert np.abs(a @ x - rhs).max() <= 8e-14 * scale, threads

@test_utils.test(arch=ti.cuda)
def test_cudss_host_threads_missing_layer(monkeypatch):
    monkeypatch.setenv("TI_CUDSS_THREADING_LIBRARY", "/missing/libcudss_mtlayer_gomp.so.1")
    with pytest.raises(TaichiRuntimeError, match="/missing/libcudss_mtlayer_gomp.so.1"):
        _dense([[2.0, 0.0], [0.0, 3.0]], host_threads=2)
