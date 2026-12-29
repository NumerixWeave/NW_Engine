# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
import numpy as np
import pytest

import taichi as ti
from taichi.nw import solvers as s
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check


def _exercise(dtype, order):
    fp = np.float32 if dtype == ti.f32 else np.float64
    matrix = ti.Matrix.field(order, order, dtype, shape=())
    x = ti.Vector.field(order, dtype, shape=())
    out = ti.Vector.field(order, dtype, shape=())
    ray = ti.field(dtype, shape=())

    @ti.kernel
    def project(limit: ti.i32) -> ti.i32:
        v, status = s.weighted_simplex_project(x[None], matrix[None], limit)
        out[None] = v
        return status

    @ti.kernel
    def mode(n: ti.i32, tol: dtype, limit: ti.i32) -> ti.i32:
        v, value, status = s.min_curvature_dir(matrix[None], n, tol, limit)
        out[None], ray[None] = v, value
        return status

    fixtures = [c for c in cases("weighted_simplex_project") if len(c["phi"]) == order]
    assert fixtures
    for case in fixtures:
        M = np.asarray(case["M"], dtype=fp)
        matrix[None] = M.tolist()
        x[None] = np.asarray(case["phi"], dtype=fp).tolist()
        assert project(case["limit"]) == case["status"]
        actual = out.to_numpy()
        check(dtype, actual, case["result"], [1])
        if not case["status"]:
            assert np.array_equal(actual == 0, np.asarray(case["result"], float) == 0)
            assert np.all((actual >= 0) & (actual <= 1))
            check(dtype, actual.sum(), 1, [1])

    if order == 2:
        # The masked scalar pivot lies below the direct range in either dtype.
        matrix[None] = [[2.0**(-24 if dtype == ti.f32 else -210), 0], [0, 1]]
        x[None] = [-1, 2]
        assert project(1) == s.STATUS_OK
        check(dtype, out.to_numpy(), [0, 1], [1])

        # The determinant passes, but the first quotient overflows. LU
        # accepts both pivots and neither active phase needs the correction.
        matrix[None] = [[0.5, 0], [0, 1]]
        x[None] = [-float(np.finfo(fp).max), 0]
        assert project(1) == s.STATUS_OUTSIDE_BOUNDS
        check(dtype, out.to_numpy(), [0, 0], [1])

    eps = np.finfo(fp).eps
    fixtures = [c for c in cases("min_curvature_dir") if len(c["H"]) == order]
    assert fixtures
    for case in fixtures:
        H = np.asarray(case["H"], dtype=fp)
        matrix[None] = H.tolist()
        assert mode(case["n"], eps, 64) == s.STATUS_OK
        v = out.to_numpy()
        check(dtype, v @ v, 1, [1])
        check(dtype, ray[None], case["value"], [H])
        check(dtype, v @ H @ v, ray[None], [H])
        P = np.asarray(case["projector"], float)
        if case["family"] == "near" and dtype == ti.f32:
            P[1, 1] = 1
        check(dtype, P @ v, v.astype(float), [1])
        assert np.all(v[case["n"]:] == 0)

    if order != 3:
        return
    # A row maximum below the direct range still gives an ordinary
    # equilibrated pivot. Its transfer changes the two positive fractions.
    small = 2.0**(-24 if dtype == ti.f32 else -210)
    matrix[None] = [[small, 0, 0], [small, 1, 0], [0, 0, 1]]
    x[None] = [-1, 2, 3]
    assert project(1) == s.STATUS_OK
    check(dtype, out.to_numpy(), [0, 0.25, 0.75], [1])
    assert project(-1) == s.STATUS_OUTSIDE_BOUNDS
    x[None] = [1, np.inf, 0]
    assert project(3) == s.STATUS_NONFINITE
    x[None] = [0, 1, 0]
    for scale in (1e-30, 1e30):
        H = np.array([[2, 1, 0], [1, 2, 0], [0, 0, 4]], dtype=fp) * fp(scale)
        matrix[None] = H.tolist()
        assert mode(3, eps, 4) == s.STATUS_OK
        check(dtype, ray[None], scale, [H])
        assert mode(3, 0.5, 0) == s.STATUS_OK
        check(dtype, ray[None], scale, [H])
        assert mode(3, 0.125, 0) == s.STATUS_OK
        check(dtype, ray[None], scale, [H])
    # With a unit block scale, squaring this pivot directly underflows in f32.
    tiny = fp(1e-25)
    matrix[None] = [[0, tiny, 0], [tiny, 0, 0], [0, 0, 1]]
    assert mode(3, 0, 2) == s.STATUS_OK
    # The error is absolute, in units of the largest entry, which is 1 here.
    check(dtype, ray[None], -float(tiny), [matrix.to_numpy()])
    matrix[None] = np.ones((3, 3)).tolist()
    assert mode(3, eps, 0) == s.STATUS_ITERATION_LIMIT
    check(dtype, np.linalg.norm(out.to_numpy()), 1, [1])
    check(dtype, ray[None], out.to_numpy().sum() ** 2, [1])
    assert mode(3, eps, -1) == s.STATUS_OUTSIDE_BOUNDS
    assert mode(3, np.inf, 3) == s.STATUS_NONFINITE
    assert mode(0, eps, 3) == s.STATUS_OUTSIDE_BOUNDS
    assert mode(4, eps, 3) == s.STATUS_OUTSIDE_BOUNDS
    assert mode(3, -eps, 3) == s.STATUS_OUTSIDE_BOUNDS
    matrix[None] = np.full((3, 3), np.nan).tolist()
    assert mode(3, eps, 3) == s.STATUS_NONFINITE
    assert project(3) == s.STATUS_NONFINITE


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("order", [1, 2, 3, 6, 9])
def test_bounded(dtype, order):
    _exercise(dtype, order)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("order", [1, 2, 3, 9])
def test_bounded_fast(dtype, order):
    _exercise(dtype, order)


@test_utils.test(arch=ti.cpu)
def test_bad_shapes():
    @ti.kernel
    def bad_vector():
        s.weighted_simplex_project(ti.Vector.zero(ti.f32, 2), ti.Matrix.identity(ti.f32, 3))

    @ti.kernel
    def bad_matrix():
        s.min_curvature_dir(ti.Matrix.zero(ti.f32, 2, 3), 2, 0, 8)

    for kernel in (bad_vector, bad_matrix):
        with pytest.raises(ti.TaichiTypeError):
            kernel()


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_array_operands(dtype):
    fp = np.float32 if dtype == ti.f32 else np.float64
    vector = ti.types.ndarray(dtype=ti.types.vector(2, dtype), ndim=1)
    matrix = ti.types.ndarray(dtype=ti.types.matrix(2, 2, dtype), ndim=1)

    @ti.kernel
    def solve(x: vector, a: matrix, y: vector, v: vector) -> ti.i32:
        result, first = s.weighted_simplex_project(x[0], a[0])
        direction, _, second = s.min_curvature_dir(a[0], 2, 0, 4)
        y[0], v[0] = result, direction
        return first + second

    x = np.array([[-1, 2]], dtype=fp)
    a = np.array([[[2, 0], [0, 1]]], dtype=fp)
    y, v = np.empty_like(x), np.empty_like(x)
    assert solve(x, a, y, v) == s.STATUS_OK
    check(dtype, y[0], [0, 1], [x, a])
    check(dtype, abs(v[0]), [0, 1], [a])
    assert x.tolist() == [[-1, 2]]


@test_utils.test(arch=ti.cpu)
def test_invalid_operands():
    @ti.kernel
    def invalid(which: ti.template()):
        a = ti.Matrix.identity(ti.f32, 2)
        x = ti.Vector.zero(ti.f32, 2)
        if ti.static(which == 0):
            s.weighted_simplex_project(ti.Vector.zero(ti.i32, 2), a)
        elif ti.static(which == 1):
            s.weighted_simplex_project(x, ti.Matrix.identity(ti.i32, 2))
        elif ti.static(which == 2):
            s.weighted_simplex_project(x, a, True)
        elif ti.static(which == 3):
            s.weighted_simplex_project(x, a, ti.static(2**31))
        elif ti.static(which == 4):
            s.weighted_simplex_project(x, a, x[0])
        elif ti.static(which == 5):
            s.min_curvature_dir(a, 3, 0, 1)
        elif ti.static(which == 6):
            s.min_curvature_dir(a, x[0], 0, 1)
        elif ti.static(which == 7):
            s.min_curvature_dir(a, 2, True, 1)
        elif ti.static(which == 8):
            s.min_curvature_dir(a, 2, ti.static(-1), 1)
        elif ti.static(which == 9):
            s.min_curvature_dir(a, 2, x, 1)
        elif ti.static(which == 10):
            s.min_curvature_dir(a, 2, 0, x)
        elif ti.static(which == 11):
            s.min_curvature_dir(ti.Matrix.identity(ti.f32, 10), 2, 0, 1)
        elif ti.static(which == 12):
            s.min_curvature_dir(a, x, 0, 1)

    messages = ("phi must", "supports f32", "max_iter", "max_iter", "max_iter",
                "active_n", "active_n", "tol must", "tol must", "tol must",
                "max_iter", "square matrix", "active_n")
    for index, message in enumerate(messages):
        with pytest.raises(ti.TaichiTypeError, match=message):
            invalid(index)


@test_utils.test(arch=ti.cpu)
def test_curvature_rejects_autodiff():
    H = ti.Matrix.field(2, 2, ti.f32, shape=(), needs_grad=True)
    out = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def evaluate():
        v, value, status = s.min_curvature_dir(H[None], 2, 0, 4)
        out[None] = value

    evaluate()
    with pytest.raises(ti.TaichiSyntaxError, match="min_curvature_dir has no derivative"):
        evaluate.grad()


def _matrices(n, fp):
    rng = np.random.default_rng(5)
    values = np.sort(rng.uniform(-1, 1, (32, n)), axis=1)
    if n > 1:
        # Close and equal smallest eigenvalues, a cluster of n - 1, small ones.
        values[8:12, 1] = values[8:12, 0] + 1e-5
        values[12:16, 1] = values[12:16, 0]
        values[16:20, :-1] = 1
        values[16:20, -1] = 3
        values[20:24] = 10.0 ** rng.uniform(-8, 0, (4, n))
    basis = np.linalg.qr(rng.normal(size=(32, n, n)))[0]
    H = (basis * values[:, None]) @ basis.transpose(0, 2, 1)
    H[24:28] *= 1e30
    H[28:31] *= 1e-30
    H[31] = 0
    return H.astype(fp)


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("n", [1, 2, 3, 6, 9])
def test_value_residual_and_tail(dtype, n):
    fp = np.float32 if dtype == ti.f32 else np.float64
    data = _matrices(n, fp)
    # Only the lower triangle is read.
    rows, columns = np.triu_indices(n, 1)
    data[:, rows, columns] = np.nan
    H = ti.Matrix.field(n, n, dtype, shape=len(data))
    out = ti.Vector.field(n, dtype, shape=len(data))
    ray = ti.field(dtype, shape=len(data))
    status = ti.field(ti.i32, shape=len(data))
    H.from_numpy(data)
    eps = float(np.finfo(fp).eps)

    @ti.kernel
    def solve(size: ti.i32, tol: ti.f64, limit: ti.i32):
        for i in H:
            out[i], ray[i], status[i] = s.min_curvature_dir(H[i], size, ti.cast(tol, dtype), limit)

    for size in {n, max(1, n - 1)}:
        solve(size, eps, 64)
        assert not status.to_numpy().any()
        vectors, values = out.to_numpy().astype(float), ray.to_numpy().astype(float)
        np.testing.assert_array_equal(vectors[:, size:], 0)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=16 * eps)
        for matrix, v, value in zip(data.astype(float), vectors[:, :size], values):
            lower = np.tril(np.nan_to_num(matrix[:size, :size]))
            full = lower + np.tril(lower, -1).T
            bound = 32 * eps * abs(full).max()
            smallest = np.linalg.eigvalsh(full)[0]
            assert abs(value - smallest) <= bound
            assert np.linalg.norm(full @ v - smallest * v) <= bound


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64)
def test_statuses():
    H = ti.Matrix.field(3, 3, ti.f64, shape=())
    H[None] = [[2, 0, 0], [1, 2, 0], [0, 0.3, 4]]

    @ti.kernel
    def solve(size: ti.i32, tol: ti.f64, limit: ti.i32) -> ti.types.vector(5, ti.f64):
        v, value, status = s.min_curvature_dir(H[None], size, tol, limit)
        return ti.Vector([v[0], v[1], v[2], value, ti.cast(status, ti.f64)])

    assert solve(3, 0.0, 64)[4] == s.STATUS_OK
    assert solve(3, 0.5, 0)[4] == s.STATUS_OK
    limited = np.array(solve(3, 0.0, 0).to_list())
    assert limited[4] == s.STATUS_ITERATION_LIMIT
    assert np.linalg.norm(limited[:3]) == pytest.approx(1, rel=1e-14)
    for size, tol, limit, expected in ((0, 0.0, 8, s.STATUS_OUTSIDE_BOUNDS), (4, 0.0, 8, s.STATUS_OUTSIDE_BOUNDS),
                                       (3, -1.0, 8, s.STATUS_OUTSIDE_BOUNDS), (3, 0.0, -1, s.STATUS_OUTSIDE_BOUNDS),
                                       (3, np.nan, 8, s.STATUS_NONFINITE)):
        assert np.array(solve(size, tol, limit).to_list()).tolist() == [0, 0, 0, 0, expected]
    H[None][2, 1] = np.inf
    assert np.array(solve(3, 0.0, 8).to_list()).tolist() == [0, 0, 0, 0, s.STATUS_NONFINITE]


def _weakly_coupled(fp):
    """Lower triangles with active sizes: equal eigenvalues, weak couplings, squares that underflow."""
    cases = []
    for b in (1e-8, 2e-11, 1e-16, 5e-17):
        cases += [([[1], [b, 1]], 2), ([[1], [b, 1], [0, 0, 3]], 3), ([[1], [b, 1], [0, 0, 1.0005]], 3),
                  ([[1], [b, 1], [0, 0, 0]], 2)]
    for e in (1e-20, 1e-22, 1e-154, 1e-156, 1e-160):
        cases.append(([[1], [e, 2], [e, 0, 3]], 3))
    cases.append(([[1], [1.05e-19, -1], [1.1e-19, 1, 1]], 3))
    rng = np.random.default_rng(11)
    eps = float(np.finfo(fp).eps)
    exponents = (np.log10(eps), -19 if fp == np.float32 else -154)
    for index in range(192):
        n = int(rng.integers(2, 10))
        size = n if index % 3 else int(rng.integers(1, n + 1))
        coupling = 10.0 ** (exponents[index % 2] + rng.uniform(-3, 3))
        H = np.tril(rng.uniform(-1, 1, (n, n)), -1) * coupling
        H += np.diag(rng.choice([-1, 1, 1, 1.0005, 3], n))
        cases.append(([H[i, :i + 1].tolist() for i in range(n)], size))
    # Unused entries of H are NaN.
    data = np.full((len(cases), 9, 9), np.nan, fp)
    for index, (rows, size) in enumerate(cases):
        for i, row in enumerate(rows[:size]):
            data[index, i, :i + 1] = row
    return data, np.array([size for _, size in cases], np.int32)


def _exercise_weak(dtype):
    fp = np.float32 if dtype == ti.f32 else np.float64
    data, sizes = _weakly_coupled(fp)
    H = ti.Matrix.field(9, 9, dtype, shape=len(data))
    active = ti.field(ti.i32, shape=len(data))
    H.from_numpy(data)
    active.from_numpy(sizes)
    eps = float(np.finfo(fp).eps)

    # Order 9 takes every case, most with inactive rows. Orders 2 and 3 take
    # the small ones again, as whole matrices.
    for order in (2, 3, 9):
        out = ti.Vector.field(order, dtype, shape=len(data))
        ray = ti.field(dtype, shape=len(data))
        status = ti.field(ti.i32, shape=len(data))

        @ti.kernel
        def solve(tol: ti.f64):
            for i in H:
                if active[i] <= order:
                    block = ti.Matrix([[H[i][j, k] for k in range(order)] for j in range(order)])
                    out[i], ray[i], status[i] = s.min_curvature_dir(block, active[i], ti.cast(tol, dtype), 64)

        solve(eps)
        vectors, values = out.to_numpy().astype(float), ray.to_numpy().astype(float)
        assert not status.to_numpy().any()
        for matrix, size, v, value in zip(data.astype(float), sizes, vectors, values):
            if size > order:
                continue
            lower = np.tril(matrix[:size, :size])
            full = lower + np.tril(lower, -1).T
            bound = 32 * eps * abs(full).max()
            smallest = np.linalg.eigvalsh(full)[0]
            assert not v[size:].any()
            assert abs(np.linalg.norm(v) - 1) <= 16 * eps
            assert abs(value - smallest) <= bound
            assert np.linalg.norm(full @ v[:size] - smallest * v[:size]) <= bound


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_weak_couplings(dtype):
    _exercise_weak(dtype)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_weak_couplings_fast(dtype):
    _exercise_weak(dtype)
