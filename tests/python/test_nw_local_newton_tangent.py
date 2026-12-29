# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Row-scaled elimination and the Newton iteration that returns a tangent.

``_lu._row_scaled_solve`` is checked by the residual of its solution in
float64 and by the status of ``lu_factor`` for the same matrix.
``local_newton_tangent`` solves ``Q (x^3 + x) = G e`` (componentwise cube),
whose root is known in closed form, with the output ``s = B x + A e``. Its
derivative is ``A + B diag(1 / (3 x^2 + 1)) Q^{-1} G``, evaluated in NumPy
without the Jacobian of the solve.
"""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _lu
from taichi.nw import solvers as nws
from tests import test_utils

NATIVE_ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f64, ti.f32]
ORDERS = list(range(1, 10))


def _np(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _eps(dtype):
    return float(np.finfo(_np(dtype)).eps)


def _well_conditioned(rng, n, cond):
    q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (q1 * np.logspace(0.0, np.log10(cond), n)) @ q2.T


def _solve(dtype, A, B, every):
    """Status, X and the status of lu_factor for each matrix; ``every`` is read at run time."""
    count, n, m = B.shape
    Af = ti.Matrix.field(n, n, dtype, shape=count)
    Bf = ti.Matrix.field(n, m, dtype, shape=count)
    Xf = ti.Matrix.field(n, m, dtype, shape=count)
    flag = ti.field(ti.i32, shape=count)
    status = ti.field(ti.i32, shape=count)
    reference = ti.field(ti.i32, shape=count)
    Af.from_numpy(A.astype(_np(dtype)))
    Bf.from_numpy(B.astype(_np(dtype)))
    flag.from_numpy(np.asarray(every, dtype=np.int32))

    @ti.kernel
    def run():
        for p in flag:
            s, X = _lu._row_scaled_solve(Af[p], Bf[p], flag[p])
            Xf[p] = X
            status[p] = s
            reference[p] = nws.lu_factor(Af[p]).status

    run()
    return status.to_numpy(), Xf.to_numpy(keep_dims=True).astype(np.float64), reference.to_numpy()


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", ORDERS)
def test_elimination_solves_every_order(dtype, n):
    rng = np.random.default_rng(n)
    m = 11 - n  # 10 columns at order 1, 2 at order 9
    count = 32
    A = np.stack([_well_conditioned(rng, n, 10.0) for _ in range(count)])
    # Rows and columns of very different size: neither changes the pivots or the verdict.
    rows, columns = rng.integers(-12, 13, (2, count, n))
    rows[: count // 2] = columns[: count // 2] = 0
    A = np.ldexp(np.ldexp(A, rows[:, :, None]), columns[:, None, :]).astype(_np(dtype)).astype(np.float64)
    B = rng.standard_normal((count, n, m)).astype(_np(dtype)).astype(np.float64)
    every = np.arange(count) % 2
    status, X, reference = _solve(dtype, A, B, every)
    assert np.all(status == nws.STATUS_OK) and np.all(reference == nws.STATUS_OK)
    size = np.abs(A) @ np.abs(X) + np.abs(B)
    residual = np.abs(A @ X - B)
    bound = 64 * (n + 2) * _eps(dtype) * size
    assert np.all(residual[every == 1] <= bound[every == 1])
    assert np.all(residual[every == 0, :, 0] <= bound[every == 0, :, 0])
    assert np.all(X[every == 0, :, 1:] == 0.0)


def _check_statuses(dtype, n):
    rng = np.random.default_rng(50 + n)
    good = _well_conditioned(rng, n, 10.0)
    cases = [good.copy() for _ in range(6)]
    cases[1][n - 1, :] = 0.0
    cases[2][:, 0] = 0.0
    cases[3][n - 1, 0] = np.nan
    cases[4][0, n - 1] = np.inf
    cases[5][0, n - 1] = -np.inf
    B = np.ones((6, n, 2))
    status, X, reference = _solve(dtype, np.stack(cases), B, np.ones(6))
    expected = [nws.STATUS_OK] + [nws.STATUS_ZERO_PIVOT] * 2 + [nws.STATUS_NONFINITE] * 3
    assert status.tolist() == expected and reference.tolist() == expected
    assert np.all(X[1:] == 0.0)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 5, 7, 9])
def test_elimination_statuses_strict(dtype, n):
    _check_statuses(dtype, n)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 5, 7, 9])
def test_elimination_statuses_fast_math(dtype, n):
    _check_statuses(dtype, n)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_elimination_refuses_rows_without_a_normal_reciprocal(dtype):
    exponents = (-126, 126, 127) if dtype == ti.f32 else (-1022, 1022, 1023)
    A = np.stack([np.ldexp(np.eye(4), e) for e in exponents])
    status, X, _ = _solve(dtype, A, A[:, :, :1], np.ones(3))
    assert status.tolist() == [nws.STATUS_OK, nws.STATUS_OK, nws.STATUS_ZERO_PIVOT]
    assert np.array_equal(X[:2, 0, 0], [1.0, 1.0]) and np.all(X[2] == 0.0)


def _dependent_rows(dtype, n, count):
    """Matrices of which one row is another one or its negative; half of them have entries of very different size."""
    rng = np.random.default_rng(700 + n)
    A = rng.standard_normal((count, n, n))
    A[count // 2 :] = np.ldexp(A[count // 2 :], rng.integers(-10, 11, (count - count // 2, n, n)))
    A = A.astype(_np(dtype)).astype(np.float64)
    index = np.arange(count)
    first = rng.integers(0, n, count)
    second = (first + rng.integers(1, n, count)) % n
    A[index, second] = A[index, first] * np.where(index % 2, -1.0, 1.0)[:, None]
    return A


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", ORDERS[1:])
def test_equal_and_negated_rows_are_singular(dtype, n):
    # Of 4096 such matrices 11 to 25 passed at every order above 2 while a multiplier could miss 1 by rounding.
    A = _dependent_rows(dtype, n, 4096)
    status, X, reference = _solve(dtype, A, np.ones((len(A), n, 1)), np.ones(len(A)))
    assert np.all(reference == nws.STATUS_ZERO_PIVOT)
    assert np.all(status == nws.STATUS_ZERO_PIVOT), np.flatnonzero(status != nws.STATUS_ZERO_PIVOT)
    assert np.all(X == 0.0)


def _cardano(t):
    root = np.sqrt(t * t / 4.0 + 1.0 / 27.0)
    return np.cbrt(t / 2.0 + root) + np.cbrt(t / 2.0 - root)


def _law(Qf, Gf, Af, Bf, n, k, dtype, scalar):
    """Laws with params = (e, point index)."""

    @ti.func
    def residual(x, params: ti.template()):
        load = Gf[params[1]] @ params[0]
        return Qf[params[1]] @ (x * x * x + x) - load

    @ti.func
    def jacobian(x, params: ti.template()):
        J = Qf[params[1]]
        for i in ti.static(range(n)):
            for j in ti.static(range(n)):
                J[i, j] *= 3 * x[j] * x[j] + 1
        return J

    @ti.func
    def blocks(x, params: ti.template()):
        return Af[params[1]], Bf[params[1]], -Gf[params[1]]

    @ti.func
    def scalar_residual(x, params: ti.template()):
        return residual(ti.Vector([x]), params)[0]

    @ti.func
    def scalar_jacobian(x, params: ti.template()):
        return jacobian(ti.Vector([x]), params)[0, 0]

    return (scalar_residual, scalar_jacobian, blocks) if scalar else (residual, jacobian, blocks)


def _run_newton(dtype, Q, G, A, B, e, *, tol, polish, scalar=False, max_iter=30, upper=None):
    """Outputs of local_newton_tangent, and of local_newton followed by condense_tangent."""
    count, n, k = G.shape
    m = A.shape[1]
    Qf = ti.Matrix.field(n, n, dtype, shape=count)
    Gf = ti.Matrix.field(n, k, dtype, shape=count)
    Af = ti.Matrix.field(m, k, dtype, shape=count)
    Bf = ti.Matrix.field(m, n, dtype, shape=count)
    ef = ti.Vector.field(k, dtype, shape=count)
    for f, value in ((Qf, Q), (Gf, G), (Af, A), (Bf, B), (ef, e)):
        f.from_numpy(value.astype(_np(dtype)))
    x_out = ti.Vector.field(n, dtype, shape=(2, count))
    C_out = ti.Matrix.field(m, k, dtype, shape=(2, count))
    codes = ti.Vector.field(3, ti.i32, shape=(2, count))
    residual, jacobian, blocks = _law(Qf, Gf, Af, Bf, n, k, dtype, scalar)

    # Chosen here: inside a kernel, "a if ti.static(c) else b" with a vector in one branch is a select.
    @ti.func
    def zero_scalar():
        return ti.cast(0.0, dtype)

    @ti.func
    def zero_vector():
        return ti.Vector.zero(dtype, n)

    zero_seed = zero_scalar if scalar else zero_vector

    @ti.kernel
    def run():
        for p in range(count):
            params = (ef[p], p)
            start = zero_seed()
            x, _rho, s, its, C, t = nws.local_newton_tangent(
                start, params, residual, jacobian, blocks, tol=tol, max_iter=max_iter, polish=polish,
                upper=upper, tangent_shape=(m, k))
            y, _rho2, s2, its2, factor = nws.local_newton(
                start, params, residual, jacobian, tol=tol, max_iter=max_iter, polish=polish,
                upper=upper, return_factor=True)
            a, b, d = blocks(y, params)
            C2, t2 = nws.condense_tangent(a, b, factor, d)
            if ti.static(scalar):
                x_out[0, p][0], x_out[1, p][0] = x, y
            else:
                x_out[0, p], x_out[1, p] = x, y
            C_out[0, p], C_out[1, p] = C, C2
            codes[0, p], codes[1, p] = ti.Vector([s, t, its]), ti.Vector([s2, t2, its2])

    run()
    return x_out.to_numpy().astype(np.float64).reshape(2, count, n), \
        C_out.to_numpy(keep_dims=True).astype(np.float64), codes.to_numpy()


def _data(rng, dtype, count, n, m, k):
    def rounded(a):
        return a.astype(_np(dtype)).astype(np.float64)

    Q = rounded(np.stack([_well_conditioned(rng, n, 4.0) for _ in range(count)]))
    G, A, B = [rounded(rng.uniform(-1, 1, (count, *shape))) for shape in ((n, k), (m, k), (m, n))]
    return Q, G, A, B, rounded(rng.uniform(-1, 1, (count, k)))


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("polish", [False, True])
@pytest.mark.parametrize("n,m,k", [(1, 1, 1), (1, 6, 6), (2, 3, 1), (3, 6, 6), (4, 2, 9), (5, 9, 4),
                                   (6, 6, 6), (7, 6, 6), (8, 6, 6), (9, 9, 9)])
def test_root_and_tangent(dtype, polish, n, m, k):
    count = 16
    tol = 1e-11 if dtype == ti.f64 else 1e-4
    Q, G, A, B, e = _data(np.random.default_rng(100 * n + k), dtype, count, n, m, k)
    x, C, codes = _run_newton(dtype, Q, G, A, B, e, tol=tol, polish=polish, scalar=n == 1 and m == 1)
    assert np.all(codes[:, :, :2] == nws.STATUS_OK)
    assert np.all(codes[0, :, 2] >= 1)
    eps = _eps(dtype)
    for p in range(count):
        root = _cardano(np.linalg.solve(Q[p], G[p] @ e[p]))
        # The least singular value of Q is 1 and phi' >= 1; rounding of the residual adds to tol.
        reach = 2 * tol + 256 * (n + 1) * eps * (1 + np.abs(root).max() ** 3)
        assert np.abs(x[0, p] - root).max() <= reach
        # Without the polish the blocks belong to the returned x and only rounding is left.
        slack = reach if polish else 0.0
        Z = np.linalg.solve(Q[p], G[p]) / (3 * x[0, p] ** 2 + 1)[:, None]
        size = np.abs(A[p]).max() + n * np.abs(B[p]).max() * np.abs(Z).max()
        cond = 4.0 * (3 * np.abs(x[0, p]).max() ** 2 + 1)
        bound = (64 * (n + 2) * eps * cond + 16 * slack) * size
        assert np.abs(C[0, p] - (A[p] + B[p] @ Z)).max() <= bound
        assert np.abs(C[0, p] - C[1, p]).max() <= 2 * bound + 64 * tol * size


# A law whose output and residual depend on x and e together, so that A, B and D all change with x:
#   R(x, e) = Q (x^3 + x) - (1 + x^2 / 16) * (G e),  s(x, e) = B0 (x + x^2) + (1 + x_0^2) A0 e
# (powers and * by component). The reference differentiates s(x(e), e) by central differences of the root.


def _coupled_root(Q, G, e):
    load = G @ e
    x = np.zeros(len(load))
    for _ in range(60):
        r = Q @ (x**3 + x) - (1 + x**2 / 16) * load
        J = Q * (3 * x**2 + 1) - np.diag(x * load / 8)
        x = x - np.linalg.solve(J, r)
    return x


def _coupled_output(Q, G, A, B, e):
    x = _coupled_root(Q, G, e)
    return B @ (x + x**2) + (1 + x[0] ** 2) * (A @ e)


def _coupled_tangent(Q, G, A, B, e, h=1e-5):
    steps = h * np.eye(len(e))
    return np.stack([(_coupled_output(Q, G, A, B, e + d) - _coupled_output(Q, G, A, B, e - d)) / (2 * h)
                     for d in steps], axis=1)


def _run_coupled(dtype, Q, G, A, B, e, tol, polish):
    count, n, k = G.shape
    m = A.shape[1]
    Qf = ti.Matrix.field(n, n, dtype, shape=count)
    Gf = ti.Matrix.field(n, k, dtype, shape=count)
    Af = ti.Matrix.field(m, k, dtype, shape=count)
    Bf = ti.Matrix.field(m, n, dtype, shape=count)
    ef = ti.Vector.field(k, dtype, shape=count)
    for f, value in ((Qf, Q), (Gf, G), (Af, A), (Bf, B), (ef, e)):
        f.from_numpy(value.astype(_np(dtype)))
    x_out = ti.Vector.field(n, dtype, shape=count)
    C_out = ti.Matrix.field(m, k, dtype, shape=count)
    codes = ti.Vector.field(2, ti.i32, shape=count)

    @ti.func
    def residual(x, params: ti.template()):
        load = Gf[params[1]] @ params[0]
        return Qf[params[1]] @ (x * x * x + x) - (1 + x * x / 16) * load

    @ti.func
    def jacobian(x, params: ti.template()):
        load = Gf[params[1]] @ params[0]
        J = Qf[params[1]]
        for i in ti.static(range(n)):
            for j in ti.static(range(n)):
                J[i, j] *= 3 * x[j] * x[j] + 1
        for i in ti.static(range(n)):
            J[i, i] -= x[i] * load[i] / 8
        return J

    @ti.func
    def blocks(x, params: ti.template()):
        a, b, d = Af[params[1]], Bf[params[1]], Gf[params[1]]
        strain_part = a @ params[0]
        for i in ti.static(range(m)):
            for l in ti.static(range(n)):
                b[i, l] *= 1 + 2 * x[l]
            b[i, 0] += 2 * x[0] * strain_part[i]
        for l in ti.static(range(n)):
            for j in ti.static(range(k)):
                d[l, j] *= -(1 + x[l] * x[l] / 16)
        return (1 + x[0] * x[0]) * a, b, d

    @ti.kernel
    def run():
        for p in range(count):
            x, _rho, s, _its, C, t = nws.local_newton_tangent(
                ti.Vector.zero(dtype, n), (ef[p], p), residual, jacobian, blocks, tol=tol, max_iter=30,
                polish=polish, tangent_shape=(m, k))
            x_out[p] = x
            C_out[p] = C
            codes[p] = ti.Vector([s, t])

    run()
    assert not codes.to_numpy().any()
    return x_out.to_numpy().astype(np.float64).reshape(count, n), C_out.to_numpy(keep_dims=True).astype(np.float64)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", ORDERS)
def test_blocks_are_taken_at_the_converged_iterate(dtype, n):
    count, m, k = 16, 3, 4
    data = _data(np.random.default_rng(900 + n), dtype, count, n, m, k)
    tol = 1e-11 if dtype == ti.f64 else 1e-5
    # Truncation and rounding of the differences are below 1e-8; f32 adds its own rounding and tol.
    bound = 1e-7 if dtype == ti.f64 else 1e-4
    expected = np.stack([_coupled_tangent(*(value[p] for value in data)) for p in range(count)])
    roots = np.stack([_coupled_root(data[0][p], data[1][p], data[4][p]) for p in range(count)])
    for polish in (False, True):
        x, C = _run_coupled(dtype, *data, tol, polish)
        assert np.abs(x - roots).max() <= bound
        assert np.abs(C - expected).max() <= bound * (1 + np.abs(expected).max())


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 3, 7, 9])
def test_polish_improves_the_root_and_keeps_the_tangent(dtype, n):
    count, m, k = 64, 3, 4
    data = _data(np.random.default_rng(950 + n), dtype, count, n, m, k)
    roots = np.stack([_coupled_root(data[0][p], data[1][p], data[4][p]) for p in range(count)])
    # A coarse tolerance leaves an error that one more step visibly reduces.
    x_c, C_c = _run_coupled(dtype, *data, 1e-2, False)
    x, C = _run_coupled(dtype, *data, 1e-2, True)
    left = np.abs(x_c - roots).max()
    assert left >= 1e-4
    assert np.abs(x - roots).max() <= 0.05 * left
    # Both tangents belong to x_c, whatever x is returned.
    assert np.abs(C - C_c).max() <= 256 * (n + 2) * _eps(dtype) * (1 + np.abs(C_c).max())


# Strict arithmetic, so that the calls in one kernel round alike.
@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("polish", [False, True])
def test_callbacks_run_as_often_as_with_the_factor_route(dtype, polish):
    """Evaluations per point of each callback, for a law that needs shorter steps at most of the points."""
    count = 64
    tol = 1e-10 if dtype == ti.f64 else 1e-4
    seeds = ti.field(dtype, shape=count)
    seeds.from_numpy(np.linspace(-6, 6, count).astype(_np(dtype)))
    calls = ti.field(ti.i32, shape=(3, count, 3))
    codes = ti.field(ti.i32, shape=(3, count))
    iterations = ti.field(ti.i32, shape=(3, count))
    x_out = ti.Vector.field(2, dtype, shape=(3, count))

    # Full steps on atan diverge from a distance above 1.39.
    @ti.func
    def residual(x, params: ti.template()):
        calls[params[0], params[1], 0] += 1
        return ti.Vector([ti.atan2(x[0], ti.cast(1, dtype)), x[1] - ti.cast(0.5, dtype) * x[0]])

    @ti.func
    def jacobian(x, params: ti.template()):
        calls[params[0], params[1], 1] += 1
        J = ti.Matrix.identity(dtype, 2)
        J[0, 0] = 1 / (1 + x[0] * x[0])
        J[1, 0] = -ti.cast(0.5, dtype)
        return J

    @ti.func
    def blocks(x, params: ti.template()):
        calls[params[0], params[1], 2] += 1
        return ti.Matrix.zero(dtype, 1, 1), ti.Matrix.one(dtype, 1, 2), ti.Matrix.one(dtype, 2, 1)

    @ti.kernel
    def run():
        for p in range(count):
            seed = ti.Vector([seeds[p], ti.cast(1, dtype)])
            x, _r, s, its, _C, _t = nws.local_newton_tangent(
                seed, (0, p), residual, jacobian, blocks, tol=tol, max_iter=60, polish=polish, tangent_shape=(1, 1))
            x_out[0, p], codes[0, p], iterations[0, p] = x, s, its
            y, _r1, s1, its1 = nws.local_newton(
                seed, (1, p), residual, jacobian, tol=tol, max_iter=60, polish=polish, linear_solve="row_scaled")
            x_out[1, p], codes[1, p], iterations[1, p] = y, s1, its1
            z, _r2, s2, its2, _factor = nws.local_newton(
                seed, (2, p), residual, jacobian, tol=tol, max_iter=60, polish=polish, return_factor=True)
            x_out[2, p], codes[2, p], iterations[2, p] = z, s2, its2

    run()
    assert not codes.to_numpy().any()
    calls, its, x = calls.to_numpy(), iterations.to_numpy(), x_out.to_numpy()
    # A point near the tolerance may take another iteration on one route than on the other.
    same = its[0] == its[2]
    assert same.mean() >= 0.9
    assert np.any(calls[2, :, 0] > its[2] + 1), "no point needed a shorter step"
    assert np.array_equal(calls[0, same, :2], calls[2, same, :2])
    assert np.array_equal(calls[0, :, 1], its[0] + 1) and np.all(calls[0, :, 2] == 1)
    # Without a tangent and a polish the converged iterate needs no Jacobian.
    assert np.array_equal(its[1], its[0]) and np.array_equal(calls[1, :, 0], calls[0, :, 0])
    assert np.array_equal(calls[1, :, 1], its[1] + int(polish)) and not calls[1, :, 2].any()
    assert np.abs(x[0] - x[2]).max() <= 8 * tol


@pytest.mark.parametrize("wrong,match", [
    ("residual", "local_newton_tangent: residual_fn must return a 2-vector"),
    ("bound", "local_newton_tangent: lower must be a number"),
    ("tol", "local_newton_tangent: tol must be >= 0"),
])
@test_utils.test(arch=[ti.cpu])
def test_errors_name_the_function(wrong, match):
    @ti.func
    def residual(x, params: ti.template()):
        return ti.Vector.zero(ti.f64, 3 if ti.static(wrong == "residual") else 2)

    @ti.func
    def jacobian(x, params: ti.template()):
        return ti.Matrix.identity(ti.f64, 2)

    blocks = blocks_ok()
    tol = -1.0 if wrong == "tol" else 0.0
    lower = True if wrong == "bound" else None

    @ti.kernel
    def run():
        nws.local_newton_tangent(ti.Vector.zero(ti.f64, 2), 0, residual, jacobian, blocks, tol=tol,
                                 max_iter=1, lower=lower, tangent_shape=(2, 3))

    with pytest.raises(ti.TaichiTypeError, match=match):
        run()


# Strict arithmetic: fast math may fold a NaN entry times a zero seed away.
@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_failed_solves_give_no_tangent(dtype):
    n, m, k = 7, 6, 6
    Q, G, A, B, e = _data(np.random.default_rng(3), dtype, 4, n, m, k)
    tol = 1e-11 if dtype == ti.f64 else 1e-4
    _, C, codes = _run_newton(dtype, Q, G, A, B, e, tol=tol, polish=True, max_iter=0)
    assert np.all(codes[0, :, 0] == nws.STATUS_ITERATION_LIMIT)
    assert np.all(codes[0, :, 1] == nws.STATUS_UNINITIALIZED) and np.all(C[0] == 0.0)
    _, C, codes = _run_newton(dtype, Q, G, A, B, e, tol=tol, polish=True, upper=-1.0)
    assert np.all(codes[0, :, 0] == nws.STATUS_OUTSIDE_BOUNDS)
    assert np.all(codes[0, :, 1] == nws.STATUS_UNINITIALIZED) and np.all(C[0] == 0.0)
    # At the root 0 of a zero load the first pass is the last one: J = Q is singular or not finite.
    Q[0, :, 2] = 0.0
    Q[1, 3, :] = 0.0
    Q[2, 4, 4] = np.nan
    x, C, codes = _run_newton(dtype, Q, G * 0, A, B, e, tol=tol, polish=False)
    assert codes[0, :2, 0].tolist() == [nws.STATUS_OK] * 2
    assert codes[0, :2, 1].tolist() == [nws.STATUS_SINGULAR] * 2
    assert codes[0, 2, 0] == nws.STATUS_NONFINITE and codes[0, 2, 1] == nws.STATUS_UNINITIALIZED
    assert codes[0, 3].tolist() == [nws.STATUS_OK, nws.STATUS_OK, 0]
    assert np.all(C[0, :3] == 0.0) and np.array_equal(C[0, 3], A[3])
    assert np.array_equal(codes[0], codes[1])


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", ORDERS)
def test_row_scaled_newton_matches_pivoted(dtype, n):
    count = 16
    tol = 1e-11 if dtype == ti.f64 else 1e-4
    Q, G, A, B, e = _data(np.random.default_rng(n), dtype, count, n, 1, 3)
    Qf = ti.Matrix.field(n, n, dtype, shape=count)
    Gf = ti.Matrix.field(n, 3, dtype, shape=count)
    ef = ti.Vector.field(3, dtype, shape=count)
    for f, value in ((Qf, Q), (Gf, G), (ef, e)):
        f.from_numpy(value.astype(_np(dtype)))
    residual, jacobian, _ = _law(Qf, Gf, None, None, n, 3, dtype, False)
    out = ti.Vector.field(n, dtype, shape=(2, count))
    codes = ti.field(ti.i32, shape=(2, count))

    @ti.kernel
    def run():
        for p in range(count):
            for way in ti.static(range(2)):
                x, _rho, s, _its = nws.local_newton(
                    ti.Vector.zero(dtype, n), (ef[p], p), residual, jacobian, tol=tol, max_iter=30,
                    linear_solve="row_scaled" if ti.static(way == 1) else "pivoted")
                out[way, p] = x
                codes[way, p] = s

    run()
    assert not codes.to_numpy().any()
    x = out.to_numpy().astype(np.float64)
    assert np.abs(x[0] - x[1]).max() <= 2 * tol + 256 * (n + 1) * _eps(dtype)


@test_utils.test(arch=[ti.cpu])
def test_wrong_calls_raise():
    @ti.func
    def residual(x, params: ti.template()):
        return x

    @ti.func
    def jacobian(x, params: ti.template()):
        return ti.Matrix.identity(ti.f64, 2)

    @ti.func
    def blocks(x, params: ti.template()):
        return ti.Matrix.zero(ti.f64, 2, 2), ti.Matrix.zero(ti.f64, 2, 2), ti.Matrix.zero(ti.f64, 2, 3)

    @ti.func
    def two_blocks(x, params: ti.template()):
        return ti.Matrix.zero(ti.f64, 2, 2), ti.Matrix.zero(ti.f64, 2, 2)

    def call(tangent_fn, shape):
        @ti.kernel
        def run():
            nws.local_newton_tangent(ti.Vector.zero(ti.f64, 2), 0, residual, jacobian, tangent_fn,
                                     tol=0.0, max_iter=1, tangent_shape=shape)

        run()

    call(blocks_ok(), (2, 3))
    for tangent_fn, shape in ((blocks, (2, 2)), (blocks, (2, 3)), (two_blocks, (2, 2)), (None, (2, 2)),
                              (blocks, (2, 10)), (blocks, (0, 2)), (blocks, 2)):
        with pytest.raises(ti.TaichiTypeError):
            call(tangent_fn, shape)

    @ti.kernel
    def with_factor():
        nws.local_newton(ti.Vector.zero(ti.f64, 2), 0, residual, jacobian, tol=0.0, max_iter=1,
                         linear_solve="row_scaled", return_factor=True)

    with pytest.raises(ti.TaichiSyntaxError):
        with_factor()


def blocks_ok():
    @ti.func
    def blocks(x, params: ti.template()):
        return ti.Matrix.zero(ti.f64, 2, 3), ti.Matrix.zero(ti.f64, 2, 2), ti.Matrix.zero(ti.f64, 2, 3)

    return blocks
