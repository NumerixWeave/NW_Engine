# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Damped local Newton iteration (ti.nw.solvers.local_newton).

The references do not repeat the iteration: roots are known by construction
(a polynomial system whose right-hand side is built from a chosen root, a
square root, a partition problem built from a chosen common potential), the
backtracking rule is evaluated for a single step in NumPy float64, and the
bound halvings are followed in dyadic arithmetic, which is exact in both
dtypes. Tolerances are stated in units of the dtype's epsilon, the scale of
the residual terms and the smallest singular value of the Jacobian.
"""

import math
from fractions import Fraction

import numpy as np
import pytest

import taichi as ti
from taichi.nw import solvers as nws
from tests import test_utils

NATIVE_ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f64, ti.f32]

_M = np.array([[4.0, 1.0, -0.5], [0.5, 5.0, 1.0], [-1.0, 0.25, 4.0]])


def _np_dtype(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _eps(dtype):
    return float(np.finfo(_np_dtype(dtype)).eps)


def _tol(dtype):
    """Residual tolerance well above the rounding floor of the O(10) residual terms used here."""
    return 1e-10 if dtype == ti.f64 else 1e-4


# ---------------------------------------------------------------------------
# Laws. ``params`` is a ti.template() so that tuples holding fields pass by
# reference. Constants are dyadic, so they are exact in both dtypes.


def _cubic_law(dtype):
    """R(x) = x^3 + M x - b (componentwise cube), params = (b, M as a 0-D matrix field)."""

    @ti.func
    def residual(x, params: ti.template()):
        M = params[1][None]
        return x * x * x + M @ x - params[0]

    @ti.func
    def jacobian(x, params: ti.template()):
        J = params[1][None]
        for i in ti.static(range(3)):
            J[i, i] += ti.cast(3.0, dtype) * x[i] * x[i]
        return J

    return residual, jacobian


def _affine_law(dtype):
    """R(x) = M x - b, params = (b, M as a 0-D matrix field)."""

    @ti.func
    def residual(x, params: ti.template()):
        return params[1][None] @ x - params[0]

    @ti.func
    def jacobian(x, params: ti.template()):
        return params[1][None]

    return residual, jacobian


def _shift_law(dtype):
    """Vector R(x) = x - t, J = I, params = t."""

    @ti.func
    def residual(x, params: ti.template()):
        return x - params

    @ti.func
    def jacobian(x, params: ti.template()):
        return ti.Matrix.identity(dtype, 3)

    return residual, jacobian


def _linear_scalar_law(dtype):
    """Scalar R(x) = x - params[0], J = params[1] (a constant, possibly 0 or NaN)."""

    @ti.func
    def residual(x, params: ti.template()):
        return x - params[0]

    @ti.func
    def jacobian(x, params: ti.template()):
        return params[1]

    return residual, jacobian


def _square_law(dtype):
    """Scalar R(x) = x^2 - params[0], J = 2 x."""

    @ti.func
    def residual(x, params: ti.template()):
        return x * x - params[0]

    @ti.func
    def jacobian(x, params: ti.template()):
        return ti.cast(2.0, dtype) * x

    return residual, jacobian


def _atan_law(dtype):
    """Scalar R(x) = atan(x), J = 1 / (1 + x^2); full Newton steps diverge from |x0| > 1.39."""

    @ti.func
    def residual(x, params: ti.template()):
        return ti.atan2(x, ti.cast(1.0, dtype))

    @ti.func
    def jacobian(x, params: ti.template()):
        one = ti.cast(1.0, dtype)
        return one / (one + x * x)

    return residual, jacobian


_PARTITION_OFFSETS = (0.0, 1.0, -1.0)


def _partition_law(dtype):
    """Three-phase partition: R = [sum_a phi_a x_a - c, mu_0 - mu_1, mu_1 - mu_2],
    mu_a = log(x_a) - log(1 - x_a) + k_a; params = (phi, c)."""

    @ti.func
    def mu(x, k):
        one = ti.cast(1.0, dtype)
        return ti.log(x) - ti.log(one - x) + ti.cast(k, dtype)

    @ti.func
    def residual(x, params: ti.template()):
        phi = params[0]
        m0 = mu(x[0], _PARTITION_OFFSETS[0])
        m1 = mu(x[1], _PARTITION_OFFSETS[1])
        m2 = mu(x[2], _PARTITION_OFFSETS[2])
        return ti.Vector([phi[0] * x[0] + phi[1] * x[1] + phi[2] * x[2] - params[1], m0 - m1, m1 - m2], dt=dtype)

    @ti.func
    def jacobian(x, params: ti.template()):
        phi = params[0]
        one = ti.cast(1.0, dtype)
        zero = ti.cast(0.0, dtype)
        d0 = one / (x[0] * (one - x[0]))
        d1 = one / (x[1] * (one - x[1]))
        d2 = one / (x[2] * (one - x[2]))
        return ti.Matrix([[phi[0], phi[1], phi[2]], [d0, -d1, zero], [zero, d1, -d2]], dt=dtype)

    return residual, jacobian


# ---------------------------------------------------------------------------
# Runners: one kernel launch over a field of points, as a consumer calls it.


def _run_scalar(
    dtype,
    law,
    x0,
    params,
    *,
    tol,
    max_iter,
    c=1e-4,
    max_backtracks=10,
    lower=None,
    upper=None,
    max_bound_halvings=60,
    accept_failed_step=False,
    polish=True,
):
    """Scalar form with return_factor=True; params is a (P, 2) array passed as one vector element."""
    residual, jacobian = law
    count = len(x0)
    x0f = ti.field(dtype, shape=count)
    pf = ti.Vector.field(2, dtype, shape=count)
    xf = ti.field(dtype, shape=count)
    rhof = ti.field(dtype, shape=count)
    zf = ti.field(dtype, shape=count)
    sf = ti.field(ti.i32, shape=count)
    itf = ti.field(ti.i32, shape=count)
    fsf = ti.field(ti.i32, shape=count)
    x0f.from_numpy(np.asarray(x0, dtype=_np_dtype(dtype)))
    pf.from_numpy(np.asarray(params, dtype=_np_dtype(dtype)))

    @ti.kernel
    def run():
        for p in x0f:
            x, rho, status, iters, fac = nws.local_newton(
                x0f[p],
                pf[p],
                residual,
                jacobian,
                tol=tol,
                max_iter=max_iter,
                c=c,
                max_backtracks=max_backtracks,
                lower=lower,
                upper=upper,
                max_bound_halvings=max_bound_halvings,
                accept_failed_step=accept_failed_step,
                return_factor=True,
                polish=polish,
            )
            xf[p] = x
            rhof[p] = rho
            sf[p] = status
            itf[p] = iters
            fsf[p] = fac.status
            z = nws.lu_solve(fac, ti.Vector([1.0], dt=dtype))
            zf[p] = z[0]

    run()
    return {
        "x": xf.to_numpy().astype(np.float64),
        "rho": rhof.to_numpy().astype(np.float64),
        "status": sf.to_numpy(),
        "iters": itf.to_numpy(),
        "factor_status": fsf.to_numpy(),
        "inverse": zf.to_numpy().astype(np.float64),
    }


def _run_matrix_law(dtype, law, x0, b, M, *, tol, max_iter, return_factor, polish=True):
    """Vector form, params = (b[p], M field); with return_factor, J^{-1} from the factor."""
    residual, jacobian = law
    count, n = x0.shape
    x0f = ti.Vector.field(n, dtype, shape=count)
    bf = ti.Vector.field(n, dtype, shape=count)
    Mf = ti.Matrix.field(n, n, dtype, shape=())
    xf = ti.Vector.field(n, dtype, shape=count)
    rhof = ti.field(dtype, shape=count)
    sf = ti.field(ti.i32, shape=count)
    itf = ti.field(ti.i32, shape=count)
    fsf = ti.field(ti.i32, shape=count)
    jinvf = ti.Matrix.field(n, n, dtype, shape=count)
    x0f.from_numpy(x0.astype(_np_dtype(dtype)))
    bf.from_numpy(b.astype(_np_dtype(dtype)))
    Mf.from_numpy(M.astype(_np_dtype(dtype)))

    @ti.kernel
    def run():
        for p in x0f:
            if ti.static(return_factor):
                x, rho, status, iters, fac = nws.local_newton(
                    x0f[p],
                    (bf[p], Mf),
                    residual,
                    jacobian,
                    tol=tol,
                    max_iter=max_iter,
                    return_factor=True,
                    polish=polish,
                )
                xf[p] = x
                rhof[p] = rho
                sf[p] = status
                itf[p] = iters
                fsf[p] = fac.status
                jinvf[p] = nws.lu_solve(fac, ti.Matrix.identity(dtype, n))
            else:
                x, rho, status, iters = nws.local_newton(
                    x0f[p], (bf[p], Mf), residual, jacobian, tol=tol, max_iter=max_iter, polish=polish
                )
                xf[p] = x
                rhof[p] = rho
                sf[p] = status
                itf[p] = iters

    run()
    return {
        "x": xf.to_numpy().astype(np.float64),
        "rho": rhof.to_numpy().astype(np.float64),
        "status": sf.to_numpy(),
        "iters": itf.to_numpy(),
        "factor_status": fsf.to_numpy(),
        "inverse": jinvf.to_numpy().astype(np.float64),
    }


def _well_conditioned(rng, n, cond):
    q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (q1 * np.logspace(0.0, np.log10(cond), n)) @ q2.T


# ---------------------------------------------------------------------------
# Values


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("return_factor,polish", [(False, True), (True, False), (True, True)])
def test_cubic_system_reaches_the_constructed_root(dtype, return_factor, polish):
    rng = np.random.default_rng(11)
    count = 32
    x_star = rng.uniform(-1.5, 1.5, (count, 3))
    b = (x_star**3 + x_star @ _M.T).astype(_np_dtype(dtype)).astype(np.float64)
    tol = _tol(dtype)
    eps = _eps(dtype)
    out = _run_matrix_law(
        dtype,
        _cubic_law(dtype),
        np.zeros((count, 3)),
        b,
        _M,
        tol=tol,
        max_iter=40,
        return_factor=return_factor,
        polish=polish,
    )
    assert np.all(out["status"] == nws.STATUS_OK), out["status"]
    assert np.all((out["iters"] >= 1) & (out["iters"] <= 40)), out["iters"]
    for p in range(count):
        x = out["x"][p]
        r = x**3 + _M @ x - b[p]
        scale = (np.abs(x) ** 3 + np.abs(_M) @ np.abs(x) + np.abs(b[p])).max()
        assert out["rho"][p] <= tol, p
        if polish:
            # rho is the norm at the iterate before the polishing update, which
            # leaves a residual of second order: no larger, up to rounding.
            assert np.linalg.norm(r) <= out["rho"][p] + 32 * eps * scale, p
        else:
            # The returned norm is that of the residual at the returned x.
            assert abs(out["rho"][p] - np.linalg.norm(r)) <= 32 * eps * scale, p
        J = _M + np.diag(3.0 * x**2)
        smin = np.linalg.svd(J, compute_uv=False)[-1]
        # ||R(x)|| <= tol plus rounding; b in the dtype moves the root by eps |b| / smin.
        bound = 2.0 * (tol + 32 * eps * scale) / smin
        assert np.abs(x - x_star[p]).max() <= bound, (p, np.abs(x - x_star[p]).max(), bound)
        if return_factor:
            assert out["factor_status"][p] == nws.STATUS_OK, p
            # The factor is that of J at the iterate that met the test: the
            # returned x without polish, one update before it with polish
            # (a distance of at most about 2 tol / smin, through dJ = 6 x dx).
            inv = np.linalg.inv(J)
            limit = 64 * 3 * eps * np.linalg.cond(J) * np.abs(inv).max()
            if polish:
                dx = 2.0 * tol / smin
                limit += 2.0 * np.abs(inv).max() ** 2 * 3 * 6.0 * np.abs(x).max() * dx
            err = np.abs(out["inverse"][p] - inv).max()
            assert err <= limit, (p, err, limit)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_scalar_form_square_root_and_factor(dtype):
    rng = np.random.default_rng(12)
    a = rng.uniform(0.25, 16.0, 32).astype(_np_dtype(dtype)).astype(np.float64)
    eps = _eps(dtype)
    tol = 64 * eps * 16.0
    params = np.stack([a, np.zeros_like(a)], axis=1)
    out = _run_scalar(dtype, _square_law(dtype), a, params, tol=tol, max_iter=60)
    assert np.all(out["status"] == nws.STATUS_OK), out["status"]
    assert np.all(out["factor_status"] == nws.STATUS_OK)
    root = np.sqrt(a)
    assert np.all(out["rho"] <= tol)
    # |x - sqrt(a)| <= |x^2 - a| / (x + sqrt(a)), with x^2 - a known to within tol plus rounding.
    bound = (tol + 4 * eps * a) / root + 2 * eps * root
    assert np.all(np.abs(out["x"] - root) <= bound), np.abs(out["x"] - root) / bound
    # The order-1 factor is that of J = 2 x_c at the iterate that met the test,
    # one polishing update before x: |x - x_c| <= about tol / (2 x), and
    # d(1 / 2x) = dx / (2 x^2).
    x = out["x"]
    limit = 4 * eps / (2.0 * x) + 2.0 * (tol / (2.0 * x)) / (2.0 * x * x)
    assert np.all(np.abs(out["inverse"] - 1.0 / (2.0 * x)) <= limit)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 4, 9])
def test_affine_system_takes_one_step(dtype, n):
    rng = np.random.default_rng(13 + n)
    count = 8
    M = _well_conditioned(rng, n, 10.0).astype(_np_dtype(dtype)).astype(np.float64)
    b = rng.standard_normal((count, n)).astype(_np_dtype(dtype)).astype(np.float64)
    eps = _eps(dtype)
    x_ref = np.linalg.solve(M, b.T).T
    scale = np.abs(M).max() * np.abs(x_ref).max() * n + np.abs(b).max()
    tol = 256 * n * eps * scale
    out = _run_matrix_law(dtype, _affine_law(dtype), np.zeros((count, n)), b, M, tol=tol, max_iter=5, return_factor=True)
    assert np.all(out["status"] == nws.STATUS_OK), out["status"]
    # One exact Newton step solves an affine system.
    assert np.all(out["iters"] == 1), out["iters"]
    assert np.all(out["factor_status"] == nws.STATUS_OK)
    cond = np.linalg.cond(M)
    assert np.abs(out["x"] - x_ref).max() <= 64 * n * eps * cond * np.abs(x_ref).max()
    inv = np.linalg.inv(M)
    for p in range(count):
        assert np.abs(out["inverse"][p] - inv).max() <= 64 * n * eps * cond * np.abs(inv).max(), p


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_converged_seed_takes_no_step(dtype):
    t = np.array([[0.5, -2.0, 3.0], [0.0, 1.0, -0.25]])
    residual, jacobian = _shift_law(dtype)
    tf = ti.Vector.field(3, dtype, shape=2)
    xf = ti.Vector.field(3, dtype, shape=2)
    zf = ti.Vector.field(3, dtype, shape=2)
    rhof = ti.field(dtype, shape=2)
    sf = ti.field(ti.i32, shape=2)
    itf = ti.field(ti.i32, shape=2)
    fsf = ti.field(ti.i32, shape=2)
    tf.from_numpy(t.astype(_np_dtype(dtype)))

    @ti.kernel
    def run():
        for p in tf:
            x, rho, status, iters, fac = nws.local_newton(
                tf[p], tf[p], residual, jacobian, tol=0.0, max_iter=10, return_factor=True
            )
            xf[p] = x
            rhof[p] = rho
            sf[p] = status
            itf[p] = iters
            fsf[p] = fac.status
            zf[p] = nws.lu_solve(fac, ti.Vector([1.0, 2.0, 4.0], dt=dtype))

    run()
    assert np.all(sf.to_numpy() == nws.STATUS_OK)
    assert np.all(itf.to_numpy() == 0)
    # tol = 0 is met by an exactly zero residual; the seed is returned unchanged.
    assert np.array_equal(xf.to_numpy(), t.astype(_np_dtype(dtype)))
    assert np.all(rhof.to_numpy() == 0.0)
    assert np.all(fsf.to_numpy() == nws.STATUS_OK)
    assert np.array_equal(zf.to_numpy(), np.tile([1.0, 2.0, 4.0], (2, 1)).astype(_np_dtype(dtype)))


# ---------------------------------------------------------------------------
# Backtracking


def _first_accepted(x0, c, max_backtracks):
    """The step length of the decrease rule for atan from x0, evaluated in float64; None if none is accepted."""
    r0 = abs(math.atan(x0))
    p = -math.atan(x0) * (1.0 + x0 * x0)
    for j in range(max_backtracks + 1):
        a = 2.0**-j
        if abs(math.atan(x0 + a * p)) <= (1.0 - c * a) * r0:
            return a, p
    return None, p


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_backtracking_takes_the_first_step_meeting_the_rule(dtype):
    x0 = np.array([1.5, -1.5, 3.0])
    eps = _eps(dtype)
    zeros = np.zeros((len(x0), 2))
    one_step = _run_scalar(dtype, _atan_law(dtype), x0, zeros, tol=_tol(dtype), max_iter=1)
    assert np.all(one_step["status"] == nws.STATUS_ITERATION_LIMIT)
    assert np.all(one_step["iters"] == 1)
    assert np.all(one_step["factor_status"] == nws.STATUS_UNINITIALIZED)
    for i, start in enumerate(x0):
        a, p = _first_accepted(start, 1e-4, 10)
        assert a is not None and a < 1.0
        expected = start + a * p
        assert abs(one_step["x"][i] - expected) <= 8 * eps * abs(p), (i, one_step["x"][i], expected)
        # The kept trial residual is the residual at the returned x.
        assert abs(one_step["rho"][i] - abs(math.atan(one_step["x"][i]))) <= 4 * eps
    solved = _run_scalar(dtype, _atan_law(dtype), x0, zeros, tol=_tol(dtype), max_iter=60)
    assert np.all(solved["status"] == nws.STATUS_OK), solved["status"]
    assert np.all(np.abs(solved["x"]) <= 2 * _tol(dtype))
    assert np.all(solved["factor_status"] == nws.STATUS_OK)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_exhausted_backtracking_stops_or_takes_the_last_trial(dtype):
    # From 3, steps 1 and 1/2 fail the rule and 1/4 passes.
    x0 = np.array([3.0])
    eps = _eps(dtype)
    zeros = np.zeros((1, 2))
    a, p = _first_accepted(3.0, 1e-4, 10)
    assert a == 0.25
    stop = _run_scalar(dtype, _atan_law(dtype), x0, zeros, tol=_tol(dtype), max_iter=5, max_backtracks=1)
    assert stop["status"][0] == nws.STATUS_LINE_SEARCH_FAILED
    assert stop["iters"][0] == 1
    assert stop["x"][0] == 3.0
    assert abs(stop["rho"][0] - math.atan(3.0)) <= 4 * eps
    assert stop["factor_status"][0] == nws.STATUS_UNINITIALIZED
    # accept_failed_step takes the last length tried, 2^-max_backtracks, with its residual.
    take = _run_scalar(
        dtype, _atan_law(dtype), x0, zeros, tol=_tol(dtype), max_iter=1, max_backtracks=1, accept_failed_step=True
    )
    assert take["status"][0] == nws.STATUS_ITERATION_LIMIT
    assert take["iters"][0] == 1
    assert abs(take["x"][0] - (3.0 + 0.5 * p)) <= 8 * eps * abs(p)
    assert abs(take["rho"][0] - abs(math.atan(take["x"][0]))) <= 4 * eps
    # max_backtracks = 0 with accept_failed_step is the undamped Newton step.
    full = _run_scalar(
        dtype, _atan_law(dtype), x0, zeros, tol=_tol(dtype), max_iter=1, max_backtracks=0, accept_failed_step=True
    )
    assert full["status"][0] == nws.STATUS_ITERATION_LIMIT
    assert abs(full["x"][0] - (3.0 + p)) <= 8 * eps * abs(p)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rejected_full_step_needs_backtracking(dtype):
    # From 3 the full Newton step for atan is rejected by the decrease rule.
    # Without backtracking the solve fails, by status or (taking the step
    # anyway) by divergence; with backtracking it converges.
    a, _ = _first_accepted(3.0, 1e-4, 10)
    assert a is not None and a < 1.0
    x0 = np.array([3.0, -3.0])
    zeros = np.zeros((2, 2))
    tol = _tol(dtype)
    law = _atan_law(dtype)
    none = _run_scalar(dtype, law, x0, zeros, tol=tol, max_iter=60, max_backtracks=0)
    assert np.all(none["status"] == nws.STATUS_LINE_SEARCH_FAILED), none["status"]
    assert np.all(none["iters"] == 1)
    assert np.array_equal(none["x"], x0)
    undamped = _run_scalar(dtype, law, x0, zeros, tol=tol, max_iter=60, max_backtracks=0, accept_failed_step=True)
    assert np.all(undamped["status"] != nws.STATUS_OK), undamped["status"]
    damped = _run_scalar(dtype, law, x0, zeros, tol=tol, max_iter=60)
    assert np.all(damped["status"] == nws.STATUS_OK), damped["status"]
    assert np.all(np.abs(damped["x"]) <= 2 * tol)


# ---------------------------------------------------------------------------
# Polishing update: continuity of the returned root across changes of the
# iteration count.


def _cubic_scalar_law(dtype):
    """Scalar R(x) = x^3 + x - a, J = 3 x^2 + 1, a = params[0]."""

    @ti.func
    def residual(x, params: ti.template()):
        return x * x * x + x - params[0]

    @ti.func
    def jacobian(x, params: ti.template()):
        return ti.cast(3.0, dtype) * x * x + ti.cast(1.0, dtype)

    return residual, jacobian


def _cardano(a):
    """The real root of x^3 + x = a (a > 0), float64, without cancellation.

    Cardano's x = u + v with u = cbrt(a/2 + s), v = cbrt(a/2 - s),
    s = sqrt(a^2/4 + 1/27); since u v = -1/3, v = -1 / (3 u), which avoids the
    cancellation in a/2 - s.
    """
    u = np.cbrt(a / 2.0 + np.sqrt(a * a / 4.0 + 1.0 / 27.0))
    return u - 1.0 / (3.0 * u)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_polish_makes_the_root_continuous_across_iteration_counts(dtype):
    # a swept finely; the seed is fixed, so the iteration count changes several
    # times along the sweep. The error of the returned root against the
    # closed form must not jump with the polish; without it, it jumps by the
    # order of tol / J where the count changes.
    npdt = _np_dtype(dtype)
    eps = _eps(dtype)
    tol = 1e-8 if dtype == ti.f64 else 1e-3
    a = np.linspace(0.5, 4.0, 20001).astype(npdt).astype(np.float64)
    params = np.stack([a, np.zeros_like(a)], axis=1)
    x0 = np.zeros_like(a)
    law = _cubic_scalar_law(dtype)
    on = _run_scalar(dtype, law, x0, params, tol=tol, max_iter=60, polish=True)
    off = _run_scalar(dtype, law, x0, params, tol=tol, max_iter=60, polish=False)
    for out in (on, off):
        assert np.all(out["status"] == nws.STATUS_OK), out["status"]
    # The polish does not change the iteration count.
    assert np.array_equal(on["iters"], off["iters"])
    changes = np.nonzero(np.diff(on["iters"]))[0]
    assert len(changes) >= 1, np.unique(on["iters"])
    ref = _cardano(a)
    scale = np.maximum(1.0, np.abs(ref))
    jac = 3.0 * ref * ref + 1.0
    jump_on = np.abs(np.diff(on["x"] - ref))
    jump_off = np.abs(np.diff(off["x"] - ref))
    # With the polish: no step larger than a few epsilons of the root's scale.
    assert np.all(jump_on <= 8 * eps * scale[1:]), (jump_on.max(), 8 * eps * scale.max())
    # Without it: where the count changes, the error jumps by the order of tol / J.
    at_changes = jump_off[changes]
    assert at_changes.max() >= 0.05 * tol / jac.max(), (at_changes.max(), tol)
    assert at_changes.max() <= 2.0 * tol
    assert at_changes.max() > 100 * jump_on.max()


# ---------------------------------------------------------------------------
# Bounds


def _box_sequence(x0, t, lower, upper, steps):
    """Iterates of x <- x + 2^-h (t - x), h smallest with the iterate inside [lower, upper]."""
    x = np.array(x0, dtype=np.float64)
    for _ in range(steps):
        p = t - x
        a = 1.0
        while not (np.all(x + a * p >= lower) and np.all(x + a * p <= upper)):
            a *= 0.5
        x = x + a * p
    return x


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_bound_halving_keeps_scalar_iterates_inside(dtype):
    # The root 2 is outside [0, 1]: every step is halved into the box, none clamped.
    params = np.array([[2.0, 1.0]])
    out = _run_scalar(
        dtype, _linear_scalar_law(dtype), np.array([0.5]), params, tol=_tol(dtype), max_iter=4, lower=0.0, upper=1.0
    )
    expected = _box_sequence([0.5], 2.0, 0.0, 1.0, 4)[0]
    assert out["status"][0] == nws.STATUS_ITERATION_LIMIT
    assert out["iters"][0] == 4
    assert out["x"][0] == expected, (out["x"][0], expected)
    assert out["x"][0] < 1.0
    assert out["rho"][0] == 2.0 - expected


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_vector_bounds_and_seed_outside(dtype):
    residual, jacobian = _shift_law(dtype)
    t = np.array([[2.0, -2.0, 0.25], [2.0, -2.0, 0.25]])
    x0 = np.array([[0.5, 0.5, 0.5], [0.5, 1.5, 0.5]])
    lower = np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]])
    tf = ti.Vector.field(3, dtype, shape=2)
    x0f = ti.Vector.field(3, dtype, shape=2)
    lof = ti.Vector.field(3, dtype, shape=2)
    xf = ti.Vector.field(3, dtype, shape=2)
    sf = ti.field(ti.i32, shape=2)
    itf = ti.field(ti.i32, shape=2)
    for field, value in ((tf, t), (x0f, x0), (lof, lower)):
        field.from_numpy(value.astype(_np_dtype(dtype)))
    tol = _tol(dtype)

    @ti.kernel
    def run():
        for p in tf:
            # Vector lower bound from a field, scalar upper bound for every component.
            x, rho, status, iters = nws.local_newton(
                x0f[p], tf[p], residual, jacobian, tol=tol, max_iter=3, lower=lof[p], upper=1.0
            )
            xf[p] = x
            sf[p] = status
            itf[p] = iters

    run()
    x = xf.to_numpy().astype(np.float64)
    status = sf.to_numpy()
    iters = itf.to_numpy()
    assert status[0] == nws.STATUS_ITERATION_LIMIT and iters[0] == 3
    assert np.array_equal(x[0], _box_sequence(x0[0], t[0], lower[0], 1.0, 3))
    assert np.all(x[0] >= lower[0]) and np.all(x[0] <= 1.0)
    # A seed outside the bounds is returned unchanged with no iteration.
    assert status[1] == nws.STATUS_OUTSIDE_BOUNDS and iters[1] == 0
    assert np.array_equal(x[1], x0[1])


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_no_step_inside_the_bounds(dtype):
    # The box is the single point 0.5; three halvings of the step 1.5 never reach it.
    params = np.array([[2.0, 1.0]])
    out = _run_scalar(
        dtype,
        _linear_scalar_law(dtype),
        np.array([0.5]),
        params,
        tol=_tol(dtype),
        max_iter=10,
        lower=0.5,
        upper=0.5,
        max_bound_halvings=3,
    )
    assert out["status"][0] == nws.STATUS_OUTSIDE_BOUNDS
    assert out["iters"][0] == 1
    assert out["x"][0] == 0.5
    assert out["rho"][0] == 1.5
    assert out["factor_status"][0] == nws.STATUS_UNINITIALIZED


# ---------------------------------------------------------------------------
# Status paths


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_singular_jacobian_and_iteration_limit(dtype):
    # x - 1 with J = 0: zero pivot in the first iteration. x^2 + 1 at 0: J = 0 too.
    # x - 2 with max_iter = 0: no iteration.
    linear = _run_scalar(
        dtype, _linear_scalar_law(dtype), np.array([0.0, 0.0]), np.array([[1.0, 0.0], [2.0, 1.0]]), tol=0.5, max_iter=1
    )
    assert linear["status"][0] == nws.STATUS_SINGULAR == 19 and linear["iters"][0] == 1
    assert linear["x"][0] == 0.0 and linear["rho"][0] == 1.0
    assert linear["factor_status"][0] == nws.STATUS_UNINITIALIZED
    assert linear["status"][1] == nws.STATUS_OK and linear["iters"][1] == 1
    square = _run_scalar(dtype, _square_law(dtype), np.array([0.0]), np.array([[-1.0, 0.0]]), tol=0.5, max_iter=5)
    assert square["status"][0] == nws.STATUS_SINGULAR and square["iters"][0] == 1
    limit = _run_scalar(dtype, _linear_scalar_law(dtype), np.array([0.0]), np.array([[2.0, 1.0]]), tol=0.5, max_iter=0)
    assert limit["status"][0] == nws.STATUS_ITERATION_LIMIT and limit["iters"][0] == 0
    assert limit["x"][0] == 0.0 and limit["rho"][0] == 2.0


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_returned_factor_keeps_its_own_status(dtype):
    # x^2 at the seed 0: R = 0 meets the test with no iteration, J(0) = 0 cannot be factored.
    # The op's status is STATUS_OK; the returned LUFactor keeps lu_factor's STATUS_ZERO_PIVOT (1),
    # and the polish is skipped, so x stays 0.
    out = _run_scalar(dtype, _square_law(dtype), np.array([0.0]), np.array([[0.0, 0.0]]), tol=0.0, max_iter=5)
    assert out["status"][0] == nws.STATUS_OK and out["iters"][0] == 0
    assert out["factor_status"][0] == nws.STATUS_ZERO_PIVOT == 1
    assert out["x"][0] == 0.0 and out["rho"][0] == 0.0


def _check_nonfinite(dtype):
    inf = float("inf")
    nan = float("nan")
    # Residual -inf at the seed; Jacobian NaN in the first iteration.
    out = _run_scalar(
        dtype, _linear_scalar_law(dtype), np.array([0.0, 0.0]), np.array([[inf, 1.0], [1.0, nan]]), tol=0.5, max_iter=5
    )
    assert out["status"][0] == nws.STATUS_NONFINITE and out["iters"][0] == 0
    assert out["x"][0] == 0.0
    assert out["status"][1] == nws.STATUS_NONFINITE and out["iters"][1] == 1
    assert out["x"][1] == 0.0
    assert np.all(out["factor_status"] == nws.STATUS_UNINITIALIZED)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_nonfinite_fast_math(dtype):
    _check_nonfinite(dtype)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_nonfinite_strict(dtype):
    _check_nonfinite(dtype)


# ---------------------------------------------------------------------------
# Kernel-level use: a bounded partition solve per cell, in the configuration of
# a phase-field partition (no residual backtracking, bound halvings only).


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_partition_solve_per_cell(dtype):
    _check_partition(dtype)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
def test_partition_solve_per_cell_f32_fast_math():
    _check_partition(ti.f32)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
def test_partition_solve_per_cell_f32_strict():
    _check_partition(ti.f32)


def _check_partition(dtype):
    rng = np.random.default_rng(14)
    count = 64
    npdt = _np_dtype(dtype)
    eps = _eps(dtype)
    mu_star = rng.uniform(-1.5, 1.5, count)
    phi = (0.1 + 0.7 * rng.dirichlet([1.0, 1.0, 1.0], count)).astype(npdt).astype(np.float64)
    k = np.array(_PARTITION_OFFSETS)
    x_star = 1.0 / (1.0 + np.exp(-(mu_star[:, None] - k[None, :])))
    c = np.sum(phi * x_star, axis=1).astype(npdt).astype(np.float64)
    bound = 1e-12 if dtype == ti.f64 else 1e-6
    tol = _tol(dtype)
    residual, jacobian = _partition_law(dtype)
    phif = ti.Vector.field(3, dtype, shape=count)
    cf = ti.field(dtype, shape=count)
    xf = ti.Vector.field(3, dtype, shape=count)
    sf = ti.field(ti.i32, shape=count)
    itf = ti.field(ti.i32, shape=count)
    phif.from_numpy(phi.astype(npdt))
    cf.from_numpy(c.astype(npdt))

    @ti.kernel
    def solve():
        for cell in cf:
            seed = ti.Vector([0.5, 0.5, 0.5], dt=dtype)
            x, rho, status, iters = nws.local_newton(
                seed,
                (phif[cell], cf[cell]),
                residual,
                jacobian,
                tol=tol,
                max_iter=100,
                max_backtracks=0,
                accept_failed_step=True,
                lower=bound,
                upper=1.0 - bound,
                max_bound_halvings=60,
            )
            xf[cell] = x
            sf[cell] = status
            itf[cell] = iters

    solve()
    x = xf.to_numpy().astype(np.float64)
    assert np.all(sf.to_numpy() == nws.STATUS_OK), sf.to_numpy()
    assert np.all((x > 0.0) & (x < 1.0))
    for p in range(count):
        xs = x_star[p]
        J = np.array(
            [
                phi[p],
                [1.0 / (xs[0] * (1 - xs[0])), -1.0 / (xs[1] * (1 - xs[1])), 0.0],
                [0.0, 1.0 / (xs[1] * (1 - xs[1])), -1.0 / (xs[2] * (1 - xs[2]))],
            ]
        )
        smin = np.linalg.svd(J, compute_uv=False)[-1]
        scale = np.max(np.abs(np.log(xs)) + np.abs(np.log(1 - xs))) + 1.0
        limit = 4.0 * (tol + 64 * eps * scale) / smin
        assert np.abs(x[p] - xs).max() <= limit, (p, np.abs(x[p] - xs).max(), limit)


# ---------------------------------------------------------------------------
# Orders 1 to 3 without a returned factor take the inline step; with
# return_factor=True the same call goes through lu_factor and lu_solve. The
# two must give the same statuses and iteration counts and iterates equal to
# rounding.


def _per_point_affine_law(dtype):
    """R(x) = M x - b with M and b per point, params = (b, M) as local values."""

    @ti.func
    def residual(x, params: ti.template()):
        return params[1] @ x - params[0]

    @ti.func
    def jacobian(x, params: ti.template()):
        return params[1]

    return residual, jacobian


def _run_both_paths(dtype, M, b, *, tol, max_iter):
    """local_newton on R = M x - b from 0, once without and once with return_factor."""
    residual, jacobian = _per_point_affine_law(dtype)
    count, n, _ = M.shape
    npdt = _np_dtype(dtype)
    Mf = ti.Matrix.field(n, n, dtype, shape=count)
    bf = ti.Vector.field(n, dtype, shape=count)
    Mf.from_numpy(M.astype(npdt))
    bf.from_numpy(b.astype(npdt))
    out = {}
    for factor in (False, True):
        xf = ti.Vector.field(n, dtype, shape=count)
        sf = ti.field(ti.i32, shape=count)
        itf = ti.field(ti.i32, shape=count)

        @ti.kernel
        def run():
            for p in bf:
                seed = ti.Vector.zero(dtype, n)
                if ti.static(factor):
                    x, _rho, status, iters, _fac = nws.local_newton(
                        seed, (bf[p], Mf[p]), residual, jacobian, tol=tol, max_iter=max_iter, return_factor=True
                    )
                    xf[p], sf[p], itf[p] = x, status, iters
                else:
                    x, _rho, status, iters = nws.local_newton(
                        seed, (bf[p], Mf[p]), residual, jacobian, tol=tol, max_iter=max_iter
                    )
                    xf[p], sf[p], itf[p] = x, status, iters

        run()
        out[factor] = (xf.to_numpy().astype(np.float64), sf.to_numpy(), itf.to_numpy())
    return out[False], out[True]


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_small_orders_match_the_lu_path(dtype, n):
    # Well-conditioned matrices, some with rows and columns scaled far apart
    # and permuted so that every pivot order occurs.
    rng = np.random.default_rng(31 + n)
    count = 48
    npdt = _np_dtype(dtype)
    spread = 30.0 if dtype == ti.f64 else 6.0
    # M = diag(dr) A diag(dc), A well conditioned; with y = dc x, A y = b / dr,
    # so the error of x_j is bounded through cond(A) and |y| divided by dc_j.
    A = np.stack([_well_conditioned(rng, n, 10.0)[rng.permutation(n)] for _ in range(count)])
    dr = np.where(np.arange(count)[:, None] % 2 == 1, 10.0 ** rng.uniform(-spread, spread, (count, n)), 1.0)
    dc = np.where(np.arange(count)[:, None] % 2 == 1, 10.0 ** rng.uniform(-spread, spread, (count, n)), 1.0)
    M = (dr[:, :, None] * A * dc[:, None, :]).astype(npdt).astype(np.float64)
    x_star = rng.standard_normal((count, n)) / dc
    b = np.einsum("pij,pj->pi", M, x_star).astype(npdt).astype(np.float64)
    x_ref = np.linalg.solve(M, b[..., None])[..., 0]
    eps = _eps(dtype)
    limits = np.stack(
        [64 * n * eps * np.linalg.cond(A[p]) * np.abs(dc[p] * x_ref[p]).max() / dc[p] for p in range(count)]
    )
    running = (nws.STATUS_OK, nws.STATUS_ITERATION_LIMIT)
    # One damped step from 0 (tol = 0: a step is always taken).
    (x_s, s_s, i_s), (x_f, s_f, i_f) = _run_both_paths(dtype, M, b, tol=0.0, max_iter=1)
    assert np.all(np.isin(s_s, running)) and np.all(np.isin(s_f, running)), (s_s, s_f)
    assert np.all(i_s == 1) and np.all(i_f == 1)
    assert np.all(np.abs(x_s - x_ref) <= limits), np.max(np.abs(x_s - x_ref) / limits)
    assert np.all(np.abs(x_s - x_f) <= 2 * limits), np.max(np.abs(x_s - x_f) / limits)
    # The seed meets a huge tolerance: no iteration, and the polishing update is the step.
    huge = 1e300 if dtype == ti.f64 else 1e38
    (x_s, s_s, i_s), (x_f, s_f, i_f) = _run_both_paths(dtype, M, b, tol=huge, max_iter=5)
    assert np.all(s_s == nws.STATUS_OK) and np.all(s_f == nws.STATUS_OK)
    assert np.all(i_s == 0) and np.all(i_f == 0)
    assert np.all(np.abs(x_s - x_ref) <= limits), np.max(np.abs(x_s - x_ref) / limits)
    assert np.all(np.abs(x_s - x_f) <= 2 * limits), np.max(np.abs(x_s - x_f) / limits)


def _singular_cases(dtype):
    """(M, whether lu_factor reports a zero pivot) pairs for n = 2 and 3; every entry is exact."""
    tol_bits = 48 if dtype == ti.f64 else 19  # lu_factor's pivot tolerance is 2^-tol_bits
    # [[1, 1], [1, 1 + d]] has the scaled pivot d / (1 + d) in its second column.
    above = 2.0 ** -(tol_bits - 8)
    below = 2.0 ** -(tol_bits + 3)
    return [
        (np.array([[1.0, 2.0], [2.0, 4.0]]), True),
        (np.array([[0.0, 0.0], [1.0, 3.0]]), True),
        (np.array([[1.0, 0.0], [3.0, 0.0]]), True),
        (np.array([[0.0, 1.0], [1.0, 0.0]]), False),
        (np.array([[1.0, 1.0], [1.0, 1.0 + above]]), False),
        (np.array([[1.0, 1.0], [1.0, 1.0 + below]]), True),
        (np.array([[1.0, 2.0, 4.0], [2.0, 4.0, 8.0], [1.0, 1.0, 1.0]]), True),
        (np.array([[0.0, 0.0, 1.0], [0.0, 2.0, 0.0], [4.0, 0.0, 0.0]]), False),
        (np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), True),
        (np.array([[1.0, 1.0, 0.0], [1.0, 1.0 + above, 0.0], [0.0, 0.0, 1.0]]), False),
        (np.array([[1.0, 1.0, 0.0], [1.0, 1.0 + below, 0.0], [0.0, 0.0, 1.0]]), True),
    ]


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [2, 3])
def test_small_orders_keep_the_singular_verdict(dtype, n):
    cases = [(M, s) for M, s in _singular_cases(dtype) if len(M) == n]
    M = np.stack([m for m, _ in cases])
    singular = np.array([s for _, s in cases])
    b = np.ones((len(cases), n))
    # tol = 0 and max_iter = 1: the single factorization decides between
    # STATUS_SINGULAR and a step (then STATUS_OK or STATUS_ITERATION_LIMIT).
    (x_s, s_s, i_s), (x_f, s_f, i_f) = _run_both_paths(dtype, M, b, tol=0.0, max_iter=1)
    for status in (s_s, s_f):
        assert np.array_equal(status == nws.STATUS_SINGULAR, singular), (status, singular)
        assert np.all(np.isin(status[~singular], (nws.STATUS_OK, nws.STATUS_ITERATION_LIMIT))), status
    assert np.all(i_s == 1) and np.all(i_f == 1)
    assert np.all(x_s[singular] == 0.0)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_small_orders_nonfinite_and_tiny_jacobians(dtype):
    # A NaN or infinite Jacobian entry gives STATUS_NONFINITE on both paths. A
    # row whose largest entry is subnormal has no finite reciprocal: that step
    # is the native one, so both paths agree (to the last bits, which a
    # multiply-add fused in one kernel and not the other may change).
    inf, nan = float("inf"), float("nan")
    tiny = 1e-310 if dtype == ti.f64 else 1e-40
    M = np.array(
        [
            [[1.0, nan, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0], [0.0, -inf, 0.0], [0.0, 0.0, 1.0]],
            [[2.0, 1.0, 0.0], [0.0, tiny, 0.0], [0.0, 0.0, 1.0]],
        ]
    )
    b = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    (x_s, s_s, i_s), (x_f, s_f, i_f) = _run_both_paths(dtype, M, b, tol=0.0, max_iter=1)
    assert s_s[0] == s_s[1] == nws.STATUS_NONFINITE
    assert np.array_equal(s_s, s_f), (s_s, s_f)
    assert np.array_equal(i_s, i_f)
    assert np.all(np.isfinite(x_s[2])) == np.all(np.isfinite(x_f[2]))
    assert np.allclose(x_s[2], x_f[2], rtol=8 * _eps(dtype), atol=0.0, equal_nan=True), (x_s[2], x_f[2])


# ---------------------------------------------------------------------------
# linear_solve="direct": the step from the adjugate. The residual of the law
# below does not read the Jacobian, so a singular or non-finite J reaches the
# linear solve, and the step from x = 0 is J^{-1} b.

# Error constants of the documented bound: max|dp| <= K eps / d max|p|, with
# d = |det R|, R the matrix J with each row divided by its largest magnitude.
_DIRECT_ERROR = {1: 1.0, 2: 8.0, 3: 64.0}


def _direct_range(dtype):
    """Smallest and largest row maximum that the direct solve of 2 or 3 unknowns accepts."""
    return (2.0**-200, 2.0**200) if dtype == ti.f64 else (2.0**-20, 2.0**40)


def _exact_det(A):
    """Determinant of a list of rows of Fractions, by cofactors of the first row."""
    if len(A) == 1:
        return A[0][0]
    return sum((-1) ** j * A[0][j] * _exact_det([row[:j] + row[j + 1 :] for row in A[1:]]) for j in range(len(A)))


def _assert_direct_bound(dtype, M, b, x):
    """``|x - M^{-1} b| <= K eps / d max|M^{-1} b|`` per point, in rational arithmetic; M and b hold dtype values."""
    assert np.all(np.isfinite(x)), x
    n = M.shape[1]
    for p in range(len(M)):
        A = [[Fraction(float(v)) for v in row] for row in M[p]]
        rhs = [Fraction(float(v)) for v in b[p]]
        det = _exact_det(A)
        exact = [_exact_det([A[i][:j] + [rhs[i]] + A[i][j + 1 :] for i in range(n)]) / det for j in range(n)]
        d = abs(det)
        for row in A:
            d /= max(abs(v) for v in row)
        error = max(abs(Fraction(float(x[p, j])) - exact[j]) for j in range(n))
        limit = Fraction(_DIRECT_ERROR[n] * _eps(dtype)) / d * max(abs(v) for v in exact)
        assert error <= limit, (p, x[p], [float(v) for v in exact], float(error / limit))


def _given_jacobian_law(dtype):
    """R(x) = x - b with the Jacobian M handed to the solver as it is, params = (b, M)."""

    @ti.func
    def residual(x, params: ti.template()):
        return x - params[0]

    @ti.func
    def jacobian(x, params: ti.template()):
        return params[1]

    return residual, jacobian


def _run_linear_solves(dtype, M, b, *, tol, max_iter):
    """One undamped solve from 0 per point with each linear_solve: {name: (x, status, iters)}."""
    residual, jacobian = _given_jacobian_law(dtype)
    count, n, _ = M.shape
    npdt = _np_dtype(dtype)
    Mf = ti.Matrix.field(n, n, dtype, shape=count)
    bf = ti.Vector.field(n, dtype, shape=count)
    Mf.from_numpy(M.astype(npdt))
    bf.from_numpy(b.astype(npdt))
    out = {}
    for linear_solve in ("pivoted", "direct"):
        xf = ti.Vector.field(n, dtype, shape=count)
        sf = ti.field(ti.i32, shape=count)
        itf = ti.field(ti.i32, shape=count)

        @ti.kernel
        def run():
            for p in bf:
                x, _rho, status, iters = nws.local_newton(
                    ti.Vector.zero(dtype, n),
                    (bf[p], Mf[p]),
                    residual,
                    jacobian,
                    tol=tol,
                    max_iter=max_iter,
                    max_backtracks=0,
                    accept_failed_step=True,
                    linear_solve=linear_solve,
                )
                xf[p], sf[p], itf[p] = x, status, iters

        run()
        out[linear_solve] = (xf.to_numpy().astype(np.float64), sf.to_numpy(), itf.to_numpy())
    return out


def _huge(dtype):
    """A residual tolerance that every seed here meets, so that only the polishing step runs."""
    return 1e300 if dtype == ti.f64 else 1e38


def _direct_samples(dtype, n):
    """Well-conditioned M, each times a scalar that is no power of two, and b, as dtype values."""
    rng = np.random.default_rng(51 + n)
    count = 48
    npdt = _np_dtype(dtype)
    M = np.stack([_well_conditioned(rng, n, 10.0)[rng.permutation(n)] for _ in range(count)])
    M = (M * rng.uniform(0.3, 3.0, (count, 1, 1))).astype(npdt).astype(np.float64)
    return M, rng.standard_normal((count, n)).astype(npdt).astype(np.float64)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_direct_meets_its_own_bound(dtype, n):
    M, b = _direct_samples(dtype, n)
    for tol, max_iter in ((0.0, 1), (_huge(dtype), 5)):
        x, status, _ = _run_linear_solves(dtype, M, b, tol=tol, max_iter=max_iter)["direct"]
        assert np.all(np.isin(status, (nws.STATUS_OK, nws.STATUS_ITERATION_LIMIT))), status
        _assert_direct_bound(dtype, M, b, x)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_direct_matches_pivoted_within_the_bound(dtype, n):
    M, b = _direct_samples(dtype, n)
    x_ref = np.linalg.solve(M, b[..., None])[..., 0]
    d = np.abs(np.linalg.det(M)) / np.prod(np.abs(M).max(axis=2), axis=1)
    # The bound of the direct step plus that of the pivoted one (and of the
    # float64 reference), as in test_small_orders_match_the_lu_path.
    relative = _eps(dtype) * (_DIRECT_ERROR[n] / d + 64 * n * np.linalg.cond(M))
    limits = (relative * np.abs(x_ref).max(axis=1))[:, None]
    # A step of the iteration, then the polishing step of a converged seed.
    for tol, max_iter, iters in ((0.0, 1, 1), (_huge(dtype), 5, 0)):
        out = _run_linear_solves(dtype, M, b, tol=tol, max_iter=max_iter)
        for name, (x, status, k) in out.items():
            assert np.all(np.isin(status, (nws.STATUS_OK, nws.STATUS_ITERATION_LIMIT))), (name, status)
            assert np.all(k == iters), (name, k)
            assert np.all(np.abs(x - x_ref) <= limits), (name, np.max(np.abs(x - x_ref) / limits))
        difference = np.abs(out["direct"][0] - out["pivoted"][0])
        assert np.all(difference <= limits), np.max(difference / limits)


def _check_direct_failures(dtype, M, expected):
    """Both linear solves give ``expected`` in the first iteration and leave x at the seed, polish included."""
    b = np.ones(M.shape[:2])
    stepped = _run_linear_solves(dtype, M, b, tol=0.0, max_iter=1)
    polished = _run_linear_solves(dtype, M, b, tol=_huge(dtype), max_iter=1)
    for name in ("pivoted", "direct"):
        x, status, iters = stepped[name]
        assert np.all(status == expected), (name, status)
        assert np.all(iters == 1), (name, iters)
        assert np.all(x == 0.0), (name, x)
        # A converged seed whose Jacobian cannot be solved is returned without the polish.
        x, status, iters = polished[name]
        assert np.all(status == nws.STATUS_OK) and np.all(iters == 0), (name, status, iters)
        assert np.all(x == 0.0), (name, x)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_direct_keeps_the_singular_status(dtype, n):
    cases = [(np.array([[0.0]]), True), (np.array([[2.0]]), False)] + _singular_cases(dtype)
    singular = np.stack([M for M, s in cases if len(M) == n and s])
    regular = np.stack([M for M, s in cases if len(M) == n and not s])
    _check_direct_failures(dtype, singular, nws.STATUS_SINGULAR)
    out = _run_linear_solves(dtype, regular, np.ones(regular.shape[:2]), tol=0.0, max_iter=1)
    for name, (_, status, iters) in out.items():
        assert np.all(np.isin(status, (nws.STATUS_OK, nws.STATUS_ITERATION_LIMIT))), (name, status)
        assert np.all(iters == 1), (name, iters)


def _check_direct_nonfinite(dtype, n):
    # One infinite or NaN entry at each position of a diagonal matrix: most
    # positions meet only zero factors in the determinant.
    matrices = []
    for value in (float("nan"), float("inf"), -float("inf")):
        for i in range(n):
            for j in range(n):
                M = 2.0 * np.eye(n)
                M[i, j] = value
                matrices.append(M)
    _check_direct_failures(dtype, np.stack(matrices), nws.STATUS_NONFINITE)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_direct_keeps_the_nonfinite_status_fast_math(dtype, n):
    _check_direct_nonfinite(dtype, n)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_direct_keeps_the_nonfinite_status_strict(dtype, n):
    _check_direct_nonfinite(dtype, n)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_direct_rejects_a_small_column(dtype):
    # A regular matrix that "pivoted" solves and "direct" does not: a column
    # below the threshold in every row.
    small = 2.0**-60 if dtype == ti.f64 else 2.0**-30
    M = np.array([[[1.0, small], [1.0, 2.0 * small]]])
    out = _run_linear_solves(dtype, M, np.ones((1, 2)), tol=0.0, max_iter=1)
    assert out["pivoted"][1][0] in (nws.STATUS_OK, nws.STATUS_ITERATION_LIMIT), out["pivoted"]
    assert out["direct"][1][0] == nws.STATUS_SINGULAR, out["direct"]


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_direct_singular_whatever_the_row_scales(dtype):
    # Two equal tiny rows and a huge third one, in every row order. First far
    # outside the range, where the product of the first row maxima with the
    # tolerance underflows; then with the rows at the two ends of the range,
    # where the determinant test decides; then with rows of one scale.
    low, high = _direct_range(dtype)
    outside = (2.0**-600, 2.0**900) if dtype == ti.f64 else (2.0**-68, 2.0**100)
    third = float(_np_dtype(dtype)(1.1))
    matrices = []
    for tiny, large in (outside, (low, high / 2), (low, low), (high / 2, high / 2)):
        rows = np.array(
            [[tiny, tiny, 1.25 * tiny], [tiny, tiny, 1.25 * tiny], [1.25 * large, third * large, 1.75 * large]]
        )
        matrices += [rows, rows[[0, 2, 1]], rows[[2, 0, 1]]]
    _check_direct_failures(dtype, np.stack(matrices), nws.STATUS_SINGULAR)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_direct_refuses_singular_matrices_whose_products_underflow(dtype):
    # First row = scale ratio times the sum of the other two, so det = 0. With
    # gradual underflow the products of two tiny rows (first matrix) or of
    # three rows of one scale (second) round to a multiple g of their own
    # size, and the determinant comes out near g times the product of the row
    # maxima, far above 16 eps: only the range of the row maxima refuses them.
    if dtype == ti.f64:
        cases = ((2.0**900, 2.0**-530, 2.0**-14), (2.0**-355, 2.0**-355, 2.0**-9))
    else:
        cases = ((2.0**100, 2.0**-68, 2.0**-13), (2.0**-47, 2.0**-47, 2.0**-8))
    matrices = []
    for first, others, g in cases:
        M = np.array([[1.0, 1.0, 0.75 * g], [1.0, 0.0, 1.0 + 0.375 * g], [0.0, 1.0, 0.375 * g - 1.0]])
        M = np.array([[first], [others], [others]]) * M
        assert _exact_det([[Fraction(float(_np_dtype(dtype)(v))) for v in row] for row in M]) == 0
        matrices += [M, M[[1, 2, 0]], M[[2, 0, 1]]]
    M = np.stack(matrices)
    x, status, iters = _run_linear_solves(dtype, M, np.ones(M.shape[:2]), tol=0.0, max_iter=1)["direct"]
    assert np.all(status == nws.STATUS_SINGULAR), status
    assert np.all(iters == 1) and np.all(x == 0.0), (iters, x)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_direct_solves_scales_inside_its_range_only(dtype):
    low, high = _direct_range(dtype)
    b = np.array([1.0, -2.0, 3.0])

    inside = np.stack([s * np.eye(3) for s in (low, 2.0**-10, 2.0**30, high)])
    rhs = np.tile(b, (len(inside), 1))
    x, status, iters = _run_linear_solves(dtype, inside, rhs, tol=0.0, max_iter=1)["direct"]
    assert np.all(status == nws.STATUS_ITERATION_LIMIT) and np.all(iters == 1), (status, iters)
    _assert_direct_bound(dtype, inside, rhs, x)

    # Regular matrices that "pivoted" solves and "direct" refuses: det(s I)
    # overflows, underflows to zero, is subnormal with an infinite
    # reciprocal, and is representable just outside either end of the range.
    scales = (2.0**400, 2.0**-400, 2.0**-350) if dtype == ti.f64 else (2.0**50, 2.0**-50, 2.0**-44)
    outside = np.stack([s * np.eye(3) for s in scales + (low / 2, 2 * high)])
    rhs = np.tile(b, (len(outside), 1))
    out = _run_linear_solves(dtype, outside, rhs, tol=0.0, max_iter=1)
    assert np.all(out["pivoted"][1] == nws.STATUS_ITERATION_LIMIT), out["pivoted"]
    x, status, iters = out["direct"]
    assert np.all(status == nws.STATUS_SINGULAR) and np.all(iters == 1), (status, iters)
    assert np.all(x == 0.0), x


_FULL = np.array([[[1.0, 0.5, -0.25], [0.25, -1.0, 0.5], [-0.5, 0.25, 1.0]]])


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_direct_meets_its_bound_at_the_ends_of_its_range(dtype):
    # The smallest row maxima with the smallest residual of the accuracy
    # contract, and the largest row maxima.
    low, high = _direct_range(dtype)
    M = np.concatenate([low * _FULL, high * _FULL])
    b = np.array([[1.0, -2.0, 3.0]]) * np.array([[2.0**-500 if dtype == ti.f64 else 2.0**-60], [1.0]])
    x, status, iters = _run_linear_solves(dtype, M, b, tol=0.0, max_iter=1)["direct"]
    assert np.all(status == nws.STATUS_ITERATION_LIMIT) and np.all(iters == 1), (status, iters)
    _assert_direct_bound(dtype, M, b, x)


def _check_direct_refuses_large_entries(dtype, scale):
    b = np.array([[1.0, -2.0, 3.0]]) * (2.0**500 if dtype == ti.f64 else 2.0**60)
    x, status, iters = _run_linear_solves(dtype, scale * _FULL, b, tol=0.0, max_iter=1)["direct"]
    assert status[0] == nws.STATUS_SINGULAR and iters[0] == 1, (status, iters)
    assert np.all(x == 0.0), x


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_direct_refuses_entries_at_the_largest_finite_value(dtype):
    _check_direct_refuses_large_entries(dtype, float(np.finfo(_np_dtype(dtype)).max))


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_direct_refuses_large_entries_fast_math(dtype):
    # Every cofactor overflows, which fast math may assume away; the row
    # maxima that decide are finite.
    _check_direct_refuses_large_entries(dtype, 2.0**1000 if dtype == ti.f64 else 2.0**120)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
def test_direct_reports_an_overflowing_right_hand_side():
    # J inside the range of f32, but the products of its cofactors with r overflow.
    b = np.array([[1.0, -2.0, 3.0]]) * 2.0**60
    x, status, iters = _run_linear_solves(ti.f32, 2.0**40 * _FULL, b, tol=0.0, max_iter=1)["direct"]
    assert status[0] == nws.STATUS_NONFINITE and iters[0] == 1, (status, iters)
    assert np.all(x == 0.0), x


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
def test_direct_ok_status_does_not_mean_accurate():
    # d = 2.1e-6 in f32, just above 16 eps: the status is that of a solved
    # step, and the bound allows an error of 46 percent.
    M = np.array([[[0.85709494, 0.8888029], [1.1550795, 1.1978139]]], dtype=np.float32).astype(np.float64)
    b = np.array([[1.7458978, 2.3528934]], dtype=np.float32).astype(np.float64)
    x, status, _ = _run_linear_solves(ti.f32, M, b, tol=0.0, max_iter=1)["direct"]
    assert status[0] == nws.STATUS_ITERATION_LIMIT, status
    _assert_direct_bound(ti.f32, M, b, x)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_direct_underflowing_right_hand_side(dtype):
    # J = 2^-20 [[1, 0], [1, e]], b = (0, 2^20 s): b and the solution
    # (0, 2^40 s / e) are normal numbers, the product s of the cofactor 2^-20
    # with b is subnormal. Outside the accuracy contract: the status is
    # STATUS_OK (the residual norm underflows to zero at the seed, so this is
    # the polishing step), and the component is exact with gradual underflow,
    # zero where s is flushed.
    e, s = (2.0**-40, 2.0**-1040) if dtype == ti.f64 else (2.0**-16, 2.0**-133)
    M = 2.0**-20 * np.array([[[1.0, 0.0], [1.0, e]]])
    b = np.array([[0.0, 2.0**20 * s]])
    x, status, iters = _run_linear_solves(dtype, M, b, tol=0.0, max_iter=1)["direct"]
    assert status[0] == nws.STATUS_OK and iters[0] == 0, (status, iters)
    assert x[0, 0] == 0.0 and x[0, 1] in (0.0, 2.0**40 * s / e), x


def _check_direct_subnormal_residual_component(dtype, n):
    # In f32, r = (2^-60, 2^-127) with J = diag(2^40, 2^-20), and the scalar
    # system of their last components. The last component of r is subnormal,
    # every product of the solve and the exact step are normal. The polishing
    # step from a converged seed exposes the step: exact where subnormal
    # operands are kept, with a zero last component where they are flushed.
    if dtype == ti.f64:
        # tiny = 2^-1030; the exact last component of the step is -2^-830.
        large, small, first, tiny_bits, exact = 2.0**200, 2.0**-200, 2.0**-500, np.int64(1 << 44), -(2.0**-830)
    else:
        # tiny = 2^-127; the exact last component of the step is -2^-107.
        large, small, first, tiny_bits, exact = 2.0**40, 2.0**-20, 2.0**-60, np.int32(1 << 22), -(2.0**-107)
    npdt = _np_dtype(dtype)
    J = np.diag([large, small])[2 - n :, 2 - n :].astype(npdt)
    r = np.array([[first, 0.0]], dtype=npdt)
    # Set by its bits: a conversion or a power on the host may flush it too.
    r.view(tiny_bits.dtype)[0, 1] = tiny_bits
    Jf = ti.Matrix.field(n, n, dtype, shape=1)
    rf = ti.Vector.field(n, dtype, shape=1)
    xf = ti.Vector.field(n, dtype, shape=1)
    sf = ti.field(ti.i32, shape=1)
    itf = ti.field(ti.i32, shape=1)
    probe = ti.field(dtype, shape=1)
    Jf.from_numpy(J[None])
    rf.from_numpy(r[:, 2 - n :].copy())
    # Copies keep the bits, so a zero step below comes from the solve.
    assert rf.to_numpy().view(tiny_bits.dtype)[0, n - 1] == tiny_bits

    # The law returns the stored r: a subtraction in it could flush already.
    @ti.func
    def residual(x, params: ti.template()):
        return params[0]

    @ti.func
    def jacobian(x, params: ti.template()):
        return params[1]

    @ti.kernel
    def run():
        for p in rf:
            # Nonzero where this thread or device keeps a subnormal operand.
            probe[p] = rf[p][n - 1] / Jf[p][n - 1, n - 1]
            x, _rho, status, iters = nws.local_newton(
                ti.Vector.zero(dtype, n),
                (rf[p], Jf[p]),
                residual,
                jacobian,
                tol=2 * first,
                max_iter=1,
                linear_solve="direct",
            )
            xf[p], sf[p], itf[p] = x, status, iters

    run()
    kept = probe.to_numpy()[0] != 0.0
    x = xf.to_numpy()[0].astype(np.float64)
    assert sf[0] == nws.STATUS_OK and itf[0] == 0, (sf[0], itf[0])
    assert x[n - 1] == (exact if kept else 0.0), (kept, x)
    if n == 2:
        assert x[0] == -first / large, x


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2])
def test_direct_subnormal_residual_component_strict(dtype, n):
    _check_direct_subnormal_residual_component(dtype, n)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2])
def test_direct_subnormal_residual_component_fast_math(dtype, n):
    _check_direct_subnormal_residual_component(dtype, n)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_direct_solves_a_nonlinear_system(dtype):
    # The cubic system of test_cubic_system_reaches_the_constructed_root.
    rng = np.random.default_rng(11)
    count = 32
    npdt = _np_dtype(dtype)
    eps = _eps(dtype)
    tol = _tol(dtype)
    x_star = rng.uniform(-1.5, 1.5, (count, 3))
    b = (x_star**3 + x_star @ _M.T).astype(npdt).astype(np.float64)
    residual, jacobian = _cubic_law(dtype)
    bf = ti.Vector.field(3, dtype, shape=count)
    Mf = ti.Matrix.field(3, 3, dtype, shape=())
    xf = ti.Vector.field(3, dtype, shape=count)
    sf = ti.field(ti.i32, shape=count)
    bf.from_numpy(b.astype(npdt))
    Mf.from_numpy(_M.astype(npdt))

    @ti.kernel
    def run():
        for p in bf:
            x, _rho, status, _iters = nws.local_newton(
                ti.Vector.zero(dtype, 3), (bf[p], Mf), residual, jacobian, tol=tol, max_iter=40, linear_solve="direct"
            )
            xf[p], sf[p] = x, status

    run()
    assert np.all(sf.to_numpy() == nws.STATUS_OK), sf.to_numpy()
    for p, x in enumerate(xf.to_numpy().astype(np.float64)):
        scale = (np.abs(x) ** 3 + np.abs(_M) @ np.abs(x) + np.abs(b[p])).max()
        smin = np.linalg.svd(_M + np.diag(3.0 * x**2), compute_uv=False)[-1]
        bound = 2.0 * (tol + 32 * eps * scale) / smin
        assert np.abs(x - x_star[p]).max() <= bound, (p, np.abs(x - x_star[p]).max(), bound)


@test_utils.test(arch=NATIVE_ARCHS)
def test_rejects_bad_linear_solve():
    v3 = ti.Vector.field(3, ti.f64, shape=())
    v4 = ti.Vector.field(4, ti.f64, shape=())
    residual, jacobian = _shift_law(ti.f64)

    @ti.kernel
    def four_unknowns():
        nws.local_newton(v4[None], v4[None], residual, jacobian, tol=1e-8, max_iter=1, linear_solve="direct")

    @ti.kernel
    def with_factor():
        nws.local_newton(
            v3[None], v3[None], residual, jacobian, tol=1e-8, max_iter=1, return_factor=True, linear_solve="direct"
        )

    @ti.kernel
    def unknown_name():
        nws.local_newton(v3[None], v3[None], residual, jacobian, tol=1e-8, max_iter=1, linear_solve="cramer")

    with pytest.raises(ti.TaichiSyntaxError, match="supports 1 to 3 unknowns, got 4"):
        four_unknowns()
    with pytest.raises(ti.TaichiSyntaxError, match="forms no LU factor"):
        with_factor()
    with pytest.raises(ti.TaichiSyntaxError, match="linear_solve must be 'pivoted', 'direct' or 'row_scaled'"):
        unknown_name()


# ---------------------------------------------------------------------------
# Operands


@test_utils.test(arch=NATIVE_ARCHS)
def test_rejects_bad_operands():
    v3 = ti.Vector.field(3, ti.f64, shape=())
    v10 = ti.Vector.field(10, ti.f64, shape=())
    s = ti.field(ti.f64, shape=())
    si = ti.field(ti.i32, shape=())
    residual, jacobian = _shift_law(ti.f64)
    s_residual, s_jacobian = _square_law(ti.f64)

    @ti.func
    def short_residual(x, params: ti.template()):
        return ti.Vector([x[0], x[1]], dt=ti.f64)

    @ti.func
    def f32_jacobian(x, params: ti.template()):
        return ti.Matrix.identity(ti.f32, 3)

    @ti.kernel
    def too_long():
        nws.local_newton(v10[None], 0, residual, jacobian, tol=1e-8, max_iter=1)

    @ti.kernel
    def integer_seed():
        nws.local_newton(si[None], 0, s_residual, s_jacobian, tol=1e-8, max_iter=1)

    @ti.kernel
    def python_seed():
        nws.local_newton(1.0, 0, s_residual, s_jacobian, tol=1e-8, max_iter=1)

    @ti.kernel
    def wrong_residual():
        nws.local_newton(v3[None], v3[None], short_residual, jacobian, tol=1e-8, max_iter=1)

    @ti.kernel
    def wrong_jacobian():
        nws.local_newton(v3[None], v3[None], residual, f32_jacobian, tol=1e-8, max_iter=1)

    @ti.kernel
    def flag_not_bool():
        nws.local_newton(v3[None], v3[None], residual, jacobian, tol=1e-8, max_iter=1, accept_failed_step=1)

    @ti.kernel
    def negative_tol():
        nws.local_newton(v3[None], v3[None], residual, jacobian, tol=-1.0, max_iter=1)

    @ti.kernel
    def c_of_one():
        nws.local_newton(v3[None], v3[None], residual, jacobian, tol=1e-8, max_iter=1, c=1.0)

    @ti.kernel
    def negative_count():
        nws.local_newton(v3[None], v3[None], residual, jacobian, tol=1e-8, max_iter=-1)

    @ti.kernel
    def vector_bound_in_scalar_form():
        nws.local_newton(s[None], v3[None], s_residual, s_jacobian, tol=1e-8, max_iter=1, lower=v3[None])

    with pytest.raises(ti.TaichiTypeError, match="length 1 to 9"):
        too_long()
    with pytest.raises(ti.TaichiTypeError, match="supports f32 and f64"):
        integer_seed()
    with pytest.raises(ti.TaichiTypeError, match="Python value"):
        python_seed()
    with pytest.raises(ti.TaichiTypeError, match="residual_fn must return a 3-vector"):
        wrong_residual()
    with pytest.raises(ti.TaichiTypeError, match="jacobian_fn must return a 3x3 matrix of f64"):
        wrong_jacobian()
    with pytest.raises(ti.TaichiSyntaxError, match="accept_failed_step must be a Python bool"):
        flag_not_bool()
    with pytest.raises(ti.TaichiTypeError, match="tol must be >= 0"):
        negative_tol()
    with pytest.raises(ti.TaichiTypeError, match="c must be in"):
        c_of_one()
    with pytest.raises(ti.TaichiTypeError, match="max_iter must be in"):
        negative_count()
    with pytest.raises(ti.TaichiTypeError, match="lower must be a Python number or a scalar"):
        vector_bound_in_scalar_form()
