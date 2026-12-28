"""Trust-region minimization of quadratic, double-well and degenerate local energies."""

import numpy as np
import pytest

import taichi as ti
from taichi.lang.expr import Expr
from taichi.nw import _trust, solvers
from tests import test_utils

A = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
B = np.array([1.0, -2.0, 0.5])
ARCHS = [ti.cpu, ti.cuda]
ROWS, RHS = A.tolist(), B.tolist()


def _quadratic(dtype):
    """Kernel minimizing x.A x / 2 - b.x; mode selects the law variant."""
    out = ti.Vector.field(3, dtype, shape=())
    status, iters = [ti.field(ti.i32, shape=()) for _ in range(2)]

    @ti.func
    def evaluate(x, mode: ti.template()):
        matrix = ti.Matrix(ROWS, dtype)
        g = matrix @ x - ti.Vector(RHS, dtype)
        r = ti.cast(0, dtype)
        if ti.static(mode == "residual"):
            r = ti.cast(1, dtype)
        return g, matrix, r

    @ti.func
    def decrease(x, dx, g, mode: ti.template()):
        change = g.dot(dx) + ti.cast(0.5, dtype) * dx.dot(ti.Matrix(ROWS, dtype) @ dx)
        if ti.static(mode == "ascent"):
            change = ti.cast(1, dtype)
        return change

    @ti.kernel
    def run(seed: ti.types.vector(3, dtype), tol: dtype, limit: ti.i32, active: ti.i32, radius: dtype,
            mode: ti.template(), scaled: ti.template()):
        x = seed
        code = 0
        count = 0
        if ti.static(scaled):
            x, code, count = solvers.local_trust_minimize(
                seed, mode, evaluate, decrease, tol=tol, max_iter=limit, active_n=active, radius=radius,
                scale=ti.Vector([0.5, 2.0, 4.0], dtype))
        else:
            x, code, count = solvers.local_trust_minimize(
                seed, mode, evaluate, decrease, tol=tol, max_iter=limit, active_n=active, radius=radius)
        out[None], status[None], iters[None] = x, code, count

    def call(seed=(0, 0, 0), limit=60, active=3, radius=0.05, mode="plain", scaled=False):
        tol = 1e-10 if dtype == ti.f64 else 1e-4
        run(ti.Vector(list(seed), dtype), tol, limit, active, radius, mode, scaled)
        return out.to_numpy(), status[None], iters[None]

    return call


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_quadratic(dtype):
    call = _quadratic(dtype)
    atol = 1e-8 if dtype == ti.f64 else 1e-3
    exact = np.linalg.solve(A, B)
    x, status, iters = call()
    assert status == solvers.STATUS_OK and 2 <= iters <= 12
    np.testing.assert_allclose(x, exact, atol=atol)
    # Scaling changes the path, not the minimizer.
    x, status, _ = call(scaled=True)
    assert status == solvers.STATUS_OK
    np.testing.assert_allclose(x, exact, atol=atol)
    # The inactive unknown keeps its seed and enters the others' gradient.
    x, status, _ = call(seed=(0, 0, 7), active=2)
    assert status == solvers.STATUS_OK and x[2] == 7
    np.testing.assert_allclose(x[:2], np.linalg.solve(A[:2, :2], B[:2] - 7*A[:2, 2]), atol=10*atol)
    x, status, iters = call(limit=3)
    assert status == solvers.STATUS_ITERATION_LIMIT and iters == 3
    assert np.all(np.isfinite(x)) and np.any(x != 0)


def _check_default_scale(dtype, monkeypatch):
    types = []
    minimize = _trust._minimize

    def record(x0, scale, *args):
        types.append(Expr(scale).element_type())
        return minimize(x0, scale, *args)

    monkeypatch.setattr(_trust, "_minimize", record)
    x, status, _ = _quadratic(dtype)()
    assert types and all(t == dtype for t in types)
    assert status == solvers.STATUS_OK
    np.testing.assert_allclose(x, np.linalg.solve(A, B), atol=1e-8 if dtype == ti.f64 else 1e-3)


@test_utils.test(arch=ARCHS, default_fp=ti.f32)
def test_default_scale_f64(monkeypatch):
    _check_default_scale(ti.f64, monkeypatch)


@test_utils.test(arch=ARCHS, default_fp=ti.f64)
def test_default_scale_f32(monkeypatch):
    # Also the norms stay in f32: their finite test reads the bits of an i32.
    _check_default_scale(ti.f32, monkeypatch)


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_failures(dtype):
    call = _quadratic(dtype)
    x, status, iters = call(mode="ascent")
    assert status == solvers.STATUS_LINE_SEARCH_FAILED and iters == 1 and not x.any()
    # A NaN seed gives a NaN gradient at run time, under fast math too.
    x, status, iters = call(seed=(float("nan"), 0, 0))
    assert status == solvers.STATUS_NONFINITE and iters == 1 and np.isnan(x[0])
    # The gradient converges but the further measure never does.
    _, status, _ = call(mode="residual")
    assert status in (solvers.STATUS_LINE_SEARCH_FAILED, solvers.STATUS_ITERATION_LIMIT)
    for bad in (dict(active=-1), dict(active=4), dict(radius=0.0), dict(radius=2.0)):
        x, status, iters = call(**bad)
        assert status == solvers.STATUS_OUTSIDE_BOUNDS and iters == 0 and not x.any()


H6 = np.diag(np.arange(1.0, 7.0)) + 0.125
B6 = np.array([1.0, -2.0, 0.5, 3.0, -1.0, 2.0])
SEED6 = np.array([0.5, -0.25, 0.75, 1.5, -2.0, 3.0])


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_active_counts(dtype):
    """Zero, three and six active unknowns of six; the others keep their seed."""
    out = ti.Vector.field(6, dtype, shape=())
    status, iters, calls = [ti.field(ti.i32, shape=()) for _ in range(3)]
    rows, rhs = H6.tolist(), B6.tolist()

    @ti.func
    def evaluate(x, p: ti.template()):
        calls[None] += 1
        matrix = ti.Matrix(rows, dtype)
        return matrix @ x - ti.Vector(rhs, dtype), matrix, ti.cast(0, dtype)

    @ti.func
    def decrease(x, dx, g, p: ti.template()):
        calls[None] += 1
        return g.dot(dx) + ti.cast(0.5, dtype) * dx.dot(ti.Matrix(rows, dtype) @ dx)

    @ti.kernel
    def run(seed: ti.types.vector(6, dtype), tol: dtype, active: ti.i32):
        x, code, count = solvers.local_trust_minimize(
            seed, 0, evaluate, decrease, tol=tol, max_iter=80, active_n=active, radius=1.0, max_radius=8.0)
        out[None], status[None], iters[None] = x, code, count

    @ti.kernel
    def run_static_zero(seed: ti.types.vector(6, dtype), tol: dtype):
        x, code, count = solvers.local_trust_minimize(seed, 0, evaluate, decrease, tol=tol, max_iter=80, active_n=0)
        out[None], status[None], iters[None] = x, code, count

    fp = np.float64 if dtype == ti.f64 else np.float32
    tol, atol = (1e-10, 1e-8) if dtype == ti.f64 else (1e-4, 1e-3)
    seed = ti.Vector(SEED6.tolist(), dtype)
    for zero in (lambda: run(seed, tol, 0), lambda: run_static_zero(seed, tol)):
        calls[None] = 0
        status[None] = iters[None] = -1
        zero()
        assert status[None] == solvers.STATUS_OK and iters[None] == 0 and calls[None] == 0
        assert out.to_numpy().tolist() == SEED6.astype(fp).tolist()
    for active in (3, 6):
        run(seed, tol, active)
        x = out.to_numpy()
        assert status[None] == solvers.STATUS_OK and iters[None] >= 2
        assert x[active:].tolist() == SEED6[active:].astype(fp).tolist()
        want = np.linalg.solve(H6[:active, :active], B6[:active] - H6[:active, active:] @ SEED6[active:])
        np.testing.assert_allclose(x[:active], want, atol=10*atol)
    # The seed comes back as it is, a NaN included.
    calls[None] = 0
    run(ti.Vector([float("nan")] + SEED6[1:].tolist(), dtype), tol, 0)
    assert status[None] == solvers.STATUS_OK and np.isnan(out.to_numpy()[0]) and calls[None] == 0


def _line(dtype, mode):
    """E = (x - 1)^2 / 2 in one unknown. Every trial step is logged; mode selects a faulty energy change."""
    out = ti.field(dtype, shape=())
    fault = ti.field(dtype, shape=())
    status, iters, trials = [ti.field(ti.i32, shape=()) for _ in range(3)]
    steps = ti.field(dtype, shape=16)

    @ti.func
    def evaluate(x, p: ti.template()):
        return x - 1, ti.Matrix.identity(dtype, 1), ti.cast(0, dtype)

    @ti.func
    def decrease(x, dx, g, p: ti.template()):
        change = g.dot(dx) + ti.cast(0.5, dtype) * dx.dot(dx)
        if ti.static(mode == "reject_first"):
            if trials[None] == 0:
                change = ti.cast(1, dtype)
        if ti.static(mode == "fault"):
            change = fault[None]
        steps[trials[None]] = dx[0]
        trials[None] += 1
        return change

    @ti.kernel
    def run(seed: dtype, tol: dtype, limit: ti.i32, radius: dtype):
        x, code, count = solvers.local_trust_minimize(
            ti.Vector([seed], dtype), 0, evaluate, decrease, tol=tol, max_iter=limit, radius=radius, max_radius=1.0)
        out[None], status[None], iters[None] = x[0], code, count

    def call(seed, limit, radius, tol=None, bad=0.0):
        trials[None] = 0
        fault[None] = bad
        run(seed, (1e-10 if dtype == ti.f64 else 1e-4) if tol is None else tol, limit, radius)
        return out[None], status[None], iters[None], steps.to_numpy()[:trials[None]]

    return call


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_trajectory(dtype):
    rtol = 1e-12 if dtype == ti.f64 else 1e-5
    # Pass 1: the Newton step 1 is cut to the radius 0.4 and refused, then 0.1 is taken.
    # The radius 0.1 doubles (full gain; the step before shrinking was longer than 0.9 of it).
    # Pass 2: the Newton step 0.9 is cut to the radius 0.2 and taken. The limit ends the run there.
    x, status, iters, steps = _line(dtype, "reject_first")(0.0, 2, 0.4)
    assert status == solvers.STATUS_ITERATION_LIMIT and iters == 2
    np.testing.assert_allclose(steps, [0.4, 0.1, 0.2], rtol=rtol)
    np.testing.assert_allclose(x, 0.3, rtol=10*rtol)
    # Without the refusal the first step is taken and the radius doubles from 0.4.
    x, status, iters, steps = _line(dtype, "plain")(0.0, 2, 0.4)
    assert status == solvers.STATUS_ITERATION_LIMIT and iters == 2
    np.testing.assert_allclose(steps, [0.4, 0.6], rtol=rtol)
    np.testing.assert_allclose(x, 1.0, rtol=10*rtol)
    # One more pass sees the zero gradient and stops without a step.
    x, status, iters, steps = _line(dtype, "plain")(0.0, 9, 0.4)
    assert status == solvers.STATUS_OK and iters == 3 and len(steps) == 2


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_nonfinite_change_and_tolerance(dtype):
    call = _line(dtype, "fault")
    for bad in (float("-inf"), float("inf"), float("nan")):
        # The trial is not taken: x is the seed, after one evaluation and one trial.
        x, status, iters, steps = call(0.0, 9, 1.0, bad=bad)
        assert status == solvers.STATUS_NONFINITE and iters == 1 and x == 0.0 and len(steps) == 1
    # After an accepted step the fault leaves that iterate.
    first = _line(dtype, "plain")(0.0, 1, 0.4)[0]
    for bad in (float("nan"), float("inf")):
        x, status, iters, steps = _line(dtype, "plain")(first, 9, 0.4, tol=bad)
        assert status == solvers.STATUS_NONFINITE and iters == 0 and x == first and len(steps) == 0


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_negative_curvature(dtype):
    """E = (x0^2 - 1)^2 / 4 + x1^2 has a saddle at the origin and minima at x0 = +-1."""
    out = ti.Vector.field(2, dtype, shape=())
    status = ti.field(ti.i32, shape=())

    @ti.func
    def energy(x):
        return ti.cast(0.25, dtype) * (x[0] * x[0] - 1) ** 2 + x[1] * x[1]

    @ti.func
    def evaluate(x, flat: ti.template()):
        g = ti.Vector([x[0] ** 3 - x[0], 2 * x[1]], dtype)
        H = ti.Matrix([[3 * x[0] * x[0] - 1, 0], [0, 2]], dtype)
        if ti.static(flat):
            g, H = g * 0, H * 0
        return g, H, ti.cast(0, dtype)

    @ti.func
    def decrease(x, dx, g, flat: ti.template()):
        return energy(x + dx) - energy(x)

    @ti.kernel
    def run(seed: ti.types.vector(2, dtype), tol: dtype, flat: ti.template()):
        x, code, _ = solvers.local_trust_minimize(seed, flat, evaluate, decrease, tol=tol, max_iter=60)
        out[None], status[None] = x, code

    tol, atol = (1e-10, 1e-8) if dtype == ti.f64 else (1e-4, 1e-3)
    for x0, sign in ((0.0, 0), (0.25, 1), (-0.25, -1)):
        run(ti.Vector([x0, 0.5], dtype), tol, False)
        x = out.to_numpy()
        assert status[None] == solvers.STATUS_OK
        # From the saddle either minimum is a valid result.
        np.testing.assert_allclose([abs(x[0]) if sign == 0 else sign*x[0], x[1]], [1, 0], atol=atol)
    # No curvature and no gradient: the Hessian is not positive definite and nothing descends.
    run(ti.Vector([1.0, 2.0], dtype), tol, True)
    assert status[None] == solvers.STATUS_SINGULAR
    assert out.to_numpy().tolist() == [1, 2]


@test_utils.test(arch=ti.cpu)
def test_operands():
    @ti.func
    def evaluate(x, p: ti.template()):
        return x, ti.Matrix.identity(ti.f64, 2), ti.cast(0.0, ti.f64)

    @ti.func
    def decrease(x, dx, g, p: ti.template()):
        return g.dot(dx)

    @ti.func
    def short(x, p: ti.template()):
        return x, ti.Matrix.identity(ti.f64, 3), ti.cast(0.0, ti.f64)

    @ti.kernel
    def scalar_seed():
        solvers.local_trust_minimize(ti.cast(1.0, ti.f64), 0, evaluate, decrease, tol=1e-8, max_iter=4)

    @ti.kernel
    def bad_active():
        solvers.local_trust_minimize(ti.Vector([1.0, 2.0], ti.f64), 0, evaluate, decrease, tol=1e-8, max_iter=4, active_n=3)

    @ti.kernel
    def bad_scale():
        solvers.local_trust_minimize(ti.Vector([1.0, 2.0], ti.f64), 0, evaluate, decrease, tol=1e-8,
                                     max_iter=4, scale=ti.Vector([1.0, 1.0], ti.f32))

    @ti.kernel
    def bad_law():
        solvers.local_trust_minimize(ti.Vector([1.0, 2.0], ti.f64), 0, short, decrease, tol=1e-8, max_iter=4)

    @ti.kernel
    def negative_tol():
        solvers.local_trust_minimize(ti.Vector([1.0, 2.0], ti.f64), 0, evaluate, decrease, tol=-1.0, max_iter=4)

    for kernel in (scalar_seed, bad_active, bad_scale, bad_law, negative_tol):
        with pytest.raises(ti.TaichiTypeError, match="local_trust_minimize"):
            kernel()
