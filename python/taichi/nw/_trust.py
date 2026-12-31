# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
from taichi.lang import ops
from taichi.lang.exception import TaichiTypeError
from taichi.lang.expr import Expr
from taichi.lang.impl import static
from taichi.lang.kernel_impl import func
from taichi.lang.matrix import Matrix, Vector, make_matrix
from taichi.nw import _native, solvers as s
from taichi.nw._curvature import _jacobi_dir
from taichi.types.annotations import template
from taichi.types.primitive_types import f32, f64, i32

_NAME = "local_trust_minimize"
# Relative threshold of the Cholesky diagonal and the curvature below which a
# direction counts as descending, by dtype.
SPD_RTOL = {"f32": 1e-5, "f64": 1e-12}
CURVATURE_TOL = {"f32": 1e-4, "f64": 1e-10}
# Jacobi sweeps and relative off-diagonal tolerance of the curvature direction.
_SWEEPS = 30
_SWEEP_RTOL = {"f32": 2.0**-20, "f64": 2.0**-49}


def _check_law(g, H, extra, n, dt):
    for role, value, shape in (("gradient", g, (n,)), ("Hessian", H, (n, n)), ("residual", extra, ())):
        expr = Expr(value)
        if s._shape_of(expr) != shape or expr.element_type() != dt:
            raise TaichiTypeError(
                f"{_NAME}: evaluate_fn must return (n-vector, n x n matrix, scalar) of {dt}; its {role} has"
                f" shape {s._shape_of(expr)} of {expr.element_type()}"
            )


def _check_decrease(value, dt):
    expr = Expr(value)
    if expr.is_tensor() or expr.element_type() != dt:
        raise TaichiTypeError(f"{_NAME}: decrease_fn must return a scalar of {dt}")


@func
def _minimize(x0, scale, active, tol, max_iter, radius0, max_radius, max_shrinks, spd_rtol, curvature_tol,
              sweep_rtol, params: template(), evaluate_fn: template(), decrease_fn: template(),
              n: template(), dt: template()):
    zero = ops.cast(0, dt)
    one = ops.cast(1, dt)
    x = x0
    radius = radius0
    # ITERATION_LIMIT doubles as the running state, as in local_newton.
    status = s.STATUS_ITERATION_LIMIT
    if active < 0 or active > n or not radius0 > zero or not max_radius >= radius0 or tol < zero:
        status = s.STATUS_OUTSIDE_BOUNDS
    # A NaN tolerance passes every comparison above and would never be met.
    if not s._finite(tol, dt):
        status = s.STATUS_NONFINITE
    for a in static(range(n)):
        if not s._finite(scale[a], dt):
            status = s.STATUS_NONFINITE
        elif scale[a] <= zero and status == s.STATUS_ITERATION_LIMIT:
            status = s.STATUS_OUTSIDE_BOUNDS
    # Nothing to minimize: the seed is the answer and the law is not called.
    if active == 0 and status == s.STATUS_ITERATION_LIMIT:
        status = s.STATUS_OK
    iters = 0
    running = 1
    while running == 1:
        if status != s.STATUS_ITERATION_LIMIT or iters >= max_iter:
            running = 0
        else:
            iters += 1
            g, H, extra = evaluate_fn(x, params)
            _check_law(g, H, extra, n, dt)
            # Scaled unknowns y = x / scale; inactive rows are an identity block with no gradient.
            gs = Vector.zero(dt, n)
            Hs = Matrix.identity(dt, n)
            peak = one
            for a in static(range(n)):
                if a < active:
                    gs[a] = scale[a] * g[a]
                    for b in static(range(n)):
                        if b < active:
                            Hs[a, b] = scale[a] * H[a, b] * scale[b]
                            peak = ops.max(peak, abs(Hs[a, b]))
            factor = s.cholesky_factor(Hs, diag_tol=spd_rtol * peak)
            # The default eps of norm() has the default float type, which would widen an f32 norm to f64.
            gnorm = gs.norm(zero)
            if factor.status == s.STATUS_NONFINITE or not s._finite(gnorm, dt) or not s._finite(extra, dt):
                status = s.STATUS_NONFINITE
            elif factor.status == s.STATUS_OK and gnorm <= tol and extra <= tol:
                status = s.STATUS_OK
            else:
                p = Vector.zero(dt, n)
                if factor.status == s.STATUS_OK:
                    p = s.cholesky_solve(factor, -gs)
                    length = p.norm(zero)
                    if length > radius:
                        p = p * (radius / length)
                else:
                    mode, curvature, found = _jacobi_dir(Hs, active, sweep_rtol, _SWEEPS)
                    usable = found == s.STATUS_OK or found == s.STATUS_ITERATION_LIMIT
                    if usable and curvature < -curvature_tol:
                        p = radius * mode
                        if gs.dot(p) > zero:
                            p = -p
                    else:
                        status = s.STATUS_SINGULAR
                if status == s.STATUS_ITERATION_LIMIT:
                    # The length before any shrink decides whether the radius grows.
                    length = p.norm(zero)
                    accepted = 0
                    trials = 0
                    while accepted == 0 and trials < max_shrinks:
                        trials += 1
                        predicted = -gs.dot(p) - ops.cast(0.5, dt) * p.dot(Hs @ p)
                        if predicted > zero and s._finite(predicted, dt):
                            dx = scale * p
                            change = decrease_fn(x, dx, g, params)
                            _check_decrease(change, dt)
                            actual = -change
                            if not s._finite(change, dt):
                                # An infinite decrease must not commit the step; x stays.
                                status = s.STATUS_NONFINITE
                                trials = max_shrinks
                            elif actual > ops.cast(0.1, dt) * predicted:
                                x = x + dx
                                accepted = 1
                                if actual > ops.cast(0.75, dt) * predicted and length >= ops.cast(0.9, dt) * radius:
                                    radius = ops.min(ops.cast(2, dt) * radius, max_radius)
                        if accepted == 0:
                            radius = radius * ops.cast(0.25, dt)
                            p = p * ops.cast(0.25, dt)
                    if accepted == 0 and status == s.STATUS_ITERATION_LIMIT:
                        status = s.STATUS_LINE_SEARCH_FAILED
    return x, status, iters


def local_trust_minimize(x0, params, evaluate_fn, decrease_fn, *, tol, max_iter, scale=None, active_n=None,
                         radius=0.05, max_radius=1.0, max_shrinks=8, spd_rtol=None, curvature_tol=None):
    """Trust-region minimization of a local energy at one point; returns ``(x, status, iters)``.

    Operands:

    * ``x0``: the seed, a local n-vector of f32 or f64, ``1 <= n <= 9``. Its
      dtype is the dtype of every computation.
    * ``params``: point data handed unchanged to both functions (a local
      value, a tuple, a field, a struct), which declare it ``ti.template()``.
    * ``evaluate_fn(x, params)``: a ``ti.func`` returning ``(g, H, r)``: the
      gradient (n-vector), the symmetric Hessian (n x n, read in full) and a
      further scalar measure that must also fall to ``tol`` (return zero
      when the gradient is the only test).
    * ``decrease_fn(x, dx, g, params)``: a ``ti.func`` returning the energy
      change ``E(x + dx) - E(x)`` as a scalar; ``g`` is the gradient that
      ``evaluate_fn`` returned at ``x``. Forming the change term by term is
      more accurate than subtracting two energies.
    * ``tol >= 0``, ``radius > 0``, ``max_radius >= radius``: Python numbers
      or scalars of the dtype. ``max_iter`` and ``max_shrinks``: Python ints
      ``>= 0`` or i32/i64 scalars.
    * ``scale``: None (ones) or an n-vector of positive scales. The
      iteration works in ``y = x / scale``: gradient ``scale g``, Hessian
      ``scale H scale``, and the radius bounds the norm of the step in ``y``.
    * ``active_n``: None (n) or the number of leading active unknowns, a
      Python int or an i32 scalar in ``[0, n]``. The other entries of ``x``
      keep their seed values and take no part in the tests, but
      ``evaluate_fn`` still receives them in ``x``. With zero the call
      returns the seed with ``STATUS_OK`` and ``iters = 0`` and calls
      neither function.
    * ``spd_rtol``, ``curvature_tol``: None for ``SPD_RTOL`` and
      ``CURVATURE_TOL`` of the dtype (``1e-12`` and ``1e-10`` in f64,
      ``1e-5`` and ``1e-4`` in f32), or Python numbers ``>= 0``.

    Each pass calls ``evaluate_fn`` once and factors the scaled Hessian with
    ``cholesky_factor``; a diagonal value at or below
    ``spd_rtol * max(1, max |scaled H|)`` marks it not positive definite.
    The pass ends the iteration with ``STATUS_OK`` when the factor exists,
    the norm of the scaled gradient is at most ``tol`` and ``r <= tol``.
    Otherwise the step is the Newton step from ``cholesky_solve``, cut to the
    radius, or, without a factor, the direction of least curvature from
    Jacobi sweeps at the full radius, signed so that it does not
    ascend. The step is accepted when the quadratic model predicts a
    decrease and ``decrease_fn`` reports more than a tenth of it; else step
    and radius are divided by four, up to ``max_shrinks`` trials. After an
    accepted step whose decrease exceeds three quarters of the prediction
    and whose length before shrinking was at least 0.9 of the radius, the
    radius doubles, up to ``max_radius``.

    ``STATUS_OK`` states three things about the returned ``x``, all from the
    last ``evaluate_fn`` call: the scaled active Hessian has a Cholesky
    factor at the threshold above, the scaled gradient norm is at most
    ``tol`` and ``r <= tol``. It does not state that ``x`` is a minimizer
    to better than ``tol`` allows (with a gradient of size ``tol`` the
    energy can still fall), that the minimum is global, or that the Hessian
    is positive definite by more than the threshold. A caller that needs a
    certificate factors the Hessian it stores.

    Status: ``STATUS_OK`` (0) converged; ``STATUS_NONFINITE`` (2) a
    non-finite Hessian entry, gradient norm, ``r``, scale or tolerance, or
    a non-finite value from ``decrease_fn`` (the trial is not taken);
    ``STATUS_ITERATION_LIMIT`` (16) ``max_iter`` passes without convergence
    (the last pass's step is taken and not tested again);
    ``STATUS_LINE_SEARCH_FAILED`` (17) no trial was accepted;
    ``STATUS_OUTSIDE_BOUNDS`` (18) a runtime ``active_n``, radius, tolerance
    or scale outside its range; ``STATUS_SINGULAR`` (19) the Hessian is not
    positive definite and its least curvature is not below
    ``-curvature_tol``, so no negative-curvature step qualifies. ``x`` is the last
    accepted iterate with every status and ``iters`` the number of
    ``evaluate_fn`` calls. The factor of the final Hessian is not returned:
    a caller that keeps one factors the Hessian it stores.

    Native bodies perform the Cholesky factorization and solve. Inline Jacobi sweeps compute the
    curvature direction. The operation runs on x64, arm64 and CUDA and cannot be differentiated.
    """
    _native.check_native_context(f"ti.nw.solvers.{_NAME}")
    if not callable(evaluate_fn) or not callable(decrease_fn):
        raise TaichiTypeError(f"{_NAME}: evaluate_fn and decrease_fn must be ti.func callables")
    if isinstance(x0, (bool, int, float)):
        raise TaichiTypeError(f"{_NAME}: x0 must be a Taichi f32 or f64 vector, got the Python value {x0!r}")
    seed = Expr(x0)
    shape = s._shape_of(seed)
    dt = seed.element_type()
    if dt not in (f32, f64):
        raise TaichiTypeError(f"{_NAME} supports f32 and f64, got element type {dt}")
    if len(shape) != 1 or not 1 <= shape[0] <= 9:
        raise TaichiTypeError(f"{_NAME}: x0 must be a vector of length 1 to 9, got shape {shape}")
    n = shape[0]
    key = s._float_key(dt)
    if scale is None:
        # A Vector built outside a ti.func loses its dtype when it is passed to one.
        scales = make_matrix([Expr(1.0, dtype=dt)] * n, dt)
    else:
        scales = Expr(scale)
        if s._shape_of(scales) != (n,) or scales.element_type() != dt:
            raise TaichiTypeError(f"{_NAME}: scale must be a {n}-vector of {dt}")
    if active_n is None:
        active_n = n
    if isinstance(active_n, bool):
        raise TaichiTypeError(f"{_NAME}: active_n must be an integer, got bool")
    if isinstance(active_n, int):
        if not 0 <= active_n <= n:
            raise TaichiTypeError(f"{_NAME}: active_n must be in [0, {n}], got {active_n}")
        active = Expr(active_n, dtype=i32)
    else:
        active = Expr(active_n)
        if active.is_tensor() or active.element_type() != i32:
            raise TaichiTypeError(f"{_NAME}: active_n must be a Python int or an i32 scalar")

    def real(name, value, low):
        return s._real_operand(name, value, dt, low, owner=_NAME)

    for name, value in (("spd_rtol", spd_rtol), ("curvature_tol", curvature_tol)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise TaichiTypeError(f"{_NAME}: {name} must be None or a Python number")
    return _minimize(
        seed,
        scales,
        active,
        real("tol", tol, 0.0),
        s._count_operand("max_iter", max_iter, _NAME),
        real("radius", radius, 0.0),
        real("max_radius", max_radius, 0.0),
        s._count_operand("max_shrinks", max_shrinks, _NAME),
        real("spd_rtol", SPD_RTOL[key] if spd_rtol is None else spd_rtol, 0.0),
        real("curvature_tol", CURVATURE_TOL[key] if curvature_tol is None else curvature_tol, 0.0),
        Expr(_SWEEP_RTOL[key], dtype=dt),
        params,
        evaluate_fn,
        decrease_fn,
        n,
        dt,
    )
