# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
from taichi.lang import ops
from taichi.lang.exception import TaichiTypeError
from taichi.lang.expr import Expr
from taichi.lang.impl import static
from taichi.lang.kernel_impl import func
from taichi.lang.matrix import Matrix, Vector
from taichi.nw import solvers as s
from taichi.nw._anderson_ls import _matrix
from taichi.types.annotations import template


@func
def _project(x, M, limit, n: template(), dt: template()):
    status = s.STATUS_OK
    zero = ops.cast(0, dt)
    pending = 0
    for i in static(range(n)):
        if x[i] < zero:
            pending = 1
        if not s._finite(x[i], dt):
            status = s.STATUS_NONFINITE
        for j in static(range(n)):
            if not s._finite(M[i, j], dt):
                status = s.STATUS_NONFINITE
            if static(i != j):
                M[i, j] = -M[i, j]
    if limit < 0 and status == s.STATUS_OK:
        status = s.STATUS_OUTSIDE_BOUNDS
    steps = 0
    while pending and steps < limit and status == s.STATUS_OK:
        A = Matrix.identity(dt, n)
        b = Vector.zero(dt, n)
        for i in static(range(n)):
            if x[i] <= zero:
                # A single phase has no recipient. Only its pivot matters,
                # so leave the RHS zero to avoid an unused overflowing quotient.
                if static(n > 1):
                    b[i] = -x[i]
                for j in static(range(n)):
                    A[i, j] = ops.select(x[j] <= zero, M[i, j], zero)
        correction = Vector.zero(dt, n)
        if static(n <= 3):
            # The Newton helper solves A p = -r. Identity padding contributes
            # unit factors to both the determinant and its relative threshold.
            direct, candidate = s._direct_direction(A, -b, n, dt)
            status = s._shared_status(direct)
            if direct == s.STATUS_OK:
                correction = candidate
            if static(n > 1):
                if direct != s.STATUS_OK:
                    fallback, correction = s._factor_solve(A, b)
                    status = s._shared_status(fallback)
        elif static(n in s._FACTOR_SOLVE_ORDERS):
            code, correction = s._factor_solve(A, b)
            status = s._shared_status(code)
        else:
            factor = s.lu_factor(A)
            status = s._shared_status(factor.status)
            correction = s.lu_solve(factor, b)
        pending = 0
        for i in static(range(n)):
            if x[i] <= zero:
                x[i] = zero
            else:
                for j in static(range(n)):
                    x[i] += M[i, j] * correction[j]
            if not s._finite(x[i], dt):
                status = s.STATUS_NONFINITE
            if x[i] < zero:
                pending = 1
        steps += 1
    if status == s.STATUS_OK:
        total = x.sum()
        if pending:
            status = s.STATUS_ITERATION_LIMIT
        elif not s._finite(total, dt):
            status = s.STATUS_NONFINITE
        elif total <= zero:
            status = s.STATUS_OUTSIDE_BOUNDS
        else:
            x = x / total
    if status != s.STATUS_OK:
        x = Vector.zero(dt, n)
    return x, status


def weighted_simplex_project(phi, M, max_iter=None):
    """Return (normalized vector, status) for 1..9 phases of matching f32 or f64.

    Normalize nonnegative inputs directly. Otherwise negate off-diagonals
    of M to form W. For A = {i: phi[i] <= 0},
    solve W_AA u = -phi_A, add W_IA u to the complement and zero A.
    Repeat while negative components remain. Each repeat adds an index,
    so max_iter defaults to and is capped at the vector length.
    Order one checks the scalar pivot with a zero RHS. Orders two and
    three use the row limits and determinant test of local_newton's direct
    solve. Refusal or a nonfinite solution triggers equilibrated LU.
    At orders 2–3 singularity requires both direct refusal and LU rejection.
    At orders 4–9 only LU runs. It rejects scaled pivots at most 16 eps.
    Failure returns zeros with SINGULAR for a rejected pivot,
    OUTSIDE_BOUNDS for zero mass or a negative runtime cap,
    ITERATION_LIMIT for exhaustion or NONFINITE for nonfinite data.
    """
    matrix, n, dt = _matrix("weighted_simplex_project", M)
    x = Expr(phi)
    if s._shape_of(x) != (n,) or x.element_type() != dt:
        raise TaichiTypeError("phi must be a vector matching M in size and dtype")
    limit = s._count_operand("max_iter", n if max_iter is None else max_iter, "weighted_simplex_project")
    return _project(x, matrix, ops.min(n, limit), n, dt)
