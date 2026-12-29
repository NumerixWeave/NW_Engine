# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Rank-one jump admissibility."""
import taichi as ti
from taichi.lang.util import taichi_scope
from taichi.nw import tensors as t
from taichi.nw._kin_common import (
    M3,
    SCALAR,
    V3,
    at,
    const,
    determinant,
    inverse,
    local,
    matrix3,
    nonfinite,
    operands,
    product,
    transposed,
    validate,
)
from taichi.nw._status import STATUS_NONFINITE, STATUS_OK, STATUS_OUTSIDE_BOUNDS


def _choose(*cases, otherwise):
    """An i32 local: the value of the first ``(condition, value)`` that holds, else ``otherwise``.

    Selections, not a conjunction of the conditions: a later comparison may
    be of values that are infinite where an earlier condition fails, and with
    ``fast_math`` the result of such a comparison is undefined. A selection
    does not take it up.
    """
    i32 = t._primitive_types.i32
    typed = lambda value: t._Expr(value, dtype=i32) if isinstance(value, int) else value
    result = typed(otherwise)
    for condition, value in reversed(cases):
        result = t._ops.select(condition, typed(value), result)
    return local(result)


def _all_of(*conditions):
    """1 where every condition holds, tested in this order, else 0."""
    result = 1
    for condition in reversed(conditions):
        result = _choose((condition, result), otherwise=0)
    return result


@taichi_scope
def admissible_rank1_jump_form(F, n, c, current, trial, native=False):
    """:func:`admissible_rank1_jump` as one formula or its native body.

    The projection flag is a value of the element type, 0 or 1. Every value is
    computed, also where a status or a bound rejects the point; a rejected
    point divides by one instead of a zero length or fraction.
    """
    name = "admissible_rank1_jump"
    values, dt = operands(
        name, F=(F, M3), n=(n, V3), c=(c, SCALAR), current=(current, V3), trial=(trial, V3)
    )
    if t._native.use_native(name, dt, native, "ti.nw.kinematics." + name):
        return tuple(t._native.insert(name, values, "ti.nw.kinematics." + name))
    F, n, c, current, trial = values
    zero, half, one = const(dt, 0.0), const(dt, 0.5), const(dt, 1.0)
    select = t._ops.select
    vector = lambda entry: local(t._make_matrix([entry(i) for i in range(3)], dt))
    dot = lambda a, b: local(t._sum([at(a, i) * at(b, i) for i in range(3)]))

    B, _, code = inverse(F)
    q = product(transposed(B, dt), n, dt)
    length = local(t._ops.sqrt(dot(q, q)))
    bad = local(nonfinite(length) | nonfinite(c) | nonfinite(dot(current, q)) | nonfinite(dot(trial, q)))
    fraction = _all_of(length > zero, c > zero, c < one)
    inside = local(_choose((code == STATUS_OK, _choose((bad, 0), otherwise=fraction)), otherwise=0) == 1)
    # The bounds along the unit vector m of q, and both vectors on it.
    divisor, c = local(select(inside, length, one)), local(select(inside, c, half))
    rest = local(one - c)
    m = vector(lambda i: at(q, i) / divisor)
    lo, hi = local(-c / divisor), local(rest / divisor)
    x, y = dot(current, m), dot(trial, m)
    between = local(_all_of(inside, lo < x, x < hi) == 1)
    beyond = _choose((y <= lo, 1), (y >= hi, 1), otherwise=0)
    projected = local(_choose((between, beyond), otherwise=0) == 1)
    shift = local((x + select(y <= lo, lo, hi)) * half - y)
    a = vector(lambda i: select(projected, at(trial, i) + shift * at(m, i), at(trial, i)))
    jump = matrix3(lambda i, j: at(a, i) * at(n, j), dt)
    plus = determinant(matrix3(lambda i, j: at(F, i, j) + at(jump, i, j) / c, dt))
    minus = determinant(matrix3(lambda i, j: at(F, i, j) - at(jump, i, j) / rest, dt))
    phases = _choose(
        (nonfinite(plus) | nonfinite(minus), STATUS_NONFINITE),
        (plus > zero, _choose((minus > zero, STATUS_OK), otherwise=STATUS_OUTSIDE_BOUNDS)),
        otherwise=STATUS_OUTSIDE_BOUNDS,
    )
    accepted = _choose((bad, STATUS_NONFINITE), (between, phases), otherwise=STATUS_OUTSIDE_BOUNDS)
    status = _choose((code == STATUS_OK, accepted), otherwise=code)
    return a, select(inside, lo, zero), select(inside, hi, zero), select(projected, one, zero), status


@ti.func
@t._with_native_note
def admissible_rank1_jump(F, n, c, current, trial, native: ti.template() = False):
    """Return jump, lower and upper bounds along normalized F^-T n, projection flag and status.

    Bisect from current to the violated bound. STATUS_OUTSIDE_BOUNDS reports
    c outside (0, 1), a zero normal, an infeasible current component or
    a nonpositive phase determinant. Nonfinite checks return STATUS_NONFINITE.
    Discard the jump unless the status is STATUS_OK.
    """
    validate("admissible_rank1_jump", F, (n, (3,)), (c, ()), (current, (3,)), (trial, (3,)))
    a, lo, hi, moved, status = admissible_rank1_jump_form(F, n, c, current, trial, native=native)
    projected = ti.select(moved > 0, 1, 0)
    return a, lo, hi, projected, status
