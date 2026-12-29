# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Green-Lagrange strain."""
import taichi as ti
from taichi.lang.util import taichi_scope
from taichi.nw import tensors as t
from taichi.nw._kin_common import M3, at, const, matrix3, operands, product, transposed, validate


@taichi_scope
def green_strain_form(F, native=False):
    """:func:`green_strain` as one formula or its native body."""
    name = "green_strain"
    (F,), dt = operands(name, F=(F, M3))
    if t._native.use_native(name, dt, native, "ti.nw.kinematics." + name):
        (strain,) = t._native.insert(name, (F,), "ti.nw.kinematics." + name)
        return strain
    C = product(transposed(F, dt), F, dt)
    one, half = const(dt, 1.0), const(dt, 0.5)
    return matrix3(lambda i, j: (at(C, i, j) - one if i == j else at(C, i, j)) * half, dt)


@ti.func
@t._with_native_note
def green_strain(F, native: ti.template() = False):
    """Return reference Green-Lagrange strain as a 3x3 matrix.

    With ``fast_math`` and an operand that is not finite, the two forms may
    differ in which entries are NaN: the inline form drops the zero from which
    a matrix product starts its sums, a native body keeps it.
    """
    validate("green_strain", F)
    return green_strain_form(F, native=native)
