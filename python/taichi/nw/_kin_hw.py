# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Hughes-Winget midpoint increments and PK1 variation."""
import taichi as ti
from taichi.lang.exception import TaichiTypeError
from taichi.lang.util import taichi_scope
from taichi.nw import elements
from taichi.nw import tensors as t
from taichi.nw._kin_common import (
    M3,
    M6,
    SCALAR,
    at,
    const,
    determinant,
    identity_minus,
    identity_plus,
    inverse,
    mandel_matrix,
    matrix3,
    operands,
    product,
    symmetric_mandel,
    transposed,
    validate,
)


@taichi_scope
def _half_rotation(H):
    """``(R, A)`` of the half step: ``A = (I - W)^-1`` and ``R = A (I + W)`` with ``W = (H - H^T)/8``."""
    H, dt = t._local(H), H.element_type()
    W = _eighth_skew(H, dt)
    A = _inverse3(identity_minus(W, dt), dt)
    return product(A, identity_plus(W, dt), dt), A


@taichi_scope
def hw_velocity_form(v, grad, dt, native=False):
    """:func:`hw_increment_velocity` as one formula or its native body, one for each of 4, 8, 10 and 20 nodes."""
    name = "hw_increment_velocity"
    n = v.get_shape()[0]
    (v, grad, dt), fp = operands(name, v=(v, (n, 3)), grad=(grad, (n, 3)), dt=(dt, SCALAR))
    bodies = n in elements._NATIVE_NODES
    if native is True and not bodies:
        raise TaichiTypeError(f"ti.nw.kinematics.{name}: native=True needs {elements._NATIVE_NODES} nodes, got {n}")
    op = f"{name}_{n}" if bodies else name
    if t._native.use_native(op, fp, native, "ti.nw.kinematics." + name):
        return tuple(t._native.insert(op, (v, grad, dt), "ti.nw.kinematics." + name))
    L = product(transposed(v, fp), grad, fp)
    R, _ = _half_rotation(matrix3(lambda i, j: dt * at(L, i, j), fp))
    return matrix3(lambda i, j: (at(L, i, j) + at(L, j, i)) * const(fp, 0.5), fp), R


@ti.func
@t._with_native_note
def hw_increment_velocity(v, grad, dt, native: ti.template() = False):
    """Return unrotated midpoint rate D and start-to-midpoint Cayley R for nodal n-by-3 inputs.

    grad is the spatial shape gradient on the midpoint configuration.
    Pass dt as a typed scalar matching the operand precision.

    The native bodies are for 4, 8, 10 or 20 nodes. For other counts
    ``native=True`` raises and ``"auto"`` is the inline form.
    With ``fast_math`` the two forms may differ in which entries are NaN where
    an operand is not finite, or where the operands are finite and a product of
    them overflows. The inline form drops the zero from which a matrix product
    starts its sums, and takes the diagonal of the spin, an entry minus itself,
    as zero; a native body keeps both.
    """
    ti.static_assert(v.m == 3 and v.get_shape() == grad.get_shape())
    ti.static_assert(v.element_type() in (ti.f32, ti.f64))
    ti.static_assert(grad.element_type() == v.element_type() and dt.element_type() == v.element_type())
    ti.static_assert(not dt.is_tensor())
    D, R = hw_velocity_form(v, grad, dt, native=native)
    return D, R


@taichi_scope
def hw_increment_form(F_n, F, native=False):
    """:func:`hw_increment` as one formula or its native body."""
    name = "hw_increment"
    (F_n, F), dt = operands(name, F_n=(F_n, M3), F=(F, M3))
    if t._native.use_native(name, dt, native, "ti.nw.kinematics." + name):
        return tuple(t._native.insert(name, (F_n, F), "ti.nw.kinematics." + name))
    half = const(dt, 0.5)
    B, _, status = inverse(matrix3(lambda i, j: (at(F_n, i, j) + at(F, i, j)) * half, dt))
    H = product(matrix3(lambda i, j: at(F, i, j) - at(F_n, i, j), dt), B, dt)
    R, A = _half_rotation(H)
    return H, matrix3(lambda i, j: (at(H, i, j) + at(H, j, i)) * half, dt), R, A, B, status


def _eighth_skew(H, dt):
    # (H - H^T) / 8. The diagonal is H's minus itself: NaN where that is not finite.
    return matrix3(lambda i, j: (at(H, i, j) - at(H, j, i)) * const(dt, 0.125), dt)


def _inverse3(X, dt):
    # The inverse of a 3x3 matrix with the operations of Taichi's Matrix.inverse, unchecked.
    reciprocal = t._local(const(dt, 1.0) / determinant(X))

    def entry(j, i):
        i1, i2, j1, j2 = (i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3
        return reciprocal * (at(X, i1, j1) * at(X, i2, j2) - at(X, i2, j1) * at(X, i1, j2))

    return matrix3(entry, dt)


@ti.func
@t._with_native_note
def hw_increment(F_n, F, native: ti.template() = False):
    """Return midpoint H, unrotated dt D, half rotation R, A inverse, midpoint F inverse and status.

    A = I - skew(H)/4. Discard for nonpositive or nonfinite midpoint determinant.

    With ``fast_math`` and an operand that is not finite, the two forms may
    differ in which entries are NaN: the inline form drops the zero from which
    a matrix product starts its sums, a native body keeps it.
    """
    validate("hw_increment", F, (F_n, (3, 3)))
    H, D, R, A, B, status = hw_increment_form(F_n, F, native=native)
    return H, D, R, A, B, status


@taichi_scope
def hw_pk1_jvp_form(dF, Finv, J, H, R, Ainv, B, carried, eigen, end, U, V, native=False):
    """:func:`hw_pk1_jvp` as one formula or its native body.

    A product of three matrices is taken from the left, a sum in the order written.
    """
    name = "hw_pk1_jvp"
    values, dt = operands(
        name, dF=(dF, M3), Finv=(Finv, M3), J=(J, SCALAR), H=(H, M3), R=(R, M3), Ainv=(Ainv, M3), B=(B, M3),
        carried=(carried, M3), eigen=(eigen, M3), end=(end, M3), U=(U, M6), V=(V, M6),
    )
    if t._native.use_native(name, dt, native, "ti.nw.kinematics." + name):
        return tuple(t._native.insert(name, values, "ti.nw.kinematics." + name))
    dF, Finv, J, H, R, Ainv, B, carried, eigen, end, U, V = values
    half = const(dt, 0.5)
    # h = (I - H/2) dF B and the spin w = A^-1 (h - h^T)/8 (I + R) R^T of the half rotation.
    half_H = matrix3(lambda i, j: at(H, i, j) * half, dt)
    h = product(product(identity_minus(half_H, dt), dF, dt), B, dt)
    w = product(product(product(Ainv, _eighth_skew(h, dt), dt), identity_plus(R, dt), dt), transposed(R, dt), dt)
    # ds = w carried - carried w and de = (h + h^T)/2 - w eigen + eigen w.
    left, right = product(w, carried, dt), product(carried, w, dt)
    ds = matrix3(lambda i, j: at(left, i, j) - at(right, i, j), dt)
    w_eigen, eigen_w = product(w, eigen, dt), product(eigen, w, dt)
    de = matrix3(
        lambda i, j: (at(h, i, j) + at(h, j, i)) * half - at(w_eigen, i, j) + at(eigen_w, i, j), dt
    )
    from_stress = product(U, symmetric_mandel(ds, dt), dt)
    from_strain = product(V, symmetric_mandel(de, dt), dt)
    mid = mandel_matrix(
        t._local(t._make_matrix([at(from_stress, a) + at(from_strain, a) for a in range(6)], dt)), dt
    )
    # delta = w end - end w + R mid R^T, then dP = J (delta + tr(L) end - end L^T) F^-T.
    w_end, end_w, turned = product(w, end, dt), product(end, w, dt), t._local(t.congruence(mid, R))
    L = product(dF, Finv, dt)
    trace = t._local(at(L, 0, 0) + at(L, 1, 1) + at(L, 2, 2))
    Finv_t = transposed(Finv, dt)
    end_Lt = product(end, transposed(L, dt), dt)
    P = product(matrix3(lambda i, j: J * at(end, i, j), dt), Finv_t, dt)
    variation = matrix3(
        lambda i, j: J
        * (
            at(w_end, i, j) - at(end_w, i, j) + at(turned, i, j) + trace * at(end, i, j) - at(end_Lt, i, j)
        ),
        dt,
    )
    return P, product(variation, Finv_t, dt)


@ti.func
@t._with_native_note
def hw_pk1_jvp(dF, Finv, J, H, R, Ainv, B, carried, eigen, end, U, V, native: ti.template() = False):
    """Return end PK1 stress P and variation dP at fixed start.

    Use the returned P instead of forming it separately. Finv and J belong to end F.

    H, R, Ainv and B come from hw_increment. Carried stress and eigenstrain
    increment are start tensors rotated to midpoint. U and V are midpoint
    Mandel Jacobians in carried stress and mechanical increment. End is
    Cauchy stress rotated from midpoint by R again. Supply valid caches.
    There is no status: test the results where an operand may not be finite.

    With ``fast_math`` and an operand that is not finite, the two forms may
    differ in which entries are NaN: the inline form drops the zero from which
    a matrix product starts its sums, a native body keeps it.
    """
    validate("hw_pk1_jvp", dF, (Finv, (3, 3)), (J, ()), (H, (3, 3)), (R, (3, 3)),
             (Ainv, (3, 3)), (B, (3, 3)), (carried, (3, 3)), (eigen, (3, 3)),
             (end, (3, 3)), (U, (6, 6)), (V, (6, 6)))
    P, dP = hw_pk1_jvp_form(dF, Finv, J, H, R, Ainv, B, carried, eigen, end, U, V, native=native)
    return P, dP
