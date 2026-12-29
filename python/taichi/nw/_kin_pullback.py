# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Stress and tangent pull-backs."""
import taichi as ti
from taichi.lang.exception import TaichiTypeError
from taichi.lang.util import taichi_scope
from taichi.nw import _native, _tensor_pullback
from taichi.nw import tensors as t
from taichi.nw._kin_common import (
    M3,
    M6,
    SCALAR,
    at,
    const,
    inverse,
    matrix3,
    operands,
    validate,
)


@taichi_scope
def stress_pullback(sigma, F, native=False):
    """``(S, B, J, status)``: ``S = J B sigma B^T`` with ``B = F^-1`` (zero on failure) and ``J = det F``.

    The whole of :func:`spatial_to_pk2` and the first step of
    :func:`spatial_pullback_jvp`, as one formula or its native body.
    """
    name = "spatial_to_pk2"
    (sigma, F), dt = operands(name, sigma=(sigma, M3), F=(F, M3))
    if _native.use_native(name, dt, native, "ti.nw.kinematics." + name):
        return tuple(_native.insert(name, (sigma, F), "ti.nw.kinematics." + name))
    B, J, status = inverse(F)
    turned = t._local(t.congruence(sigma, B))
    return matrix3(lambda i, j: J * at(turned, i, j), dt), B, J, status


@taichi_scope
def loaded_tangent(sigma, J, C, *, symmetric, native=False):
    """The spatial Mandel tangent whose pull-back is ``dS/dE``, as one formula or its native body.

    ``J (C + sigma x I - N)``, or its major-symmetric part, where ``N`` maps a
    symmetric ``E`` to ``E sigma + sigma E``. The variation of ``S`` at fixed
    stress is the pull-back of these two terms, so they are added here, where
    they have few entries. Only the symmetric part of ``sigma`` enters.
    """
    name = "spatial_pullback_tangent_symmetric" if symmetric else "spatial_pullback_tangent"
    (sigma, J, C), dt = operands(name, sigma=(sigma, M3), J=(J, SCALAR), C=(C, M6))
    if _native.use_native(name, dt, native, "ti.nw.kinematics.spatial_pullback_jvp"):
        (out,) = _native.insert(name, (sigma, J, C), "ti.nw.kinematics.spatial_pullback_jvp")
        return out
    d = [at(sigma, i, i) for i in range(3)]
    pairs = [t._local(at(sigma, i, j) + at(sigma, j, i)) for i, j in t.MANDEL_PAIRS[3:]]
    # The shear entries of the symmetric part, in Mandel form and as they are.
    m = [t._local(const(dt, t._INV_SQRT2) * x) for x in pairs]
    e = [t._local(const(dt, 0.5) * x) for x in pairs]
    minus = {(3 + a, 3 + b): e[3 - a - b] for a in range(3) for b in range(3) if a != b}
    minus.update({(3 + a, 3 + a): t._local(d[i] + d[j]) for a, (i, j) in enumerate(t.MANDEL_PAIRS[3:])})
    plus = {}
    for i in range(3):
        for j in range(3):
            # N holds twice the diagonal entry there, sigma x I the entry once.
            (minus if i == j else plus)[i, j] = d[i]
    for a, pair in enumerate(t.MANDEL_PAIRS[3:]):
        for i in range(3):
            # In the row of a shear pair the two terms cancel on the pair's own directions.
            if i in pair:
                minus[i, 3 + a] = m[a]
            else:
                plus[3 + a, i] = m[a]

    def entry(a, b):
        value = at(C, a, b)
        if (a, b) in plus:
            return value + plus[a, b]
        return value - minus[a, b] if (a, b) in minus else value

    if not symmetric:
        return t._local(t._make_matrix([[J * entry(a, b) for b in range(6)] for a in range(6)], dt))
    half_J = t._local(const(dt, 0.5) * J)
    upper = {(a, b): t._local(half_J * (entry(a, b) + entry(b, a))) for a in range(6) for b in range(a + 1, 6)}
    rows = [[J * entry(a, a) if a == b else upper[min(a, b), max(a, b)] for b in range(6)] for a in range(6)]
    return t._local(t._make_matrix(rows, dt))


@ti.func
@t._with_native_note
def spatial_to_pk2(sigma, F, native: ti.template() = False):
    """Return 3x3 PK2 and determinant status for Cauchy stress."""
    validate("spatial_to_pk2", F, (sigma, (3, 3)))
    S, B, J, status = stress_pullback(sigma, F, native=native)
    return S, status


@taichi_scope
def _spatial_pullback(sigma, C, F, symmetric, native):
    S, B, J, status = stress_pullback(sigma, F, native=native)
    S, B, J = t._local(S), t._local(B), t._local(J)
    loaded = loaded_tangent(sigma, J, C, symmetric=symmetric, native=native)
    out = t._local(t.tensor4_transform(loaded, B, "mandel"))
    if symmetric:
        # The transform rounds an entry and its mirror image differently.
        rows = [[at(out, min(a, b), max(a, b)) for b in range(6)] for a in range(6)]
        out = t._make_matrix(rows, out.element_type())
    return S, out, status


@ti.func
def spatial_pullback_jvp(sigma, C, F, symmetric: ti.template() = False, native: ti.template() = False):
    """Return PK2, Mandel dS/dE and determinant status. Discard on failure.

    C is the spatial tangent in the configuration of F. It maps spatial stretching
    to Cauchy variation without spin. Use zero for fixed stress.
    The static flag takes the major-symmetric part, exactly symmetric.
    An unsymmetric stress enters the tangent by its symmetric part.

    The transform of C is the native operation ``tensor4_transform`` in
    either form. ``native=True`` inserts two more native statements with the
    same arithmetic in the same order for the two steps before it, and
    ``native="auto"`` takes for each the form the route table names for the
    backend. Without ``fast_math`` the forms return the same bits. With it
    and in f32 on CUDA they agree to rounding where S and the inverse of F are finite.
    """
    ti.static_assert(isinstance(symmetric, bool))
    validate("spatial_pullback_jvp", F, (sigma, (3, 3)), (C, (6, 6)))
    S, T, status = _spatial_pullback(sigma, C, F, symmetric, native)
    return S, T, status


def _mode2(G, B, native):
    """``tensor4_mode2(G, B, B)`` by its native body where ``native`` asks for it and one can be used here.

    The route of an operation that has both forms, on the smallest example.
    """
    if not isinstance(native, bool):
        raise TaichiTypeError("pk1_to_pk2_pullback: native must be a compile-time Python bool")
    if native and _native.available():
        return t.tensor4_mode2(G, B, B, native=True)
    return t.tensor4_mode2(G, B, B)


def _pullback_form(P, dPdF, F, native):
    """The pull-back by its native body where ``native`` asks for it and one can be used here."""
    if isinstance(native, bool):
        native = native and _native.available()
    return _tensor_pullback.pk1_to_pk2_pullback(P, dPdF, F, native=native)


@ti.func
def pk1_to_pk2_pullback(P, dPdF, F, native: ti.template() = False):
    """Return S, full 9x9 dS/dE and determinant status. Pair order 3*i+j, no minor projection.

    dPdF[3*i+j, 3*k+l] is the derivative of P_ij with respect to F_kl.
    Negative determinants return STATUS_INVERTED even when F is invertible.

    The static flag ``native=True`` takes the whole operation from one native
    body, generated from the inline form: the same arithmetic in the same
    order. It is a request, not a requirement: in a kernel compiled for
    forward- or reverse-mode differentiation and on a backend without native
    bodies the inline form is used, without an error. ``native="auto"``
    takes the native body where the route table of ``ti.nw`` names it for the
    backend. In a kernel compiled without ``fast_math`` the two forms return
    the same status and the same bits; with it and in f32 on CUDA they agree
    to rounding.
    """
    validate("pk1_to_pk2_pullback", F, (P, (3, 3)), (dPdF, (9, 9)))
    S, tangent, status = _pullback_form(P, dPdF, F, native)
    return S, tangent, status
