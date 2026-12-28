# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Pull-back of the first Piola-Kirchhoff stress and its tangent, as one formula."""

from taichi.lang.util import taichi_scope
from taichi.nw import tensors as t
from taichi.nw._status import STATUS_INVERTED, STATUS_SINGULAR
from taichi.nw.tensors import _at as at
from taichi.nw.tensors import _make_matrix as matrix

_PUBLIC = "ti.nw.kinematics.pk1_to_pk2_pullback"


@taichi_scope
def pk1_to_pk2_pullback(P, dPdF, F, native=False):
    """Return ``(S, dS/dE, status)`` for 3x3 ``P`` and ``F`` and 9x9 ``dPdF`` of one f32 or f64 type.

    ``B`` is the inverse of ``F`` by ``tensors.inverse3_det`` with a positive
    determinant required (zeros on failure); a rejected negative determinant
    reports STATUS_INVERTED. ``S = B P``, each entry summed in the order of the
    matrix product from its starting value ``B[0, 0] P[0, 0] 0``.
    ``G[3i+j, 3i+l] = dPdF[3i+j, 3i+l] - S[l, j]`` and the result is the mode
    product of ``G`` with ``B`` on its first and third legs.

    The formula is straight-line code. ``native=True`` inserts one native
    statement with the same arithmetic in the same order instead, on the
    backends with native bodies only; ``native="auto"`` takes the form that
    the route table names for the backend. Without ``fast_math`` the two forms
    return the same status and the same bits, in f32 on CUDA values that agree
    to rounding. With ``fast_math`` they agree to rounding in every entry whose
    terms are finite. The status does not test
    ``P`` and ``dPdF``: with ``fast_math`` and a non-finite entry in one of
    them, the two forms may differ in which entries are NaN, because the
    compiler may drop a product with zero (the starting value) in one form
    and keep it in the other.
    """
    name = "pk1_to_pk2_pullback"
    P, _, dt_p = t._operand(name, "P", P, (t._MATRIX3_SHAPE,))
    dPdF, _, dt_d = t._operand(name, "dPdF", dPdF, (t._T4_SHAPE,))
    F, _, dt_f = t._operand(name, "F", F, (t._MATRIX3_SHAPE,))
    dt = t._common_dtype(name, dt_p, dt_d, dt_f)
    if t._native.use_native(name, dt, native, _PUBLIC):
        S, tangent, status = t._native.insert(name, (P, dPdF, F), _PUBLIC)
        return S, tangent, status
    B, J, status = t.inverse3_det(F, require_positive=True)
    B = t._local(B)
    inverted = (status == STATUS_SINGULAR) & (J < t._const(dt, 0.0))
    status = t._local(t._ops.select(inverted, t._Expr(STATUS_INVERTED, dtype=t._primitive_types.i32), status))
    start = t._local(at(B, 0, 0) * at(P, 0, 0) * 0)
    rows = [[t._sum([start] + [at(B, i, m) * at(P, m, j) for m in range(3)]) for j in range(3)] for i in range(3)]
    S = t._local(matrix(rows, dt))
    # Row 3i+j and column 3i+l share i: the 27 entries that S corrects.
    G = t._local(
        matrix(
            [
                [at(dPdF, r, c) - at(S, c % 3, r % 3) if r // 3 == c // 3 else at(dPdF, r, c) for c in range(9)]
                for r in range(9)
            ],
            dt,
        )
    )
    return S, t._tensor4_mode2_inline(G, B, B), status
