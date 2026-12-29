# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""PK1 tangent of a law given by its PK2 stress and material tangent."""
from taichi.lang.exception import TaichiTypeError
from taichi.lang.util import taichi_scope
from taichi.nw import _native, elements
from taichi.nw import tensors as t
from taichi.nw._kin_common import at, const, local

_NAME = "pk2_to_pk1_tangent"
_R3 = range(3)


def _material(C, mandel, m, j, q, dt):
    """``C[m, j, k, l]`` for the pair ``q = (k, l)`` of ``MANDEL_PAIRS``, symmetrised in ``k, l``."""
    k, l = t.MANDEL_PAIRS[q]
    if not mandel:
        if k == l:
            return at(C, 3 * m + j, 4 * k)
        return local(const(dt, 0.5) * (at(C, 3 * m + j, 3 * k + l) + at(C, 3 * m + j, 3 * l + k)))
    p = t._MANDEL_INDEX[(m, j)]
    if m == j and k == l:
        return at(C, p, q)
    return local(const(dt, 0.5 if m != j and k != l else t._INV_SQRT2) * at(C, p, q))


@taichi_scope
def pk2_to_pk1_tangent_form(F, S, C, native=False):
    """:func:`pk2_to_pk1_tangent` as a 9x9 matrix for a 6x6 or 9x9 ``C``, as one formula or its native body.

    The strain of ``dF`` is symmetric, so the second pair of ``C`` has six
    columns, also after the product with ``F`` on the first leg: 54 values in
    place of 81. The index ``j`` of ``P_ij`` passes through both products.
    The 27 entries of one ``j`` are therefore computed together, from values
    that no other ``j`` reads.
    """
    F, _, dt_f = t._operand(_NAME, "F", F, (t._MATRIX3_SHAPE,))
    S, _, dt_s = t._operand(_NAME, "S", S, (t._MATRIX3_SHAPE,))
    C, shape, dt_c = t._operand(_NAME, "C", C, (t._T4_6_SHAPE, t._T4_SHAPE))
    dt = t._common_dtype(_NAME, dt_f, dt_s, dt_c)
    body = f"{_NAME}_{shape[0]}x{shape[1]}"
    if _native.use_native(body, dt, native, "ti.nw.kinematics." + _NAME):
        (out,) = _native.insert(body, (F, S, C), "ti.nw.kinematics." + _NAME)
        return out
    tangent = [[None] * 9 for _ in range(9)]
    for j in _R3:
        law = [[_material(C, shape == t._T4_6_SHAPE, m, j, q, dt) for q in range(6)] for m in _R3]
        for i in _R3:
            half = [local(t._sum([at(F, i, m) * law[m][q] for m in _R3])) for q in range(6)]
            for k in _R3:
                for l in _R3:
                    value = t._sum([half[t._MANDEL_INDEX[(n, l)]] * at(F, k, n) for n in _R3])
                    tangent[3 * i + j][3 * k + l] = local(value + at(S, l, j) if i == k else value)
    return local(t._make_matrix(tangent, dt))


@taichi_scope
def pk2_to_pk1_tangent(F, S, C, storage="flat81", *, native=False):
    """Return the whole tangent dP/dF of ``P = F S(E)``, ``E = (F^T F - I)/2``, from S and ``C = dS/dE``.

    ``A[i, j, k, l] = dP_ij/dF_kl = delta_ik S[l, j] + F[i, m] C[m, j, l, n] F[k, n]``
    with C symmetrised in its last two indices. ``A`` contracted with ``dF``
    is what :func:`tensors.two_point_tangent_apply` returns for ``dF``, to
    rounding. Use that operation where only products with the tangent are
    needed.

    F and S are 3x3. The static shape of C selects its storage:

    * 6x6: Mandel form. Convert a tangent in Voigt form with
      :func:`tensors.voigt_to_mandel` or :func:`tensors.voigt_gamma_to_mandel`
      first: the storage of a 6x6 matrix cannot be told from its values, and
      a wrong one gives a wrong tangent without a message.
    * 9x9 ``T4``, ``C[3*m + j, 3*k + l]``, or the same entries as an
      81-vector ``C[27*m + 9*j + 3*k + l]``.

    C is dS/dE. A derivative with respect to ``F^T F`` is half of it.

    No symmetry is assumed. Major symmetry of C is not needed. In the last
    two indices only the symmetric part of a 9x9 C enters, because the strain
    is symmetric, so C need not have that symmetry either. In the first two
    indices C and S are taken as they are. :func:`pk1_to_pk2_pullback` of the
    result returns C with its last two indices symmetrised.

    Static ``storage`` is that of the result and of
    :func:`elements.pk1_stiffness_block`: "flat81" returns an 81-vector
    ``A[27*i + 9*j + 3*k + l]``, "t4" a 9x9 matrix ``A[3*i + j, 3*k + l]``.

    F need not be invertible. There is no status: an operand that is not
    finite reaches only the entries that read it, so test every entry.

    ``native=True`` inserts one native statement with the same arithmetic in
    the same order, on the x64, arm64 and CUDA backends only and not in
    differentiated kernels; ``native="auto"`` takes the form the route table
    names for the backend. Without ``fast_math`` both return the same bits.
    """
    if not isinstance(storage, str) or storage not in elements._PK1_STORAGE:
        raise TaichiTypeError(f"ti.nw.kinematics.{_NAME}: storage must be flat81 or t4")
    C, shape, _ = t._operand(_NAME, "C", C, (t._T4_6_SHAPE, t._T4_SHAPE, t._FLAT81_SHAPE))
    if shape == t._FLAT81_SHAPE:
        C = t.flat81_to_t4(C)
    A = pk2_to_pk1_tangent_form(F, S, C, native=native)
    return A if storage == "t4" else t.t4_to_flat81(A)
