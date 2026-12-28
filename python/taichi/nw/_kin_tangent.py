# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""PK1 tangent of the Hughes-Winget step as one 9x9 matrix."""
from taichi.lang.exception import TaichiTypeError
from taichi.lang.util import taichi_scope
from taichi.nw import _native, elements
from taichi.nw import tensors as t
from taichi.nw._kin_common import M3, M6, SCALAR, at, const, local, operands

_PAIRS = t.MANDEL_PAIRS
_SHEAR = _PAIRS[3:]
_R3, _R6 = range(3), range(6)


def _entries(X):
    n, m = X.get_shape()
    return [[at(X, i, j) for j in range(m)] for i in range(n)]


def _times(X, Y):
    """``X Y`` for lists of rows; ``None`` is a zero and leaves its product out."""
    def entry(row, j):
        return t._sum([x * y[j] for x, y in zip(row, Y) if x is not None and y[j] is not None])

    return [[local(entry(row, j)) for j in range(len(Y[0]))] for row in X]


def _commutator(S, dt, scale):
    """``w S - S w``, symmetric part, as a 6x3 matrix on the axial vector of the spin ``w``.

    Rows in the order of the Mandel pairs with the shear rows times ``scale``.
    Only the symmetric part of ``S`` enters: the skew part gives a skew result.
    """
    a, b, c = [local(S[i][j] + S[j][i]) for i, j in _SHEAR]
    half = const(dt, 0.5 * scale)
    d, e, f = [local(half * x) for x in (a, b, c)]
    x, y, z = [
        local((S[i][i] - S[j][j]) if scale == 1.0 else const(dt, scale) * (S[i][i] - S[j][j]))
        for i, j in ((1, 2), (2, 0), (0, 1))
    ]
    return [[None, b, -a], [-c, None, a], [c, -b, None], [-e, f, z], [d, y, -f], [x, -d, e]]


def _rotation(R, dt):
    """The 6x6 matrix from the Mandel coordinates of ``X`` to the entries of ``R X R^T`` at the Mandel pairs."""
    s, r = const(dt, t._INV_SQRT2), const(dt, t._SQRT2)

    def entry(i, j, k, l):
        if k == l:
            return R[i][k] * R[j][k]
        if i == j:
            return r * (R[i][k] * R[i][l])
        return s * (R[i][k] * R[j][l] + R[i][l] * R[j][k])

    return [[local(entry(i, j, k, l)) for k, l in _PAIRS] for i, j in _PAIRS]


def _spin(Ainv, dt):
    """The matrix from ``(h21 - h12, h02 - h20, h10 - h01)`` to the axial vector of the spin of the half rotation.

    The spin is ``A^-1 s (I + R) R^T`` with ``s = (h - h^T)/8`` and
    ``R = A^-1 A^T``, which is ``2 A^-1 s A^-T``: on axial vectors, the
    cofactor of ``A^-1``.
    """
    quarter = const(dt, 0.25)

    def entry(i, j):
        i1, i2, j1, j2 = (i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3
        return quarter * (Ainv[i1][j1] * Ainv[i2][j2] - Ainv[i1][j2] * Ainv[i2][j1])

    return [[local(entry(i, j)) for j in _R3] for i in _R3]


def _on_dF(row, M, B):
    """A linear form on ``h = M dF B``, given by its 3x3 coefficients (``None`` is a zero), as one on ``dF``."""
    half = [
        [local(t._sum([M[i][k] * row[i][j] for i in _R3 if row[i][j] is not None])) for j in _R3] for k in _R3
    ]
    return [[local(t._sum([half[k][j] * B[l][j] for j in _R3])) for l in _R3] for k in _R3]


@taichi_scope
def hw_pk1_tangent_form(Finv, J, H, R, Ainv, B, carried, eigen, end, U, V, native=False):
    """:func:`hw_pk1_tangent` with the 9x9 tangent, as one formula or its native body.

    The increment ``h = (I - H/2) dF B`` acts through its symmetric part,
    which passes the law and the rotation to the end, and through a spin of
    three components, which turns the carried stress and the eigenstrain
    before the law and the end stress after it. What is left of ``dP`` is
    ``P_ij Finv_lk - P_il Finv_jk``.
    """
    name = "hw_pk1_tangent"
    values, dt = operands(
        name, Finv=(Finv, M3), J=(J, SCALAR), H=(H, M3), R=(R, M3), Ainv=(Ainv, M3), B=(B, M3),
        carried=(carried, M3), eigen=(eigen, M3), end=(end, M3), U=(U, M6), V=(V, M6),
    )
    if _native.use_native(name, dt, native, "ti.nw.kinematics." + name):
        return tuple(_native.insert(name, values, "ti.nw.kinematics." + name))
    J = values[1]
    Finv, H, R, Ainv, B, carried, eigen, end, U, V = [_entries(x) for x in (values[0], *values[2:])]
    half, s = const(dt, 0.5), const(dt, t._INV_SQRT2)

    # Law: the variation of the midpoint stress from the spin and from sym(h), then its rotation.
    from_stress = _times(U, _commutator(carried, dt, t._SQRT2))
    from_strain = _times(V, _commutator(eigen, dt, t._SQRT2))
    turn = _rotation(R, dt)
    stretch = _times(turn, V)
    spin = _times(turn, [[local(x - y) for x, y in zip(*rows)] for rows in zip(from_stress, from_strain)])
    turned = _commutator(end, dt, 1.0)
    spin = [[x if y is None else local(x + y) for x, y in zip(*rows)] for rows in zip(spin, turned)]
    # The skew part of w end - end w, zero for a symmetric end: the axial vector w x e.
    e0, e1, e2 = [local(half * (end[i][j] - end[j][i])) for i, j in ((2, 1), (0, 2), (1, 0))]
    to_axial = _spin(Ainv, dt)
    spin = _times(spin, to_axial)
    skew = _times([[None, e2, -e1], [-e2, None, e0], [e1, -e0, None]], to_axial)

    # Every entry of the variation of the end stress as a linear form on dF.
    M = [[local(const(dt, 1.0) - half * H[i][j] if i == j else -(half * H[i][j])) for j in _R3] for i in _R3]
    symmetric, axial = [], []
    for a in _R6:
        x, y, z = [local(s * stretch[a][b]) for b in (3, 4, 5)]
        u, v, w = spin[a]
        row = [
            [stretch[a][0], local(x - w), local(y + v)],
            [local(x + w), stretch[a][1], local(z - u)],
            [local(y - v), local(z + u), stretch[a][2]],
        ]
        symmetric.append(_on_dF(row, M, B))
    for u, v, w in skew:
        axial.append(_on_dF([[None, -w, v], [w, None, -u], [-v, u, None]], M, B))

    # P = J end F^-T and dP, one group of three columns for each row k of dF.
    G = [[local(J * Finv[j][i]) for j in _R3] for i in _R3]
    P = _times(end, G)
    tangent = [[None] * 9 for _ in range(9)]
    for k in _R3:
        moved = {
            (i, j, l): local(P[i][j] * Finv[l][k] - P[i][l] * Finv[j][k]) for i in _R3 for j, l in _SHEAR
        }
        for l in _R3:
            d = [symmetric[a][k][l] for a in _R6]
            u, v, w = [axial[m][k][l] for m in _R3]
            change = [
                [d[0], local(d[3] - w), local(d[4] + v)],
                [local(d[3] + w), d[1], local(d[5] - u)],
                [local(d[4] - v), local(d[5] + u), d[2]],
            ]
            for i in _R3:
                for j in _R3:
                    value = t._sum([change[i][m] * G[m][j] for m in _R3])
                    if j < l:
                        value = value + moved[i, j, l]
                    elif j > l:
                        value = value - moved[i, l, j]
                    tangent[3 * i + j][3 * k + l] = local(value)
    return local(t._make_matrix(P, dt)), local(t._make_matrix(tangent, dt))


@taichi_scope
def hw_pk1_tangent(Finv, J, H, R, Ainv, B, carried, eigen, end, U, V, storage="flat81", *, native=False):
    """Return end PK1 stress P and the whole tangent dP/dF at fixed start.

    The operands are those of :func:`hw_pk1_jvp` without its direction: Finv
    and J of end F; H, R, Ainv and B from :func:`hw_increment`; the carried
    stress and the eigenstrain increment rotated to midpoint; the end Cauchy
    stress; U and V, the 6x6 midpoint Jacobians in carried stress and
    mechanical increment, of any symmetry. Component ``[i, j, k, l]`` is the
    derivative of ``P_ij`` with respect to ``F_kl``: what nine calls of
    :func:`hw_pk1_jvp` with the unit directions return, to rounding, for
    about a quarter of the operations.

    Static ``storage`` is that of :func:`elements.pk1_stiffness_block`:
    "flat81" returns an 81-vector ``A[27*i + 9*j + 3*k + l]``, "t4" a 9x9
    matrix ``A[3*i + j, 3*k + l]``.

    U and V are in Mandel form. Convert Jacobians in tensorial Voigt form
    with :func:`tensors.voigt_to_mandel` first: the storage of a 6x6 matrix
    cannot be told from its values, and a wrong one gives a wrong tangent
    without a message.

    No symmetry of the stresses is needed. As in :func:`hw_pk1_jvp` only the
    symmetric parts of the carried stress and of the eigenstrain increment
    change the result, and an unsymmetric end stress is taken as it is.

    H, R and Ainv must come from one increment: the spin is formed with
    ``R = Ainv (2 I - Ainv^-1)``. Where they do not, for example with R from
    another step, the result differs from that of :func:`hw_pk1_jvp`.

    There is no status. An operand that is not finite can leave entries of P
    and of the tangent finite, where nine calls of :func:`hw_pk1_jvp` fill
    the tangent with NaN: test every entry, not one.

    ``native=True`` inserts one native statement with the same arithmetic in
    the same order, on the x64, arm64 and CUDA backends only and not in
    differentiated kernels; ``native="auto"`` takes the form the route table
    names for the backend. Without ``fast_math`` both return the same bits,
    in f32 on CUDA the same to rounding.
    """
    if not isinstance(storage, str) or storage not in elements._PK1_STORAGE:
        raise TaichiTypeError("ti.nw.kinematics.hw_pk1_tangent: storage must be flat81 or t4")
    P, A = hw_pk1_tangent_form(Finv, J, H, R, Ainv, B, carried, eigen, end, U, V, native=native)
    if storage == "t4":
        return P, A
    return P, t._make_matrix([at(A, r, c) for r in range(9) for c in range(9)], A.element_type())
