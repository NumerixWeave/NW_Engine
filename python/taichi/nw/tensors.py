# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Fourth-order tensor types and local tensor operations.

Storage (row-major, one local value or one field element per tensor):

* ``T4(dtype)``: a general fourth-order tensor ``C[i, j, k, l]`` (81 components,
  no symmetry assumed), stored as a 9x9 matrix ``M[3i + j, 3k + l]``.
* ``T4_9(dtype)``: the same 9x9 paired-index matrix seen as an operator on all
  second-order tensors. ``T4`` and ``T4_9`` values share storage: converting
  between them copies nothing and changes no number.
* ``T4_6(dtype)``: a 6x6 Mandel operator on symmetric second-order tensors,
  order ``xx, yy, zz, xy, xz, yz`` with the shear coordinates scaled by
  ``sqrt(2)`` (an orthonormal basis of Sym(3)). Minor symmetry is implied by
  the representation; major symmetry and positive definiteness are not.
* ``SymT2(dtype)``: a symmetric second-order tensor as its 6 Mandel coordinates.
* ``T4_6x9(dtype)``: a ``mandel_full`` fourth-order tensor, the 6x9 matrix
  ``M[a, 3k + l]``: Mandel coordinates on the first index pair, the full
  paired index on the second. It maps any second-order tensor to a symmetric
  one.
* ``T4_9x6(dtype)``: a ``full_mandel`` fourth-order tensor, the 9x6 matrix
  ``M[3i + j, b]``. It maps a symmetric second-order tensor to any
  second-order tensor.

A 9x9 or 6x6 matrix is only interpreted as a tensor by the operation it is
passed to; nothing here infers a tensor meaning from a shape. Only ``f32`` and
``f64`` are supported.

Other layouts enter and leave through named conversions. With ``w = 2`` for a
shear pair and ``w = 1`` otherwise, and ``s = sqrt(w)``, the 6x6 layouts are
(same pair order as Mandel):

* ``voigt_gamma``: ``C6[a, b] = C[i, j, k, l]``, no factor. It maps an
  engineering strain vector (shear entries ``2 e_ij``) to a stress vector.
* ``voigt``: ``C6[a, b] = w_b C[i, j, k, l]`` (the shear columns
  doubled); it maps a tensorial strain vector to a stress vector.
* ``mandel``: ``C6[a, b] = s_a s_b C[i, j, k, l]`` (``T4_6``).

6-vectors are ``tensorial`` (shear entry ``e_ij``), ``engineering`` (shear
entry ``2 e_ij``) or Mandel (``SymT2``, shear entry ``sqrt(2) e_ij``). A flat
81-vector holds ``c[27i + 9j + 3k + l] = C[i, j, k, l]``, the element order of
T4 storage.

``tensor4_transform`` and ``tensor4_transform_add`` run natively (see
:mod:`taichi.nw`). An operation with the keyword ``native`` has a native body
and an inline form, which is the default; except for ``tensor4_mode2`` the
body is generated from the inline form. Every other operation is a short
inline Taichi function. The inline forms are
straight-line code whose index pattern is fixed by the static shapes of its
operands (``lode_angle`` alone branches, on a zero deviator).

Operations that report a status return an i32 alongside their result.
The shared codes are STATUS_OK (0), STATUS_NONFINITE (2) and, for
inverse3_det, STATUS_SINGULAR (19). A status never stops the kernel.
Inline helpers that are not ``ti.func`` copy each operand into a fresh
local first, take
their dtype from it and raise ``TaichiTypeError`` for a wrong shape, a
non-float dtype or operands of two dtypes, when the kernel is
compiled.
"""

import math as _math

from taichi.lang import impl as _impl
from taichi.lang import ops as _ops
from taichi.lang.exception import TaichiSyntaxError as _TaichiSyntaxError
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.lang.kernel_impl import func as _func
from taichi.lang.matrix import MatrixType as _MatrixType
from taichi.lang.matrix import make_matrix as _make_matrix
from taichi.lang.util import cook_dtype as _cook_dtype
from taichi.lang.util import taichi_scope as _taichi_scope
from taichi.nw import _native, _native_table
from taichi.nw._status import STATUS_NONFINITE, STATUS_OK, STATUS_SINGULAR
from taichi.types import primitive_types as _primitive_types

_SQRT2 = _math.sqrt(2.0)
_INV_SQRT2 = 1.0 / _SQRT2

# Mandel index -> (p, q) of the canonical order xx, yy, zz, xy, xz, yz.
MANDEL_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


class TensorStorageType(_MatrixType):
    """Matrix type of a tensor representation; ``representation`` names it.

    Fields, kernel arguments and local values of this type are ordinary Taichi
    matrices or vectors of the stated shape and dtype.
    """

    def __init__(self, n, m, ndim, dtype, representation):
        dtype = _cook_dtype(dtype)
        if dtype not in (_primitive_types.f32, _primitive_types.f64):
            raise _TaichiTypeError(f"ti.nw.tensors.{representation} supports f32 and f64, got {dtype}")
        super().__init__(n, m, ndim, dtype)
        self.representation = representation

    def __repr__(self):
        return f"ti.nw.tensors.{self.representation}({self.dtype})"


def T4(dtype):
    """General fourth-order tensor stored as ``M[3i + j, 3k + l]`` (9x9)."""
    return TensorStorageType(9, 9, 2, dtype, "T4")


def T4_9(dtype):
    """Paired-index 9x9 operator on second-order tensors; same storage as T4."""
    return TensorStorageType(9, 9, 2, dtype, "T4_9")


def T4_6(dtype):
    """6x6 Mandel operator on Sym(3) (order xx, yy, zz, xy, xz, yz)."""
    return TensorStorageType(6, 6, 2, dtype, "T4_6")


def SymT2(dtype):
    """Symmetric second-order tensor as 6 Mandel coordinates."""
    return TensorStorageType(6, 1, 1, dtype, "SymT2")


def T4_6x9(dtype):
    """6x9 ``mandel_full`` tensor ``M[a, 3k + l]``: Mandel rows, full paired columns."""
    return TensorStorageType(6, 9, 2, dtype, "T4_6x9")


def T4_9x6(dtype):
    """9x6 ``full_mandel`` tensor ``M[3i + j, b]``: full paired rows, Mandel columns."""
    return TensorStorageType(9, 6, 2, dtype, "T4_9x6")


def pair_index(i, j):
    """Row or column ``3i + j`` of the pair ``(i, j)`` in T4/T4_9 storage."""
    return 3 * i + j


def _element_type(value):
    return _Expr(value).element_type()


def _const(dtype, value):
    # A literal of the operand's type, so f64 operands never meet an f32 constant.
    return _Expr(value, dtype=dtype)


@_func
def t4_get(C, i, j, k, l):
    """``C[i, j, k, l]`` of a tensor in T4 storage."""
    return C[3 * i + j, 3 * k + l]


@_func
def mandel_to_matrix(v):
    """Symmetric 3x3 matrix of the Mandel coordinates ``v`` (SymT2)."""
    dt = _element_type(v)
    s = _const(dt, _INV_SQRT2)
    return _make_matrix(
        [
            [v[0], s * v[3], s * v[4]],
            [s * v[3], v[1], s * v[5]],
            [s * v[4], s * v[5], v[2]],
        ],
        dt,
    )


@_func
def matrix_to_mandel(S):
    """Mandel coordinates of a symmetric 3x3 matrix ``S``.

    ``S`` must be symmetric: the upper triangle is read. In debug mode an
    asymmetric ``S`` fails an assertion; use ``sym_part_to_mandel`` to project
    explicitly.
    """
    dt = _element_type(S)
    r = _const(dt, _SQRT2)
    assert S[0, 1] == S[1, 0] and S[0, 2] == S[2, 0] and S[1, 2] == S[2, 1], "matrix_to_mandel needs a symmetric matrix"
    return _make_matrix([S[0, 0], S[1, 1], S[2, 2], r * S[0, 1], r * S[0, 2], r * S[1, 2]], dt)


@_func
def sym_part_to_mandel(S):
    """Mandel coordinates of the symmetric part ``(S + S^T) / 2`` of ``S``."""
    dt = _element_type(S)
    s = _const(dt, _INV_SQRT2)
    return _make_matrix(
        [S[0, 0], S[1, 1], S[2, 2], s * (S[0, 1] + S[1, 0]), s * (S[0, 2] + S[2, 0]), s * (S[1, 2] + S[2, 1])],
        dt,
    )


def _is_shear(alpha):
    p, q = MANDEL_PAIRS[alpha]
    return p != q


def _pair_weight(alpha, beta):
    """Factor between ``C[alpha, beta]`` in Mandel form and the tensor component.

    1, sqrt(2) or 2 for zero, one or two shear indices; the value 2 is exact.
    """
    shears = _is_shear(alpha) + _is_shear(beta)
    return (1.0, _SQRT2, 2.0)[shears]


@_func
def mandel_to_t4(C6):
    """T4 storage of a Mandel operator; the result has both minor symmetries."""
    dt = _element_type(C6)
    return _make_matrix(_mandel_to_t4_rows(C6, dt), dt)


def _mandel_to_t4_rows(C6, dt):
    index = {}
    for alpha, (p, q) in enumerate(MANDEL_PAIRS):
        index[(p, q)] = alpha
        index[(q, p)] = alpha
    rows = []
    for i in range(3):
        for j in range(3):
            row = []
            for k in range(3):
                for l in range(3):
                    alpha, beta = index[(i, j)], index[(k, l)]
                    scale = (1.0, _INV_SQRT2, 0.5)[_is_shear(alpha) + _is_shear(beta)]
                    row.append(_const(dt, scale) * _impl.subscript(None, C6, alpha, beta))
            rows.append(row)
    return rows


@_func
def t4_to_mandel(C):
    """Mandel operator of a T4 tensor that has both minor symmetries.

    Reads ``C[p, q, r, s]`` with ``p <= q`` and ``r <= s``; in debug mode a tensor
    without both minor symmetries fails an assertion. Use
    ``t4_minor_projection_to_mandel`` to project explicitly.
    """
    dt = _element_type(C)
    _assert_minor_symmetry(C)
    return _make_matrix(_t4_to_mandel_rows(C, dt, project=False), dt)


@_func
def t4_minor_projection_to_mandel(C):
    """Mandel operator of the minor-symmetric projection ``P_sym : C : P_sym`` of ``C``."""
    dt = _element_type(C)
    return _make_matrix(_t4_to_mandel_rows(C, dt, project=True), dt)


def _assert_minor_symmetry(C):
    # Checked only in debug mode, like every assertion in a kernel.
    if not _impl.current_cfg().debug:
        return
    from taichi._lib import core as _ti_core  # pylint: disable=import-outside-toplevel

    dbg_info = _ti_core.DebugInfo(_impl.get_runtime().get_current_src_info())
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    if i < j or k < l:
                        value = _impl.subscript(None, C, 3 * i + j, 3 * k + l)
                        cond = (value == _impl.subscript(None, C, 3 * j + i, 3 * k + l)) & (
                            value == _impl.subscript(None, C, 3 * i + j, 3 * l + k)
                        )
                        _impl.ti_assert(cond, "t4_to_mandel needs a tensor with both minor symmetries", [], dbg_info)


def _t4_to_mandel_rows(C, dt, project):
    def entry(i, j, k, l):
        return _impl.subscript(None, C, 3 * i + j, 3 * k + l)

    rows = []
    for alpha, (p, q) in enumerate(MANDEL_PAIRS):
        row = []
        for beta, (r, s) in enumerate(MANDEL_PAIRS):
            weight = _const(dt, _pair_weight(alpha, beta))
            if project:
                value = _const(dt, 0.25) * (
                    entry(p, q, r, s) + entry(q, p, r, s) + entry(p, q, s, r) + entry(q, p, s, r)
                )
            else:
                value = entry(p, q, r, s)
            row.append(weight * value)
        rows.append(row)
    return rows


@_taichi_scope
def identity_t4(dtype):
    """Fourth-order identity ``I[i, j, k, l] = delta_ik delta_jl`` in T4 storage.

    It is the 9x9 identity matrix: ``I : X = X`` for every second-order ``X``.
    """
    dtype = _cook_dtype(dtype)
    return _make_matrix([[1.0 if r == c else 0.0 for c in range(9)] for r in range(9)], dtype)


@_taichi_scope
def sym_projector_t4(dtype):
    """Symmetric projector ``(delta_ik delta_jl + delta_il delta_jk) / 2`` in T4 storage.

    It is the identity of Sym(3): the inverse of an invertible T4_6 operator acts
    on Sym(3), and its T4 form is singular on the full nine-dimensional space.
    """
    dtype = _cook_dtype(dtype)
    rows = []
    for i in range(3):
        for j in range(3):
            row = []
            for k in range(3):
                for l in range(3):
                    row.append(0.5 * ((i == k) * (j == l) + (i == l) * (j == k)))
            rows.append(row)
    return _make_matrix(rows, dtype)


@_taichi_scope
def identity_mandel(dtype):
    """6x6 identity: the Mandel form of the symmetric projector."""
    dtype = _cook_dtype(dtype)
    return _make_matrix([[1.0 if r == c else 0.0 for c in range(6)] for r in range(6)], dtype)


@_taichi_scope
def tensor4_transform(C, A, representation="full"):
    """Four-leg transform ``C'[i,j,k,l] = A[i,a] A[j,b] A[k,c] A[l,d] C[a,b,c,d]``.

    ``representation="full"``: ``C`` is a 9x9 matrix in T4/T4_9 storage.
    ``representation="mandel"``: ``C`` is a 6x6 T4_6 Mandel operator; the result
    is the Mandel operator of the transformed tensor, ``Q C Q^T`` with
    ``Q[a, b] = E_a : (A E_b A^T)``. ``A`` is any 3x3 matrix of the same dtype:
    a rotation ``R`` or a pull-back ``F^-1`` (a determinant factor is the
    caller's). The result is a new local value.

    Runs as one native operation on the x64, arm64 and CUDA backends; other
    backends and differentiated kernels raise an error at compile time.
    """
    if representation == "full":
        op = "tensor4_transform_full"
    elif representation == "mandel":
        op = "tensor4_transform_mandel"
    else:
        raise _TaichiSyntaxError(f"representation must be 'full' or 'mandel', got {representation!r}")
    (out,) = _native.insert(op, (C, A), "ti.nw.tensors.tensor4_transform")
    return out


@_taichi_scope
def tensor4_transform_add(acc, C, A, representation="mandel"):
    """``acc + Q C Q^T``: the Mandel transform of ``C`` added to ``acc``.

    ``acc`` and ``C`` are 6x6 matrices and ``A`` is a 3x3 matrix, all of one
    dtype; ``Q`` is the matrix of :func:`tensor4_transform` with
    ``representation="mandel"``. The result is a new local value, so a sum
    over several transforms is written ``acc = tensor4_transform_add(acc, C, A)``.
    ``acc`` may be any value, including ``C`` itself.

    Each output element starts its sum from the element of ``acc`` and adds
    the products of ``Q C Q^T`` to it one by one, so the addition of ``acc``
    needs no separate instruction, and a chain of calls carries each element
    through one sequence of multiply-adds, fused where the backend fuses them
    (on a CPU with FMA instructions, and on CUDA with ``fast_math``, Taichi's
    default). The sum is taken in a different order than
    ``acc + tensor4_transform(C, A, representation="mandel")``,
    so the two agree to rounding, not bit for bit.

    Only ``representation="mandel"`` exists; ``"full"`` raises an error (use
    ``acc + tensor4_transform(C, A)`` instead). Runs as one native operation
    on the x64, arm64 and CUDA backends; other backends and differentiated
    kernels raise an error at compile time.
    """
    if representation == "full":
        raise _TaichiSyntaxError(
            "tensor4_transform_add has no 'full' representation; write "
            "acc + tensor4_transform(C, A, representation='full') instead"
        )
    if representation != "mandel":
        raise _TaichiSyntaxError(f"representation must be 'mandel', got {representation!r}")
    (out,) = _native.insert("tensor4_transform_mandel_acc", (acc, C, A), "ti.nw.tensors.tensor4_transform_add")
    return out


_FLOAT_DTYPES = (_primitive_types.f32, _primitive_types.f64)
_T4_SHAPE = (9, 9)
_T4_6_SHAPE = (6, 6)
_SYMT2_SHAPE = (6,)
_MATRIX3_SHAPE = (3, 3)
_VECTOR3_SHAPE = (3,)
_FLAT81_SHAPE = (81,)
_T4_6X9_SHAPE = (6, 9)
_T4_9X6_SHAPE = (9, 6)
# 3 sqrt(3) / 2, the factor of cos(3 theta) = factor * J3 / J2**1.5.
_LODE_FACTOR = 1.5 * _math.sqrt(3.0)
# Mandel index of the index pair (i, j), both orders.
_MANDEL_INDEX = {**{pq: a for a, pq in enumerate(MANDEL_PAIRS)}, **{pq[::-1]: a for a, pq in enumerate(MANDEL_PAIRS)}}


def _operand(name, what, value, shapes):
    """``value`` copied into a fresh local, its shape and its element type.

    Raises TaichiTypeError when the shape is not one of ``shapes`` or the
    element type is not f32 or f64.
    """
    expr = _Expr(value)
    shape = tuple(expr.get_shape()) if expr.is_tensor() else ()
    dtype = expr.element_type()
    if dtype not in _FLOAT_DTYPES:
        raise _TaichiTypeError(f"ti.nw.tensors.{name} supports f32 and f64, got {dtype}")
    if shape not in shapes:
        allowed = " or ".join(str(s) for s in shapes)
        raise _TaichiTypeError(f"ti.nw.tensors.{name}: {what} must be a {allowed} tensor, got shape {shape}")
    return _impl.expr_init(expr), shape, dtype


def _common_dtype(name, *dtypes):
    for dtype in dtypes[1:]:
        if dtype != dtypes[0]:
            raise _TaichiTypeError(f"ti.nw.tensors.{name}: operands mix element types {dtypes[0]} and {dtype}")
    return dtypes[0]


def _float_dtype(name, dtype):
    dtype = _cook_dtype(dtype)
    if dtype not in _FLOAT_DTYPES:
        raise _TaichiTypeError(f"ti.nw.tensors.{name} supports f32 and f64, got {dtype}")
    return dtype


def _at(value, *indices):
    return _impl.subscript(None, value, *indices)


def _sum(terms):
    # Left to right, in the order of the index equation.
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


def _shear_scale(alpha):
    # s_alpha: sqrt(2) for a shear pair, 1 otherwise.
    return _SQRT2 if _is_shear(alpha) else 1.0


def _scaled_6x6(C6, dt, factor):
    # C6[a, b] * factor(a, b); a factor of exactly 1 adds no multiplication.
    rows = []
    for a in range(6):
        row = []
        for b in range(6):
            f = factor(a, b)
            value = _at(C6, a, b)
            row.append(value if f == 1.0 else _const(dt, f) * value)
        rows.append(row)
    return _make_matrix(rows, dt)


def _scaled_shear(v, dt, f):
    # The three shear entries of a 6-vector times f.
    return _make_matrix([_at(v, a) if not _is_shear(a) else _const(dt, f) * _at(v, a) for a in range(6)], dt)


def _matmul(C, D, n, dt):
    # E[r, c] = C[r, m] D[m, c] for two n x n matrices.
    return _make_matrix([[_sum([_at(C, r, m) * _at(D, m, c) for m in range(n)]) for c in range(n)] for r in range(n)], dt)


def _mode_product(C, B, leg, dt):
    # E[..., p_leg, ...] = B[p_leg, m] C[..., m, ...] on T4 storage.
    rows = []
    for i in range(3):
        for j in range(3):
            row = []
            for k in range(3):
                for l in range(3):
                    index = [i, j, k, l]
                    terms = []
                    for m in range(3):
                        source = list(index)
                        source[leg] = m
                        p, q, r, s = source
                        terms.append(_at(B, index[leg], m) * _at(C, 3 * p + q, 3 * r + s))
                    row.append(_sum(terms))
            rows.append(row)
    return _make_matrix(rows, dt)


def _generated(name, public, dt, native, operands):
    # The result of the generated native body ``name`` where ``native`` asks for it, else None.
    if not _native.use_native(name, dt, native, "ti.nw.tensors." + public):
        return None
    (out,) = _native.insert(name, operands, "ti.nw.tensors." + public)
    return out


_NATIVE_NOTE = """

    ``native=True`` inserts one native statement with the same arithmetic in
    the same order instead of the straight-line code, on the x64, arm64 and
    CUDA backends only and not in differentiated kernels; ``native="auto"``
    takes the form the route table names for the backend. Without
    ``fast_math`` the two forms return the same bits, in f32 on CUDA the same
    values to rounding.
    """


def _with_native_note(function):
    if function.__doc__ is not None:
        function.__doc__ = function.__doc__.rstrip() + _NATIVE_NOTE
    return function


@_taichi_scope
@_with_native_note
def tensor4_apply(C, X, *, native=False):
    """Fourth-order tensor applied to a second-order tensor: ``Y[i,j] = C[i,j,k,l] X[k,l]``.

    * ``C`` a 6x6 ``T4_6`` (Mandel) and ``X`` a ``SymT2``: the matrix product
      ``C X``, a ``SymT2``. In Mandel coordinates this is the full contraction
      of the minor-symmetric tensor with the symmetric ``X``.
    * ``C`` a 9x9 ``T4`` and ``X`` a 3x3 matrix: ``Y`` is 3x3, the 9x9 matrix
      times the row-major 9-vector of ``X`` (natural pair order, ``k, l``).

    * ``C`` a 6x9 ``T4_6x9`` and ``X`` a 3x3 matrix: ``y[a] = C[a, 3k+l] X[k,l]``,
      a ``SymT2``.
    * ``C`` a 9x6 ``T4_9x6`` and ``X`` a ``SymT2``: ``Y[i,j] = C[3i+j, b] X[b]``,
      a 3x3 matrix.

    The case is chosen from the static shape of ``C``; any other shape raises
    TaichiTypeError when the kernel is compiled.
    """
    C, shape, dt_c = _operand("tensor4_apply", "C", C, (_T4_6_SHAPE, _T4_SHAPE, _T4_6X9_SHAPE, _T4_9X6_SHAPE))
    if shape == _T4_6_SHAPE:
        X, _, dt_x = _operand("tensor4_apply", "X", X, (_SYMT2_SHAPE,))
        dt = _common_dtype("tensor4_apply", dt_c, dt_x)
        out = _generated("tensor4_apply_6x6", "tensor4_apply", dt, native, (C, X))
        if out is not None:
            return out
        return _make_matrix([_sum([_at(C, a, b) * _at(X, b) for b in range(6)]) for a in range(6)], dt)
    if shape == _T4_6X9_SHAPE:
        X, _, dt_x = _operand("tensor4_apply", "X", X, (_MATRIX3_SHAPE,))
        dt = _common_dtype("tensor4_apply", dt_c, dt_x)
        out = _generated("tensor4_apply_6x9", "tensor4_apply", dt, native, (C, X))
        if out is not None:
            return out
        return _make_matrix(
            [_sum([_at(C, a, 3 * k + l) * _at(X, k, l) for k in range(3) for l in range(3)]) for a in range(6)], dt
        )
    if shape == _T4_9X6_SHAPE:
        X, _, dt_x = _operand("tensor4_apply", "X", X, (_SYMT2_SHAPE,))
        dt = _common_dtype("tensor4_apply", dt_c, dt_x)
        out = _generated("tensor4_apply_9x6", "tensor4_apply", dt, native, (C, X))
        if out is not None:
            return out
        return _make_matrix(
            [[_sum([_at(C, 3 * i + j, b) * _at(X, b) for b in range(6)]) for j in range(3)] for i in range(3)], dt
        )
    X, _, dt_x = _operand("tensor4_apply", "X", X, (_MATRIX3_SHAPE,))
    dt = _common_dtype("tensor4_apply", dt_c, dt_x)
    out = _generated("tensor4_apply_9x9", "tensor4_apply", dt, native, (C, X))
    if out is not None:
        return out
    return _make_matrix(
        [
            [_sum([_at(C, 3 * i + j, 3 * k + l) * _at(X, k, l) for k in range(3) for l in range(3)]) for j in range(3)]
            for i in range(3)
        ],
        dt,
    )


@_taichi_scope
@_with_native_note
def tensor4_apply_left(X, C, *, native=False):
    """Second-order tensor contracted with the first pair of a ``T4``: ``Y[k,l] = X[i,j] C[i,j,k,l]``.

    ``X`` is 3x3 and ``C`` a 9x9 ``T4``; ``Y`` is 3x3. Equals
    ``tensor4_apply(C^T, X)`` for the 9x9 transpose ``C^T``.
    """
    X, _, dt_x = _operand("tensor4_apply_left", "X", X, (_MATRIX3_SHAPE,))
    C, _, dt_c = _operand("tensor4_apply_left", "C", C, (_T4_SHAPE,))
    dt = _common_dtype("tensor4_apply_left", dt_x, dt_c)
    out = _generated("tensor4_apply_left", "tensor4_apply_left", dt, native, (X, C))
    if out is not None:
        return out
    return _make_matrix(
        [
            [_sum([_at(X, i, j) * _at(C, 3 * i + j, 3 * k + l) for i in range(3) for j in range(3)]) for l in range(3)]
            for k in range(3)
        ],
        dt,
    )


@_taichi_scope
@_with_native_note
def tensor4_compose(C, D, *, native=False):
    """Composition of two fourth-order tensors: ``E[i,j,m,n] = C[i,j,k,l] D[k,l,m,n]``.

    Both ``T4_6`` (6x6 Mandel): the matrix product ``C D``, a ``T4_6``. Both
    ``T4`` (9x9): the 9x9 matrix product, a ``T4``. Operands of different
    shapes raise TaichiTypeError when the kernel is compiled.
    """
    C, shape_c, dt_c = _operand("tensor4_compose", "C", C, (_T4_6_SHAPE, _T4_SHAPE))
    D, _, dt_d = _operand("tensor4_compose", "D", D, (shape_c,))
    dt = _common_dtype("tensor4_compose", dt_c, dt_d)
    out = _generated(f"tensor4_compose_{shape_c[0]}x{shape_c[0]}", "tensor4_compose", dt, native, (C, D))
    if out is not None:
        return out
    return _matmul(C, D, shape_c[0], dt)


@_taichi_scope
def dyad(A, B):
    """Dyadic product of two second-order tensors: ``C[i,j,k,l] = A[i,j] B[k,l]``, a ``T4``.

    ``A`` and ``B`` are 3x3; ``dyad(A, B)`` applied to ``X`` is ``A (B : X)``.
    """
    A, _, dt_a = _operand("dyad", "A", A, (_MATRIX3_SHAPE,))
    B, _, dt_b = _operand("dyad", "B", B, (_MATRIX3_SHAPE,))
    dt = _common_dtype("dyad", dt_a, dt_b)
    return _make_matrix(
        [[_at(A, i, j) * _at(B, k, l) for k in range(3) for l in range(3)] for i in range(3) for j in range(3)], dt
    )


@_taichi_scope
def dyad_mandel(a, b):
    """Dyadic product of two ``SymT2``: the 6x6 outer product ``a b^T``, a ``T4_6``.

    It is the Mandel form of ``C[i,j,k,l] = A[i,j] B[k,l]`` for the symmetric
    tensors ``A`` and ``B`` of ``a`` and ``b``.
    """
    a, _, dt_a = _operand("dyad_mandel", "a", a, (_SYMT2_SHAPE,))
    b, _, dt_b = _operand("dyad_mandel", "b", b, (_SYMT2_SHAPE,))
    dt = _common_dtype("dyad_mandel", dt_a, dt_b)
    return _make_matrix([[_at(a, r) * _at(b, c) for c in range(6)] for r in range(6)], dt)


@_taichi_scope
def vol_projector_mandel(dtype):
    """Volumetric projector ``(1/3) delta_ij delta_kl`` as a ``T4_6``.

    Entries ``1/3`` in the upper-left 3x3 block (rounded once to ``dtype``),
    zero elsewhere.
    """
    dtype = _float_dtype("vol_projector_mandel", dtype)
    third = 1.0 / 3.0
    return _make_matrix([[third if r < 3 and c < 3 else 0.0 for c in range(6)] for r in range(6)], dtype)


@_taichi_scope
def dev_projector_mandel(dtype):
    """Deviatoric projector ``identity_mandel - vol_projector_mandel`` as a ``T4_6``.

    Each entry is the difference of the two constants, taken in ``dtype``.
    """
    dtype = _float_dtype("dev_projector_mandel", dtype)
    third = 1.0 / 3.0
    return _make_matrix(
        [
            [
                _const(dtype, 1.0 if r == c else 0.0) - _const(dtype, third if r < 3 and c < 3 else 0.0)
                for c in range(6)
            ]
            for r in range(6)
        ],
        dtype,
    )


@_taichi_scope
@_with_native_note
def acoustic(C, n, *, native=False):
    """Acoustic tensor ``Q[i,k] = n[j] C[i,j,k,l] n[l]`` of a ``T4_6`` and a direction.

    ``C`` is a 6x6 Mandel operator, read as its minor-symmetric tensor
    ``C[i,j,k,l] = C6[a,b] / (s_a s_b)``; ``n`` is a 3-vector (not normalised
    here). ``Q`` is 3x3.
    """
    C, _, dt_c = _operand("acoustic", "C", C, (_T4_6_SHAPE,))
    n, _, dt_n = _operand("acoustic", "n", n, (_VECTOR3_SHAPE,))
    dt = _common_dtype("acoustic", dt_c, dt_n)
    out = _generated("acoustic", "acoustic", dt, native, (C, n))
    if out is not None:
        return out
    rows = []
    for i in range(3):
        row = []
        for k in range(3):
            terms = []
            for j in range(3):
                for l in range(3):
                    a, b = _MANDEL_INDEX[(i, j)], _MANDEL_INDEX[(k, l)]
                    scale = (1.0, _INV_SQRT2, 0.5)[_is_shear(a) + _is_shear(b)]
                    term = _at(n, j) * _at(C, a, b) * _at(n, l)
                    terms.append(term if scale == 1.0 else _const(dt, scale) * term)
            row.append(_sum(terms))
        rows.append(row)
    return _make_matrix(rows, dt)


@_taichi_scope
@_with_native_note
def tensor4_mode(C, B, leg, *, native=False):
    """Product of a ``T4`` and a 3x3 matrix on one leg.

    ``leg`` is a Python int (a compile-time constant):

    * 0: ``E[i,j,k,l] = B[i,m] C[m,j,k,l]``
    * 1: ``E[i,j,k,l] = B[j,m] C[i,m,k,l]``
    * 2: ``E[i,j,k,l] = B[k,m] C[i,j,m,l]``
    * 3: ``E[i,j,k,l] = B[l,m] C[i,j,k,m]``

    The four mode products with one ``B`` give
    ``tensor4_transform(C, B, "full")`` up to rounding.
    """
    if isinstance(leg, bool) or not isinstance(leg, int) or not 0 <= leg <= 3:
        raise _TaichiTypeError(f"ti.nw.tensors.tensor4_mode: leg must be a Python int 0 to 3, got {leg!r}")
    C, _, dt_c = _operand("tensor4_mode", "C", C, (_T4_SHAPE,))
    B, _, dt_b = _operand("tensor4_mode", "B", B, (_MATRIX3_SHAPE,))
    dt = _common_dtype("tensor4_mode", dt_c, dt_b)
    if native is not False:
        leg = _native_table.canonical(leg, (0, 1, 2, 3))
        out = _generated(f"tensor4_mode_{leg}", "tensor4_mode", dt, native, (C, B))
        if out is not None:
            return out
    return _mode_product(C, B, leg, dt)


def _mode2_operands(C, A, B):
    C, _, dt_c = _operand("tensor4_mode2", "C", C, (_T4_SHAPE,))
    A, _, dt_a = _operand("tensor4_mode2", "A", A, (_MATRIX3_SHAPE,))
    B, _, dt_b = _operand("tensor4_mode2", "B", B, (_MATRIX3_SHAPE,))
    dt = _common_dtype("tensor4_mode2", dt_c, dt_a, dt_b)
    return C, A, B, dt


@_taichi_scope
def tensor4_mode2(C, A, B, *, native=False):
    """Product of a ``T4`` on its first and third legs: ``E[i,j,k,l] = A[i,m] B[k,n] C[m,j,n,l]``.

    ``A`` and ``B`` are 3x3. Computed as the mode product on leg 0 with ``A``
    followed by the one on leg 2 with ``B``. ``A = B = I`` returns ``C``
    exactly for finite ``C``.

    By default (``native=False``) the product is expanded inline as
    straight-line Taichi code on every backend, also in differentiated
    kernels. ``native=True`` (a Python bool) calls the native operation
    instead: a body with rolled loops kept as a call, on the x64, arm64 and
    CUDA backends only; other backends and differentiated kernels raise an
    error at compile time. Measured on CUDA, the native form runs slower than
    the inline form and does not shorten the first launch; it is kept for
    callers that need a call boundary. The two forms agree to rounding.
    """
    if not isinstance(native, bool):
        raise _TaichiSyntaxError("ti.nw.tensors.tensor4_mode2: native must be a Python bool")
    if not native:
        return _tensor4_mode2_inline(C, A, B)
    C, A, B, _ = _mode2_operands(C, A, B)
    (out,) = _native.insert("tensor4_mode2", (C, A, B), "ti.nw.tensors.tensor4_mode2")
    return out


@_taichi_scope
def _tensor4_mode2_inline(C, A, B):
    """Inline form of :func:`tensor4_mode2`: the two mode products as straight-line code."""
    C, A, B, dt = _mode2_operands(C, A, B)
    first = _impl.expr_init(_mode_product(C, A, 0, dt))
    return _mode_product(first, B, 2, dt)


@_taichi_scope
def voigt_gamma_to_mandel(C6):
    """``T4_6`` of a 6x6 ``voigt_gamma`` matrix: ``C_M[a,b] = s_a s_b C6[a,b]``.

    The ``voigt_gamma`` matrix maps engineering strain (shear entries 2 e_ij) to tensorial stress.
    No symmetry is checked or imposed.
    """
    C6, _, dt = _operand("voigt_gamma_to_mandel", "C6", C6, (_T4_6_SHAPE,))
    return _scaled_6x6(C6, dt, _pair_weight)


@_taichi_scope
def mandel_to_voigt_gamma(C6):
    """6x6 ``voigt_gamma`` matrix of a ``T4_6``: ``C6[a,b] = C_M[a,b] / (s_a s_b)``.

    The ``voigt_gamma`` matrix maps engineering strain (shear entries 2 e_ij) to tensorial stress.
    No symmetry is checked or imposed.
    """
    C6, _, dt = _operand("mandel_to_voigt_gamma", "C6", C6, (_T4_6_SHAPE,))
    return _scaled_6x6(C6, dt, lambda a, b: 1.0 / _pair_weight(a, b))


@_taichi_scope
@_with_native_note
def voigt_to_mandel(C6, *, native=False):
    """``T4_6`` of a 6x6 ``voigt`` matrix: ``C_M[a,b] = (s_a / s_b) C6[a,b]``.

    The ``voigt`` matrix maps tensorial strain (shear entries e_ij) to tensorial stress.
    No symmetry is checked or imposed.
    """
    C6, _, dt = _operand("voigt_to_mandel", "C6", C6, (_T4_6_SHAPE,))
    out = _generated("voigt_to_mandel", "voigt_to_mandel", dt, native, (C6,))
    if out is not None:
        return out
    return _scaled_6x6(C6, dt, lambda a, b: _shear_scale(a) / _shear_scale(b))


@_taichi_scope
@_with_native_note
def mandel_to_voigt(C6, *, native=False):
    """6x6 ``voigt`` matrix of a ``T4_6``: ``C6[a,b] = (s_b / s_a) C_M[a,b]``.

    The ``voigt`` matrix maps tensorial strain (shear entries e_ij) to tensorial stress.
    No symmetry is checked or imposed.
    """
    C6, _, dt = _operand("mandel_to_voigt", "C6", C6, (_T4_6_SHAPE,))
    out = _generated("mandel_to_voigt", "mandel_to_voigt", dt, native, (C6,))
    if out is not None:
        return out
    return _scaled_6x6(C6, dt, lambda a, b: _shear_scale(b) / _shear_scale(a))


@_taichi_scope
def tensorial_to_mandel(v):
    """``SymT2`` of a tensorial 6-vector (shear entry ``e_ij``): shear entries times sqrt(2)."""
    v, _, dt = _operand("tensorial_to_mandel", "v", v, (_SYMT2_SHAPE,))
    return _scaled_shear(v, dt, _SQRT2)


@_taichi_scope
def mandel_to_tensorial(v):
    """Tensorial 6-vector (shear entry ``e_ij``) of a ``SymT2``: shear entries times 1/sqrt(2)."""
    v, _, dt = _operand("mandel_to_tensorial", "v", v, (_SYMT2_SHAPE,))
    return _scaled_shear(v, dt, _INV_SQRT2)


@_taichi_scope
def engineering_to_mandel(v):
    """``SymT2`` of an engineering 6-vector (shear entry ``2 e_ij``): shear entries times 1/sqrt(2)."""
    v, _, dt = _operand("engineering_to_mandel", "v", v, (_SYMT2_SHAPE,))
    return _scaled_shear(v, dt, _INV_SQRT2)


@_taichi_scope
def mandel_to_engineering(v):
    """Engineering 6-vector (shear entry ``2 e_ij``) of a ``SymT2``: shear entries times sqrt(2)."""
    v, _, dt = _operand("mandel_to_engineering", "v", v, (_SYMT2_SHAPE,))
    return _scaled_shear(v, dt, _SQRT2)


@_taichi_scope
def flat81_to_t4(c):
    """``T4`` of a flat 81-vector ``c[27i + 9j + 3k + l] = C[i,j,k,l]``.

    The element order is that of row-major T4 storage: ``M[r, s] = c[9r + s]``,
    a reshape with no arithmetic.
    """
    c, _, dt = _operand("flat81_to_t4", "c", c, (_FLAT81_SHAPE,))
    return _make_matrix([[_at(c, 9 * r + s) for s in range(9)] for r in range(9)], dt)


@_taichi_scope
def t4_to_flat81(C):
    """Flat 81-vector ``c[27i + 9j + 3k + l] = C[i,j,k,l]`` of a ``T4``: ``c[9r + s] = M[r, s]``."""
    C, _, dt = _operand("t4_to_flat81", "C", C, (_T4_SHAPE,))
    return _make_matrix([_at(C, r, s) for r in range(9) for s in range(9)], dt)


def _basis_entry(row, alpha):
    # E[3i + j, alpha]: entry (i, j) of the unit symmetric basis tensor alpha.
    i, j = divmod(row, 3)
    if _MANDEL_INDEX[(i, j)] != alpha:
        return 0.0
    return _INV_SQRT2 if i != j else 1.0


@_taichi_scope
def mandel_to_full_map(dtype):
    """The 9x6 matrix ``E`` with ``vec(S) = E v`` for the ``SymT2`` ``v`` of a symmetric ``S``.

    ``E[3i + j, a]`` is entry ``(i, j)`` of the unit symmetric basis tensor
    ``a``: 1 for a normal pair, ``1/sqrt(2)`` (rounded once to ``dtype``) in
    both positions of a shear pair, zero elsewhere. ``vec`` is the row-major
    9-vector of a 3x3 matrix.
    """
    dtype = _float_dtype("mandel_to_full_map", dtype)
    return _make_matrix([[_basis_entry(r, a) for a in range(6)] for r in range(9)], dtype)


@_taichi_scope
def full_to_mandel_map(dtype):
    """The 6x9 matrix ``E^T``: ``E^T vec(X)`` is the ``SymT2`` of the symmetric part of ``X``.

    The transpose of :func:`mandel_to_full_map`. ``E^T E`` is the 6x6 identity
    and ``E E^T`` is ``sym_projector_t4``, both to rounding.
    """
    dtype = _float_dtype("full_to_mandel_map", dtype)
    return _make_matrix([[_basis_entry(r, a) for r in range(9)] for a in range(6)], dtype)


def _reduce_pair(read, alpha, dt):
    # Entry alpha of E^T applied along a full paired index; read(row) reads it.
    p, q = MANDEL_PAIRS[alpha]
    if p == q:
        return read(3 * p + q)
    return _const(dt, _INV_SQRT2) * (read(3 * p + q) + read(3 * q + p))


def _expand_pair(read, row, dt):
    # Entry row of E applied along a Mandel index; read(alpha) reads it.
    i, j = divmod(row, 3)
    value = read(_MANDEL_INDEX[(i, j)])
    return value if i == j else _const(dt, _INV_SQRT2) * value


@_taichi_scope
def t4_to_mandel_full(C):
    """``T4_6x9`` of a ``T4``: ``M = E^T C``, Mandel coordinates on the first index pair.

    ``M[a, 3k+l] = C[p,p,k,l]`` for a normal pair ``a = (p, p)`` and
    ``(C[p,q,k,l] + C[q,p,k,l]) / sqrt(2)`` for a shear pair ``a = (p, q)``:
    the value of ``C`` is replaced by its symmetric part. No symmetry is
    checked.
    """
    C, _, dt = _operand("t4_to_mandel_full", "C", C, (_T4_SHAPE,))
    return _make_matrix([[_reduce_pair(lambda r, c=c: _at(C, r, c), a, dt) for c in range(9)] for a in range(6)], dt)


@_taichi_scope
def mandel_full_to_t4(M):
    """``T4`` of a ``T4_6x9``: ``C = E M``, symmetric in its first index pair.

    ``C[i,j,k,l] = M[a, 3k+l]`` for a normal pair ``a = (i, j)`` and
    ``M[a, 3k+l] / sqrt(2)`` for a shear pair.
    """
    M, _, dt = _operand("mandel_full_to_t4", "M", M, (_T4_6X9_SHAPE,))
    return _make_matrix([[_expand_pair(lambda a, c=c: _at(M, a, c), r, dt) for c in range(9)] for r in range(9)], dt)


@_taichi_scope
def t4_to_full_mandel(C):
    """``T4_9x6`` of a ``T4``: ``M = C E``, the tensor restricted to symmetric arguments.

    ``M[3i+j, b] = C[i,j,r,r]`` for a normal pair ``b = (r, r)`` and
    ``(C[i,j,r,s] + C[i,j,s,r]) / sqrt(2)`` for a shear pair ``b = (r, s)``.
    No symmetry is checked.
    """
    C, _, dt = _operand("t4_to_full_mandel", "C", C, (_T4_SHAPE,))
    return _make_matrix([[_reduce_pair(lambda c, r=r: _at(C, r, c), b, dt) for b in range(6)] for r in range(9)], dt)


@_taichi_scope
def full_mandel_to_t4(M):
    """``T4`` of a ``T4_9x6``: ``C = M E^T``, symmetric in its second index pair.

    ``C[i,j,k,l] = M[3i+j, b]`` for a normal pair ``b = (k, l)`` and
    ``M[3i+j, b] / sqrt(2)`` for a shear pair. ``C`` acts on the symmetric
    part of its argument.
    """
    M, _, dt = _operand("full_mandel_to_t4", "M", M, (_T4_9X6_SHAPE,))
    return _make_matrix([[_expand_pair(lambda b, r=r: _at(M, r, b), c, dt) for c in range(9)] for r in range(9)], dt)


@_taichi_scope
def mandel_to_mandel_full(C6):
    """``T4_6x9`` of a ``T4_6``: ``M = C6 E^T``, the operator acting on the symmetric part of a 3x3 argument."""
    C6, _, dt = _operand("mandel_to_mandel_full", "C6", C6, (_T4_6_SHAPE,))
    return _make_matrix([[_expand_pair(lambda b, a=a: _at(C6, a, b), c, dt) for c in range(9)] for a in range(6)], dt)


@_taichi_scope
def mandel_full_to_mandel(M):
    """``T4_6`` of a ``T4_6x9``: ``C6 = M E``, the tensor restricted to symmetric arguments."""
    M, _, dt = _operand("mandel_full_to_mandel", "M", M, (_T4_6X9_SHAPE,))
    return _make_matrix([[_reduce_pair(lambda c, a=a: _at(M, a, c), b, dt) for b in range(6)] for a in range(6)], dt)


@_taichi_scope
def mandel_to_full_mandel(C6):
    """``T4_9x6`` of a ``T4_6``: ``M = E C6``, the value written as a full (symmetric) second-order tensor."""
    C6, _, dt = _operand("mandel_to_full_mandel", "C6", C6, (_T4_6_SHAPE,))
    return _make_matrix([[_expand_pair(lambda a, b=b: _at(C6, a, b), r, dt) for b in range(6)] for r in range(9)], dt)


@_taichi_scope
def full_mandel_to_mandel(M):
    """``T4_6`` of a ``T4_9x6``: ``C6 = E^T M``, the value replaced by its symmetric part."""
    M, _, dt = _operand("full_mandel_to_mandel", "M", M, (_T4_9X6_SHAPE,))
    return _make_matrix([[_reduce_pair(lambda r, b=b: _at(M, r, b), a, dt) for b in range(6)] for a in range(6)], dt)


@_func
def _principal_invariants(A):
    dt = _element_type(A)
    a00, a11, a22 = A[0, 0], A[1, 1], A[2, 2]
    a01, a02, a12 = A[0, 1], A[0, 2], A[1, 2]
    i1 = a00 + a11 + a22
    i2 = a00 * a11 + a11 * a22 + a00 * a22 - a01 * a01 - a02 * a02 - a12 * a12
    i3 = a00 * (a11 * a22 - a12 * a12) - a01 * (a01 * a22 - a12 * a02) + a02 * (a01 * a12 - a11 * a02)
    return _make_matrix([i1, i2, i3], dt)


@_func
def _deviator_upper(A):
    # (s00, s11, s22, s01, s02, s12) of the deviator. The diagonal is formed
    # from differences of the diagonal of A, so equal entries give exact zeros.
    dt = _element_type(A)
    third = _const(dt, 1.0 / 3.0)
    d01 = A[0, 0] - A[1, 1]
    d02 = A[0, 0] - A[2, 2]
    d12 = A[1, 1] - A[2, 2]
    return _make_matrix([third * (d01 + d02), third * (d12 - d01), -third * (d02 + d12), A[0, 1], A[0, 2], A[1, 2]], dt)


@_func
def _j2_j3(s):
    # J2 and J3 of a trace-free symmetric tensor given by its upper triangle.
    dt = _element_type(s)
    j2 = _const(dt, 0.5) * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) + s[3] * s[3] + s[4] * s[4] + s[5] * s[5]
    j3 = s[0] * (s[1] * s[2] - s[5] * s[5]) - s[3] * (s[3] * s[2] - s[5] * s[4]) + s[4] * (s[3] * s[5] - s[1] * s[4])
    return _make_matrix([j2, j3], dt)


def _high_scale(dt):
    return _const(dt, 2.0**125 if dt == _primitive_types.f32 else 2.0**1021)


def _safe_ratio(x, scale, dt, reciprocal=False):
    """``x / scale`` with a reciprocal that is never subnormal: both are divided by 8 above the threshold.

    ``fast_math`` lets the compiler merge the factor of ``x`` into an explicit reciprocal, which
    undoes this for ``reciprocal=True``.
    """
    high = scale > _high_scale(dt)
    eighth = _const(dt, 0.125)
    divisor = _local(_ops.select(high, scale * eighth, scale))
    numerator = x * _ops.select(high, eighth, _const(dt, 1.0))
    if reciprocal:
        return numerator * (_const(dt, 1.0) / divisor)
    return numerator / divisor


@_func
def _lode_angle(A):
    dt = _element_type(A)
    s = _deviator_upper(A)
    m = _ops.max(
        _ops.max(_ops.max(_ops.abs(s[0]), _ops.abs(s[1])), _ops.max(_ops.abs(s[2]), _ops.abs(s[3]))),
        _ops.max(_ops.abs(s[4]), _ops.abs(s[5])),
    )
    zero = _const(dt, 0.0)
    theta = _const(dt, 0.0)
    # Entry by entry, so a NaN entry never counts as a zero deviator, whatever
    # the maximum makes of it.
    if not (s[0] == zero and s[1] == zero and s[2] == zero and s[3] == zero and s[4] == zero and s[5] == zero):
        # With the deviator scaled to largest entry 1, its J2 is at least 3/4
        # and no product overflows or underflows. A NaN or infinite entry
        # makes the scaled deviator, and so the cosine, NaN.
        j = _j2_j3(_safe_ratio(s, m, dt))
        c = _const(dt, _LODE_FACTOR) * j[1] / (j[0] * _ops.sqrt(j[0]))
        # Clamped by comparisons, which leave a NaN cosine as it is.
        if c > _const(dt, 1.0):
            c = _const(dt, 1.0)
        if c < _const(dt, -1.0):
            c = _const(dt, -1.0)
        theta = _ops.acos(c) / _const(dt, 3.0)
    return theta


@_taichi_scope
def principal_invariants(A):
    """Principal invariants ``(I1, I2, I3)`` of a symmetric 3x3 matrix, a 3-vector.

    ``I1 = A[i,i]``, ``I2 = (A[i,i] A[j,j] - A[i,j] A[i,j]) / 2`` and
    ``I3 = det A``: the coefficients of
    ``det(x I - A) = x^3 - I1 x^2 + I2 x - I3``. Only the upper triangle of
    ``A`` is read. Defined for every finite ``A``; the products are not
    scaled, so ``I2`` and ``I3`` overflow or underflow like ``|A|^2`` and
    ``|A|^3``.
    """
    A, _, _ = _operand("principal_invariants", "A", A, (_MATRIX3_SHAPE,))
    return _principal_invariants(A)


@_taichi_scope
def deviatoric_invariants(A):
    """Invariants ``(J2, J3)`` of the deviator of a symmetric 3x3 matrix, a 2-vector.

    With ``s = A - (A[k,k] / 3) I``: ``J2 = s[i,j] s[i,j] / 2`` and
    ``J3 = det s``. Only the upper triangle of ``A`` is read. ``J2 >= 0``
    always. The diagonal of ``s`` is formed from differences of the diagonal
    of ``A``, so a multiple of the identity gives exactly ``(0, 0)``. Defined
    for every finite ``A``; the products are not scaled, so ``J2`` and ``J3``
    overflow or underflow like ``|s|^2`` and ``|s|^3``.
    """
    A, _, _ = _operand("deviatoric_invariants", "A", A, (_MATRIX3_SHAPE,))
    return _j2_j3(_deviator_upper(A))


@_taichi_scope
def lode_angle(A):
    """Lode angle ``theta`` of a symmetric 3x3 matrix, in radians, in ``[0, pi/3]``.

    ``cos(3 theta) = (3 sqrt(3) / 2) J3 / J2^(3/2)`` with ``(J2, J3)`` of
    :func:`deviatoric_invariants`. With principal values ``a1 >= a2 >= a3``,
    ``theta = 0`` when ``a2 = a3`` (as in uniaxial tension), ``pi/6`` when
    ``a2`` is the mean of the other two (as in pure shear) and ``pi/3`` when
    ``a1 = a2`` (as in uniaxial compression). Only the upper triangle of
    ``A`` is read.

    The angle is undefined for a zero deviator; the result is then exactly 0.
    That case is taken only when every entry of the computed deviator is zero,
    with no tolerance: for a nearly isotropic ``A`` the result is the angle of
    whatever deviator rounding leaves. The deviator is scaled by its largest
    entry first, so the result does not depend on the magnitude of ``A`` and
    nothing underflows; nothing overflows while the entries of ``A`` stay
    within a quarter of the largest finite value of the dtype. The cosine is
    clamped to ``[-1, 1]``. Near ``theta = 0`` and ``pi/3`` the arccosine
    turns a rounding error ``e`` of the cosine into an error of order
    ``sqrt(e)`` in the angle.

    The result is NaN when the upper triangle of ``A`` holds a NaN or an
    infinite entry, or entries so large that the deviator overflows.
    """
    A, _, _ = _operand("lode_angle", "A", A, (_MATRIX3_SHAPE,))
    return _lode_angle(A)


def _local(value):
    # An intermediate used several times becomes one local variable.
    return _impl.expr_init(value)


def _scalar_operand(name, what, value, dt):
    """A scalar of dtype ``dt``: a Python number as a constant, else a local copy.

    Raises TaichiTypeError for a bool, a tensor or a scalar of another dtype.
    """
    if isinstance(value, bool):
        raise _TaichiTypeError(f"ti.nw.tensors.{name}: {what} must be a scalar of {dt}, got {value!r}")
    if isinstance(value, (int, float)):
        return _const(dt, float(value))
    expr = _Expr(value)
    if expr.is_tensor():
        raise _TaichiTypeError(
            f"ti.nw.tensors.{name}: {what} must be a scalar of {dt}, got shape {tuple(expr.get_shape())}"
        )
    if expr.element_type() != dt:
        raise _TaichiTypeError(f"ti.nw.tensors.{name}: operands mix element types {dt} and {expr.element_type()}")
    return _local(expr)


def _nonfinite_scalar(value, dt):
    """Test exponent bits even when fast math can eliminate NaN comparisons."""
    if dt == _primitive_types.f32:
        itype, bits = _primitive_types.i32, 0x7F800000
    else:
        itype, bits = _primitive_types.i64, 0x7FF0000000000000
    mask = _Expr(bits, dtype=itype)
    return _ops.bit_and(_ops.bit_cast(value, itype), mask) == mask


def _nonfinite_status(A, dt, det=None):
    """Return STATUS_NONFINITE for a nonfinite entry or supplied determinant."""
    bad = None
    for i in range(3):
        for j in range(3):
            hit = _nonfinite_scalar(_at(A, i, j), dt)
            bad = hit if bad is None else bad | hit
    if det is not None:
        bad = bad | (_nonfinite_scalar(det, dt))
    i32 = _primitive_types.i32
    return _local(_ops.select(bad, _Expr(STATUS_NONFINITE, dtype=i32), _Expr(STATUS_OK, dtype=i32)))


def _two_point_kinematics(name, F, S, G):
    F, _, dt_f = _operand(name, "F", F, (_MATRIX3_SHAPE,))
    S, _, dt_s = _operand(name, "S", S, (_MATRIX3_SHAPE,))
    G, _, dt_g = _operand(name, "grad_v", G, (_MATRIX3_SHAPE,))
    return F, S, G, (dt_f, dt_s, dt_g)


def _ft_times(F, G, dt):
    # H[i, j] = F[k, i] G[k, j]: F^T G.
    return _local(
        _make_matrix([[_sum([_at(F, k, i) * _at(G, k, j) for k in range(3)]) for j in range(3)] for i in range(3)], dt)
    )


def _sym_half(H, dt):
    # dE = (H + H^T) / 2; the diagonal is H's own.
    half = _const(dt, 0.5)
    return _local(
        _make_matrix(
            [[_at(H, i, i) if i == j else half * (_at(H, i, j) + _at(H, j, i)) for j in range(3)] for i in range(3)],
            dt,
        )
    )


def _pk1_increment(F, S, G, dS, dt):
    # dP[i, j] = G[i, k] S[k, j] + F[i, k] dS[k, j], one sum per entry.
    return _local(
        _make_matrix(
            [
                [
                    _sum(
                        [_at(G, i, k) * _at(S, k, j) for k in range(3)]
                        + [_at(F, i, k) * _at(dS, k, j) for k in range(3)]
                    )
                    for j in range(3)
                ]
                for i in range(3)
            ],
            dt,
        )
    )


@_taichi_scope
@_with_native_note
def two_point_tangent_apply(F, S, C, grad_v, *, native=False):
    """``(dP, status)``: the first Piola-Kirchhoff increment ``dP = grad_v S + F (C : dE)``, ``dE = sym(F^T grad_v)``.

    The action of the two-point tangent ``A = dP/dF`` of ``P = F S(E)`` on
    ``grad_v``, computed without forming ``A`` (81 entries). Operands:

    * ``F``: 3x3 deformation gradient, ``F[i, J] = d x_i / d X_J``.
    * ``S``: 3x3 second Piola-Kirchhoff stress, used as given (all nine
      entries are read); ``dP`` is the derivative of ``F S`` only for a
      symmetric ``S``.
    * ``C``: the material tangent ``dS/dE``, in one of two layouts chosen
      by its static shape:

      - 6x6 ``T4_6`` (Mandel, order ``MANDEL_PAIRS``: ``xx, yy, zz, xy, xz,
        yz``, shear rows and columns scaled by ``sqrt(2)``, so
        ``C6[a, b] = s_a s_b C[p_a, q_a, p_b, q_b]`` with ``s = 1`` for a
        normal pair and ``sqrt(2)`` for a shear pair): the convention of
        :func:`tensor4_apply` and :func:`mandel_to_t4`. A Voigt layout is
        converted once with :func:`voigt_to_mandel` (tensorial strain) or
        :func:`voigt_gamma_to_mandel` (engineering strain). ``C6`` need not
        be symmetric.
      - 9x9 ``T4`` storage, ``C[3i + j, 3k + l] = C[i, j, k, l]``, with no
        symmetry assumed.

    * ``grad_v``: 3x3 reference gradient of the direction,
      ``grad_v[i, J] = d v_i / d X_J``, the layout of ``F``.

    All operands share one dtype, f32 or f64; the arithmetic is in that
    dtype. With ``H[i, j] = F[k, i] grad_v[k, j]`` (``H = F^T grad_v``,
    summation over repeated indices) and ``dE[i, j] = (H[i, j] + H[j, i]) / 2``:

    * Mandel ``C``: ``e[a] = s_a dE[p_a, q_a]`` (computed as ``H[p, p]`` for a
      normal pair and ``(H[p, q] + H[q, p]) / sqrt(2)`` for a shear pair),
      ``t[a] = C6[a, b] e[b]``, ``dS[p_a, q_a] = dS[q_a, p_a] = t[a] / s_a``.
      This is ``dS[i, j] = C[i, j, k, l] dE[k, l]`` for the minor-symmetric
      tensor ``C[i, j, k, l] = C6[a(i, j), b(k, l)] / (s_a s_b)``.
    * T4 ``C``: ``dS[i, j] = C[3i + j, 3k + l] dE[k, l]``, all 81 products
      (``dS`` is symmetric only if ``C`` is symmetric in ``i, j``).

    Then ``dP[i, j] = grad_v[i, k] S[k, j] + F[i, k] dS[k, j]``, each entry
    one sum of the six products in that order.

    ``status`` (i32) is ``STATUS_NONFINITE`` when an entry of ``dP`` is
    infinite or NaN (non-finite input that reaches ``dP``, or overflow) and
    ``STATUS_OK`` otherwise; the test reads exponent bits, so it holds under
    fast math. ``dP`` is returned as computed either way and nothing is
    clamped. ``status`` is computed from ``dP`` alone.

    The caller keeps ``F``, ``S`` and ``C`` of each point from its stress
    update; between calls of a matrix-free product only ``grad_v`` changes.
    Wrong shapes, non-float dtypes or mixed dtypes raise TaichiTypeError
    when the kernel is compiled.
    """
    name = "two_point_tangent_apply"
    F, S, G, dts = _two_point_kinematics(name, F, S, grad_v)
    C, shape, dt_c = _operand(name, "C", C, (_T4_6_SHAPE, _T4_SHAPE))
    dt = _common_dtype(name, *dts, dt_c)
    body = f"{name}_{shape[0]}x{shape[1]}"
    if _native.use_native(body, dt, native, "ti.nw.tensors." + name):
        return tuple(_native.insert(body, (F, S, C, G), "ti.nw.tensors." + name))
    H = _ft_times(F, G, dt)
    if shape == _T4_6_SHAPE:
        r = _const(dt, _INV_SQRT2)
        e = _local(
            _make_matrix(
                [_at(H, p, q) if p == q else r * (_at(H, p, q) + _at(H, q, p)) for p, q in MANDEL_PAIRS],
                dt,
            )
        )
        t = _local(_make_matrix([_sum([_at(C, a, b) * _at(e, b) for b in range(6)]) for a in range(6)], dt))
        dS = _local(
            _make_matrix(
                [
                    [_at(t, _MANDEL_INDEX[(i, j)]) if i == j else r * _at(t, _MANDEL_INDEX[(i, j)]) for j in range(3)]
                    for i in range(3)
                ],
                dt,
            )
        )
    else:
        dE = _sym_half(H, dt)
        dS = _local(
            _make_matrix(
                [
                    [
                        _sum([_at(C, 3 * i + j, 3 * k + l) * _at(dE, k, l) for k in range(3) for l in range(3)])
                        for j in range(3)
                    ]
                    for i in range(3)
                ],
                dt,
            )
        )
    dP = _pk1_increment(F, S, G, dS, dt)
    return dP, _nonfinite_status(dP, dt)


@_taichi_scope
@_with_native_note
def two_point_tangent_apply_isotropic(F, S, lam, mu, grad_v, *, native=False):
    """``(dP, status)``: :func:`two_point_tangent_apply` for the isotropic tangent ``C = lam I (x) I + 2 mu I_sym``.

    ``F``, ``S`` and ``grad_v`` are 3x3 as in :func:`two_point_tangent_apply`;
    ``lam`` and ``mu`` are the Lame constants, scalars of the same dtype
    (f32 or f64) or Python numbers (then constants of that dtype). With
    ``H = F^T grad_v`` and ``dE = (H + H^T) / 2`` as there,
    ``C : dE = lam tr(dE) I + 2 mu dE`` and::

        dP[i, j] = (grad_v[i, k] S[k, j])
                   + (lam tr(H)) F[i, j]
                   + (2 mu) (F[i, k] dE[k, j])

    summed in that order, with ``tr(H) = H[0, 0] + H[1, 1] + H[2, 2]``
    (equal to ``tr(dE)``). Agrees with :func:`two_point_tangent_apply` on
    the Mandel matrix of the same tangent to rounding, not bit for bit.

    ``status`` is that of :func:`two_point_tangent_apply`: ``STATUS_NONFINITE``
    when an entry of ``dP`` is infinite or NaN, ``STATUS_OK`` otherwise. No
    sign or range of ``lam`` and ``mu`` is checked. Wrong shapes, a bool,
    non-float or mixed dtypes raise TaichiTypeError when the kernel is
    compiled.
    """
    name = "two_point_tangent_apply_isotropic"
    F, S, G, dts = _two_point_kinematics(name, F, S, grad_v)
    dt = _common_dtype(name, *dts)
    lam = _scalar_operand(name, "lam", lam, dt)
    mu = _scalar_operand(name, "mu", mu, dt)
    if _native.use_native(name, dt, native, "ti.nw.tensors." + name):
        return tuple(_native.insert(name, (F, S, lam, mu, G), "ti.nw.tensors." + name))
    H = _ft_times(F, G, dt)
    dE = _sym_half(H, dt)
    ltr = _local(lam * (_at(H, 0, 0) + _at(H, 1, 1) + _at(H, 2, 2)))
    two_mu = _local(_const(dt, 2.0) * mu)
    dP = _local(
        _make_matrix(
            [
                [
                    _sum([_at(G, i, k) * _at(S, k, j) for k in range(3)])
                    + ltr * _at(F, i, j)
                    + two_mu * _sum([_at(F, i, k) * _at(dE, k, j) for k in range(3)])
                    for j in range(3)
                ]
                for i in range(3)
            ],
            dt,
        )
    )
    return dP, _nonfinite_status(dP, dt)


# Import after defining the helpers these modules use to avoid circular initialization.
from taichi.nw._tensor_bulk import voigt_average_bulk_modulus
from taichi.nw._tensor_cartesian import axial, cofactor, hat, inverse3_det
from taichi.nw._tensor_congruence import congruence
from taichi.nw._tensor_jump import jump_basis, sym_outer
from taichi.nw._tensor_modal import low_rank_update_apply


__all__ = [
    "MANDEL_PAIRS",
    "STATUS_NONFINITE",
    "STATUS_OK",
    "STATUS_SINGULAR",
    "SymT2",
    "T4",
    "T4_6",
    "T4_6x9",
    "T4_9",
    "T4_9x6",
    "TensorStorageType",
    "acoustic",
    "axial",
    "cofactor",
    "congruence",
    "dev_projector_mandel",
    "deviatoric_invariants",
    "dyad",
    "dyad_mandel",
    "engineering_to_mandel",
    "flat81_to_t4",
    "full_mandel_to_mandel",
    "full_mandel_to_t4",
    "full_to_mandel_map",
    "hat",
    "identity_mandel",
    "identity_t4",
    "inverse3_det",
    "jump_basis",
    "lode_angle",
    "low_rank_update_apply",
    "mandel_full_to_mandel",
    "mandel_full_to_t4",
    "mandel_to_engineering",
    "mandel_to_full_mandel",
    "mandel_to_full_map",
    "mandel_to_mandel_full",
    "mandel_to_matrix",
    "mandel_to_t4",
    "mandel_to_tensorial",
    "mandel_to_voigt",
    "mandel_to_voigt_gamma",
    "matrix_to_mandel",
    "pair_index",
    "principal_invariants",
    "sym_outer",
    "sym_part_to_mandel",
    "sym_projector_t4",
    "t4_get",
    "t4_minor_projection_to_mandel",
    "t4_to_flat81",
    "t4_to_full_mandel",
    "t4_to_mandel",
    "t4_to_mandel_full",
    "tensor4_apply",
    "tensor4_apply_left",
    "tensor4_compose",
    "tensor4_mode",
    "tensor4_mode2",
    "tensor4_transform",
    "tensor4_transform_add",
    "tensorial_to_mandel",
    "two_point_tangent_apply",
    "two_point_tangent_apply_isotropic",
    "voigt_average_bulk_modulus",
    "voigt_gamma_to_mandel",
    "voigt_to_mandel",
    "vol_projector_mandel",
]
