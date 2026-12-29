# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Shared checks and formulas for local mechanics tensors.

The formulas are builders: straight-line code from the helpers of
``tensors``, from which the native bodies are generated. They perform the
operations of the matrix expressions of Taichi in the same order, so that a
formula returns the bits of the expression it is named after.
"""
import taichi as ti
from taichi.lang.exception import TaichiTypeError
from taichi.lang.util import taichi_scope
from taichi.nw import elements, tensors
from taichi.nw._status import STATUS_SINGULAR, STATUS_INVERTED

at = tensors._at
local = tensors._local
const = tensors._const
M3, M6, V3, SCALAR = (3, 3), (6, 6), (3,), ()


@taichi_scope
def validate(name, F, *args):
    dt = F.element_type()
    for x, shape in ((F, (3, 3)), *args):
        actual = x.get_shape() if x.is_tensor() else ()
        if dt not in (ti.f32, ti.f64) or x.element_type() != dt or actual != shape:
            raise TaichiTypeError(f"{name} requires matching f32/f64 operands and shape {shape}")


@taichi_scope
def nonfinite(x):
    return elements._nonfinite(x, elements._key(x.element_type()))


@taichi_scope
def inverse(F):
    """Return a zero inverse on failure. Only an exactly zero determinant is singular."""
    B, J, status = tensors.inverse3_det(F, require_positive=True)
    inverted = (status == STATUS_SINGULAR) & (J < const(J.element_type(), 0.0))
    code = tensors._Expr(STATUS_INVERTED, dtype=tensors._primitive_types.i32)
    return local(B), J, local(tensors._ops.select(inverted, code, status))


def operands(name, **given):
    """The operands ``what=(value, shape)`` as locals, in this order, and their common element type."""
    values, dtypes = [], []
    for what, (value, shape) in given.items():
        value, _, dtype = tensors._operand(name, what, value, (shape,))
        values.append(value)
        dtypes.append(dtype)
    return values, tensors._common_dtype(name, *dtypes)


def matrix3(entry, dt):
    """The 3x3 matrix of ``entry(i, j)`` as a local."""
    return local(tensors._make_matrix([[entry(i, j) for j in range(3)] for i in range(3)], dt))


def product(X, Y, dt):
    """``X @ Y`` for a matrix and a matrix or vector, as a local.

    Every sum starts from the value Taichi starts it from, the product of the
    two first entries times zero: it is NaN if one of them is not finite, and
    its sign decides that of a zero sum.
    """
    n, m = X.get_shape()
    if len(Y.get_shape()) == 1:
        start = local(at(X, 0, 0) * at(Y, 0) * 0)
        rows = [tensors._sum([start] + [at(X, i, k) * at(Y, k) for k in range(m)]) for i in range(n)]
    else:
        start = local(at(X, 0, 0) * at(Y, 0, 0) * 0)
        rows = [
            [tensors._sum([start] + [at(X, i, k) * at(Y, k, j) for k in range(m)]) for j in range(Y.get_shape()[1])]
            for i in range(n)
        ]
    return local(tensors._make_matrix(rows, dt))


def transposed(X, dt):
    n, m = X.get_shape()
    return local(tensors._make_matrix([[at(X, j, i) for j in range(n)] for i in range(m)], dt))


def determinant(X):
    """``X.determinant()`` of a 3x3 matrix, as a local."""
    return local(
        at(X, 0, 0) * (at(X, 1, 1) * at(X, 2, 2) - at(X, 2, 1) * at(X, 1, 2))
        - at(X, 1, 0) * (at(X, 0, 1) * at(X, 2, 2) - at(X, 2, 1) * at(X, 0, 2))
        + at(X, 2, 0) * (at(X, 0, 1) * at(X, 1, 2) - at(X, 1, 1) * at(X, 0, 2))
    )


def identity_minus(X, dt):
    """``I - X``. An entry off the diagonal is ``0 - X[i, j]``, which has no negative zero."""
    return matrix3(lambda i, j: const(dt, 1.0 if i == j else 0.0) - at(X, i, j), dt)


def identity_plus(X, dt):
    """``I + X``. An entry off the diagonal is that of ``X``: Taichi removes the addition of a literal zero."""
    return matrix3(lambda i, j: const(dt, 1.0) + at(X, i, j) if i == j else at(X, i, j), dt)


def symmetric_mandel(X, dt):
    """Mandel coordinates of the symmetric part of ``X``, as ``tensors.sym_part_to_mandel``."""
    s = const(dt, tensors._INV_SQRT2)
    return local(
        tensors._make_matrix(
            [at(X, p, q) if p == q else s * (at(X, p, q) + at(X, q, p)) for p, q in tensors.MANDEL_PAIRS], dt
        )
    )


def mandel_matrix(v, dt):
    """Symmetric 3x3 matrix of Mandel coordinates, as ``tensors.mandel_to_matrix``."""
    s = const(dt, tensors._INV_SQRT2)
    index = tensors._MANDEL_INDEX
    return matrix3(lambda i, j: at(v, i) if i == j else s * at(v, index[(i, j)]), dt)
