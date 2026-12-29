# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.

from taichi.lang.util import taichi_scope
from taichi.nw import tensors as t
from taichi.nw.tensors import _at as at
from taichi.nw.tensors import _make_matrix as matrix


@taichi_scope
@t._with_native_note
def congruence(A, Q, *, native=False):
    """Return Q A Q^T for 3x3 A and general 3x3 Q without determinant scaling.

    For 6x6 Mandel operators use tensor4_transform(A, Q, "mandel").
    """
    name = "congruence"
    expr = t._Expr(A)
    if expr.is_tensor() and tuple(expr.get_shape()) == (6, 6):
        raise t._TaichiTypeError('ti.nw.tensors.congruence: use tensor4_transform(A, Q, "mandel") for 6x6 A')
    A, _, dt = t._operand(name, "A", A, ((3, 3),))
    Q, _, other = t._operand(name, "Q", Q, ((3, 3),))
    t._common_dtype(name, dt, other)
    out = t._generated(name, name, dt, native, (A, Q))
    if out is not None:
        return out
    qt = matrix([[at(Q, j, i) for j in range(3)] for i in range(3)], dt)
    return t._matmul(t._local(t._matmul(Q, A, 3, dt)), t._local(qt), 3, dt)
