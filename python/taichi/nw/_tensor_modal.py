# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.

from taichi.lang.util import taichi_scope
from taichi.nw import tensors as t
from taichi.nw.tensors import _at as at
from taichi.nw.tensors import _make_matrix as matrix


# Numbers of columns that have a native body: up to the dimension of the 6x6 operator.
_NATIVE_COLUMNS = (1, 2, 3, 4, 5, 6)


@taichi_scope
@t._with_native_note
def low_rank_update_apply(C, x, g, V, w, *, native=False):
    """Apply g C + V diag(w) V^T to a six-vector x without forming the update.

    C is 6x6 and the k columns of static 6xk V carry signed weights w.
    A Python number g becomes a compile-time constant of C's element type.

    There is a native body for each k from 1 to 6. For a larger k
    ``native=True`` raises TaichiTypeError and ``"auto"`` is the inline form.
    """
    name = "low_rank_update_apply"
    C, _, dt = t._operand(name, "C", C, ((6, 6),))
    x, _, other = t._operand(name, "x", x, ((6,),))
    t._common_dtype(name, dt, other)
    g = t._scalar_operand(name, "g", g, dt)
    weights = t._Expr(w)
    shape = tuple(weights.get_shape()) if weights.is_tensor() else ()
    if len(shape) != 1 or shape[0] < 1:
        raise t._TaichiTypeError("ti.nw.tensors.low_rank_update_apply: w must be a nonempty vector")
    k = shape[0]
    w, _, wd = t._operand(name, "w", w, (shape,))
    V, _, vd = t._operand(name, "V", V, ((6, k),))
    t._common_dtype(name, dt, wd, vd)
    if k not in _NATIVE_COLUMNS and t._native.use_native(f"{name}_{k}", dt, native, "ti.nw.tensors." + name):
        raise t._TaichiTypeError(
            f"ti.nw.tensors.low_rank_update_apply: native=True supports 1 to {_NATIVE_COLUMNS[-1]} columns, got {k}"
        )
    out = t._generated(f"{name}_{k}", name, dt, native, (C, x, g, V, w))
    if out is not None:
        return out
    coeff = [t._local(at(w, b) * t._sum([at(V, j, b)*at(x, j) for j in range(6)]))
             for b in range(k)]
    return matrix([g * t._sum([at(C, i, j)*at(x, j) for j in range(6)])
                   + t._sum([at(V, i, b)*coeff[b] for b in range(k)]) for i in range(6)], dt)
