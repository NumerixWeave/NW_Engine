# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.

from taichi.lang.util import taichi_scope
from taichi.nw import tensors as t
from taichi.nw.tensors import _at as at
from taichi.nw.tensors import _make_matrix as matrix


@taichi_scope
@t._with_native_note
def sym_outer(a, n, *, native=False):
    """Return the symmetric part of a outer n as a 3x3 matrix."""
    name = "sym_outer"
    a, _, dt = t._operand(name, "a", a, ((3,),))
    n, _, other = t._operand(name, "n", n, ((3,),))
    t._common_dtype(name, dt, other)
    out = t._generated(name, name, dt, native, (a, n))
    if out is not None:
        return out
    return matrix([[(at(a, i)*at(n, j) + at(a, j)*at(n, i))*t._const(dt, 0.5)
                    for j in range(3)] for i in range(3)], dt)


@taichi_scope
def jump_basis(n):
    """Return the 6x3 map a -> Mandel(sym_outer(a, n)) without normalizing n."""
    name = "jump_basis"
    n, _, dt = t._operand(name, "n", n, ((3,),))
    rows = []
    for i, j in t.MANDEL_PAIRS:
        row = [t._const(dt, 0.0)] * 3
        if i == j:
            row[i] = at(n, i)
        else:
            scale = t._const(dt, 2 ** -0.5)
            row[i], row[j] = scale * at(n, j), scale * at(n, i)
        rows.append(row)
    return matrix(rows, dt)
