# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The functions a generated native body can call, in one formula, for the tests of the generator."""

from taichi.lang import ops
from taichi.lang.util import taichi_scope
from taichi.nw import tensors as t
from taichi.nw.tensors import _at as at
from taichi.nw.tensors import _make_matrix as matrix

_PUBLIC = "ti.nw._native_probe.math_functions"


@taichi_scope
def math_functions(a, b, c, native=False):
    """The functions of generated bodies on three 3-vectors: nine or more 3-vectors, as listed below.

    Entry by entry: ``sqrt(a a + b b)``, ``abs(a)``, ``max(a, b)``,
    ``min(a, b)``, ``log(a a + b b)``, ``sqrt(c)``, ``log(c)``, ``exp(a)``,
    ``sin(a)``, ``cos(a)``, ``acos(a b / (a a + b b))`` and ``pow(c, b)``, in
    this order; the
    vectors are of one f32 or f64 type. Those of ``c`` and of ``a`` alone take
    their argument as it is given, so a zero, a subnormal, a negative or a
    large number reaches the function; the argument of ``acos`` is in
    [-1/2, 1/2]. Not an operation of the library: it
    holds each function that the generator of native bodies has a writing
    rule for, so that the comparison of the two forms of every generated
    operation also compares the functions. ``native`` as in the operations
    with a generated body.
    """
    name = "native_math_probe"
    a, _, dt_a = t._operand(name, "a", a, (t._VECTOR3_SHAPE,))
    b, _, dt_b = t._operand(name, "b", b, (t._VECTOR3_SHAPE,))
    c, _, dt_c = t._operand(name, "c", c, (t._VECTOR3_SHAPE,))
    dt = t._common_dtype(name, t._common_dtype(name, dt_a, dt_b), dt_c)
    if t._native.use_native(name, dt, native, _PUBLIC):
        return tuple(t._native.insert(name, (a, b, c), _PUBLIC))
    squares = [t._local(at(a, i) * at(a, i) + at(b, i) * at(b, i)) for i in range(3)]
    return (
        matrix([ops.sqrt(squares[i]) for i in range(3)], dt),
        matrix([ops.abs(at(a, i)) for i in range(3)], dt),
        matrix([ops.max(at(a, i), at(b, i)) for i in range(3)], dt),
        matrix([ops.min(at(a, i), at(b, i)) for i in range(3)], dt),
        matrix([ops.log(squares[i]) for i in range(3)], dt),
        matrix([ops.sqrt(at(c, i)) for i in range(3)], dt),
        matrix([ops.log(at(c, i)) for i in range(3)], dt),
        matrix([ops.exp(at(a, i)) for i in range(3)], dt),
        matrix([ops.sin(at(a, i)) for i in range(3)], dt),
        matrix([ops.cos(at(a, i)) for i in range(3)], dt),
        matrix([ops.acos(at(a, i) * at(b, i) / squares[i]) for i in range(3)], dt),
        matrix([ops.pow(at(c, i), at(b, i)) for i in range(3)], dt),
    )
