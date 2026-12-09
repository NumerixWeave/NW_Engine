# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Local value protocol of the Python frontend.

A Python object that defines `_ti_expr_init()` and `_assign(other)` behaves
as a local value inside kernels and ti.funcs: assignment to a new local makes
a copy, reassignment copies member by member, and a ti.func receives a copy
and may return the value. Scalars, vectors, matrices and structs keep their
own copy rules.
"""

import numpy as np

import taichi as ti
from taichi.lang import impl
from tests import test_utils


class _Pair:
    """Test-only local value: an integer scalar and a 3-vector of f32."""

    def __init__(self, a, v):
        self.a = a
        self.v = v

    def _ti_expr_init(self):
        return _Pair(impl.expr_init(self.a), impl.expr_init(self.v))

    def _assign(self, other):
        self.a._assign(other.a)
        self.v._assign(other.v)
        return self


@test_utils.test()
def test_local_value_assign_and_reassign():
    a = ti.field(ti.i32, shape=4)
    v = ti.Vector.field(3, ti.f32, shape=4)

    @ti.kernel
    def run():
        p = _Pair(1, ti.Vector([1.0, 2.0, 3.0]))
        q = p
        q.a = 2
        q.v[0] = 20.0
        a[3] = p.a
        v[3] = p.v
        r = _Pair(3, ti.Vector([4.0, 5.0, 6.0]))
        p = r
        r.a = 30
        r.v[2] = 60.0
        a[0] = p.a
        v[0] = p.v
        a[1] = q.a
        v[1] = q.v
        a[2] = r.a
        v[2] = r.v

    run()
    np.testing.assert_array_equal(a.to_numpy(), [3, 2, 30, 1])
    np.testing.assert_array_equal(
        v.to_numpy(),
        [[4.0, 5.0, 6.0], [20.0, 2.0, 3.0], [4.0, 5.0, 60.0], [1.0, 2.0, 3.0]],
    )


@test_utils.test()
def test_local_value_ti_func_pass_and_return():
    a = ti.field(ti.i32, shape=3)
    v = ti.Vector.field(3, ti.f32, shape=3)

    @ti.func
    def bumped(p):
        p.a = p.a + 100
        p.v[0] = p.v[0] + 100.0
        return p

    @ti.func
    def make(k):
        return _Pair(k, ti.Vector([k * 1.0, 0.0, -1.0]))

    @ti.kernel
    def run():
        p = _Pair(1, ti.Vector([1.0, 2.0, 3.0]))
        q = bumped(p)
        m = make(7)
        a[0] = p.a
        v[0] = p.v
        a[1] = q.a
        v[1] = q.v
        a[2] = m.a
        v[2] = m.v

    run()
    np.testing.assert_array_equal(a.to_numpy(), [1, 101, 7])
    np.testing.assert_array_equal(
        v.to_numpy(),
        [[1.0, 2.0, 3.0], [101.0, 2.0, 3.0], [7.0, 0.0, -1.0]],
    )


@test_utils.test()
def test_scalar_matrix_and_struct_locals_still_copy():
    S = ti.types.struct(a=ti.i32, v=ti.types.vector(3, ti.f32))
    M = ti.Matrix([[1, 2], [3, 4]])
    ia = ti.field(ti.i32, shape=6)
    vv = ti.Vector.field(3, ti.f32, shape=3)
    mm = ti.Matrix.field(2, 2, ti.i32, shape=2)

    @ti.func
    def scalar_bumped(x):
        x = x + 10
        return x

    @ti.kernel
    def run():
        b = 1
        c = b
        c = 5
        ia[0] = b
        ia[1] = c
        ia[2] = scalar_bumped(b)
        ia[3] = b

        m = M
        m[0, 0] = 10
        mm[0] = m
        mm[1] = M

        w0 = ti.Vector([1.0, 2.0, 3.0])
        w1 = w0
        w1[1] = 9.0
        vv[2] = w0

        s = S(a=1, v=ti.Vector([1.0, 2.0, 3.0]))
        t = s
        t.a = 2
        t.v[0] = 20.0
        ia[4] = s.a
        ia[5] = t.a
        vv[0] = s.v
        vv[1] = t.v

    run()
    np.testing.assert_array_equal(ia.to_numpy(), [1, 5, 11, 1, 1, 2])
    np.testing.assert_array_equal(mm.to_numpy(), [[[10, 2], [3, 4]], [[1, 2], [3, 4]]])
    np.testing.assert_array_equal(
        vv.to_numpy(),
        [[1.0, 2.0, 3.0], [20.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
    )
