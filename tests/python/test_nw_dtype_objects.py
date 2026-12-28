# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""A data type read from a field is another Python object than ti.f64 and is accepted wherever ti.f64 is."""

import pickle

import numpy as np
import pytest

import taichi as ti
from taichi.types import primitive_types
from tests import test_utils

DTYPES = [ti.f32, ti.f64, ti.i32, ti.i64]


def _other_object(dtype):
    other = ti.field(dtype, shape=()).dtype
    assert other == dtype and other is not dtype
    return other


def test_canonical_type():
    for dtype in (t for t in primitive_types.all_types if t not in (float, int, bool)):
        copy = pickle.loads(pickle.dumps(dtype))
        assert copy is not dtype
        assert primitive_types.canonical_type(copy) is dtype
    for other in (float, int, bool, None, ti.math.vec3, "f32"):
        assert primitive_types.canonical_type(other) is other


@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_kernel_and_function_annotations(dtype):
    dt = _other_object(dtype)
    real = dtype in (ti.f32, ti.f64)

    @ti.func
    def twice(x: dt) -> dt:
        return 2 * x

    @ti.kernel
    def evaluate(x: dt) -> dt:
        y = twice(x)
        # A cast by calling the type needs a literal of the same kind.
        if ti.static(real):
            y += dt(1.0)
        else:
            y += dt(1)
        return y

    assert evaluate(3) == 7


@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_real_function_annotations(dtype):
    dt = _other_object(dtype)

    @ti.real_func
    def twice(x: dt) -> dt:
        return 2 * x

    @ti.kernel
    def evaluate(x: dt) -> dt:
        return twice(x)

    assert evaluate(3) == 6


@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_array_and_argpack_types(dtype):
    dt = _other_object(dtype)
    pack = ti.types.argpack(shift=dt)

    @ti.kernel
    def add(a: ti.types.ndarray(dtype=dt, ndim=1), p: pack):
        for i in a:
            a[i] += p.shift

    values = np.arange(4, dtype=ti.lang.util.to_numpy_type(dtype))
    owned = ti.ndarray(dt, shape=4)
    owned.from_numpy(values)
    p = pack(shift=2)
    for array in (values, owned):
        add(array, p)
    assert values.tolist() == owned.to_numpy().tolist() == [2, 3, 4, 5]
