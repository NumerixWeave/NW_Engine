# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Dense updates against exact component references."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import linalg as la
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check


def _exercise(dtype, arrays):
    fp = np.float32 if dtype == ti.f32 else np.float64
    make = ti.ndarray if arrays else ti.field
    x, y, z = [make(dtype, shape=4) for _ in range(3)]
    mask = make(ti.i32, shape=4)
    valid = ti.field(ti.i32, shape=())
    scale = ti.field(dtype, shape=())
    mask.from_numpy(np.array([1, 0, -1, 0], np.int32))
    for name in ("elementwise_max", "add_abs", "clamp_upper", "lincomb"):
        for case in cases(name):
            a, b, d = np.asarray(case["inputs"], dtype=fp)
            c = np.asarray(case["coeffs"], dtype=fp)
            y.from_numpy(b)
            z.from_numpy(d)
            args = (x, y)
            if name == "clamp_upper":
                args = (x, c[1])
            elif name == "lincomb":
                args = (x, c, (x, y, z))
            operands = [a, b] if name != "clamp_upper" else [a, c[1]]
            if name == "lincomb":
                operands.extend([d, c])
            for selected in (False, True):
                x.from_numpy(a)
                valid[None] = 0
                kwargs = dict(mask=mask if selected else None, valid=valid)
                if name == "lincomb":
                    kwargs["scale"] = float(case["scale"])
                getattr(la, name)(*args, **kwargs)
                np.testing.assert_array_equal(x.to_numpy(), a)
                valid[None] = 1
                getattr(la, name)(*args, **kwargs)
                expected = list(case["expected"])
                if selected:
                    expected[1::2] = a[1::2]
                check(dtype, x.to_numpy(), expected, operands)

    x.from_numpy(np.array([np.inf, -np.inf, np.nan, 3], dtype=fp))
    la.clamp_upper(x, 2)
    np.testing.assert_array_equal(x.to_numpy(), [np.inf, -np.inf, np.nan, 2])
    # A tolerance relative to the result catches scaling before cancellation.
    base = np.array([1, 1.1, 1.2, 1.3], dtype=fp)
    near = base + fp(0.0001)
    x.from_numpy(near)
    y.from_numpy(base)
    for factor in (4000000, 3000000):
        la.lincomb(z, (1, -1), (x, y), scale=factor)
        ref = (near - base) * fp(factor)
        check(dtype, z.to_numpy(), ref, [ref])
    bits = np.uint32 if dtype == ti.f32 else np.uint64
    largest = 0x7f7fffff if dtype == ti.f32 else 0x7fefffffffffffff
    values = np.array([largest, 1, 0, largest], dtype=bits).view(fp)
    values[2] = 2
    x.from_numpy(values)
    la.clamp_upper(x, 2)
    result = x.to_numpy()
    np.testing.assert_array_equal(result[[0, 2, 3]], 2)
    # CUDA may flush the f32 subnormal, depending on the instruction the device has for min.
    kept = [values[1]]
    if dtype == ti.f32 and ti.lang.impl.current_cfg().arch == ti.cuda:
        kept.append(0)
    assert result[1] in kept
    y.from_numpy(b)
    for dt in (0.125, 0.3):
        scale[None] = dt
        x.from_numpy(a)
        z.from_numpy(d)
        la.lincomb(z, (1, scale, dt**2 / 2), (x, y, z))
        check(dtype, z.to_numpy(), a + dt*b + (dt**2 / 2)*d, [a, b, d, 1])
        la.lincomb(z, (x,), (y,))
        check(dtype, z.to_numpy(), a*b, [a, b])


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("arrays", [False, True])
def test_dense_updates(dtype, arrays):
    _exercise(dtype, arrays)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("arrays", [False, True])
def test_dense_updates_fast(dtype, arrays):
    _exercise(dtype, arrays)


def _components(arrays, shape, dtype):
    fp = np.float32 if dtype == ti.f32 else np.float64
    kind = ti.Vector if len(shape) == 1 else ti.Matrix
    make = kind.ndarray if arrays else kind.field
    scalar = ti.ndarray if arrays else ti.field
    x, y = [make(*shape, dtype, shape=2) for _ in range(2)]
    mass = scalar(dtype, shape=2)
    mask = scalar(ti.i8, shape=2)
    valid = ti.field(ti.i32, shape=())
    alpha = ti.field(dtype, shape=())
    a = np.arange(2*np.prod(shape), dtype=fp).reshape((2,) + shape) - 3
    mass.from_numpy(np.array([3, 4], dtype=fp))
    mask.from_numpy(np.array([1, 0], dtype=np.int8))
    x.from_numpy(a)
    y.from_numpy(-a)
    la.elementwise_max(x, y)
    la.clamp_upper(x, 2)
    la.add_abs(x, y)
    la.lincomb(x, (2, -1), (y, x))
    ref = -2*a - (np.minimum(abs(a), 2) + abs(a))
    check(dtype, x.to_numpy(), ref, [a])
    valid[None] = 1
    la.lincomb(x, (mass, 1), (x, y), mask=mask, valid=valid)
    ref[0] = 3*ref[0] - a[0]
    check(dtype, x.to_numpy(), ref, [ref])
    for value in (2, 0):
        alpha[None] = value
        la.lincomb(x, (1, (alpha, mass)), (x, y), mask=mask, valid=valid)
        ref[0] -= value*3*a[0]
        check(dtype, x.to_numpy(), ref, [ref])


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("arrays", [False, True])
@pytest.mark.parametrize("shape", [(3,), (2, 2)])
def test_components(arrays, shape, dtype):
    _components(arrays, shape, dtype)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("arrays", [False, True])
@pytest.mark.parametrize("shape", [(3,), (2, 2)])
def test_components_fast(arrays, shape, dtype):
    _components(arrays, shape, dtype)


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("make", [ti.field, ti.ndarray])
def test_invalid_updates(make):
    x = make(ti.f32, shape=4)
    y = make(ti.f64, shape=4)
    z = make(ti.f32, shape=3)
    for call in (lambda: la.elementwise_max(x, z), lambda: la.add_abs(x, y),
                 lambda: la.clamp_upper(x, z), lambda: la.lincomb(x, [1], [z]),
                 lambda: la.add_abs(x, x, mask=x), lambda: la.clamp_upper(x, 1, valid=x)):
        with pytest.raises(la.FieldLayoutError):
            call()
    for coeffs in ([], [1]):
        with pytest.raises(ValueError):
            la.lincomb(x, coeffs, [])

    other = ti.ndarray if make is ti.field else ti.field
    mixed = other(ti.f32, shape=4)
    integer = make(ti.i32, shape=4)
    vec = (ti.Vector.field if make is ti.field else ti.Vector.ndarray)
    bad_mask = vec(2, ti.i32, shape=4)
    vector = vec(2, ti.f32, shape=4)
    scalar_vector = ti.Vector.field(2, ti.f32, shape=())
    for d in (x, y, z, mixed, vector, 3):
        with pytest.raises(la.FieldLayoutError):
            la.lincomb(x, ((2, d),), (x,))
    for m in (bad_mask, other(ti.i32, shape=4), make(ti.i32, shape=3)):
        with pytest.raises(la.FieldLayoutError):
            la.add_abs(x, x, mask=m)
    for src in (mixed, vector):
        with pytest.raises(la.FieldLayoutError):
            la.elementwise_max(x, src)
    with pytest.raises(la.FieldLayoutError):
        la.add_abs(integer, integer)
    for c in (scalar_vector, (ti.ndarray(ti.f32, shape=4), z)):
        with pytest.raises(la.FieldLayoutError):
            la.lincomb(x, (c,), (x,))
    for c in ((), (1,), (1, x, x)):
        with pytest.raises(ValueError):
            la.lincomb(x, (c,), (x,))


@test_utils.test(arch=ti.cpu)
def test_field_updates():
    x = ti.field(ti.f32, shape=4)
    shifted = ti.field(ti.f32, shape=4, offset=(1,))
    mask = ti.field(ti.u1, shape=4)
    c = ti.field(ti.f32, shape=())
    with pytest.raises(la.FieldLayoutError):
        la.lincomb(c, (c,), (c,))
    with pytest.raises(la.FieldLayoutError):
        la.lincomb(x, (shifted,), (x,))

    @ti.kernel
    def init():
        for i in x:
            x[i] = 1
            mask[i] = i % 2

    init()
    la.lincomb(x, (0,), (x,), mask=mask)
    np.testing.assert_array_equal(x.to_numpy(), [1, 0, 1, 0])


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_shared_update_launch(monkeypatch):
    x, y, z, w = [ti.field(ti.f64, shape=4) for _ in range(4)]
    x.fill(2)
    y.fill(3)
    z.fill(4)
    w.fill(5)
    la.elementwise_max(y, w)
    la.add_abs(y, w)
    la.clamp_upper(y, 3)
    for name, src in (("elementwise_max", w), ("add_abs", w), ("clamp_upper", None)):
        kept = la._kept_launch(name, None, (y, src, None, None, None))
        assert kept is not None
        assert kept.args[1] is not None
        assert kept.args[4:6] == (None, None)
        if src is not None:
            assert kept.args[0] is None
            assert isinstance(kept.args[2], la._FieldView)
    launches = []
    for dst, src in ((x, y), (z, w)):
        la.lincomb(dst, (1, 2), (dst, src))
        fields = (dst, dst, src, None, None, None, None)
        launch = la._kept_launch("lincomb", (-1, -1), fields)
        assert launch is not None
        assert launch.args[:3] == (1.0, 2.0, 1.0)
        assert all(isinstance(arg, la._FieldView) for arg in launch.args[3:6])
        launches.append(launch)
    assert launches[0].kernel is launches[1].kernel
    assert launches[0].key == launches[1].key

    def unexpected(*args):
        pytest.fail("repeated launch rebuilt its views")

    with monkeypatch.context() as patch:
        patch.setattr(la, "_optional_views", unexpected)
        la.lincomb(x, (1, -1), (x, y), scale=3)
        la.elementwise_max(y, w)
        np.testing.assert_array_equal(y.to_numpy(), np.full(4, 5))
        la.add_abs(y, w)
        np.testing.assert_array_equal(y.to_numpy(), np.full(4, 10))
        la.clamp_upper(y, 7)
    np.testing.assert_array_equal(y.to_numpy(), np.full(4, 7))
    np.testing.assert_array_equal(x.to_numpy(), np.full(4, 15))
    monkeypatch.setattr(la, "_field_views_enabled", False)
    la.lincomb(z, (1, -1), (z, w), scale=3)
    np.testing.assert_array_equal(z.to_numpy(), np.full(4, 27))


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64)
def test_repeated_ndarray_updates_keep_their_instance(monkeypatch):
    from taichi.lang import kernel_impl

    out, x, y, other = (ti.ndarray(ti.f64, shape=4) for _ in range(4))
    mask = ti.ndarray(ti.i32, shape=4)
    valid = ti.field(ti.i32, shape=())
    for array, value in ((x, 1.0), (y, 2.0), (other, 10.0), (mask, 1)):
        array.from_numpy(np.full(4, value, np.int32 if array is mask else np.float64))
    valid[None] = 1
    lookup = kernel_impl.TaichiCallableTemplateMapper.lookup
    made = []

    def record(self, args):
        made.append(len(args))
        return lookup(self, args)

    monkeypatch.setattr(kernel_impl.TaichiCallableTemplateMapper, "lookup", record)
    for kwargs in ({}, {"mask": mask}, {"mask": mask, "valid": valid}):
        for c, expected in ((2.0, 5.0), (3.0, 7.0)):
            made.clear()
            la.lincomb(out, (1, c), (x, y), **kwargs)
            assert bool(made) == (c == 2.0)
            np.testing.assert_array_equal(out.to_numpy(), [expected] * 4)
    # Another operand of the same shape is another launch.
    la.lincomb(out, (1, 2.0), (x, other))
    np.testing.assert_array_equal(out.to_numpy(), [21.0] * 4)
    for upper in (6.0, 4.0):
        la.clamp_upper(out, upper)
        np.testing.assert_array_equal(out.to_numpy(), [upper] * 4)
    for _ in range(2):
        la.elementwise_max(out, other)
        np.testing.assert_array_equal(out.to_numpy(), [10.0] * 4)
    launches = out._nw_update_launches
    count = len(launches)
    with pytest.raises(la.FieldLayoutError):
        la.lincomb(out, (1, 2.0), (x, ti.ndarray(ti.f64, shape=5)))
    assert len(launches) == count


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64)
def test_a_kept_ndarray_launch_does_not_keep_its_operands():
    import gc
    import weakref

    out, x = (ti.ndarray(ti.f64, shape=4) for _ in range(2))
    for _ in range(2):
        la.add_abs(out, x)
    gc.collect()
    alive = weakref.ref(x)
    del x
    gc.collect()
    assert alive() is None
