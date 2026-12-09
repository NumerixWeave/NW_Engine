# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.linalg updates and reductions: copy, fill, scale, axpby, norm_sq_into,
norm_into, max_abs_into, check_finite_into, and masks on every operation."""

import contextlib
import math

import numpy as np
import pytest

import taichi as ti
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField
from taichi.nw import linalg as la
from tests import test_utils

_ARCHS = [ti.cpu, ti.cuda]
_FLOAT_CASES = [(ti.f32, np.float32), (ti.f64, np.float64)]
_MODES = ("atomic", "kahan", "neumaier")
_LAYOUTS = ["scalar", "aos", "soa", "matrix", "offset", "blocked"]
# Index domain (shape, offset) of each layout of _make.
_DOMAINS = {
    "scalar": ((17, 5), None),
    "aos": ((40,), None),
    "soa": ((40,), None),
    "matrix": ((4, 6), None),
    "offset": ((6, 7), (-3, 10)),
    "blocked": ((32,), None),
}
_VIEW_KERNELS = ("_update_view_kernel", "_sum_view_kernel", "_sum_compensated_view_kernel", "_max_abs_view_kernel")
_TEMPLATE_KERNELS = ("_update_kernel", "_sum_kernel", "_sum_compensated_kernel", "_max_abs_kernel")


def _make(layout, dtype):
    if layout == "scalar":
        return ti.field(dtype, shape=(17, 5))
    if layout == "aos":
        return ti.Vector.field(3, dtype, shape=40)
    if layout == "soa":
        v = ti.Vector.field(3, dtype)
        for k in range(3):
            ti.root.dense(ti.i, 40).place(v.get_scalar_field(k))
        return v
    if layout == "matrix":
        return ti.Matrix.field(2, 3, dtype, shape=(4, 6))
    if layout == "offset":
        return ti.field(dtype, shape=(6, 7), offset=(-3, 10))
    f = ti.field(dtype)
    ti.root.dense(ti.i, 4).dense(ti.i, 8).place(f)
    return f


def _make_mask(layout, dtype):
    shape, offset = _DOMAINS[layout]
    return ti.field(dtype, shape=shape, offset=offset)


def _spread(active, shape):
    """The per-element boolean ``active`` broadcast over the element dimensions of an array of ``shape``."""
    extra = len(shape) - active.ndim
    return np.broadcast_to(active.reshape(active.shape + (1,) * extra), shape)


def _instances(names):
    return [len(getattr(la, name)._primal.compiled_kernels) for name in names]


@contextlib.contextmanager
def _template_route():
    la._field_views_enabled = False
    try:
        yield
    finally:
        la._field_views_enabled = True


def _gamma(j, np_dtype):
    u = np.finfo(np_dtype).eps / 2
    return j * u / (1 - j * u)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_copy_fill_scale_axpby_match_numpy(layout, dtype, np_dtype):
    rng = np.random.default_rng(51)
    x, y = _make(layout, dtype), _make(layout, dtype)
    alpha = ti.field(ti.f64, shape=())
    beta = ti.field(dtype, shape=())
    valid = ti.field(ti.i32, shape=())
    xv = rng.standard_normal(x.to_numpy().shape).astype(np_dtype)
    yv = rng.standard_normal(xv.shape).astype(np_dtype)
    x.from_numpy(xv)
    y.from_numpy(yv)
    eps = np.finfo(np_dtype).eps

    la.copy(y, x)
    np.testing.assert_array_equal(y.to_numpy(), xv)
    la.fill(y, 0.1)
    np.testing.assert_array_equal(y.to_numpy(), np.full(xv.shape, np_dtype(0.1)))
    # A device coefficient is read in f64 and rounded to the dtype once.
    alpha[None] = 1.0 / 3.0
    la.fill(y, alpha)
    np.testing.assert_array_equal(y.to_numpy(), np.full(xv.shape, np_dtype(1.0 / 3.0)))

    y.from_numpy(yv)
    la.scale(alpha, y)
    np.testing.assert_array_equal(y.to_numpy(), np_dtype(1.0 / 3.0) * yv)
    y.from_numpy(yv)
    la.scale(-2.5, y)
    np.testing.assert_array_equal(y.to_numpy(), np_dtype(-2.5) * yv)

    # Exact products: one rounding of the sum, with or without contraction.
    y.from_numpy(yv)
    la.axpby(0.5, x, -1.0, y)
    np.testing.assert_array_equal(y.to_numpy(), np_dtype(0.5) * xv + np_dtype(-1.0) * yv)

    y.from_numpy(yv)
    beta[None] = 0.75
    la.axpby(alpha, x, beta, y, scale_x=-1.0, scale_y=2.0)
    ca, cb = np.float64(np_dtype(-1.0 / 3.0)), np.float64(np_dtype(1.5))
    terms = np.abs(cb * yv.astype(np.float64)) + np.abs(ca * xv.astype(np.float64))
    error = np.abs(y.to_numpy().astype(np.float64) - (cb * yv.astype(np.float64) + ca * xv.astype(np.float64)))
    assert np.all(error <= 4 * eps * terms)

    # valid = 0 leaves y as it is; valid = 1 applies each update.
    y.from_numpy(yv)
    valid[None] = 0
    la.copy(y, x, valid=valid)
    la.fill(y, 3.0, valid=valid)
    la.scale(2.0, y, valid=valid)
    la.axpy(1.0, x, y, valid=valid)
    la.axpby(1.0, x, 2.0, y, valid=valid)
    np.testing.assert_array_equal(y.to_numpy(), yv)
    valid[None] = 1
    la.copy(y, x, valid=valid)
    np.testing.assert_array_equal(y.to_numpy(), xv)
    la.fill(y, 3.0, valid=valid)
    la.scale(2.0, y, valid=valid)
    la.axpby(1.0, x, 0.5, y, valid=valid)
    np.testing.assert_array_equal(y.to_numpy(), np_dtype(3.0) + xv)
    np.testing.assert_array_equal(x.to_numpy(), xv)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_norm_max_abs_and_check_finite_match_numpy(layout, dtype, np_dtype):
    rng = np.random.default_rng(52)
    x = _make(layout, dtype)
    out = ti.field(dtype, shape=())
    out64 = ti.field(ti.f64, shape=())
    flag = ti.field(ti.i32, shape=())
    xv = rng.standard_normal(x.to_numpy().shape).astype(np_dtype)
    x.from_numpy(xv)
    squares = xv.astype(np.float64) ** 2
    exact = math.fsum(squares.ravel())

    for target, target_np in ((out, np_dtype), (out64, np.float64)):
        # Products rounded in the dtype of the result, then at most n - 1
        # additions; every term is positive, so sum|p| is the sum.
        bound = _gamma(squares.size + 1, target_np) * exact
        for mode in _MODES:
            la.norm_sq_into(target, x, reduction_mode=mode)
            assert abs(target[None] - exact) <= bound, (mode, target_np)
            la.norm_into(target, x, reduction_mode=mode)
            root = math.sqrt(exact)
            assert abs(target[None] - root) <= root * (bound / exact + 4 * np.finfo(target_np).eps), mode

    largest = np.abs(xv).max()
    la.max_abs_into(out, x)
    assert out[None] == largest
    la.max_abs_into(out64, x)
    assert out64[None] == float(largest)
    la.check_finite_into(flag, x)
    assert flag[None] == 1

    for special in (np.inf, -np.inf, np.nan):
        values = xv.copy()
        values.reshape(-1)[7] = special
        x.from_numpy(values)
        flag[None] = 1
        la.check_finite_into(flag, x)
        assert flag[None] == 0, special
        for target in (out, out64):
            la.max_abs_into(target, x)
            if np.isnan(special):
                assert math.isnan(target[None])
            else:
                assert target[None] == math.inf


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("mode", ["kahan", "neumaier"])
@pytest.mark.parametrize("dtype, np_dtype, delta", [(ti.f32, np.float32, 2.0**-6), (ti.f64, np.float64, 2.0**-21)])
def test_compensated_norm_sq_is_exact_where_a_plain_sum_loses_digits(mode, dtype, np_dtype, delta):
    """Elements 1 + delta, whose squares s = 1 + 2 delta + delta^2 are exact.

    2**21 elements give 2048 partials of 1024 elements on every backend. Every
    partial sum j s (j <= 1024) and every running total of the fold
    (k * 1024 s, k <= 2048) is representable, so the compensated result is
    n s exactly. A plain running sum j s for j up to 2**21 is not.
    """
    n = 1 << 21
    x = ti.field(dtype, shape=n)
    out = ti.field(dtype, shape=())
    x.fill(1.0 + delta)
    square = (1.0 + delta) ** 2
    exact = n * square
    plain = float(np.cumsum(np.full(n, square, dtype=np_dtype), dtype=np_dtype)[-1])
    assert plain != exact
    la.norm_sq_into(out, x, reduction_mode=mode)
    assert float(out[None]) == exact
    la.norm_into(out, x, reduction_mode=mode)
    assert abs(float(out[None]) - math.sqrt(exact)) <= 4 * np.finfo(np_dtype).eps * math.sqrt(exact)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
@pytest.mark.parametrize("mask_dtype, mask_np", [(ti.i32, np.int32), (ti.i8, np.int8)])
def test_masks_skip_inactive_entries_including_nans(layout, dtype, np_dtype, mask_dtype, mask_np):
    rng = np.random.default_rng(53)
    x, y = _make(layout, dtype), _make(layout, dtype)
    mask = _make_mask(layout, mask_dtype)
    empty = _make_mask(layout, mask_dtype)
    out = ti.field(dtype, shape=())
    flag = ti.field(ti.i32, shape=())
    shape = _DOMAINS[layout][0]
    active = rng.random(shape) < 0.6
    active.reshape(-1)[:2] = (True, False)
    # Any nonzero entry marks an active element.
    mask.from_numpy(active.astype(mask_np) * 3)
    xv = rng.standard_normal(x.to_numpy().shape).astype(np_dtype)
    yv = rng.standard_normal(xv.shape).astype(np_dtype)
    on = _spread(active, xv.shape)
    x_in = np.where(on, xv, np.nan).astype(np_dtype)
    y_in = np.where(on, yv, np.nan).astype(np_dtype)
    x.from_numpy(x_in)

    def masked(update, expected):
        y.from_numpy(y_in)
        update()
        # Inactive entries keep their NaN; every product below is exact, so
        # active entries equal NumPy's.
        np.testing.assert_array_equal(y.to_numpy(), np.where(on, expected, y_in))

    with np.errstate(invalid="ignore"):
        masked(lambda: la.copy(y, x, mask=mask), x_in)
        masked(lambda: la.fill(y, 2.0, mask=mask), np.full(xv.shape, np_dtype(2.0)))
        masked(lambda: la.scale(0.5, y, mask=mask), np_dtype(0.5) * y_in)
        masked(lambda: la.axpy(2.0, x, y, mask=mask), y_in + np_dtype(2.0) * x_in)
        masked(lambda: la.axpby(0.5, x, 2.0, y, mask=mask), np_dtype(2.0) * y_in + np_dtype(0.5) * x_in)
    y.from_numpy(y_in)
    la.axpby(0.5, x, 2.0, y, mask=empty)
    la.fill(y, 1.0, mask=empty)
    np.testing.assert_array_equal(y.to_numpy(), y_in)

    products = (xv.astype(np.float64) * yv.astype(np.float64))[on]
    squares = xv.astype(np.float64)[on] ** 2
    for mode in _MODES:
        la.dot_into(out, x, y, reduction_mode=mode, mask=mask)
        assert abs(out[None] - products.sum()) <= _gamma(products.size + 1, np_dtype) * np.abs(products).sum()
        la.norm_sq_into(out, x, reduction_mode=mode, mask=mask)
        assert abs(out[None] - squares.sum()) <= _gamma(squares.size + 1, np_dtype) * squares.sum()
        la.norm_into(out, x, reduction_mode=mode, mask=mask)
        root = math.sqrt(squares.sum())
        bound = _gamma(squares.size + 1, np_dtype) / 2 + 4 * np.finfo(np_dtype).eps
        assert abs(out[None] - root) <= root * bound
        for reduce in (la.dot_into, la.norm_sq_into, la.norm_into):
            out[None] = 7.0
            if reduce is la.dot_into:
                reduce(out, x, y, reduction_mode=mode, mask=empty)
            else:
                reduce(out, x, reduction_mode=mode, mask=empty)
            assert out[None] == 0.0
    la.max_abs_into(out, x, mask=mask)
    assert out[None] == np.abs(xv[on]).max()
    la.check_finite_into(flag, x, mask=mask)
    assert flag[None] == 1
    la.max_abs_into(out, x, mask=empty)
    assert out[None] == 0.0
    la.check_finite_into(flag, x, mask=empty)
    assert flag[None] == 1
    # Without the mask the NaNs are read.
    la.check_finite_into(flag, x)
    assert flag[None] == 0
    la.max_abs_into(out, x)
    assert math.isnan(out[None])


_ROUTES = (contextlib.nullcontext, _template_route)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_masked_copy_and_norm_ignore_finite_inactive_values(dtype, np_dtype):
    """Finite values that differ between source and destination, so an
    unconditional write or an unmasked sum would show."""
    src = ti.field(dtype, shape=2)
    dst = ti.field(dtype, shape=2)
    x = ti.field(dtype, shape=2)
    mask = ti.field(ti.i32, shape=2)
    out = ti.field(dtype, shape=())
    src.fill(7.0)
    x.from_numpy(np.array([3.0, 4.0], dtype=np_dtype))
    mask.from_numpy(np.array([1, 0], dtype=np.int32))
    for route in _ROUTES:
        dst.fill(9.0)
        with route():
            la.copy(dst, src, mask=mask)
        np.testing.assert_array_equal(dst.to_numpy(), np.array([7.0, 9.0], dtype=np_dtype))
        for mode in _MODES:
            out[None] = 0.0
            with route():
                la.norm_into(out, x, reduction_mode=mode, mask=mask)
            assert out[None] == 3.0, (route, mode)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("dtype, np_dtype, e", [(ti.f32, np.float32, 63), (ti.f64, np.float64, 511)])
def test_overflow_and_infinite_terms_give_the_plain_sum(mode, dtype, np_dtype, e):
    """+inf, -inf or NaN as the plain sum gives, in every mode and on both routes.

    Cases: one square that overflows, one infinite element, two finite
    squares (1.125 * 2**(2e + 1) each) whose sum overflows, and products
    +inf and -inf, whose sum is NaN. With 64 elements every element has its
    own partial, so the compensated fold meets the infinity between partials.
    """
    n = 64
    x = ti.field(dtype, shape=n)
    y = ti.field(dtype, shape=n)
    out = ti.field(dtype, shape=())
    big = float(np_dtype(2.0) ** (2 * e))
    cases = []
    values = np.zeros(n)
    values[5] = big
    cases.append(values)
    values = np.linspace(-1.0, 1.0, n)
    values[5] = np.inf
    cases.append(values)
    values = np.zeros(n)
    values[[2, 40]] = 1.5 * 2.0**e
    cases.append(values)
    for route in _ROUTES:
        for values in cases:
            x.from_numpy(values.astype(np_dtype))
            y.from_numpy((-values).astype(np_dtype))
            with route():
                la.norm_sq_into(out, x, reduction_mode=mode)
                assert out[None] == math.inf, (route, mode, values)
                la.norm_into(out, x, reduction_mode=mode)
                assert out[None] == math.inf, (route, mode, values)
                la.dot_into(out, x, y, reduction_mode=mode)
                assert out[None] == -math.inf, (route, mode, values)
        values = np.zeros(n)
        values[[3, 9]] = np.inf
        x.from_numpy(values.astype(np_dtype))
        signs = np.ones(n)
        signs[9] = -1.0
        y.from_numpy(signs.astype(np_dtype))
        with route():
            la.dot_into(out, x, y, reduction_mode=mode)
        assert math.isnan(out[None]), (route, mode)


@test_utils.test(arch=_ARCHS)
def test_max_abs_of_f32_subnormals_is_exact():
    """Bit patterns 0x00000001 (2**-149), 0x007FFFFF (largest subnormal) and
    0x00800000 (2**-126), negated, into f32 and f64 results on both routes."""
    x = ti.field(ti.f32, shape=4)
    out32 = ti.field(ti.f32, shape=())
    out64 = ti.field(ti.f64, shape=())
    for bits in (0x00000001, 0x007FFFFF, 0x00800000):
        values = np.zeros(4, dtype=np.uint32)
        values[1] = bits | 0x80000000
        x.from_numpy(values.view(np.float32))
        # The value is built from its exponent, and the f32 result is compared
        # by its bits: a process with flush-to-zero enabled turns a subnormal
        # f32 into zero as soon as it is converted.
        expected = math.ldexp(bits, -149)
        for route in _ROUTES:
            out32[None] = 0.0
            out64[None] = 0.0
            with route():
                la.max_abs_into(out64, x)
                la.max_abs_into(out32, x)
            assert out64[None] == expected, (hex(bits), route)
            assert int(out32.to_numpy().reshape(1).view(np.uint32)[0]) == bits, (hex(bits), route)


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_u1_mask_uses_the_template_kernels():
    n = 24
    x = ti.field(ti.f64, shape=n)
    y_view = ti.field(ti.f64, shape=n)
    y_template = ti.field(ti.f64, shape=n)
    mask32 = ti.field(ti.i32, shape=n)
    mask1 = ti.field(ti.u1, shape=n)
    out = ti.field(ti.f64, shape=())
    flag = ti.field(ti.i32, shape=())
    active = np.arange(n) % 3 != 0
    xv = np.where(active, np.linspace(-2.0, 3.0, n), np.nan)
    x.from_numpy(xv)
    mask32.from_numpy(active.astype(np.int32))

    @ti.kernel
    def to_u1():
        for i in mask1:
            mask1[i] = mask32[i] != 0

    to_u1()
    la.describe(x)
    assert la._view(mask32, ()) is not None
    assert la._view(mask1, ()) is None
    views0, templates0 = _instances(_VIEW_KERNELS), _instances(_TEMPLATE_KERNELS)
    la.axpy(2.0, x, y_template, mask=mask1)
    la.max_abs_into(out, x, mask=mask1)
    assert out[None] == np.abs(xv[active]).max()
    la.check_finite_into(flag, x, mask=mask1)
    assert flag[None] == 1
    assert _instances(_VIEW_KERNELS) == views0
    assert _instances(_TEMPLATE_KERNELS) == [templates0[0] + 1, templates0[1], templates0[2], templates0[3] + 2]
    la.axpy(2.0, x, y_view, mask=mask32)
    assert _instances(_VIEW_KERNELS)[0] == views0[0] + 1
    np.testing.assert_array_equal(y_view.to_numpy(), y_template.to_numpy())
    np.testing.assert_array_equal(y_view.to_numpy(), np.where(active, 2.0 * xv, 0.0))


def _run_all(x, y, out, flag, alpha, mask):
    """Every operation of this file on x and y, with the results in call order."""
    results = []
    la.copy(y, x, mask=mask)
    la.fill(y, 0.5, mask=mask)
    la.scale(alpha, y, mask=mask)
    la.axpy(0.25, x, y, mask=mask)
    la.axpby(alpha, x, 0.5, y, mask=mask)
    results.append(y.to_numpy())
    for mode in _MODES:
        la.dot_into(out, x, y, reduction_mode=mode, mask=mask)
        results.append(out[None])
        la.norm_sq_into(out, x, reduction_mode=mode, mask=mask)
        results.append(out[None])
        la.norm_into(out, x, reduction_mode=mode, mask=mask)
        results.append(out[None])
    la.max_abs_into(out, x, mask=mask)
    results.append(out[None])
    la.check_finite_into(flag, x, mask=mask)
    results.append(flag[None])
    return results


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_view_route_compiles_one_kernel_per_element_type_and_equals_the_template_route(dtype, np_dtype):
    """Integer-valued operands and coefficients 2 and 1/2: every result is
    exact, so both routes give the same bits whatever the order of additions."""
    views0 = _instances(_VIEW_KERNELS)
    first = None
    for geometry in (dict(shape=17), dict(shape=(4, 5), offset=(-2, 3)), dict(shape=(3, 2, 2))):
        x = ti.field(dtype, **geometry)
        y = ti.field(dtype, **geometry)
        mask = ti.field(ti.i32, **geometry)
        out = ti.field(dtype, shape=())
        flag = ti.field(ti.i32, shape=())
        alpha = ti.field(ti.f64, shape=())
        alpha[None] = 2.0
        size = int(np.prod(x.shape))
        x.from_numpy(np.arange(1, size + 1, dtype=np_dtype).reshape(x.shape) - size // 2)
        mask.from_numpy((np.arange(size) % 2).astype(np.int32).reshape(x.shape))
        for m in (None, mask):
            templates_before = _instances(_TEMPLATE_KERNELS)
            views = _run_all(x, y, out, flag, alpha, m)
            assert _instances(_TEMPLATE_KERNELS) == templates_before
            with _template_route():
                templates = _run_all(x, y, out, flag, alpha, m)
            for a, b in zip(views, templates):
                np.testing.assert_array_equal(a, b)
        if first is None:
            first = _instances(_VIEW_KERNELS)
            assert all(after > before for after, before in zip(first, views0))
        # Other shapes, offsets and field objects add no view-kernel instance.
        assert _instances(_VIEW_KERNELS) == first


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_device_scalar_chain_has_no_host_reads():
    """Reductions -> coefficients with a guard -> masked updates, with no host read in between."""
    n = 64
    rng = np.random.default_rng(54)
    p, x, r, z = (ti.field(ti.f64, shape=n) for _ in range(4))
    mask = ti.field(ti.i32, shape=n)
    rr, nrm, big, alpha, beta, value = (ti.field(ti.f64, shape=()) for _ in range(6))
    finite, ok = ti.field(ti.i32, shape=()), ti.field(ti.i32, shape=())
    pv, xv, rv = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)
    active = np.arange(n) % 4 != 1
    p.from_numpy(pv)
    x.from_numpy(xv)
    r.from_numpy(rv)
    mask.from_numpy(active.astype(np.int32))

    @ti.kernel
    def coefficients():
        alpha[None] = 1.0 / rr[None]
        beta[None] = 0.5 * nrm[None]
        value[None] = big[None]
        ok[None] = finite[None]

    reads = []
    originals = {}
    for cls in (ScalarField, MatrixField):
        for name in ("__getitem__", "to_numpy"):
            original = getattr(cls, name)
            originals[(cls, name)] = original

            def counting(self, *args, _original=original, _name=name, **kwargs):
                reads.append(_name)
                return _original(self, *args, **kwargs)

            setattr(cls, name, counting)
    try:
        la.norm_sq_into(rr, r, mask=mask)
        la.norm_into(nrm, r, reduction_mode="neumaier")
        la.max_abs_into(big, r)
        la.check_finite_into(finite, r)
        coefficients()
        la.axpby(alpha, p, beta, x, mask=mask, valid=ok)
        la.scale(alpha, p, valid=ok)
        la.fill(z, value, mask=mask)
        la.copy(r, z, valid=ok)
    finally:
        for (cls, name), original in originals.items():
            setattr(cls, name, original)
    assert reads == []
    a = 1.0 / np.sum(rv[active] ** 2)
    b = 0.5 * math.sqrt(np.sum(rv**2))
    big_value = np.abs(rv).max()
    np.testing.assert_allclose(x.to_numpy(), np.where(active, b * xv + a * pv, xv), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(p.to_numpy(), a * pv, rtol=1e-14, atol=0)
    np.testing.assert_array_equal(z.to_numpy(), np.where(active, big_value, 0.0))
    np.testing.assert_array_equal(r.to_numpy(), z.to_numpy())
    assert ok[None] == 1


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_new_linalg_error_and_aliasing_cases():
    x = ti.field(ti.f64, shape=8)
    y = ti.field(ti.f64, shape=8)
    z = ti.field(ti.f64, shape=9)
    x32 = ti.field(ti.f32, shape=8)
    out = ti.field(ti.f64, shape=())
    out32 = ti.field(ti.f32, shape=())
    flag = ti.field(ti.i32, shape=())
    s = ti.field(ti.f64, shape=())
    t = ti.field(ti.f64, shape=())
    masks = {
        "shape and offset": [ti.field(ti.i32, shape=9), ti.field(ti.i32, shape=8, offset=(1,))],
        "i32, i8 or u1": [ti.field(ti.f64, shape=8), ti.field(ti.i64, shape=8)],
        "scalar field": [ti.Vector.field(2, ti.i32, shape=8)],
    }
    operations = [
        lambda m: la.copy(y, x, mask=m),
        lambda m: la.fill(y, 1.0, mask=m),
        lambda m: la.scale(2.0, y, mask=m),
        lambda m: la.axpy(1.0, x, y, mask=m),
        lambda m: la.axpby(1.0, x, 1.0, y, mask=m),
        lambda m: la.dot_into(out, x, y, mask=m),
        lambda m: la.norm_sq_into(out, x, mask=m),
        lambda m: la.norm_into(out, x, mask=m),
        lambda m: la.max_abs_into(out, x, mask=m),
        lambda m: la.check_finite_into(flag, x, mask=m),
    ]
    for message, bad_masks in masks.items():
        for bad in bad_masks:
            for operation in operations:
                with pytest.raises(la.FieldLayoutError, match=message):
                    operation(bad)

    with pytest.raises(la.FieldLayoutError, match="one domain"):
        la.copy(z, x)
    with pytest.raises(la.FieldLayoutError, match="one dtype"):
        la.copy(y, x32)
    with pytest.raises(la.FieldLayoutError, match="one domain"):
        la.axpby(1.0, x, 1.0, z)
    # Two vector fields with one component in common.
    a, b, c = (ti.field(ti.f64, shape=8) for _ in range(3))
    u = MatrixField([a.vars[0], b.vars[0]], 2, 1, 1)
    w = MatrixField([a.vars[0], c.vars[0]], 2, 1, 1)
    with pytest.raises(la.FieldLayoutError, match="partly share storage"):
        la.copy(w, u)
    with pytest.raises(la.FieldLayoutError, match="partly share storage"):
        la.axpby(1.0, u, 1.0, w)

    with pytest.raises(la.FieldLayoutError, match="value is stored in out"):
        la.fill(s, s)
    with pytest.raises(la.FieldLayoutError, match="alpha is stored in y"):
        la.scale(s, s)
    with pytest.raises(la.FieldLayoutError, match="beta is stored in y"):
        la.axpby(t, t, s, s)
    with pytest.raises(la.FieldLayoutError, match="0-D scalar field"):
        la.scale(x, y)
    for reduce in (la.norm_sq_into, la.norm_into, la.max_abs_into):
        with pytest.raises(la.FieldLayoutError, match="stored in x"):
            reduce(s, s)
        with pytest.raises(la.FieldLayoutError, match="narrower"):
            reduce(out32, x)
        with pytest.raises(la.FieldLayoutError, match="0-D scalar field"):
            reduce(y, x)
    with pytest.raises(la.FieldLayoutError, match="flag must be an i32 field"):
        la.check_finite_into(out, x)
    with pytest.raises(la.FieldLayoutError, match="0-D i32 field"):
        la.check_finite_into(ti.field(ti.i32, shape=8), x)
    for reduce in (la.norm_sq_into, la.norm_into):
        for bad in ("pairwise", "Kahan", None):
            with pytest.raises(ValueError, match="reduction_mode"):
                reduce(out, x, reduction_mode=bad)

    # The same storage as both operands is allowed.
    xv = np.linspace(-1.0, 1.0, 8)
    x.from_numpy(xv)
    la.copy(x, x)
    np.testing.assert_array_equal(x.to_numpy(), xv)
    la.axpby(1.0, x, 2.0, x)
    np.testing.assert_array_equal(x.to_numpy(), 3.0 * xv)
    la.max_abs_into(out32, x32)
    la.norm_sq_into(out, x32)


@test_utils.test(exclude=_ARCHS, default_fp=ti.f32)
@pytest.mark.parametrize("mode", ["kahan", "neumaier"])
def test_compensated_norms_raise_on_backends_without_native_steps(mode):
    n = 64
    x = ti.field(ti.f32, shape=n)
    out = ti.field(ti.f32, shape=())
    x.fill(0.5)
    compiled = la._sum_compensated_kernel._primal.compiled_kernels
    before = len(compiled)
    for reduce in (la.norm_sq_into, la.norm_into):
        with pytest.raises(ti.TaichiSyntaxError, match="native implementation only on x64, arm64, cuda"):
            reduce(out, x, reduction_mode=mode)
    assert len(compiled) == before
    la.norm_sq_into(out, x)
    assert out[None] == 16.0
