# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.linalg multi_dot_into and the fused operations update_x_r_and_norm_sq_into
and mul_and_dot_into: parity with NumPy and with the unfused operations, masks,
the guard, compiled-kernel counts, device-only chains and operand checks."""

import contextlib
import math

import numpy as np
import pytest

import taichi as ti
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField
from taichi.nw import linalg as la
from tests import test_utils
from tests.python import test_nw_linalg_ops as ops

_ARCHS = [ti.cpu, ti.cuda]
_FLOAT_CASES = [(ti.f32, np.float32), (ti.f64, np.float64)]
_MODES = ("atomic", "kahan", "neumaier")
_ROUTES = (contextlib.nullcontext, ops._template_route)
_MULTI_VIEW = ("_multi_sum_view_kernel", "_multi_sum_compensated_view_kernel")
_FUSED_VIEW = ("_fused_view_kernel", "_fused_compensated_view_kernel")
_TEMPLATE = ("_multi_sum_kernel", "_multi_sum_compensated_kernel", "_fused_kernel", "_fused_compensated_kernel")


def _same_bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _sum_bound(terms, np_dtype):
    """Error bound of a sum of these terms, each rounded once, in any order."""
    terms = np.asarray(terms, dtype=np.float64)
    return ops._gamma(terms.size + 1, np_dtype) * float(np.abs(terms).sum())


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("layout", ["scalar", "aos", "soa", "blocked"])
@pytest.mark.parametrize("m", [1, 4, 8])
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_multi_dot_into_matches_numpy_and_dot_into(layout, m, dtype, np_dtype):
    rng = np.random.default_rng(61)
    x = ops._make(layout, dtype)
    ys = [ops._make(layout, dtype) for _ in range(m)]
    outs = ti.field(dtype, shape=m + 2)
    out = ti.field(dtype, shape=())
    shape = x.to_numpy().shape

    # Integer values: every sum is exact, so it does not depend on the order
    # of the additions and both operations give the NumPy value exactly.
    xv = rng.integers(-8, 9, shape).astype(np_dtype)
    yvs = [rng.integers(-8, 9, shape).astype(np_dtype) for _ in range(m)]
    x.from_numpy(xv)
    for y, yv in zip(ys, yvs):
        y.from_numpy(yv)
    for mode in _MODES:
        outs.fill(-1.0)
        la.multi_dot_into(outs, x, ys, reduction_mode=mode)
        got = outs.to_numpy()
        for k in range(m):
            la.dot_into(out, x, ys[k], reduction_mode=mode)
            expected = float((xv.astype(np.float64) * yvs[k]).sum())
            assert got[k] == out[None] == expected, (mode, k)
        # Elements past len(ys) are not written.
        np.testing.assert_array_equal(got[m:], [-1.0, -1.0])

    # Rounded sums: each result within the bound of its sum.
    xv = rng.standard_normal(shape).astype(np_dtype)
    yvs = [rng.standard_normal(shape).astype(np_dtype) for _ in range(m)]
    x.from_numpy(xv)
    for y, yv in zip(ys, yvs):
        y.from_numpy(yv)
    for mode in _MODES:
        la.multi_dot_into(outs, x, ys, reduction_mode=mode)
        got = outs.to_numpy()
        for k in range(m):
            products = (xv.astype(np.float64) * yvs[k].astype(np.float64)).ravel()
            assert abs(got[k] - math.fsum(products)) <= _sum_bound(products, np_dtype), (mode, k)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype, big", [(ti.f32, np.float32, 2.0**28), (ti.f64, np.float64, 2.0**60)])
def test_multi_dot_into_compensation_equals_dot_into_on_cancelling_partials(dtype, np_dtype, big):
    """Partials 1, B, 1, -B, ... as in test_nw_linalg.py, scaled by k + 1 for ys[k].

    Every partial holds one product, so the partials are exact and both
    compensated folds are fixed: multi_dot_into gives dot_into's bits for
    every k, and Neumaier is closer to the exact sum than Kahan.
    """
    n = 1 << 16
    num_partials, chunk, _ = la._partition(n)
    partials = np.resize(np.array([1.0, big, 1.0, -big]), num_partials)
    values = np.zeros(n)
    values[np.arange(num_partials) * chunk] = partials
    x = ti.field(dtype, shape=n)
    x.fill(1.0)
    ys = [ti.field(dtype, shape=n) for _ in range(8)]
    for k, y in enumerate(ys):
        y.from_numpy(((k + 1) * values).astype(np_dtype))
    outs = ti.field(dtype, shape=8)
    out = ti.field(dtype, shape=())
    results = {}
    for mode in ("kahan", "neumaier"):
        la.multi_dot_into(outs, x, ys, reduction_mode=mode)
        results[mode] = outs.to_numpy().astype(np.float64)
        for k in range(8):
            la.dot_into(out, x, ys[k], reduction_mode=mode)
            assert results[mode][k] == out[None], (mode, k)
    for k in range(8):
        exact = (k + 1) * math.fsum(partials)
        assert abs(results["neumaier"][k] - exact) < abs(results["kahan"][k] - exact), k


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_multi_dot_into_beyond_one_pass(dtype, np_dtype):
    """11 fields: one pass of 8 and one of 3, into an outs with an offset."""
    rng = np.random.default_rng(62)
    n = 50
    x = ti.field(dtype, shape=n)
    ys = [ti.field(dtype, shape=n) for _ in range(11)]
    outs = ti.field(ti.f64, shape=12, offset=(-5,))
    xv = rng.integers(-8, 9, n).astype(np_dtype)
    x.from_numpy(xv)
    yvs = []
    for y in ys:
        yvs.append(rng.integers(-8, 9, n).astype(np_dtype))
        y.from_numpy(yvs[-1])
    for mode in _MODES:
        for route in _ROUTES:
            outs.fill(-1.0)
            with route():
                la.multi_dot_into(outs, x, ys, reduction_mode=mode)
            expected = [float((xv.astype(np.float64) * yv).sum()) for yv in yvs] + [-1.0]
            np.testing.assert_array_equal(outs.to_numpy(), expected)

    # 4097 * 4097 = 16785409 needs 25 significant bits: exact only when an
    # f32 product is formed after widening to the f64 outs, in both passes.
    big = np.zeros(n, dtype=np_dtype)
    big[3] = 4097.0
    x.from_numpy(big)
    for y in ys:
        y.from_numpy(big)
    for mode in _MODES:
        for route in _ROUTES:
            outs.fill(-1.0)
            with route():
                la.multi_dot_into(outs, x, ys, reduction_mode=mode)
            np.testing.assert_array_equal(outs.to_numpy(), [16785409.0] * 11 + [-1.0])


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("layout", ops._LAYOUTS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_fused_update_x_r_and_norm_sq_matches_unfused_and_numpy(layout, dtype, np_dtype):
    rng = np.random.default_rng(63)
    x, r, p, Ap, x2, r2 = (ops._make(layout, dtype) for _ in range(6))
    shape = x.to_numpy().shape
    xv, rv, pv, apv = (rng.standard_normal(shape).astype(np_dtype) for _ in range(4))
    p.from_numpy(pv)
    Ap.from_numpy(apv)
    alpha = ti.field(ti.f64, shape=())
    alpha[None] = 0.3
    valid = ti.field(ti.i32, shape=())
    r2_out = ti.field(dtype, shape=())
    r2_ref = ti.field(dtype, shape=())
    for mode in _MODES:
        for a in (alpha, -0.7):
            for field, value in ((x, xv), (r, rv), (x2, xv), (r2, rv)):
                field.from_numpy(value)
            valid[None] = 0
            r2_out[None] = 7.0
            la.update_x_r_and_norm_sq_into(r2_out, x, r, a, p, Ap, reduction_mode=mode, valid=valid)
            assert _same_bits(x.to_numpy(), xv) and _same_bits(r.to_numpy(), rv)
            assert r2_out[None] == 7.0
            valid[None] = 1
            la.update_x_r_and_norm_sq_into(r2_out, x, r, a, p, Ap, reduction_mode=mode, valid=valid)
            la.axpy(a, p, x2, valid=valid)
            la.axpy(a, Ap, r2, scale=-1.0, valid=valid)
            la.norm_sq_into(r2_ref, r2, reduction_mode=mode)
            # The updates run the same expressions per element: the same bits.
            assert _same_bits(x.to_numpy(), x2.to_numpy()), mode
            assert _same_bits(r.to_numpy(), r2.to_numpy()), mode
            squares = r.to_numpy().astype(np.float64).ravel() ** 2
            exact = math.fsum(squares)
            bound = _sum_bound(squares, np_dtype)
            assert abs(r2_out[None] - exact) <= bound, mode
            assert abs(r2_out[None] - r2_ref[None]) <= 2 * bound, mode
            coefficient = np.float64(np_dtype(0.3 if a is alpha else -0.7))
            eps = np.finfo(np_dtype).eps
            terms = np.abs(xv.astype(np.float64)) + np.abs(coefficient * pv)
            assert np.all(np.abs(x.to_numpy() - (xv + coefficient * pv)) <= 4 * eps * terms)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("layout", ops._LAYOUTS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_fused_mul_and_dot_matches_numpy(layout, dtype, np_dtype):
    rng = np.random.default_rng(64)
    z, diag, r = (ops._make(layout, dtype) for _ in range(3))
    shape = z.to_numpy().shape
    dv = rng.uniform(0.5, 2.0, shape).astype(np_dtype)
    rv = rng.standard_normal(shape).astype(np_dtype)
    diag.from_numpy(dv)
    r.from_numpy(rv)
    out = ti.field(dtype, shape=())
    ref = ti.field(dtype, shape=())
    valid = ti.field(ti.i32, shape=())
    zv = dv * rv
    for mode in _MODES:
        z.fill(0.0)
        out[None] = 7.0
        la.mul_and_dot_into(out, z, diag, r, reduction_mode=mode, valid=valid)
        assert np.all(z.to_numpy() == 0.0) and out[None] == 7.0
        valid[None] = 1
        la.mul_and_dot_into(out, z, diag, r, reduction_mode=mode, valid=valid)
        valid[None] = 0
        assert _same_bits(z.to_numpy(), zv), mode
        la.dot_into(ref, r, z, reduction_mode=mode)
        products = (rv.astype(np.float64) * zv.astype(np.float64)).ravel()
        bound = _sum_bound(products, np_dtype)
        assert abs(out[None] - math.fsum(products)) <= bound, mode
        assert abs(out[None] - ref[None]) <= 2 * bound, mode


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_masks_on_fused_operations_and_multi_dot(dtype, np_dtype):
    """Inactive entries stay as they are and reach no result, on both routes.

    Inactive x and z hold 7 and inactive r and diag 2, finite values that an
    unconditional store would change (z to 4, x and r to NaN through p and
    Ap, which hold NaN there) and that a sum ignoring the mask would count.
    """
    n = 40
    active = np.arange(n) % 3 != 0
    rng = np.random.default_rng(65)
    mask = ti.field(ti.i32, shape=n)
    mask.from_numpy(active.astype(np.int32))
    x, r, p, Ap, z, diag = (ti.field(dtype, shape=n) for _ in range(6))
    rr = ti.field(dtype, shape=())
    rz = ti.field(dtype, shape=())
    outs = ti.field(dtype, shape=2)
    values = {name: rng.integers(-8, 9, n).astype(np_dtype) for name in ("x", "r", "p", "Ap", "z", "diag")}
    inactive = dict(x=7.0, r=2.0, p=np.nan, Ap=np.nan, z=7.0, diag=2.0)
    inputs = {name: np.where(active, value, inactive[name]).astype(np_dtype) for name, value in values.items()}
    fields = dict(x=x, r=r, p=p, Ap=Ap, z=z, diag=diag)
    for mode in _MODES:
        for route in _ROUTES:
            for name, field in fields.items():
                field.from_numpy(inputs[name])
            with route():
                la.update_x_r_and_norm_sq_into(rr, x, r, 0.5, p, Ap, reduction_mode=mode, mask=mask)
                la.mul_and_dot_into(rz, z, diag, r, reduction_mode=mode, mask=mask)
                la.multi_dot_into(outs, x, (r, p), reduction_mode=mode, mask=mask)
            # Integer values and alpha 1/2: every result below is exact.
            xn = values["x"] + np_dtype(0.5) * values["p"]
            rn = values["r"] - np_dtype(0.5) * values["Ap"]
            zn = values["diag"] * rn
            np.testing.assert_array_equal(x.to_numpy(), np.where(active, xn, 7.0))
            np.testing.assert_array_equal(r.to_numpy(), np.where(active, rn, 2.0))
            np.testing.assert_array_equal(z.to_numpy(), np.where(active, zn, 7.0))
            assert rr[None] == float((rn[active].astype(np.float64) ** 2).sum()), (mode, route)
            assert rz[None] == float((rn[active].astype(np.float64) * zn[active]).sum()), (mode, route)
            np.testing.assert_array_equal(
                outs.to_numpy(),
                [float((xn * rn)[active].astype(np.float64).sum()), float((xn * values["p"])[active].sum())],
            )


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_view_route_compiles_one_instance_per_element_type_and_m(dtype, np_dtype):
    """m is a template argument of the multi-dot kernels: one instance per m in
    a pass (1, 4, 8, and 3 for the second pass of 11), per mode; the fused
    kernels have one per operation and mode. Other shapes and offsets add none."""
    templates0 = ops._instances(_TEMPLATE)
    first = None
    for geometry in (dict(shape=17), dict(shape=(4, 5), offset=(-2, 3))):
        x, r, p, Ap, z, diag = (ti.field(dtype, **geometry) for _ in range(6))
        ys = [ti.field(dtype, **geometry) for _ in range(11)]
        outs = ti.field(dtype, shape=11)
        out = ti.field(dtype, shape=())
        for field in [x, r, p, Ap, diag] + ys:
            field.fill(1.0)
        before = ops._instances(_MULTI_VIEW + _FUSED_VIEW)
        for mode in _MODES:
            for m in (1, 4, 11):
                la.multi_dot_into(outs, x, ys[:m], reduction_mode=mode)
            la.update_x_r_and_norm_sq_into(out, x, r, 0.5, p, Ap, reduction_mode=mode)
            la.mul_and_dot_into(out, z, diag, r, reduction_mode=mode)
        after = ops._instances(_MULTI_VIEW + _FUSED_VIEW)
        if first is None:
            assert [b - a for a, b in zip(before, after)] == [4, 8, 2, 4]
            first = after
        else:
            assert after == first
    assert ops._instances(_TEMPLATE) == templates0


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_preconditioned_cg_step_stays_on_device():
    """mul_and_dot -> multi_dot -> coefficient -> fused update -> finite check, with no host read."""
    n = 64
    rng = np.random.default_rng(66)
    x, r, z, p, Ap, diag = (ti.field(ti.f64, shape=n) for _ in range(6))
    h = ti.field(ti.f64, shape=2)
    rz, rr, alpha = (ti.field(ti.f64, shape=()) for _ in range(3))
    ok, finite = ti.field(ti.i32, shape=()), ti.field(ti.i32, shape=())
    dv = rng.uniform(0.5, 2.0, n)
    rv, pv, xv = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)
    av = rng.uniform(1.0, 2.0, n) * pv
    for field, value in ((diag, dv), (r, rv), (p, pv), (Ap, av), (x, xv)):
        field.from_numpy(value)

    @ti.kernel
    def coefficient():
        ok[None] = 0
        alpha[None] = 0.0
        if h[0] > 0.0:
            alpha[None] = rz[None] / h[0]
            ok[None] = 1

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
        la.mul_and_dot_into(rz, z, diag, r, reduction_mode="neumaier")
        la.multi_dot_into(h, p, (Ap, r), reduction_mode="kahan")
        coefficient()
        la.update_x_r_and_norm_sq_into(rr, x, r, alpha, p, Ap, valid=ok)
        la.check_finite_into(finite, r)
    finally:
        for (cls, name), original in originals.items():
            setattr(cls, name, original)
    assert reads == []
    zv = dv * rv
    a = (rv @ zv) / (pv @ av)
    np.testing.assert_array_equal(z.to_numpy(), zv)
    np.testing.assert_allclose(h.to_numpy(), [pv @ av, pv @ rv], rtol=1e-13)
    np.testing.assert_allclose(x.to_numpy(), xv + a * pv, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(r.to_numpy(), rv - a * av, rtol=1e-13, atol=1e-14)
    assert abs(rr[None] - np.sum((rv - a * av) ** 2)) <= 1e-12 * np.sum((rv - a * av) ** 2)
    assert ok[None] == 1 and finite[None] == 1


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_fused_and_multi_dot_error_and_aliasing_cases():
    x, y, r, p, Ap, z, diag = (ti.field(ti.f64, shape=8) for _ in range(7))
    short = ti.field(ti.f64, shape=9)
    x32 = ti.field(ti.f32, shape=8)
    out = ti.field(ti.f64, shape=())
    out32 = ti.field(ti.f32, shape=())
    s = ti.field(ti.f64, shape=())
    outs = ti.field(ti.f64, shape=4)
    outs32 = ti.field(ti.f32, shape=4)
    outs2d = ti.field(ti.f64, shape=(2, 2))
    bad_mask = ti.field(ti.i32, shape=9)

    with pytest.raises(ValueError, match="at least one"):
        la.multi_dot_into(outs, x, [])
    with pytest.raises(la.FieldLayoutError, match="4 elements for 5 fields"):
        la.multi_dot_into(outs, x, [y] * 5)
    for bad in (outs2d, out):
        with pytest.raises(la.FieldLayoutError, match="1-D scalar float field"):
            la.multi_dot_into(bad, x, [y])
    with pytest.raises(la.FieldLayoutError, match="narrower"):
        la.multi_dot_into(outs32, x, [y])
    with pytest.raises(la.FieldLayoutError, match="one domain"):
        la.multi_dot_into(outs, x, [y, short])
    with pytest.raises(la.FieldLayoutError, match="one dtype"):
        la.multi_dot_into(outs, x, [x32])
    with pytest.raises(la.FieldLayoutError, match="stored in x or in one of ys"):
        la.multi_dot_into(y, x, [y])
    with pytest.raises(la.FieldLayoutError, match="shape and offset"):
        la.multi_dot_into(outs, x, [y], mask=bad_mask)
    with pytest.raises(ValueError, match="reduction_mode"):
        la.multi_dot_into(outs, x, [y], reduction_mode="pairwise")

    with pytest.raises(la.FieldLayoutError, match="writes x and r"):
        la.update_x_r_and_norm_sq_into(out, x, x, 1.0, p, Ap)
    with pytest.raises(la.FieldLayoutError, match="one domain"):
        la.update_x_r_and_norm_sq_into(out, x, r, 1.0, short, Ap)
    with pytest.raises(la.FieldLayoutError, match="one dtype"):
        la.update_x_r_and_norm_sq_into(out, x, r, 1.0, p, x32)
    with pytest.raises(la.FieldLayoutError, match="narrower"):
        la.update_x_r_and_norm_sq_into(out32, x, r, 1.0, p, Ap)
    with pytest.raises(la.FieldLayoutError, match="0-D scalar field"):
        la.update_x_r_and_norm_sq_into(y, x, r, 1.0, p, Ap)
    with pytest.raises(la.FieldLayoutError, match="shape and offset"):
        la.update_x_r_and_norm_sq_into(out, x, r, 1.0, p, Ap, mask=bad_mask)
    with pytest.raises(ValueError, match="reduction_mode"):
        la.update_x_r_and_norm_sq_into(out, x, r, 1.0, p, Ap, reduction_mode="Kahan")
    with pytest.raises(la.FieldLayoutError, match="0-D integer field"):
        la.update_x_r_and_norm_sq_into(out, x, r, 1.0, p, Ap, valid=x)
    with pytest.raises(la.FieldLayoutError, match="0-D scalar field"):
        la.update_x_r_and_norm_sq_into(out, x, r, p, p, Ap)

    # 0-D operands, for an out or a coefficient stored in an operand.
    s1, s2, s3 = (ti.field(ti.f64, shape=()) for _ in range(3))
    with pytest.raises(la.FieldLayoutError, match="out is stored in x"):
        la.update_x_r_and_norm_sq_into(s, s, s1, 1.0, s2, s3)
    with pytest.raises(la.FieldLayoutError, match="alpha is stored in r"):
        la.update_x_r_and_norm_sq_into(out, s, s1, s1, s2, s3)
    with pytest.raises(la.FieldLayoutError, match="out is stored in diag"):
        la.mul_and_dot_into(s2, s, s2, s1)

    # Two vector fields with one component in common.
    a, b, c = (ti.field(ti.f64, shape=8) for _ in range(3))
    u = MatrixField([a.vars[0], b.vars[0]], 2, 1, 1)
    w = MatrixField([a.vars[0], c.vars[0]], 2, 1, 1)
    v1, v2, v3 = (ti.Vector.field(2, ti.f64, shape=8) for _ in range(3))
    with pytest.raises(la.FieldLayoutError, match="partly share storage"):
        la.mul_and_dot_into(out, u, w, v1)
    with pytest.raises(la.FieldLayoutError, match="writes x and r"):
        la.update_x_r_and_norm_sq_into(out, u, w, 1.0, v1, v2)
    with pytest.raises(la.FieldLayoutError, match="partly share storage"):
        la.update_x_r_and_norm_sq_into(out, u, v3, 1.0, w, v2)
    with pytest.raises(la.FieldLayoutError, match="partly share storage"):
        la.multi_dot_into(outs, u, [v1, w])

    # A read operand stored in a written one where the unfused sequence reads
    # the new value, and a result stored in the coefficient, are rejected
    # before anything is written.
    xv = np.linspace(-1.0, 1.0, 8)
    x.from_numpy(xv)
    z.from_numpy(xv)
    out[None] = 7.0
    with pytest.raises(la.FieldLayoutError, match="reads Ap after writing x"):
        la.update_x_r_and_norm_sq_into(out, x, r, 0.5, p, x)
    with pytest.raises(la.FieldLayoutError, match="reads Ap after writing x"):
        la.update_x_r_and_norm_sq_into(out, x, r, 0.5, x, x)
    with pytest.raises(la.FieldLayoutError, match="reads r after writing z"):
        la.mul_and_dot_into(out, z, diag, z)
    with pytest.raises(la.FieldLayoutError, match="out is stored in alpha"):
        la.update_x_r_and_norm_sq_into(s, x, r, s, p, Ap)
    np.testing.assert_array_equal(x.to_numpy(), xv)
    np.testing.assert_array_equal(z.to_numpy(), xv)
    assert out[None] == 7.0


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_allowed_aliasing_equals_the_unfused_sequence():
    # Integer and half-integer data: every sum is exact, so the fused result
    # must equal the unfused one bit for bit in every mode and on both routes.
    n = 64
    rng = np.random.default_rng(71)
    init = {k: rng.integers(-6, 7, n).astype(np.float64) for k in ("x", "r", "p", "Ap", "z", "diag")}

    def fields():
        made = {k: ti.field(ti.f64, shape=n) for k in init}
        for k, f in made.items():
            f.from_numpy(init[k])
        return made

    # update_x_r_and_norm_sq_into: p in {x, r}, Ap = r, and both together.
    for p_src, ap_src in (("x", "Ap"), ("r", "Ap"), ("p", "r"), ("x", "r"), ("r", "r")):
        for mode in _MODES:
            for route in _ROUTES:
                fu, un = fields(), fields()
                r2, r2_ref = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=())
                with route():
                    la.update_x_r_and_norm_sq_into(
                        r2, fu["x"], fu["r"], 0.5, fu[p_src], fu[ap_src], reduction_mode=mode
                    )
                    la.axpy(0.5, un[p_src], un["x"])
                    la.axpy(0.5, un[ap_src], un["r"], scale=-1.0)
                    la.norm_sq_into(r2_ref, un["r"], reduction_mode=mode)
                for k in ("x", "r"):
                    assert _same_bits(fu[k].to_numpy(), un[k].to_numpy()), (p_src, ap_src, mode, k)
                assert r2[None] == r2_ref[None], (p_src, ap_src, mode)
                assert r2_ref[None] == math.fsum(un["r"].to_numpy() ** 2)

    # mul_and_dot_into: z = diag, and diag = r (both read only).
    for z_src, diag_src in (("diag", "diag"), ("z", "r")):
        for mode in _MODES:
            for route in _ROUTES:
                fu, un = fields(), fields()
                rz, rz_ref = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=())
                with route():
                    la.mul_and_dot_into(rz, fu[z_src], fu[diag_src], fu["r"], reduction_mode=mode)
                    un[z_src].from_numpy(un[diag_src].to_numpy() * un["r"].to_numpy())
                    la.dot_into(rz_ref, un["r"], un[z_src], reduction_mode=mode)
                assert _same_bits(fu[z_src].to_numpy(), un[z_src].to_numpy()), (z_src, diag_src, mode)
                assert rz[None] == rz_ref[None], (z_src, diag_src, mode)

    # multi_dot_into with x among ys, more than once, past one pass.
    for mode in _MODES:
        for route in _ROUTES:
            fu = fields()
            x, y = fu["x"], fu["p"]
            ys = [x, y, x] * 3 + [x]
            outs = ti.field(ti.f64, shape=len(ys))
            ref = ti.field(ti.f64, shape=())
            with route():
                la.multi_dot_into(outs, x, ys, reduction_mode=mode)
                for k, yk in enumerate(ys):
                    la.dot_into(ref, x, yk, reduction_mode=mode)
                    assert outs[k] == ref[None], (mode, k)
            np.testing.assert_array_equal(x.to_numpy(), init["x"])

    # p stored in r: the x update loads r before r's own store, which does not
    # depend on that load, so the call takes the template route even for
    # fields that have views. x = 0, r = p = 2, Ap = 1, alpha = 1 gives x = 2
    # and r = 1 in each of the four elements, so r . r = 4.
    for mode in _MODES:
        x, r, Ap = (ti.field(ti.f64, shape=4) for _ in range(3))
        r.fill(2.0)
        Ap.fill(1.0)
        r2 = ti.field(ti.f64, shape=())
        views_before = ops._instances(_FUSED_VIEW)
        templates_before = ops._instances(("_fused_kernel", "_fused_compensated_kernel"))
        la.update_x_r_and_norm_sq_into(r2, x, r, 1.0, r, Ap, reduction_mode=mode)
        assert ops._instances(_FUSED_VIEW) == views_before, mode
        assert sum(ops._instances(("_fused_kernel", "_fused_compensated_kernel"))) == sum(templates_before) + 1, mode
        np.testing.assert_array_equal(x.to_numpy(), [2.0] * 4)
        np.testing.assert_array_equal(r.to_numpy(), [1.0] * 4)
        assert r2[None] == 4.0, mode


@test_utils.test(exclude=_ARCHS, default_fp=ti.f32)
@pytest.mark.parametrize("mode", ["kahan", "neumaier"])
def test_compensated_fused_and_multi_dot_raise_on_backends_without_native_steps(mode):
    n = 64
    x, r, p, Ap = (ti.field(ti.f32, shape=n) for _ in range(4))
    out = ti.field(ti.f32, shape=())
    outs = ti.field(ti.f32, shape=2)
    compiled = ops._instances(_TEMPLATE)
    for call in (
        lambda: la.multi_dot_into(outs, x, (r, p), reduction_mode=mode),
        lambda: la.update_x_r_and_norm_sq_into(out, x, r, 1.0, p, Ap, reduction_mode=mode),
        lambda: la.mul_and_dot_into(out, x, p, r, reduction_mode=mode),
    ):
        with pytest.raises(ti.TaichiSyntaxError, match="native implementation only on x64, arm64, cuda"):
            call()
    assert ops._instances(_TEMPLATE) == compiled
    assert not la._PARTIAL_BANKS.get(ti.lang.impl.get_runtime())
