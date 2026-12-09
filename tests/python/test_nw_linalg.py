# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.linalg: field descriptors, axpy and dot_into on existing fields."""

import math

import numpy as np
import pytest

import taichi as ti
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField
from taichi.nw import linalg as la
from tests import test_utils


def _soa_vector(n, length, dtype):
    v = ti.Vector.field(n, dtype)
    for k in range(n):
        ti.root.dense(ti.i, length).place(v.get_scalar_field(k))
    return v


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_destroyed_tree_and_reused_id_rejected_by_describe_and_ops(dtype):
    out = ti.field(dtype, shape=())
    x1 = ti.field(dtype)
    valid = ti.field(ti.i32)
    fb1 = ti.FieldsBuilder()
    fb1.dense(ti.i, 4).place(x1)
    fb1.place(valid)
    tree1 = fb1.finalize()
    old = la.describe(x1)
    assert old.snode_tree_id == tree1.id
    la.axpy(1.0, x1, x1)
    ti.sync()
    tree1.destroy()
    with pytest.raises(la.FieldLayoutError, match="destroyed"):
        la.describe(x1)

    x2 = ti.field(dtype)
    fb2 = ti.FieldsBuilder()
    fb2.dense(ti.i, 4).place(x2)
    tree2 = fb2.finalize()
    new = la.describe(x2)
    assert tree2.id == new.snode_tree_id == old.snode_tree_id
    assert new.snode_tree_generation > old.snode_tree_generation
    with pytest.raises(la.FieldLayoutError, match="destroyed"):
        la.describe(x1)
    with pytest.raises(la.FieldLayoutError, match="destroyed"):
        la.axpy(1.0, x1, x2)
    with pytest.raises(la.FieldLayoutError, match="destroyed"):
        la.dot_into(out, x2, x1)
    with pytest.raises(la.FieldLayoutError, match="destroyed"):
        la.axpy(1.0, x2, x2, valid=valid)
    x2.fill(1)
    la.axpy(1.0, x2, x2)
    la.dot_into(out, x2, x2)
    assert out[None] == 16


@test_utils.test(default_fp=ti.f64)
def test_descriptors_of_supported_layouts():
    scalar = ti.field(ti.f64, shape=(4, 5), offset=(-1, 2))
    aos = ti.Vector.field(3, ti.f32, shape=6)
    soa = _soa_vector(3, 6, ti.f64)
    mat = ti.Matrix.field(2, 3, ti.f64, shape=(2, 2, 2))
    blocked = ti.field(ti.f64)
    ti.root.dense(ti.i, 4).dense(ti.i, 8).place(blocked)
    zero_d = ti.field(ti.f64, shape=())

    d = la.describe(scalar)
    assert (d.kind, d.shape, d.offset, d.element_shape, d.layout) == ("scalar", (4, 5), (-1, 2), (), "scalar")
    assert la.describe(aos).layout == "aos" and la.describe(aos).element_shape == (3,)
    assert la.describe(aos).dtype == ti.f32
    assert la.describe(soa).layout == "soa" and len(la.describe(soa).leaf_snode_ids) == 3
    assert la.describe(mat).kind == "matrix" and la.describe(mat).element_shape == (2, 3)
    assert la.describe(blocked).dense_levels == 2 and la.describe(blocked).shape == (32,)
    assert la.describe(zero_d).shape == ()
    assert la.describe(soa.get_scalar_field(1)).aliases(la.describe(soa))
    assert not la.describe(aos).aliases(la.describe(soa))


@test_utils.test(default_fp=ti.f64)
def test_unsupported_operands_are_rejected():
    sparse = ti.field(ti.f64)
    ti.root.pointer(ti.i, 4).dense(ti.i, 2).place(sparse)
    integer = ti.field(ti.i32, shape=4)
    ndarray = ti.ndarray(ti.f64, shape=4)
    with pytest.raises(la.FieldLayoutError, match="dense fields only; the field has a pointer"):
        la.describe(sparse)
    with pytest.raises(la.FieldLayoutError, match="f32 and f64"):
        la.describe(integer)
    with pytest.raises(la.FieldLayoutError, match="ndarrays and arrays are not converted"):
        la.describe(ndarray)
    with pytest.raises(la.FieldLayoutError, match="ndarrays and arrays are not converted"):
        la.describe(np.zeros(4))


@test_utils.test(default_fp=ti.f64)
def test_operand_checks():
    x = ti.field(ti.f64, shape=8)
    y = ti.field(ti.f64, shape=8)
    z = ti.field(ti.f64, shape=9)
    x32 = ti.field(ti.f32, shape=8)
    out = ti.field(ti.f64, shape=())
    out32 = ti.field(ti.f32, shape=())
    vec = ti.Vector.field(2, ti.f64, shape=8)
    with pytest.raises(la.FieldLayoutError, match="one domain"):
        la.axpy(1.0, x, z)
    with pytest.raises(la.FieldLayoutError, match="one domain"):
        la.axpy(1.0, x, vec)
    with pytest.raises(la.FieldLayoutError, match="one dtype"):
        la.axpy(1.0, x32, y)
    with pytest.raises(la.FieldLayoutError, match="0-D scalar field"):
        la.axpy(y, x, y)
    with pytest.raises(la.FieldLayoutError, match="0-D scalar field"):
        la.dot_into(y, x, y)
    with pytest.raises(la.FieldLayoutError, match="narrower"):
        la.dot_into(out32, x, y)
    # Two views of one component are the same storage, as x is y.
    la.axpy(1.0, vec.get_scalar_field(0), vec.get_scalar_field(0))
    la.dot_into(out, x, y)


@test_utils.test(default_fp=ti.f64)
@pytest.mark.parametrize("layout", ["scalar", "aos", "soa", "matrix", "offset", "blocked"])
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_axpy_and_dot_into_match_numpy(layout, dtype):
    rng = np.random.default_rng(31)
    np_dtype = np.float64 if dtype == ti.f64 else np.float32
    if layout == "scalar":
        x, y = ti.field(dtype, shape=(17, 5)), ti.field(dtype, shape=(17, 5))
    elif layout == "aos":
        x, y = ti.Vector.field(3, dtype, shape=40), ti.Vector.field(3, dtype, shape=40)
    elif layout == "soa":
        x, y = _soa_vector(3, 40, dtype), _soa_vector(3, 40, dtype)
    elif layout == "matrix":
        x, y = ti.Matrix.field(3, 3, dtype, shape=(4, 6)), ti.Matrix.field(3, 3, dtype, shape=(4, 6))
    elif layout == "offset":
        x = ti.field(dtype, shape=(6, 7), offset=(-3, 10))
        y = ti.field(dtype, shape=(6, 7), offset=(-3, 10))
    else:
        x, y = ti.field(dtype), ti.field(dtype)
        ti.root.dense(ti.i, 4).dense(ti.i, 8).place(x)
        ti.root.dense(ti.i, 4).dense(ti.i, 8).place(y)
    xv = rng.standard_normal(x.to_numpy().shape).astype(np_dtype)
    yv = rng.standard_normal(y.to_numpy().shape).astype(np_dtype)
    x.from_numpy(xv)
    y.from_numpy(yv)
    alpha = ti.field(ti.f64, shape=())
    alpha[None] = 0.375
    out = ti.field(ti.f64, shape=())

    la.axpy(alpha, x, y, scale=-1.0)
    expected_y = (yv.astype(np.float64) - 0.375 * xv.astype(np.float64)).astype(np_dtype)
    eps = np.finfo(np_dtype).eps
    np.testing.assert_allclose(y.to_numpy(), expected_y, rtol=0, atol=4 * eps * (np.abs(yv) + np.abs(xv)).max())

    la.dot_into(out, x, y)
    products = xv.astype(np.float64) * y.to_numpy().astype(np.float64)
    # f64 accumulation of products that are exact in f64 for f32 data; the bound
    # is n u |x|.|y| for f64 data.
    bound = products.size * np.finfo(np.float64).eps * np.abs(products).sum()
    assert abs(out[None] - products.sum()) <= bound


@test_utils.test(default_fp=ti.f64)
def test_aliased_axpy_and_guard():
    x = ti.field(ti.f64, shape=16)
    xv = np.linspace(-1, 1, 16)
    x.from_numpy(xv)
    la.axpy(0.5, x, x)
    np.testing.assert_array_equal(x.to_numpy(), 1.5 * xv)
    valid = ti.field(ti.i32, shape=())
    alpha = ti.field(ti.f64, shape=())
    alpha[None] = 2.0
    before = x.to_numpy()
    la.axpy(alpha, x, x, valid=valid)
    np.testing.assert_array_equal(x.to_numpy(), before)
    valid[None] = 1
    la.axpy(alpha, x, x, valid=valid)
    np.testing.assert_array_equal(x.to_numpy(), 3 * before)


@test_utils.test(default_fp=ti.f64)
def test_conjugate_gradient_step_stays_on_device():
    """dot -> coefficient with a guard -> update, with no host read in between."""
    n = 64
    rng = np.random.default_rng(32)
    p = ti.field(ti.f64, shape=n)
    Ap = ti.field(ti.f64, shape=n)
    r = ti.field(ti.f64, shape=n)
    x = ti.field(ti.f64, shape=n)
    rr = ti.field(ti.f64, shape=())
    pAp = ti.field(ti.f64, shape=())
    alpha = ti.field(ti.f64, shape=())
    ok = ti.field(ti.i32, shape=())
    d = rng.uniform(1.0, 2.0, n)
    pv = rng.standard_normal(n)
    p.from_numpy(pv)
    Ap.from_numpy(d * pv)
    r.from_numpy(pv)
    x.from_numpy(np.zeros(n))

    @ti.kernel
    def coefficient():
        ok[None] = 0
        alpha[None] = 0.0
        if pAp[None] > 0.0:
            alpha[None] = rr[None] / pAp[None]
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
        la.dot_into(rr, r, r)
        la.dot_into(pAp, p, Ap)
        coefficient()
        la.axpy(alpha, p, x, valid=ok)
        la.axpy(alpha, Ap, r, scale=-1.0, valid=ok)
    finally:
        for (cls, name), original in originals.items():
            setattr(cls, name, original)
    assert reads == []
    a = (pv @ pv) / (pv @ (d * pv))
    np.testing.assert_allclose(x.to_numpy(), a * pv, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(r.to_numpy(), pv - a * d * pv, rtol=1e-13, atol=1e-13)
    assert ok[None] == 1


# Compensated dot_into. u is the unit roundoff of out and
# gamma_j = j u / (1 - j u). With k components per element and m elements per
# partial, each product passes through at most k - 1 element additions and
# m - 1 additions into its partial; a further 2u per product covers the
# product rounding between kernel and reference. So the partials differ from
# the exact sum S by at most E1 = gamma_(m k + 1) sum|p|.
#
# The fold runs the native steps of ti.nw._compensated, whose Kahan step keeps
# the compensation with the opposite sign to the textbook form (c is added to
# the next term, not subtracted) and whose total is s + c for both methods.
# Negation is exact, so the running sums equal the textbook ones bit for bit;
# the total adds the last compensation, which the textbook result s leaves
# out. The emulation below follows the native form.
#
# Kahan fold of P partials: (2u + 2 P u^2) times the sum of their magnitudes
# (the standard Kahan bound; the second-order constant is the one usually
# quoted, Higham, Accuracy and Stability, section 4.3). It is stated for s;
# for s + c: when each step's addition s + y is computed with |s| >= |y|,
# c is its exact rounding error, so s + c differs from the exact sum only by
# the roundings of y = x + c (at most u per term, plus second order) and the
# last addition (u |s + c|), which again is within 2u sum|partials| in
# first order.
#
# Neumaier fold: each step's lost part e_i is exact (Fast2Sum with the larger
# operand first), so s_P + sum e_i equals the sum of the partials exactly. The
# corrections are summed plainly, |c - sum e| <= gamma_(P-1) sum|e_i|, with
# |e_i| <= u |t_i| <= u (1 + u)^P sum|partials|, and the last addition s + c
# rounds once. Fold error <= u |sum| + (1 + u) gamma_(P-1) P u (1 + u)^P
# sum|partials|: relative to |S|, not to sum|p|, in first order, which is
# where it beats Kahan when partials cancel.

_COMPENSATED = ("kahan", "neumaier")
# The compensated modes call native steps, which exist on these backends only.
_NATIVE_ARCHS = [ti.cpu, ti.cuda]


def _gamma(j, np_dtype):
    u = np.finfo(np_dtype).eps / 2
    return j * u / (1 - j * u)


def _per_partial(num_elements):
    # Both mappings (contiguous chunks on CPU, element i to partial i mod P
    # elsewhere) put at most ceil(n / P) elements in a partial.
    num_partials, _, _ = la._partition(num_elements)
    return num_partials, -(-num_elements // num_partials)


def _kahan_fold_bound(magnitude, num_partials, np_dtype):
    u = np.finfo(np_dtype).eps / 2
    return (2 * u + 2 * num_partials * u * u) * magnitude


def _neumaier_fold_bound(total, magnitude, num_partials, np_dtype):
    u = np.finfo(np_dtype).eps / 2
    return u * abs(total) + (1 + u) * _gamma(num_partials - 1, np_dtype) * num_partials * u * (
        1 + u
    ) ** num_partials * magnitude


def _bound(mode, products, exact, num_elements, components, np_dtype):
    num_partials, per_partial = _per_partial(num_elements)
    magnitude = float(np.abs(products).sum())
    if mode == "atomic":
        return _gamma(num_elements * components + 1, np_dtype) * magnitude
    e1 = _gamma(per_partial * components + 1, np_dtype) * magnitude
    if mode == "kahan":
        return e1 + _kahan_fold_bound(magnitude + e1, num_partials, np_dtype)
    return e1 + _neumaier_fold_bound(abs(exact) + e1, magnitude + e1, num_partials, np_dtype)


def _sequential(values, np_dtype):
    """Left-to-right sum in np_dtype (np.cumsum accumulates in order)."""
    return float(np.cumsum(np.asarray(values, dtype=np_dtype), dtype=np_dtype)[-1])


def _fold_emulation(mode, terms, np_dtype):
    """The device fold step by step in np_dtype, in the form of the native steps."""
    total = np_dtype(0)
    correction = np_dtype(0)
    for value in terms:
        value = np_dtype(value)
        if mode == "kahan":
            y = np_dtype(value + correction)
            update = np_dtype(total + y)
            correction = np_dtype(y - np_dtype(update - total))
        else:
            update = np_dtype(total + value)
            if abs(total) >= abs(value):
                lost = np_dtype(np_dtype(total - update) + value)
            else:
                lost = np_dtype(np_dtype(value - update) + total)
            correction = np_dtype(correction + lost)
        total = update
    return float(np_dtype(total + correction))


# 2**21 elements give 2048 partials of exactly 1024 elements on every backend.
_ILL_N = 1 << 21
_FLOAT_CASES = [(ti.f32, np.float32), (ti.f64, np.float64)]


def _operands(dtype, np_dtype, values):
    x = ti.field(dtype, shape=values.size)
    y = ti.field(dtype, shape=values.size)
    x.fill(1.0)
    y.from_numpy(values.astype(np_dtype))
    return x, y, ti.field(dtype, shape=())


def _check_matches_emulation(mode, dtype, np_dtype):
    # Every product is the same t = fl(0.1), so each partial is the sum of
    # 1024 copies of t whatever the order of the atomic adds, and the device
    # result is fixed: the fold of 2048 copies of that partial.
    x, y, out = _operands(dtype, np_dtype, np.full(_ILL_N, 0.1))
    num_partials, per_partial = _per_partial(_ILL_N)
    assert num_partials * per_partial == _ILL_N
    t = np_dtype(0.1)
    partial = np_dtype(_sequential(np.full(per_partial, t), np_dtype))
    expected = _fold_emulation(mode, [partial] * num_partials, np_dtype)
    assert expected != _sequential(np.full(num_partials, partial), np_dtype)  # compensation changes it
    la.dot_into(out, x, y, reduction_mode=mode)
    assert float(out[None]) == expected
    products = np.full(_ILL_N, float(t))
    exact = math.fsum(products)
    assert abs(float(out[None]) - exact) <= _bound(mode, products, exact, _ILL_N, 1, np_dtype)


@test_utils.test(arch=_NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("mode", _COMPENSATED)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_compensated_dot_into_equals_two_phase_emulation(mode, dtype, np_dtype):
    """Bitwise the emulated two-phase result under fast math (Taichi's default)."""
    _check_matches_emulation(mode, dtype, np_dtype)


@test_utils.test(arch=_NATIVE_ARCHS, default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("mode", _COMPENSATED)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_compensated_dot_into_equals_two_phase_emulation_strict_math(mode, dtype, np_dtype):
    _check_matches_emulation(mode, dtype, np_dtype)


@test_utils.test(arch=_NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("mode", _COMPENSATED)
@pytest.mark.parametrize("dtype, np_dtype, delta", [(ti.f32, np.float32, 2.0**-13), (ti.f64, np.float64, 2.0**-42)])
def test_compensated_dot_into_is_exact_where_a_plain_sum_loses_digits(mode, dtype, np_dtype, delta):
    """Products 1 + delta: any sum of up to 2048 of them is exact in the dtype.

    Each partial (1024 products) and every running total of the fold
    (k * 1024 * (1 + delta), k <= 2048) is representable, so the compensated
    result equals math.fsum exactly in any order. A plain running sum loses
    delta at each addition once it passes 4096.
    """
    products = np.full(_ILL_N, 1.0 + delta)
    x, y, out = _operands(dtype, np_dtype, products)
    exact = math.fsum(products)
    sequential_error = abs(_sequential(products, np_dtype) - exact)
    assert sequential_error > _bound(mode, products, exact, _ILL_N, 1, np_dtype)

    la.dot_into(out, x, y, reduction_mode=mode)
    compensated_error = abs(float(out[None]) - exact)
    la.dot_into(out, x, y)
    atomic_error = abs(float(out[None]) - exact)
    assert compensated_error == 0.0
    assert compensated_error <= atomic_error


@test_utils.test(arch=_NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype, np_dtype, big", [(ti.f32, np.float32, 2.0**28), (ti.f64, np.float64, 2.0**60)])
def test_neumaier_is_exact_where_kahan_loses_a_dominant_partial(dtype, np_dtype, big):
    """Partials 1, B, 1, -B, ... with B so large that 1 is below half an ulp of B.

    Each partial gets exactly one nonzero product: element j * chunk lands in
    partial j under both mappings (CPU: (j * chunk) // chunk = j; elsewhere
    chunk is 1 and j mod P = j for j < P). A partial of one product plus zeros
    is exact in any order, so both folds are fixed and equal their host
    emulations. Kahan drops each 1 next to a B; Neumaier keeps them.
    """
    n = 1 << 16
    num_partials, chunk, _ = la._partition(n)
    pattern = np.array([1.0, big, 1.0, -big])
    partials = np.resize(pattern, num_partials)
    values = np.zeros(n)
    values[np.arange(num_partials) * chunk] = partials
    x, y, out = _operands(dtype, np_dtype, values)
    exact = math.fsum(values)
    # Partials are exact, so only the fold term of each bound applies.
    neumaier_bound = _neumaier_fold_bound(exact, float(np.abs(partials).sum()), num_partials, np_dtype)
    kahan_expected = _fold_emulation("kahan", partials, np_dtype)
    neumaier_expected = _fold_emulation("neumaier", partials, np_dtype)
    assert abs(kahan_expected - exact) > neumaier_bound
    assert abs(neumaier_expected - exact) <= neumaier_bound

    la.dot_into(out, x, y, reduction_mode="neumaier")
    assert float(out[None]) == neumaier_expected
    la.dot_into(out, x, y, reduction_mode="kahan")
    assert float(out[None]) == kahan_expected


@test_utils.test(arch=_NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("layout", ["scalar", "aos", "soa", "matrix", "offset", "blocked"])
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_reduction_modes_agree_on_well_conditioned_input(layout, dtype):
    rng = np.random.default_rng(33)
    np_dtype = np.float64 if dtype == ti.f64 else np.float32
    if layout == "scalar":
        x, y = ti.field(dtype, shape=(170, 50)), ti.field(dtype, shape=(170, 50))
    elif layout == "aos":
        x, y = ti.Vector.field(3, dtype, shape=4000), ti.Vector.field(3, dtype, shape=4000)
    elif layout == "soa":
        x, y = _soa_vector(3, 4000, dtype), _soa_vector(3, 4000, dtype)
    elif layout == "matrix":
        x, y = ti.Matrix.field(3, 3, dtype, shape=(40, 60)), ti.Matrix.field(3, 3, dtype, shape=(40, 60))
    elif layout == "offset":
        x = ti.field(dtype, shape=(60, 70), offset=(-30, 100))
        y = ti.field(dtype, shape=(60, 70), offset=(-30, 100))
    else:
        x, y = ti.field(dtype), ti.field(dtype)
        ti.root.dense(ti.i, 40).dense(ti.i, 128).place(x)
        ti.root.dense(ti.i, 40).dense(ti.i, 128).place(y)
    xv = rng.uniform(0.5, 1.5, x.to_numpy().shape).astype(np_dtype)
    yv = rng.uniform(0.5, 1.5, y.to_numpy().shape).astype(np_dtype)
    x.from_numpy(xv)
    y.from_numpy(yv)
    out = ti.field(dtype, shape=())
    num_elements = int(np.prod(x.shape))
    components = xv.size // num_elements
    products = (xv * yv).astype(np.float64)  # rounded in the dtype of out, as in the kernel
    exact = math.fsum(products.ravel())

    results, bounds = {}, {}
    for mode in ("atomic",) + _COMPENSATED:
        la.dot_into(out, x, y, reduction_mode=mode)
        results[mode] = float(out[None])
        bounds[mode] = _bound(mode, products, exact, num_elements, components, np_dtype)
        assert abs(results[mode] - exact) <= bounds[mode], mode
    for a in results:
        for b in results:
            assert abs(results[a] - results[b]) <= bounds[a] + bounds[b], (a, b)


@test_utils.test(arch=_NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("mode", _COMPENSATED)
def test_compensated_dot_into_stays_on_device(mode):
    n = 3000
    rng = np.random.default_rng(34)
    x = ti.field(ti.f64, shape=n)
    y = ti.field(ti.f64, shape=n)
    out = ti.field(ti.f64, shape=())
    alpha = ti.field(ti.f64, shape=())
    xv, yv = rng.standard_normal(n), rng.standard_normal(n)
    x.from_numpy(xv)
    y.from_numpy(yv)

    @ti.kernel
    def coefficient():
        alpha[None] = 0.5 * out[None]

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
        la.dot_into(out, x, y, reduction_mode=mode)
        coefficient()
        la.axpy(alpha, x, y)
    finally:
        for (cls, name), original in originals.items():
            setattr(cls, name, original)
    assert reads == []
    d = math.fsum(xv * yv)
    np.testing.assert_allclose(y.to_numpy(), yv + 0.5 * d * xv, rtol=1e-12, atol=1e-12)


@test_utils.test(arch=_NATIVE_ARCHS, default_fp=ti.f64)
def test_each_reduction_mode_compiles_one_kernel_instance():
    """These fields are passed as views; test_nw_field_view.py counts both routes."""
    x = ti.field(ti.f64, shape=500)
    y = ti.field(ti.f64, shape=500)
    out = ti.field(ti.f64, shape=())
    compensated = la._sum_compensated_view_kernel._primal.compiled_kernels
    atomic = la._sum_view_kernel._primal.compiled_kernels
    c0, a0 = len(compensated), len(atomic)
    for _ in range(2):
        la.dot_into(out, x, y, reduction_mode="kahan")
    assert (len(compensated), len(atomic)) == (c0 + 1, a0)
    for _ in range(2):
        la.dot_into(out, x, y, reduction_mode="neumaier")
    assert (len(compensated), len(atomic)) == (c0 + 2, a0)
    for _ in range(2):
        la.dot_into(out, x, y)
    assert (len(compensated), len(atomic)) == (c0 + 2, a0 + 1)


@test_utils.test(default_fp=ti.f64)
@pytest.mark.parametrize("mode", _COMPENSATED)
def test_dot_into_reduction_mode_errors(mode):
    x = ti.field(ti.f64, shape=8)
    y = ti.field(ti.f64, shape=8)
    out32 = ti.field(ti.f32, shape=())
    for bad in ("pairwise", "Kahan", None):
        with pytest.raises(ValueError, match="reduction_mode"):
            la.dot_into(ti.field(ti.f64, shape=()), x, y, reduction_mode=bad)
    with pytest.raises(la.FieldLayoutError, match="narrower"):
        la.dot_into(out32, x, y, reduction_mode=mode)
    with pytest.raises(la.FieldLayoutError, match="0-D scalar field"):
        la.dot_into(y, x, y, reduction_mode=mode)
    vec = ti.Vector.field(2, ti.f64, shape=())
    with pytest.raises(la.FieldLayoutError, match="stored in x or y"):
        la.dot_into(vec.get_scalar_field(0), vec.get_scalar_field(0), vec.get_scalar_field(0), reduction_mode=mode)


@test_utils.test(exclude=[ti.cpu, ti.cuda], default_fp=ti.f32)
@pytest.mark.parametrize("mode", _COMPENSATED)
def test_compensated_dot_into_raises_on_backends_without_native_steps(mode):
    """The call fails before any kernel is compiled or the partial bank is allocated; atomic still works."""
    n = 64
    x = ti.field(ti.f32, shape=n)
    y = ti.field(ti.f32, shape=n)
    out = ti.field(ti.f32, shape=())
    x.fill(1.0)
    y.fill(0.5)
    compiled = la._sum_compensated_kernel._primal.compiled_kernels
    before = len(compiled)
    with pytest.raises(ti.TaichiSyntaxError, match="native implementation only on x64, arm64, cuda"):
        la.dot_into(out, x, y, reduction_mode=mode)
    assert len(compiled) == before
    assert not la._PARTIAL_BANKS.get(ti.lang.impl.get_runtime())
    la.dot_into(out, x, y, reduction_mode="atomic")
    assert out[None] == 32.0
