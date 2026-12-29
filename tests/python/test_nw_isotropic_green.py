# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.grid.isotropic_green_mode against exact solves with the four-index stiffness."""

from fractions import Fraction

import numpy as np
import pytest

import taichi as ti
from taichi.nw import grid as gd
from tests import test_utils
from tests.python import nw_spectral_reference as ref
from tests.python.nw_mechanics_oracle import cases

DTYPES = [ti.f32, ti.f64]
BOTH = [ti.cpu, ti.cuda]
# lam / mu for the Poisson ratios -0.99, -1/2, 0, 0.3, 0.499 and 0.4999.
RATIOS = (-1.98 / 2.98, -0.5, 0.0, 1.5, 499.0, 4999.0)
BOUND = 16
FORMS = pytest.mark.parametrize("native", [False, True], ids=["inline", "native"])


def _np(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


def _eps(dtype):
    return float(np.finfo(_np(dtype)).eps)


def _complex(dtype, x):
    fp = _np(dtype)
    return np.asarray(x).real.astype(fp) + 1j * np.asarray(x).imag.astype(fp)


def _field(dtype, data):
    shape = data.shape[1:]
    if len(shape) == 2:
        f = ti.Matrix.field(*shape, dtype, shape=len(data))
    elif shape:
        f = ti.Vector.field(shape[0], dtype, shape=len(data))
    else:
        f = ti.field(dtype, shape=len(data))
    f.from_numpy(np.ascontiguousarray(data, dtype=_np(dtype)))
    return f


def _parts(dtype, B, d, lam, mu, floor=0.0, native=False):
    """The operation on a batch (first index); returns its three results."""
    B, d = np.asarray(B), np.asarray(d)
    n = d.shape[1]
    B_re, B_im, d_re, d_im = (_field(dtype, v) for v in (B.real, B.imag, d.real, d.imag))
    lam, mu = (_field(dtype, np.broadcast_to(v, len(B))) for v in (lam, mu))
    T_re, T_im = (_field(dtype, np.ones((len(B), n, n))) for _ in range(2))
    status = ti.field(ti.i32, shape=len(B))

    @ti.kernel
    def run():
        for i in status:
            T_re[i], T_im[i], status[i] = gd.isotropic_green_mode(B_re[i], B_im[i], d_re[i], d_im[i], lam[i], mu[i],
                                                                  floor=floor, native=native)

    run()
    return T_re.to_numpy(), T_im.to_numpy(), status.to_numpy()


def _apply(*args, **kwargs):
    """The complex results and the status codes; the sign of a zero is lost in the sum."""
    T_re, T_im, status = _parts(*args, **kwargs)
    return T_re + 1j * T_im, status


def _exact(B, d, lam, mu):
    """Gaussian elimination on ``K u = B conj(d)`` in rational numbers; the pairs of ``u_i d_j``."""
    n = len(d)
    B = ref.pairs(B.real, B.imag)
    d = ref.pairs(d.real, d.imag)
    lam, mu = Fraction(float(lam)), Fraction(float(mu))
    square = sum(a * a + b * b for a, b in d)
    rows = []
    for i in range(n):
        row = []
        for k in range(n):
            p, q = ref.product(ref.conj(d[i]), d[k]), ref.product(d[i], ref.conj(d[k]))
            row.append((lam * p[0] + mu * q[0] + (mu * square if i == k else 0), lam * p[1] + mu * q[1]))
        terms = [ref.product(B[n * i + j], ref.conj(d[j])) for j in range(n)]
        rows.append(row + [(sum(a for a, _ in terms), sum(b for _, b in terms))])
    for c in range(n):
        pivot = max(range(c, n), key=lambda i: ref.product(rows[i][c], ref.conj(rows[i][c]))[0])
        rows[c], rows[pivot] = rows[pivot], rows[c]
        size = ref.product(rows[c][c], ref.conj(rows[c][c]))[0]
        inverse = (rows[c][c][0] / size, -rows[c][c][1] / size)
        rows[c] = [ref.product(inverse, x) for x in rows[c]]
        for i in range(n):
            if i != c:
                factor = rows[i][c]
                rows[i] = [(x[0] - y[0], x[1] - y[1])
                           for x, y in zip(rows[i], (ref.product(factor, z) for z in rows[c]))]
    return [ref.product(rows[i][n], d[j]) for i in range(n) for j in range(n)]


def _scale(B, lam, mu):
    c = max(1.0, float(mu) / (float(lam) + float(mu)))
    return c * c * float(np.linalg.norm(B)) / float(mu)


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rational_values(dtype):
    def read(values, key):
        return np.array(values[key + "_re"], float) + 1j * np.array(values[key + "_im"], float)

    # One launch per dimension: every field made here takes one of the 512 SNode trees of the program.
    for n in (2, 3):
        batch = [(c["inputs"], c["expected"]) for c in cases("isotropic_green_mode") if len(c["inputs"]["d_re"]) == n]
        B, d = np.array([read(q, "B") for q, _ in batch]), np.array([read(q, "d")[:, 0] for q, _ in batch])
        lam, mu = (np.array([float(q[key]) for q, _ in batch]) for key in ("lam", "mu"))
        T, status = _apply(dtype, B, d, lam, mu)
        np.testing.assert_array_equal(status, [out["status"] for _, out in batch])
        for i, (_, out) in enumerate(batch):
            # The inputs are dyadic; the references are rounded once.
            expected = read(out, "T")
            assert np.linalg.norm(T[i] - expected) <= (
                BOUND * _eps(dtype) * _scale(B[i], lam[i], mu[i]) + 4e-16 * np.linalg.norm(expected)), i


def _bound(dtype, native):
    rng = np.random.default_rng(61)
    for n in (2, 3):
        count = 20 * len(RATIOS)
        d = rng.normal(size=(count, n)) + 1j * rng.normal(size=(count, n))
        # Every fifth symbol has d^T d = 0, the extreme of mixed phases.
        d[::5] = np.array([1, 1j, 0])[:n] * np.exp(1j * rng.uniform(0, 6, size=(len(d[::5]), 1)))
        d = _complex(dtype, d * 10.0 ** rng.integers(-3, 4, size=(count, 1)))
        B = _complex(dtype, rng.normal(size=(count, n, n)) + 1j * rng.normal(size=(count, n, n)))
        mu = (10.0 ** rng.uniform(-3, 3, size=count)).astype(_np(dtype))
        lam = (np.tile(RATIOS, 20) * mu).astype(_np(dtype))
        T, status = _apply(dtype, B, d, lam, mu, native=native)
        assert not np.any(status)
        for i in range(count):
            exact = _exact(B[i], d[i], lam[i], mu[i])
            error = ref.error(T[i].real, T[i].imag, exact, _scale(B[i], lam[i], mu[i]), _eps(dtype))
            assert error <= BOUND, (n, i, lam[i] / mu[i], error)


@test_utils.test(arch=BOTH, fast_math=False)
@FORMS
@pytest.mark.parametrize("dtype", DTYPES)
def test_error_bound(dtype, native):
    _bound(dtype, native)


@test_utils.test(arch=BOTH, fast_math=True)
@FORMS
@pytest.mark.parametrize("dtype", DTYPES)
def test_error_bound_fast_math(dtype, native):
    _bound(dtype, native)


def _lengths(dtype, native):
    """The result does not depend on the length of ``d``, also where ``|d|**2`` leaves the range of the dtype."""
    powers = (0, -120, -50, 50, 120) if dtype == ti.f32 else (0, -1000, -300, 300, 1000)
    d = np.array([[1, 1j]]) * np.ldexp(1.0, np.array(powers))[:, None]
    T, status = _apply(dtype, np.tile(np.diag([1.0 + 0j, -1.0]), (len(d), 1, 1)), d, 4999.0, 1.0, native=native)
    assert not np.any(status)
    np.testing.assert_allclose(np.linalg.norm(T[0]), 0.5, rtol=8 * _eps(dtype))
    for row in T[1:]:
        np.testing.assert_array_equal(row, T[0])


@test_utils.test(arch=BOTH, fast_math=False)
@FORMS
@pytest.mark.parametrize("dtype", DTYPES)
def test_lengths_of_the_symbol(dtype, native):
    _lengths(dtype, native)


@test_utils.test(arch=BOTH, fast_math=True)
@FORMS
@pytest.mark.parametrize("dtype", DTYPES)
def test_lengths_of_the_symbol_fast_math(dtype, native):
    _lengths(dtype, native)


def _sizes(dtype, strict, native):
    """Operands of any size are fine as long as the result is representable."""
    top = 127 if dtype == ti.f32 else 1023
    one, small = 2.0**top, 2.0 ** (1 - top)
    d, unit = np.array([1, 0]), np.array([[1.0, 0.0], [0.0, 0.0]])
    # K = diag(3 mu, mu), so T_11 = B_11 / (3 mu).
    rows = [(one, one, 1 / 3), (small, small, 1 / 3), (one, 1.0, one / 3), (1.0, one, 1 / one / 3),
            (small, 1.0, small / 3), (1.0, small, 1 / small / 3)]
    B, mu, expected = (np.array(v) for v in zip(*rows))
    T, status = _apply(dtype, B[:, None, None] * unit, np.tile(d, (len(rows), 1)), mu, mu, native=native)
    assert not np.any(status)
    normal = np.array([1, 1, 1, 0, 0, 1], bool)
    np.testing.assert_allclose(T[normal, 0, 0], expected[normal], rtol=BOUND * _eps(dtype), atol=0)
    # The others are below the smallest normal number and may be flushed to zero.
    assert np.all(np.abs(T[~normal, 0, 0]) <= 2 * expected[~normal])
    assert not np.any(T[:, 1]) and not np.any(T[:, 0, 1])
    # B conj(d) = 0 with the largest ratio of B and mu: exactly zero, also where the ratio itself overflows.
    # The same ratio in the entry that d selects is an overflow of the result.
    B = np.zeros((2, 2, 2))
    B[0, 1, 1] = B[1, 0, 0] = one
    T, status = _apply(dtype, B, np.tile(d, (2, 1)), 0.0, small, native=native)
    assert status[0] == 0 and not np.any(T[0])
    if strict:
        assert status[1] == 2 and not np.any(T[1])
    # All entries of B, d and the constants large, phases mixed: scaling by powers of two changes no bit.
    rng = np.random.default_rng(97)
    B, d = (_complex(dtype, rng.uniform(1, 2, size=s) + 1j * rng.uniform(1, 2, size=s)) for s in ((3, 3), 3))
    p = np.array([0, top - 1, 2 - top, 0, 0])
    r = np.array([0, 0, 0, top - 1, 4 - top])
    T, status = _apply(dtype, B * np.ldexp(1.0, p)[:, None, None], d * np.ldexp(1.0, r)[:, None],
                       1.5 * np.ldexp(1.0, p), 0.75 * np.ldexp(1.0, p), native=native)
    assert not np.any(status) and np.all(T[0] != 0)
    for row in T[1:]:
        np.testing.assert_array_equal(row, T[0])


@test_utils.test(arch=BOTH, fast_math=False)
@FORMS
@pytest.mark.parametrize("dtype", DTYPES)
def test_sizes_of_the_operands(dtype, native):
    _sizes(dtype, strict=True, native=native)


@test_utils.test(arch=BOTH, fast_math=True)
@FORMS
@pytest.mark.parametrize("dtype", DTYPES)
def test_sizes_of_the_operands_fast_math(dtype, native):
    _sizes(dtype, strict=False, native=native)


def _operand_status(dtype, native):
    nan, inf = np.nan, np.inf
    rows = [
        # B entry, d entry, lam, mu, status
        (1, 1, 1, 1, 0),
        (nan, 1, 1, 1, 2),
        (inf, 1, 1, 1, 2),
        (1, nan, 1, 1, 2),
        (1, -inf, 1, 1, 2),
        (1, 1, nan, 1, 2),
        (1, 1, 1, inf, 2),
        (nan, 0, 1, 1, 2),
        (nan, 1, 1, -1, 2),
        (1, 1, 1, 0, 19),
        (1, 1, 5, -1, 19),
        (1, 1, -1, 1, 19),
        (1, 0, -2, 1, 19),
        (1, 0, 1, 1, 0),
        (1, 1, -0.99, 1, 0),
    ]
    for part in (1, 1j):
        B, d = np.zeros((len(rows), 3, 3), complex), np.zeros((len(rows), 3), complex)
        for i, row in enumerate(rows):
            # Set the parts one by one: a product with 1j would spread a NaN to both.
            for array, value in ((B[i, 1:2, 2], row[0]), (d[i, 2:3], row[1])):
                if part == 1:
                    array.real = value
                else:
                    array.imag = value
        T, status = _apply(dtype, B, d, [r[2] for r in rows], [r[3] for r in rows], native=native)
        np.testing.assert_array_equal(status, [r[4] for r in rows])
        for i, row in enumerate(rows):
            assert np.any(T[i]) == (row[4] == 0 and row[1] != 0), row


@test_utils.test(arch=BOTH, fast_math=False)
@FORMS
@pytest.mark.parametrize("dtype", DTYPES)
def test_status(dtype, native):
    _operand_status(dtype, native)
    largest = float(np.finfo(_np(dtype)).max)
    # T_ij = B_11 / (lam + 2 mu): 10 / 3 and 1 / 3 of the largest number, and a dropped bin.
    T, status = _apply(dtype, np.full((3, 3, 3), largest), [[1, 1, 1], [1, 1, 1], [0, 0, 0]], [0.1, 1.0, 1.0],
                       [0.1, 1.0, 1.0], native=native)
    np.testing.assert_array_equal(status, [2, 0, 0])
    assert not np.any(T[[0, 2]])
    np.testing.assert_allclose(T[1], largest / 3, rtol=BOUND * 3 * _eps(dtype))


@test_utils.test(arch=BOTH, fast_math=True)
@FORMS
@pytest.mark.parametrize("dtype", DTYPES)
def test_status_fast_math(dtype, native):
    _operand_status(dtype, native)


@test_utils.test(arch=BOTH)
@FORMS
@pytest.mark.parametrize("dtype", DTYPES)
def test_floor(dtype, native):
    """The first mode of 2048 cells: live without a floor, dropped by a floor above ``|d|**2``."""
    small = 2 * np.sin(np.pi / 2048) ** 2
    d = _complex(dtype, np.array([[-small, 0, 0]]))
    B = np.zeros((1, 3, 3), complex)
    B[0, 0, 0] = 3
    square = float(_np(dtype)(d[0, 0].real) ** 2)
    for floor, live in ((0, True), (square / 2, True), (square, True), (2 * square, False), (1e-10, False)):
        T, status = _apply(dtype, B, d, 1.0, 1.0, floor=floor, native=native)
        assert status[0] == 0
        expected = np.zeros((3, 3))
        expected[0, 0] = live
        np.testing.assert_allclose(T[0], expected, rtol=0, atol=BOUND * 3 * _eps(dtype))


@test_utils.test(arch=BOTH, fast_math=False)
@pytest.mark.parametrize("floor", [0.0, 1.0])
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
def test_the_two_forms_return_the_same_bits(dtype, n, floor):
    """Every combination of the largest, moderate, smallest, subnormal and zero size of ``B``, ``d`` and the constants."""
    top = 127 if dtype == ti.f32 else 1023
    sizes = np.array([0.0] + [2.0**p for p in (top, top // 2, 0, -(top // 2), 1 - top, -top - 9)])
    b, d_size, c = (v.ravel() for v in np.meshgrid(sizes, sizes, sizes, indexing="ij"))
    rng = np.random.default_rng(103)
    count = len(b)

    def operand(size, *shape):
        parts = [(rng.uniform(-1, 1, size=(count,) + shape).T * size).T for _ in range(2)]
        return _complex(dtype, parts[0] + 1j * parts[1])

    B, d = operand(b, n, n), operand(d_size, n)
    lam, mu = (rng.uniform(low, 1, size=count) * c for low in (-0.4, 0.5))
    inline, native = (_parts(dtype, B, d, lam, mu, floor=floor, native=form) for form in (False, True))
    # Also results that overflow and constants of zero.
    assert {0, 2, 19} <= set(inline[2].tolist())
    np.testing.assert_array_equal(native[2], inline[2])
    bits = np.uint32 if dtype == ti.f32 else np.uint64
    for first, second in zip(inline[:2], native[:2]):
        # The bits, so that a zero of the other sign is a difference.
        np.testing.assert_array_equal(second.view(bits), first.view(bits))


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("scheme,nyquist", [("forward", "native"), ("rotated", "native"), ("rotated", "plane"),
                                            ("fourier", "component")])
def test_stress_of_a_gradient(scheme, nyquist):
    """The operator returns ``u d^T`` from its stress in every live bin of a grid, and zero in the others."""
    shape, h = (6, 5, 4), (0.5, 0.3, 0.7)
    k = np.array(list(np.ndindex(*shape)))
    index = ti.Vector.field(3, ti.i32, shape=len(k))
    index.from_numpy(k.astype(np.int32))
    re, im = (ti.Vector.field(3, ti.f64, shape=len(k)) for _ in range(2))

    @ti.kernel
    def run():
        for i in index:
            re[i], im[i] = gd.derivative_symbol(index[i], shape, h, scheme=scheme, nyquist=nyquist, dtype=ti.f64)

    run()
    d = re.to_numpy() + 1j * im.to_numpy()
    rng = np.random.default_rng(67)
    u = rng.normal(size=(len(k), 3)) + 1j * rng.normal(size=(len(k), 3))
    gradient = u[:, :, None] * d[:, None, :]
    lam, mu = 1.5, 0.75
    trace = np.einsum("nii->n", gradient)
    stress = lam * trace[:, None, None] * np.eye(3) + mu * (gradient + gradient.transpose(0, 2, 1))
    T, status = _apply(ti.f64, stress, d, lam, mu)
    assert not np.any(status)
    np.testing.assert_allclose(T, gradient, rtol=0, atol=1e-12)
    assert not np.any(T[np.all(d == 0, axis=1)])


@test_utils.test(arch=ti.cpu)
@FORMS
def test_constants_as_numbers(native):
    @ti.kernel
    def run() -> ti.f64:
        zero = ti.Matrix.zero(ti.f64, 2, 2)
        T_re, T_im, status = gd.isotropic_green_mode(ti.Matrix([[3.0, 0.0], [0.0, 0.0]], ti.f64), zero,
                                                     ti.Vector([2.0, 0.0], ti.f64), ti.Vector([0.0, 0.0], ti.f64),
                                                     1, 1.0, floor=0.5, native=native)
        return T_re[0, 0] + ti.abs(T_im).sum() + status

    assert run() == pytest.approx(1.0, abs=1e-14)


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("fault", ["parts", "types", "dimension", "size", "integer", "lam type", "mu shape",
                                   "floor type", "floor negative", "floor nan", "floor inf"])
def test_refused_operands(fault):
    n = 4 if fault == "size" else 3
    fp = ti.i32 if fault == "integer" else ti.f32
    B_re = ti.Matrix.field(n, n, fp, shape=())
    B_im = ti.Matrix.field(2, 2, fp, shape=()) if fault == "parts" else ti.Matrix.field(n, n, fp, shape=())
    m = 2 if fault == "dimension" else n
    d_re, d_im = (ti.Vector.field(m, ti.f64 if fault == "types" else fp, shape=()) for _ in range(2))
    lam = ti.field(ti.f64 if fault == "lam type" else ti.f32, shape=())
    mu = ti.Vector.field(2, ti.f32, shape=()) if fault == "mu shape" else ti.field(ti.f32, shape=())
    wide = ti.field(ti.f64, shape=())
    floor = {"floor negative": -1.0, "floor nan": float("nan"), "floor inf": float("inf")}.get(fault, 0.0)

    @ti.kernel
    def run():
        if ti.static(fault == "floor type"):
            gd.isotropic_green_mode(B_re[None], B_im[None], d_re[None], d_im[None], lam[None], mu[None],
                                    floor=wide[None])
        else:
            gd.isotropic_green_mode(B_re[None], B_im[None], d_re[None], d_im[None], lam[None], mu[None], floor=floor)

    with pytest.raises(ti.TaichiTypeError):
        run()
