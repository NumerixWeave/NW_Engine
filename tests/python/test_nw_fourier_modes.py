# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Actions of ti.nw.grid on one Fourier bin: gradient, adjoint and projectors."""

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
# Largest error over eps times the scale each docstring names.
BOUND = {
    "gradient_mode": 2,
    "gradient_adjoint_mode": 5,
    "project_gradient_mode": 6,
    "project_sym_gradient_mode": 32,
}
OPS = sorted(BOUND)


def _np(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


def _eps(dtype):
    return float(np.finfo(_np(dtype)).eps)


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


def _apply(dtype, name, x, d, r=None):
    """The operation on a batch of complex operands ``x`` and symbols ``d`` (first index), as a complex array."""
    x, d = np.asarray(x), np.asarray(d)
    op = getattr(gd, name)
    n = d.shape[1]
    if name == "gradient_adjoint_mode":
        shape = x.shape[1:-1]
    else:
        shape = x.shape[1:] + (n,) if name == "gradient_mode" else x.shape[1:]
    x_re, x_im, d_re, d_im = (_field(dtype, v) for v in (x.real, x.imag, d.real, d.imag))
    re, im = (_field(dtype, np.zeros((len(x),) + shape)) for _ in range(2))
    if r is None:

        @ti.kernel
        def run():
            for i in re:
                re[i], im[i] = op(x_re[i], x_im[i], d_re[i], d_im[i])

    else:
        r_field = _field(dtype, np.asarray(r))

        @ti.kernel
        def run():
            for i in re:
                re[i], im[i] = op(x_re[i], x_im[i], d_re[i], d_im[i], r_field[i])

    run()
    return re.to_numpy() + 1j * im.to_numpy()


def _exact(name, x, d, r=None):
    """The formula of the docstring in exact arithmetic, and the scale of its error."""
    n = len(d)
    size = ref.norm(ref.pairs(x.real, x.imag)) * ref.norm(ref.pairs(d.real, d.imag))
    x_pairs, d = ref.pairs(x.real, x.imag), ref.pairs(d.real, d.imag)

    def total(values):
        values = list(values)
        return sum(a for a, _ in values), sum(b for _, b in values)

    def times(factor, value):
        return factor * value[0], factor * value[1]

    def contract(rows):
        return [total(ref.product(row[a], ref.conj(d[a])) for a in range(n)) for row in rows]

    if name == "gradient_mode":
        return [ref.product(a, b) for a in x_pairs for b in d], size
    rows = [x_pairs[i:i + n] for i in range(0, len(x_pairs), n)]
    if name == "gradient_adjoint_mode":
        return contract(rows), size
    r = Fraction(float(r))
    if name == "project_gradient_mode":
        square = sum(a * a + b * b for a, b in d)
        return [ref.product(times(r, v), b) for v in contract(rows) for b in d], r * square * ref.norm(x_pairs)
    half = Fraction(1, 2)
    v = contract([[times(half, total((rows[i][j], rows[j][i]))) for j in range(n)] for i in range(n)])
    q = times(r * r, contract([v])[0])
    u = [total((times(2 * r, v[i]), times(-1, ref.product(d[i], q)))) for i in range(n)]
    T = [times(half, total((ref.product(u[i], d[j]), ref.product(u[j], d[i])))) for i in range(n) for j in range(n)]
    return T, ref.norm(x_pairs)


def _random(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _rounded(dtype, x):
    fp = _np(dtype)
    return np.asarray(x).real.astype(fp) + 1j * np.asarray(x).imag.astype(fp)


def _reciprocal(dtype, d):
    fp = _np(dtype)
    square = np.sum(d.real.astype(fp) ** 2 + d.imag.astype(fp) ** 2, axis=-1)
    return fp(1) / square


def _fixture(dtype, name, case):
    q, out = case["inputs"], case["expected"]
    (x, _), (y, _) = [sorted({k[:-3] for k in keys if k.endswith("_re")} - {"d"}) + [None] for keys in (q, out)]

    def read(values, key):
        return np.array(values[key + "_re"], float) + 1j * np.array(values[key + "_im"], float)

    d = read(q, "d")[:, 0]
    operand = read(q, x)
    n = len(d)
    rank = case.get("rank", 2)
    operand = operand.reshape((n,) * rank)
    got = _apply(dtype, name, operand[None], d[None], None if "r" not in q else [float(q["r"])])[0]
    expected = read(out, y).reshape(got.shape)
    if case.get("family", "live") != "live":
        assert not np.any(got)
    bound = BOUND[name] * _eps(dtype) * np.linalg.norm(operand) * (1 if "r" in q else np.linalg.norm(d))
    # The dyadic inputs are exact. The scale uses floating-point norms.
    # The references are rounded once, which the 4e-16 term covers.
    assert np.linalg.norm(got - expected) <= bound + 4e-16 * np.linalg.norm(expected)


def _bound(dtype, name):
    rng = np.random.default_rng(31)
    for n in (2, 3):
        d = _rounded(dtype, _random(rng, 60, n) * 10.0 ** rng.integers(-3, 4, size=(60, 1)))
        r = _reciprocal(dtype, d) if name.startswith("project") else None
        for rank in {"gradient_mode": (0, 1), "gradient_adjoint_mode": (1, 2)}.get(name, (2,)):
            x = _rounded(dtype, _random(rng, 60, *(n,) * rank))
            got = _apply(dtype, name, x, d, r)
            for i in range(60):
                exact, scale = _exact(name, x[i], d[i], None if r is None else r[i])
                error = ref.error(got[i].real, got[i].imag, exact, scale, _eps(dtype))
                assert error <= BOUND[name], (n, rank, i, error)


@test_utils.test(arch=BOTH, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", OPS)
def test_error_bound(dtype, name):
    _bound(dtype, name)


@test_utils.test(arch=BOTH, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", OPS)
def test_error_bound_fast_math(dtype, name):
    _bound(dtype, name)


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", OPS)
def test_rational_values(dtype, name):
    for case in cases(name):
        _fixture(dtype, name, case)


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("name", OPS)
@pytest.mark.parametrize("fault", ["parts", "types", "dimension", "rank", "integer", "r type", "r shape"])
def test_refused_operands(name, fault):
    op = getattr(gd, name)
    projector = name.startswith("project")
    if fault.startswith("r ") and not projector:
        pytest.skip("no r")
    shape = {"gradient_mode": (3,), "gradient_adjoint_mode": (3,)}.get(name, (3, 3))
    fp = ti.i32 if fault == "integer" else ti.f32

    def make(shape, dtype):
        return ti.Matrix.field(*shape, dtype, shape=()) if len(shape) == 2 else ti.Vector.field(shape[0], dtype, shape=())

    wrong = (4,) if fault == "rank" and not projector else (3,)
    x_re = make(wrong if fault == "rank" else shape, fp)
    x_im = make(tuple(2 for _ in shape) if fault == "parts" else wrong if fault == "rank" else shape, fp)
    d_re, d_im = (make((2,) if fault == "dimension" else (3,), ti.f64 if fault == "types" else fp) for _ in range(2))
    r = make((3,), ti.f32) if fault == "r shape" else ti.field(ti.f64 if fault == "r type" else ti.f32, shape=())

    @ti.kernel
    def run():
        if ti.static(projector):
            op(x_re[None], x_im[None], d_re[None], d_im[None], r[None])
        else:
            op(x_re[None], x_im[None], d_re[None], d_im[None])

    with pytest.raises(ti.TaichiTypeError):
        run()


def _symbols(shape, h, scheme, nyquist):
    k = np.array(list(np.ndindex(*shape)))
    index = ti.Vector.field(len(shape), ti.i32, shape=len(k))
    index.from_numpy(k.astype(np.int32))
    re, im = (ti.Vector.field(len(shape), ti.f64, shape=len(k)) for _ in range(2))

    @ti.kernel
    def run():
        for i in index:
            re[i], im[i] = gd.derivative_symbol(index[i], shape, h, scheme=scheme, nyquist=nyquist, dtype=ti.f64)

    run()
    return re.to_numpy() + 1j * im.to_numpy()


def _forward_difference(u, a, h):
    return (np.roll(u, -1, a) - u) / h


@test_utils.test(arch=BOTH)
def test_gradient_of_a_field():
    """Transform, gradient, inverse transform against forward differences on unequal axes."""
    shape, h = (6, 5, 4), (0.5, 0.3, 0.7)
    d = _symbols(shape, h, "forward", "native")
    u = np.random.default_rng(5).normal(size=shape + (3,))
    spectrum = np.fft.fftn(u, axes=(0, 1, 2)).reshape(-1, 3)
    vector = np.fft.ifftn(_apply(ti.f64, "gradient_mode", spectrum, d).reshape(shape + (3, 3)), axes=(0, 1, 2))
    scalar = np.fft.ifftn(_apply(ti.f64, "gradient_mode", spectrum[:, 0], d).reshape(shape + (3,)), axes=(0, 1, 2))
    expected = np.stack([_forward_difference(u, a, h[a]) for a in range(3)], axis=-1)
    np.testing.assert_allclose(vector, expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(scalar, expected[..., 0, :], rtol=0, atol=1e-13)


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("scheme,nyquist", [("forward", "native"), ("rotated", "native"), ("fourier", "component")])
def test_adjoint_identity(scheme, nyquist):
    """``<grad x, f> = <x, adjoint f>``, for scalars and for vectors."""
    rng = np.random.default_rng(17)
    d = _symbols((6, 5, 4), (0.5, 0.3, 0.7), scheme, nyquist)
    n = len(d)
    for rank in (0, 1):
        x, f = _random(rng, n, *(3,) * rank), _random(rng, n, *(3,) * (rank + 1))
        left = np.vdot(f, _apply(ti.f64, "gradient_mode", x, d))
        right = np.vdot(_apply(ti.f64, "gradient_adjoint_mode", f, d), x)
        assert abs(left - right) <= 1e-12 * np.linalg.norm(x) * np.linalg.norm(f)


@test_utils.test(arch=BOTH)
def test_weighted_laplacian():
    """Gradient, coefficient in real space, adjoint: the matrix ``D^T diag(k) D`` of the forward difference."""
    shape, h = (4, 3, 5), (0.5, 0.3, 0.7)
    rng = np.random.default_rng(23)
    u, k = rng.normal(size=shape), rng.uniform(0.5, 2.0, size=shape)
    d = _symbols(shape, h, "forward", "native")
    axes = (0, 1, 2)
    spectrum = _apply(ti.f64, "gradient_mode", np.fft.fftn(u).reshape(-1), d).reshape(shape + (3,))
    flux = k[..., None] * np.fft.ifftn(spectrum, axes=axes)
    spectrum = np.fft.fftn(flux, axes=axes).reshape(-1, 3)
    got = np.fft.ifftn(_apply(ti.f64, "gradient_adjoint_mode", spectrum, d).reshape(shape))
    size = u.size
    unit = np.eye(size).reshape((size,) + shape)
    D = np.concatenate([_forward_difference(unit, a + 1, h[a]).reshape(size, size).T for a in axes])
    expected = D.T @ (np.tile(k.ravel(), 3) * (D @ u.ravel()))
    np.testing.assert_allclose(got.ravel(), expected, rtol=0, atol=1e-11)


PROJECTORS = [name for name in OPS if name.startswith("project")]
SETTINGS = [("forward", "native"), ("forward", "component"), ("rotated", "native"), ("rotated", "plane"),
            ("central", "component"), ("fourier", "component")]


def _live(d):
    square = np.sum(np.abs(d) ** 2, axis=1)
    return np.divide(1.0, square, out=np.zeros_like(square), where=square > 0)


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("name", PROJECTORS)
@pytest.mark.parametrize("scheme,nyquist", SETTINGS)
def test_projector_properties(name, scheme, nyquist):
    rng = np.random.default_rng(41)
    d = _symbols((6, 5, 4), (0.5, 0.3, 0.7), scheme, nyquist)
    r = _live(d)
    n = len(d)
    A, B, u = _random(rng, n, 3, 3), _random(rng, n, 3, 3), _random(rng, n, 3)
    PA, PB = (_apply(ti.f64, name, X, d, r) for X in (A, B))
    np.testing.assert_allclose(_apply(ti.f64, name, PB, d, r), PB, rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.einsum("nij,nij->n", PA.conj(), B), np.einsum("nij,nij->n", A.conj(), PB),
                               rtol=0, atol=1e-12)
    gradient = u[:, :, None] * d[:, None, :]
    if name == "project_sym_gradient_mode":
        gradient = (gradient + gradient.transpose(0, 2, 1)) / 2
        np.testing.assert_array_equal(PB, PB.transpose(0, 2, 1))
        skew = A - A.transpose(0, 2, 1)
        assert not np.any(_apply(ti.f64, name, skew, d, r))
    # A mode with a symbol keeps its gradient; a mode without one has none.
    np.testing.assert_allclose(_apply(ti.f64, name, gradient, d, r), gradient, rtol=0, atol=1e-12)
    assert not np.any(PB[r == 0])


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", PROJECTORS)
def test_floor_of_the_caller(dtype, name):
    """A small live mode: kept with ``1 / |d|^2``, dropped with ``r = 0``, whatever the symbol holds."""
    small = 2 * np.sin(np.pi / 2048) ** 2
    d = _rounded(dtype, np.array([[-small, 0, 0]] * 2))
    B = np.zeros((2, 3, 3), complex)
    B[:, 0, 0] = 1
    r = _reciprocal(dtype, d)
    r[1] = 0
    T = _apply(dtype, name, B, d, r)
    np.testing.assert_allclose(T[0], B[0], rtol=0, atol=8 * _eps(dtype))
    assert not np.any(T[1])


def _scaled(dtype, name):
    """The projection does not depend on the length of ``d``, while ``|d|^2`` is a normal number."""
    rng = np.random.default_rng(43)
    powers = (-50, 50) if dtype == ti.f32 else (-450, 450)
    d = _rounded(dtype, _random(rng, 20, 3))
    B = _rounded(dtype, _random(rng, 20, 3, 3))
    base = _apply(dtype, name, B, d, _reciprocal(dtype, d))
    for p in powers:
        scaled = _rounded(dtype, d * 2.0**p)
        np.testing.assert_array_equal(_apply(dtype, name, B, scaled, _reciprocal(dtype, scaled)), base)


@test_utils.test(arch=BOTH, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", PROJECTORS)
def test_scaled_symbols(dtype, name):
    _scaled(dtype, name)


@test_utils.test(arch=BOTH, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", PROJECTORS)
def test_scaled_symbols_fast_math(dtype, name):
    _scaled(dtype, name)


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", PROJECTORS)
@pytest.mark.parametrize("scheme,nyquist", [("rotated", "native"), ("forward", "component")])
def test_half_spectrum_of_a_real_field(dtype, name, scheme, nyquist):
    """A solver's use: ``d`` and ``r`` stored as one vector of four, half the spectrum, real transforms.

    The projection of a real field is real, keeps gradients and is idempotent; ``d`` is conjugated on one side only.
    """
    shape, h = (6, 5, 4), (0.5, 0.3, 0.7)
    half = shape[:2] + (shape[2] // 2 + 1,)
    xi_re, xi_im = (ti.Vector.field(4, dtype, shape=half) for _ in range(2))
    B_re, B_im = (ti.Matrix.field(3, 3, dtype, shape=half) for _ in range(2))
    op = getattr(gd, name)

    @ti.kernel
    def fill():
        for I in ti.grouped(xi_re):
            d_re, d_im = gd.derivative_symbol(I, shape, h, scheme=scheme, nyquist=nyquist, dtype=dtype)
            s = d_re.norm_sqr() + d_im.norm_sqr()
            for a in ti.static(range(3)):
                xi_re[I][a], xi_im[I][a] = d_re[a], d_im[a]
            xi_re[I][3] = ti.select(s > 0, 1 / s, ti.cast(0, dtype))

    @ti.kernel
    def project():
        for I in ti.grouped(xi_re):
            a, b = xi_re[I], xi_im[I]
            B_re[I], B_im[I] = op(B_re[I], B_im[I], ti.Vector([a[0], a[1], a[2]]), ti.Vector([b[0], b[1], b[2]]), a[3])

    def apply(field):
        spectrum = np.fft.rfftn(field, axes=(0, 1, 2))
        B_re.from_numpy(spectrum.real.astype(_np(dtype)))
        B_im.from_numpy(spectrum.imag.astype(_np(dtype)))
        project()
        return np.fft.irfftn(B_re.to_numpy() + 1j * B_im.to_numpy(), s=shape, axes=(0, 1, 2))

    fill()
    rng = np.random.default_rng(47)
    field = rng.normal(size=shape + (3, 3))
    # Against the whole spectrum, where a bin and its mirror are independent, by a dense least-squares projection.
    k = np.array(list(np.ndindex(*shape)))
    d = np.array([[complex(*map(float, c)) for c in ref.symbol(b, shape, h, scheme, nyquist)] for b in k])
    spectrum = np.fft.fftn(field, axes=(0, 1, 2)).reshape(-1, 9)
    expected = np.zeros_like(spectrum)
    for i in range(len(k)):
        if np.any(d[i]):
            columns = np.array([np.outer(e, d[i]) for e in np.eye(3)])
            if name == "project_sym_gradient_mode":
                columns = (columns + columns.transpose(0, 2, 1)) / 2
            columns = columns.reshape(3, 9).T
            expected[i] = columns @ np.linalg.lstsq(columns, spectrum[i], rcond=None)[0]
    expected = np.fft.ifftn(expected.reshape(shape + (3, 3)), axes=(0, 1, 2))
    tolerance = 200 * _eps(dtype)
    np.testing.assert_allclose(expected.imag, 0, rtol=0, atol=1e-13)
    once = apply(field)
    np.testing.assert_allclose(once, expected.real, rtol=0, atol=tolerance)
    np.testing.assert_allclose(apply(once), once, rtol=0, atol=tolerance)


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("name", PROJECTORS)
def test_constant_r(name, native):
    op = getattr(gd, name)

    @ti.kernel
    def run() -> ti.f64:
        zero = ti.Matrix.zero(ti.f64, 2, 2)
        T_re, T_im = op(ti.Matrix([[1.0, 2.0], [3.0, 4.0]], ti.f64), zero, ti.Vector([2.0, 0.0], ti.f64),
                        ti.Vector([0.0, 0.0], ti.f64), 0.25, native=native)
        return T_re[0, 0] + ti.abs(T_im).sum()

    assert run() == 1.0
