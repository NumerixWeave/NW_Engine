# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Fourier symbols of ti.nw.grid.derivative_symbol."""

from fractions import Fraction
import itertools

import numpy as np
import pytest

import taichi as ti
from taichi.nw import grid as gd
from tests import test_utils
from tests.python import nw_spectral_reference as ref
from tests.python.nw_mechanics_oracle import cases

DTYPES = [ti.f32, ti.f64]
GRIDS = [
    ((6, 5, 4), (0.5, 0.3, 0.7)),
    ((8, 1, 7), (0.5, 0.3, 0.7)),
    ((10, 7), (0.02, 0.3)),
    ((2, 6, 2), (0.5, 0.3, 0.7)),
    ((512, 512, 512), (0.013, 0.013, 0.013)),
    ((2048, 2048, 2048), (1.0, 1.0, 1.0)),
    ((4095, 2187, 1001), (0.003, 0.02, 0.5)),
    ((2**23, 2**23 - 1), (1e-7, 1e-7)),
]


def _np(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


def _symbols(dtype, k, shape, h, scheme, nyquist):
    k = np.asarray(k, np.int32)
    dim = len(shape)
    index = ti.Vector.field(dim, ti.i32, shape=len(k))
    re, im = (ti.Vector.field(dim, dtype, shape=len(k)) for _ in range(2))
    index.from_numpy(k)

    @ti.kernel
    def run():
        for i in index:
            re[i], im[i] = gd.derivative_symbol(index[i], shape, h, scheme=scheme, nyquist=nyquist, dtype=dtype)

    run()
    return re.to_numpy(), im.to_numpy()


def _check(dtype, k, shape, h, scheme, nyquist, exact):
    re, im = _symbols(dtype, k, shape, h, scheme, nyquist)
    eps = float(np.finfo(_np(dtype)).eps)
    for i, d in enumerate(exact):
        size = ref.norm(d)
        if size == 0:
            assert not np.any(re[i]) and not np.any(im[i]), (k[i], re[i], im[i])
        else:
            assert ref.error(re[i], im[i], d, size, eps) <= ref.SYMBOL_BOUND[scheme], (k[i], re[i], im[i])


def _fixture(dtype, case):
    exact = [[(Fraction(a), Fraction(b)) for a, b in zip(*row)] for row in zip(case["re"], case["im"])]
    h = tuple(float(v) for v in case["h"])
    _check(dtype, case["k"], tuple(case["shape"]), h, case["scheme"], case["nyquist"], exact)


def _case_id(case):
    return f"{case['scheme']}-{case['nyquist']}-{'x'.join(map(str, case['shape']))}"


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", cases("derivative_symbol"), ids=_case_id)
def test_symbolic_values(dtype, case):
    _fixture(dtype, case)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", cases("derivative_symbol"), ids=_case_id)
def test_symbolic_values_fast_math(dtype, case):
    _fixture(dtype, case)


def _sweep(dtype, scheme, nyquist):
    for shape, h in GRIDS:
        k = ref.bins(shape, 60, np.random.default_rng(11))
        _check(dtype, k, shape, h, scheme, nyquist, [ref.symbol(b, shape, h, scheme, nyquist) for b in k])


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scheme,nyquist", ref.CONVENTIONS)
def test_error_bound(dtype, scheme, nyquist):
    _sweep(dtype, scheme, nyquist)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scheme,nyquist", ref.CONVENTIONS)
def test_error_bound_fast_math(dtype, scheme, nyquist):
    _sweep(dtype, scheme, nyquist)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scheme,nyquist", ref.CONVENTIONS)
def test_range_of_spacings(dtype, scheme, nyquist):
    top = 2.0 ** (48 if dtype == ti.f32 else 900)
    for h in ((top, top), (1 / top, 1 / top)):
        for shape in ((2**23, 2**23), (6, 5)):
            k = ref.bins(shape, 10, np.random.default_rng(3))
            _check(dtype, k, shape, h, scheme, nyquist, [ref.symbol(b, shape, h, scheme, nyquist) for b in k])


def _mirrored(dtype, scheme, nyquist, shape):
    k = np.array(list(np.ndindex(*shape)))
    h = (0.5, 0.3, 0.7)[: len(shape)]
    re, im = _symbols(dtype, k, shape, h, scheme, nyquist)
    mirrored_re, mirrored_im = _symbols(dtype, (-k) % np.array(shape), shape, h, scheme, nyquist)
    np.testing.assert_array_equal(mirrored_re, re)
    np.testing.assert_array_equal(mirrored_im, -im)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scheme,nyquist", ref.CONVENTIONS)
@pytest.mark.parametrize("shape", [(6, 5, 4), (8, 1, 7), (2, 3)])
def test_mirrored_bins_are_conjugate(dtype, scheme, nyquist, shape):
    _mirrored(dtype, scheme, nyquist, shape)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scheme,nyquist", ref.CONVENTIONS)
@pytest.mark.parametrize("shape", [(6, 5, 4), (8, 1, 7), (2, 3)])
def test_mirrored_bins_are_conjugate_fast_math(dtype, scheme, nyquist, shape):
    _mirrored(dtype, scheme, nyquist, shape)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("scheme", ["central", "forward", "rotated"])
@pytest.mark.parametrize("shape", [(6, 5, 4), (8, 1, 7), (6, 5)])
def test_stencil_on_plane_waves(scheme, shape):
    """The symbol times a wave is the difference stencil applied to the wave.

    Even-axis Nyquist bins that a convention sets to zero are left out: there
    the symbol differs from the stencil by definition.
    """
    dim = len(shape)
    h = (0.5, 0.3, 0.7)[:dim]
    nyquist = "component" if scheme == "central" else "native"
    k = np.array(list(np.ndindex(*shape)))
    re, im = _symbols(ti.f64, k, shape, h, scheme, nyquist)
    x = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"))
    unit = np.eye(dim, dtype=int)
    for i, b in enumerate(k):
        if scheme == "central" and any(2 * v == n for v, n in zip(b, shape)):
            continue
        wave = np.exp(2j * np.pi * np.tensordot(b / np.array(shape), x, 1))

        def at(offset):
            return np.roll(wave, tuple(-offset), tuple(range(dim)))

        for a in range(dim):
            if scheme == "central":
                difference = (at(unit[a]) - at(-unit[a])) / 2
            elif scheme == "forward":
                difference = at(unit[a]) - wave
            else:
                others = [c for c in range(dim) if c != a]
                corners = [sum((unit[c] for c, on in zip(others, choice) if on), np.zeros(dim, int))
                           for choice in itertools.product((0, 1), repeat=dim - 1)]
                difference = sum(at(c + unit[a]) - at(c) for c in corners) / len(corners)
            np.testing.assert_allclose((re[i, a] + 1j * im[i, a]) * wave, difference / h[a], rtol=0, atol=1e-13)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_small_modes_are_left_to_the_caller(dtype):
    """Next to a null mode the symbol is small but not zero; a floor on |d|^2 is the caller's.

    With the floor max(1e-14, (64 eps 2/h)^2) this bin is dropped in f32 and kept in f64.
    """
    shape, h, bin_ = (2048,) * 3, (1.0,) * 3, (1024, 1023, 1023)
    re, im = _symbols(dtype, [bin_, (1024, 1024, 5)], shape, h, "rotated", "native")
    square = float(np.sum(re[0].astype(np.float64) ** 2 + im[0].astype(np.float64) ** 2))
    np.testing.assert_allclose(np.sqrt(square), 2 * np.sin(np.pi / 2048) ** 2, rtol=1e-5)
    floor = max(1e-14, (64 * float(np.finfo(_np(dtype)).eps) * 2) ** 2)
    assert (square < floor) == (dtype == ti.f32)
    assert not np.any(re[1]) and not np.any(im[1])


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("scheme,nyquist", ref.CONVENTIONS)
def test_flat_axis_equals_the_plane_grid(scheme, nyquist):
    k = np.array(list(np.ndindex(6, 5)))
    re, im = _symbols(ti.f64, k, (6, 5), (0.5, 0.3), scheme, nyquist)
    k3 = np.column_stack((k, np.zeros(len(k), int)))
    re3, im3 = _symbols(ti.f64, k3, (6, 5, 1), (0.5, 0.3, 0.7), scheme, nyquist)
    np.testing.assert_allclose(re3[:, :2], re, rtol=1e-15, atol=0)
    np.testing.assert_allclose(im3[:, :2], im, rtol=1e-15, atol=0)
    assert not np.any(re3[:, 2]) and not np.any(im3[:, 2])


GOOD = dict(shape=(6, 5, 4), h=(1.0, 1.0, 1.0), scheme="forward", nyquist="component", dtype=ti.f32)


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("change,kind", [
    (dict(scheme="spectral"), ti.TaichiSyntaxError),
    (dict(nyquist="none"), ti.TaichiSyntaxError),
    (dict(scheme="fourier", nyquist="native"), ti.TaichiSyntaxError),
    (dict(scheme="central", nyquist="native"), ti.TaichiSyntaxError),
    (dict(dtype=ti.i32), ti.TaichiTypeError),
    (dict(dtype=ti.f16), ti.TaichiTypeError),
    # Two axes in both, against a bin index of three.
    (dict(shape=(6, 5), h=(1.0, 1.0)), ti.TaichiTypeError),
    (dict(shape=(6,), h=(1.0,)), ti.TaichiTypeError),
    (dict(shape=(6, 5, 0)), ti.TaichiTypeError),
    (dict(shape=(6, 5, 2**23 + 1)), ti.TaichiTypeError),
    (dict(shape=(6, 5, 4.0)), ti.TaichiTypeError),
    (dict(h=(1.0, 1.0)), ti.TaichiTypeError),
    (dict(h=1.0), ti.TaichiTypeError),
    (dict(h=(1.0, 0.0, 1.0)), ti.TaichiTypeError),
    (dict(h=(1.0, -1.0, 1.0)), ti.TaichiTypeError),
    (dict(h=(1.0, float("nan"), 1.0)), ti.TaichiTypeError),
    (dict(h=(1.0, float("inf"), 1.0)), ti.TaichiTypeError),
    (dict(h=(1.0, 2.0**-127, 1.0)), ti.TaichiTypeError),
], ids=lambda v: "-".join(f"{a}={b}" for a, b in v.items()) if isinstance(v, dict) else "")
def test_refused_arguments(change, kind):
    q = {**GOOD, **change}
    shape, h, scheme, nyquist, dtype = q["shape"], q["h"], q["scheme"], q["nyquist"], q["dtype"]

    @ti.kernel
    def run():
        gd.derivative_symbol(ti.Vector([0, 0, 0]), shape, h, scheme=scheme, nyquist=nyquist, dtype=dtype)

    with pytest.raises(kind):
        run()


@test_utils.test(arch=ti.cpu)
def test_refused_bin_index():
    @ti.kernel
    def floats():
        gd.derivative_symbol(ti.Vector([0.0, 0.0]), (4, 4), (1.0, 1.0), scheme="forward", dtype=ti.f32)

    with pytest.raises(ti.TaichiTypeError):
        floats()
