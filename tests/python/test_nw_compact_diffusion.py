# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.grid.compact_diffusion_into against the exact graph matrix of the links."""

from fractions import Fraction
import itertools

import numpy as np
import pytest

import taichi as ti
from taichi.nw import grid as gd
from taichi.nw import linalg as la
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases

DTYPES = [ti.f32, ti.f64]
BOTH = [ti.cpu, ti.cuda]
STORAGES = ["separate", "interleaved", "map next to q"]
BOUND = 6


def _np(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


def _eps(dtype):
    return float(np.finfo(_np(dtype)).eps)


class _Problem:
    """Fields of one operator on a grid of any shape."""

    def __init__(self, dtype, shape, cell_to_dof, dof_to_cell, storage="separate"):
        self.dtype = dtype
        self.rows = n = len(dof_to_cell)
        names = ("y", "x", "q", "mass")
        if storage == "separate":
            fields = {name: ti.field(dtype, shape=n) for name in names}
            self.dof_to_cell = ti.field(ti.i32, shape=n)
        else:
            fields = {name: ti.field(dtype) for name in names}
            self.dof_to_cell = ti.field(ti.i32)
            if storage == "interleaved":
                # Fourteen floats per unknown, four of them used here.
                others = [ti.field(dtype) for _ in range(10)]
                cell = others[:3] + [fields["y"]] + others[3:6] + [fields["x"], fields["q"]] + others[6:] + [fields["mass"]]
                ti.root.dense(ti.i, n).place(*cell)
                ti.root.dense(ti.i, n).place(self.dof_to_cell)
            else:
                ti.root.dense(ti.i, n).place(self.dof_to_cell, fields["q"])
                ti.root.dense(ti.i, n).place(fields["x"], fields["y"], fields["mass"])
        self.__dict__.update(fields)
        self.cell_to_dof = ti.field(ti.i32, shape=shape)
        self.cell_to_dof.from_numpy(np.asarray(cell_to_dof, np.int32).reshape(shape))
        self.dof_to_cell.from_numpy(np.asarray(dof_to_cell, np.int32))

    def set(self, **values):
        for name, value in values.items():
            getattr(self, name).from_numpy(np.asarray(value, _np(self.dtype)))

    def apply(self, h, periodic, **options):
        gd.compact_diffusion_into(self.y, self.x, self.q, self.cell_to_dof, self.dof_to_cell, h, periodic=periodic,
                                  **options)
        return self.y.to_numpy().astype(float)


def _values(table, key):
    return np.array(table[key], float).ravel()


def _fractions(values):
    """The 40-digit references and the dyadic operands without a rounding to f64."""
    return [Fraction(str(v)) for v in np.array(values, dtype=object).ravel()]


def _fixtures(dtype, storage):
    for case in cases("compact_diffusion_into"):
        q, out = case["inputs"], case["expected"]
        p = _Problem(dtype, tuple(case["shape"]), case["cell_to_dof"], case["dof_to_cell"], storage)
        h, scale, old = _values(q, "h"), float(q["mass_scale"]), _values(q, "y")
        links, sizes, masses = _fractions(out["links"]), _fractions(out["link_magnitudes"]), _fractions(out["mass"])
        p.set(x=_values(q, "x"), q=_values(q, "q"), mass=_values(q, "mass"))
        for with_mass, add in itertools.product((False, True), repeat=2):
            p.set(y=old)
            options = dict(mass=p.mass, mass_scale=scale) if with_mass else {}
            got = p.apply(h, case["periodic"], add=add, **options)
            for i in range(p.rows):
                terms = [masses[i]] * with_mass + [Fraction(old[i])] * add
                error = abs(Fraction(got[i]) - links[i] - sum(terms))
                size = sizes[i] + sum(abs(t) for t in terms)
                # The references have 40 digits.
                assert error <= (BOUND * Fraction(_eps(dtype)) + Fraction(1, 10**35)) * size, (case["shape"], i, terms)


@test_utils.test(arch=BOTH, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("storage", STORAGES)
def test_rational_values(dtype, storage):
    _fixtures(dtype, storage)


@test_utils.test(arch=BOTH, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("storage", STORAGES)
def test_rational_values_fast_math(dtype, storage):
    _fixtures(dtype, storage)


def _numbering(active):
    """The two maps of a boolean grid, unknowns in row-major order."""
    cells = np.flatnonzero(active)
    cell_to_dof = np.full(active.size, -1)
    cell_to_dof[cells] = np.arange(len(cells))
    return cell_to_dof, cells


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("periodic", [(True, False, True), (False, False, False)])
def test_matrix_properties(periodic):
    """The assembled operator is symmetric, has zero row sums and no negative eigenvalue."""
    rng = np.random.default_rng(71)
    shape = (4, 3, 2)
    p = _Problem(ti.f64, shape, *_numbering(rng.uniform(size=shape) < 0.8))
    p.set(q=rng.uniform(0, 2, size=p.rows))
    K = np.zeros((p.rows, p.rows))
    for j, unit in enumerate(np.eye(p.rows)):
        p.set(x=unit)
        K[:, j] = p.apply((0.5, 0.3, 0.7), periodic)
    size = np.abs(K).max()
    np.testing.assert_allclose(K, K.T, rtol=0, atol=1e-14 * size)
    np.testing.assert_allclose(K.sum(axis=1), 0, rtol=0, atol=1e-14 * size)
    assert np.linalg.eigvalsh(K).min() >= -1e-14 * size


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("storage", ["separate", "interleaved"])
def test_partition(dtype, storage):
    """Two halves with ghost unknowns behind the owned ones give the values of the whole grid."""
    rng = np.random.default_rng(73)
    shape, h, periodic = (6, 4, 3), (0.5, 0.25, 0.75), (False, True, False)
    active = rng.uniform(size=shape) < 0.8
    cell_to_dof, cells = _numbering(active)
    whole = _Problem(dtype, shape, cell_to_dof, cells, storage)
    x, q, mass = rng.normal(size=whole.rows), rng.uniform(0, 2, size=whole.rows), rng.uniform(size=whole.rows)
    whole.set(x=x, q=q, mass=mass)
    expected = whole.apply(h, periodic, mass=whole.mass, mass_scale=0.75)
    # Two results within the error bound: six links of at most 4 max|x| / h^2, and the mass term.
    tolerance = 2 * BOUND * _eps(dtype) * np.abs(x).max() * (8 * sum(1 / s**2 for s in h) + 1)
    dof = np.asarray(cell_to_dof).reshape(shape)
    for first, last in ((0, 3), (3, 6)):
        low, high = max(first - 1, 0), min(last + 1, 6)
        owned = [c for c in np.argwhere(active) if first <= c[0] < last]
        ghosts = [c for c in np.argwhere(active) if low <= c[0] < high and not first <= c[0] < last]
        local = np.full((high - low,) + shape[1:], -1)
        for k, c in enumerate(owned + ghosts):
            local[c[0] - low, c[1], c[2]] = k
        order = [dof[tuple(c)] for c in owned + ghosts]
        # The map has the ghosts as well, so only ``rows`` keeps them from being written.
        flat = [np.ravel_multi_index((c[0] - low, c[1], c[2]), local.shape) for c in owned + ghosts]
        part = _Problem(dtype, local.shape, local, flat, storage)
        part.set(x=x[order], q=q[order], mass=mass[order], y=np.full(len(order), 7.0))
        got = part.apply(h, periodic, mass=part.mass, mass_scale=0.75, rows=len(owned))
        np.testing.assert_allclose(got[:len(owned)], expected[order[:len(owned)]], rtol=0, atol=tolerance)
        np.testing.assert_array_equal(got[len(owned):], 7.0)


@test_utils.test(arch=BOTH, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("storage", ["separate", "interleaved"])
def test_large_coefficients(dtype, storage):
    """``q`` near the largest number: no link of a cell with itself, and the mean of two ``q`` does not overflow."""
    top = 2.0 ** (127 if dtype == ti.f32 else 1023)
    single = _Problem(dtype, (1, 1), [0], [0], storage)
    single.set(x=[3], q=[top])
    np.testing.assert_array_equal(single.apply((1, 1), (True, True)), [0])
    for periodic in (False, True):
        pair = _Problem(dtype, (2, 1), [0, 1], [0, 1], storage)
        pair.set(x=[3, 3], q=[top, top])
        np.testing.assert_array_equal(pair.apply((1, 1), (periodic, True)), [0, 0])
        pair.set(x=[0.5, 0.25])
        # One or two links of 2^top / 4 each.
        link = top / 4 * (1 + periodic)
        np.testing.assert_array_equal(pair.apply((1, 1), (periodic, True)), [link, -link])


@test_utils.test(arch=BOTH)
def test_repeated_calls():
    """A repeated call takes the numbers, flags and field values of that call."""
    p = _Problem(ti.f64, (3, 1), [0, 1, 2], [0, 1, 2])
    p.set(x=[1, 2, 4], q=[1, 1, 1], mass=[1, 1, 1], y=[0, 0, 0])
    walls, ring = (False, False), (True, False)
    for _ in range(2):
        np.testing.assert_array_equal(p.apply((1, 1), walls), [-1, -1, 2])
        np.testing.assert_array_equal(p.apply((0.5, 1), walls), [-4, -4, 8])
        np.testing.assert_array_equal(p.apply((1, 1), ring), [-4, -1, 5])
        np.testing.assert_array_equal(p.apply((1, 1), walls, mass=p.mass), [0, 1, 6])
        np.testing.assert_array_equal(p.apply((1, 1), walls, mass=p.mass, mass_scale=2), [1, 3, 10])
        np.testing.assert_array_equal(p.apply((1, 1), walls, add=True), [0, 2, 12])
        np.testing.assert_array_equal(p.apply((1, 1), walls, rows=1), [-1, 2, 12])
        np.testing.assert_array_equal(p.apply((1, 1), walls, rows=0, add=True), [-1, 2, 12])
    p.set(x=[2, 4, 8])
    np.testing.assert_array_equal(p.apply((1, 1), walls), [-2, -2, 4])


@test_utils.test(arch=ti.cpu)
def test_mass_scale_is_rounded_once():
    """``mass_scale mass`` in f64, then f32: a scale rounded to f32 first gives another last digit."""
    p = _Problem(ti.f32, (1, 1), [0], [0])
    rng = np.random.default_rng(79)
    masses = rng.uniform(1, 2, size=200).astype(np.float32)
    scale = 2 * (1 - 1e-3)
    p.set(q=[0], x=[1])
    for m in masses[:20]:
        p.set(mass=[m])
        assert p.apply((1, 1), (False, False), mass=p.mass, mass_scale=scale)[0] == np.float32(scale * float(m))
    assert np.any(np.float32(scale) * masses != (scale * masses.astype(float)).astype(np.float32))


@test_utils.test(arch=ti.cpu)
def test_refused_fields():
    p = _Problem(ti.f32, (2, 2), [0, 1, 2, 3], [0, 1, 2, 3])
    good = dict(y=p.y, x=p.x, q=p.q, cell_to_dof=p.cell_to_dof, dof_to_cell=p.dof_to_cell, mass=p.mass)
    short, wide = ti.field(ti.f32, shape=3), ti.field(ti.f64, shape=4)
    bad = [(role, field) for role in ("y", "x", "q", "mass") for field in
           (short, wide, ti.field(ti.f32, shape=(2, 2)), ti.field(ti.f32, shape=4, offset=1),
            ti.Vector.field(2, ti.f32, shape=4), ti.field(ti.i32, shape=4), np.zeros(4, np.float32))]
    bad += [("x", p.y), ("q", p.y), ("mass", p.y)]
    bad += [("cell_to_dof", ti.field(ti.i32, shape=4)), ("cell_to_dof", ti.field(ti.i32, shape=(2, 2, 1))),
            ("cell_to_dof", ti.field(ti.f32, shape=(2, 2))), ("cell_to_dof", ti.field(ti.i32, shape=(2, 2), offset=(1, 0))),
            ("dof_to_cell", ti.field(ti.i64, shape=4)), ("dof_to_cell", ti.field(ti.i32, shape=(4, 1)))]
    for role, field in bad:
        with pytest.raises(la.FieldLayoutError):
            gd.compact_diffusion_into(**{**good, role: field}, h=(1, 1), periodic=(False, False))
    with pytest.raises(la.FieldLayoutError):
        gd.compact_diffusion_into(**good, h=(1, 1), periodic=(False, False), rows=5)


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("options", [
    dict(h=(1,)), dict(h=(1, 1, 1)), dict(periodic=(True,)), dict(h=(1, 0)), dict(h=(1, -1)), dict(h=(1, float("nan"))),
    dict(h=(1, float("inf"))), dict(h=(1, 1e-30)), dict(h=(1, 1e30)), dict(mass_scale=float("nan")),
    dict(mass_scale=2.0, mass=None), dict(rows=-1)])
def test_refused_numbers(options):
    p = _Problem(ti.f32, (2, 2), [0, 1, 2, 3], [0, 1, 2, 3])
    with pytest.raises(ValueError):
        gd.compact_diffusion_into(p.y, p.x, p.q, p.cell_to_dof, p.dof_to_cell,
                                  **{**dict(h=(1, 1), periodic=(False, False), mass=p.mass), **options})
