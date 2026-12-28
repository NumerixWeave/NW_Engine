# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.linalg.box_natural_map_into against rational references, and its report of invalid entries."""

from fractions import Fraction

import numpy as np
import pytest

import taichi as ti
from taichi.nw import linalg as la
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases

DTYPES = [ti.f32, ti.f64]
BOTH = [ti.cpu, ti.cuda]
EPS = 2.0**-52
BOUND = 4
ROLES = ("x", "g", "rhs", "anchor", "lo", "hi")


def _np(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


def _fields(dtype, shape, storage="separate"):
    if storage == "separate":
        return {role: ti.field(dtype, shape=shape) for role in ROLES}
    fields = {role: ti.field(dtype) for role in ROLES}
    ti.root.dense(ti.i, shape).place(*fields.values())
    return fields


def _set(dtype, fields, **values):
    for role, value in values.items():
        fields[role].from_numpy(np.broadcast_to(np.asarray(value, _np(dtype)), fields[role].shape).copy())


def _exact(dtype, x, g, rhs, anchor, lo, hi, scale, c):
    """Exact map of the numbers the fields hold, and the scale of its error."""
    x, g, rhs, anchor, lo, hi = (Fraction(float(_np(dtype)(v))) for v in (x, g, rhs, anchor, lo, hi))
    scale, c = Fraction(scale), Fraction(c)
    n = x - min(max(x - scale * (g - rhs - c * (x - anchor)), lo), hi)
    return n, abs(n) + scale * (abs(g) + abs(rhs) + c * abs(x) + c * abs(anchor))


def _values(dtype, storage):
    for case in cases("box_natural_map_into"):
        q = {k: np.array(v, float).ravel() for k, v in case["inputs"].items()}
        scale, c = float(q.pop("scale")[0]), float(q.pop("c")[0])
        count = len(q["x"])
        f = _fields(dtype, count, storage)
        _set(dtype, f, **q)
        out = ti.field(ti.f64, shape=8)
        out.fill(7.0)
        la.box_natural_map_into(out, f["x"], f["g"], scale, f["lo"], f["hi"], rhs=f["rhs"], proximal=(c, f["anchor"]))
        got = out.to_numpy()
        assert got[2] == got[5] == 0 and np.all(got[6:] == 7)
        for first, factor, key in ((0, 0.0, "entries"), (3, c, "proximal_entries")):
            rows = [_exact(dtype, *(q[role][i] for role in ROLES), scale, factor) for i in range(count)]
            bounds = [BOUND * EPS * float(size) for _, size in rows]
            assert abs(got[first] - float(max(abs(n) for n, _ in rows))) <= max(bounds)
            squares = float(sum(n * n for n, _ in rows))
            slack = sum(b * (2 * abs(float(n)) + b) for b, (n, _) in zip(bounds, rows))
            assert abs(got[first + 1] - squares) <= slack + count * EPS * squares
            # The fixture is the same problem before its operands are rounded to the dtype.
            reference = np.array(case["expected"][key], float).ravel()
            np.testing.assert_allclose([float(n) for n, _ in rows], reference, rtol=0,
                                       atol=64 * float(np.finfo(_np(dtype)).eps))
            np.testing.assert_allclose(got[first:first + 2], np.array(case["expected"]["values"], float)[first:first + 2],
                                       rtol=0, atol=2e4 * float(np.finfo(_np(dtype)).eps))


@test_utils.test(arch=BOTH, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("storage", ["separate", "shared"])
def test_rational_values(dtype, storage):
    _values(dtype, storage)


@test_utils.test(arch=BOTH, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("storage", ["separate", "shared"])
def test_rational_values_fast_math(dtype, storage):
    _values(dtype, storage)


def _single_entries(dtype):
    """One entry at a time, each map and its square against the exact value."""
    rng = np.random.default_rng(83)
    f = _fields(dtype, 1)
    out = ti.field(ti.f64, shape=6)
    for _ in range(40):
        q = {role: _np(dtype)(rng.normal()) for role in ROLES}
        q["lo"], q["hi"] = min(q["lo"], q["hi"]), max(q["lo"], q["hi"])
        scale, c = float(10 ** rng.uniform(-3, 3)), float(10 ** rng.uniform(-3, 3))
        _set(dtype, f, **q)
        la.box_natural_map_into(out, f["x"], f["g"], scale, f["lo"], f["hi"], rhs=f["rhs"], proximal=(c, f["anchor"]))
        got = out.to_numpy()
        for first, factor in ((0, 0.0), (3, c)):
            n, size = _exact(dtype, *(q[role] for role in ROLES), scale, factor)
            assert abs(Fraction(float(got[first])) - abs(n)) <= BOUND * Fraction(EPS) * size
            assert abs(got[first + 1] - got[first] ** 2) <= EPS * got[first] ** 2


@test_utils.test(arch=BOTH, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_error_bound(dtype):
    _single_entries(dtype)


@test_utils.test(arch=BOTH, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_error_bound_fast_math(dtype):
    _single_entries(dtype)


def _small_steps(dtype):
    """A step far below the last digit of ``x`` is not lost, and vanishes only at the bound it points to."""
    x, g = (ti.field(dtype, shape=1) for _ in range(2))
    out = ti.field(ti.f64, shape=3)
    step = 2.0**-55
    for at, r, n in ((1, step, step), (1, -step, step), (2, step, step), (2, -step, 0), (0, step, 0), (0, -step, step),
                     (0, 0, 0), (1, 0, 0), (2, 0, 0), (3, -step, 1), (-1, step, 1)):
        x.fill(at)
        g.fill(r)
        la.box_natural_map_into(out, x, g, 1.0, 0.0, 2.0)
        np.testing.assert_array_equal(out.to_numpy(), [n, n * n, 0], err_msg=str((at, r)))
    # With lo > hi an entry on hi gives zero whatever its residual.
    x.fill(1)
    g.fill(1)
    la.box_natural_map_into(out, x, g, 1.0, 2.0, 1.0)
    np.testing.assert_array_equal(out.to_numpy(), [0, 0, 0])
    # A map that f64 holds and f32 does not: only an f64 out shows it.
    g.fill(2.0**-126)
    la.box_natural_map_into(out, x, g, 2.0**-50, 0.0, 2.0)
    np.testing.assert_array_equal(out.to_numpy(), [2.0**-176, 2.0**-352, 0])
    if dtype == ti.f32:
        narrow = ti.field(ti.f32, shape=3)
        la.box_natural_map_into(narrow, x, g, 2.0**-50, 0.0, 2.0)
        np.testing.assert_array_equal(narrow.to_numpy(), [0, 0, 0])


@test_utils.test(arch=BOTH, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_small_steps(dtype):
    _small_steps(dtype)


@test_utils.test(arch=BOTH, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_small_steps_fast_math(dtype):
    _small_steps(dtype)


def _invalid(dtype, storage):
    count = 40
    f = _fields(dtype, count, storage)
    good = dict(x=0.5, g=0.25, rhs=0.0, anchor=0.25, lo=0.0, hi=1.0)
    out = ti.field(dtype, shape=6)

    def launch(scale=1.0, **values):
        _set(dtype, f, **{**good, **values})
        la.box_natural_map_into(out, f["x"], f["g"], scale, f["lo"], f["hi"], rhs=f["rhs"], proximal=(2.0, f["anchor"]))
        return out.to_numpy()

    def changed(value, base, entries):
        column = np.full(count, base)
        column[entries] = value
        return column

    # n = 0.25; without the proximal term r = 0.25 - 2 (0.5 - 0.25) = -0.25 and n = -0.25.
    np.testing.assert_array_equal(launch(), [0.25, count / 16, 0, 0.25, count / 16, 0])
    # A NaN residual at the lower bound: clipping drops the NaN and returns lo = x, so n would be 0.
    # Away from the bound it returns lo as well, and n would be 0.5, finite and wrong.
    for x in (0.0, 0.5):
        got = launch(x=x, g=np.nan)
        assert np.all(np.isnan(got[[0, 1, 3, 4]])) and got[2] == got[5] == count, x
        for value in (np.nan, np.inf, -np.inf):
            got = launch(x=x, g=changed(value, 0.25, [7]))
            assert np.all(np.isnan(got[[0, 1, 3, 4]])) and got[2] == got[5] == 1, (x, value)
    # One operand at a time; anchor belongs to the second triple only.
    for role in ROLES:
        for value in (np.nan, np.inf, -np.inf):
            got = launch(**{role: changed(value, good[role], [0, 11, count - 1])})
            assert np.all(np.isnan(got[3:5])) and got[5] == 3, (role, value)
            if role == "anchor":
                np.testing.assert_array_equal(got[:3], [0.25, count / 16, 0])
            else:
                assert np.all(np.isnan(got[:2])) and got[2] == 3, (role, value)
    # The next launch starts afresh.
    np.testing.assert_array_equal(launch(), [0.25, count / 16, 0, 0.25, count / 16, 0])
    # scale r overflows from finite operands; clipping would return a bound.
    got = launch(scale=1e300, g=changed(1e30, 0.25, [3]), rhs=0.0)
    assert np.all(np.isnan(got[:2])) and got[2] == 1


@test_utils.test(arch=BOTH, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("storage", ["separate", "shared"])
def test_invalid_entries(dtype, storage):
    _invalid(dtype, storage)


@test_utils.test(arch=BOTH, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("storage", ["separate", "shared"])
def test_invalid_entries_fast_math(dtype, storage):
    _invalid(dtype, storage)


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("dtype", DTYPES)
def test_optional_operands(dtype):
    """Bounds as numbers or fields, without rhs, on a grid with an index offset; repeated calls take new numbers."""
    shape, offset = (3, 4, 2), (1, -2, 5)
    rng = np.random.default_rng(89)
    x, g, upper = (ti.field(dtype, shape=shape, offset=offset) for _ in range(3))
    # Multiples of 1/16, so that every value below is exact.
    a, b, u = (rng.integers(-32, 32, size=shape) / 16 for _ in range(3))
    for f, v in ((x, a), (g, b), (upper, u)):
        f.from_numpy(v.astype(_np(dtype)))
    out = ti.field(ti.f64, shape=3)
    for _ in range(2):
        for scale, lo, hi in ((1.0, -1.0, 1.0), (0.5, -0.5, 1.0), (0.5, -2.0, 0.25)):
            la.box_natural_map_into(out, x, g, scale, lo, hi)
            n = a - np.minimum(np.maximum(a - scale * b, lo), hi)
            np.testing.assert_array_equal(out.to_numpy(), [np.abs(n).max(), np.sum(n * n), 0])
            la.box_natural_map_into(out, x, g, scale, lo, upper)
            n = a - np.minimum(np.maximum(a - scale * b, lo), u)
            np.testing.assert_array_equal(out.to_numpy(), [np.abs(n).max(), np.sum(n * n), 0])


@test_utils.test(arch=BOTH)
@pytest.mark.parametrize("dtype", DTYPES)
def test_number_bound_in_the_dtype(dtype):
    """An entry equal to its bound is on it, although 0.1 is another number in f32."""
    x, g = (ti.field(dtype, shape=1) for _ in range(2))
    out = ti.field(ti.f64, shape=3)
    # Not x.fill(0.1): a Python number enters a kernel as the default f32 before it reaches an f64 field.
    x.from_numpy(np.array([0.1], _np(dtype)))
    g.fill(1.0)
    la.box_natural_map_into(out, x, g, 1.0, 0.1, 1.0)
    np.testing.assert_array_equal(out.to_numpy(), [0, 0, 0])


@test_utils.test(arch=ti.cpu)
def test_refused_fields():
    f = _fields(ti.f64, 4)
    out = ti.field(ti.f64, shape=6)

    def call(**changes):
        p = {**f, "out": out, **changes}
        la.box_natural_map_into(p["out"], p["x"], p["g"], 1.0, p["lo"], p["hi"], rhs=p["rhs"],
                                proximal=(1.0, p["anchor"]))

    call()
    wrong = (ti.field(ti.f64, shape=5), ti.field(ti.f64, shape=(4, 1)), ti.field(ti.f64, shape=4, offset=1),
             ti.field(ti.f32, shape=4), ti.field(ti.i32, shape=4), ti.Vector.field(2, ti.f64, shape=4))
    for role in ROLES:
        for field in wrong:
            with pytest.raises(la.FieldLayoutError):
                call(**{role: field})
        long = ti.field(ti.f64, shape=4)
        with pytest.raises(la.FieldLayoutError):
            la.box_natural_map_into(long, **{**dict(x=f["x"], g=f["g"], scale=1.0, lo=0.0, hi=1.0),
                                             **({role: long} if role != "anchor" else dict(proximal=(1.0, long)))})
    for field in (ti.field(ti.f64, shape=5), ti.field(ti.f64, shape=(6, 1)), ti.field(ti.f64, shape=6, offset=1),
                  ti.field(ti.f32, shape=6), ti.field(ti.i32, shape=6), ti.Vector.field(2, ti.f64, shape=6)):
        with pytest.raises(la.FieldLayoutError):
            call(out=field)
    with pytest.raises(la.FieldLayoutError):
        la.box_natural_map_into(out, f["x"], None, 1.0, 0.0, 1.0)


@test_utils.test(arch=ti.cpu)
def test_refused_numbers():
    x, g, out = ti.field(ti.f32, shape=2), ti.field(ti.f32, shape=2), ti.field(ti.f32, shape=6)
    nan, inf = float("nan"), float("inf")
    # The second round repeats the checks on a kept launch.
    for _ in range(2):
        for scale in (0.0, -1.0, nan, inf):
            with pytest.raises(ValueError):
                la.box_natural_map_into(out, x, g, scale, 0.0, 1.0)
        for lo, hi in ((nan, 1.0), (-inf, 1.0), (0.0, inf), (0.0, 1e39), (-1e39, 0.0)):
            with pytest.raises(ValueError):
                la.box_natural_map_into(out, x, g, 1.0, lo, hi)
        for c in (-1.0, nan, inf):
            with pytest.raises(ValueError):
                la.box_natural_map_into(out, x, g, 1.0, 0.0, 1.0, proximal=(c, x))
        with pytest.raises(ValueError):
            la.box_natural_map_into(out, x, g, 1.0, 0.0, 1.0, proximal=(1.0, None))
        la.box_natural_map_into(out, x, g, 1.0, 0.0, 1.0)
