"""Predicate counts of a status field with maxima of residual fields."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import linalg as la
from tests import test_utils

COMPARE = {"eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal, "gt": np.greater,
           "ge": np.greater_equal}


def _fields(dtype, shape, codes, values):
    fp = np.float64 if dtype == ti.f64 else np.float32
    status = ti.field(ti.i32, shape=shape)
    status.from_numpy(codes.astype(np.int32))
    residuals = [ti.field(dtype, shape=shape) for _ in values]
    for field, data in zip(residuals, values):
        field.from_numpy(data.astype(fp))
    return status, residuals


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("shape", [(1,), (37,), (5, 4, 3)])
def test_counts_and_maxima(dtype, shape):
    fp = np.float64 if dtype == ti.f64 else np.float32
    rng = np.random.default_rng(85 + len(shape))
    codes = rng.integers(-1, 5, shape)
    values = [rng.uniform(0, 4, shape), -rng.uniform(0, 9, shape), rng.uniform(0, 1e-3, shape),
              rng.uniform(0, 1, shape)]
    status, residuals = _fields(dtype, shape, codes, values)
    for used in (4, 2, 1):
        predicates = (("ne", 0), ("ge", 2), ("eq", -1), ("lt", 3))[:used]
        counts = ti.field(ti.i32, shape=used)
        maxima = ti.field(dtype, shape=used)
        counts.fill(-7)
        maxima.fill(-7)
        la.status_stats_into(counts, maxima, status, residuals[:used], predicates=predicates)
        assert counts.to_numpy().tolist() == [int(COMPARE[op](codes, value).sum()) for op, value in predicates]
        expected = [np.abs(v.astype(fp)).max() for v in values[:used]]
        assert maxima.to_numpy().tolist() == expected
    # Counts alone, with the remaining comparisons.
    counts = ti.field(ti.i32, shape=2)
    la.status_stats_into(counts, None, status, predicates=(("le", 1), ("gt", 1)))
    assert counts.to_numpy().tolist() == [int((codes <= 1).sum()), int((codes > 1).sum())]
    assert counts.to_numpy().sum() == codes.size


def _mask_and_nonfinite():
    codes = np.array([0, 3, 1, 0, 2, 0])
    values = np.array([0.5, np.nan, 2.0, np.inf, 1.0, 0.25])
    chosen = np.array([1, 0, 1, 0, 1, 0])
    status, (residual,) = _fields(ti.f64, 6, codes, [values])
    mask = ti.field(ti.i32, shape=6)
    counts = ti.field(ti.i32, shape=2)
    maxima = ti.field(ti.f64, shape=1)
    predicates = (("ne", 0), ("ge", 2))
    la.status_stats_into(counts, maxima, status, [residual], predicates=predicates)
    assert counts.to_numpy().tolist() == [3, 2] and np.isnan(maxima[0])
    mask.from_numpy(chosen.astype(np.int32))
    la.status_stats_into(counts, maxima, status, [residual], predicates=predicates, mask=mask)
    assert counts.to_numpy().tolist() == [2, 1] and maxima[0] == 2.0
    mask.from_numpy((1 - chosen).astype(np.int32))
    la.status_stats_into(counts, maxima, status, [residual], predicates=predicates, mask=mask)
    assert counts.to_numpy().tolist() == [1, 1] and np.isnan(maxima[0])
    mask.fill(0)
    la.status_stats_into(counts, maxima, status, [residual], predicates=predicates, mask=mask)
    assert counts.to_numpy().tolist() == [0, 0] and maxima[0] == 0.0
    values[1] = 7.0
    residual.from_numpy(values)
    mask.fill(1)
    la.status_stats_into(counts, maxima, status, [residual], predicates=predicates, mask=mask)
    assert maxima[0] == np.inf


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("used", [0, 1, 10, 16])
def test_padded_tail_through_the_mask(dtype, used):
    """Storage of 16 entries with ``used`` in use; the tail holds stale codes and non-finite values."""
    fp = np.float64 if dtype == ti.f64 else np.float32
    rng = np.random.default_rng(850 + used)
    codes = rng.integers(0, 4, 16)
    traction, kinematics = rng.uniform(0, 3, 16), rng.uniform(0, 1e-3, 16)
    codes[used:] = 3
    traction[used:] = np.nan
    kinematics[used:] = np.inf
    status, residuals = _fields(dtype, 16, codes, [traction, kinematics])
    mask = ti.field(ti.i32, shape=16)
    mask.from_numpy((np.arange(16) < used).astype(np.int32))
    counts = ti.field(ti.i32, shape=2)
    maxima = ti.field(dtype, shape=2)
    predicates = (("ne", 0), ("ge", 2))
    la.status_stats_into(counts, maxima, status, residuals, predicates=predicates, mask=mask)
    # What a loop over the first ``used`` entries gives, with maxima started at zero.
    head = codes[:used]
    assert counts.to_numpy().tolist() == [int((head != 0).sum()), int((head >= 2).sum())]
    want = [max([0.0] + values[:used].astype(fp).tolist()) for values in (traction, kinematics)]
    assert maxima.to_numpy().tolist() == want
    if used < 16:
        # Without the mask the tail is taken: its codes are counted and its NaN and infinity reported.
        la.status_stats_into(counts, maxima, status, residuals, predicates=predicates)
        assert counts.to_numpy().tolist() == [int((codes != 0).sum()), int((codes >= 2).sum())]
        assert np.isnan(maxima[0]) and maxima[1] == np.inf


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_mask_and_nonfinite():
    _mask_and_nonfinite()


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
def test_mask_and_nonfinite_fast_math():
    _mask_and_nonfinite()


@test_utils.test(arch=ti.cpu)
def test_operand_errors():
    status = ti.field(ti.i32, shape=4)
    wide = ti.field(ti.i64, shape=4)
    r32, other = ti.field(ti.f32, shape=4), ti.field(ti.f32, shape=5)
    r64 = ti.field(ti.f64, shape=4)
    counts, pair = ti.field(ti.i32, shape=1), ti.field(ti.i32, shape=2)
    maxima = ti.field(ti.f32, shape=1)
    one = (("ne", 0),)
    for predicates in ((), (("ne", 0),)*5, (("is", 0),), (("ne", 0.5),), (("ne", True),), (("ne", 2**31),)):
        with pytest.raises(ValueError):
            la.status_stats_into(counts, None, status, predicates=predicates)
    for args, kwargs in (
        ((counts, None, wide), {}),
        ((pair, None, status), {}),
        ((counts, maxima, status), {}),
        ((counts, None, status, [r32]), {}),
        ((counts, maxima, status, [other]), {}),
        ((counts, maxima, status, [r64]), {}),
        ((counts, ti.field(ti.f32, shape=2), status, [r32, r64]), {}),
        ((counts, maxima, status, [r32]), {"mask": ti.field(ti.i32, shape=3)}),
        ((status, None, status), {}),
    ):
        with pytest.raises(la.FieldLayoutError):
            la.status_stats_into(*args, predicates=one, **kwargs)
