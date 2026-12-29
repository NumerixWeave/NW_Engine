# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Transpose-pair averaging on a fixed sparse pattern."""

import os
import weakref

import numpy as np
import pytest

import taichi as ti
from taichi._snode.fields_builder import FieldsBuilder
from taichi.lang import impl, runtime_ops
from taichi.nw import sparse
from tests import test_utils
from tests.python.test_nw_sparse_fields import _operand

average = sparse.symmetric_average_into


def _buf(data, dtype=np.int32, field=False):
    return _operand(np.asarray(data, dtype), field)


def _exercise(dtype, width, field, fast):
    limit = np.finfo(dtype).max
    slots = np.array([0, 4, 5, 3, 1, 2], width)
    src = _buf([-0.0, 3, 0, limit, 6, -1], dtype, field)
    dst = _buf([-93] * 6, dtype, field)
    perm = _buf(slots, width, field)
    status = _buf(-1, field=field)
    args = (dst, src, perm, status)
    assert average(*args, local_shape=(3, 3)) is None
    assert status[None] == 0
    result = dst.to_numpy()
    expected = np.array([-0.0, 4.5, -0.5, limit, 4.5, -0.5], dtype)
    assert result.tobytes() == expected.tobytes()
    assert result.tobytes() == result[slots].tobytes()

    # Each partition receives the other's values and writes only its own rows.
    labels = np.array([0, 0, 0, 1, 1, 2], np.int32)
    rows = _buf(labels, field=field)
    for flags in ([1, 0, 0], [0, 1, 1]):
        mask = _buf(flags, field=field)
        dst.fill(-93)
        average(*args, local_shape=(3, 3), row_mask=mask, slot_row=rows, chain=True)
        assert status[None] == 0
        want = np.where(np.array(flags)[labels], expected, dtype(-93))
        assert dst.to_numpy().tobytes() == want.tobytes()

    for i, bad in [(0, np.nan), (1, np.inf), (4, -np.inf)]:
        data = np.ones(6, dtype)
        data[i] = bad
        src.from_numpy(data)
        average(*args, local_shape=(3, 3))
        assert status[None] == 2
    if not fast:
        src.from_numpy(np.full(6, limit, dtype))
        average(*args, local_shape=(3, 3))
        assert status[None] == 2


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
def test_fast():
    _exercise(np.float32, np.int64, False, True)
    _exercise(np.float64, np.int32, True, True)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_strict():
    _exercise(np.float32, np.int32, True, False)
    _exercise(np.float64, np.int64, False, False)


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_mask_and_chain():
    dst = _buf([-0.0, -5, 9], np.float32, True)
    src = _buf([2, np.nan, 7], np.float32)
    perm = _buf([1, 0, 2], field=True)
    status = _buf(-1)
    mask, rows = _buf([0, 0, 1]), _buf([0, 1, 2])
    kw = dict(local_shape=(3, 3), row_mask=mask, slot_row=rows)
    average(dst, src, perm, status, **kw)
    assert status[None] == 0
    assert dst.to_numpy().tobytes() == np.array([-0.0, -5, 7], np.float32).tobytes()
    mask[0] = 1
    average(dst, src, perm, status, **kw)
    assert status[None] == 2
    dst.fill(13)
    perm[0] = -1
    average(dst, src, perm, status, chain=True, **kw)
    assert status[None] == 2 and np.all(dst.to_numpy() == 13)
    average(dst, src, perm, status, **kw)
    assert status[None] == 22


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_invalid_plan():
    status = _buf(-1)
    dst = _buf([11, 12], np.float64)
    src = _buf([np.inf, 3], np.float64)
    mask, rows = _buf([1, 0]), _buf([0, 1])
    kw = dict(local_shape=(2, 2), row_mask=mask, slot_row=rows)
    for bad in (-1, -2, 2, 2**32 + 1):
        perm = _buf([0, bad], np.int64)
        average(dst, src, perm, status, **kw)
        assert status[None] == 22 and dst[1] == 12
        mask[0] = 0
        mask[1] = 1
        average(dst, src, perm, status, **kw)
        assert status[None] == 22 and dst[1] == 12
        mask[1] = 0
        average(dst, src, perm, status, **kw)
        assert status[None] == 22
        mask[0] = 1
    perm = _buf([1, 0])
    for bad in (-1, 2):
        rows[1] = bad
        average(dst, src, perm, status, **kw)
        assert status[None] == 22
    rows[1] = 1
    mask[1] = 2
    average(dst, src, perm, status, **kw)
    assert status[None] == 22
    average(None, None, None, status, local_shape=(2, 2), row_mask=mask)
    assert status[None] == 22
    average(None, None, None, status, local_shape=(0, 0))
    assert status[None] == 0


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_descriptors():
    status = _buf(-1)
    perm = _buf([0])
    for field in (False, True):
        dst = _buf([9], np.float32, field)
        src = _buf([2], np.float32, field)
        for values, slots, kw in [
            (dst, perm, {}), (_buf([1], np.float64), perm, {}), (None, perm, {}),
            (src, _buf([0, 1]), {}), (src, _buf([0], np.float32), {}),
            (src, perm, dict(row_mask=perm)), (src, perm, dict(slot_row=perm)),
            (src, perm, dict(row_mask=_buf([1, 1]), slot_row=perm)),
            (src, perm, dict(chain=1)),
        ]:
            with pytest.raises(ti.nw.linalg.FieldLayoutError):
                average(dst, values, slots, status, local_shape=(1, 1), **kw)
        with pytest.raises(OverflowError):
            average(dst, src, perm, status, local_shape=(2**31 - 2**24 + 1, 1))
        assert dst[0] == 9 and status[None] == -1


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_lifetime(tmp_path, monkeypatch):
    arch = ti.cuda if impl.current_cfg().arch == ti.cuda else ti.cpu
    monkeypatch.delenv("TI_OFFLINE_CACHE_FILE_PATH", raising=False)
    monkeypatch.delenv("TI_OFFLINE_CACHE", raising=False)
    ti.reset()
    for attempt in range(2):
        ti.init(arch=arch, enable_fallback=False, offline_cache=True, offline_cache_file_path=str(tmp_path))
        status = _buf(-1)
        src, dst, perm = _buf([1, 5], np.float32), _buf([-1, -1], np.float32), _buf([1, 0])
        single, diag, identity = _buf([9], np.float32), _buf([-1], np.float32), _buf([0])
        runtime = impl.get_runtime()
        average(dst, src, perm, status, local_shape=(2, 2))
        counts = runtime.get_num_compiled_functions(), len(FieldsBuilder._finalized_roots())
        with monkeypatch.context() as patch:
            patch.setattr(runtime, "sync", lambda: pytest.fail("unexpected sync"))
            patch.setattr(runtime_ops, "sync", lambda: pytest.fail("unexpected sync"))
            patch.setattr(sparse._Scalar, "__init__", lambda *a, **kw: pytest.fail("unexpected allocation"))
            for _ in range(5):
                average(diag, single, identity, status, local_shape=(1, 1))
                average(dst, src, perm, status, local_shape=(2, 2))
        ti.sync()
        assert counts == (runtime.get_num_compiled_functions(), len(FieldsBuilder._finalized_roots()))
        assert status[None] == 0 and diag[0] == 9 and dst[0] == dst[1] == 3
        refs = [weakref.ref(v) for v in (src, dst, perm, status, single, diag, identity)]
        del src, dst, perm, status, single, diag, identity
        assert all(ref() is None for ref in refs)
        ti.reset()
        files = set(tmp_path.rglob("*.tic"))
        assert files
        if attempt == 0:
            for path in files:
                os.utime(path, (1000000000, 1000000000))
            cold = {path: path.stat().st_mtime_ns for path in files}
        else:
            assert {path: path.stat().st_mtime_ns for path in files} == cold


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_ad_rejection():
    x = ti.field(ti.f32, shape=(), needs_grad=True, needs_dual=True)
    y = ti.field(ti.f32, shape=(), needs_grad=True, needs_dual=True)
    args = (_buf([9], np.float32), _buf([3], np.float32), _buf([0]), _buf(-1))
    for context in (ti.ad.Tape(loss=y), ti.ad.FwdMode(loss=y, param=x)):
        with context:
            with pytest.raises(ti.TaichiSyntaxError, match="differentiation"):
                average(*args, local_shape=(1, 1))


@test_utils.test(arch=ti.vulkan)
def test_backend_rejection():
    with pytest.raises(ti.TaichiSyntaxError, match="CPU or CUDA"):
        average(None, None, None, _buf(-1), local_shape=(0, 0))


@test_utils.test(arch=ti.cpu)
def test_no_program():
    ti.reset()
    with pytest.raises(ti.nw.linalg.FieldLayoutError, match="live program"):
        average(None, None, None, None, local_shape=(0, 0))


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True, cfg_optimization=False, advanced_optimization=False)
def test_unoptimized():
    _exercise(np.float32, np.int64, True, True)


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_partition_merge():
    data = np.array([[1, 2, 3], [6, 5, 7], [9, 11, 4]], np.float64)
    transpose = np.arange(9, dtype=np.int64).reshape(3, 3).T.flatten()
    full = _buf(np.zeros(9), np.float64)
    src, slots, status = _buf(data.ravel(), np.float64), _buf(transpose, np.int64), _buf(-1)
    average(full, src, slots, status, local_shape=(3, 3))
    assert status[None] == 0
    expected = full.to_numpy().reshape(3, 3)
    np.testing.assert_array_equal(expected, (data + data.T) / 2)

    merged = np.full_like(data, -93)
    for order, owned in [([0, 1, 2], 1), ([2, 1, 0], 2)]:
        # Owned rows precede exchanged ghost rows in each local numbering.
        local = data[np.ix_(order, order)]
        values = _operand(local[None], True, "matrix")
        out = _operand(np.full_like(local[None], -93), True, "matrix")
        perm = _buf(transpose, np.int64, True)
        mask = _buf(np.arange(3) < owned)
        rows = _buf(np.repeat(np.arange(3), 3))
        code = _buf(-1)
        average(out, values, perm, code, local_shape=(3, 3), row_mask=mask, slot_row=rows)
        assert code[None] == 0
        result = out.to_numpy()[0]
        assert np.all(result[owned:] == -93)
        merged[np.ix_(order[:owned], order)] = result[:owned]
    assert merged.tobytes() == expected.tobytes()
