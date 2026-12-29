# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Bitwise checks for gathered scalar lanes."""

import sys

import numpy as np
import pytest

import taichi as ti
from taichi.lang import impl
from tests import test_utils


# Source of truth: tidist.transport.allreduce.fold_in_work_dtype.
def _reference(rows, op):
    floating = rows.dtype.kind == "f"
    with np.errstate(invalid="ignore"):
        work = rows.astype(np.float64 if floating else np.int64)
    acc = work[0].copy()
    nan = np.isnan(acc)
    with np.errstate(invalid="ignore", over="ignore"):
        for row in work[1:]:
            if op == "sum":
                acc = acc + row
            elif op == "or":
                acc = acc | row
            else:
                acc = np.where(row < acc if op == "min" else row > acc, row, acc)
                nan |= np.isnan(row)
        result = acc.astype(rows.dtype)
        if floating:
            result[np.isnan(result) if op == "sum" else nan] = rows.dtype.type(np.nan)
        return result


def _cases(dt, r, k):
    rows = np.arange(r * k, dtype=dt).reshape(r, k) - 4
    if rows.dtype.kind == "f":
        rows[:, 0] = np.resize([2**54, -2**54, 1.0], r)
        yield rows.copy()
        for first in (0.0, -0.0, np.inf, -np.inf):
            rows[:] = -first
            rows[0] = first
            yield rows.copy()
        rows.fill(1)
        rows[1:] = 2**-24
        yield rows.copy()
        if dt == np.float32 and r >= 3:
            m = np.finfo(dt).max
            rows.fill(0)
            rows[:3] = np.array([m, m, -m], dtype=dt)[:, None]
            yield rows.copy()
            rows[2] = 0
            yield rows.copy()
        if dt == np.float32:
            for bits in (0x7F800001, 0xFFC00123):
                rows.fill(1)
                rows.view(np.uint32)[-1] = bits
                yield rows.copy()
        for rank in range(r):
            rows.fill(2)
            rows[rank] = -np.nan
            yield rows.copy()
    else:
        rows[:, 0] = 1
        rows[0, 0] = np.iinfo(dt).max
        yield rows


def test_reference_matches_tidist():
    host = pytest.importorskip("tidist.transport.allreduce")
    assert set(host.ALLREDUCE_OPS) == {"sum", "min", "max", "or"}
    with np.errstate(invalid="ignore", over="ignore"):
        for dt in (np.float32, np.float64, np.int32, np.int64):
            for rows in _cases(dt, 8, 7):
                for op in host.ALLREDUCE_OPS:
                    if op == "or" and rows.dtype.kind == "f":
                        continue
                    assert _reference(rows, op).tobytes() == host.fold_in_work_dtype(rows, op).tobytes()


def _subnormal_cases(dt, arch):
    # Use integer encodings so the host thread's FP mode cannot change the oracle.
    uint, fraction = (np.uint32, 23) if dt == np.float32 else (np.uint64, 52)
    sign = 1 << (np.dtype(dt).itemsize * 8 - 1)
    normal = 1 << fraction
    # First two lanes test subnormal inputs. The last two subtract adjacent
    # normal values to produce the smallest subnormal of each sign.
    rows = np.array([
        [1, sign + 1, normal + 1, sign + normal + 1],
        [normal, sign + normal, sign + normal, normal],
    ], dtype=uint)
    # On arm64 the CPU threads flush subnormals on Linux and keep them on macOS.
    flush_inputs = (arch == ti.arm64 and sys.platform != "darwin") or (arch == ti.cuda and dt == np.float32)
    first = normal if flush_inputs else normal + 1
    last = 0 if flush_inputs or arch == ti.x64 else 1
    expected = {
        "sum": [first, sign + first, last, sign + last],
        "min": [1, sign + normal, sign + normal, sign + normal + 1],
        "max": [normal, sign + 1, normal + 1, normal],
    }
    for op, bits in expected.items():
        yield rows.view(dt), op, np.array(bits, dtype=uint)


def _exercise():
    la = ti.nw.linalg
    for dt, dtype in [(np.float32, ti.f32), (np.float64, ti.f64), (np.int32, ti.i32), (np.int64, ti.i64)]:
        ops = ["sum", "min", "max"]
        if np.dtype(dt).kind == "i":
            ops.append("or")
        else:
            src = ti.ndarray(dtype, shape=(2, 4))
            dst = ti.ndarray(dtype, shape=4)
            for rows, op, bits in _subnormal_cases(dt, impl.current_cfg().arch):
                src.from_numpy(rows)
                dst.fill(37)
                la.fold_ranks_into(dst, src, ranks=2, lanes=4, op=op)
                assert dst.to_numpy().tobytes() == bits.tobytes(), (dt, op)
        for r in range(1, 9):
            for k in (1, 7, 128):
                src = ti.ndarray(dtype, shape=(r, k) if r % 2 else r * k)
                dst = ti.ndarray(dtype, shape=k + 2)
                tail = np.full(2, 37, dtype=dt)
                for rows in _cases(dt, r, k):
                    src.from_numpy(rows.reshape(src.shape))
                    for op in ops:
                        dst.fill(37)
                        la.fold_ranks_into(dst, src, ranks=r, lanes=k, op=op)
                        expected = np.concatenate((_reference(rows, op), tail))
                        assert dst.to_numpy().tobytes() == expected.tobytes(), (dt, op, r, k)
        for op in ops:
            assert len(la._rank_kernel(dtype, op)._primal.compiled_kernels) == 1


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
def test_fold_fast():
    _exercise()


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_fold_strict():
    _exercise()


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_fold_storage():
    src = ti.field(ti.i32, shape=(2, 3))
    dst = ti.field(ti.i32, shape=4)
    src.fill(3)
    dst.fill(7)
    for a in (src, ti.nw.device_buffer(src)):
        for b in (dst, ti.nw.device_buffer(dst)):
            dst.fill(7)
            ti.nw.linalg.fold_ranks_into(b, a, ranks=2, lanes=3)
            assert dst.to_numpy().tobytes() == np.array([6, 6, 6, 7], np.int32).tobytes()


@test_utils.test(arch=ti.cpu)
def test_fold_validation():
    fold = ti.nw.linalg.fold_ranks_into
    rows = np.ones((2, 3), np.float32)
    out = np.zeros(3, np.float32)
    fold(out, rows, ranks=2, lanes=3)
    assert out.tobytes() == (rows[0] * 2).tobytes()
    for r, k in [(0, 3), (2, 0), (2, 129), (True, 3), (1, 3), (2, 2)]:
        with pytest.raises(ti.nw.linalg.FieldLayoutError):
            fold(out, rows, ranks=r, lanes=k)
    for bad in (out[:2], rows[0], out.astype(np.float64), out.reshape(1, 3)):
        with pytest.raises(ti.nw.linalg.FieldLayoutError):
            fold(bad, rows, ranks=2, lanes=3)
    with pytest.raises(ti.nw.linalg.FieldLayoutError):
        fold(out.astype(np.int32), rows.astype(np.int32), ranks=2, lanes=3, op="and")
    for op in ("and", "or", "bad"):
        with pytest.raises(ti.nw.linalg.FieldLayoutError):
            fold(out, rows, ranks=2, lanes=3, op=op)


@test_utils.test(arch=ti.cpu)
def test_fold_torch():
    torch = pytest.importorskip("torch")
    out = torch.zeros(3)
    ti.nw.linalg.fold_ranks_into(out, torch.ones((2, 3)), ranks=2, lanes=3)
    assert out.numpy().tobytes() == np.full(3, 2, np.float32).tobytes()
