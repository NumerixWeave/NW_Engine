# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Local factor values of ti.nw.solvers.

LUFactor and CholeskyFactor are tuples of local variables: assignment copies,
reassignment copies member by member, a ti.func receives a copy and may
return a factor, and a kernel using a factor has the same IR size as one
using the members as separate locals. Members come from fields, tensor
storage types or the outputs of a native operation, and are checked against
the factor's order and dtype. LUFactorFields and CholeskyFactorFields keep
factors across kernels and processes; a slot never stored loads as not ok.
"""

import os
import re
import subprocess
import sys
import textwrap
import types

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _native, solvers
from taichi.nw import tensors as tt
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f64, ti.f32]
SIZES = [3, 6, 7, 9]

LU_NAMES = ("lu", "perm", "row_scale", "col_scale", "status", "min_scaled_pivot")
CHOL_NAMES = ("l", "status")
LU_STATUSES = [
    solvers.STATUS_UNINITIALIZED,
    solvers.STATUS_OK,
    solvers.STATUS_ZERO_PIVOT,
    solvers.STATUS_NONFINITE,
    solvers.STATUS_NOT_SPD,
]
CHOL_STATUSES = [
    solvers.STATUS_UNINITIALIZED,
    solvers.STATUS_OK,
    solvers.STATUS_NONFINITE,
    solvers.STATUS_NOT_SPD,
]


def _np(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _lu_storage(n, dtype, count):
    return types.SimpleNamespace(
        lu=ti.Matrix.field(n, n, dtype, shape=count),
        perm=ti.Vector.field(n, ti.i32, shape=count),
        row_scale=ti.Vector.field(n, dtype, shape=count),
        col_scale=ti.Vector.field(n, dtype, shape=count),
        status=ti.field(ti.i32, shape=count),
        min_scaled_pivot=ti.field(dtype, shape=count),
    )


def _chol_storage(n, dtype, count):
    return types.SimpleNamespace(
        l=ti.Matrix.field(n, n, dtype, shape=count),
        status=ti.field(ti.i32, shape=count),
    )


def _lu_data(n, dtype, statuses, seed):
    rng = np.random.default_rng(seed)
    count = len(statuses)
    return {
        "lu": rng.standard_normal((count, n, n)).astype(_np(dtype)),
        "perm": np.array([rng.permutation(n) for _ in range(count)], dtype=np.int32),
        "row_scale": rng.uniform(0.5, 2.0, (count, n)).astype(_np(dtype)),
        "col_scale": rng.uniform(0.5, 2.0, (count, n)).astype(_np(dtype)),
        "status": np.array(statuses, dtype=np.int32),
        "min_scaled_pivot": rng.uniform(1e-3, 1.0, count).astype(_np(dtype)),
    }


def _chol_data(n, dtype, statuses, seed):
    rng = np.random.default_rng(seed)
    return {
        "l": np.tril(rng.standard_normal((len(statuses), n, n))).astype(_np(dtype)),
        "status": np.array(statuses, dtype=np.int32),
    }


def _fill(storage, data):
    for name, values in data.items():
        getattr(storage, name).from_numpy(values)


def _assert_storage(storage, expected):
    for name, values in expected.items():
        assert np.array_equal(getattr(storage, name).to_numpy(), values), name


@ti.func
def _load_lu(src: ti.template(), i, n: ti.template(), dtype: ti.template()):
    return solvers.LUFactor.from_tuple(
        (src.lu[i], src.perm[i], src.row_scale[i], src.col_scale[i], src.status[i], src.min_scaled_pivot[i]),
        n,
        dtype,
    )


@ti.func
def _store_lu(dst: ti.template(), i, fac):
    dst.lu[i] = fac.lu
    dst.perm[i] = fac.perm
    dst.row_scale[i] = fac.row_scale
    dst.col_scale[i] = fac.col_scale
    dst.status[i] = fac.status
    dst.min_scaled_pivot[i] = fac.min_scaled_pivot


@ti.func
def _load_chol(src: ti.template(), i, n: ti.template(), dtype: ti.template()):
    return solvers.CholeskyFactor.from_tuple((src.l[i], src.status[i]), n, dtype)


@ti.func
def _store_chol(dst: ti.template(), i, fac):
    dst.l[i] = fac.l
    dst.status[i] = fac.status


def test_status_codes():
    assert solvers.STATUS_UNINITIALIZED == -1
    assert solvers.STATUS_OK == 0
    assert solvers.STATUS_ZERO_PIVOT == 1
    assert solvers.STATUS_NONFINITE == 2
    assert solvers.STATUS_NOT_SPD == 3


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_lu_factor_local_create_assign_and_ok_flag(dtype, n):
    count = len(LU_STATUSES)
    data = _lu_data(n, dtype, LU_STATUSES, seed=n)
    src, dst_fac, dst_copy = (_lu_storage(n, dtype, count) for _ in range(3))
    ok = ti.field(ti.i32, shape=count)
    _fill(src, data)

    @ti.kernel
    def run():
        for i in ok:
            fac = _load_lu(src, i, n, dtype)
            ok[i] = 0
            if fac.ok:
                ok[i] = 1
            copy = fac
            other = _load_lu(src, (i + 1) % count, n, dtype)
            fac = other
            other.status = 100
            other.lu[0, 0] = -7.0
            copy.perm[0] = -5
            _store_lu(dst_fac, i, fac)
            _store_lu(dst_copy, i, copy)

    run()
    assert np.array_equal(ok.to_numpy(), [1 if s == solvers.STATUS_OK else 0 for s in LU_STATUSES])
    _assert_storage(dst_fac, {k: np.roll(v, -1, axis=0) for k, v in data.items()})
    expected_copy = {k: v.copy() for k, v in data.items()}
    expected_copy["perm"][:, 0] = -5
    _assert_storage(dst_copy, expected_copy)


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_cholesky_factor_local_create_assign_and_ok_flag(dtype, n):
    count = len(CHOL_STATUSES)
    data = _chol_data(n, dtype, CHOL_STATUSES, seed=n)
    src, dst_fac, dst_copy = (_chol_storage(n, dtype, count) for _ in range(3))
    ok = ti.field(ti.i32, shape=count)
    _fill(src, data)

    @ti.kernel
    def run():
        for i in ok:
            fac = _load_chol(src, i, n, dtype)
            ok[i] = 0
            if fac.ok:
                ok[i] = 1
            copy = fac
            other = _load_chol(src, (i + 1) % count, n, dtype)
            fac = other
            other.status = 100
            other.l[0, 0] = -7.0
            copy.status = 50
            _store_chol(dst_fac, i, fac)
            _store_chol(dst_copy, i, copy)

    run()
    assert np.array_equal(ok.to_numpy(), [1 if s == solvers.STATUS_OK else 0 for s in CHOL_STATUSES])
    _assert_storage(dst_fac, {k: np.roll(v, -1, axis=0) for k, v in data.items()})
    _assert_storage(dst_copy, {"l": data["l"], "status": np.full(count, 50, dtype=np.int32)})


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_factor_pass_to_and_return_from_ti_func(dtype, n):
    count = 2
    lu_data = _lu_data(n, dtype, [0, 1], seed=10 + n)
    chol_data = _chol_data(n, dtype, [0, 3], seed=20 + n)
    lu_src, lu_kept, lu_changed = (_lu_storage(n, dtype, count) for _ in range(3))
    ch_src, ch_kept, ch_changed = (_chol_storage(n, dtype, count) for _ in range(3))
    _fill(lu_src, lu_data)
    _fill(ch_src, chol_data)

    @ti.func
    def changed_lu(fac):
        fac.status = 9
        fac.lu[0, 0] = fac.lu[0, 0] + 1.0
        return fac

    @ti.func
    def changed_chol(fac):
        fac.status = 9
        fac.l[0, 0] = fac.l[0, 0] + 1.0
        return fac

    @ti.kernel
    def run():
        for i in lu_src.status:
            lu = _load_lu(lu_src, i, n, dtype)
            lu2 = changed_lu(lu)
            _store_lu(lu_kept, i, lu)
            _store_lu(lu_changed, i, lu2)
            ch = _load_chol(ch_src, i, n, dtype)
            ch2 = changed_chol(ch)
            _store_chol(ch_kept, i, ch)
            _store_chol(ch_changed, i, ch2)

    run()
    _assert_storage(lu_kept, lu_data)
    _assert_storage(ch_kept, chol_data)
    one = _np(dtype)(1.0)
    expected = {k: v.copy() for k, v in lu_data.items()}
    expected["status"][:] = 9
    expected["lu"][:, 0, 0] += one
    _assert_storage(lu_changed, expected)
    expected = {k: v.copy() for k, v in chol_data.items()}
    expected["status"][:] = 9
    expected["l"][:, 0, 0] += one
    _assert_storage(ch_changed, expected)


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["T4_6", "T4_9", "matrix3", "matrix7"])
def test_factor_interoperates_with_tensor_types_and_plain_matrices(dtype, kind):
    if kind.startswith("T4"):
        storage_type = getattr(tt, kind)(dtype)
        n = storage_type.n
        make = lambda: storage_type.field(shape=2)
    else:
        n = int(kind[len("matrix") :])
        make = lambda: ti.Matrix.field(n, n, dtype, shape=2)
    lu_data = _lu_data(n, dtype, [0, 2], seed=30 + n)
    chol_data = _chol_data(n, dtype, [0, 3], seed=40 + n)
    lu_src, lu_dst = (_lu_storage(n, dtype, 2) for _ in range(2))
    ch_src, ch_dst = (_chol_storage(n, dtype, 2) for _ in range(2))
    lu_src.lu, ch_src.l = make(), make()
    _fill(lu_src, lu_data)
    _fill(ch_src, chol_data)

    @ti.kernel
    def run():
        for i in lu_src.status:
            lu = _load_lu(lu_src, i, n, dtype)
            ch = _load_chol(ch_src, i, n, dtype)
            _store_lu(lu_dst, i, lu)
            _store_chol(ch_dst, i, ch)

    run()
    _assert_storage(lu_dst, lu_data)
    _assert_storage(ch_dst, chol_data)


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_factor_wraps_abi_probe_factor_native_outputs(dtype, n):
    count = 4
    rng = np.random.default_rng(50 + n)
    data = rng.standard_normal((count, n, n)).astype(_np(dtype))
    a = ti.Matrix.field(n, n, dtype, shape=count)
    ones = ti.Vector.field(n, dtype, shape=())
    lu_dst = _lu_storage(n, dtype, count)
    ch_dst = _chol_storage(n, dtype, count)
    ok = ti.field(ti.i32, shape=count)
    a.from_numpy(data)
    ones.fill(1.0)

    @ti.kernel
    def run():
        for i in a:
            c, p, s = _native.insert("abi_probe_factor", (a[i],), "abi_probe_factor")
            lu = solvers.LUFactor.from_tuple((c, p, ones[None], ones[None], s, 1.0), n, dtype)
            ch = solvers.CholeskyFactor.from_tuple((c, s), n, dtype)
            ok[i] = 0
            if lu.ok or ch.ok:
                ok[i] = 1
            _store_lu(lu_dst, i, lu)
            _store_chol(ch_dst, i, ch)

    run()
    status = (1000 * n + (data < 0).reshape(count, -1).sum(axis=1)).astype(np.int32)
    _assert_storage(
        lu_dst,
        {
            "lu": data,
            "perm": np.broadcast_to(np.arange(n - 1, -1, -1, dtype=np.int32), (count, n)),
            "row_scale": np.ones((count, n), _np(dtype)),
            "col_scale": np.ones((count, n), _np(dtype)),
            "status": status,
            "min_scaled_pivot": np.ones(count, _np(dtype)),
        },
    )
    _assert_storage(ch_dst, {"l": data, "status": status})
    assert not ok.to_numpy().any()


@test_utils.test(arch=[ti.cpu])
def test_factor_rejects_bad_dtype_shape_scope_and_mismatched_assign():
    for bad in (ti.i32, ti.f16):
        with pytest.raises(ti.TaichiTypeError, match="supports f32 and f64"):
            solvers.LUFactor.from_tuple((), 3, bad)
        with pytest.raises(ti.TaichiTypeError, match="supports f32 and f64"):
            solvers.CholeskyFactor.from_tuple((), 3, bad)
    for bad_n in (0, -1, 2.0, True):
        with pytest.raises(ValueError, match="n must be an integer >= 1"):
            solvers.LUFactor.from_tuple((), bad_n, ti.f64)
    with pytest.raises(ti.TaichiSyntaxError, match="only inside kernels"):
        solvers.LUFactor.from_tuple((), 3, ti.f64)
    with pytest.raises(ti.TaichiSyntaxError, match="only inside kernels"):
        solvers.CholeskyFactor.from_tuple((), 3, ti.f64)

    lu9 = _lu_storage(9, ti.f64, 1)
    lu6 = _lu_storage(6, ti.f64, 1)
    lu9_f32 = _lu_storage(9, ti.f32, 1)
    ch9 = _chol_storage(9, ti.f64, 1)
    long_perm = ti.Vector.field(10, ti.i32, shape=1)

    @ti.kernel
    def wrong_member_shape():
        solvers.LUFactor.from_tuple(
            (lu9.lu[0], long_perm[0], lu9.row_scale[0], lu9.col_scale[0], lu9.status[0], 1.0), 9, ti.f64
        )

    @ti.kernel
    def wrong_member_dtype():
        solvers.LUFactor.from_tuple(
            (lu9_f32.lu[0], lu9.perm[0], lu9.row_scale[0], lu9.col_scale[0], lu9.status[0], 1.0), 9, ti.f64
        )

    @ti.kernel
    def wrong_member_count():
        solvers.CholeskyFactor.from_tuple((ch9.l[0], ch9.status[0], 0), 9, ti.f64)

    @ti.kernel
    def float_status():
        solvers.CholeskyFactor.from_tuple((ch9.l[0], 0.5), 9, ti.f64)

    @ti.kernel
    def assign_other_order():
        fac = _load_lu(lu9, 0, 9, ti.f64)
        fac = _load_lu(lu6, 0, 6, ti.f64)

    @ti.kernel
    def assign_other_dtype():
        fac = _load_lu(lu9, 0, 9, ti.f64)
        fac = _load_lu(lu9_f32, 0, 9, ti.f32)

    @ti.kernel
    def assign_other_kind():
        fac = _load_chol(ch9, 0, 9, ti.f64)
        fac = _load_lu(lu9, 0, 9, ti.f64)

    with pytest.raises(ti.TaichiTypeError, match=r"LUFactor\.perm must be a 9-vector of i32, got a 10-vector of i32"):
        wrong_member_shape()
    with pytest.raises(ti.TaichiTypeError, match=r"LUFactor\.lu must be a 9x9 matrix of f64, got a 9x9 matrix of f32"):
        wrong_member_dtype()
    with pytest.raises(ti.TaichiTypeError, match="CholeskyFactor has 2 members"):
        wrong_member_count()
    with pytest.raises(ti.TaichiTypeError, match=r"CholeskyFactor\.status must be a scalar of i32"):
        float_status()
    for kernel in (assign_other_order, assign_other_dtype, assign_other_kind):
        with pytest.raises(ti.TaichiTypeError, match="cannot assign"):
            kernel()


BLOCK_START = re.compile(r"^kernel \{\n", re.MULTILINE)
BLOCK_END = re.compile(r"^\}\n", re.MULTILINE)
STMT_PATTERN = re.compile(r"\$\d+ ?[=:]")


def _last_ir_block(stdout):
    starts = [m.end() for m in BLOCK_START.finditer(stdout)]
    assert starts, "no IR was printed"
    block = stdout[starts[-1] :]
    end = BLOCK_END.search(block)
    return block[: end.start()] if end else block


@test_utils.test(arch=[ti.cpu], print_ir=True)
def test_factor_local_ir_has_no_struct_type_overhead(capfd):
    """A kernel that loads, copies, passes and stores a factor compiles to as
    many statements as the same kernel written with six separate locals."""
    n, dtype = 3, ti.f64
    src, dst = _lu_storage(n, dtype, 2), _lu_storage(n, dtype, 2)
    flag = ti.field(ti.i32, shape=2)

    @ti.func
    def bumped(fac):
        fac.status = fac.status + 1
        return fac

    @ti.kernel
    def with_factor():
        for i in flag:
            fac = _load_lu(src, i, n, dtype)
            g = bumped(fac)
            flag[i] = 0
            if g.ok:
                flag[i] = 1
            _store_lu(dst, i, g)

    @ti.func
    def load_plain(i):
        return src.lu[i], src.perm[i], src.row_scale[i], src.col_scale[i], src.status[i], src.min_scaled_pivot[i]

    @ti.func
    def bumped_plain(lu, perm, row_scale, col_scale, status, pivot):
        status = status + 1
        return lu, perm, row_scale, col_scale, status, pivot

    @ti.func
    def store_plain(i, lu, perm, row_scale, col_scale, status, pivot):
        dst.lu[i] = lu
        dst.perm[i] = perm
        dst.row_scale[i] = row_scale
        dst.col_scale[i] = col_scale
        dst.status[i] = status
        dst.min_scaled_pivot[i] = pivot

    @ti.kernel
    def with_locals():
        for i in flag:
            lu, perm, row_scale, col_scale, status, pivot = load_plain(i)
            lu2, perm2, row_scale2, col_scale2, status2, pivot2 = bumped_plain(
                lu, perm, row_scale, col_scale, status, pivot
            )
            flag[i] = 0
            if status2 == 0:
                flag[i] = 1
            store_plain(i, lu2, perm2, row_scale2, col_scale2, status2, pivot2)

    capfd.readouterr()
    with_factor()
    factor_block = _last_ir_block(capfd.readouterr().out)
    with_locals()
    locals_block = _last_ir_block(capfd.readouterr().out)
    assert len(STMT_PATTERN.findall(factor_block)) == len(STMT_PATTERN.findall(locals_block))


LAYOUTS = {"1d": ((5,), None), "2d": ((2, 3), None), "offset": ((2, 3), (-1, 4))}


def _shaped(data, shape):
    return {k: v.reshape(shape + v.shape[1:]) for k, v in data.items()}


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_factor_fields_store_and_load_roundtrip_matches_numpy(dtype, n, layout):
    """One kernel stores a factor per element (grouped index); another loads
    it (unpacked indices) and copies it out."""
    shape, offset = LAYOUTS[layout]
    count = int(np.prod(shape))
    statuses = [k % 4 for k in range(count)]
    lu_data = _shaped(_lu_data(n, dtype, statuses, seed=60 + n), shape)
    ch_data = _shaped(_chol_data(n, dtype, statuses, seed=70 + n), shape)
    lu_src, lu_kept, lu_out = (solvers.LUFactorFields(n, dtype, shape, offset=offset) for _ in range(3))
    ch_src, ch_kept, ch_out = (solvers.CholeskyFactorFields(n, dtype, shape, offset=offset) for _ in range(3))
    _fill(lu_src, lu_data)
    _fill(ch_src, ch_data)

    @ti.kernel
    def store():
        for I in ti.grouped(lu_src.status):
            lu_kept.store(lu_src.load(I), I)
            ch_kept.store(ch_src.load(I), I)

    @ti.kernel
    def load():
        for I in ti.grouped(lu_kept.status):
            lu = lu_kept.load(*I)
            ch = ch_kept.load(*I)
            lu_out.store(lu, *I)
            ch_out.store(ch, *I)

    store()
    load()
    _assert_storage(lu_out, lu_data)
    _assert_storage(ch_out, ch_data)


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_factor_fields_unwritten_and_overwritten_slots(dtype):
    """A slot never stored loads as not ok; a stored factor does not follow
    later changes of its source and changes only when stored again."""
    n, count = 3, 3
    first = _lu_data(n, dtype, [solvers.STATUS_OK] * count, seed=80)
    second = _lu_data(n, dtype, [solvers.STATUS_ZERO_PIVOT] * count, seed=81)
    src = solvers.LUFactorFields(n, dtype, count)
    lu = solvers.LUFactorFields(n, dtype, count)
    ch = solvers.CholeskyFactorFields(n, dtype, count)
    lu_ok = ti.field(ti.i32, shape=count)
    ch_ok = ti.field(ti.i32, shape=count)

    @ti.kernel
    def store(i: ti.i32):
        fac = src.load(i)
        lu.store(fac, i)
        ch.store(solvers.CholeskyFactor.from_tuple((fac.lu, fac.status), n, dtype), i)

    @ti.kernel
    def check():
        for i in lu_ok:
            lu_ok[i] = 0
            ch_ok[i] = 0
            if lu.load(i).ok:
                lu_ok[i] = 1
            if ch.load(i).ok:
                ch_ok[i] = 1

    uninit = solvers.STATUS_UNINITIALIZED
    check()
    assert np.array_equal(lu.status.to_numpy(), [uninit] * count)
    assert np.array_equal(ch.status.to_numpy(), [uninit] * count)
    assert not lu_ok.to_numpy().any() and not ch_ok.to_numpy().any()

    _fill(src, first)
    store(0)
    check()
    assert np.array_equal(lu_ok.to_numpy(), [1, 0, 0])
    assert np.array_equal(ch_ok.to_numpy(), [1, 0, 0])
    assert np.array_equal(lu.status.to_numpy(), [solvers.STATUS_OK, uninit, uninit])

    # The source changes: the stored factor stays as it was.
    _fill(src, second)
    check()
    assert np.array_equal(lu.lu.to_numpy()[0], first["lu"][0])
    assert np.array_equal(ch.l.to_numpy()[0], first["lu"][0])
    assert np.array_equal(lu_ok.to_numpy(), [1, 0, 0])

    # Stored again: the slot holds the new factor.
    store(0)
    check()
    for name, values in second.items():
        assert np.array_equal(getattr(lu, name).to_numpy()[0], values[0]), name
    assert np.array_equal(ch.l.to_numpy()[0], second["lu"][0])
    assert np.array_equal(lu_ok.to_numpy(), [0, 0, 0])
    assert np.array_equal(ch.status.to_numpy(), [solvers.STATUS_ZERO_PIVOT, uninit, uninit])


@test_utils.test(arch=[ti.cpu])
def test_factor_fields_reject_bad_arguments_scope_and_kind():
    with pytest.raises(ti.TaichiTypeError, match="supports f32 and f64"):
        solvers.LUFactorFields(3, ti.i32, 4)
    with pytest.raises(ValueError, match="n must be an integer >= 1"):
        solvers.CholeskyFactorFields(0, ti.f64, 4)
    lu = solvers.LUFactorFields(3, ti.f64, 2)
    lu_f32 = solvers.LUFactorFields(3, ti.f32, 2)
    ch = solvers.CholeskyFactorFields(3, ti.f64, 2)
    with pytest.raises(ti.TaichiSyntaxError, match="only inside kernels"):
        lu.load(0)

    @ti.kernel
    def wrong_kind():
        lu.store(ch.load(0), 0)

    @ti.kernel
    def wrong_dtype():
        lu.store(lu_f32.load(0), 0)

    for kernel in (wrong_kind, wrong_dtype):
        with pytest.raises(ti.TaichiTypeError, match="cannot store"):
            kernel()


_RESTART_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import taichi as ti
    from taichi.nw import solvers

    ti.init(arch=getattr(ti, sys.argv[1]), offline_cache=True, offline_cache_file_path=sys.argv[2])
    n, count = 3, 4
    for dtype, np_dtype in ((ti.f32, np.float32), (ti.f64, np.float64)):
        a = ti.Matrix.field(n, n, dtype, shape=count)
        lu = solvers.LUFactorFields(n, dtype, count)
        ch = solvers.CholeskyFactorFields(n, dtype, count)
        out = ti.field(dtype, shape=count)
        a.from_numpy(np.arange(count * n * n, dtype=np_dtype).reshape(count, n, n))

        @ti.kernel
        def store():
            for i in a:
                ones = ti.Vector([1.0, 1.0, 1.0], dt=dtype)
                fac = solvers.LUFactor.from_tuple((a[i], ti.Vector([2, 1, 0]), ones, ones, 0, 1.0), n, dtype)
                lu.store(fac, i)

        @ti.kernel
        def load():
            for i in a:
                fac = lu.load(i)
                never = ch.load(i)
                out[i] = -1.0
                if fac.ok and not never.ok:
                    out[i] = fac.lu[0, 0] + fac.lu[2, 2] + fac.min_scaled_pivot + fac.perm[0]

        store()
        load()
        print("SUM", dtype, float(out.to_numpy().sum()))
    """
)


@pytest.mark.parametrize("arch_name", ["cpu", "cuda"])
def test_factor_fields_kernel_offline_cache_hit_across_restart(tmp_path, arch_name):
    """Kernels that store and load factor fields give the same results from
    the offline cache in a new process and write no new cache file."""
    if getattr(ti, arch_name) not in test_utils.expected_archs():
        pytest.skip(f"{arch_name} not available")
    script = tmp_path / "restart.py"
    script.write_text(_RESTART_SCRIPT)
    cache = tmp_path / "cache"
    env = dict(os.environ)
    env.pop("TI_OFFLINE_CACHE_FILE_PATH", None)

    def run_once():
        result = subprocess.run(
            [sys.executable, str(script), arch_name, str(cache)], capture_output=True, text=True, env=env, check=True
        )
        return [line for line in result.stdout.splitlines() if line.startswith("SUM")]

    first = run_once()
    files_after_first = sorted(p.name for p in cache.rglob("*.tic"))
    second = run_once()
    files_after_second = sorted(p.name for p in cache.rglob("*.tic"))
    # Element i holds 0..8 + 9i: lu[0, 0] + lu[2, 2] = 18i + 8, plus pivot 1 and perm[0] 2.
    expected = float(sum(18 * i + 11 for i in range(4)))
    assert first == second == [f"SUM f32 {expected}", f"SUM f64 {expected}"]
    assert files_after_first and files_after_first == files_after_second


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_factor_from_tuple_status_range(dtype):
    matrix = ti.Matrix.field(2, 2, dtype, shape=())

    @ti.kernel
    def status(value: ti.template()) -> ti.i32:
        return solvers.CholeskyFactor.from_tuple((matrix[None], value), 2, dtype).status

    for value in (-(2**31), 2**31 - 1):
        assert status(value) == value
    for value in (-(2**31) - 1, 2**31):
        with pytest.raises(ti.TaichiTypeError, match="exceeded the range of specified dtype: i32"):
            status(value)


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("use_lu", [True, False])
def test_overwrite_offset_factor_and_solve_six_rhs(dtype, use_lu):
    factor, solve, storage = (
        (solvers.lu_factor, solvers.lu_solve, solvers.LUFactorFields)
        if use_lu else (solvers.cholesky_factor, solvers.cholesky_solve, solvers.CholeskyFactorFields)
    )
    kept = storage(3, dtype, (2, 2), offset=(-2, 3))
    matrix = ti.Matrix.field(3, 3, dtype, shape=())
    rhs = ti.Vector.field(3, dtype, shape=6)
    result = ti.Vector.field(3, dtype, shape=6)
    good = np.array([[4, 1, -1], [1, 5, 2], [-1, 2, 6]], _np(dtype))
    if use_lu:
        good[[0, 1]] = good[[1, 0]]
    expected = np.arange(18).reshape(6, 3) - 7
    rhs.from_numpy((expected @ good.T).astype(_np(dtype)))

    @ti.kernel
    def store():
        kept.store(factor(matrix[None]), -1, 3)

    @ti.kernel
    def run(code: ti.i32):
        fac = kept.load(-1, 3)
        if code != 0:
            fac.status = code
        for i in rhs:
            result[i] = solve(fac, rhs[i])

    singular = good.copy()
    singular[1] = 0
    bad = good.copy()
    bad[2, 0] = np.nan
    for a, status in ((good, 0), (singular, 1 if use_lu else 3), (bad, 2), (good, 0)):
        matrix.from_numpy(a)
        store()
        assert kept.status[-1, 3] == status
        run(0)
        if status:
            np.testing.assert_array_equal(result.to_numpy(), 0)
        else:
            np.testing.assert_allclose(result.to_numpy(), expected, atol=32 * np.finfo(_np(dtype)).eps)
    for code in (2, 99, -2):
        run(code)
        np.testing.assert_array_equal(result.to_numpy(), 0)
