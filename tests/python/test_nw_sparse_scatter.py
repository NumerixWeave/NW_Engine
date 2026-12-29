# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Numeric pack and assembly over fixed sparse maps."""

import os
import weakref

import numpy as np
import pytest

import taichi as ti
from taichi._snode.fields_builder import FieldsBuilder
from taichi.lang import impl, runtime_ops
from taichi.nw import sparse
from tests import test_utils
from tests.python.test_nw_sparse_spgemm import _array, _single

pack = sparse.csr_to_bsr_values_into
assemble = sparse.assemble_csr_values_into


def _call(op, out, values, slots, dtype, width, shape, *, held=(), mask=None, labels=None, code=0, **kw):
    status = _array(-1)
    args = [_array(out, dtype), _array(values, dtype), _array(slots, width)]
    if op is assemble:
        args.append(_array(held, np.int64 if width == np.int32 else np.int32))
    mask = None if mask is None else _array(mask)
    labels = None if labels is None else _array(labels)
    assert op(*args, status, local_shape=shape, row_mask=mask, slot_row=labels, **kw) is None
    assert status[None] == code
    return args[0].to_numpy() if args[0] is not None else None


def _pack_cases(dtype, width):
    sp = pytest.importorskip("scipy.sparse")
    for d in (1, 2, 3, 6):
        shape = (2*d, 3*d)
        coords = [(i, j) for i in range(d) for j in range(d)] + [(0, 0), (d, 2*d), (d, 2*d), (d, 0)]
        values = list(range(1, d*d + 1)) + [2, 4, -4, 0]
        i, j = zip(*coords)
        bsr = sp.coo_matrix((values, (i, j)), shape=shape).tobsr(blocksize=(d, d))
        bsr.sort_indices()
        np.testing.assert_array_equal(bsr.indices, [0, 0, 2])
        slots = [(0 if r < d else 1 if c == 0 else 2)*d*d + (r % d)*d + c % d for r, c in coords]
        result = _call(pack, np.full(bsr.data.shape, -7), values, slots, dtype, width, shape)
        np.testing.assert_array_equal(result, bsr.data)

    dirty = np.full((1, 2, 2), -9)
    result = _call(pack, dirty, [2, np.nan, np.nan, 3], [0, -1, 3, 0], dtype, width, (2, 2),
                   mask=[0, 1], labels=[1, 1, 0, 0])
    np.testing.assert_array_equal(result.ravel(), [5, 0, -9, -9])
    np.testing.assert_array_equal(_call(pack, dirty, [], [], dtype, width, (2, 2)), np.zeros_like(dirty))
    _call(pack, [], [np.nan], [-1], dtype, width, (0, 0))
    _call(pack, [], [0], [0], dtype, width, (2, 2), code=22)


def _assembly_cases(dtype, width):
    sp = pytest.importorskip("scipy.sparse")
    # Two bulk spans and one interface span in permuted local numbering.
    rows, cols, terms = [], [], []
    for nodes, data in [([2, 0], [2, 3, 4, 1]), ([0, 1], [-1, 5, 6, 7]),
                        ([2, 1, 0], [1, 0, 2, 3, 4, 5, 6, 7, 0])]:
        rows.extend(np.repeat(nodes, len(nodes)))
        cols.extend(np.tile(nodes, len(nodes)))
        terms.extend(data)
    coo = sp.coo_matrix((terms, (rows, cols)), shape=(4, 4))
    for fixed in ([], [1, 3], list(range(4))):
        expected = coo.toarray()
        expected[fixed, :] = 0
        expected[:, fixed] = 0
        expected[fixed, fixed] = 1
        dst = [-1 if i in fixed or j in fixed else 4*i + j for i, j in zip(rows, cols)]
        held = [5*i for i in fixed]
        flat = _call(assemble, [-3]*16, terms, dst, dtype, width, (4, 4), held=held)
        np.testing.assert_array_equal(flat.reshape(4, 4), expected)
        slots = np.arange(16).reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).ravel()
        dirty = np.full((4, 2, 2), -9)
        packed = _call(pack, dirty, flat, slots, dtype, width, (4, 4))
        composed = _call(assemble, dirty, terms, [slots[i] if i >= 0 else -1 for i in dst],
                         dtype, width, (4, 4), held=slots[held])
        np.testing.assert_array_equal(composed, packed)

    for add in (False, True):
        result = _call(assemble, [7, 8, 9], [3, np.nan, np.nan, 4], [0, 1, -1, 2], dtype, width,
                       (3, 3), mask=[1, 0, 1], labels=[2, 1, 0], held=[0, 1], add=add)
        np.testing.assert_array_equal(result, [1, 8, 13 if add else 4])
    result = _call(assemble, [-4]*3, [], [], dtype, width, (3, 3), held=[2])
    np.testing.assert_array_equal(result, [0, 0, 1])
    _call(assemble, [np.nan], [], [], dtype, width, (1, 1), add=True, code=2)
    _call(assemble, [], [], [], dtype, width, (0, 0))
    assert _call(assemble, [np.nan], [], [], dtype, width, (1, 1), held=[0], add=True).item() == 1
    maximum = np.finfo(dtype).max
    _call(assemble, [maximum], [maximum], [0], dtype, width, (1, 1), add=True, code=2)
    _call(assemble, [0], [np.nan], [0], dtype, width, (1, 1), held=[1], code=22)
    _call(assemble, [0], [np.nan], [0], dtype, width, (2, 2), mask=[1, -1], labels=[0], code=22)
    _call(assemble, [0], [1], [1], dtype, width, (1, 1), code=22)
    if width == np.int32:
        _call(assemble, [0], [], [], dtype, width, (1, 1), held=[2**32], code=22)
    block = np.array([[[1, 2], [np.nan, 4]]])
    result = _call(assemble, block, [5, 7], [1, 2], dtype, width, (2, 2),
                   mask=[1, 0], labels=[0, 0, 1, 1], add=True)
    np.testing.assert_array_equal(result, [[[1, 7], [np.nan, 4]]])
    for index in (-1, 1):
        _call(assemble, [3], [], [], dtype, width, (1, 1), held=[index], code=22)


def _errors(dtype, width):
    for op in (pack, assemble):
        def run(values, slots, code, **kw):
            return _call(op, np.full((1, 1, 1), -7), values, slots, dtype, width, (1, 1), code=code, **kw)

        assert run([np.nan], [0], 2).item() == 0
        assert run([np.inf], [0], 2).item() == 0
        _call(op, [], [], [], dtype, width, (1, 1), mask=[2], code=22)
        _call(op, [[[0]]], [], [], dtype, width, (2, 2), mask=[1, -1], labels=[0], code=22)
        result = _call(op, [[[np.nan]], [[np.nan]]], [], [], dtype, width, (2, 1),
                       mask=[1, 0], labels=[0, 1])
        np.testing.assert_array_equal(result.ravel(), [0, np.nan])
        run([np.finfo(dtype).max]*2, [0, 0], 2)
        for bad in ([-2, 1, 2**32] if width == np.int64 else [-2, 1]):
            run([np.nan, 0], [0, bad], 22)
            assert run([7, 3], [bad, 0], 22).item() == 3
        for mask, labels in [([-1], [0]), ([2], [0]), ([1], [-1]), ([1], [1])]:
            assert run([5], [0], 22, mask=mask, labels=labels).item() == -7
        terms = np.linspace(-1, 1, 257, dtype=dtype)
        result = run(terms, [0]*len(terms), 0)
        factor = len(terms)*np.finfo(dtype).eps
        assert abs(result.item() - sum(map(float, terms))) <= factor/(1-factor)*sum(map(abs, terms))


def _partitions(dtype, width):
    # Rank zero owns the held unknown 3. Rank one sees it as a ghost.
    batches = [
        ([0, 1, 2, 3], [3, 1, 0, 2], [(0, 1, 2), (1, 0, 4), (2, 1, 5)], [3]),
        ([2, 1, 3], [1, 3, 2], [(1, 2, 6), (2, 1, -5), (3, 2, np.nan), (1, 3, np.nan)], []),
    ]
    merged = np.zeros((4, 4))
    for rows, cols, entries, fixed in batches:
        n = len(cols)
        size = n * len(rows)
        dst = [-1 if i == 3 or j == 3 else rows.index(i)*n + cols.index(j) for i, j, _ in entries]
        held = [rows.index(i)*n + cols.index(i) for i in fixed]
        part = _call(assemble, [-9]*size, [x for _, _, x in entries], dst, dtype, width,
                     (len(rows), n), held=held)
        d = 2 if n == 4 else 3
        slots = [(i//d * (n//d) + j//d)*d*d + (i % d)*d + j % d for i, j in np.ndindex(n, n)]
        blocks = _call(pack, np.zeros((size//(d*d), d, d)), part, slots, dtype, width, (len(rows), n))
        dense = blocks.reshape(n//d, n//d, d, d).transpose(0, 2, 1, 3).reshape(n, n)
        merged[np.ix_(rows, cols)] += dense

    reference = _call(assemble, [-9]*16, [2, 4, 5, 6, -5, np.nan], [1, 4, 9, 6, 9, -1],
                      dtype, width, (4, 4), held=[15])
    whole = _call(pack, np.zeros((16, 1, 1)), reference, np.arange(16), dtype, width, (4, 4))
    np.testing.assert_array_equal(merged, whole.reshape(4, 4))
    # Both ranks have every term, but only the owner writes a row.
    redundant = np.zeros(16)
    labels = np.repeat(np.arange(4), 4)
    for mask in ([1, 0, 1, 0], [0, 1, 0, 1]):
        active = np.asarray(mask, bool)[labels]
        local = _call(assemble, [-9]*16, [2, 4, 5, 6, -5, np.nan], [1, 4, 9, 6, 9, -1],
                      dtype, width, (4, 4), held=[15] if mask[3] else [], mask=mask, labels=labels)
        assert np.all(local[~active] == -9)
        redundant[active] = local[active]
    np.testing.assert_array_equal(redundant, reference)
    out = _array([-9]*16, dtype)
    status = _array(-1)
    for add, values, slots in [(False, [2, 4, 5], [1, 4, 9]), (True, [6, -5], [6, 9])]:
        src, dst, held = _array(values, dtype), _array(slots, width), _array([15], width)
        assemble(out, src, dst, held, status, local_shape=(4, 4), add=add)
        assert status[None] == 0
    np.testing.assert_array_equal(out.to_numpy(), reference)


def _suite():
    for dtype in (np.float32, np.float64):
        for width in (np.int32, np.int64):
            _pack_cases(dtype, width)
            _assembly_cases(dtype, width)
            _errors(dtype, width)
            _partitions(dtype, width)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_strict():
    _suite()


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
def test_fast():
    _suite()


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False, cfg_optimization=False, advanced_optimization=False)
def test_strict_unoptimized():
    _suite()


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True, cfg_optimization=False, advanced_optimization=False)
def test_fast_unoptimized():
    _suite()


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_descriptors(monkeypatch):
    out = _array([7], np.float32)
    block = _array([[[7]]], np.float32)
    src = _array([2], np.float32)
    slots, status = _array([0]), _array(-1)
    error = ti.nw.linalg.FieldLayoutError
    for target in (out, _array(np.zeros((1, 2, 1)), np.float32), _array(np.zeros((1, 2, 2)), np.float32)):
        with pytest.raises(error):
            pack(target, src, slots, status, local_shape=(1, 1))
    with pytest.raises(error):
        assemble(out, out, slots, None, status, local_shape=(1, 1))
    limit = 2**31 - 2**24
    sparse._index_limit((limit, 1), (0, 0), (limit//4, 2, 2), csr=False)
    with pytest.raises(OverflowError):
        sparse._index_limit((1, 1), (0, 0), (limit//4 + 1, 2, 2), csr=False)
    with pytest.raises(error):
        assemble(block, src, slots, None, status, local_shape=(1, 1), add=1)
    with pytest.raises(error):
        assemble(_array(np.zeros((1, 2, 1)), np.float32), src, slots, None, status, local_shape=(2, 2))
    for bad in (_array([0], np.float32), _array([[0]])):
        with pytest.raises(error):
            assemble(out, src, slots, bad, status, local_shape=(1, 1))
    field = ti.field(ti.i32, shape=1)
    for op, extra in [(pack, ()), (assemble, (None,))]:
        with pytest.raises(error):
            op(block, src, slots, *extra, status, local_shape=(1, 1), chain=1)
        for shape in ((-1, 1), (1.5, 1), (1,), (0, 1)):
            with pytest.raises(error):
                op(block, src, slots, *extra, status, local_shape=shape)
        for bad in (None, field, _array([1], np.float64), _array([[1]], np.float32)):
            with pytest.raises(error):
                op(block, bad, slots, *extra, status, local_shape=(1, 1))
        for bad in (_array(-1, np.float32), _array([-1])):
            with pytest.raises(error):
                op(block, src, slots, *extra, bad, local_shape=(1, 1))
        for bad in (_array([0], np.int64), _array([[0]])):
            for mask, labels in [(bad, slots), (slots, bad)]:
                with pytest.raises(error):
                    op(block, src, slots, *extra, status, local_shape=(1, 1), row_mask=mask, slot_row=labels)
        with monkeypatch.context() as patch:
            patch.setattr(impl.get_runtime(), "prog", None)
            with pytest.raises(error):
                op(block, src, slots, *extra, status, local_shape=(1, 1))
        for bad in (None, _array([0, 0]), _array([0], np.float32)):
            with pytest.raises(error):
                op(block, src, bad, *extra, status, local_shape=(1, 1))
        for kw in [dict(row_mask=slots), dict(slot_row=slots), dict(row_mask=slots, slot_row=_array([0, 0])),
                   dict(row_mask=_array([1, 0]), slot_row=slots)]:
            with pytest.raises(error):
                op(block, src, slots, *extra, status, local_shape=(1, 1), **kw)
        with pytest.raises(OverflowError):
            op(block, src, slots, *extra, status, local_shape=(1, limit + 1))
    assert status[None] == -1 and block[0, 0, 0] == 7


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_chain(monkeypatch):
    product = _single()
    status = product["status"]
    block = _array([[[8]]], np.float32)
    src, dst, bad = _array([3], np.float32), _array([0]), _array([1])
    failed = _array([7], np.float32)
    with monkeypatch.context() as patch:
        patch.setattr(impl.get_runtime(), "sync", lambda: pytest.fail("unexpected sync"))
        patch.setattr(runtime_ops, "sync", lambda: pytest.fail("unexpected sync"))
        assemble(failed, src, bad, None, status, local_shape=(1, 1))
        pack(block, src, dst, status, local_shape=(1, 1), chain=True)
        sparse.spgemm_values_into(**product, chain=True)
        assemble(block, None, None, dst, status, local_shape=(1, 1), chain=True)
    assert status[None] == 22 and block[0, 0, 0] == 8 and product["out"][0] == -93
    status[None] = -1
    pack(block, src, dst, status, local_shape=(1, 1), chain=True)
    assemble(block, None, None, dst, status, local_shape=(1, 1), chain=True)
    sparse.spgemm_values_into(**product, chain=True)
    with pytest.raises(ti.nw.linalg.FieldLayoutError):
        pack(block, src, None, status, local_shape=(1, 1), chain=True)
    with pytest.raises(ti.nw.linalg.FieldLayoutError):
        assemble(block, src, None, None, status, local_shape=(1, 1), chain=True)
    with pytest.raises(ti.nw.linalg.FieldLayoutError):
        sparse.spgemm_values_into(**{**product, "a": None}, chain=True)
    assert status[None] == -1 and block[0, 0, 0] == 8 and product["out"][0] == -93
    status[None] = 0
    sparse.spgemm_values_into(**product, chain=True)
    pack(block, src, dst, status, local_shape=(1, 1), chain=True)
    assert status[None] == 0 and block[0, 0, 0] == 3 and product["out"][0] == 6
    assemble(block, src, dst, None, status, local_shape=(1, 1), add=True, chain=True)
    assert status[None] == 0 and block[0, 0, 0] == 6
    pair = _array([3, -3], np.float32)
    repeated = _array([0, 0])
    pack(block, pair, repeated, status, local_shape=(1, 1))
    assert status[None] == 0 and block[0, 0, 0] == 0
    pair[1] = 3
    pack(block, pair, repeated, status, local_shape=(1, 1))
    assert status[None] == 0 and block[0, 0, 0] == 6
    status[None] = 2
    invalid_mask = _array([-1])
    pack(block, src, dst, status, local_shape=(1, 1), row_mask=invalid_mask, slot_row=dst, chain=True)
    pack(block, src, bad, status, local_shape=(1, 1), chain=True)
    assemble(block, src, bad, None, status, local_shape=(1, 1), chain=True)
    product["out"][0] = -93
    product["c_ptr"][1] = 2
    sparse.spgemm_values_into(**product, chain=True)
    assert status[None] == 2 and block[0, 0, 0] == 6 and product["out"][0] == -93
    status[None] = 0
    sparse.spgemm_values_into(**product, chain=True)
    assert status[None] == 22 and product["out"][0] == -93


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_ad():
    args = (_array([[[0]]], np.float32), _array([1], np.float32), _array([0]))
    status = _array(-1)
    x = ti.field(ti.f32, shape=(), needs_grad=True, needs_dual=True)
    y = ti.field(ti.f32, shape=(), needs_grad=True, needs_dual=True)

    @ti.ad.no_grad
    def refresh():
        pack(*args, status, local_shape=(1, 1))
        assemble(*args, None, status, local_shape=(1, 1), add=True, chain=True)

    with ti.ad.Tape(loss=y):
        refresh()
    assert status[None] == 0 and args[0][0, 0, 0] == 2
    for context in (ti.ad.Tape(loss=y), ti.ad.FwdMode(loss=y, param=x)):
        with context:
            with pytest.raises(ti.TaichiSyntaxError):
                pack(*args, status, local_shape=(1, 1))
            with pytest.raises(ti.TaichiSyntaxError):
                assemble(*args, None, status, local_shape=(1, 1))


@test_utils.test(arch=ti.vulkan)
def test_unsupported():
    with pytest.raises(ti.TaichiSyntaxError):
        pack(None, None, None, _array(-1), local_shape=(0, 0))
    with pytest.raises(ti.TaichiSyntaxError):
        assemble(None, None, None, None, _array(-1), local_shape=(0, 0))


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_lifetime(tmp_path, monkeypatch):
    arch = ti.cuda if impl.current_cfg().arch == ti.cuda else ti.cpu
    stale = _array([3], np.float32)
    monkeypatch.delenv("TI_OFFLINE_CACHE_FILE_PATH", raising=False)
    monkeypatch.delenv("TI_OFFLINE_CACHE", raising=False)
    ti.reset()
    for attempt in range(2):
        ti.init(arch=arch, offline_cache=True, offline_cache_file_path=str(tmp_path))
        src, dst, held = _array([3], np.float32), _array([0]), _array([1])
        out, block = _array([7, 7], np.float32), _array([[[9]]], np.float32)
        status = _array(-1)
        with pytest.raises(ti.nw.linalg.FieldLayoutError):
            pack(block, stale, dst, status, local_shape=(1, 1))
        runtime = impl.get_runtime()
        wide = _array([[[7, 7], [7, 7]]], np.float32)
        longer = _array([7, 7, 7], np.float32)
        pack(block, src, dst, status, local_shape=(1, 1))
        assemble(out, src, dst, held, status, local_shape=(2, 2), chain=True)
        counts = runtime.get_num_compiled_functions(), len(FieldsBuilder._finalized_roots())
        with monkeypatch.context() as patch:
            patch.setattr(sparse._Scalar, "__init__", lambda *a, **kw: pytest.fail("unexpected allocation"))
            for i in range(10):
                n = 1 + i % 2
                pack(block if n == 1 else wide, src, dst, status, local_shape=(n, n))
                assemble(out if n == 1 else longer, src, dst, held, status, local_shape=(n+1, n+1), chain=True)
        ti.sync()
        assert wide[0, 0, 0] == 3 and wide[0, 1, 1] == 0 and longer[1] == 1 and longer[2] == 0
        assert status[None] == 0 and block[0, 0, 0] == 3 and out[0] == 3 and out[1] == 1
        assert counts == (runtime.get_num_compiled_functions(), len(FieldsBuilder._finalized_roots()))
        refs = [weakref.ref(v) for v in (src, dst, held, out, block, status, wide, longer)]
        del src, dst, held, out, block, status, wide, longer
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
def test_single_held_slot():
    out = _array([7], np.float32)
    status = _array(-1)
    for held in (ti.field(ti.i32, shape=1), _array([0])):
        out[0] = 7
        status[None] = -1
        assemble(out, None, None, held, status, local_shape=(1, 1), add=True)
        assert status[None] == 0 and out[0] == 1
    out[0] = 7
    status[None] = -1
    assemble(out, None, None, None, status, local_shape=(1, 1), add=True)
    assert status[None] == 0 and out[0] == 7
