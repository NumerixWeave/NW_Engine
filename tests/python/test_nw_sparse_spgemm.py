# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Fixed-pattern CSR numeric products."""

import os
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

import taichi as ti
from taichi._snode.fields_builder import FieldsBuilder
from taichi.lang import impl, runtime_ops
from taichi.lang.util import to_taichi_type
from taichi.nw import sparse
from tests import test_utils


def _array(values, dtype=np.int32):
    data = np.asarray(values, dtype=dtype)
    if not data.size:
        return None
    result = ti.ndarray(dtype=to_taichi_type(data.dtype.type), shape=data.shape)
    result.from_numpy(data)
    return result


def _case(a, b, c, dtype=np.float32, width=np.int32, slots=None, mask=None):
    ap, ac, av, k = a
    bp, bc, bv, n = b
    cp, cc = c
    return dict(
        out=_array([-93] * len(cc), dtype),
        a_ptr=_array(ap, width), a_col=_array(ac), a=_array(av, dtype),
        b_ptr=_array(bp, width), b_col=_array(bc), b=_array(bv, dtype),
        c_ptr=_array(cp, np.int64 if width == np.int32 else np.int32), c_col=_array(cc), status=_array(-1),
        a_shape=(len(ap) - 1, k), b_shape=(len(bp) - 1, n),
        a_slot=None if slots is None else _array(slots, width),
        row_mask=None if mask is None else _array(mask),
    )


def _run(args, code=0):
    assert sparse.spgemm_values_into(**args) is None
    assert args["status"][None] == code
    return args["out"].to_numpy() if args["out"] is not None else []


def _single(x=2, y=3, dtype=np.float32):
    return _case(([0, 1], [0], [x], 1), ([0, 1], [0], [y], 1), ([0, 1], [0]), dtype)


def _products(dtype, width):
    numerators = [3, -7, 5, 11]
    weights = [2, 1, -3, 4]
    dyadic = _case(
        ([0, 4], [0, 1, 2, 3], np.array(numerators) / 8, 4),
        ([0, 1, 2, 3, 4], [0] * 4, np.array(weights) / 4, 1),
        ([0, 1], [0]), dtype, width,
    )
    exact = sum(x * y for x, y in zip(numerators, weights)) / 32
    assert abs(_run(dyadic)[0] - exact) <= 100 * np.spacing(dtype(11 / 8))

    args = _case(
        ([0, 2, 3, 3, 4], [0, 1, 2, 2], [np.nan, -2, 2, np.nan], 3),
        ([0, 2, 3, 3], [0, 3, 0], [3, 0, 3], 4),
        ([0, 3, 4, 5, 6], [0, 1, 3, 2, 0, 1]), dtype, width, [2, 1, 3, 3], [1, 0, 1, 1],
    )
    np.testing.assert_array_equal(_run(args), [0, 0, 0, -93, 0, 0])
    args["a"][1] = 1
    np.testing.assert_array_equal(_run(args), [9, 0, 0, -93, 0, 0])
    args["a_slot"][0] = -1
    assert _run(args, 22)[3] == -93
    args["a_slot"][0] = 4
    _run(args, 22)
    skipped = _case(
        ([0, 1, 2], [0, 1], [1, np.nan], 3), ([0, 1, 2, 3], [0, 0, 0], [2, np.inf, np.nan], 1),
        ([0, 1, 2], [0, 0]), dtype, width, mask=[1, 0],
    )
    np.testing.assert_array_equal(_run(skipped), [2, -93])
    skipped["row_mask"][1] = 2
    assert _run(skipped, 22)[1] == -93
    for x, y in [(np.nan, 0), (0, np.inf), (np.finfo(dtype).max, 2)]:
        _run(_single(x, y, dtype), 2)
    limit = np.finfo(dtype).max
    _run(_case(([0, 2], [0, 1], [limit, limit], 2), ([0, 1, 2], [0, 0], [1, 1], 1),
               ([0, 1], [0]), dtype, width), 2)
    missing = _single(0, 1, dtype)
    missing.update(out=None, c_col=None, c_ptr=_array([0, 0]))
    _run(missing, 22)
    _run(_case(([0, 1, 2], [0, 0], [np.nan, 0], 1), ([0, 1], [0], [1], 2),
               ([0, 1, 2], [0, 1]), dtype, width), 22)
    for key, index, value in [("a_ptr", 1, -1), ("b_ptr", 1, 2), ("c_ptr", 0, 2),
                              ("a_col", 0, 1), ("b_col", 0, -1), ("c_col", 0, 1)]:
        bad = _single(dtype=dtype)
        bad[key][index] = value
        _run(bad, 22)
    empty = ([0, 0], [], [], 1)
    one = ([0, 1], [0], [np.nan], 1)
    for left, right in [(empty, one), (one, empty)]:
        assert _run(_case(left, right, ([0, 1], [0]), dtype, width))[0] == 0
    _run(_case(([0], [], [], 0), ([0], [], [], 0), ([0], []), dtype, width))


def _column_runs(dtype, width):
    args = _case(
        ([0, 2], [0, 1], [2, 3], 2),
        ([0, 4, 6], [1, 2, 5, 8, 0, 1], [1, 2, 3, 4, 5, 6], 10),
        ([0, 7], [0, 1, 2, 3, 5, 7, 8]), dtype, width,
    )
    np.testing.assert_array_equal(_run(args), [15, 20, 4, 0, 6, 0, 8])
    # A decrease after the last slot and a repeated column both restart lookup.
    args["b_col"] = _array([8, 1, 1, 2, 0, 1])
    np.testing.assert_array_equal(_run(args), [15, 28, 8, 0, 0, 0, 2])
    for missing in ([1, 2, 4, 8], [1, 2, 8, 9]):
        args["b_col"] = _array(missing + [0, 1])
        _run(args, 22)
    for cols, target in [([2, 0, 1], 1), ([0, 0], 0)]:
        bad = _case(([0, 1], [0], [2], 1), ([0, 1], [target], [3], 3),
                    ([0, len(cols)], cols), dtype, width)
        np.testing.assert_array_equal(_run(bad, 22), np.zeros(len(cols)))

    limit = np.finfo(dtype).max
    for values, factors in [
        ([np.inf, -np.inf, 1], [1, 1, 1]),
        ([limit, limit, -limit], [1, 1, 1]),
        ([-limit, limit, 1], [1, 2, 1]),
    ]:
        _run(_case(([0, 3], [0, 1, 2], values, 3), ([0, 1, 2, 3], [0, 0, 0], factors, 1),
                   ([0, 1], [0]), dtype, width), 2)


def _partition(dtype, width):
    a = np.array([[1, 2, 0, 0], [0, 1, -1, 0], [3, 0, 0, 2], [0, 0, 1, 0], [2, 1, 0, 2]])
    b = np.array([[1, 0, 0, 4], [2, -1, 0, 0], [3, 4, 2, 0], [0, 1, 0, 0]])

    def csr(matrix):
        i, j = np.nonzero(matrix)
        return np.r_[0, np.bincount(i, minlength=len(matrix)).cumsum()], j, matrix[i, j], matrix.shape[1]

    def local(rows, inner, cols, mask):
        n = len(cols)
        args = _case(csr(a[rows][:, inner]), csr(b[inner][:, cols]),
                     (np.arange(len(rows) + 1) * n, list(range(n)) * len(rows)), dtype, width, mask=mask)
        return _run(args).reshape(-1, n)

    whole = local(list(range(5)), list(range(4)), list(range(4)), None)
    merged = np.zeros_like(whole)
    for rows, inner, cols, mask in [
        ([0, 1, 2, 3, 4], [3, 0, 1], [3, 1, 0], [1, 0, 1, 0, 1]),
        ([1, 2, 3], [2, 1], [2, 0, 1, 3], [1, 0, 1]),
    ]:
        values = local(rows, inner, cols, mask)
        active = np.asarray(mask, bool)
        assert np.all(values[~active] == -93)
        merged[np.ix_(np.asarray(rows)[active], cols)] = values[active]
    np.testing.assert_array_equal(merged, whole)
    np.testing.assert_array_equal(whole, a.astype(object) @ b.astype(object))


def _exact_composition(dtype, width):
    # A stored zero and cancellation both retain their structural columns.
    sp = pytest.importorskip("scipy.sparse")
    a = np.array([[1, -1, 0], [0, 2, 0], [0, 0, 3]])
    p = np.array([[1, 0], [1, 2], [0, 1]])
    a_pattern = a != 0
    a_pattern[0, 2] = True
    previous = None
    for x, sx, y, sy in [(a, a_pattern, p, p != 0),
                         (p.T, p.T != 0, a @ p, (a_pattern @ (p != 0)))]:
        left = sp.csr_matrix(sx)
        right = sp.csr_matrix(sy)
        pattern = left @ right
        pattern.sort_indices()
        args = _case(
            (left.indptr, left.indices, x[sx], x.shape[1]),
            (right.indptr, right.indices, y[sy], y.shape[1]),
            (pattern.indptr, pattern.indices), dtype, width,
        )
        if previous is not None:
            args["b"] = previous
        expected = x.astype(object) @ y.astype(object)
        np.testing.assert_array_equal((sp.csr_matrix(x) @ sp.csr_matrix(y)).toarray(), expected)
        np.testing.assert_array_equal(_run(args), expected[pattern.toarray()])
        previous = args["out"]


def _composition(dtype, width):
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(71)
    a = rng.normal(size=(40, 40)).astype(dtype)
    p = rng.normal(size=(40, 5)).astype(dtype)
    a[::2, 1::2] = 0
    a[1::2, ::2] = 0
    p[::2, 1::2] = 0
    p[1::2, ::2] = 0
    p[::4, 2] = 0

    def csr(x):
        mat = sp.csr_matrix(x)
        return mat.indptr, mat.indices, mat.data, mat.shape[1]

    def stage(x, y, previous=None):
        pattern = sp.csr_matrix(x != 0) @ sp.csr_matrix(y != 0)
        pattern.sort_indices()
        args = _case(csr(x), csr(y), (pattern.indptr, pattern.indices), dtype, width)
        if previous is not None:
            args["b"] = previous
        values = _run(args)
        assert 0 < pattern.nnz < np.prod(pattern.shape)
        dense = np.zeros(pattern.shape)
        dense[pattern.toarray()] = values
        return args["out"], dense

    buffer, ap = stage(a, p)
    a, p = a.astype(np.float64), p.astype(np.float64)
    ref = (sp.csr_matrix(a) @ sp.csr_matrix(p)).toarray()
    eps = np.finfo(dtype).eps
    gamma = 80 * eps / (1 - 80 * eps)
    bound = gamma * (abs(a) @ abs(p))
    assert np.all(abs(ap - ref) <= bound)
    _, coarse = stage(p.T, ap, buffer)
    expected = (sp.csr_matrix(p.T) @ sp.csr_matrix(ref)).toarray()
    propagated = abs(p.T) @ bound + gamma * (abs(p.T) @ abs(ap))
    assert np.all(abs(coarse - expected) <= propagated)


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_pointer_checks():
    for mask in (None, [1, 0, 1], [1, 0, 0], [0, 0, 0]):
        args = _case(([0, 1, 1, 2], [0, 0], [2, 3], 1), ([0, 2], [0, 1], [1, 1], 2),
                     ([0, 2, 0, 2], [0, 1]), mask=mask)
        np.testing.assert_array_equal(_run(args, 22), [-93, -93])
    for name in ("a_ptr", "b_ptr", "c_ptr"):
        for offsets in ([1, 1], [0, 0], [0, 2**32 + 1]):
            args = _single()
            args[name] = _array(offsets, np.int64)
            out = _run(args, 22)
            if name == "c_ptr":
                assert out[0] == -93
    for name in ("a_ptr", "b_ptr"):
        args = _case(([0, 1, 2, 3], [0, 1, 2], [1, 1, 1], 3),
                     ([0, 1, 2, 3], [0, 0, 0], [1, 1, 1], 1), ([0, 1, 2, 3], [0, 0, 0]))
        args[name] = _array([0, 2, 1, 3])
        _run(args, 22)
    args = _single()
    args["a_slot"] = _array([2**32], np.int64)
    _run(args, 22)


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_zero_dimensions():
    args = _case(([0], [], [], 3), ([0, 1, 1, 1], [3], [2], 4), ([0], []))
    _run(args)
    args["c_ptr"] = _array([1])
    _run(args, 22)
    args = _case(([0, 0, 0], [], [], 0), ([0], [], [], 3), ([0, 1, 2], [0, 2]))
    np.testing.assert_array_equal(_run(args), [0, 0])
    args["a"] = _array([np.nan], np.float32)
    np.testing.assert_array_equal(_run(args), [0, 0])
    _run(_case(([0, 1, 1], [1], [np.nan], 3), ([0, 0, 0, 0], [], [], 0), ([0, 0, 0], [])))


def _suite():
    for dtype in (np.float32, np.float64):
        for width in (np.int32, np.int64):
            _products(dtype, width)
            _column_runs(dtype, width)
            _partition(dtype, width)
            _exact_composition(dtype, width)
            _composition(dtype, width)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
def test_fast():
    _suite()


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_strict():
    _suite()


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_wide_search_window():
    @ti.kernel
    def search(ptr: ti.types.ndarray(), count: ti.i64, result: ti.types.ndarray()):
        for i in range(8):
            lo, hi, valid = sparse._interval(ptr, i + 1, count)
            mid = sparse._midpoint(lo, hi)
            result[i, 0] = lo
            result[i, 1] = mid
            result[i, 2] = mid * 8
            result[i, 3] = 1 if valid else 0

    window = ti.ndarray(ti.i64, shape=(8, 4))
    for boundary in (2**31, 2**32):
        edges = [boundary - 23 + 5 * i for i in range(9)]
        ptr = _array([0, *edges], np.int64)
        search(ptr, edges[-1], window)
        np.testing.assert_array_equal(window.to_numpy(), [[i, i + 2, 8 * (i + 2), 1] for i in edges[:-1]])


def test_limits():
    check = sparse._index_limit
    limit = 2**31 - 2**24
    check((limit - 1, 1), (1, limit), (limit,))
    for n in (limit + 1, 2**31, 2**32):
        with pytest.raises(OverflowError):
            check((n - 1, 1), (1, 1))
        with pytest.raises(OverflowError):
            check((1, 1), (1, n))
        with pytest.raises(OverflowError):
            check((1, 1), (1, 1), (n,))
    check((1, 1), (1, 1), (3699143, 576))
    with pytest.raises(OverflowError):
        check((1, 1), (1, 1), (3699144, 576))


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_wrapper(monkeypatch):
    args = _single()
    for change in [dict(out=args["a"]), dict(status=args["a_col"]), dict(a_shape=(1, 2)),
                   dict(a_ptr=_array([0])), dict(a=_array([1])), dict(b=_array([[1]], np.float32)),
                   dict(row_mask=_array([1, 0])), dict(a_slot=_array([0, 1])),
                   dict(a_shape=(-1, 1)), dict(a_shape=(1.5, 1)), dict(b_shape=(1, 0)),
                   dict(b=_array([2], np.float64)), dict(status=None), dict(status=_array([0])),
                   dict(status=_array(0, np.float32))]:
        with pytest.raises(ti.nw.linalg.FieldLayoutError):
            sparse.spgemm_values_into(**{**args, **change})
    with pytest.raises(OverflowError):
        sparse.spgemm_values_into(**{**args, "b_shape": (1, 2**31)})
    with pytest.raises(OverflowError):
        sparse.spgemm_values_into(**{**args, "a_shape": (2**31 - 2**24, 1)})
    with monkeypatch.context() as patch:
        patch.setattr(impl.get_runtime(), "prog", None)
        with pytest.raises(ti.nw.linalg.FieldLayoutError):
            sparse.spgemm_values_into(**args)
    assert args["status"][None] == -1 and args["out"][0] == -93
    with monkeypatch.context() as patch:
        patch.setattr(impl.get_runtime(), "sync", lambda: pytest.fail("unexpected sync"))
        patch.setattr(runtime_ops, "sync", lambda: pytest.fail("unexpected sync"))
        sparse.spgemm_values_into(**args)
    x = ti.field(ti.f32, shape=(), needs_grad=True, needs_dual=True)
    y = ti.field(ti.f32, shape=(), needs_grad=True, needs_dual=True)

    @ti.ad.no_grad
    def refresh():
        sparse.spgemm_values_into(**args)

    args["out"][0] = -93
    with ti.ad.Tape(loss=y):
        with pytest.raises(ti.TaichiSyntaxError):
            sparse.spgemm_values_into(**args)
        refresh()
    assert args["out"][0] == 6
    with ti.ad.FwdMode(loss=y, param=x):
        with pytest.raises(ti.TaichiSyntaxError):
            sparse.spgemm_values_into(**args)


@test_utils.test(arch=ti.vulkan)
def test_unsupported():
    with pytest.raises(ti.TaichiSyntaxError):
        sparse.spgemm_values_into(**_single())


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_failed_launch_collects(monkeypatch):
    args = _single()
    collections = []

    def fail(*arrays):
        raise RuntimeError("launch failed")

    fail._primal = SimpleNamespace(compiled_kernels={})
    monkeypatch.setattr(sparse._fill, "variant", lambda args: fail)
    monkeypatch.setattr(sparse, "_gc", SimpleNamespace(collect=lambda: collections.append(True)))
    with pytest.raises(RuntimeError, match="launch failed"):
        sparse.spgemm_values_into(**args)
    assert collections == [True]


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_lifetime(tmp_path, monkeypatch):
    # The value read from the configuration changes with the program, so keep the constant.
    arch = ti.cuda if impl.current_cfg().arch == ti.cuda else ti.cpu
    stale = _single()["a"]
    monkeypatch.delenv("TI_OFFLINE_CACHE_FILE_PATH", raising=False)
    monkeypatch.delenv("TI_OFFLINE_CACHE", raising=False)
    ti.reset()
    for attempt in range(2):
        ti.init(arch=arch, offline_cache=True, offline_cache_file_path=str(tmp_path))
        args = _single()
        args.update(a_slot=_array([0]), row_mask=_array([1]))
        larger = _case(([0, 1, 2], [0, 0], [3, 4], 1), ([0, 1], [1], [5], 2),
                       ([0, 1, 2], [1, 1]), slots=[0, 1], mask=[1, 1])
        with pytest.raises(ti.nw.linalg.FieldLayoutError):
            sparse.spgemm_values_into(**{**args, "a": stale})
        sparse.spgemm_values_into(**args)
        ti.sync()
        assert args["status"][None] == 0 and args["out"][0] == 6
        runtime = impl.get_runtime()
        counts = runtime.get_num_compiled_functions(), len(FieldsBuilder._finalized_roots())
        with monkeypatch.context() as patch:
            patch.setattr(sparse._Scalar, "__init__", lambda *a, **kw: pytest.fail("unexpected allocation"))
            for i in range(20):
                sparse.spgemm_values_into(**(larger if i % 2 else args))
        ti.sync()
        assert larger["status"][None] == 0 and larger["out"][1] == 20
        assert counts == (runtime.get_num_compiled_functions(), len(FieldsBuilder._finalized_roots()))
        refs = [weakref.ref(v) for case in (args, larger) for v in case.values() if isinstance(v, sparse._Scalar)]
        del args, larger
        assert all(ref() is None for ref in refs)
        ti.reset()
        files = set(tmp_path.rglob("*.tic"))
        assert files
        if attempt == 0:
            # A cache miss rewrites the compiled file at program teardown.
            for path in files:
                os.utime(path, (1000000000, 1000000000))
            cold = {path: path.stat().st_mtime_ns for path in files}
        else:
            assert {path: path.stat().st_mtime_ns for path in files} == cold
