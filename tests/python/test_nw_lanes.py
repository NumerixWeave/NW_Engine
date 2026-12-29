# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Packed local lane reductions."""

import numpy as np
import pytest

import taichi as ti
from tests import test_utils


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@test_utils.test(arch=ti.cpu)
def test_lanes(dtype):
    reduce = ti.nw.linalg.reduce_lanes_into
    x = np.tile(np.array([-3, 2, 1], dtype=dtype), (128, 1))
    out = np.full(129, 42, dtype=dtype)
    for op, transform, expected in [
        ("sum", None, 0), ("sum", "square", 14), ("min", None, -3),
        ("max", None, 2), ("min", "abs", 1), ("max", "abs", 3),
    ]:
        reduce(out, x, op=op, transform=transform)
        assert np.all(out[:128] == expected) and out[-1] == 42
        reduce(out, np.empty((128, 0), dtype=dtype), op=op)
        assert np.all(out[:128] == ti.nw.linalg.lane_identity(op, x.dtype))
    for y in (x[0], x):
        reduce(out, x, y)
        assert np.all(out[:128] == 14)
    if dtype in (np.int32, np.int64):
        reduce(out, x, op="or")
        assert np.all(out[:128] == -1)
        reduce(out, np.empty((128, 0), dtype=dtype), op="or")
        assert np.all(out[:128] == 0)


@test_utils.test(arch=ti.cpu)
def test_lane_views():
    mask = ti.field(ti.i32, shape=3)
    valid = ti.field(ti.i32, shape=())
    field = ti.field(ti.f64, shape=2)
    array = ti.ndarray(ti.f64, shape=2)
    mask.from_numpy(np.array([1, 1, 0], np.int32))
    x = np.array([[2**24, 1, -1]], np.float32)
    for out in (field, array):
        out.fill(7)
        for enabled in (0, 1):
            valid[None] = enabled
            ti.nw.linalg.reduce_lanes_into(out, x, mask=mask, valid=valid)
            assert out[0] == (2**24 + 1 if enabled else 7)
            assert out[1] == 7
    buf = ti.nw.device_buffer(array)
    view = np.asarray(buf)
    assert view.ctypes.data == buf.ptr
    view[0] = 11
    assert array[0] == 11
    torch = pytest.importorskip("torch")
    assert torch.as_tensor(view).data_ptr() == buf.ptr


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64, ti.i32, ti.i64])
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_field_output_makes_the_kernel(dtype):
    """The dtype of a field is another object than ``ti.f64``; the kernel made from it serves every output."""
    la = ti.nw.linalg
    x = ti.field(dtype, shape=(2, 3))
    x.from_numpy(np.array([[1, 2, 3], [4, 5, 6]], ti.lang.util.to_numpy_type(dtype)))
    # Kernels are kept per dtype for the whole process.
    la._lane_kernel.cache_clear()
    for out in (ti.field(dtype, shape=2), ti.ndarray(dtype, shape=2)):
        la.reduce_lanes_into(out, x)
        assert out.to_numpy().tolist() == [6, 15]


@pytest.mark.parametrize("n", [0, 17, 128, 131, 128**2 + 3])
@pytest.mark.parametrize("k", [1, 128])
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_lane_tree(k, n):
    from taichi.lang import impl

    la = ti.nw.linalg
    runtime = impl.get_runtime()
    data = np.random.default_rng(17).choice([-0.5, 0.5], (k, n)).astype(np.float32)
    # Taichi-owned arrays require positive extents.
    x = ti.ndarray(ti.f32, shape=(k, max(n, 1)))
    mask = ti.field(ti.i32, shape=max(n, 1))
    out = ti.ndarray(ti.f32, shape=k)
    if n:
        x.from_numpy(data)
        mask.from_numpy((np.arange(n) % 3 != 0).astype(np.int32))
    else:
        x = data
        mask = None
        if impl.current_cfg().arch == ti.cuda:
            torch = pytest.importorskip("torch")
            if not torch.cuda.is_available():
                pytest.skip("Empty CUDA input requires Torch")
            x = torch.empty((k, 0), device="cuda:0")

    la.reduce_lanes_into(out, x, mask=mask)
    first = out.to_numpy()
    ref = data[:, np.arange(n) % 3 != 0].astype(np.float64)
    np.testing.assert_array_equal(first, ref.sum(axis=1))

    def storage():
        return {key: id(buf) for key, buf in la._LANE_BANKS.get(runtime, {}).items()}

    before = storage()
    assert bool(before) == (n > 128)
    count = runtime.get_num_compiled_functions()
    for _ in range(5):
        la.reduce_lanes_into(out, x, mask=mask)
        assert out.to_numpy().tobytes() == first.tobytes()
    assert before == storage()
    assert runtime.get_num_compiled_functions() == count


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_masked_signed_max():
    x = ti.ndarray(ti.i32, shape=(2, 257))
    mask = ti.field(ti.i32, shape=257)
    out = ti.ndarray(ti.i32, shape=2)
    x.from_numpy(np.stack([np.full(257, -(2**31), np.int32), np.full(257, 3, np.int32)]))
    mask[128] = 1
    ti.nw.linalg.reduce_lanes_into(out, x, op="max", mask=mask)
    assert out.to_numpy().tolist() == [-(2**31), 3]


@pytest.mark.parametrize("element", [(), (3,), (2, 2)])
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_basis_grid(element):
    from taichi.lang import impl

    def field(shape):
        if not element:
            return ti.field(ti.f32, shape=shape)
        if len(element) == 1:
            return ti.Vector.field(3, ti.f32, shape=shape)
        return ti.Matrix.field(2, 2, ti.f32, shape=shape)

    grid = (2, 3, 23)
    x = field((101,) + grid)
    y = field(grid)
    mask = ti.field(ti.i32, shape=grid)
    out = ti.ndarray(ti.f64, shape=103)
    rng = np.random.default_rng(5)
    a = rng.standard_normal((101,) + grid + element).astype(np.float32)
    b = rng.standard_normal(grid + element).astype(np.float32)
    owned = rng.integers(0, 2, grid, dtype=np.int32)
    x.from_numpy(a)
    y.from_numpy(b)
    mask.from_numpy(owned)
    shared = b[owned != 0].astype(np.float64).ravel()
    ref = a[:, owned != 0].astype(np.float64).reshape(101, -1) @ shared
    runtime = impl.get_runtime()
    la = ti.nw.linalg
    for count in (2, 8, 32, 101, 1):
        out.fill(-7)
        la.reduce_lanes_into(out, x, y, lanes=count, y_norm=True, mask=mask)
        result = out.to_numpy()
        np.testing.assert_allclose(result[:count], ref[:count], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result[count], shared @ shared, rtol=1e-12)
        assert np.all(result[count + 1:] == -7)
        state = runtime.get_num_compiled_functions(), tuple(map(id, la._LANE_BANKS[runtime].values()))
        if count == 2:
            first = state
        assert state == first


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_component_lanes():
    grid = (3, 47)
    x = ti.Vector.field(8, ti.f32, shape=grid)
    y = ti.field(ti.f32, shape=grid)
    mask = ti.ndarray(ti.i32, shape=grid)
    out = ti.ndarray(ti.f64, shape=9)
    a = np.arange(141 * 8, dtype=np.float32).reshape(grid + (8,))
    b = np.arange(141, dtype=np.float32).reshape(grid)
    owned = (b % 2).astype(np.int32)
    x.from_numpy(a)
    y.from_numpy(b)
    mask.from_numpy(owned)
    out.fill(-1)
    ti.nw.linalg.reduce_lanes_into(out, x, y, lanes=5, mask=mask, y_norm=True)
    ref = a.reshape(-1, 8).astype(np.float64).T @ (b * owned).ravel()
    np.testing.assert_allclose(out.to_numpy(), np.r_[ref[:5], (b * b * owned).sum(), -1, -1, -1])


@test_utils.test(arch=ti.cpu)
def test_lane_validation():
    x = np.ones((4, 2, 3), np.float32)
    y = x[0]
    out = np.empty(4, np.float64)
    la = ti.nw.linalg
    for count in (0, 5, 1.5, True):
        with pytest.raises(la.FieldLayoutError):
            la.reduce_lanes_into(out, x, y, lanes=count)
    with pytest.raises(la.FieldLayoutError):
        la.reduce_lanes_into(out, tuple(x), y)
    with pytest.raises(la.FieldLayoutError):
        la.reduce_lanes_into(out, x, y, y_norm=True)
    with pytest.raises(la.FieldLayoutError):
        la.reduce_lanes_into(out, x, y, mask=np.ones(6, np.int32))
    for rhs in (None, x):
        with pytest.raises(la.FieldLayoutError, match="shared"):
            la.reduce_lanes_into(np.empty(5), x, rhs, y_norm=True)
    with pytest.raises(la.FieldLayoutError, match="overlaps"):
        la.reduce_lanes_into(x.ravel()[1:5], x, y)
    la.reduce_lanes_into(out, x, y, mask=np.eye(2, 3, dtype=np.int32))
    np.testing.assert_array_equal(out, np.full(4, 2))


@pytest.mark.parametrize("op", ["sum", "max", "min", "or"])
@test_utils.test(arch=ti.cpu)
def test_partial_combinations(op):
    x = np.arange(128**2 + 19, dtype=np.int64).reshape(1, -1)
    x[0, 129] = -99
    out = np.empty(1, dtype=np.int64)
    ti.nw.linalg.reduce_lanes_into(out, x, op=op)
    expected = {"sum": np.add, "max": np.maximum, "min": np.minimum, "or": np.bitwise_or}
    assert out[0] == expected[op].reduce(x[0])


@pytest.mark.parametrize("n, width", [(0, 1), (128, 1), (129, 8), (4096, 128),
                                      (4097, 256), (1000000, 32768), (9000000, 262144)])
def test_cuda_lane_plan(n, width):
    workers, levels = ti.nw.linalg._lane_plan(n, True)
    assert workers == width
    for parents, children, stride in levels:
        assert children == workers and stride == 1
        assert children % parents == 0 and 1 < children // parents <= 128
        workers = parents
    assert workers == 1


@test_utils.test(arch=ti.cuda)
def test_cuda_large_lane_tree():
    n = 1000003
    x = ti.ndarray(ti.f32, shape=(2, n))
    y = ti.ndarray(ti.f32, shape=n)
    out = ti.ndarray(ti.f64, shape=3)
    rng = np.random.default_rng(14)
    a = rng.standard_normal((2, n)).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float32)
    x.from_numpy(a)
    y.from_numpy(b)
    shared = b.astype(np.float64)
    ref = np.r_[a.astype(np.float64) @ shared, shared @ shared]
    for attempt in range(3):
        ti.nw.linalg.reduce_lanes_into(out, x, y, y_norm=True)
        actual = out.to_numpy()
        np.testing.assert_allclose(actual, ref, rtol=1e-12, atol=1e-10)
        if attempt == 0:
            first = actual.tobytes()
        assert actual.tobytes() == first


def test_lane_index_limit():
    limit = 2**31 - 2**24
    check = ti.nw.linalg._lane_limits
    check(1, limit, limit)
    for args in ((2, limit // 2 + 1, 1), (1, 1, limit + 1)):
        with pytest.raises(OverflowError):
            check(*args)


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_lane_bank_replacement():
    import weakref
    from taichi.lang import impl

    la = ti.nw.linalg
    out = ti.ndarray(ti.f32, shape=3)
    old = None
    # 257 and 258 share a worker bucket, so replacement cannot rely on
    # another compilation to collect the previous array.
    for n in (257, 258, 513, 257, 513):
        x = ti.ndarray(ti.f32, shape=(2, n))
        y = ti.ndarray(ti.f32, shape=n)
        la.reduce_lanes_into(out, x, y)
        banks = la._LANE_BANKS[impl.get_runtime()]
        assert len(banks) == 1
        if old is not None:
            assert old() is None
        old = weakref.ref(next(iter(banks.values()))[1])
        la.reduce_lanes_into(out, x, y, y_norm=True)
        assert len(banks) == 1 and next(iter(banks.values()))[1] is old()
        assert old().shape[0] == 3


@pytest.mark.parametrize("dtype", [ti.i32, ti.i64])
@test_utils.test(arch=ti.cuda)
def test_cuda_integer_passes(dtype):
    x = ti.ndarray(dtype, shape=(1, 8193))
    out = ti.ndarray(dtype, shape=1)
    valid = ti.field(ti.i32, shape=())
    data = np.full((1, 8193), 2, dtype=np.int32 if dtype == ti.i32 else np.int64)
    data[0, 0], data[0, -1] = 1, 4
    x.from_numpy(data)
    out.fill(19)
    ti.nw.linalg.reduce_lanes_into(out, x, op="or", valid=valid)
    assert out[0] == 19
    valid[None] = 1
    for op, expected in (("min", 1), ("max", 4), ("or", 7)):
        ti.nw.linalg.reduce_lanes_into(out, x, op=op, valid=valid)
        assert out[0] == expected


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_queued_paired_vectors():
    shape = (2, 5001)
    a, b = (ti.Vector.field(3, ti.f32, shape=shape) for _ in range(2))
    first, second = (ti.ndarray(ti.f32, shape=2) for _ in range(2))
    a.from_numpy(np.full(shape + (3,), 2, np.float32))
    b.from_numpy(np.full(shape + (3,), 3, np.float32))
    reduce = ti.nw.linalg.reduce_lanes_into
    reduce(first, a, b)
    reduce(second, b, b)
    np.testing.assert_array_equal(first.to_numpy(), np.full(2, 5001 * 18))
    np.testing.assert_array_equal(second.to_numpy(), np.full(2, 5001 * 27))


@test_utils.test(arch=ti.cuda)
def test_empty_device_view():
    from unittest.mock import patch

    la = ti.nw.linalg
    owner = ti.ndarray(ti.i32, shape=(2, 1))
    out = ti.ndarray(ti.i32, shape=2)
    # Device allocations require positive extents. Supply an empty logical view.
    view = la._FieldView(ti.nw.device_buffer(owner).ptr, 0, (2, 0), ti.i32)
    with patch.object(la, "_lane_operand", return_value=(view, ti.i32, (2, 0), ())):
        for op in ("sum", "min", "max", "or"):
            la.reduce_lanes_into(out, owner, op=op)
            np.testing.assert_array_equal(out.to_numpy(), np.full(2, la.lane_identity(op, ti.i32)))


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_large_worker_boundary():
    from taichi.lang import impl

    n = (2**23 if impl.current_cfg().arch == ti.cuda else 2**21) + 1
    x = ti.ndarray(ti.i32, shape=(1, n))
    out = ti.ndarray(ti.i32, shape=1)
    x.fill(1)
    ti.nw.linalg.reduce_lanes_into(out, x)
    assert out[0] == n


@test_utils.test(arch=ti.cpu)
def test_borrowed_output_overlap():
    for basis in (ti.field(ti.f32, shape=(2, 8)), ti.ndarray(ti.f32, shape=(2, 8))):
        out = np.asarray(ti.nw.device_buffer(basis)).reshape(-1)[3:5]
        with pytest.raises(ti.nw.linalg.FieldLayoutError, match="overlaps"):
            ti.nw.linalg.reduce_lanes_into(out, basis)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_lane_identity_bits(dtype):
    expected = {"sum": 0}
    if dtype in (np.float32, np.float64):
        expected.update(min=np.inf, max=-np.inf)
    else:
        expected.update(min=np.iinfo(dtype).max, max=np.iinfo(dtype).min)
        expected["or"] = 0
    for op, value in expected.items():
        actual = ti.nw.linalg.lane_identity(op, np.dtype(dtype))
        assert dtype(actual).tobytes() == dtype(value).tobytes()


def _check_lane_extrema(n, dtype, host_type):
    reduce = ti.nw.linalg.reduce_lanes_into
    mask = ti.ndarray(ti.i32, shape=n)
    data = np.ones((7, n), dtype=host_type)
    data[0] = np.inf
    data[1] = -np.inf
    data[2] = np.nan
    data[3, 0] = np.nan
    data[4, -1] = -np.nan
    data[5, n // 2] = np.nan
    data[6, 0], data[6, -1] = -7, 4
    x = ti.ndarray(dtype, shape=data.shape)
    out = ti.ndarray(dtype, shape=7)
    x.from_numpy(data)
    reduce(out, x)
    assert np.isnan(out.to_numpy()[2:6]).all()
    wide = ti.ndarray(ti.f64, shape=7) if dtype == ti.f32 else None
    for op, identity, finite in (("min", np.inf, -7), ("max", -np.inf, 4)):
        reduce(out, x, op=op)
        result = out.to_numpy()
        np.testing.assert_array_equal(result[:2], [np.inf, -np.inf])
        assert np.isnan(result[2:6]).all()
        assert result[6] == finite
        if wide is not None:
            reduce(wide, x, op=op)
            np.testing.assert_array_equal(wide.to_numpy(), result.astype(np.float64))

        reduce(out, x, op=op, transform="abs")
        result = out.to_numpy()
        assert np.isposinf(result[:2]).all()
        assert np.isnan(result[2:6]).all()
        assert result[6] == (1 if op == "min" else 7)

        selected = np.ones(n, np.int32)
        selected[0] = 0
        mask.from_numpy(selected)
        reduce(out, x, op=op, mask=mask)
        result = out.to_numpy()
        assert result[3] == 1 and np.isnan(result[4:6]).all()
        mask.fill(0)
        reduce(out, x, op=op, mask=mask)
        assert out.to_numpy().tobytes() == np.full(7, identity, dtype=host_type).tobytes()


def _check_extrema_sizes():
    for n in (3, 100, 9000, 200000):
        for dtype, host in ((ti.f32, np.float32), (ti.f64, np.float64)):
            _check_lane_extrema(n, dtype, host)
        mask = ti.ndarray(ti.i32, shape=n)
        mask.fill(0)
        for dtype, host in ((ti.i32, np.int32), (ti.i64, np.int64)):
            x = ti.ndarray(dtype, shape=(1, n))
            out = ti.ndarray(dtype, shape=1)
            x.fill(1)
            for op in ("min", "max", "or", "sum"):
                ti.nw.linalg.reduce_lanes_into(out, x, op=op, mask=mask)
                expected = {"min": np.iinfo(host).max, "max": np.iinfo(host).min}.get(op, 0)
                assert out.to_numpy().tobytes() == host(expected).tobytes()


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
def test_lane_extrema_fast():
    _check_extrema_sizes()


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_lane_extrema_strict():
    _check_extrema_sizes()


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_lane_output_interface_alone():
    owner = ti.ndarray(ti.f32, shape=1)
    x = ti.ndarray(ti.f32, shape=(1, 3))
    buf = ti.nw.device_buffer(owner)

    class InterfaceOnly:
        __cuda_array_interface__ = {}

    for out in (buf, InterfaceOnly()):
        with pytest.raises(ti.nw.linalg.FieldLayoutError):
            ti.nw.linalg.reduce_lanes_into(out, x, op="min")
