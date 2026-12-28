# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.device_buffer: the memory behind an ndarray or a dense field.

Each layout test writes known values with from_numpy, reads the raw memory back
through the reported ptr, nbytes, shape, element_shape, strides and dtype
(host memory on CPU, cuMemcpyDtoH on CUDA) and compares it with to_numpy.
"""

import ctypes as ct
import math
import sys

import numpy as np
import pytest

import taichi as ti
from taichi._lib import core
from taichi.lang.exception import TaichiRuntimeError
from taichi.lang.util import to_numpy_type
from tests import test_utils
from tests.python.test_nw_cuda_stream import _ROUNDS, _calibrate, _check_order, _delay, cuda, cuda_backend, driver

_ARCHS = [ti.cpu, ti.cuda]
_DTYPES = [ti.f32, ti.f64, ti.i32, ti.i64, ti.i8]
_NDARRAY_ONLY = [ti.f16, ti.i16, ti.u1, ti.u8, ti.u16, ti.u32, ti.u64]
_P = ct.c_void_p
_I = ct.c_int


def _libcuda():
    names = {"linux": ["libcuda.so.1", "libcuda.so"], "win32": ["nvcuda.dll"]}.get(sys.platform, [])
    for name in names:
        try:
            return ct.CDLL(name)
        except OSError:
            continue
    pytest.skip("libcuda cannot be loaded")


def _checked(lib, name, *argtypes):
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = _I

    def call(*args):
        status = fn(*args)
        assert status == 0, f"{name} returned {status}"

    return call


def _on_cuda():
    return core.arch_name(ti.lang.impl.current_cfg().arch) == "cuda"


def _raw(buf):
    """The bytes [ptr, ptr + nbytes) as the consumer would see them."""
    ti.sync()
    if buf.arch == "cpu":
        return ct.string_at(buf.ptr, buf.nbytes)
    host = ct.create_string_buffer(buf.nbytes)
    _checked(_libcuda(), "cuMemcpyDtoH_v2", _P, ct.c_uint64, ct.c_size_t)(host, buf.ptr, buf.nbytes)
    return host.raw


def _view(buf):
    """A numpy array over a host copy of the buffer, using only the reported description."""
    full = tuple(buf.shape) + tuple(buf.element_shape)
    return np.ndarray(full, dtype=to_numpy_type(buf.dtype), buffer=_raw(buf), strides=tuple(buf.strides))


def _extent(buf):
    """Bytes from element 0 to the end of the last element, from the strides."""
    full = tuple(buf.shape) + tuple(buf.element_shape)
    itemsize = np.dtype(to_numpy_type(buf.dtype)).itemsize
    return itemsize + sum((d - 1) * s for d, s in zip(full, buf.strides))


def _c_strides(full, itemsize):
    strides, step = [], itemsize
    for d in reversed(full):
        strides.append(step)
        step *= d
    return tuple(reversed(strides))


def _values(shape, dtype):
    count = math.prod(shape)
    base = np.arange(count).reshape(shape)
    kind = np.dtype(to_numpy_type(dtype)).kind
    if kind == "b":
        return base % 3 == 1
    if kind == "u":
        return (base * 5 + 1).astype(to_numpy_type(dtype))
    if kind == "i":
        offset = 2**40 if dtype == ti.i64 else 0
        return (base * 7 - 3 - offset).astype(to_numpy_type(dtype))
    # Quarters are exact in all three float types, so to_numpy and the raw read compare exactly.
    return (base * 0.25 - 1.5).astype(to_numpy_type(dtype))


def _check(x, dtype, shape, element_shape):
    """Write known values into x, then check the description and the raw read against to_numpy.

    Every accepted buffer, ndarray or field, is C-ordered and contiguous.
    """
    values = _values(tuple(shape) + tuple(element_shape), dtype)
    x.from_numpy(values)
    buf = ti.nw.device_buffer(x)
    itemsize = np.dtype(to_numpy_type(dtype)).itemsize
    assert isinstance(buf.ptr, int) and buf.ptr != 0
    assert buf.dtype == dtype
    # shape, element_shape and strides are tuples, not lists or other sequences.
    assert isinstance(buf.shape, tuple) and buf.shape == tuple(shape)
    assert isinstance(buf.element_shape, tuple) and buf.element_shape == tuple(element_shape)
    assert isinstance(buf.strides, tuple) and len(buf.strides) == len(shape) + len(element_shape)
    assert buf.contiguous is True
    assert buf.strides == _c_strides(tuple(shape) + tuple(element_shape), itemsize)
    expected = dict(version=3, shape=values.shape, strides=values.strides,
                    typestr=values.dtype.str, data=(buf.ptr, False))
    if _on_cuda():
        current = _P()
        _checked(_libcuda(), "cuCtxGetCurrent", ct.POINTER(_P))(ct.byref(current))
        assert current.value is not None and buf.context == current.value
        expected["stream"] = 1
        interface = buf.__cuda_array_interface__
        assert not hasattr(buf, "__array_interface__")
    else:
        assert buf.context is None
        interface = buf.__array_interface__
        assert not hasattr(buf, "__cuda_array_interface__")
    assert interface == expected
    assert interface["data"][1] is False
    assert buf.nbytes == values.size * itemsize
    assert buf.nbytes == _extent(buf)
    assert buf.arch == ("cuda" if _on_cuda() else "cpu")
    np.testing.assert_array_equal(_view(buf), x.to_numpy())
    np.testing.assert_array_equal(_view(buf), values)
    return buf


# Ndarrays: always C-ordered and contiguous.


@pytest.mark.parametrize("dtype", _DTYPES + _NDARRAY_ONLY)
@test_utils.test(arch=_ARCHS)
def test_scalar_ndarray(dtype):
    _check(ti.ndarray(dtype, shape=(5, 3)), dtype, (5, 3), ())


@pytest.mark.parametrize("dtype", _DTYPES + _NDARRAY_ONLY)
@test_utils.test(arch=_ARCHS)
def test_vector_ndarray(dtype):
    _check(ti.Vector.ndarray(3, dtype, shape=(4,)), dtype, (4,), (3,))


@pytest.mark.parametrize("dtype", _DTYPES + _NDARRAY_ONLY)
@test_utils.test(arch=_ARCHS)
def test_matrix_ndarray(dtype):
    _check(ti.Matrix.ndarray(2, 3, dtype, shape=(4, 2)), dtype, (4, 2), (2, 3))


# Fields with contiguous storage: always C order, contiguous True.


@pytest.mark.parametrize("dtype", _DTYPES)
@test_utils.test(arch=_ARCHS)
def test_scalar_field(dtype):
    _check(ti.field(dtype, shape=(6, 5)), dtype, (6, 5), ())


@pytest.mark.parametrize("dtype", _DTYPES)
@test_utils.test(arch=_ARCHS)
def test_vector_field_aos(dtype):
    # A vector field has element_shape (n,), as a tuple (checked in _check).
    _check(ti.Vector.field(3, dtype, shape=7), dtype, (7,), (3,))


@pytest.mark.parametrize("dtype", _DTYPES)
@test_utils.test(arch=_ARCHS)
def test_matrix_field_aos(dtype):
    _check(ti.Matrix.field(2, 3, dtype, shape=(4, 3), layout=ti.Layout.AOS), dtype, (4, 3), (2, 3))


@pytest.mark.parametrize("dtype", _DTYPES)
@test_utils.test(arch=_ARCHS)
def test_field_in_second_block_of_root(dtype):
    # The second block under the root starts at a nonzero offset in the tree.
    first, second = ti.field(dtype), ti.field(dtype)
    ti.root.dense(ti.i, 5).place(first)
    ti.root.dense(ti.ij, (3, 4)).place(second)
    _check(first, dtype, (5,), ())
    _check(second, dtype, (3, 4), ())


@pytest.mark.parametrize("dtype", _DTYPES)
@test_utils.test(arch=_ARCHS)
def test_field_alone_in_fields_builder_tree(dtype):
    # A field placed alone with FieldsBuilder().dense(...).place(f), then finalize().
    builder = ti.FieldsBuilder()
    x = ti.field(dtype)
    builder.dense(ti.ij, (4, 5)).place(x)
    tree = builder.finalize()
    try:
        # Query the separate tree while the default root is empty.
        before = ti.nw.device_buffer(x)
        assert _check(x, dtype, (4, 5), ()) == before
    finally:
        tree.destroy()


@pytest.mark.parametrize("dtype", _DTYPES)
@test_utils.test(arch=_ARCHS)
def test_field_in_fields_builder_tree(dtype):
    # The layout NumerixWeave uses: one scalar field per FieldsBuilder tree under dense.
    trees = []
    fields = []
    for n in (6, 9):
        builder = ti.FieldsBuilder()
        x = ti.field(dtype)
        builder.dense(ti.i, n).place(x)
        trees.append(builder.finalize())
        fields.append((x, n))
    try:
        for x, n in fields:
            _check(x, dtype, (n,), ())
    finally:
        for tree in trees:
            tree.destroy()


# Description fields.


@test_utils.test(arch=ti.cpu)
def test_context_is_none_on_cpu():
    x = ti.ndarray(ti.f32, shape=4)
    y = ti.field(ti.f32, shape=4)
    assert ti.nw.device_buffer(x).context is None
    assert ti.nw.device_buffer(y).context is None
    assert ti.nw.device_buffer(x).arch == ti.nw.device_buffer(y).arch == "cpu"


@test_utils.test(arch=ti.cuda)
def test_context_is_current_cuda_context():
    # context is the device-0 primary context that Taichi makes current after a launch.
    driver = _libcuda()
    x = ti.ndarray(ti.f32, shape=4)
    y = ti.field(ti.f32, shape=4)
    y.fill(1)
    x.fill(1)
    ti.sync()
    current, primary = _P(), _P()
    _checked(driver, "cuCtxGetCurrent", ct.POINTER(_P))(ct.byref(current))
    _checked(driver, "cuDevicePrimaryCtxRetain", ct.POINTER(_P), _I)(ct.byref(primary), 0)
    try:
        assert current.value is not None and current.value == primary.value
        for buf in (ti.nw.device_buffer(x), ti.nw.device_buffer(y)):
            assert isinstance(buf.context, int)
            assert buf.context == current.value
            assert buf.arch == "cuda"
    finally:
        _checked(driver, "cuDevicePrimaryCtxRelease_v2", _I)(0)


@test_utils.test(arch=_ARCHS)
def test_description_is_frozen():
    buf = ti.nw.device_buffer(ti.ndarray(ti.f32, shape=4))
    with pytest.raises(AttributeError):
        buf.ptr = 0


# Refusals.


@pytest.mark.parametrize("sparse", ["pointer", "bitmasked", "dynamic"])
@test_utils.test(arch=_ARCHS, require=ti.extension.sparse)
def test_sparse_field_is_refused(sparse):
    x = ti.field(ti.f32)
    if sparse == "pointer":
        ti.root.pointer(ti.i, 4).dense(ti.i, 4).place(x)
    elif sparse == "bitmasked":
        ti.root.bitmasked(ti.i, 16).place(x)
    else:
        ti.root.dynamic(ti.i, 16, chunk_size=4).place(x)
    with pytest.raises(TypeError):
        ti.nw.device_buffer(x)


@test_utils.test(arch=_ARCHS, require=ti.extension.sparse)
def test_dense_field_under_pointer_is_refused():
    # Only the path from the root counts: dense below a pointer is still refused.
    x = ti.field(ti.f32)
    ti.root.dense(ti.i, 2).pointer(ti.i, 2).dense(ti.i, 4).place(x)
    with pytest.raises(TypeError):
        ti.nw.device_buffer(x)


@test_utils.test(arch=_ARCHS, require=ti.extension.quant_basic)
def test_quantized_field_is_refused():
    x = ti.field(dtype=ti.types.quant.int(8, True))
    bitpack = ti.BitpackedFields(max_num_bits=32)
    bitpack.place(x)
    ti.root.dense(ti.i, 4).place(bitpack)
    with pytest.raises(TypeError):
        ti.nw.device_buffer(x)


@pytest.mark.parametrize("dtype", _DTYPES)
@test_utils.test(arch=_ARCHS)
def test_matrix_field_soa_is_refused(dtype):
    # SOA stores each component as its own array: strided, so refused rather than described.
    x = ti.Matrix.field(2, 3, dtype, shape=(4, 3), layout=ti.Layout.SOA)
    with pytest.raises(TypeError):
        ti.nw.device_buffer(x)


@pytest.mark.parametrize("dtype", _DTYPES)
@test_utils.test(arch=_ARCHS)
def test_vector_field_soa_is_refused(dtype):
    x = ti.Vector.field(3, dtype, shape=8, layout=ti.Layout.SOA)
    with pytest.raises(TypeError):
        ti.nw.device_buffer(x)


@test_utils.test(arch=_ARCHS)
def test_fields_sharing_a_dense_block_are_refused():
    # Two fields placed together interleave in one cell: both are refused.
    a, b = ti.field(ti.f32), ti.field(ti.f32)
    ti.root.dense(ti.i, 16).place(a, b)
    with pytest.raises(TypeError):
        ti.nw.device_buffer(a)
    with pytest.raises(TypeError):
        ti.nw.device_buffer(b)


@pytest.mark.parametrize("axes", ["ji", "ii"])
@test_utils.test(arch=_ARCHS)
def test_blocked_dense_field_is_refused(axes):
    # Nested dense below the root: column-major ("ji") and blocked over one axis ("ii").
    x = ti.field(ti.f64)
    if axes == "ji":
        ti.root.dense(ti.j, 3).dense(ti.i, 4).place(x)
    else:
        ti.root.dense(ti.i, 4).dense(ti.i, 4).place(x)
    with pytest.raises(TypeError):
        ti.nw.device_buffer(x)


@test_utils.test(arch=_ARCHS)
def test_field_of_destroyed_tree_is_refused():
    builder = ti.FieldsBuilder()
    x = ti.field(ti.f32)
    builder.dense(ti.i, 8).place(x)
    tree = builder.finalize()
    assert ti.nw.device_buffer(x).ptr != 0
    tree.destroy()
    with pytest.raises(TypeError):
        ti.nw.device_buffer(x)


@pytest.mark.parametrize("value", [np.zeros(4, dtype=np.float32), 3, None, [1.0, 2.0]])
@test_utils.test(arch=ti.cpu)
def test_other_objects_are_refused(value):
    with pytest.raises(TypeError):
        ti.nw.device_buffer(value)


@test_utils.test(arch=[ti.vulkan, ti.metal, ti.opengl, ti.gles])
def test_wrong_backend_raises_naming_it():
    # Same refusal as cuda_stream(): TaichiRuntimeError naming the current backend.
    # Skipped where none of these backends is available.
    arch = core.arch_name(ti.lang.impl.current_cfg().arch)
    x = ti.ndarray(ti.f32, shape=4)
    with pytest.raises(TaichiRuntimeError, match=arch):
        ti.nw.device_buffer(x)


# Materialization, SNode trees and address stability.


@pytest.mark.parametrize("dtype", _NDARRAY_ONLY)
@test_utils.test(arch=_ARCHS)
def test_unsupported_field_dtype(dtype):
    x = ti.field(dtype, shape=4)
    with pytest.raises(TypeError, match="device_buffer supports fields of dtype"):
        ti.nw.device_buffer(x)


@test_utils.test(arch=_ARCHS)
def test_unfinalized_builder_is_refused():
    builder = ti.FieldsBuilder()
    x = ti.field(ti.i32)
    builder.dense(ti.i, 4).place(x)
    try:
        with pytest.raises(TaichiRuntimeError, match="is not finalized"):
            ti.nw.device_buffer(x)
    finally:
        builder.finalize().destroy()


@test_utils.test(arch=_ARCHS)
def test_fresh_field_without_prior_launch():
    # device_buffer materializes the pending field; the address it reports is the one
    # later host writes go to.
    x = ti.field(ti.f32, shape=8)
    buf = ti.nw.device_buffer(x)
    assert buf.ptr != 0 and tuple(buf.shape) == (8,)
    values = _values((8,), ti.f32)
    x.from_numpy(values)
    assert ti.nw.device_buffer(x).ptr == buf.ptr
    np.testing.assert_array_equal(_view(buf), values)


@test_utils.test(arch=_ARCHS)
def test_no_snode_tree_added():
    # A field allocated by device_buffer would add a tree, and the process is capped
    # at 512 live trees. With nothing pending the count must not move, on accepted
    # and on refused calls alike.
    x = ti.field(ti.f32, shape=8)
    m = ti.Matrix.field(2, 2, ti.f64, shape=3, layout=ti.Layout.AOS)
    first, second = ti.field(ti.i32), ti.field(ti.i32)
    ti.root.dense(ti.i, 4).place(first)
    ti.root.dense(ti.ij, (2, 3)).place(second)
    soa = ti.Matrix.field(2, 2, ti.f64, shape=3, layout=ti.Layout.SOA)
    a, b = ti.field(ti.i32), ti.field(ti.i32)
    ti.root.dense(ti.i, 4).place(a, b)
    arr = ti.Vector.ndarray(3, ti.f32, shape=5)
    builder = ti.FieldsBuilder()
    y = ti.field(ti.f64)
    builder.dense(ti.i, 6).place(y)
    tree = builder.finalize()
    try:
        x.fill(0)  # materializes every pending field
        prog = ti.lang.impl.get_runtime().prog
        before = prog.get_snode_tree_size()
        for _ in range(3):
            for target in (x, m, first, second, arr, y):
                ti.nw.device_buffer(target)
            for target in (soa, a, b):
                with pytest.raises(TypeError):
                    ti.nw.device_buffer(target)
        assert prog.get_snode_tree_size() == before
    finally:
        tree.destroy()


@test_utils.test(arch=_ARCHS)
def test_address_stable_across_launches_and_sync():
    x = ti.field(ti.f32, shape=16)
    arr = ti.ndarray(ti.f32, shape=16)

    @ti.kernel
    def bump(arr: ti.types.ndarray()):
        for i in x:
            x[i] += 1
            arr[i] += 2

    arr.fill(0)
    field_ptr = ti.nw.device_buffer(x).ptr
    array_ptr = ti.nw.device_buffer(arr).ptr
    for _ in range(3):
        bump(arr)
        assert ti.nw.device_buffer(x).ptr == field_ptr
        assert ti.nw.device_buffer(arr).ptr == array_ptr
        ti.sync()
        assert ti.nw.device_buffer(x).ptr == field_ptr
        assert ti.nw.device_buffer(arr).ptr == array_ptr
    # Materializing a later field does not move an earlier one.
    later = ti.field(ti.f32, shape=4)
    later.fill(0)
    assert ti.nw.device_buffer(x).ptr == field_ptr
    np.testing.assert_array_equal(_view(ti.nw.device_buffer(x)), np.full(16, 3, np.float32))
    np.testing.assert_array_equal(_view(ti.nw.device_buffer(arr)), np.full(16, 6, np.float32))


# An NCCL-style consumer on the launch stream.


@test_utils.test(arch=ti.cuda)
def test_driver_copy_on_launch_stream_between_kernels():
    # A copy queued on cuda_stream() between two launches is ordered after the first
    # and before the second, without a host wait.
    driver = _libcuda()
    copy = _checked(driver, "cuMemcpyDtoDAsync_v2", ct.c_uint64, ct.c_uint64, ct.c_size_t, _P)
    n = 1 << 16
    src = ti.ndarray(ti.f64, shape=n)
    dst = ti.ndarray(ti.f64, shape=n)
    out = ti.ndarray(ti.f64, shape=n)

    @ti.kernel
    def write(src: ti.types.ndarray(), r: ti.i32):
        for i in src:
            src[i] = r * n + i

    @ti.kernel
    def read(dst: ti.types.ndarray(), out: ti.types.ndarray()):
        for i in dst:
            out[i] = 2 * dst[i]

    s, d = ti.nw.device_buffer(src), ti.nw.device_buffer(dst)
    assert s.contiguous and d.contiguous and s.nbytes == d.nbytes == n * 8
    stream = ti.nw.cuda_stream()
    for r in range(1, 4):
        write(src, r)
        copy(d.ptr, s.ptr, s.nbytes, stream)
        read(dst, out)
        expected = 2 * (r * n + np.arange(n, dtype=np.float64))
        np.testing.assert_array_equal(out.to_numpy(), expected)


@pytest.mark.skipif(not hasattr(core, "nw_cuda_stream"), reason="wheel lacks the CUDA stream binding")
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
@pytest.mark.parametrize("kind", ["field", "ndarray"])
def test_driver_copy_ordered_by_launch_stream(driver, kind, dtype):
    # Write, copy and check run back to back with no host wait. On cuda_stream() the
    # copy between device_buffer addresses sees every write and the check sees every
    # copy. The nonblocking control must detect stale elements to demonstrate
    # that the checker can detect an ordering violation.
    n = 2**22
    if kind == "field":
        a, b = ti.field(dtype, shape=n), ti.field(dtype, shape=n)
        arg = ti.template()
    else:
        a, b = ti.ndarray(dtype, shape=n), ti.ndarray(dtype, shape=n)
        arg = ti.types.ndarray()
    scratch = ti.field(ti.u32, shape=n)
    bad = ti.field(ti.i32, shape=())

    @ti.func
    def value(i, r):
        # Below 2**24 for every round, so exact in f32 and distinct from the previous round.
        return ti.cast(r * 4096 + i % 4096, dtype)

    @ti.kernel
    def write(a: arg, r: ti.i32, reps: ti.i32):
        for i in range(n):
            scratch[i] = _delay(i, r, reps)
            a[i] = value(i, r)

    @ti.kernel
    def check(b: arg, r: ti.i32):
        for i in range(n):
            if b[i] != value(i, r):
                bad[None] += 1

    src, dst = ti.nw.device_buffer(a), ti.nw.device_buffer(b)
    nbytes = n * np.dtype(to_numpy_type(dtype)).itemsize
    assert src.contiguous and dst.contiguous and src.nbytes == dst.nbytes == nbytes
    assert src.arch == dst.arch == "cuda" and src.context == dst.context
    reps = _calibrate(lambda r, reps: write(a, r, reps))
    copy = _checked(driver, "cuMemcpyDtoDAsync_v2", ct.c_uint64, ct.c_uint64, ct.c_size_t, _P)

    def run(stream):
        for r in range(1, _ROUNDS + 1):
            write(a, r, reps)
            copy(dst.ptr, src.ptr, src.nbytes, stream)
            check(b, r)

    _check_order(driver, bad, run)


# Capability entry.


def test_supports_device_buffer():
    # ti.cpu is the host arch (x64 or arm64); the entry's "cpu" matches either name.
    assert ti.nw.supports("runtime.device_buffer", arch=ti.cpu)
    assert core.arch_name(ti.cpu) in ("x64", "arm64")
    assert ti.nw.supports("runtime.device_buffer", arch=core.arch_name(ti.cpu))
    assert ti.nw.supports("runtime.device_buffer", arch="x64")
    assert ti.nw.supports("runtime.device_buffer", arch="arm64")
    assert ti.nw.supports("runtime.device_buffer", arch="cpu")
    assert ti.nw.supports("runtime.device_buffer", arch=ti.cuda)
    assert ti.nw.supports("runtime.device_buffer", arch="cuda")
    assert "runtime.device_buffer" in ti.nw.capabilities()["operations"]
