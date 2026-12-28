# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Dense field operands for fixed sparse fills."""

import numpy as np
import pytest

import taichi as ti
from taichi.lang import impl, runtime_ops
from taichi.lang.mesh import MeshReorderedScalarFieldProxy
from taichi.lang.util import to_taichi_type
from taichi.nw import linalg, sparse
from tests import test_utils


def _operand(data, field, kind="scalar"):
    dtype = to_taichi_type(data.dtype.type)
    if not field:
        result = ti.ndarray(dtype, shape=data.shape)
    elif kind == "matrix":
        result = ti.Matrix.field(3, 3, dtype, shape=data.shape[0], layout=ti.Layout.AOS)
    elif kind == "vector":
        result = ti.Vector.field(data.shape[-1], dtype, shape=data.shape[:-1], layout=ti.Layout.AOS)
    else:
        result = ti.field(dtype, shape=data.shape)
    if data.ndim:
        result.from_numpy(data)
    else:
        result[None] = data.item()
    return result


def _run(mode, dtype, width):
    def make(name, values, dt, shape=None, kind="scalar"):
        field = mode == "fields" or (mode == "mixed" and name in {"out", "src", "map", "mask", "ptr"})
        data = np.asarray(values, dt)
        if field and shape is not None:
            data = data.reshape(shape)
        return _operand(data, field, kind)

    status = make("status", -1, np.int32)
    mask = make("mask", [1, 0, 1], np.int32)
    ptr = make("ptr", [0, 1, 2, 3], width)
    cols = make("cols", [0, 1, 2], np.int32)
    x = make("src", [2, 3, 4], dtype, (1, 3), "vector")
    y = make("b", [3, 4, 5], dtype)
    perm = make("map", [2, 1, 0], width)
    product = make("out", [-9]*3, dtype)
    blocks = make("out", np.full((2, 3, 3), -9), dtype, kind="matrix")
    labels = make("labels", np.tile(np.repeat(np.arange(3), 3), 2), np.int32)
    slots = make("map", [0, 4, 17], width)
    tangent = make("src", [1, 2, 3, 4, 5, 6, 7, 8], dtype, (2, 2, 2))
    dst = make("map", [0, 1, -1, 2, 3, 4, 5, 6], width, (2, 2, 2))
    held = make("held", [7], width)
    assembled = make("out", [-9]*8, dtype)
    rows = make("labels", [0, 0, 1, 1, 2, 2, 2, 2], np.int32)

    def launch():
        sparse.spgemm_values_into(product, ptr, cols, x, ptr, cols, y, ptr, cols, status,
                                  a_shape=(3, 3), b_shape=(3, 3), a_slot=perm, row_mask=mask)
        sparse.csr_to_bsr_values_into(blocks, x, slots, status, local_shape=(3, 6),
                                      row_mask=mask, slot_row=labels, chain=True)
        sparse.assemble_csr_values_into(assembled, tangent, dst, held, status, local_shape=(3, 3),
                                        row_mask=mask, slot_row=rows, chain=True)

    launch()
    ti.sync()
    assert status[None] == 0
    runtime = impl.get_runtime()
    counts = linalg._build_counts.copy(), runtime.get_num_compiled_functions()
    for _ in range(5):
        launch()
    ti.sync()
    assert counts == (linalg._build_counts, runtime.get_num_compiled_functions())
    assert status[None] == 0
    return product.to_numpy(), blocks.to_numpy(), assembled.to_numpy()


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_field_storage():
    for dtype in (np.float32, np.float64):
        for width in (np.int32, np.int64):
            reference = _run("ndarray", dtype, width)
            np.testing.assert_array_equal(reference[0], [12, -9, 10])
            np.testing.assert_array_equal(reference[2], [1, 2, -9, -9, 6, 7, 8, 1])
            expected = np.zeros((2, 3, 3))
            expected[:, 1, :] = -9
            expected[0, 0, 0], expected[1, 2, 2] = 2, 4
            np.testing.assert_array_equal(reference[1], expected)
            kernels = (sparse._fill, sparse._scatter)
            counts = [len(kernel.compiled_kernels) for kernel in kernels]
            for mode in ("fields", "mixed"):
                actual = _run(mode, dtype, width)
                assert [len(kernel.compiled_kernels) for kernel in kernels] == counts
                for a, b in zip(actual, reference):
                    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_block_assembly_and_repeated_slots():
    for dtype in (np.float32, np.float64):
        terms = np.linspace(-0.75, 1, 127, dtype=dtype)
        scale = np.abs(terms.astype(np.float64)).sum()
        factor = len(terms) * np.finfo(dtype).eps
        bound = factor / (1 - factor) * scale
        references = {}
        for storage in ("ndarray", "scalar", "matrix"):
            field = storage != "ndarray"
            out = _operand(np.full((1, 3, 3), -1, dtype), field, storage)
            src = _operand(terms, field)
            slots = _operand(np.full(len(terms), 5, np.int64), field)
            status = _operand(np.array(-1, np.int32), field)
            for op, extra in [(sparse.csr_to_bsr_values_into, ()), (sparse.assemble_csr_values_into, (None,))]:
                op(out, src, slots, *extra, status, local_shape=(3, 3))
                assert status[None] == 0
                result = out.to_numpy().ravel()
                if storage == "ndarray":
                    references[op] = result[5]
                assert abs(result[5] - references[op]) <= 2 * bound
                assert abs(result[5] - terms.astype(np.float64).sum()) <= bound
                assert np.count_nonzero(result) == 1


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_warm_field_calls_use_resident_storage(monkeypatch):
    src = _operand(np.array([[[2, 3]]], np.float32), True)
    slots = _operand(np.array([0, 1], np.int64), True)
    out = _operand(np.zeros((1, 3, 3), np.float32), True, "matrix")
    status = _operand(np.array(-1, np.int32), True)

    def launch():
        sparse.csr_to_bsr_values_into(out, src, slots, status, local_shape=(3, 3))
        sparse.assemble_csr_values_into(out, src, slots, None, status, local_shape=(3, 3), add=True, chain=True)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected host transfer, synchronization or ndarray allocation")

    launch()
    ti.sync()
    src[0, 0, 1] = 7
    with monkeypatch.context() as patch:
        patch.setattr(impl.get_runtime(), "sync", forbidden)
        patch.setattr(runtime_ops, "sync", forbidden)
        patch.setattr(sparse._Scalar, "__init__", forbidden)
        for field in (src, slots, out, status):
            patch.setattr(field, "to_numpy", forbidden)
            patch.setattr(field, "from_numpy", forbidden)
        launch()
    assert status[None] == 0
    np.testing.assert_array_equal(out.to_numpy()[0, 0], [4, 14, 0])


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_refused_storage():
    soa = ti.Vector.field(2, ti.f32, shape=2, layout=ti.Layout.SOA)
    shared, neighbor = ti.field(ti.f32), ti.field(ti.f32)
    ti.root.dense(ti.i, 4).place(shared, neighbor)
    blocked = ti.field(ti.f32)
    ti.root.dense(ti.i, 2).dense(ti.i, 2).place(blocked)
    pointer = ti.field(ti.f32)
    ti.root.pointer(ti.i, 2).dense(ti.i, 2).place(pointer)
    out = ti.field(ti.f32, shape=4)
    dst = ti.field(ti.i32, shape=4)
    status = ti.field(ti.i32, shape=())
    reordered = MeshReorderedScalarFieldProxy(ti.field(ti.f32, shape=4), None, None, dst)
    status[None] = -1
    for src in (soa, shared, blocked, pointer, reordered, out):
        with pytest.raises(linalg.FieldLayoutError, match="tangent"):
            sparse.assemble_csr_values_into(out, src, dst, None, status, local_shape=(2, 2))
    with pytest.raises(linalg.FieldLayoutError, match="out"):
        sparse.assemble_csr_values_into(shared, neighbor, dst, None, status, local_shape=(2, 2))
    assert status[None] == -1


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_field_descriptors():
    status = ti.field(ti.i32, shape=())
    out = ti.field(ti.f32, shape=(1, 2, 2))
    src = ti.field(ti.f32, shape=(2, 2))
    slots = ti.field(ti.i64, shape=4)
    for bad in (src, ti.Matrix.field(1, 2, ti.f32, shape=2), ti.Vector.field(2, ti.f32, shape=2)):
        with pytest.raises(linalg.FieldLayoutError, match="out"):
            sparse.csr_to_bsr_values_into(bad, src, slots, status, local_shape=(2, 2))
    for bad in (ti.field(ti.i32, shape=1), ti.field(ti.f32, shape=())):
        with pytest.raises(linalg.FieldLayoutError, match="status"):
            sparse.csr_to_bsr_values_into(out, src, slots, bad, local_shape=(2, 2))
    with pytest.raises(linalg.FieldLayoutError, match="values"):
        sparse.csr_to_bsr_values_into(out, out, slots, status, local_shape=(2, 2))
    single = ti.field(ti.f32, shape=1)
    with pytest.raises(linalg.FieldLayoutError, match="slot.*overlap"):
        sparse.csr_to_bsr_values_into(out, single, status, status, local_shape=(2, 2))
    with pytest.raises(linalg.FieldLayoutError, match="values"):
        sparse.csr_to_bsr_values_into(out, ti.field(ti.f32, shape=(2, 3)), slots, status, local_shape=(2, 2))
    with pytest.raises(linalg.FieldLayoutError, match="slot"):
        sparse.csr_to_bsr_values_into(out, src, src, status, local_shape=(2, 2))
    with pytest.raises(OverflowError):
        sparse.csr_to_bsr_values_into(out, src, slots, status, local_shape=(2, 2**31))


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_tree_lifetime():
    arch = ti.cuda if impl.current_cfg().arch == ti.cuda else ti.cpu
    for attempt in range(2):
        if attempt:
            ti.reset()
            ti.init(arch=arch, enable_fallback=False)
        status = ti.field(ti.i32, shape=())
        out = ti.field(ti.f32, shape=1)
        dst = ti.field(ti.i32, shape=1)
        dst[0] = 0
        if attempt:
            with pytest.raises(linalg.FieldLayoutError, match="tangent"):
                sparse.assemble_csr_values_into(out, stale, dst, None, status, local_shape=(1, 1))
        stale = ti.field(ti.f32, shape=1)
        stale[0] = 4
        sparse.assemble_csr_values_into(out, stale, dst, None, status, local_shape=(1, 1))
        assert status[None] == 0 and out[0] == 4
        temporary = ti.field(ti.f32)
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, 1).place(temporary)
        tree = builder.finalize()
        temporary[0] = 7
        sparse.assemble_csr_values_into(out, temporary, dst, None, status, local_shape=(1, 1))
        ti.sync()
        assert out[0] == 7
        tree.destroy()
        with pytest.raises(linalg.FieldLayoutError, match="tangent"):
            sparse.assemble_csr_values_into(out, temporary, dst, None, status, local_shape=(1, 1))
