# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Descriptors, views and launches that ti.nw.linalg keeps on a field between calls.

They are used again only while the components of the field and their SNode
trees are the recorded ones: these tests count constructions on repeated calls
and change the storage under a field in each way that must invalidate them.
"""

from contextlib import contextmanager

import numpy as np
import pytest

import taichi as ti
from taichi._lib import core as _ti_core
from taichi.lang import kernel_impl
from taichi.lang import mesh as ti_mesh
from taichi.lang import shell
from taichi.lang.enums import AutodiffMode
from taichi.lang.exception import TaichiRuntimeError
from taichi.nw import linalg as la
from tests import test_utils

_ARCHS = [ti.cpu, ti.cuda]


def _fields(kind, dtype):
    if kind == "scalar":
        return [ti.field(dtype, shape=5) for _ in range(2)]
    if kind == "vector":
        return [ti.Vector.field(6, dtype, shape=5) for _ in range(2)]
    if kind == "matrix":
        return [ti.Matrix.field(3, 3, dtype, shape=5) for _ in range(2)]
    # One dense SNode per component: no view, so the template kernels run.
    pair = [ti.Vector.field(3, dtype) for _ in range(2)]
    for field in pair:
        for k in range(3):
            ti.root.dense(ti.i, 5).place(field.get_scalar_field(k))
    return pair


def _own_tree(dtype, length):
    field = ti.field(dtype)
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, length).place(field)
    return field, builder.finalize()


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("kind", ["scalar", "vector", "matrix", "soa"])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_repeated_calls_build_no_descriptor_and_no_view(kind, dtype):
    x, y = _fields(kind, dtype)
    out = ti.field(dtype, shape=())
    alpha = ti.field(dtype, shape=())
    finite = ti.field(ti.i32, shape=())
    valid = ti.field(ti.i32, shape=())
    mask = ti.field(ti.i32, shape=5)
    x.fill(1.0)
    alpha.fill(2.0)
    valid.fill(1)
    mask.fill(1)

    def calls():
        la.copy(y, x)
        la.axpy(alpha, x, y, mask=mask, valid=valid)
        la.scale(2.0, y)
        la.dot_into(out, x, y)
        la.dot_into(out, x, y, reduction_mode="kahan")
        la.norm_into(out, x)
        la.max_abs_into(out, y)
        la.check_finite_into(finite, y)

    calls()
    before = dict(la._build_counts)
    for _ in range(3):
        calls()
    assert la._build_counts == before
    assert out[None] == 6.0
    assert finite[None] == 1
    np.testing.assert_array_equal(y.to_numpy(), np.full(y.to_numpy().shape, 6.0))
    assert la.describe(x) is la.describe(x)

    # The counter does count: a field not used before adds one descriptor.
    la.describe(ti.field(dtype, shape=5))
    assert la._build_counts["descriptors"] == before["descriptors"] + 1


@contextmanager
def _launched(monkeypatch):
    """``(addresses, floats)`` set on the launch contexts of the kernels that run inside the block, in order.

    A kept launch gets a new context here, so that all its arguments are seen.
    """
    context = _ti_core.KernelLaunchContext
    set_array, set_float = context.set_arg_external_array_with_shape, context.set_arg_float
    addresses, floats = [], []

    def record_array(self, indices, address, *rest):
        addresses.append(address)
        set_array(self, indices, address, *rest)

    def record_float(self, indices, value):
        floats.append(value)
        set_float(self, indices, value)

    kept = kernel_impl._ViewLaunches
    launch = kept.launch

    def launch_anew(self, *args):
        self.state[3].clear()
        return launch(self, *args)

    with monkeypatch.context() as patch:
        patch.setattr(context, "set_arg_external_array_with_shape", record_array)
        patch.setattr(context, "set_arg_float", record_float)
        patch.setattr(kept, "launch", launch_anew)
        yield addresses, floats


@test_utils.test(arch=_ARCHS)
def test_repeated_calls_launch_with_the_same_storage(monkeypatch):
    x = ti.Vector.field(3, ti.f64, shape=4)
    y = ti.Vector.field(3, ti.f64, shape=4)
    x.fill(1.0)
    la.copy(y, x)
    view_x, view_y = la._view(x, (3,)), la._view(y, (3,))
    for _ in range(2):
        with _launched(monkeypatch) as (addresses, floats):
            la.copy(y, x)
        assert addresses == [view_x.ptr, view_y.ptr]
        assert floats == []
        assert la._view(x, (3,)) is view_x and la._view(y, (3,)) is view_y


@contextmanager
def _context_calls(monkeypatch):
    """The names of the calls that make a launch context or set an argument inside the block."""
    made = []
    with monkeypatch.context() as patch:
        for owner, name in (
            (_ti_core.Kernel, "make_launch_context"),
            (_ti_core.KernelLaunchContext, "set_arg_external_array_with_shape"),
            (_ti_core.KernelLaunchContext, "set_arg_float"),
        ):
            def record(self, *args, _call=getattr(owner, name), _name=name):
                made.append(_name)
                return _call(self, *args)

            patch.setattr(owner, name, record)
        yield made


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_a_repeated_launch_sets_only_the_numbers_that_changed(monkeypatch):
    out, x, y, z = (ti.field(ti.f64, shape=4) for _ in range(4))
    for field, value in ((x, 1.0), (y, 2.0), (z, 3.0)):
        field.fill(value)
    one, two, five = 1.0, 2.0, 5.0

    def call(c):
        la.lincomb(out, (one, two, c), (x, y, z))

    for _ in range(2):
        call(one)
    with _context_calls(monkeypatch) as made:
        call(one)
    assert made == []
    np.testing.assert_array_equal(out.to_numpy(), [8.0] * 4)
    with _context_calls(monkeypatch) as made:
        call(five)
    assert made == ["set_arg_float"]
    np.testing.assert_array_equal(out.to_numpy(), [20.0] * 4)
    # The fields are read again, not what they held at the first launch.
    z.fill(-1.0)
    call(five)
    np.testing.assert_array_equal(out.to_numpy(), [0.0] * 4)


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_a_failed_launch_does_not_leave_its_context(monkeypatch):
    x, y = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
    x.fill(1.0)
    y.fill(0.0)
    for _ in range(2):
        la.axpy(1.0, x, y)

    def fail(*args):
        raise RuntimeError("no launch")

    with monkeypatch.context() as patch:
        patch.setattr(_ti_core.Program, "launch_kernel", fail)
        with pytest.raises(RuntimeError, match="no launch"):
            la.axpy(7.0, x, y)
    la.axpy(3.0, x, y)
    np.testing.assert_array_equal(y.to_numpy(), [5.0] * 4)


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_absent_operands_are_not_launch_arguments(monkeypatch):
    x, y, z = (ti.field(ti.f64, shape=4) for _ in range(3))
    out, alpha = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=())
    outs = ti.field(ti.f64, shape=2)
    mask, valid = ti.field(ti.i32, shape=4), ti.field(ti.i32, shape=())
    x.fill(3.0)
    y.fill(1.0)
    alpha.fill(2.0)
    mask.from_numpy(np.array([1, 0, 1, 1], dtype=np.int32))
    valid.fill(1)

    def check(call, fields, numbers=()):
        """``call`` launches with exactly the storage of ``fields`` and the f64 ``numbers``, in this order."""
        with _launched(monkeypatch) as (addresses, floats):
            call()
        assert addresses == [la._view(field, ()).ptr for field in fields]
        assert floats == list(numbers)

    check(lambda: la.copy(y, x), [x, y])
    np.testing.assert_array_equal(y.to_numpy(), [3.0] * 4)
    check(lambda: la.fill(y, 1.0), [y], [1.0])
    check(lambda: la.scale(2.0, y), [y], [2.0])
    np.testing.assert_array_equal(y.to_numpy(), [2.0] * 4)
    check(lambda: la.axpy(1.0, x, y, mask=mask), [x, y, mask], [1.0])
    np.testing.assert_array_equal(y.to_numpy(), [5.0, 2.0, 5.0, 5.0])
    # A device coefficient comes with its host factor, 1 here.
    check(
        lambda: la.axpby(alpha, x, alpha, y, mask=mask, valid=valid), [alpha, alpha, x, y, mask, valid], [1.0, 1.0]
    )
    np.testing.assert_array_equal(y.to_numpy(), [16.0, 2.0, 16.0, 16.0])

    for mode in ("atomic", "kahan"):
        bank = [] if mode == "atomic" else [la._partial_bank(ti.f64)]
        multi_bank = [] if mode == "atomic" else [la._partial_bank(ti.f64, la._MAX_MULTI)]
        check(lambda: la.dot_into(out, x, y, reduction_mode=mode), [out, x, y] + bank)
        assert out[None] == 150.0
        check(lambda: la.norm_sq_into(out, x, reduction_mode=mode), [out, x] + bank)
        assert out[None] == 36.0
        check(lambda: la.norm_into(out, x, reduction_mode=mode, mask=mask), [out, x, mask] + bank)
        assert out[None] == pytest.approx(27.0**0.5, rel=1e-14)
        check(lambda: la.multi_dot_into(outs, x, (x, y), reduction_mode=mode), [outs, x, x, y] + multi_bank)
        np.testing.assert_array_equal(outs.to_numpy(), [36.0, 150.0])
        # The fused kernels always take the number of their coefficient.
        check(lambda: la.mul_and_dot_into(out, z, x, y, reduction_mode=mode), [out, z, y, x] + bank, [0.0])
        assert out[None] == 3.0 * (3 * 256.0 + 4.0)
        np.testing.assert_array_equal(z.to_numpy(), [48.0, 6.0, 48.0, 48.0])
    check(lambda: la.max_abs_into(out, y), [out, y])
    assert out[None] == 16.0


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("n", [1, 1023, 1024, 1025, 8192, 8193, 65536, 65537])
def test_reductions_over_fields_of_many_sizes(n):
    """Integer-valued data: every sum is exact in any order. The last element carries the maximum.

    A load past the end of a field whose value is then discarded would not be noticed here.
    """
    index = np.arange(n)
    xv = (index % 7 - 3).astype(np.float64)
    yv = (index % 5 - 2).astype(np.float64)
    xv[-1], yv[-1] = 100.0, -50.0
    on = (index % 3 != 0).astype(np.int32)
    on[-1] = 1
    # One tree, so that something else follows most of the fields in memory.
    x, y, z, tail = (ti.field(ti.f64, shape=n) for _ in range(4))
    mask = ti.field(ti.i32, shape=n)
    out, outs = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=2)
    finite = ti.field(ti.i32, shape=())
    x.from_numpy(xv)
    y.from_numpy(yv)
    tail.fill(np.inf)
    for m, weight in ((None, np.ones(n)), (mask, on)):
        mask.from_numpy(on)
        la.dot_into(out, x, y, mask=m)
        assert out[None] == np.sum(weight * xv * yv)
        la.norm_sq_into(out, y, mask=m)
        assert out[None] == np.sum(weight * yv * yv)
        la.max_abs_into(out, x, mask=m)
        assert out[None] == 100.0
        la.check_finite_into(finite, x, mask=m)
        assert finite[None] == 1
        la.multi_dot_into(outs, x, (x, y), mask=m)
        np.testing.assert_array_equal(outs.to_numpy(), [np.sum(weight * xv * xv), np.sum(weight * xv * yv)])
        z.fill(0.0)
        la.mul_and_dot_into(out, z, x, y, mask=m)
        assert out[None] == np.sum(weight * xv * yv * yv)
        np.testing.assert_array_equal(z.to_numpy(), weight * xv * yv)
    assert np.all(np.isinf(tail.to_numpy()))


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_one_instance_of_each_atomic_reduction_for_every_element_count():
    out, outs = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=2)
    kernels = (la._sum_view_kernel, la._max_abs_view_kernel, la._multi_sum_view_kernel, la._fused_view_kernel)
    for n in (5, 1000, 1025, 8192, 60000, 70000, 90000):
        x, y, z = (ti.field(ti.f64, shape=n) for _ in range(3))
        x.fill(1.0)
        y.fill(2.0)
        la.dot_into(out, x, y)
        assert out[None] == 2.0 * n
        la.max_abs_into(out, y)
        assert out[None] == 2.0
        la.multi_dot_into(outs, x, (x, y))
        np.testing.assert_array_equal(outs.to_numpy(), [n, 2.0 * n])
        la.mul_and_dot_into(out, z, x, y)
        assert out[None] == 4.0 * n
        assert [len(kernel._primal.compiled_kernels) for kernel in kernels] == [1, 1, 1, 1]


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_kernels_with_absent_operands_work_again_after_a_reset():
    arch = ti.lang.impl.current_cfg().arch
    for attempt in range(2):
        if attempt:
            ti.reset()
            ti.init(arch=arch, enable_fallback=False, default_fp=ti.f64)
            assert len(la._update_view_kernel._primal.compiled_kernels) == 0
        x, y = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
        valid = ti.field(ti.i32, shape=())
        x.fill(1.0)
        la.axpy(2.0, x, y)
        la.axpy(2.0, x, y, valid=valid)
        np.testing.assert_array_equal(y.to_numpy(), [2.0] * 4)
        assert len(la._update_view_kernel._primal.compiled_kernels) == 2


@test_utils.test(arch=_ARCHS)
def test_a_new_tree_under_the_same_id_gets_its_own_record():
    out = ti.field(ti.f64, shape=())
    x1, tree1 = _own_tree(ti.f64, 4)
    x1.fill(1.0)
    la.axpy(1.0, x1, x1)
    la.dot_into(out, x1, x1)
    assert out[None] == 16.0
    old = la.describe(x1)
    tree1_id = tree1.id
    tree1.destroy()

    x2, tree2 = _own_tree(ti.f64, 7)
    assert tree2.id == tree1_id
    new = la.describe(x2)
    assert new.shape == (7,) and new.snode_tree_generation > old.snode_tree_generation
    x2.fill(2.0)
    la.dot_into(out, x2, x2)
    assert out[None] == 28.0
    # The kept descriptor and view of x1 are not used for the new tree.
    assert la._view(x1, ()) is None
    with pytest.raises(la.FieldLayoutError, match="the field belongs to a destroyed SNode tree"):
        la.describe(x1)


@test_utils.test(arch=_ARCHS)
def test_a_tree_created_later_leaves_the_kept_storage_valid():
    out = ti.field(ti.f64, shape=())
    x = ti.field(ti.f64, shape=4)
    x.fill(1.0)
    la.dot_into(out, x, x)
    before = dict(la._build_counts)
    other, _ = _own_tree(ti.f64, 4)
    other.fill(3.0)
    la.dot_into(out, x, x)
    assert out[None] == 4.0
    assert la._build_counts == before
    la.dot_into(out, other, other)
    assert out[None] == 36.0


@test_utils.test(arch=_ARCHS)
def test_a_destroyed_field_raises_the_same_error_after_repeated_calls():
    out = ti.field(ti.f64, shape=())
    y = ti.field(ti.f64, shape=4)
    x, tree = _own_tree(ti.f64, 4)
    valid = ti.field(ti.i32)
    builder = ti.FieldsBuilder()
    builder.place(valid)
    flag_tree = builder.finalize()
    valid.fill(1)
    for _ in range(2):
        la.axpy(1.0, x, y, valid=valid)
        la.dot_into(out, x, y)
    ti.sync()
    tree.destroy()
    flag_tree.destroy()
    calls = (
        lambda: la.copy(y, x),
        lambda: la.copy(x, y),
        lambda: la.fill(x, 1.0),
        lambda: la.axpy(1.0, x, y),
        lambda: la.axpy(1.0, y, y, valid=valid),
        lambda: la.dot_into(out, x, y),
        lambda: la.norm_into(out, x),
        lambda: la.max_abs_into(out, x),
    )
    for call in calls:
        for _ in range(2):
            with pytest.raises(la.FieldLayoutError, match="the field belongs to a destroyed SNode tree"):
                call()


@test_utils.test(arch=_ARCHS)
def test_one_destroyed_tree_of_a_field_with_components_in_two_trees():
    """The trees of all components are checked, not only that of the first."""
    v = ti.Vector.field(2, ti.f64)
    trees = []
    for k in range(2):
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, 4).place(v.get_scalar_field(k))
        trees.append(builder.finalize())
    assert la.describe(v).layout == "soa"
    assert la.describe(v) is la.describe(v)
    trees[1].destroy()
    with pytest.raises(la.FieldLayoutError, match="the field belongs to a destroyed SNode tree"):
        la.describe(v)
    with pytest.raises(la.FieldLayoutError, match="the field belongs to a destroyed SNode tree"):
        la.scale(2.0, v)


@test_utils.test(arch=_ARCHS)
def test_reset_invalidates_what_a_field_keeps():
    arch = ti.lang.impl.current_cfg().arch
    x = ti.field(ti.f64, shape=4)
    out = ti.field(ti.f64, shape=())
    x.fill(1.0)
    la.dot_into(out, x, x)
    assert out[None] == 4.0
    old = la.describe(x)

    ti.reset()
    ti.init(arch=arch, enable_fallback=False)
    # The fields of the new program take tree id 0, as those of the old did.
    x2 = ti.field(ti.f64, shape=4)
    out2 = ti.field(ti.f64, shape=())
    x2.fill(3.0)
    la.dot_into(out2, x2, x2)
    assert out2[None] == 36.0
    new = la.describe(x2)
    assert new.snode_tree_id == old.snode_tree_id
    assert new.snode_tree_generation > old.snode_tree_generation
    assert la._view(x, ()) is None
    with pytest.raises(la.FieldLayoutError, match="the field belongs to a destroyed SNode tree"):
        la.dot_into(out2, x, x)
    with pytest.raises(la.FieldLayoutError, match="the field belongs to a destroyed SNode tree"):
        la.copy(x2, x)


@test_utils.test(arch=_ARCHS)
def test_a_field_object_given_other_components_is_examined_again():
    a, b, dst = (ti.field(ti.f64, shape=4) for _ in range(3))
    on, off = ti.field(ti.i32, shape=()), ti.field(ti.i32, shape=())
    a.fill(1.0)
    b.fill(5.0)
    on.fill(1)
    la.copy(dst, a, valid=on)
    np.testing.assert_array_equal(dst.to_numpy(), [1.0] * 4)

    a.__init__(b.vars[0])
    la.copy(dst, a, valid=on)
    np.testing.assert_array_equal(dst.to_numpy(), [5.0] * 4)
    assert la.describe(a).leaf_snode_ids == la.describe(b).leaf_snode_ids
    assert la._view(a, ()).ptr == la._view(b, ()).ptr

    # The same for a validity flag, whose storage now holds 0.
    on.__init__(off.vars[0])
    la.fill(dst, 7.0, valid=on)
    np.testing.assert_array_equal(dst.to_numpy(), [5.0] * 4)


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_a_reordered_mesh_attribute_is_accessed_through_its_index_map():
    """A mesh of one index map, without a mesh file; element i of the attribute is stored at g2r[i]."""
    g2r = ti.field(ti.u32, shape=3)
    stored, dst, weight = (ti.field(ti.f64, shape=3) for _ in range(3))
    stored_vec, dst_vec = (ti.Vector.field(2, ti.f64, shape=3) for _ in range(2))
    out = ti.field(ti.f64, shape=())
    g2r.from_numpy(np.array([2, 0, 1], dtype=np.uint32))
    stored.from_numpy(np.array([10.0, 20.0, 30.0]))
    weight.from_numpy(np.array([1.0, 2.0, 3.0]))
    stored_vec.from_numpy(np.array([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]]))
    vertex = ti_mesh.MeshElementType.Vertex
    mesh = ti_mesh.MeshInstance()
    mesh.set_index_mapping(vertex, ti_mesh.ConvType.g2r, g2r)
    x = ti_mesh.MeshReorderedScalarFieldProxy(stored, mesh.mesh_ptr, vertex, g2r)
    v = ti_mesh.MeshReorderedMatrixFieldProxy(stored_vec, mesh.mesh_ptr, vertex, g2r)
    assert [x[i] for i in range(3)] == [30.0, 10.0, 20.0]

    # The storage alone would have a view.
    assert la._view(stored, ()) is not None and la._view(stored_vec, (2,)) is not None
    assert la._view(x, ()) is None and la._view(v, (2,)) is None
    for _ in range(2):
        la.copy(dst, x)
        np.testing.assert_array_equal(dst.to_numpy(), [30.0, 10.0, 20.0])
        la.dot_into(out, x, weight)
        assert out[None] == 110.0
        la.copy(dst_vec, v)
        np.testing.assert_array_equal(dst_vec.to_numpy(), [[30.0, 31.0], [10.0, 11.0], [20.0, 21.0]])
    la.copy(x, weight)
    np.testing.assert_array_equal(stored.to_numpy(), [2.0, 3.0, 1.0])


@test_utils.test(arch=_ARCHS)
def test_fields_of_one_shape_and_dtype_keep_their_own_storage():
    a, b = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
    out = ti.field(ti.f64, shape=())
    a.fill(1.0)
    b.fill(5.0)
    for _ in range(2):
        la.dot_into(out, a, a)
        assert out[None] == 4.0
        la.dot_into(out, b, b)
        assert out[None] == 100.0
    assert la._view(a, ()).ptr != la._view(b, ()).ptr
    assert la.describe(a).leaf_snode_ids != la.describe(b).leaf_snode_ids
    assert not la.describe(a).aliases(la.describe(b))


@contextmanager
def _lookups(monkeypatch):
    """One entry per instance lookup of any Taichi kernel inside the block."""
    mapper = kernel_impl.TaichiCallableTemplateMapper
    lookup = mapper.lookup
    made = []

    def record(self, args):
        made.append(len(args))
        return lookup(self, args)

    with monkeypatch.context() as patch:
        patch.setattr(mapper, "lookup", record)
        yield made


def _repeats_without_lookup(monkeypatch, call):
    """Run ``call`` twice; the second run has to use the kept launch."""
    call()
    with _lookups(monkeypatch) as made:
        call()
    return made == []


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_every_operation_repeats_its_launch_with_the_same_result(monkeypatch):
    """First call, repeated call and template route agree, for integer-valued data."""
    n = 6
    x, y, z, p = (ti.field(ti.f64, shape=n) for _ in range(4))
    out, alpha, outs = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=3)
    mask, valid, finite = ti.field(ti.i32, shape=n), ti.field(ti.i32, shape=()), ti.field(ti.i32, shape=())
    calls = [
        lambda: la.copy(y, x),
        lambda: la.copy(y, x, mask=mask, valid=valid),
        lambda: la.fill(y, 3.0),
        lambda: la.fill(y, alpha, mask=mask),
        lambda: la.scale(2.0, y),
        lambda: la.axpy(2.0, x, y, scale=-1.0),
        lambda: la.axpy(alpha, x, y, scale=-1.0, valid=valid),
        lambda: la.axpy(2.0, y, y),
        lambda: la.axpby(2.0, x, alpha, y, scale_x=3.0),
        lambda: la.axpby(alpha, x, 2.0, y, scale_y=3.0),
        lambda: la.max_abs_into(out, x, mask=mask),
        lambda: la.check_finite_into(finite, x),
    ]
    for mode in ("atomic", "kahan"):
        calls += [
            lambda mode=mode: la.dot_into(out, x, y, reduction_mode=mode),
            lambda mode=mode: la.dot_into(out, x, x, reduction_mode=mode, mask=mask),
            lambda mode=mode: la.norm_sq_into(out, x, reduction_mode=mode),
            lambda mode=mode: la.norm_into(out, x, reduction_mode=mode),
            lambda mode=mode: la.multi_dot_into(outs, x, (x, y, z), reduction_mode=mode),
            lambda mode=mode: la.update_x_r_and_norm_sq_into(out, x, y, alpha, p, z, reduction_mode=mode),
            lambda mode=mode: la.update_x_r_and_norm_sq_into(out, x, y, 3.0, p, z, reduction_mode=mode, valid=valid),
            lambda mode=mode: la.mul_and_dot_into(out, z, x, y, reduction_mode=mode),
        ]

    def run(call):
        for k, field in enumerate((x, y, z, p)):
            field.from_numpy(np.arange(n, dtype=np.float64) * (k + 1) - 4)
        mask.from_numpy(np.array([1, 0, 1, 1, 0, 1], dtype=np.int32))
        for field, value in ((out, 0), (alpha, 2), (outs, 0), (valid, 1), (finite, 0)):
            field.fill(value)
        with _lookups(monkeypatch) as made:
            call()
        state = [field.to_numpy().ravel() for field in (x, y, z, p, out, outs, finite)]
        return len(made), np.concatenate(state).astype(np.float64)

    for k, call in enumerate(calls):
        _, first = run(call)
        lookups, repeated = run(call)
        assert lookups == 0, k
        monkeypatch.setattr(la, "_field_views_enabled", False)
        lookups, template = run(call)
        monkeypatch.setattr(la, "_field_views_enabled", True)
        assert lookups > 0, k
        np.testing.assert_array_equal(repeated, first, err_msg=str(k))
        np.testing.assert_allclose(repeated, template, rtol=1e-14, err_msg=str(k))


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_a_repeated_launch_takes_the_current_numbers(monkeypatch):
    x, y = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
    out, alpha = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=())
    x.fill(1.0)
    for value in (2.0, np.float32(3.0), 4):
        la.fill(y, value)
        np.testing.assert_array_equal(y.to_numpy(), [float(value)] * 4)
    for a, b, expected in ((1.0, 0.0, 1.0), (2.0, 3.0, 5.0), (-1.0, 1.0, 4.0)):
        la.axpby(a, x, b, y)
        np.testing.assert_array_equal(y.to_numpy(), [expected] * 4)
    for a, scale, expected in ((2.0, 1.0, 6.0), (3.0, -1.0, 3.0)):
        alpha.fill(a)
        la.axpy(alpha, x, y, scale=scale)
        np.testing.assert_array_equal(y.to_numpy(), [expected] * 4)
    p, ap = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
    p.fill(1.0)
    ap.fill(2.0)
    for a in (1.0, 2.0, 3.0):
        x.fill(1.0)
        y.fill(10.0)
        la.update_x_r_and_norm_sq_into(out, x, y, a, p, ap)
        np.testing.assert_array_equal(x.to_numpy(), [1.0 + a] * 4)
        np.testing.assert_array_equal(y.to_numpy(), [10.0 - 2.0 * a] * 4)
        assert out[None] == 4 * (10.0 - 2.0 * a) ** 2

    # The repeated call rejects what the first one rejects.
    assert _repeats_without_lookup(monkeypatch, lambda: la.fill(y, 1.0))
    for wrong in (None, "a"):
        with pytest.raises((TypeError, ValueError)):
            la.fill(y, wrong)
    assert _repeats_without_lookup(monkeypatch, lambda: la.dot_into(out, x, y))
    for wrong in ("pairwise", ["atomic"]):
        with pytest.raises(ValueError, match="reduction_mode must be one of"):
            la.dot_into(out, x, y, reduction_mode=wrong)


_CALLS_WITH_A_NUMBER = {
    # (call of y, x, r, zero, out and the number 2; the value it gives y when all of y, x and r hold 1)
    "fill": (lambda y, x, r, zero, out, two: la.fill(y, two), 2.0),
    "scale": (lambda y, x, r, zero, out, two: la.scale(two, y), 2.0),
    "axpy_alpha": (lambda y, x, r, zero, out, two: la.axpy(two, x, y), 3.0),
    "axpy_scale": (lambda y, x, r, zero, out, two: la.axpy(1.0, x, y, scale=two), 3.0),
    "axpby_alpha": (lambda y, x, r, zero, out, two: la.axpby(two, x, 1.0, y), 3.0),
    "axpby_beta": (lambda y, x, r, zero, out, two: la.axpby(1.0, x, two, y), 3.0),
    "axpby_scale_x": (lambda y, x, r, zero, out, two: la.axpby(1.0, x, 1.0, y, scale_x=two), 3.0),
    "axpby_scale_y": (lambda y, x, r, zero, out, two: la.axpby(1.0, x, 1.0, y, scale_y=two), 3.0),
    "fused": (lambda y, x, r, zero, out, two: la.update_x_r_and_norm_sq_into(out, y, r, two, x, zero), 3.0),
}


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("name", list(_CALLS_WITH_A_NUMBER))
def test_a_number_whose_conversion_gives_the_destination_other_storage(monkeypatch, name, warm):
    """The conversion runs code of the user; the call writes the storage that the field has after it."""
    call, expected = _CALLS_WITH_A_NUMBER[name]
    y, replacement, x, r, zero = (ti.field(ti.f64, shape=4) for _ in range(5))
    out = ti.field(ti.f64, shape=())
    # Another field object over the first storage of y.
    original = type(y)(y.vars[0])
    if warm:
        assert _repeats_without_lookup(monkeypatch, lambda: call(y, x, r, zero, out, 2.0))
    for field in (original, replacement, x, r):
        field.fill(1.0)

    class Rebind(float):
        def __float__(self):
            y.vars[0] = replacement.vars[0]
            return 2.0

    call(y, x, r, zero, out, Rebind(2.0))
    np.testing.assert_array_equal(replacement.to_numpy(), [expected] * 4)
    np.testing.assert_array_equal(original.to_numpy(), [1.0] * 4)


class _UnhashableMode(str):
    __hash__ = None


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("mode", ["atomic", "kahan"])
def test_a_reduction_mode_of_a_str_subclass_is_that_mode(monkeypatch, mode):
    x, y, z, p, ap = (ti.field(ti.f64, shape=4) for _ in range(5))
    x.fill(2.0)
    y.fill(3.0)

    def calls(out, outs, reduction_mode):
        return (
            (lambda: la.dot_into(out, x, y, reduction_mode=reduction_mode), out, 24.0),
            (lambda: la.norm_sq_into(out, x, reduction_mode=reduction_mode), out, 16.0),
            (lambda: la.norm_into(out, x, reduction_mode=reduction_mode), out, 4.0),
            (lambda: la.multi_dot_into(outs, x, (y,), reduction_mode=reduction_mode), outs, 24.0),
            (lambda: la.mul_and_dot_into(out, z, x, y, reduction_mode=reduction_mode), out, 72.0),
            # p and ap hold 0, so x and y stay as they are.
            (
                lambda: la.update_x_r_and_norm_sq_into(out, x, y, 1.0, p, ap, reduction_mode=reduction_mode),
                out,
                36.0,
            ),
        )

    # On new result fields, then on fields for which the plain str was used first.
    for plain_first in (False, True):
        out, outs = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=1)
        subclass, plain = calls(out, outs, _UnhashableMode(mode)), calls(out, outs, mode)
        for (call, result, expected), (plain_call, _, _) in zip(subclass, plain):
            if plain_first:
                plain_call()
            result.fill(0.0)
            call()
            assert result.to_numpy().ravel()[0] == expected
            # Both spellings have one kept launch.
            with _lookups(monkeypatch) as made:
                call()
                plain_call()
            assert made == []


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_an_invalid_reduction_mode_raises_before_anything_is_written(monkeypatch):
    x, r, z, p = (ti.field(ti.f64, shape=4) for _ in range(4))
    out, outs = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=1)
    calls = (
        lambda mode: la.dot_into(out, x, r, reduction_mode=mode),
        lambda mode: la.norm_sq_into(out, x, reduction_mode=mode),
        lambda mode: la.norm_into(out, x, reduction_mode=mode),
        lambda mode: la.multi_dot_into(outs, x, (r,), reduction_mode=mode),
        lambda mode: la.mul_and_dot_into(out, z, x, r, reduction_mode=mode),
        lambda mode: la.update_x_r_and_norm_sq_into(out, x, r, 1.0, p, p, reduction_mode=mode),
    )
    for warm in (False, True):
        if warm:
            for call in calls:
                call("atomic")
        for field in (x, r, z, p, out, outs):
            field.fill(7.0)
        for call in calls:
            for wrong in ("pairwise", _UnhashableMode("pairwise"), "Atomic", None, ["atomic"]):
                with _lookups(monkeypatch) as made:
                    with pytest.raises(ValueError, match="reduction_mode must be one of"):
                        call(wrong)
                assert made == []
        for field in (x, r, z, p, out, outs):
            assert np.all(field.to_numpy() == 7.0)


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_a_repeated_launch_empties_the_print_buffer_of_a_graphical_shell(monkeypatch, capsys):
    x, y = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
    assert _repeats_without_lookup(monkeypatch, lambda: la.copy(y, x))
    popped = []

    def pop():
        popped.append(1)
        return "printed by an earlier kernel"

    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(_ti_core, "pop_python_print_buffer", pop)
        patch.setattr(shell, "pybuf_enabled", True)
        la.copy(y, x)
        assert popped == [1]
        assert capsys.readouterr().out == "printed by an earlier kernel"
        patch.setattr(shell, "pybuf_enabled", False)
        la.copy(y, x)
    assert popped == [1]


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_operands_that_come_and_go_select_their_own_launch():
    x, y = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
    mask, on, off = ti.field(ti.i32, shape=4), ti.field(ti.i32, shape=()), ti.field(ti.i32, shape=())
    two = ti.field(ti.f64, shape=())
    x.fill(1.0)
    mask.from_numpy(np.array([1, 0, 0, 1], dtype=np.int32))
    on.fill(1)
    two.fill(2.0)
    for _ in range(3):
        for a, m, v, expected in (
            (3.0, None, None, [3, 3, 3, 3]),
            (3.0, mask, None, [3, 0, 0, 3]),
            (two, mask, None, [2, 0, 0, 2]),
            (3.0, None, off, [0, 0, 0, 0]),
            (3.0, None, on, [3, 3, 3, 3]),
            (two, None, on, [2, 2, 2, 2]),
            (two, mask, on, [2, 0, 0, 2]),
            (two, None, None, [2, 2, 2, 2]),
        ):
            y.fill(0.0)
            la.axpy(a, x, y, mask=m, valid=v)
            np.testing.assert_array_equal(y.to_numpy(), expected)


@test_utils.test(arch=_ARCHS)
def test_dtypes_select_their_own_launch_and_mixed_ones_stay_refused(monkeypatch):
    x32, y32 = ti.field(ti.f32, shape=4), ti.field(ti.f32, shape=4)
    x64, y64 = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
    out32, out64 = ti.field(ti.f32, shape=()), ti.field(ti.f64, shape=())
    x32.fill(1.5)
    x64.fill(0.1)
    for _ in range(3):
        la.copy(y32, x32)
        la.copy(y64, x64)
        la.dot_into(out32, x32, y32)
        la.dot_into(out64, x32, y32)
        assert out32[None] == out64[None] == 9.0
        np.testing.assert_array_equal(y64.to_numpy(), x64.to_numpy())
        with pytest.raises(la.FieldLayoutError, match="one dtype"):
            la.copy(y64, x32)
        with pytest.raises(la.FieldLayoutError, match="narrower"):
            la.dot_into(out32, x64, y64)
    assert _repeats_without_lookup(monkeypatch, lambda: la.copy(y64, x64))
    # The same field object with components of another dtype.
    y64.__init__(y32.vars[0])
    for _ in range(2):
        with pytest.raises(la.FieldLayoutError, match="one dtype"):
            la.copy(y64, x64)
    la.copy(y64, x32)
    np.testing.assert_array_equal(y32.to_numpy(), np.full(4, 1.5, dtype=np.float32))


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("in_place", [False, True])
def test_a_kept_launch_is_not_used_for_a_field_with_other_components(monkeypatch, in_place):
    x, y, out, other_out = (ti.field(ti.f64, shape=s) for s in (4, 4, (), ()))
    x2, alpha, alpha2 = (ti.field(ti.f64, shape=s) for s in (4, (), ()))
    mask, mask2 = ti.field(ti.i32, shape=4), ti.field(ti.i32, shape=4)
    valid, valid2 = ti.field(ti.i32, shape=()), ti.field(ti.i32, shape=())
    for field, value in ((x, 1), (x2, 5), (alpha, 1), (alpha2, 2), (mask, 1), (mask2, 1), (valid, 1), (valid2, 0)):
        field.fill(value)
    mask2[3] = 0

    def give(field, source):
        if in_place:
            field.vars[0] = source.vars[0]
        else:
            field.__init__(source.vars[0])

    def update():
        y.fill(0.0)
        la.axpy(alpha, x, y, mask=mask, valid=valid)
        return list(y.to_numpy())

    def kept():
        with _lookups(monkeypatch) as made:
            la.axpy(alpha, x, y, mask=mask, valid=valid)
        return made == []

    for field, source, expected in (
        (x, x2, [5, 5, 5, 5]),
        (alpha, alpha2, [10, 10, 10, 10]),
        (mask, mask2, [10, 10, 10, 0]),
        (valid, valid2, [0, 0, 0, 0]),
    ):
        update()
        assert kept()
        give(field, source)
        assert update() == expected
        assert update() == expected

    la.dot_into(out, x, x)
    la.dot_into(out, x, x)
    out.fill(-1.0)
    give(out, other_out)
    la.dot_into(out, x, x)
    assert other_out[None] == 100.0


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_a_kept_launch_found_under_the_id_of_another_field_is_not_used():
    """As if a source was freed and a new field took its address."""
    a, b, y = (ti.field(ti.f64, shape=4) for _ in range(3))
    a.fill(1.0)
    b.fill(2.0)
    la.copy(y, a)
    la.describe(b)
    launches = y._nw_linalg_record.launches
    ((key, launch),) = launches.items()
    launches[tuple(id(b) if part == id(a) else part for part in key)] = launch
    la.copy(y, b)
    np.testing.assert_array_equal(y.to_numpy(), [2.0] * 4)


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_the_number_of_kept_launches_is_bounded(monkeypatch):
    monkeypatch.setattr(la, "_MAX_KEPT_LAUNCHES", 2)
    y = ti.field(ti.f64, shape=4)
    sources = [ti.field(ti.f64, shape=4) for _ in range(5)]
    for k, x in enumerate(sources):
        x.fill(k)
    sizes = []
    for _ in range(2):
        for k, x in enumerate(sources):
            # Never copied, or copied before the table was emptied: the whole call again.
            with _lookups(monkeypatch) as made:
                la.copy(y, x)
            assert made != []
            np.testing.assert_array_equal(y.to_numpy(), [k] * 4)
            sizes.append(len(y._nw_linalg_record.launches))
            # The new entry is kept.
            y.fill(-1.0)
            with _lookups(monkeypatch) as made:
                la.copy(y, x)
            assert made == []
            np.testing.assert_array_equal(y.to_numpy(), [k] * 4)
    # The insertion into a full table empties it first.
    assert sizes == [1, 2] * 5


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_emptying_the_kept_launches_of_one_field_leaves_those_of_another(monkeypatch):
    monkeypatch.setattr(la, "_MAX_KEPT_LAUNCHES", 1)
    x, x2, y, y2 = (ti.field(ti.f64, shape=4) for _ in range(4))
    x.fill(1.0)
    x2.fill(2.0)
    la.copy(y2, x)
    la.copy(y, x)
    # Held as by a call that is about to launch it.
    launch = la._kept_launch("copy", None, (y, x, None, None, None, None))
    la.copy(y, x2)
    assert la._kept_launch("copy", None, (y, x, None, None, None, None)) is None
    launch.run(launch.args)
    np.testing.assert_array_equal(y.to_numpy(), [1.0] * 4)
    with _lookups(monkeypatch) as made:
        la.copy(y2, x)
    assert made == []


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_a_kept_launch_compiles_again_after_another_tree_was_destroyed(monkeypatch):
    """Destroying any tree drops the compiled instances of every kernel."""
    x, y = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
    _, tree = _own_tree(ti.f64, 3)
    x.fill(1.0)
    assert _repeats_without_lookup(monkeypatch, lambda: la.copy(y, x))
    compiled = la._update_view_kernel._primal.compiled_kernels
    assert len(compiled) == 1
    ti.sync()
    tree.destroy()
    assert len(compiled) == 0
    x.fill(2.0)
    with _lookups(monkeypatch) as made:
        la.copy(y, x)
        assert len(made) == 1
        la.copy(y, x)
        assert len(made) == 1
    assert len(compiled) == 1
    np.testing.assert_array_equal(y.to_numpy(), [2.0] * 4)


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("role", ["x", "y", "alpha", "mask", "valid"])
def test_a_kept_launch_is_refused_when_the_tree_of_any_operand_is_destroyed(monkeypatch, role):
    def placed(dtype, length):
        field = ti.field(dtype)
        builder = ti.FieldsBuilder()
        (builder if length is None else builder.dense(ti.i, length)).place(field)
        return field, builder.finalize()

    made = {
        "x": placed(ti.f64, 4),
        "y": placed(ti.f64, 4),
        "alpha": placed(ti.f64, None),
        "mask": placed(ti.i32, 4),
        "valid": placed(ti.i32, None),
    }
    x, y, alpha, mask, valid = (field for field, _ in made.values())

    def call():
        la.axpy(alpha, x, y, mask=mask, valid=valid)

    assert _repeats_without_lookup(monkeypatch, call)
    ti.sync()
    made[role][1].destroy()
    for _ in range(2):
        with pytest.raises(la.FieldLayoutError, match="destroyed SNode tree"):
            call()


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_a_kept_launch_ends_with_its_program(monkeypatch):
    arch = ti.lang.impl.current_cfg().arch
    x, y, out = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=())
    x.fill(1.0)
    assert _repeats_without_lookup(monkeypatch, lambda: la.copy(y, x))
    assert _repeats_without_lookup(monkeypatch, lambda: la.dot_into(out, x, y, reduction_mode="kahan"))
    ti.reset()
    ti.init(arch=arch, enable_fallback=False, default_fp=ti.f64)
    x2, y2, out2 = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=())
    x2.fill(3.0)
    for call in (lambda: la.copy(y, x), lambda: la.dot_into(out, x, y, reduction_mode="kahan")):
        with pytest.raises(la.FieldLayoutError, match="destroyed SNode tree"):
            call()
    assert _repeats_without_lookup(monkeypatch, lambda: la.copy(y2, x2))
    assert _repeats_without_lookup(monkeypatch, lambda: la.dot_into(out2, x2, y2, reduction_mode="kahan"))
    assert out2[None] == 36.0


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("on_cpu", [False, True])
def test_a_kept_launch_is_not_used_in_a_program_of_other_options(monkeypatch, on_cpu):
    """The next program has another default dtype and optimization setting, and the CPU backend when ``on_cpu``."""
    arch = ti.lang.impl.current_cfg().arch
    x, y, out = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=())
    x.fill(1.0)

    def check(x, y, out, expected):
        assert _repeats_without_lookup(monkeypatch, lambda: la.axpby(2.0, x, 0.0, y))
        assert _repeats_without_lookup(monkeypatch, lambda: la.dot_into(out, x, y))
        assert out[None] == expected

    check(x, y, out, 8.0)
    ti.reset()
    ti.init(
        arch=ti.cpu if on_cpu else arch, enable_fallback=False, default_fp=ti.f32, advanced_optimization=False
    )
    for call in (lambda: la.axpby(2.0, x, 0.0, y), lambda: la.dot_into(out, x, y)):
        with pytest.raises(la.FieldLayoutError, match="destroyed SNode tree"):
            call()
    x2, y2, out2 = ti.field(ti.f32, shape=4), ti.field(ti.f32, shape=4), ti.field(ti.f32, shape=())
    x2.fill(3.0)
    check(x2, y2, out2, 72.0)


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_a_tape_over_a_repeated_call_fails_as_over_a_first_call(monkeypatch):
    """Reverse mode through the update kernel is refused (it has statements outside its loop).

    A call on operands with a kept launch must take the same route under a
    tape, and fail the same way, instead of running the primal kernel only;
    after the tape, the kept launch is used again.
    """
    loss = ti.field(ti.f64, shape=(), needs_grad=True)
    warm_x, warm_y, fresh_x, fresh_y = (ti.field(ti.f64, shape=4, needs_grad=True) for _ in range(4))
    for x in (warm_x, fresh_x):
        x.from_numpy(np.array([1.0, 2.0, 3.0, 4.0]))
    assert _repeats_without_lookup(monkeypatch, lambda: la.copy(warm_y, warm_x))
    runtime = ti.lang.impl.get_runtime()
    for x, y in ((fresh_x, fresh_y), (warm_x, warm_y)):
        # The error may come from the body or from the gradient pass when the tape exits.
        with pytest.raises(RuntimeError, match="Mixed usage of for-loops"):
            with ti.ad.Tape(loss=loss):
                la.copy(y, x)
        assert runtime.target_tape is None
    for x, y in ((warm_x, warm_y), (fresh_x, fresh_y)):
        y.fill(0.0)
        la.copy(y, x)
        y.fill(0.0)
        with _lookups(monkeypatch) as made:
            la.copy(y, x)
        assert made == []
        np.testing.assert_array_equal(y.to_numpy(), x.to_numpy())


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_forward_mode_derivative_through_a_repeated_call(monkeypatch):
    x, y = (ti.field(ti.f64, shape=4, needs_dual=True) for _ in range(2))
    x.from_numpy(np.array([1.0, 2.0, 3.0, 4.0]))
    assert _repeats_without_lookup(monkeypatch, lambda: la.copy(y, x))
    primal = la._update_kernel._primal
    assert primal.autodiff_mode == AutodiffMode.NONE
    for seed in ([1.0, 0.0, 0.0, 2.0], [0.0, 3.0, 1.0, 0.0]):
        y.fill(0.0)
        with ti.ad.FwdMode(loss=y, param=x, seed=seed):
            la.copy(y, x)
            assert primal.autodiff_mode == AutodiffMode.FORWARD
        assert primal.autodiff_mode == AutodiffMode.NONE
        np.testing.assert_array_equal(y.to_numpy(), x.to_numpy())
        np.testing.assert_array_equal(y.dual.to_numpy(), seed)
        y.fill(0.0)
        with _lookups(monkeypatch) as made:
            la.copy(y, x)
        assert made == []
        np.testing.assert_array_equal(y.to_numpy(), x.to_numpy())


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("recorder",["target_tape", "fwd_mode_manager"])
def test_a_kept_launch_is_not_used_while_a_derivative_is_recorded(monkeypatch, recorder):
    """The recorder has to receive the kernel that takes the fields themselves."""
    x, y = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
    x.fill(1.0)
    assert _repeats_without_lookup(monkeypatch, lambda: la.copy(y, x))

    class Recorder:
        def __init__(self):
            self.kernels = []

        def insert(self, kernel, args=None):
            self.kernels.append(kernel.func.__name__)

    runtime = ti.lang.impl.get_runtime()
    launch = next(iter(y._nw_linalg_record.launches.values()))
    # The second call is below ti.nw.linalg: a launch by key is recorded like any other call.
    for value, call, kernel in (
        (2.0, lambda: la.copy(y, x), "_update_kernel"),
        (3.0, lambda: launch.run(launch.args), "_update_view_kernel"),
    ):
        recording = Recorder()
        x.fill(value)
        setattr(runtime, recorder, recording)
        try:
            call()
        finally:
            setattr(runtime, recorder, None)
        assert recording.kernels == [kernel]
        np.testing.assert_array_equal(y.to_numpy(), [value] * 4)
    with _lookups(monkeypatch) as made:
        la.copy(y, x)
    assert made == []


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_a_repeated_launch_materializes_pending_fields_as_any_launch_does():
    x, y = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
    x.fill(1.0)
    la.copy(y, x)
    la.copy(y, x)
    runtime = ti.lang.impl.get_runtime()
    assert not runtime._has_pending_fields()

    late = ti.field(ti.f64, shape=3)
    assert runtime._has_pending_fields()
    la.copy(y, x)
    assert runtime.prog.field_tree_generation(late.vars[0].ptr) > 0
    assert not runtime._has_pending_fields()

    builder = ti.FieldsBuilder()
    with pytest.raises(TaichiRuntimeError, match="is not finalized"):
        la.copy(y, x)
    placed = ti.field(ti.f64)
    builder.place(placed)
    builder.finalize()
    la.copy(y, x)
    np.testing.assert_array_equal(y.to_numpy(), [1.0] * 4)

    unplaced = ti.field(ti.f64)
    with pytest.raises(RuntimeError, match="not placed"):
        la.copy(y, x)
    ti.root.place(unplaced)
    la.copy(y, x)


@test_utils.test(arch=_ARCHS)
def test_a_kept_descriptor_is_checked_against_the_dtypes_of_each_role():
    mask = ti.field(ti.i32, shape=4)
    y = ti.field(ti.f64, shape=4)
    for _ in range(2):
        la.fill(y, 1.0, mask=mask)
        with pytest.raises(la.FieldLayoutError, match="supports f32 and f64 fields"):
            la.describe(mask)
        with pytest.raises(la.FieldLayoutError, match="mask must be an i32, i8 or u1 field"):
            la.fill(y, 1.0, mask=y)
        with pytest.raises(la.FieldLayoutError, match="valid must be a 0-D integer field"):
            la.fill(y, 1.0, valid=mask)
