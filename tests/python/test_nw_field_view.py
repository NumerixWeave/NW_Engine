# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Field views of ti.nw.linalg: dense fields passed to kernels as their storage.

A field with contiguous storage reaches the kernel as an array argument, so one
kernel instance per element type serves every such field. These tests cover the
instance counts, bitwise agreement with the kernels that take the fields as
template arguments, the storage that has no view, destroyed SNode trees and the
offline-cache key.
"""

import contextlib
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi as ti
from taichi.nw import linalg as la
from tests import test_utils
from tests.python import test_nw_cuda_jit_stats as probe

# Field views exist on these backends only.
_VIEW_ARCHS = [ti.cpu, ti.cuda]
_FLOAT_CASES = [(ti.f32, np.float32), (ti.f64, np.float64)]
_MODES = ("atomic", "kahan", "neumaier")
# Updates (axpy among them), atomic sums (dot_into) and compensated sums.
_VIEW_KERNELS = ("_update_view_kernel", "_sum_view_kernel", "_sum_compensated_view_kernel")
_TEMPLATE_KERNELS = ("_update_kernel", "_sum_kernel", "_sum_compensated_kernel")


def _instances(names):
    """Compiled instances of each named ti.nw.linalg kernel in this program."""
    return [len(getattr(la, name)._primal.compiled_kernels) for name in names]


@contextlib.contextmanager
def _template_route():
    la._field_views_enabled = False
    try:
        yield
    finally:
        la._field_views_enabled = True


def _same_bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _storage(field):
    prog = ti.lang.impl.get_runtime().prog
    return [prog.nw_field_view(member.ptr) for member in field._get_field_members()]


@test_utils.test(arch=_VIEW_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_one_kernel_instance_serves_every_field_of_an_element_type(dtype, np_dtype):
    """Shapes, offsets, dimensions and field objects do not add instances."""
    views0, templates0 = _instances(_VIEW_KERNELS), _instances(_TEMPLATE_KERNELS)
    for geometry in (dict(shape=17), dict(shape=(4, 5), offset=(-2, 3)), dict(shape=(3, 2, 2))):
        x = ti.field(dtype, **geometry)
        y = ti.field(dtype, **geometry)
        out = ti.field(dtype, shape=())
        alpha = ti.field(ti.f64, shape=())
        valid = ti.field(ti.i32, shape=())
        # Small integers: every product and sum below is exact in f32.
        xv = np.arange(1, int(np.prod(x.shape)) + 1, dtype=np_dtype).reshape(x.shape)
        x.from_numpy(xv)
        y.from_numpy(np.ones(x.shape, dtype=np_dtype))
        la.axpy(2.0, x, y)
        np.testing.assert_array_equal(y.to_numpy(), 1 + 2 * xv)
        for mode in _MODES:
            la.dot_into(out, x, y, reduction_mode=mode)
            assert out[None] == float((xv * (1 + 2 * xv)).sum(dtype=np.float64)), mode
        alpha[None] = 0.5
        la.axpy(alpha, x, y, valid=valid)
        np.testing.assert_array_equal(y.to_numpy(), 1 + 2 * xv)
        valid[None] = 1
        la.axpy(alpha, x, y, valid=valid)
        np.testing.assert_array_equal(y.to_numpy(), 1 + 2.5 * xv)
    # axpy: one instance without and one with a device coefficient and guard;
    # dot_into: one for "atomic" and one for each compensated mode.
    assert _instances(_VIEW_KERNELS) == [views0[0] + 2, views0[1] + 1, views0[2] + 2]

    for shape in (6, (2, 5)):
        u = ti.Vector.field(3, dtype, shape=shape)
        w = ti.Vector.field(3, dtype, shape=shape)
        out = ti.field(dtype, shape=())
        uv = np.arange(1, u.to_numpy().size + 1, dtype=np_dtype).reshape(u.to_numpy().shape)
        u.from_numpy(uv)
        w.from_numpy(np.ones(uv.shape, dtype=np_dtype))
        la.axpy(-1.0, u, w)
        np.testing.assert_array_equal(w.to_numpy(), 1 - uv)
        la.dot_into(out, u, w)
        assert out[None] == float((uv * (1 - uv)).sum(dtype=np.float64))
    # A new element type adds one instance of each kernel used.
    assert _instances(_VIEW_KERNELS) == [views0[0] + 3, views0[1] + 2, views0[2] + 2]
    assert _instances(_TEMPLATE_KERNELS) == templates0


@test_utils.test(arch=_VIEW_ARCHS, default_fp=ti.f64)
def test_fields_created_after_compilation_use_the_compiled_instance():
    """A view carries the field's address, so the kernel does not know the tree."""
    x = ti.field(ti.f64, shape=8)
    y = ti.field(ti.f64, shape=8)
    x.fill(1.0)
    la.axpy(1.0, x, y)
    np.testing.assert_array_equal(y.to_numpy(), np.ones(8))
    compiled = _instances(_VIEW_KERNELS)

    # A tree of its own, materialized after the kernel was compiled.
    u, w = ti.field(ti.f64), ti.field(ti.f64)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ij, (3, 4)).place(u)
    builder.dense(ti.ij, (3, 4)).place(w)
    builder.finalize()
    u.fill(2.0)
    w.fill(1.0)
    la.axpy(3.0, u, w)
    np.testing.assert_array_equal(w.to_numpy(), np.full((3, 4), 7.0))

    # Fields of the default builder that no kernel has touched yet: the
    # operation materializes their tree before it forms the views.
    p = ti.field(ti.f64, shape=5)
    q = ti.field(ti.f64, shape=5)
    la.axpy(4.0, p, q)
    np.testing.assert_array_equal(q.to_numpy(), np.zeros(5))
    assert _instances(_VIEW_KERNELS) == compiled


def _operand_pair(layout, dtype):
    if layout == "scalar":
        return [ti.field(dtype, shape=(13, 7), offset=(-3, 5)) for _ in range(2)]
    if layout == "vector":
        return [ti.Vector.field(3, dtype, shape=(5, 11)) for _ in range(2)]
    return [ti.Matrix.field(2, 3, dtype, shape=37) for _ in range(2)]


@test_utils.test(arch=_VIEW_ARCHS)
@pytest.mark.parametrize("layout", ["scalar", "vector", "matrix"])
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_axpy_through_views_equals_the_template_kernel_bitwise(layout, dtype, np_dtype):
    rng = np.random.default_rng(41)
    x_view, y_view = _operand_pair(layout, dtype)
    x_template, y_template = _operand_pair(layout, dtype)
    xv = rng.standard_normal(x_view.to_numpy().shape).astype(np_dtype)
    yv = rng.standard_normal(xv.shape).astype(np_dtype)
    alpha = ti.field(ti.f64, shape=())
    valid = ti.field(ti.i32, shape=())
    alpha[None] = 0.7071067811865476
    valid[None] = 1
    for x, y in ((x_view, y_view), (x_template, y_template)):
        x.from_numpy(xv)
        y.from_numpy(yv)

    def updates(x, y):
        la.axpy(0.3, x, y)
        la.axpy(alpha, x, y, scale=-1.0, valid=valid)
        # The same storage as both operands.
        la.axpy(1.0 / 3.0, y, y)

    views0, templates0 = _instances(_VIEW_KERNELS), _instances(_TEMPLATE_KERNELS)
    updates(x_view, y_view)
    assert _instances(_VIEW_KERNELS)[0] == views0[0] + 2
    assert _instances(_TEMPLATE_KERNELS) == templates0
    with _template_route():
        updates(x_template, y_template)
    assert _instances(_VIEW_KERNELS)[0] == views0[0] + 2
    assert _instances(_TEMPLATE_KERNELS)[0] > templates0[0]
    assert _same_bits(y_view.to_numpy(), y_template.to_numpy())
    assert _same_bits(x_view.to_numpy(), xv)


@test_utils.test(arch=_VIEW_ARCHS)
@pytest.mark.parametrize("layout", ["scalar", "vector", "matrix"])
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
@pytest.mark.parametrize("out_dtype", [None, ti.f64])
def test_dot_into_through_views_equals_the_template_kernel(layout, dtype, np_dtype, out_dtype):
    """Integer-valued operands: every partial sum is exact, so the result does
    not depend on the order of the additions, which neither route fixes."""
    rng = np.random.default_rng(42)
    x, y = _operand_pair(layout, dtype)
    xv = rng.integers(-8, 9, x.to_numpy().shape).astype(np_dtype)
    yv = rng.integers(-8, 9, xv.shape).astype(np_dtype)
    x.from_numpy(xv)
    y.from_numpy(yv)
    out_view = ti.field(out_dtype or dtype, shape=())
    out_template = ti.field(out_dtype or dtype, shape=())
    expected = float((xv.astype(np.float64) * yv.astype(np.float64)).sum())
    views0, templates0 = _instances(_VIEW_KERNELS), _instances(_TEMPLATE_KERNELS)
    for mode in _MODES:
        la.dot_into(out_view, x, y, reduction_mode=mode)
        with _template_route():
            la.dot_into(out_template, x, y, reduction_mode=mode)
        assert out_view[None] == out_template[None] == expected, mode
    assert _instances(_VIEW_KERNELS)[1:] == [views0[1] + 1, views0[2] + 2]
    assert _instances(_TEMPLATE_KERNELS)[1:] == [templates0[1] + 1, templates0[2] + 2]


@test_utils.test(arch=_VIEW_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("layout", ["soa", "blocked", "shared_cell"])
def test_storage_without_a_view_uses_the_template_kernels(layout):
    n = 24
    rng = np.random.default_rng(43)
    other = None
    if layout == "soa":
        x, y = ti.Vector.field(2, ti.f64), ti.Vector.field(2, ti.f64)
        for field in (x, y):
            for k in range(2):
                ti.root.dense(ti.i, n).place(field.get_scalar_field(k))
        element_shape = (2,)
    elif layout == "blocked":
        x, y = ti.field(ti.f64), ti.field(ti.f64)
        ti.root.dense(ti.i, 4).dense(ti.i, n // 4).place(x)
        ti.root.dense(ti.i, 4).dense(ti.i, n // 4).place(y)
        element_shape = ()
    else:
        x, y, other = ti.field(ti.f64), ti.field(ti.f64), ti.field(ti.f64)
        ti.root.dense(ti.i, n).place(x, other)
        ti.root.dense(ti.i, n).place(y)
        element_shape = ()
    out = ti.field(ti.f64, shape=())
    xv = rng.standard_normal(x.to_numpy().shape)
    yv = rng.standard_normal(xv.shape)
    x.from_numpy(xv)
    y.from_numpy(yv)
    la.describe(x)
    assert la._view(x, element_shape) is None
    assert la._view(out, ()) is not None

    views0, templates0 = _instances(_VIEW_KERNELS), _instances(_TEMPLATE_KERNELS)
    la.axpy(0.375, x, y)
    expected = yv + 0.375 * xv
    eps = np.finfo(np.float64).eps
    np.testing.assert_allclose(y.to_numpy(), expected, rtol=0, atol=4 * eps * (np.abs(yv) + np.abs(xv)).max())
    la.dot_into(out, x, y)
    products = xv * y.to_numpy()
    assert abs(out[None] - products.sum()) <= products.size * np.finfo(np.float64).eps * np.abs(products).sum()
    assert _instances(_VIEW_KERNELS) == views0
    assert _instances(_TEMPLATE_KERNELS)[:2] == [templates0[0] + 1, templates0[1] + 1]
    if other is not None:
        np.testing.assert_array_equal(other.to_numpy(), np.zeros(n))


@test_utils.test(arch=_VIEW_ARCHS, default_fp=ti.f64)
def test_views_are_not_formed_for_other_flags_or_while_recording():
    x = ti.field(ti.f64, shape=4)
    flag = ti.field(ti.u1, shape=())
    la.describe(x)
    assert la._view(flag, ()) is None
    assert la._views((x, ())) is not None
    runtime = ti.lang.impl.get_runtime()
    assert runtime.target_tape is None
    runtime.target_tape = object()
    try:
        assert la._views((x, ())) is None
    finally:
        runtime.target_tape = None
    with _template_route():
        assert la._views((x, ())) is None


@test_utils.test(exclude=_VIEW_ARCHS, default_fp=ti.f32)
def test_other_backends_have_no_views():
    x = ti.field(ti.f32, shape=4)
    y = ti.field(ti.f32, shape=4)
    x.fill(1.0)
    la.describe(x)
    assert _storage(x) == [[]]
    assert la._view(x, ()) is None
    la.axpy(2.0, x, y)
    np.testing.assert_array_equal(y.to_numpy(), np.full(4, 2.0, dtype=np.float32))
    assert _instances(_VIEW_KERNELS) == [0, 0, 0]


@test_utils.test(arch=_VIEW_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_view_is_refused_after_tree_destruction_and_id_reuse(dtype, np_dtype):
    itemsize = np.dtype(np_dtype).itemsize
    out = ti.field(dtype, shape=())
    x1 = ti.field(dtype)
    builder1 = ti.FieldsBuilder()
    builder1.dense(ti.i, 4).place(x1)
    tree1 = builder1.finalize()
    tree1_id = tree1.id
    la.describe(x1)
    ((address, stride, count),) = _storage(x1)
    assert address != 0 and (stride, count) == (itemsize, 4)
    assert la._view(x1, ()).shape == (4,)
    la.axpy(1.0, x1, x1)
    ti.sync()
    tree1.destroy()
    assert _storage(x1) == [[]]
    assert la._view(x1, ()) is None
    with pytest.raises(la.FieldLayoutError, match="destroyed"):
        la.axpy(1.0, x1, x1)

    # The id is reused by a tree with another layout; the old field stays
    # refused and the new one is addressed in the new tree.
    pad = ti.field(dtype)
    x2 = ti.field(dtype)
    builder2 = ti.FieldsBuilder()
    builder2.dense(ti.i, 6).place(pad)
    builder2.dense(ti.i, 6).place(x2)
    tree2 = builder2.finalize()
    assert tree2.id == tree1_id
    assert _storage(x1) == [[]]
    assert la._view(x1, ()) is None
    with pytest.raises(la.FieldLayoutError, match="destroyed"):
        la.dot_into(out, x2, x1)
    assert la._view(x2, ()).shape == (6,)
    x2.fill(1)
    la.axpy(1.0, x2, x2)
    la.dot_into(out, x2, x2)
    assert out[None] == 24
    np.testing.assert_array_equal(x2.to_numpy(), np.full(6, 2, dtype=np_dtype))
    np.testing.assert_array_equal(pad.to_numpy(), np.zeros(6, dtype=np_dtype))


@test_utils.test(arch=_VIEW_ARCHS)
def test_tree_without_a_buffer_that_reuses_an_id_has_no_view():
    """A tree whose types were only compiled has no storage, also under the id
    of a destroyed tree that had some."""
    prog = ti.lang.impl.get_runtime().prog
    x1 = ti.field(ti.f64)
    builder1 = ti.FieldsBuilder()
    builder1.dense(ti.i, 4).place(x1)
    tree1 = builder1.finalize()
    tree1_id = tree1.id
    la.describe(x1)
    assert _storage(x1) != [[]]
    tree1.destroy()

    x2 = ti.field(ti.f64)
    builder2 = ti.FieldsBuilder()
    builder2.dense(ti.i, 4).place(x2)
    tree2 = builder2._finalize_for_aot()
    assert tree2.id == tree1_id
    assert prog.field_tree_generation(x2._get_field_members()[0].ptr) > 0
    assert _storage(x2) == [[]]
    assert la._view(x2, ()) is None


@test_utils.test(arch=_VIEW_ARCHS)
def test_components_of_one_field_share_a_dtype():
    """A view has one element type, and the engine refuses a vector field
    whose components differ in dtype, so every viewed field is uniform."""
    with pytest.raises(RuntimeError, match="same compute type"):
        ti.Vector.field(2, [ti.f32, ti.i32], shape=2)
    same = ti.Vector.field(2, [ti.f32, ti.f32], shape=2)
    la.describe(same)
    (first, stride, count), (second, _, _) = _storage(same)
    assert (second - first, stride, count) == (4, 8, 2)
    assert la._view(same, (2,)).shape == (2,)


@test_utils.test(arch=_VIEW_ARCHS)
@pytest.mark.parametrize("mode", _MODES)
def test_dot_into_of_cancelling_f32_products_on_both_routes(mode):
    """f32 products 2**24, 1, -2**24, whose sum depends on the order of the additions.

    The compensated modes define the order: each product is alone in its
    partial, so the partials are exact, and one thread folds them in index
    order. A plain f32 sum in that order gives 0; the Kahan and the Neumaier
    fold both give 1, on either route. "atomic" defines no order, so it is
    held to its error bound only.
    """
    n = 1 << 16
    _, chunk, _ = la._partition(n)
    # Element j * chunk goes to partial j on every backend.
    where = np.arange(3) * chunk
    products = np.zeros(n, dtype=np.float32)
    products[where] = [2.0**24, 1.0, -(2.0**24)]
    plain = np.float32(0)
    for value in products[where]:
        plain = np.float32(plain + value)
    assert plain == 0
    x = ti.field(ti.f32, shape=n)
    y = ti.field(ti.f32, shape=n)
    out_view = ti.field(ti.f32, shape=())
    out_template = ti.field(ti.f32, shape=())
    x.fill(1.0)
    y.from_numpy(products)
    la.dot_into(out_view, x, y, reduction_mode=mode)
    with _template_route():
        la.dot_into(out_template, x, y, reduction_mode=mode)
    if mode == "atomic":
        bound = 3 * (np.finfo(np.float32).eps / 2) * float(np.abs(products).sum(dtype=np.float64))
        assert abs(out_view[None] - 1.0) <= bound
        assert abs(out_template[None] - 1.0) <= bound
    else:
        assert out_view[None] == out_template[None] == 1.0


_CACHE_SCRIPT = textwrap.dedent(
    """
    import sys
    import taichi as ti
    from taichi.nw import linalg as la

    arch, cache, layout, dtype = sys.argv[1], sys.argv[2], sys.argv[3], getattr(ti, sys.argv[4])
    ti.init(arch=getattr(ti, arch), enable_fallback=False,
            offline_cache=True, offline_cache_file_path=cache)
    if layout == "a":
        x = ti.field(dtype, shape=40)
        y = ti.field(dtype, shape=40)
        out = ti.field(dtype, shape=())
    else:
        pad = ti.field(ti.i32, shape=7)
        out = ti.field(dtype, shape=())
        x = ti.field(dtype, shape=(5, 9), offset=(1, -2))
        y = ti.field(dtype, shape=(5, 9), offset=(1, -2))

    # Values are written and read through views as well, so every kernel of
    # this process takes arrays only and no key depends on the layout.
    @ti.kernel
    def seed(x: ti.types.ndarray(), y: ti.types.ndarray()):
        for i in range(x.shape[0]):
            x[i] = i + 1
            y[i] = 2

    @ti.kernel
    def store(a: ti.types.ndarray(), i: ti.i32, value: ti.f64):
        a[i] = value

    @ti.kernel
    def element(a: ti.types.ndarray(), i: ti.i32) -> ti.f64:
        return a[i]

    def view(field):
        return la._view(field, ())

    # Materializes the fields: a view needs a live tree.
    la.describe(x)
    n = 1
    for extent in x.shape:
        n *= extent
    seed(view(x), view(y))
    la.axpy(2.0, x, y)
    # x[k - 1] = k and y[k - 1] = 2 + 2 k: a kernel that stopped at the
    # element count of another layout leaves 2 in the last element.
    assert element(view(y), 0) == 4
    assert element(view(y), n - 1) == 2 + 2 * n
    expected = sum(k * (2 + 2 * k) for k in range(1, n + 1))
    la.dot_into(out, x, y)
    assert element(view(out), 0) == expected
    store(view(out), 0, -1.0)
    la.dot_into(out, x, y, reduction_mode="kahan")
    assert element(view(out), 0) == expected
    for name in ("_update_view_kernel", "_sum_view_kernel", "_sum_compensated_view_kernel"):
        assert len(getattr(la, name)._primal.compiled_kernels) == 1, name
    ti.sync()
    # Destroying the program writes the offline cache and prints the counters.
    ti.reset()
    """
)


def _run_cache_script(tmp_path, arch, layout, dtype):
    script = tmp_path / "view_cache_probe.py"
    script.write_text(_CACHE_SCRIPT)
    env = dict(os.environ)
    # TI_ARCH would override the arch= argument of ti.init.
    for name in ("TI_OFFLINE_CACHE_FILE_PATH", "TI_ARCH", "TI_NW_CUDA_PTX_CACHE"):
        env.pop(name, None)
    env["TI_NW_CUDA_JIT_STATS"] = "1"
    result = subprocess.run(
        [sys.executable, str(script), arch, str(tmp_path / "cache"), layout, dtype],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stderr.splitlines() if line.startswith(probe.PREFIX)]
    assert len(lines) == 1
    return probe._parse(lines[0])


@pytest.mark.parametrize("arch_name", ["cpu", "cuda"])
def test_view_kernels_are_loaded_from_the_offline_cache_for_other_fields(tmp_path, arch_name):
    """The key of a view kernel holds the element type, not the field or its tree."""
    probe._arch_param(arch_name)
    cold = _run_cache_script(tmp_path, arch_name, "a", "f64")
    assert cold["cache_misses"] >= 3
    assert cold["cache_disk_hits"] == 0
    assert cold["cache_files_written"] >= 3

    # Another process, other shapes, offsets and field order, one more field
    # in the tree: every kernel comes from the cache.
    warm = _run_cache_script(tmp_path, arch_name, "b", "f64")
    assert warm["cache_misses"] == 0
    assert warm["cache_disk_hits"] == cold["cache_misses"]
    assert warm["cache_disk_failures"] == 0
    assert warm["cache_files_written"] == 0
    if arch_name == "cuda":
        assert warm["ptx_cache_rejected"] == 0
        assert warm["ptx_cache_hits"] >= 1
        assert warm["ptx_cache_hits"] + warm["ptx_cache_bypassed"] == warm["kernel_modules"]

    # Another element type: other kernels.
    other = _run_cache_script(tmp_path, arch_name, "b", "f32")
    assert other["cache_misses"] >= 3
    assert other["cache_disk_hits"] == 0
