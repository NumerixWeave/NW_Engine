# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Calling convention of native tensor operations (NwTensorOpStmt).

The probe operations have no numerical meaning: ``abi_probe_affine`` returns
``2 x + k`` for element ``k`` of a scalar or tensor ``x``; ``abi_probe_factor``
returns a copy of a square matrix, an i32 permutation ``n - 1 - k`` and an i32
status ``1000 n + (number of negative entries)``. They check operand packing,
element order, integer results, local mutation, dynamic indexing, several call
sites and callers, and offline-cache round trips.
"""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _native, _native_table
from tests import test_utils

NATIVE_ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f64, ti.f32]


def _np(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _affine(x):
    (out,) = _native.insert("abi_probe_affine", (x,), "abi_probe_affine")
    return out


def _factor(a):
    return _native.insert("abi_probe_factor", (a,), "abi_probe_factor")


def test_operation_ids_only_grow():
    """Operations are numbered in table order and new ones are appended, so
    the id of an existing operation never changes. The generated operations
    come last, in the order of ``_native_order.py``."""
    generated = [entry["name"] for entry in _native_table.GENERATED]
    assert generated[:2] == ["inverse3_det", "pk1_to_pk2_pullback"]
    from taichi._lib import core as _ti_core  # pylint: disable=import-outside-toplevel

    assert _ti_core.nw_tensor_op_names() == [
        "tensor4_transform_full",
        "tensor4_transform_mandel",
        "abi_probe_affine",
        "abi_probe_factor",
        "compensated_kahan_step",
        "compensated_neumaier_step",
        "tensor4_transform_mandel_acc",
        "lu_factor_equilibrated",
        "lu_solve_vec",
        "triangular_solve",
        "cholesky_factor",
        "cholesky_solve_vec",
        "sym_eigvals_bounded",
        "sym_lstsq_bounded",
        "lu_factor_unscaled",
        "lu_solve_mat",
        "lu_solve_unscaled",
        "tensor4_mode2",
        "lu_factor_solve_vec",
        "lu_factor_rolled",
        "lu_solve_vec_rolled",
        "lu_row_scaled_solve",
        *generated,
    ]
    assert _ti_core.nw_native_abi_version() == 1


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_scalar_operand(dtype):
    x = ti.field(dtype, shape=4)
    y = ti.field(dtype, shape=4)
    x.from_numpy(np.array([1.5, -2.0, 0.25, 7.0], _np(dtype)))

    @ti.kernel
    def run():
        for i in x:
            y[i] = _affine(x[i])

    run()
    assert np.array_equal(y.to_numpy(), 2 * x.to_numpy())


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(3, 3), (6, 6), (7, 7), (9, 9), (81,)])
def test_tensor_operands_keep_row_major_order(dtype, shape):
    rng = np.random.default_rng(21)
    size = int(np.prod(shape))
    data = rng.standard_normal((5,) + shape).astype(_np(dtype))
    if len(shape) == 2:
        x = ti.Matrix.field(shape[0], shape[1], dtype, shape=5)
        y = ti.Matrix.field(shape[0], shape[1], dtype, shape=5)
    else:
        x = ti.Vector.field(shape[0], dtype, shape=5)
        y = ti.Vector.field(shape[0], dtype, shape=5)
    x.from_numpy(data)

    @ti.kernel
    def run():
        for i in x:
            y[i] = _affine(x[i])

    run()
    expected = 2 * data + np.arange(size, dtype=_np(dtype)).reshape(shape)
    assert np.array_equal(y.to_numpy(), expected)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [3, 6, 7, 9])
def test_mixed_float_and_integer_results(dtype, n):
    rng = np.random.default_rng(22)
    data = rng.standard_normal((4, n, n)).astype(_np(dtype))
    a = ti.Matrix.field(n, n, dtype, shape=4)
    copy = ti.Matrix.field(n, n, dtype, shape=4)
    perm = ti.Vector.field(n, ti.i32, shape=4)
    status = ti.field(ti.i32, shape=4)
    a.from_numpy(data)

    @ti.kernel
    def run():
        for i in a:
            c, p, s = _factor(a[i])
            copy[i] = c
            perm[i] = p
            status[i] = s

    run()
    assert np.array_equal(copy.to_numpy(), data)
    assert np.array_equal(perm.to_numpy(), np.broadcast_to(np.arange(n - 1, -1, -1), (4, n)))
    assert np.array_equal(status.to_numpy(), 1000 * n + (data < 0).reshape(4, -1).sum(axis=1))


@test_utils.test(arch=NATIVE_ARCHS)
def test_local_mutation_dynamic_index_and_reuse():
    n = 7
    a = ti.Matrix.field(n, n, ti.f64, shape=())
    out = ti.field(ti.f64, shape=n)
    a.from_numpy(np.arange(n * n, dtype=np.float64).reshape(n, n))

    @ti.kernel
    def run(j: ti.i32):
        for _ in range(1):
            r = _affine(a[None])
            r[j, j] = -1.0
            s = _affine(r)
            for k in range(n):
                out[k] = s[k, (k + j) % n]

    run(3)
    r = 2 * np.arange(n * n).reshape(n, n) + np.arange(n * n).reshape(n, n)
    r[3, 3] = -1.0
    s = 2 * r + np.arange(n * n).reshape(n, n)
    assert np.array_equal(out.to_numpy(), [s[k, (k + 3) % n] for k in range(n)])


@test_utils.test(arch=NATIVE_ARCHS)
def test_several_callers_and_call_sites():
    x = ti.Matrix.field(3, 3, ti.f64, shape=())
    y = ti.Matrix.field(3, 3, ti.f64, shape=4)
    x.from_numpy(np.arange(9.0).reshape(3, 3))

    @ti.func
    def twice(m):
        return _affine(_affine(m))

    @ti.kernel
    def first():
        y[0] = twice(x[None])
        y[1] = _affine(x[None])

    @ti.kernel
    def second():
        y[2] = twice(x[None])
        y[3] = _affine(y[1])

    first()
    second()
    k = np.arange(9.0).reshape(3, 3)
    once = 2 * k + k
    assert np.array_equal(y.to_numpy()[0], 2 * once + k)
    assert np.array_equal(y.to_numpy()[1], once)
    assert np.array_equal(y.to_numpy()[2], 2 * once + k)
    assert np.array_equal(y.to_numpy()[3], 2 * once + k)


@test_utils.test(arch=NATIVE_ARCHS)
def test_unknown_operation_and_bad_operands_are_reported():
    x = ti.field(ti.i32, shape=())
    m = ti.Matrix.field(2, 3, ti.f64, shape=())

    @ti.kernel
    def unknown():
        _native.insert("no_such_op", (x[None],), "no_such_op")

    @ti.kernel
    def integer():
        x[None] = ti.cast(_affine(x[None]), ti.i32)

    @ti.kernel
    def rectangular():
        _factor(m[None])

    with pytest.raises(ti.TaichiSyntaxError, match="no native operation 'no_such_op'"):
        unknown()
    with pytest.raises(ti.TaichiTypeError, match="only f32 and f64"):
        integer()
    with pytest.raises(ti.TaichiTypeError, match="square matrix"):
        rectangular()


_RESTART_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import taichi as ti
    from taichi.nw import _native

    ti.init(arch=getattr(ti, sys.argv[1]), offline_cache=True, offline_cache_file_path=sys.argv[2])
    x = ti.Matrix.field(9, 9, ti.f64, shape=2)
    y = ti.Matrix.field(9, 9, ti.f64, shape=2)
    x.from_numpy(np.arange(162.0).reshape(2, 9, 9))

    @ti.kernel
    def run():
        for i in x:
            (o,) = _native.insert("abi_probe_affine", (x[i],), "probe")
            y[i] = o

    run()
    print("SUM", float(y.to_numpy().sum()))
    """
)


@pytest.mark.parametrize("arch_name", ["cpu", "cuda"])
def test_offline_cache_survives_process_restart(tmp_path, arch_name):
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
    x = np.arange(162.0).reshape(2, 9, 9)
    expected = float((2 * x + np.arange(81.0).reshape(9, 9)).sum())
    assert first == second == [f"SUM {expected}"]
    assert files_after_first and files_after_first == files_after_second
