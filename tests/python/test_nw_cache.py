# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Offline-cache identity of kernels that call native tensor operations.

The key of such a kernel holds the native identity (calling-convention version,
SHA-256 of the native body source, source commit of the build), the operation,
its element type and its inline policy. A kernel compiled against other native
bodies is therefore never loaded from the cache.
"""

import hashlib
import inspect
import os
import pathlib
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi as ti
from taichi._lib import core as _ti_core
from taichi.lang import kernel_impl
from taichi.nw import _compensated, _native
from taichi.nw import tensors as tt
from tests import test_utils
from tests.python.test_nw_ir import SOLVER_CALLS, solver_kernel

NATIVE_ARCHS = [ti.cpu, ti.cuda]
BODY_SOURCE = pathlib.Path(__file__).resolve().parents[2] / "taichi/runtime/llvm/runtime_module/nw_tensor_ops.h"


def _cache_files(path):
    return sorted(p.name for p in pathlib.Path(path).rglob("*.tic"))


def test_native_identity_names_abi_body_hash_and_commit():
    identity = ti.nw.native_identity()
    match = re.fullmatch(r"abi=(\d+);body=([0-9a-f]{64});build=([0-9a-f]+)", identity)
    assert match, identity
    assert int(match.group(1)) == _ti_core.nw_native_abi_version() == ti.nw.capabilities()["abi"]
    assert match.group(3) == _ti_core.get_commit_hash()
    if not BODY_SOURCE.exists():
        pytest.skip("native body source not found next to the tests")
    # The header, the bitcode unit, then the generated bodies in the order of their names: the SHA-256 of
    # their SHA-256 digests written one after the other.
    sources = [BODY_SOURCE, BODY_SOURCE.with_name("runtime_nw.cpp")]
    sources += sorted(BODY_SOURCE.with_name("nw_generated").glob("*.h"), key=lambda path: path.name)
    digests = "".join(hashlib.sha256(path.read_bytes()).hexdigest() for path in sources)
    assert match.group(2) == hashlib.sha256(digests.encode()).hexdigest()


def _transform_kernel(dtype, representation, fill=True):
    """Build a kernel that transforms one field into another.

    `from_numpy` compiles and caches Taichi's own copy kernels. Pass
    `fill=False` when the test counts cache files, so that the transform kernel
    is the only kernel compiled; the fields then hold zeros.
    """
    size = 9 if representation == "full" else 6
    C = ti.Matrix.field(size, size, dtype, shape=2)
    A = ti.Matrix.field(3, 3, dtype, shape=2)
    out = ti.Matrix.field(size, size, dtype, shape=2)
    if fill:
        C.from_numpy(np.arange(2 * size * size, dtype=np.float64).reshape(2, size, size))
        A.from_numpy(np.broadcast_to(np.eye(3) * 2.0, (2, 3, 3)).copy())

    @ti.kernel
    def run():
        for i in C:
            out[i] = tt.tensor4_transform(C[i], A[i], representation=representation)

    return run, out


@pytest.mark.parametrize("arch", NATIVE_ARCHS)
def test_identity_change_misses_and_restore_hits(tmp_path, arch):
    if arch not in test_utils.expected_archs():
        pytest.skip("backend not available")
    cache = str(tmp_path / "cache")

    def compile_and_run():
        ti.init(arch=arch, offline_cache=True, offline_cache_file_path=cache, default_fp=ti.f64)
        run, out = _transform_kernel(ti.f64, "full")
        run()
        result = out.to_numpy()
        ti.reset()
        return result

    try:
        first = compile_and_run()
        base = _cache_files(cache)
        assert base
        # Same identity: a cache hit, no new kernel file.
        assert np.array_equal(compile_and_run(), first)
        assert _cache_files(cache) == base
        # A changed body under the same operation and symbol: a miss.
        _ti_core.nw_set_native_identity_override("abi=1;body=" + "0" * 64 + ";build=test")
        assert np.array_equal(compile_and_run(), first)
        changed = _cache_files(cache)
        assert len(changed) == len(base) + 1
        # Back to the build identity: the original entry is used again.
        _ti_core.nw_set_native_identity_override("")
        compile_and_run()
        assert _cache_files(cache) == changed
    finally:
        _ti_core.nw_set_native_identity_override("")
        ti.reset()


@pytest.mark.parametrize("arch", NATIVE_ARCHS)
def test_variants_have_distinct_keys(tmp_path, arch):
    if arch not in test_utils.expected_archs():
        pytest.skip("backend not available")
    cache = str(tmp_path / "cache")
    variants = [("full", ti.f64, "default"), ("full", ti.f32, "default"), ("mandel", ti.f64, "default")]
    variants.append(("full", ti.f64, "inline"))
    counts = []
    try:
        for representation, dtype, policy in variants:
            ti.init(arch=arch, offline_cache=True, offline_cache_file_path=cache, default_fp=ti.f64)
            previous = _native.set_inline_policy(policy)
            try:
                # One cache file per variant: nothing but the transform
                # kernel is compiled here.
                run, _ = _transform_kernel(dtype, representation, fill=False)
                run()
            finally:
                _native.set_inline_policy(previous)
            ti.reset()
            counts.append(len(_cache_files(cache)))
    finally:
        ti.reset()
    assert counts == [1, 2, 3, 4]


def _inverse_kernel(positive, fill):
    """A kernel with one native inverse3_det, its inputs built from an unfilled field so that
    it is the only kernel compiled: minus the identity at point 0, the zero matrix at point 1."""
    A = ti.Matrix.field(3, 3, ti.f64, shape=2)
    inv = ti.Matrix.field(3, 3, ti.f64, shape=2)
    status = ti.field(ti.i32, shape=2)

    @ti.kernel
    def run():
        for i in A:
            M = A[i] - ti.Matrix.identity(ti.f64, 3) * ti.cast(1 - i, ti.f64)
            B, d, s = tt.inverse3_det(M, require_positive=positive, on_failure=fill, native=True)
            inv[i] = B
            status[i] = s

    return run, inv, status


_INVERSE_FLAGS = [(False, "zero"), (True, "zero"), (False, "nan"), (True, "nan")]


@pytest.mark.parametrize("flags", _INVERSE_FLAGS)
@pytest.mark.parametrize("arch", NATIVE_ARCHS)
def test_inverse_flags_each_miss_once_and_are_loaded_again(tmp_path, arch, flags):
    """Each value of the two flags of the native inverse3_det alone, in a cache that holds the
    three other values: its kernel is compiled once, adds one file, and is then loaded with
    the behaviour of its own flags."""
    if arch not in test_utils.expected_archs():
        pytest.skip("backend not available")
    cache = str(tmp_path / "cache")

    def compile_and_run(positive, fill):
        ti.init(arch=arch, offline_cache=True, offline_cache_file_path=cache, default_fp=ti.f64)
        run, inv, status = _inverse_kernel(positive, fill)
        run()
        inverse, code = inv.to_numpy(), status.to_numpy()
        ti.reset()
        # Minus the identity is rejected only when a positive determinant is required.
        assert code.tolist() == [19 if positive else 0, 19], (positive, fill)
        if not positive:
            np.testing.assert_array_equal(inverse[0], -np.eye(3))
        rejected = inverse[1:] if not positive else inverse
        assert np.all(np.isnan(rejected)) if fill == "nan" else not rejected.any(), (positive, fill)
        return set(_cache_files(cache))

    try:
        others = [other for other in _INVERSE_FLAGS if other != flags]
        # The first initialization also caches the kernels that read the fields back; they are the
        # same for every value, so each later value adds the one file of its own kernel.
        files = compile_and_run(*others[0])
        assert files
        for other in others[1:]:
            after = compile_and_run(*other)
            assert len(after - files) == 1 and files <= after, other
            files = after
        # A miss: no kernel of the three other values is taken for this one.
        after = compile_and_run(*flags)
        assert len(after - files) == 1 and files <= after
        # A hit, for this value and for the others.
        for again in [flags] + others:
            assert compile_and_run(*again) == after, again
    finally:
        ti.reset()


def _transform_add_kernel(dtype):
    """Build a kernel that adds one Mandel transform into an accumulator.

    The fields are not filled, so that this kernel is the only one compiled.
    """
    C = ti.Matrix.field(6, 6, dtype, shape=2)
    A = ti.Matrix.field(3, 3, dtype, shape=2)
    out = ti.Matrix.field(6, 6, dtype, shape=2)

    @ti.kernel
    def run():
        for i in C:
            out[i] = tt.tensor4_transform_add(out[i], C[i], A[i])

    return run


@pytest.mark.parametrize("arch", NATIVE_ARCHS)
def test_transform_add_has_keys_of_its_own(tmp_path, arch):
    """The accumulating operation never shares a cache entry with the Mandel
    transform, and its dtype and inline variants have distinct keys."""
    if arch not in test_utils.expected_archs():
        pytest.skip("backend not available")
    cache = str(tmp_path / "cache")
    variants = [("transform", ti.f64, "default"), ("add", ti.f64, "default"), ("add", ti.f32, "default")]
    variants.append(("add", ti.f64, "inline"))
    # The first accumulating variant again: a hit, no new file.
    variants.append(("add", ti.f64, "default"))
    counts = []
    try:
        for kind, dtype, policy in variants:
            ti.init(arch=arch, offline_cache=True, offline_cache_file_path=cache, default_fp=ti.f64)
            previous = _native.set_inline_policy(policy)
            try:
                if kind == "transform":
                    run, _ = _transform_kernel(dtype, "mandel", fill=False)
                else:
                    run = _transform_add_kernel(dtype)
                run()
            finally:
                _native.set_inline_policy(previous)
            ti.reset()
            counts.append(len(_cache_files(cache)))
    finally:
        ti.reset()
    assert counts == [1, 2, 3, 4, 4]


def _compensated_kernel(dtype, method):
    """Build a kernel that folds a field with a compensated step.

    The field is not filled, so that this kernel is the only one compiled.
    """
    step = _compensated.kahan_step if method == "kahan" else _compensated.neumaier_step
    x = ti.field(dtype, shape=8)
    out = ti.field(dtype, shape=())

    @ti.kernel
    def run():
        for _ in range(1):
            s = ti.cast(0, dtype)
            c = ti.cast(0, dtype)
            for k in range(8):
                s, c = step(s, c, x[k])
            out[None] = s + c

    return run


@pytest.mark.parametrize("arch", NATIVE_ARCHS)
def test_compensated_variants_have_distinct_keys(tmp_path, arch):
    if arch not in test_utils.expected_archs():
        pytest.skip("backend not available")
    cache = str(tmp_path / "cache")
    variants = [("kahan", ti.f64, "default"), ("kahan", ti.f32, "default"), ("neumaier", ti.f64, "default")]
    variants.append(("neumaier", ti.f64, "inline"))
    # The first variant again: a hit, no new file.
    variants.append(("kahan", ti.f64, "default"))
    counts = []
    try:
        for method, dtype, policy in variants:
            ti.init(arch=arch, offline_cache=True, offline_cache_file_path=cache, default_fp=ti.f64)
            previous = _native.set_inline_policy(policy)
            try:
                _compensated_kernel(dtype, method)()
            finally:
                _native.set_inline_policy(previous)
            ti.reset()
            counts.append(len(_cache_files(cache)))
    finally:
        ti.reset()
    assert counts == [1, 2, 3, 4, 4]


def _solver_variants(op):
    """(dtype, order, inline policy) variants of one solver operation, each with a key of its own."""
    orders = SOLVER_CALLS[op].orders
    n = orders[0]
    variants = [(ti.f64, n, "default"), (ti.f32, n, "default")]
    variants += [(ti.f64, m, "default") for m in orders[1:]]
    variants += [(ti.f64, n, "inline"), (ti.f64, n, "outline")]
    if op in ("lu_solve_mat", "lu_solve_unscaled"):
        variants.append((ti.f64, n, "default", 1))
    return variants


@pytest.mark.parametrize("op", sorted(SOLVER_CALLS))
@pytest.mark.parametrize("arch", NATIVE_ARCHS)
def test_solver_keys_follow_operation_dtype_order_policy_and_identity(tmp_path, arch, op):
    """Every dtype, order and inline policy of a solver operation has a key of
    its own; the same variant hits; another native identity misses, and the
    build identity finds the original entry again."""
    if arch not in test_utils.expected_archs():
        pytest.skip("backend not available")
    cache = str(tmp_path / "cache")

    def compile_once(dtype, n, policy, cols=6):
        ti.init(arch=arch, offline_cache=True, offline_cache_file_path=cache, default_fp=ti.f64)
        previous = _native.set_inline_policy(policy)
        try:
            # The fields are not filled, so this kernel is the only one compiled.
            solver_kernel(op, dtype, n, cols=cols)()
        finally:
            _native.set_inline_policy(previous)
        ti.reset()
        return len(_cache_files(cache))

    variants = _solver_variants(op)
    counts = []
    try:
        for variant in variants:
            counts.append(compile_once(*variant))
        counts.append(compile_once(*variants[0]))
        _ti_core.nw_set_native_identity_override("abi=1;body=" + "0" * 64 + ";build=test")
        counts.append(compile_once(*variants[0]))
        _ti_core.nw_set_native_identity_override("")
        counts.append(compile_once(*variants[0]))
    finally:
        _ti_core.nw_set_native_identity_override("")
        ti.reset()
    k = len(variants)
    assert counts == list(range(1, k + 1)) + [k, k + 1, k + 1]


_SOLVER_RESTART_SCRIPT = textwrap.dedent(
    """
    import sys
    import taichi as ti
    from tests.python.test_nw_ir import SOLVER_CALLS, solver_kernel

    arch, cache, op = sys.argv[1:4]
    ti.init(arch=getattr(ti, arch), offline_cache=True, offline_cache_file_path=cache)
    solver_kernel(op, ti.f64, SOLVER_CALLS[op].orders[0])()
    ti.sync()
    print("DONE")
    """
)

# A kernel loaded from the cache leaves its file untouched; a kernel compiled
# again writes its file anew (see test_nw_cache_build_id.py).
_OLD_MTIME_NS = 1_000_000_000 * 10**9


@pytest.mark.parametrize("op", sorted(SOLVER_CALLS))
@pytest.mark.parametrize("arch_name", ["cpu", "cuda"])
def test_solver_kernel_is_loaded_after_process_restart(tmp_path, arch_name, op):
    if getattr(ti, arch_name) not in test_utils.expected_archs():
        pytest.skip(f"{arch_name} not available")
    script = tmp_path / "restart.py"
    script.write_text(_SOLVER_RESTART_SCRIPT)
    cache = tmp_path / "cache"
    env = dict(os.environ)
    env.pop("TI_OFFLINE_CACHE_FILE_PATH", None)
    # The script imports the call table from the tests package.
    root = str(pathlib.Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)

    def run_once():
        result = subprocess.run(
            [sys.executable, str(script), arch_name, str(cache), op],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        assert "DONE" in result.stdout

    run_once()
    files = sorted(cache.rglob("*.tic"))
    assert files
    for path in files:
        os.utime(path, ns=(_OLD_MTIME_NS, _OLD_MTIME_NS))
    run_once()
    assert sorted(cache.rglob("*.tic")) == files
    assert all(path.stat().st_mtime_ns == _OLD_MTIME_NS for path in files)


# Builders of kernels and functions with equal bodies. The body of each is on
# the third line after the builder's own; see _body_line.
def _build_store_first(x, column):
    @ti.kernel
    def store_first():
        x[3, column] = 1

    return store_first


def _build_store_second(x, column):
    @ti.kernel
    def store_second():
        x[3, column] = 1

    return store_second


def _build_func_first(x, column):
    @ti.func
    def store():
        x[3, column] = 1

    return store


def _build_func_second(x, column):
    @ti.func
    def store():
        x[3, column] = 1

    return store


def _build_real_func_first(x, column):
    @ti.real_func
    def store(value: ti.i32) -> ti.i32:
        x[3, column] = value + value
        return value

    return store


def _build_real_func_second(x, column):
    @ti.real_func
    def store(value: ti.i32) -> ti.i32:
        x[3, column] = value + value
        return value

    return store


def _build_caller(function):
    @ti.kernel
    def call():
        function()

    return call


def _build_real_func_caller(function):
    @ti.kernel
    def call():
        function(1)

    return call


def _caller_of(build_function, build_caller=_build_caller):
    return lambda x, column: build_caller(build_function(x, column))


def _body_line(build):
    return inspect.getsourcelines(build)[1] + 3


_STORE_SHAPE = (8, 16)


def _init_store(arch, cache, build, column, monkeypatch, **options):
    """Start a program on `cache` and build one kernel that writes x[3, column]. The process-wide
    kernel counter, a part of every kernel's name, starts at zero again, so kernels whose
    functions have one name also have one kernel name."""
    ti.init(arch=arch, offline_cache=True, offline_cache_file_path=cache, gdb_trigger=False, **options)
    x = ti.field(ti.i32, shape=_STORE_SHAPE)
    monkeypatch.setattr(kernel_impl.Kernel, "counter", 0)
    return build(x, column)


@pytest.mark.parametrize("arch", NATIVE_ARCHS)
def test_debug_kernels_with_equal_bodies_report_their_own_name_and_line(tmp_path, arch, monkeypatch):
    if arch not in test_utils.expected_archs():
        pytest.skip("backend not available")
    cache = str(tmp_path / "cache")
    entries = []
    try:
        # The first kernel again at the end: its own entry is found and none is added.
        for build, name in [
            (_build_store_first, "store_first"),
            (_build_store_second, "store_second"),
            (_build_store_first, "store_first"),
        ]:
            run = _init_store(arch, cache, build, _STORE_SHAPE[1], monkeypatch, debug=True)
            with pytest.raises(RuntimeError) as error:
                run()
            message = str(error.value)
            assert f"(kernel={name}_c" in message
            assert f"line {_body_line(build)}, in {name}:" in message
            ti.reset()
            entries.append(_cache_files(cache))
    finally:
        ti.reset()
    assert [len(files) for files in entries] == [1, 2, 2]
    assert entries[2] == entries[1]


@pytest.mark.parametrize("arch", NATIVE_ARCHS)
def test_debug_kernels_report_the_line_in_the_inlined_function(tmp_path, arch, monkeypatch):
    """One kernel, name and line included, over two inlined functions of one name with equal
    bodies: only the traces inside the functions differ."""
    if arch not in test_utils.expected_archs():
        pytest.skip("backend not available")
    cache = str(tmp_path / "cache")
    kernels = []
    try:
        for build in (_build_func_first, _build_func_second):
            run = _init_store(arch, cache, _caller_of(build), _STORE_SHAPE[1], monkeypatch, debug=True)
            with pytest.raises(RuntimeError) as error:
                run()
            message = str(error.value)
            assert f"line {_body_line(build)}, in store:" in message
            kernels.append(re.search(r"\(kernel=(\w+)\)", message).group(1))
            ti.reset()
    finally:
        ti.reset()
    assert kernels[0] == kernels[1]


@pytest.mark.parametrize(
    "options, entries",
    [({}, 1), ({"debug": True}, 2), ({"check_out_of_bound": True}, 2)],
    ids=["release", "debug", "check_out_of_bound"],
)
@pytest.mark.parametrize(
    "builds",
    [
        (_build_store_first, _build_store_second),
        (_caller_of(_build_func_first), _caller_of(_build_func_second)),
        (
            _caller_of(_build_real_func_first, _build_real_func_caller),
            _caller_of(_build_real_func_second, _build_real_func_caller),
        ),
    ],
    ids=["kernel", "inlined", "real_func"],
)
@pytest.mark.parametrize("arch", NATIVE_ARCHS)
def test_name_and_line_are_in_the_key_only_with_checks(tmp_path, arch, builds, options, entries, monkeypatch):
    """Without the run-time checks, two kernels that differ only in names and lines share one
    cache entry; with them each has its own. The same kernels again add none."""
    if arch not in test_utils.expected_archs():
        pytest.skip("backend not available")
    cache = str(tmp_path / "cache")
    counts = []
    try:
        for build in builds + builds:
            _init_store(arch, cache, build, 0, monkeypatch, **options)()
            ti.reset()
            counts.append(len(_cache_files(cache)))
    finally:
        ti.reset()
    assert counts == [1, entries, entries, entries]
