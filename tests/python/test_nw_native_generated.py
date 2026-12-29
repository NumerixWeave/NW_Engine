# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Every generated native body against the inline form it was recorded from.

The operations are the rows of ``taichi/nw/_native_table.py``; nothing here
names one of them for the comparison. Each is run in both forms on regular
random operands, on its oracle fixtures and on operands with a non-finite
entry, a zero operand and a negated operand, for every combination of its
compile-time keywords.

* Statuses and failure fills: the same bits in both forms, under every math
  setting, with one exception. With fast math Taichi drops ``x - x`` and a
  product with zero from the inline form only. Where a non-finite operand
  reaches the test of a status only through such a term, each form must
  report the status the generator evaluates for it. This is allowed for the
  operands a row names under ``folds`` only.
* Values without fast math, except as below: the same bits; a computed NaN
  matches any NaN.
* Values without fast math in f32 on CUDA for a target from sm_100 on: every
  entry within ``FUSED_BOUND`` units of rounding of the sum of the magnitudes
  of the terms the entry is made of. There the compiler joins pairs of f32
  operations into packed ones, differently in a body, an inlined body and the
  inline form, and the last bits depend on it (``nw_native_compare``). The
  text of a body is the same on both backends, so the CPU comparison holds
  its arithmetic to the bit and this one holds what the CUDA backend makes of
  it: a wrong sign, a wrong operand or a missing term is far outside.
* Values with fast math: the same, with the bound of the table. A result that
  cancels is held to its terms, not to itself; a result whose terms are all
  zero, as after a failure with finite operands, must be zero in both forms.
  Where a term is not a finite number of the type nothing is claimed: with
  fast math the compiler may assume there are no infinities.
* Results that another rounding may return in another basis (eigenvectors,
  singular vectors) or that have no stated magnitude of terms (the
  exponential of a matrix) are held, in each form, to what defines them
  wherever the same bits are not asked for.
* The oracle fixtures: both forms return the statuses the fixture names and,
  wherever a status is zero, its expected values, which do not come from the
  formula.

On CUDA the PTX of each body is checked by one rule.

What a run covers. The rows are tested in parts of ``PART`` rows, one program
per part, and a failure lists every row of the part that failed. By default
each row, element type, math setting and backend is run with one form of the
body, inlined or kept as a call. The form alternates such that each row is
compared in both forms in each element type on each backend, one of them with
fast math and the other without, and the choice shifts from row to row. The
default inline policy is one of the two forms and is not run on its own; the
PTX check runs it. Two environment variables change this:

* ``TI_NW_GENERATED_FULL=1``: every form under every setting, and the PTX of
  every inline policy. For a change to the generator, to the code generation of
  native statements, to the CUDA pipeline or to LLVM.
* ``TI_NW_GENERATED_ROWS=fbar_*,cofactor``: only the rows whose names match.
"""

import fnmatch
import importlib
import json
import os
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi as ti
from taichi._lib import core as _ti_core
from taichi.lang import impl
from taichi.nw import _native, _native_table
from taichi.nw import tensors as t
from tests import test_utils
from tests.python import nw_native_compare as nc
from tests.python.test_nw_tensors import _ptx_definitions

NATIVE_ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f32, ti.f64]
FULL = os.environ.get("TI_NW_GENERATED_FULL", "") == "1"
POLICIES = ("default", "inline", "outline")
ROWS = [entry["name"] for entry in _native_table.GENERATED]
PART = 15


def _parts(names):
    wanted = [pattern for pattern in os.environ.get("TI_NW_GENERATED_ROWS", "").split(",") if pattern]
    if wanted:
        names = [name for name in names if any(fnmatch.fnmatchcase(name, pattern) for pattern in wanted)]
    parts = [names[k:k + PART] for k in range(0, len(names), PART)]
    return [pytest.param(part, id=f"{part[0]}+{len(part) - 1}") for part in parts]


def _np(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


def _formula(entry):
    module, _, function = entry["function"].partition(":")
    return getattr(importlib.import_module(module), function)


def _field(signature, dtype, n):
    """A field of ``n`` values of a signature: of ``dtype``, or of i32 for the signature ``i``."""
    shape = _native_table.shape(signature)
    if signature == "i":
        dtype = ti.i32
    if len(shape) == 2:
        return ti.Matrix.field(shape[0], shape[1], dtype, shape=n)
    if len(shape) == 1:
        return ti.Vector.field(shape[0], dtype, shape=n)
    return ti.field(dtype, shape=n)


def _entries(signature):
    return int(np.prod(_native_table.shape(signature), dtype=int))


def _assembled(signature, dtype, scalars):
    """The operand of a signature from its entries in row order."""
    shape = _native_table.shape(signature)
    if not shape:
        return scalars[0]
    if len(shape) == 1:
        return t._make_matrix(scalars, dtype)
    return t._make_matrix([scalars[i * shape[1]:(i + 1) * shape[1]] for i in range(shape[0])], dtype)


def _flattened(signature, value):
    shape = _native_table.shape(signature)
    if not shape:
        return [value]
    value = t._local(value)
    return [t._at(value, *(int(k) for k in index)) for index in np.ndindex(*shape)]


def _kernel(entry, dtype, n, static, native, traced=None):
    """A kernel of one form: ``run(x, s, y, c)`` reads the operands of the element type from the
    columns of ``x`` and the i32 ones from ``s`` and writes the results to ``y`` and ``c``, one
    point per row. Arrays and not fields, whose copies from and to NumPy compile a kernel each.
    ``traced`` is called once the operation is in the kernel."""
    formula = _formula(entry)
    signatures = [signature for _, signature, _ in entry["inputs"]]
    reals = sum(_entries(signature) for signature in signatures if signature != "i")
    flags = signatures.count("i")
    produced = sum(_entries(signature) for _, signature in entry["outputs"] if signature != "i")
    codes = sum(signature == "i" for _, signature in entry["outputs"])

    def call(*scalars):
        scalars = [t._local(scalar) for scalar in scalars]
        real, flag, operands = scalars[:reals], scalars[reals:], []
        for signature in signatures:
            source = flag if signature == "i" else real
            count = _entries(signature)
            operands.append(_assembled(signature, dtype, source[:count]))
            del source[:count]
        results = _native_table.call(entry, formula, operands, native, static)
        if traced is not None:
            traced()
        pairs = [(signature, value) for (_, signature), value in zip(entry["outputs"], results)]
        real = [scalar for signature, value in pairs if signature != "i" for scalar in _flattened(signature, value)]
        return tuple(real + [value for signature, value in pairs if signature == "i"])

    real_array, code_array = ti.types.ndarray(dtype=dtype, ndim=2), ti.types.ndarray(dtype=ti.i32, ndim=2)

    @ti.kernel
    def run(x: real_array, s: code_array, y: real_array, c: code_array):
        for p in range(n):
            out = call(
                *[x[p, k] for k in ti.static(range(reals))],
                *[s[p, k] for k in ti.static(range(flags))],
            )
            for k in ti.static(range(produced)):
                y[p, k] = out[k]
            for k in ti.static(range(codes)):
                c[p, k] = out[produced + k]

    return run


def _arrays(entry, dtype, data):
    """``(x, s, y, c)`` of ``_kernel`` for operands ``data``; every array has a column."""
    n = len(next(iter(data.values())))
    integer = nc.integer(entry)

    def columns(chosen, kind):
        found = [data[name].reshape(n, -1) for name, _, _ in entry["inputs"] if (name in integer) == chosen]
        return np.ascontiguousarray(np.concatenate(found, axis=1) if found else np.zeros((n, 1)), dtype=kind)

    produced = sum(_entries(signature) for _, signature in entry["outputs"] if signature != "i")
    # Not zeros: a result that a kernel does not write is seen.
    y, c = np.full((n, max(produced, 1)), 7.25, _np(dtype)), np.full((n, len(entry["outputs"])), -7, np.int32)
    return columns(False, _np(dtype)), columns(True, np.int32), y, c


def _run(entry, dtype, data, policies):
    """Results of the inline form and of the native body under each policy:
    ``{("formula" or a policy, variant): [array per result]}``. One kernel per form, so no result
    is computed from another."""
    n = len(next(iter(data.values())))
    results = {}
    previous = _native.get_inline_policy()
    try:
        for form in ("formula", *policies):
            _native.set_inline_policy(previous if form == "formula" else form)
            for v, static in enumerate(_native_table.variants(entry)):
                x, s, y, c = _arrays(entry, dtype, data)
                _kernel(entry, dtype, n, static, form != "formula")(x, s, y, c)
                group, column, code = [], 0, 0
                for _, signature in entry["outputs"]:
                    if signature == "i":
                        group.append(c[:, code].copy())
                        code += 1
                    else:
                        width = _entries(signature)
                        block = y[:, column:column + width].copy()
                        group.append(block.reshape((n,) + _native_table.shape(signature)))
                        column += width
                results[form, v] = group
    finally:
        _native.set_inline_policy(previous)
    return results


def _policies(name, dtype, fast):
    """The inline policies a run compares ``name`` under (see the head of this file)."""
    if FULL:
        return POLICIES
    return (("inline", "outline")[(ROWS.index(name) + (dtype == ti.f64) + fast) % 2],)


def packs_f32():
    """Whether the current backend may join pairs of f32 operations into packed ones."""
    if impl.current_cfg().arch != ti.cuda or os.environ.get("TI_NW_CUDA_SLP") == "0":
        return False
    return int(_ti_core.nw_cuda_emitted_target().removeprefix("sm_")) >= 100


def _mode(dtype, fast):
    if fast:
        return "fast"
    return "fused" if dtype == ti.f32 and packs_f32() else "bits"


def check_rows(names, dtype, mode, policies):
    """Compare both forms of every row of ``names``, the body under each of ``policies(name)``."""
    entries = [_native_table.row(name) for name in names]
    points = [nc.inputs(entry, _np(dtype), mode != "fast") for entry in entries]
    wanted = [k for k, entry in enumerate(entries) if nc.needs_magnitudes(entry, mode)]
    magnitudes = {}
    if wanted:
        if not nc.GENERATOR.exists():
            pytest.skip("generator source not found next to the tests")
        magnitudes = dict(zip(wanted, nc.term_magnitudes([(entries[k], points[k][0]) for k in wanted])))
    failures = []
    for k, (entry, (data, answers)) in enumerate(zip(entries, points)):
        try:
            got = _run(entry, dtype, data, policies(entry["name"]))
        except Exception as error:
            raise RuntimeError(f"{entry['name']} did not run") from error
        for (form, v), native in got.items():
            if form == "formula":
                continue
            try:
                nc.compare(entry, data, answers, got["formula", v], native, mode, magnitudes.get(k), v)
            except AssertionError as error:
                failures.append(f"{entry['name']}, {form}, variant {v}: {error}")
    assert not failures, f"{len(failures)} comparisons failed:\n" + "\n".join(failures)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("names", _parts(ROWS))
def test_generated_bodies_equal_inline_precise(names, dtype):
    check_rows(names, dtype, _mode(dtype, False), lambda name: _policies(name, dtype, False))


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("names", _parts(ROWS))
def test_generated_bodies_match_inline_fast(names, dtype):
    check_rows(names, dtype, "fast", lambda name: _policies(name, dtype, True))


# Rows whose f32 body the compiler packs for sm_100 and later.
PACKED = ("two_point_tangent_apply_6x6", "surface_frame_tri3", "element_cfl_point_4", "fbar_deformation_4")


def test_f32_bodies_have_equal_bits_on_cuda_without_packed_operations():
    """The reason for the bound in f32 on CUDA: with SLP vectorization off no f32 operation of
    these bodies is packed, and the forms have the same bits again. If this fails, the difference
    has another cause than the packed operations. The switch is read when CUDA starts, so the
    comparison runs in a process of its own."""
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("CUDA not available")
    script = (
        "import taichi as ti\n"
        "from tests.python import test_nw_native_generated as g\n"
        "ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False, fast_math=False, device_memory_GB=0.3)\n"
        "assert not g.packs_f32()\n"
        "g.check_rows(g.PACKED, ti.f32, 'bits', lambda name: ('inline', 'outline'))\n"
    )
    path = os.pathsep.join([str(nc.PUBLIC), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=900, check=False,
        env={**os.environ, "TI_NW_CUDA_SLP": "0", "PYTHONPATH": path},
    )
    assert result.returncode == 0, result.stdout + result.stderr


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", ["closed_form_tight", "closed_form", "jacobi", "hybrid"])
def test_principal_values_takes_the_body_of_the_eigenvalues(method, dtype):
    """``principal_values`` has no body of its own: with ``native=True`` it returns the
    eigenvalues of the statement of ``sym_eigvals3``, as its inline form does."""
    entry = _native_table.row("sym_eigvals3_" + method)
    data, answers = nc.inputs(entry, _np(dtype), True)
    n = len(data["A"])
    a = ti.Matrix.field(3, 3, dtype, shape=n)
    inline, native, values = (ti.Vector.field(3, dtype, shape=n) for _ in range(3))
    status = ti.field(ti.i32, shape=n)
    a.from_numpy(data["A"])

    @ti.kernel
    def run():
        for p in range(n):
            inline[p] = ti.nw.spectral.principal_values(a[p], method=method)
            native[p] = ti.nw.spectral.principal_values(a[p], method=method, native=True)
            values[p], status[p] = ti.nw.spectral.sym_eigvals3(a[p], method=method, native=True)

    run()
    x, y, z, codes = (field.to_numpy() for field in (inline, native, values, status))
    mode = _mode(dtype, False)
    nc.compare(entry, data, answers, [z, codes], [y, codes], mode)
    nc.compare(entry, data, answers, [x, codes], [y, codes], mode)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("function", ["polar3", "svd3"])
def test_the_polar_methods_without_a_body(function):
    """For both operations ``native=True`` with
    ``method="qdwh"`` is refused when the kernel is compiled, and ``"auto"`` is the inline form
    there, bit for bit."""
    f = ti.Matrix.field(3, 3, ti.f64, shape=1)
    plain, auto = (ti.Matrix.field(3, 3, ti.f64, shape=1) for _ in range(2))
    f[0] = [[1.5, 0.25, 0.0], [-0.125, 1.0, 0.5], [0.0, 0.375, 0.75]]
    decompose = getattr(ti.nw.spectral, function)

    @ti.kernel
    def refused():
        decompose(f[0], method="qdwh", native=True)

    choices = "'newton' or 'jacobi'"
    with pytest.raises(ti.TaichiSyntaxError, match=f"native=True is available for method={choices} only"):
        refused()

    @ti.kernel
    def run():
        plain[0] = decompose(f[0], method="qdwh")[0]
        auto[0] = decompose(f[0], method="qdwh", native="auto")[0]

    run()
    np.testing.assert_array_equal(plain.to_numpy().view(np.uint64), auto.to_numpy().view(np.uint64))


# ---- native="auto" ----


class _Traced(ti.TaichiCompilationError):
    """Raised inside a kernel once the operation is in it: nothing is compiled."""


def _stop():
    raise _Traced("the operation is in the kernel")


@test_utils.test(arch=NATIVE_ARCHS)
def test_auto_follows_the_route_table(monkeypatch):
    """``native="auto"`` inserts the native statement where the table says "native" for the
    backend, also by a row for the device named by TI_NW_DEVICE, and nowhere else. Every
    operation is traced under four tables and not compiled: the statement is the one that
    ``native=True`` inserts, whose results are compared above."""
    inserted = []
    insert = _native.insert

    def spy(op_name, inputs, public_name):
        inserted.append(op_name)
        return insert(op_name, inputs, public_name)

    monkeypatch.setattr(_native, "insert", spy)
    arch = _native.arch_name(impl.current_cfg().arch)
    for name in ROWS:
        entry = _native_table.row(name)
        data = {key: value.astype(np.int32 if key in nc.integer(entry) else np.float64)
                for key, value in nc.regular(entry, 1).items()}
        arguments = _arrays(entry, ti.f64, data)
        static = _native_table.variants(entry)[0]
        for routes, device, wanted in (
            ({}, "", []),
            ({(name, arch, "*", "bench-device"): "native"}, "", []),
            ({(name, arch, "*", "bench-device"): "native"}, "bench-device", [name]),
            ({(name, arch, "f64"): "native", (name, arch, "*"): "inline"}, "", [name]),
        ):
            monkeypatch.setattr(_native_table, "ROUTES", routes)
            monkeypatch.setenv("TI_NW_DEVICE", device)
            inserted.clear()
            with pytest.raises(_Traced):
                _kernel(entry, ti.f64, 1, static, "auto", _stop)(*arguments)
            assert inserted == wanted, (name, routes, device)


@test_utils.test(arch=NATIVE_ARCHS)
def test_a_route_runs_the_native_body(monkeypatch):
    """One operation with ``native="auto"`` compiled and run in the form of the table."""
    entry = _native_table.row("inverse3_det")
    arch = _native.arch_name(impl.current_cfg().arch)
    data = {key: value.astype(np.float64) for key, value in nc.regular(entry, 4).items()}
    results = []
    for form in ("inline", "native"):
        monkeypatch.setattr(_native_table, "ROUTES", {(entry["name"], arch, "*"): form})
        x, s, y, c = _arrays(entry, ti.f64, data)
        _kernel(entry, ti.f64, 4, _native_table.variants(entry)[0], "auto")(x, s, y, c)
        assert not c[:, 0].any()
        results.append(y)
    np.testing.assert_allclose(results[1], results[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(results[1][:, :9].reshape(4, 3, 3) @ data["A"], np.tile(np.eye(3), (4, 1, 1)), atol=1e-12)


# ---- what native=True refuses ----

# The public functions of elements, and the steps of those with a body for each step of a point.
ELEMENT_ROWS = [entry["name"] for entry in _native_table.GENERATED
                if entry["function"].startswith(("taichi.nw.elements:", "taichi.nw._elem_cfl:", "taichi.nw._elem_fbar:"))]


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("names", _parts(ELEMENT_ROWS))
def test_native_element_operations_refuse_what_has_no_body(names):
    """A derivative of the kernel, operands of two types or of no float type, and a storage without a body."""
    for name in names:
        _check_refusals(name)


def _check_refusals(name):
    entry = _native_table.row(name)
    formula = _formula(entry)
    static = _native_table.variants(entry)[0]

    def field(signature, dtype, needs_grad=False):
        shape = _native_table.shape(signature)
        if len(shape) == 2:
            return ti.Matrix.field(shape[0], shape[1], dtype, shape=1, needs_grad=needs_grad)
        if len(shape) == 1:
            return ti.Vector.field(shape[0], dtype, shape=1, needs_grad=needs_grad)
        return ti.field(dtype, shape=1, needs_grad=needs_grad)

    def kernel(dtypes, needs_grad=False, row=entry):
        operands = [field(signature, dtype, needs_grad) for (_, signature, _), dtype in zip(entry["inputs"], dtypes)]
        results = [field(signature, ti.f64, needs_grad) for _, signature in entry["outputs"]]
        count, produced = len(operands), len(results)

        def call(*values):
            return _native_table.call(row, formula, values, True, static)

        @ti.kernel
        def run():
            for p in range(1):
                out = call(*[operands[i][p] for i in ti.static(range(count))])
                for j in ti.static(range(produced)):
                    results[j][p] = out[j]

        return run

    count = len(entry["inputs"])
    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        kernel([ti.f64] * count, needs_grad=True).grad()
    if not entry["function"].startswith("taichi.nw.elements:"):
        # A step takes operands that its public function has checked.
        return
    for dtypes in ([ti.f32] + [ti.f64] * (count - 1), [ti.i32] * count):
        with pytest.raises(ti.TaichiTypeError, match="ti.nw.elements"):
            kernel(dtypes)()
    if "storage" in dict(entry.get("fixed", ())):
        with pytest.raises(ti.TaichiTypeError, match="storage must be"):
            kernel([ti.f64] * count, row={**entry, "fixed": (("storage", "full"),)})()


# ---- PTX: one rule for every generated body ----

# Compiles for every row and policy one CUDA kernel with one native statement per point and writes
# the PTX of every module to the working directory. The operands are zero: only the code matters.
_PTX_SCRIPT = textwrap.dedent(
    """
    import importlib
    import json
    import sys
    import taichi as ti
    from taichi.nw import _native, _native_table

    names, policies = json.loads(sys.argv[1]), json.loads(sys.argv[3])
    dtype = getattr(ti, sys.argv[2])
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False, print_kernel_asm=True,
            default_fp=dtype)
    n = 256

    def field(signature, kind):
        shape = _native_table.shape(signature)
        if len(shape) == 2:
            return ti.Matrix.field(shape[0], shape[1], kind, shape=n)
        if len(shape) == 1:
            return ti.Vector.field(shape[0], kind, shape=n)
        return ti.field(kind, shape=n)

    def titled(title):
        def rename(function):
            function.__name__ = title
            return function
        return rename

    def compile_row(name):
        entry = _native_table.row(name)
        module, _, function = entry["function"].partition(":")
        formula = getattr(importlib.import_module(module), function)
        static = _native_table.variants(entry)[0]
        operands = [field(signature, ti.i32 if signature == "i" else dtype) for _, signature, _ in entry["inputs"]]
        results = [field(signature, ti.i32 if signature == "i" else dtype) for _, signature in entry["outputs"]]
        count, produced = len(operands), len(results)

        def call(*values):
            return _native_table.call(entry, formula, values, True, static)

        for policy in policies:
            # The name of the kernel is part of the name of its PTX entry.
            @ti.kernel
            @titled(f"nw_{policy}_of_{name}_end")
            def run():
                for p in range(n):
                    out = call(*[operands[i][p] for i in ti.static(range(count))])
                    for j in ti.static(range(produced)):
                        results[j][p] = out[j]

            _native.set_inline_policy(policy)
            run()

    for name in names:
        compile_row(name)
    ti.reset()
    """
)


# The stack array of the sine and cosine of the device library, in bytes, and the loads and
# stores of it per call.
_DEVICE_REDUCTION_BYTES = {"f32": 28, "f64": 40}
_DEVICE_REDUCTION_ACCESSES = 5


def _device_stack_calls(name):
    """The calls of the sine and the cosine in the generated body of ``name``."""
    body = nc.PUBLIC / "taichi/runtime/llvm/runtime_module/nw_generated" / f"{name}.h"
    return len(re.findall(r"\bnw_(?:sin|cos)\(", body.read_text()))


@pytest.mark.parametrize("dtype", ["f64", "f32"])
@pytest.mark.parametrize("names", _parts(ROWS))
def test_cuda_generated_ptx(names, dtype, tmp_path, record_property):
    """Inlined (the default on CUDA, and "inline") a generated body leaves the kernel without
    local memory of its own: no depot and no load or store of the stack. Kept as a call, the
    body has no frame of its own. An f32 body has no f64 register and no f64 instruction.

    One exception, read from the generated body and not from a list of names: the sine and
    the cosine of the device library keep a small stack array for the reduction of a large
    argument (28 bytes in f32, 40 in f64, with 5 loads and stores per call). A body that calls
    them has that array, once or once per call, or calls a function that has it, and nothing
    beyond it, so an array spilled by the body itself still fails here. A body without them has
    no local memory at all."""
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("CUDA not available")
    policies = POLICIES if FULL else ("default", "outline")
    script = tmp_path / "generated_ptx.py"
    script.write_text(_PTX_SCRIPT)
    env = dict(os.environ)
    for variable in ("TI_NW_CUDA_TARGET", "TI_NW_CUDA_LOOP_UNROLL", "TI_NW_CUDA_SLP", "TI_OFFLINE_CACHE_FILE_PATH",
                     "TI_ARCH"):
        env.pop(variable, None)
    result = subprocess.run(
        [sys.executable, str(script), json.dumps(names), dtype, json.dumps(policies)],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=3600, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    modules = [_ptx_definitions(path.read_bytes().rstrip(b"\0").decode())
               for path in sorted(tmp_path.glob("taichi_kernel_nvptx_*.ptx"))]
    failures = []
    for name in names:
        for policy in policies:
            try:
                _check_ptx(modules, name, dtype, policy, record_property)
            except AssertionError as error:
                failures.append(f"{name}, {policy}: {error}")
    assert not failures, f"{len(failures)} bodies failed:\n" + "\n".join(failures)


def _check_ptx(modules, name, dtype, policy, record_property):
    title = f"nw_{policy}_of_{name}_end"
    found = [(definitions, body) for definitions in modules for symbol, body in definitions.items() if title in symbol]
    assert len(found) == 1, f"{len(found)} kernels in {len(modules)} modules"
    definitions, kernel = found[0]
    body_name = f"nw_{name}_{dtype}"
    record = lambda what, value: record_property(f"{name}/{policy}/{what}", value)
    for kind in ("f32", "f64", "b32", "b64", "pred"):
        record(f"kernel_declared_{kind}", sum(int(m) for m in re.findall(rf"\.reg \.{kind}\s+%\w+<(\d+)>", kernel)))
    record("kernel_local_depot_bytes", sum(int(size) for size in re.findall(r"__local_depot\d+\[(\d+)\]", kernel)))
    if policy == "outline":
        assert body_name in definitions, sorted(definitions)
        checked = definitions[body_name]
    else:
        assert body_name not in definitions, sorted(definitions)
        # The body of the loop can stay a function of its own; the kernel then only starts it,
        # with a copy of the launch parameters on its stack.
        loop = re.search(r"call(?:\.uni)?\s+(function_body\w*)\s*,", kernel)
        checked = definitions[loop.group(1)] if loop else kernel
    depot = sum(int(size) for size in re.findall(r"__local_depot\d+\[(\d+)\]", checked))
    accesses = len(re.findall(r"\b(?:ld|st)\.local\b", checked))
    calls = _device_stack_calls(name)
    record("checked_local_depot_bytes", depot)
    record("checked_local_accesses", accesses)
    record("sine_and_cosine_calls", calls)
    if calls == 0:
        assert "__local_depot" not in checked, checked[:4000]
        assert accesses == 0, checked[:4000]
    else:
        unit = _DEVICE_REDUCTION_BYTES[dtype]
        padded = -(-unit // 8) * 8
        allowed = {size for k in range(1, calls + 1) for size in (k * unit, k * padded, (k - 1) * padded + unit)}
        if depot == 0:
            # The reduction, or the sine that uses it, stayed a function of the module with its own array.
            others = "".join(text for symbol, text in definitions.items() if text is not checked)
            assert accesses == 0 and "__local_depot" in others, checked[:4000]
        else:
            assert depot in allowed, (depot, sorted(allowed), checked[:4000])
            assert 0 < accesses <= _DEVICE_REDUCTION_ACCESSES * calls, (accesses, calls, checked[:4000])
    if dtype == "f32":
        assert not re.search(r"\.reg \.f64|\b\w+\.f64\b|%fd\d", checked), checked[:4000]
