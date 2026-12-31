# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Operations with bitcode bodies from a folder (taichi.nw.external).

The tests that compile a body need TI_TEST_CLANGPP, a clang++ whose bitcode the
LLVM of this build can read; on macOS that of the system may do. The checks of
the manifest need no compiler.
"""

import copy
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

import taichi as ti
from taichi.nw import external
from taichi.nw.external import load_pack
from tests import test_utils
from tests.python import test_nw_cuda_jit_stats as probe
from tests.python.test_external_func import ARCHS, CLANGPP, OPTIMIZATION, needs_clang

HOST = ti._lib.core.arch_name(ti.cpu)
LLVM = external._engine_llvm()
# Bitcode of a newer LLVM is not parsed, so such a pack loads without a compiler.
NEWER = LLVM + 1


def _sha256(content):
    return hashlib.sha256(content).hexdigest()


def _write_pack(folder, manifest, files):
    """Write ``manifest`` and ``files`` to ``folder`` and fill in the SHA-256 of every file."""
    folder.mkdir(exist_ok=True)
    manifest = copy.deepcopy(manifest)
    for entry in [manifest["vectors"], *manifest["targets"].values()]:
        if entry["file"] in files:
            entry["sha256"] = _sha256(files[entry["file"]])
    for name, content in files.items():
        (folder / name).write_bytes(content)
    (folder / "pack.json").write_text(json.dumps(manifest))
    return folder


def _vectors(outputs, cases, absolute=0.0, relative=0.0):
    tolerances = {p["name"]: {"absolute": absolute, "relative": relative} for p in outputs}
    return json.dumps({"schema": 1, "tolerances": tolerances, "cases": cases}).encode()


def _parameter(text):
    """The manifest entry of "name type" or "name type n m"."""
    name, dtype, *shape = text.split()
    entry = {"name": name, "type": dtype}
    if shape:
        entry["shape"] = [int(n) for n in shape]
    return entry


def _zero_case(inputs, outputs):
    def zero(entry):
        value = 0
        for extent in reversed(entry.get("shape", [])):
            value = [value] * extent
        return value

    return {key: {p["name"]: zero(p) for p in part} for key, part in (("inputs", inputs), ("outputs", outputs))}


_TRIPLES = {
    "x64": "x86_64-unknown-linux-gnu",
    "arm64": "aarch64-unknown-linux-gnu",
    "cuda": "nvptx64-nvidia-cuda",
}


def _compile(folder, source, arch, *options):
    folder.mkdir(exist_ok=True)
    (folder / f"{arch}.cpp").write_text(source)
    # Clang writes the path of the source into the bitcode. A relative one makes
    # equal sources in two folders give equal bytes.
    command = [CLANGPP, "-c", "-emit-llvm", *(options or ("-O2",)), f"{arch}.cpp", "-o", f"{arch}.bc"]
    if arch != HOST:
        command += ["-target", _TRIPLES[arch]]
    subprocess.run(command, check=True, cwd=folder)
    return (folder / f"{arch}.bc").read_bytes()


def _present_arch():
    return ti._lib.core.arch_name(ti.lang.impl.current_cfg().arch)


def _build(
    folder,
    source,
    inputs,
    outputs,
    *options,
    name="demo.affine",
    symbol="nwx_f",
    cases=None,
    arch=None,
    version=1,
    capability=(5, 0),
    absolute=0.0,
    relative=0.0,
):
    """Compile ``source`` for ``arch``, one name or several, and write a pack with it."""
    archs = (arch or _present_arch()).split()
    inputs, outputs = ([_parameter(text) for text in part] for part in (inputs, outputs))
    targets = {name: {"file": f"{name}.bc", "llvm": LLVM} for name in archs}
    if "cuda" in targets:
        targets["cuda"]["min_compute_capability"] = list(capability)
    manifest = {
        "schema": 1,
        "operation": name,
        "version": version,
        "symbol": symbol,
        "inputs": inputs,
        "outputs": outputs,
        "autodiff": "unsupported",
        "targets": targets,
        "vectors": {"file": "vectors.json"},
    }
    vectors = _vectors(outputs, cases or [_zero_case(inputs, outputs)], absolute, relative)
    files = {f"{name}.bc": _compile(folder, source, name, *options) for name in archs}
    return _write_pack(folder, manifest, {**files, "vectors.json": vectors})


def _affine(folder, extra="", **options):
    """The pack y = a * x + b, or with ``extra`` such as "+ 1"."""
    source = f'extern "C" void nwx_affine(double *a, double *x, double *b, double *y) {{ *y = *a * *x + *b {extra}; }}'
    return _build(folder, source, ["a f64", "x f64", "b f64"], ["y f64"], symbol="nwx_affine", **options)


@pytest.fixture(autouse=True)
def _release_packs():
    """Kernels keep the packs that they call, so every test releases what it loaded."""
    yield
    for pack in list(external._loaded):
        pack.unload()


# Manifests. No compiler is needed.


def _manifest():
    return {
        "schema": 1,
        "operation": "demo.affine",
        "version": 1,
        "symbol": "nwx_demo_affine_v1_f64",
        "inputs": [{"name": "a", "type": "f64"}, {"name": "m", "type": "f64", "shape": [2, 3]}],
        "outputs": [{"name": "y", "type": "f32", "shape": [2]}, {"name": "code", "type": "i32"}],
        "autodiff": "unsupported",
        "targets": {
            "cuda": {"file": "cuda.bc", "llvm": NEWER, "min_compute_capability": [8, 0]},
            "x64": {"file": "x64.bc", "llvm": NEWER},
            "arm64": {"file": "arm64.bc", "llvm": NEWER},
        },
        "vectors": {"file": "vectors.json"},
    }


def _case():
    return {"inputs": {"a": 1.0, "m": [[1, 2, 3], [4, 5, 6]]}, "outputs": {"y": [0.5, math.nan], "code": -1}}


def _files(cases=None):
    return {
        "cuda.bc": b"for cuda",
        "x64.bc": b"for x64",
        "arm64.bc": b"for arm64",
        "vectors.json": _vectors(_manifest()["outputs"], [_case()] if cases is None else cases),
    }


def _error(folder, kind=ti.TaichiSyntaxError):
    with pytest.raises(kind) as error:
        load_pack(folder)
    message = str(error.value)
    assert str(folder) in message
    return message


def _run_source(tmp_path, source, **names):
    """The function ``run`` of ``source``. Taichi reads the source of a kernel from its file."""
    path = tmp_path / f"kernel_{len(list(tmp_path.glob('kernel_*.py')))}.py"
    path.write_text(source)
    scope = {"ti": ti, "np": np, "__name__": path.stem, **names}
    exec(compile(source, str(path), "exec"), scope)
    return scope["run"]


def test_a_valid_manifest(tmp_path):
    folder = _write_pack(tmp_path / "pack", _manifest(), _files())
    pack = load_pack(folder)
    assert (pack.name, pack.version, pack.symbol) == ("demo.affine", 1, "nwx_demo_affine_v1_f64")
    assert [(p.name, p.type, p.shape) for p in pack.inputs] == [("a", "f64", ()), ("m", "f64", (2, 3))]
    assert [(p.name, p.type, p.shape) for p in pack.outputs] == [("y", "f32", (2,)), ("code", "i32", ())]


def _set(*path, to):
    def change(manifest):
        for key in path[:-1]:
            manifest = manifest[key]
        manifest[path[-1]] = to

    return change


def _remove(*path):
    def change(manifest):
        for key in path[:-1]:
            manifest = manifest[key]
        del manifest[path[-1]]

    return change


@pytest.mark.parametrize(
    "change, words",
    [
        (_set("schema", to=2), "schema"),
        (_set("schema", to=True), "schema"),
        (_remove("schema"), "schema"),
        (_set("licence", to="MIT"), "unknown key 'licence'"),
        (_remove("version"), "lacks the key 'version'"),
        (_set("version", to=0), "version"),
        (_set("version", to="1"), "version"),
        (_set("operation", to="demo affine"), "operation"),
        (_set("symbol", to="demo_affine"), "nwx_"),
        (_set("symbol", to="nwx_a-b"), "nwx_"),
        (_set("autodiff", to="supported"), "autodiff"),
        (_set("inputs", to={}), "inputs must be a list"),
        (_set("outputs", to=[]), "outputs"),
        (_set("inputs", 0, "type", to="f16"), "f16"),
        (_set("inputs", 0, "type", to="double"), "double"),
        (_set("inputs", 0, "unit", to="m"), "unknown key 'unit'"),
        (_set("inputs", 0, "name", to="1a"), "identifier"),
        (_set("inputs", 0, "name", to="m"), "name m is used"),
        (_set("inputs", 0, "name", to="y"), "name y is used"),
        (_set("inputs", 0, "shape", to=[]), "shape"),
        (_set("inputs", 0, "shape", to=[0]), "shape"),
        (_set("inputs", 0, "shape", to=[2, True]), "shape"),
        (_set("inputs", 0, "shape", to=[2, 2, 2]), "shape"),
        (_set("inputs", 0, "shape", to=3), "shape"),
        (_set("targets", to={}), "targets"),
        (_set("targets", "metal", to={}), "unknown key 'metal'"),
        (_set("targets", "x64", "min_compute_capability", to=[8, 0]), "unknown key 'min_compute_capability'"),
        (_set("targets", "arm64", "min_compute_capability", to=[8, 0]), "unknown key 'min_compute_capability'"),
        (_remove("targets", "cuda", "min_compute_capability"), "min_compute_capability"),
        (_set("targets", "cuda", "min_compute_capability", to=80), "min_compute_capability"),
        (_set("targets", "cuda", "min_compute_capability", to=[8, 10]), "min_compute_capability"),
        (_set("targets", "x64", "llvm", to="22"), "llvm"),
        (_remove("vectors"), "vectors"),
    ],
)
def test_wrong_manifests(tmp_path, change, words):
    folder = _write_pack(tmp_path / "pack", _manifest(), _files())
    manifest = json.loads((folder / "pack.json").read_text())
    change(manifest)
    (folder / "pack.json").write_text(json.dumps(manifest))
    message = _error(folder)
    assert words in message
    assert ("operation demo.affine: " in message) == (manifest["operation"] == "demo.affine")


@pytest.mark.parametrize(
    "text, words",
    [
        ("", "not valid JSON"),
        ("[]", "schema"),
        ("{", "not valid JSON"),
        ('{"schema": 1, "schema": 1}', "'schema' is repeated"),
        ("\udcff", "not valid JSON"),
    ],
)
def test_unreadable_manifests(tmp_path, text, words):
    (tmp_path / "pack.json").write_bytes(text.encode("utf-8", "surrogateescape"))
    assert words in _error(tmp_path)


def test_missing_folder_and_manifest(tmp_path):
    assert "folder does not exist" in _error(tmp_path / "missing")
    assert "'pack.json'" in _error(tmp_path)


@pytest.mark.parametrize("place", ["target", "vectors"])
@pytest.mark.parametrize("path", ["../outside", "sub/../../outside", "/outside", "..\\outside", 3])
def test_paths_that_leave_the_folder(tmp_path, place, path):
    (tmp_path / "outside").write_bytes(b"outside")
    folder = _write_pack(tmp_path / "pack", _manifest(), _files())
    manifest = json.loads((folder / "pack.json").read_text())
    if path == "/outside":
        path = str(tmp_path / "outside")
    (manifest["targets"]["x64"] if place == "target" else manifest["vectors"])["file"] = path
    (folder / "pack.json").write_text(json.dumps(manifest))
    message = _error(folder)
    assert "path" in message and "must be" in message


def test_changed_and_missing_files(tmp_path):
    folder = _write_pack(tmp_path / "pack", _manifest(), _files())
    (folder / "x64.bc").write_bytes(b"changed")
    message = _error(folder)
    assert "target x64" in message and _sha256(b"for x64") in message and _sha256(b"changed") in message
    (folder / "x64.bc").unlink()
    assert "'x64.bc'" in _error(folder)
    folder = _write_pack(tmp_path / "pack", _manifest(), _files())
    (folder / "vectors.json").write_bytes(b"{}")
    assert "SHA-256" in _error(folder)


def _with(part, name, value):
    case = _case()
    case[part][name] = value
    return [case]


@pytest.mark.parametrize(
    "cases, words",
    [
        ([], "at least one"),
        ([{"inputs": {}}], "lacks the key 'outputs'"),
        (_with("inputs", "z", 1), "unknown key 'z'"),
        (_with("inputs", "a", [1.0]), "a of case 0 must be a f64"),
        (_with("inputs", "a", True), "a of case 0 must be a f64"),
        (_with("inputs", "m", [[1, 2], [3, 4]]), "2x3 matrix of f64"),
        (_with("outputs", "code", 1.0), "code of case 0 must be a i32"),
        (_with("outputs", "code", 2**31), "code of case 0 must be a i32"),
        (_with("outputs", "y", [1e300, 0]), "2 vector of f32"),
    ],
)
def test_wrong_vectors(tmp_path, cases, words):
    assert words in _error(_write_pack(tmp_path / "pack", _manifest(), _files(cases)))


def test_wrong_tolerances(tmp_path):
    files = _files()
    for value in (-1.0, math.inf, math.nan, "0", True, 10**400):
        vectors = json.loads(files["vectors.json"])
        vectors["tolerances"]["y"]["relative"] = value
        files["vectors.json"] = json.dumps(vectors).encode()
        assert "relative tolerance of y" in _error(_write_pack(tmp_path / "pack", _manifest(), files))


@pytest.mark.skipif(LLVM == 0, reason="This build has no LLVM.")
def test_a_file_that_is_no_bitcode(tmp_path):
    manifest = _manifest()
    manifest["targets"]["x64"]["llvm"] = LLVM
    message = _error(_write_pack(tmp_path / "pack", manifest, _files()))
    assert "demo.affine" in message and "target x64" in message and "not valid LLVM bitcode" in message


@test_utils.test(arch=ARCHS)
def test_target_of_a_newer_llvm(tmp_path):
    pack = load_pack(_write_pack(tmp_path / "pack", _manifest(), _files()))
    arch = _present_arch()
    for use in (pack.prepare, pack.check):
        with pytest.raises(ti.TaichiSyntaxError, match=f"demo.affine: target {arch} is bitcode of LLVM {NEWER}"):
            use()


@test_utils.test(arch=ARCHS)
def test_missing_target(tmp_path):
    manifest = _manifest()
    del manifest["targets"][_present_arch()]
    pack = load_pack(_write_pack(tmp_path / "pack", manifest, _files()))
    words = f"demo.affine: it has no target for the present arch {_present_arch()}"
    with pytest.raises(ti.TaichiSyntaxError, match=words):
        pack.prepare()


def test_use_without_a_program(tmp_path):
    ti.reset()
    pack = load_pack(_write_pack(tmp_path / "pack", _manifest(), _files()))
    with pytest.raises(ti.TaichiRuntimeError, match=r"demo.affine: call ti.init\(\) first"):
        pack.prepare()
    with pytest.raises(ti.TaichiSyntaxError, match="outside a kernel"):
        pack.operation(1.0, 2.0)


# Rules for bodies.

_F = 'extern "C" void nwx_f(double *x, double *y) { *y = *x; }\n'

_WRONG_BODIES = {
    "other_name": (
        None,
        'extern "C" void nwx_g(double *x, double *y) { *y = *x; }',
        "does not define the function nwx_f",
    ),
    # Some versions of Clang leave the function out, so the reason varies.
    "static": (
        None,
        'extern "C" { __attribute__((used)) static void nwx_f(double *x, double *y) { *y = *x; } }',
        "the function nwx_f",
    ),
    "weak": (
        None,
        'extern "C" __attribute__((weak)) void nwx_f(double *x, double *y) { *y = *x; }',
        "inline or weak",
    ),
    "count": (None, 'extern "C" void nwx_f(double *x) { *x = 0; }', "expects 1 arguments, 2 given"),
    "by_value": (None, 'extern "C" void nwx_f(double x, double *y) { *y = x; }', "by value"),
    "variadic": (
        "cpu",
        'extern "C" void nwx_f(double *x, double *y, ...) { *y = *x; }',
        "a variable number of arguments in: nwx_f",
    ),
    "variadic_helper": (
        "cpu",
        "static __attribute__((noinline)) double first(int n, ...) {\n"
        "    __builtin_va_list list; __builtin_va_start(list, n);\n"
        "    double v = __builtin_va_arg(list, double); __builtin_va_end(list); return v; }\n"
        'extern "C" void nwx_f(double *x, double *y) { *y = first(1, *x); }',
        "a variable number of arguments in: ",
    ),
    "width": (
        None,
        'extern "C" void nwx_f(double *x, float *y) { *y = (float)*x; }',
        "f32 there, f64 given",
    ),
    "helper": (None, _F + 'extern "C" void helper() {}', "external symbol helper"),
    "constant": (None, _F + "extern const int table[2] = {1, 2};", "external symbol table"),
    "mutable": (
        None,
        'static int calls; extern "C" void nwx_f(double *x, double *y) { calls++; *y = *x + calls; }',
        "global variables",
    ),
    "thread_local": (
        "cpu",
        'static thread_local int calls; extern "C" void nwx_f(double *x, double *y) { calls++; *y = *x + calls; }',
        "global variables",
    ),
    "constructor": (
        None,
        "volatile double seed = 2.0; double factor = seed * 2.0;\n"
        'extern "C" void nwx_f(double *x, double *y) { *y = *x * factor; }',
        "program start",
    ),
    "assembly": (
        None,
        'extern "C" void nwx_f(double *x, double *y) { asm volatile(""); *y = *x; }',
        "inline assembly in: nwx_f",
    ),
    "file_assembly": ("cpu", 'asm(".globl other");\n' + _F, "inline assembly in: the file scope"),
    "indirect": (
        None,
        "static double same(double v) { return v; }\n"
        'extern "C" void nwx_f(double *x, double *y) { double (*volatile g)(double) = same; *y = g(*x); }',
        "through a pointer in: nwx_f",
    ),
    "undefined": (
        None,
        'extern "C" double other(double); extern "C" void nwx_f(double *x, double *y) { *y = other(*x); }',
        "it uses other without",
    ),
    "allocation": (
        "cpu",
        'extern "C" void *malloc(decltype(sizeof 0));\n'
        'extern "C" void nwx_f(double *x, double *y) { *(double *volatile *)y = (double *)malloc(8); *y = *x; }',
        "it uses malloc without",
    ),
    "libm_on_cuda": (
        "cuda",
        'extern "C" double cbrt(double); extern "C" void nwx_f(double *x, double *y) { *y = cbrt(*x); }',
        "cbrt",
    ),
    "exp_on_cuda": (
        "cuda",
        'extern "C" void nwx_f(double *x, double *y) { *y = __builtin_elementwise_exp(*x); }',
        "llvm.exp.f64, for which LLVM has no code on CUDA",
    ),
    "fence": (
        None,
        'extern "C" void nwx_f(double *x, double *y) { __atomic_thread_fence(__ATOMIC_SEQ_CST); *y = *x; }',
        "a fence or an atomic operation in: nwx_f",
    ),
    "atomic": (
        None,
        'extern "C" void nwx_f(double *x, double *y) { __atomic_store_n((long long *)y, 1, __ATOMIC_RELAXED); }',
        "a fence or an atomic operation in: nwx_f",
    ),
    "membar": (
        "cuda",
        'extern "C" void nwx_f(double *x, double *y) { __nvvm_membar_gl(); *y = *x; }',
        "llvm.nvvm.membar.gl, a fence",
    ),
    "mfence": (
        "x64",
        'extern "C" void nwx_f(double *x, double *y) { __builtin_ia32_mfence(); *y = *x; }',
        "llvm.x86.sse2.mfence, a fence",
    ),
    "rounding": (
        "x64",
        'extern "C" void nwx_f(double *x, double *y) { __builtin_ia32_ldmxcsr(0x3f80); *y = *x; }',
        "llvm.x86.sse.ldmxcsr, which acts on the floating-point environment",
    ),
    "clock": (
        "x64",
        'extern "C" void nwx_f(double *x, double *y) { *y = *x + __builtin_ia32_rdtsc(); }',
        "llvm.x86.rdtsc, whose value",
    ),
    "transaction": (
        "x64",
        'extern "C" __attribute__((target("rtm"))) void nwx_f(double *x, double *y) '
        "{ if (__builtin_ia32_xbegin() == -1) __builtin_ia32_xend(); *y = *x; }",
        ", a fence, an atomic operation or a synchronisation",
    ),
    "dmb": (
        "arm64",
        'extern "C" void nwx_f(double *x, double *y) { __builtin_arm_dmb(11); *y = *x; }',
        "llvm.aarch64.dmb, a fence",
    ),
    "rounding_on_arm64": (
        "arm64",
        'extern "C" void nwx_f(double *x, double *y) { __builtin_arm_wsr64("fpcr", 0); *y = *x; }',
        "which accesses a system register, such as the floating-point control register",
    ),
    "clock_on_arm64": (
        "arm64",
        'extern "C" void nwx_f(double *x, double *y) { *y = *x + __builtin_arm_rsr64("cntvct_el0"); }',
        "which accesses a system register",
    ),
}


_ACCEPTED = """
llvm.fma.f64 llvm.memcpy.p0.p0.i64 llvm.vector.reduce.fadd.v4f64 llvm.experimental.vector.match.v16i8.v16i8
llvm.lifetime.start.p0 llvm.nvvm.d2i.lo llvm.nvvm.fma.rn.d llvm.x86.avx512.mask.cmp.pd.512
llvm.aarch64.neon.fmax.v2f64 llvm.aarch64.neon.ld1x2.v2f64.p0 llvm.aarch64.sve.fmla.nxv2f64
llvm.x86.avx512.permvar.df.512 llvm.x86.sse41.ptestz
"""
_REFUSED = """
llvm.set.rounding llvm.set.fpenv.i256 llvm.set.fpmode.i32 llvm.reset.fpenv llvm.reset.fpmode llvm.x86.sse.ldmxcsr
llvm.x86.sse.stmxcsr llvm.x86.rdrand.32 llvm.x86.rdseed.64 llvm.x86.rdtsc llvm.x86.rdtscp llvm.readcyclecounter
llvm.x86.sse.sfence llvm.x86.sse2.lfence llvm.x86.atomic.add.cc.i32 llvm.x86.aadd32 llvm.x86.cmpccxadd64
llvm.memcpy.element.unordered.atomic.p0.p0.i64 llvm.nvvm.atomic.add.gen.i.cta.i32.p0 llvm.nvvm.fence.sc.cluster
llvm.nvvm.barrier.cta.sync.aligned.all llvm.nvvm.barrier0 llvm.nvvm.bar.warp.sync llvm.nvvm.vote.all
llvm.nvvm.match.any.sync.i32 llvm.nvvm.shfl.sync.i32 llvm.coro.alloc llvm.call.preallocated.setup
llvm.aarch64.dmb llvm.aarch64.dsb llvm.aarch64.isb llvm.aarch64.clrex llvm.aarch64.ldxr.p0 llvm.aarch64.ldaxr.p0
llvm.aarch64.ldxp llvm.aarch64.ldaxp llvm.aarch64.stxr.p0 llvm.aarch64.stlxr.p0 llvm.aarch64.stxp llvm.aarch64.stlxp
llvm.aarch64.get.fpcr llvm.aarch64.set.fpcr llvm.aarch64.get.fpsr llvm.aarch64.set.fpsr llvm.aarch64.rndr
llvm.aarch64.rndrrs llvm.x86.xbegin llvm.x86.xend llvm.x86.xabort llvm.x86.xtest llvm.x86.sse3.monitor
llvm.x86.sse3.mwait llvm.x86.monitorx llvm.x86.mwaitx llvm.x86.umonitor llvm.x86.umwait llvm.x86.tpause
llvm.aarch64.tstart llvm.aarch64.tcommit llvm.aarch64.tcancel llvm.aarch64.ttest
"""
_REGISTER_ACCESS = """
llvm.read_register.i64 llvm.write_register.i64 llvm.read_volatile_register.i64 llvm.write_volatile_register.i64
"""
_WITHOUT_CODE_ON_CUDA = """
exp.f64 exp2.f32 exp10.f64 log.f64 log2.f64 log10.f32 pow.f64 powi.f64.i32 sin.f64 cos.f64 tan.f64 asin.f64 acos.f64
atan.f64 atan2.f64 sinh.f64 cosh.f64 tanh.f64 sincos.f64 sincospi.f64 modf.f64 ldexp.f64.i32 frexp.f64.i32
lround.i64.f64 llround.i64.f64 lrint.i64.f64 llrint.i64.f64 experimental.constrained.fadd.f64
"""


def test_the_lists_of_intrinsics():
    def refused(name):
        return any(pattern.match(name) for pattern, _ in external._REFUSED_INTRINSICS)

    for name in _ACCEPTED.split():
        assert not refused(name) and not external._NOT_ON_CUDA.match(name), name
    for name in _REFUSED.split():
        assert refused(name), name
    for name in _REGISTER_ACCESS.split():
        assert not refused(name) and external._REGISTER_ACCESS.match(name), name
    for name in _WITHOUT_CODE_ON_CUDA.split():
        assert not refused("llvm." + name) and external._NOT_ON_CUDA.match("llvm." + name), name


@pytest.mark.skipif(sys.platform == "win32", reason="Python finds the symbols of the process in another way there.")
def test_the_process_has_all_functions_of_the_libm_list():
    # The same search as that of the engine: dlsym on the handle of the process.
    process = ctypes.CDLL(None)
    assert [name for name in sorted(external._LIBM) if not hasattr(process, name)] == []


@needs_clang
@pytest.mark.parametrize("name", _WRONG_BODIES)
@test_utils.test(arch=ARCHS)
def test_wrong_bodies(tmp_path, name):
    arch, source, words = _WRONG_BODIES[name]
    if arch not in (None, _present_arch()) and not (arch == "cpu" and _present_arch() == HOST):
        pytest.skip(f"A case for {arch}")
    folder = _build(tmp_path / "pack", source, ["x f64"], ["y f64"], "-O0")
    message = _error(folder)
    assert words in message and "demo.affine" in message and f"target {_present_arch()}" in message
    # A pack that was refused blocks nothing.
    load_pack(_build(tmp_path / "pack", _F, ["x f64"], ["y f64"])).prepare()


_MACROS = {"x64": "__x86_64__", "arm64": "__aarch64__", "cuda": "__NVPTX__"}


@needs_clang
@pytest.mark.parametrize("bad_is_present", [False, True])
@test_utils.test(arch=ARCHS)
def test_a_wrong_body_for_one_target(tmp_path, bad_is_present):
    present = _present_arch()
    other = "arm64" if present == "x64" else "x64"
    good, bad = (other, present) if bad_is_present else (present, other)
    source = f"""
    #ifdef {_MACROS[bad]}
    static int calls;
    #else
    static const int calls = 0;
    #endif
    extern "C" void nwx_f(double *x, double *y) {{
    #ifdef {_MACROS[bad]}
        calls++;
    #endif
        *y = *x + calls;
    }}
    """
    cases = [{"inputs": {"x": 3.0}, "outputs": {"y": 3.0}}]
    folder = _build(tmp_path / "pack", source, ["x f64"], ["y f64"], "-O0", arch=f"{bad} {good}", cases=cases)
    pack = load_pack(folder)
    if not bad_is_present:
        assert pack.check().passed
        return
    operation = pack.operation

    @ti.kernel
    def run() -> ti.f64:
        return operation(3.0)

    for use in (pack.prepare, pack.check, run):
        with pytest.raises(ti.TaichiSyntaxError) as error:
            use()
        for words in (str(folder), "demo.affine", f"target {bad} ({bad}.bc)", "global variables"):
            assert words in str(error.value)


@needs_clang
@test_utils.test(arch=ARCHS)
def test_wrong_bodies_for_all_targets(tmp_path):
    source = 'extern "C" void nwx_g(double *x, double *y) { *y = *x; }'
    folder = _build(tmp_path / "pack", source, ["x f64"], ["y f64"], arch="x64 arm64")
    assert "target x64 (x64.bc)" in _error(folder)


@needs_clang
@test_utils.test(arch=ARCHS)
def test_bitcode_for_another_arch(tmp_path):
    arch = _present_arch()
    folder = _affine(tmp_path / "pack", arch={"x64": "cuda", "arm64": "x64", "cuda": HOST}[arch])
    manifest = json.loads((folder / "pack.json").read_text())
    (target,) = manifest["targets"].values()
    target.pop("min_compute_capability", None)
    if arch == "cuda":
        target["min_compute_capability"] = [5, 0]
    manifest["targets"] = {arch: target}
    (folder / "pack.json").write_text(json.dumps(manifest))
    assert "compiled for the target" in _error(folder)


# Clang for macOS turns a loop that stores one number into such a call.
@needs_clang
@test_utils.test(arch=ti.arm64)
def test_functions_of_macos_are_refused(tmp_path):
    source = """
    extern "C" void memset_pattern16(void *, const void *, decltype(sizeof 0));
    extern "C" void nwx_f(double *x, double *y) { double p[2] = {*x, *x}; memset_pattern16(y, p, 8); }
    """
    folder = _build(tmp_path / "pack", source, ["x f64"], ["y f64"])
    assert "it uses memset_pattern16 without defining it" in _error(folder)


@needs_clang
@test_utils.test(arch=ti.arm64)
def test_a_pack_body_for_the_other_system(tmp_path):
    source = """
    extern "C" double exp(double);
    extern "C" void nwx_f(double *x, double *y) { *y = exp(*x); }
    """
    cases = [{"inputs": {"x": 1.0}, "outputs": {"y": math.e}}]
    for target in ("aarch64-unknown-linux-gnu", "arm64-apple-macosx14.0.0"):
        folder = _build(
            tmp_path / target, source, ["x f64"], ["y f64"], "-O2", "-target", target, cases=cases, relative=1e-15
        )
        pack = load_pack(folder)
        assert pack.check().passed
        pack.unload()


@needs_clang
@test_utils.test(arch=ti.cuda)
def test_device_below_the_least_capability(tmp_path):
    pack = load_pack(_affine(tmp_path / "pack", capability=(99, 0)))
    with pytest.raises(ti.TaichiSyntaxError, match=r"demo.affine: target cuda needs compute capability 99\.0"):
        pack.prepare()
    present = ti._lib.core.query_int64("cuda_emitted_compute_capability")
    pack.unload()
    load_pack(_affine(tmp_path / "pack", capability=divmod(present, 10))).prepare()


# Calls.


@needs_clang
@OPTIMIZATION
@test_utils.test(arch=ARCHS)
def test_inline_and_pack_agree(tmp_path, optimization):
    source = 'extern "C" void nwx_affine(double *a, double *x, double *b, double *y) { *y = *a * *x + *b; }'
    folder = _build(
        tmp_path / "pack", source, ["a f64", "x f64", "b f64"], ["y f64"], optimization, symbol="nwx_affine"
    )
    affine = load_pack(folder).operation
    n = 1000
    a, x, b, inline, packed, in_func = (ti.field(ti.f64, shape=n) for _ in range(6))
    values = [np.random.default_rng(seed).uniform(-10, 10, n) for seed in range(3)]
    for field, numbers in zip((a, x, b), values):
        field.from_numpy(numbers)

    @ti.func
    def twice(a_, x_, b_):
        return 2 * affine(a_, x_, b_)

    @ti.kernel
    def run():
        for i in a:
            inline[i] = a[i] * x[i] + b[i]
            packed[i] = affine(a[i], x[i], b[i])
            in_func[i] = twice(a[i], x[i] + 1, b[i])

    run()
    bound = 4 * np.finfo(np.float64).eps * (np.abs(values[0]) * (np.abs(values[1]) + 1) + np.abs(values[2]))
    assert (np.abs(packed.to_numpy() - inline.to_numpy()) <= bound).all()
    assert (np.abs(in_func.to_numpy() / 2 - (values[0] * (values[1] + 1) + values[2])) <= bound).all()


@needs_clang
@test_utils.test(arch=ARCHS)
def test_loaded_before_init(tmp_path):
    folder = _affine(tmp_path / "pack")
    arch = ti.lang.impl.current_cfg().arch
    ti.reset()
    affine = load_pack(folder).operation
    # The files are not read again.
    shutil.rmtree(folder)
    for _ in range(2):
        ti.init(arch=arch, enable_fallback=False)

        @ti.kernel
        def run(x: ti.f64) -> ti.f64:
            return affine(2.0, x, 1.0)

        assert run(3.0) == 7.0


_MATRIX = """
extern "C" void nwx_f(double *m, double *v, int *n, double *t, double *w, long long *total) {
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j) {
      t[j * 2 + i] = m[i * 3 + j];
      w[i] += m[i * 3 + j] * v[j];
      *total += n[i * 3 + j];
    }
  // The inputs belong to the body.
  for (int i = 0; i < 6; ++i) m[i] = -1.0 - i, n[i] = -1 - i;
  for (int i = 0; i < 3; ++i) v[i] = -1.0 - i;
}
"""


@needs_clang
@OPTIMIZATION
@pytest.mark.parametrize("scalarize", [True, False])
@test_utils.test(arch=ARCHS)
def test_matrices_and_unchanged_inputs(tmp_path, optimization, scalarize):
    ti.init(arch=ti.lang.impl.current_cfg().arch, enable_fallback=False, real_matrix_scalarize=scalarize)
    inputs, outputs = ["m f64 2 3", "v f64 3", "n i32 2 3"], ["t f64 3 2", "w f64 2", "total i64"]
    operation = load_pack(_build(tmp_path / "pack", _MATRIX, inputs, outputs, optimization)).operation
    count = 5
    m = ti.Matrix.field(2, 3, ti.f64, shape=count)
    v = ti.Vector.field(3, ti.f64, shape=count)
    n = ti.Matrix.field(2, 3, ti.i32, shape=count)
    t = ti.Matrix.field(3, 2, ti.f64, shape=count)
    w = ti.Vector.field(2, ti.f64, shape=count)
    total = ti.field(ti.i64, shape=count)
    same = ti.field(ti.i32, shape=count)
    rng = np.random.default_rng(1)
    values = rng.integers(-9, 9, (count, 2, 3)), rng.integers(-9, 9, (count, 3)), rng.integers(-9, 9, (count, 2, 3))
    m.from_numpy(values[0].astype(np.float64))
    v.from_numpy(values[1].astype(np.float64))
    n.from_numpy(values[2].astype(np.int32))

    @ti.kernel
    def run():
        for k in range(count):
            m_, v_, n_ = m[k], v[k], n[k]
            # Two calls: the outputs of each start from zero.
            for _ in range(2):
                t[k], w[k], total[k] = operation(m_, v_, n_)
            same[k] = int(all(m_ == m[k]) and all(v_ == v[k]) and all(n_ == n[k]))

    run()
    assert (t.to_numpy() == values[0].transpose(0, 2, 1)).all()
    assert (w.to_numpy() == np.einsum("kij,kj->ki", values[0], values[1])).all()
    assert (total.to_numpy() == values[2].sum((1, 2))).all()
    assert (same.to_numpy() == 1).all()


@needs_clang
@test_utils.test(arch=ARCHS)
def test_scalar_inputs_are_unchanged(tmp_path):
    source = 'extern "C" void nwx_f(double *x, double *y) { *y += *x; *x = -1.0; }'
    operation = load_pack(_build(tmp_path / "pack", source, ["x f64"], ["y f64"])).operation

    @ti.kernel
    def run() -> ti.types.vector(2, ti.f64):
        x = ti.cast(3.0, ti.f64)
        total = ti.cast(0.0, ti.f64)
        for _ in range(4):
            total += operation(x)
        return ti.Vector([x, total], ti.f64)

    assert run().to_list() == [3.0, 12.0]


@needs_clang
@test_utils.test(arch=ARCHS)
def test_two_packs_and_a_native_operation(tmp_path):
    scale = """
    extern "C" void nwx_scale(double *m, double *s, double *r) { for (int i = 0; i < 9; ++i) r[i] = m[i] * *s; }
    """
    affine = load_pack(_affine(tmp_path / "affine")).operation
    folder = _build(
        tmp_path / "scale", scale, ["m f64 3 3", "s f64"], ["r f64 3 3"], name="demo.scale", symbol="nwx_scale"
    )
    scaled = load_pack(folder).operation
    out = ti.field(ti.f64, shape=4)

    @ti.kernel
    def run():
        for i in out:
            m = ti.Matrix.identity(ti.f64, 3) * (i + 1)
            r = scaled(m, affine(2.0, ti.cast(i, ti.f64), 1.0))
            inverse, det, status = ti.nw.tensors.inverse3_det(r)
            out[i] = det + status

    run()
    assert out.to_numpy() == pytest.approx([((i + 1) * (2 * i + 1)) ** 3 for i in range(4)], rel=1e-14)


_TYPES = {
    "f32": "float",
    "f64": "double",
    "i32": "int",
    "i64": "long long",
    "u32": "unsigned",
    "u64": "unsigned long long",
}


def _copy_pack(folder, dtype, **settings):
    source = f'extern "C" void nwx_f({_TYPES[dtype]} *x, {_TYPES[dtype]} *y) {{ *y = *x; }}'
    return _build(folder, source, [f"x {dtype}"], [f"y {dtype}"], **settings)


# The arguments and whether they are accepted for each of the six types.
_ARGUMENTS = {
    "2": "i32 i64 u32 u64",
    "-2": "i32 i64",
    "2**31": "i64 u32 u64",
    "2**63": "u64",
    "2**64": "",
    "2.0": "f32 f64",
    "1e300": "f64",
    "True": "",
    "np.float32(2)": "f32",
    "np.float64(2)": "f64",
    "np.int64(2)": "i64",
    "captured": "f32 f64",
    "ti.cast(2, ti.f32)": "f32",
    "ti.cast(2, ti.f64)": "f64",
    "ti.cast(2, ti.i32)": "i32",
    "ti.cast(2, ti.i64)": "i64",
    "ti.cast(2, ti.u32)": "u32",
    "ti.cast(2, ti.u64)": "u64",
    "ti.Vector([2.0])": "",
    "[2.0]": "",
}


@needs_clang
@pytest.mark.parametrize("dtype", _TYPES)
@test_utils.test(arch=ARCHS)
def test_nothing_is_converted(tmp_path, dtype):
    operation = load_pack(_copy_pack(tmp_path / "pack", dtype)).operation
    for argument, accepted in _ARGUMENTS.items():
        source = f"@ti.kernel\ndef run() -> ti.{dtype}:\n    return operation({argument})\n"
        run = _run_source(tmp_path, source, operation=operation, captured=2.0)
        if dtype in accepted.split():
            expected = {"-2": -2, "2**31": 2**31, "2**63": 2**63, "1e300": 1e300}.get(argument, 2)
            assert run() == expected, argument
        else:
            with pytest.raises(ti.TaichiTypeError, match=f"operation demo.affine: input x is a {dtype}, .* given"):
                run()


@needs_clang
@test_utils.test(arch=ARCHS)
def test_literals_do_not_go_through_the_default_type(tmp_path):
    operation = load_pack(_copy_pack(tmp_path / "pack", "f64")).operation
    assert ti.lang.impl.get_runtime().default_fp == ti.f32

    @ti.kernel
    def run() -> ti.f64:
        return operation(0.1)

    assert run() == 0.1


@needs_clang
@test_utils.test(arch=ARCHS)
def test_wrong_shapes_and_counts(tmp_path):
    inputs, outputs = ["m f64 2 3", "v f64 3", "n i32 2 3"], ["t f64 3 2", "w f64 2", "total i64"]
    operation = load_pack(_build(tmp_path / "pack", _MATRIX, inputs, outputs)).operation

    @ti.kernel
    def run(case: ti.template()):
        m, v = ti.Matrix.zero(ti.f64, 2, 3), ti.Vector.zero(ti.f64, 3)
        n = ti.Matrix.zero(ti.i32, 2, 3)
        if ti.static(case == 0):
            operation(m, v, n)
        elif ti.static(case == 1):
            operation(m, v)
        elif ti.static(case == 2):
            operation(m.transpose(), v, n)
        elif ti.static(case == 3):
            operation(m, ti.Matrix.zero(ti.f64, 3, 1), n)
        elif ti.static(case == 4):
            operation(m, v, m)
        elif ti.static(case == 5):
            operation(m, 1.0, n)
        else:
            operation(m, v, n, v)

    run(0)
    for case, words in (
        (1, r"3 inputs expected \(m, v, n\), 2 given"),
        (2, "input m is a 2x3 matrix of f64, 3x2 matrix of f64 given"),
        (3, "input v is a 3 vector of f64, 3x1 matrix of f64 given"),
        (4, "input n is a 2x3 matrix of i32, 2x3 matrix of f64 given"),
        (5, "input v is a 3 vector of f64, the Python number 1.0 given"),
        (6, "3 inputs expected .* 4 given"),
    ):
        with pytest.raises(ti.TaichiTypeError, match=words):
            run(case)


@needs_clang
@test_utils.test(arch=ARCHS)
def test_a_helper_that_is_not_inlined(tmp_path):
    source = """
    __attribute__((noinline)) static void add(const double *from, double *to) {
      for (int i = 0; i < 4; ++i) to[i] += from[i];
    }
    extern "C" void nwx_f(double *x, double *y) { add(x, y); add(x, x); add(x, y); }
    """
    operation = load_pack(_build(tmp_path / "pack", source, ["x f64 4"], ["y f64 4"], "-O2")).operation
    out = ti.Vector.field(4, ti.f64, shape=3)
    kept = ti.Vector.field(4, ti.f64, shape=3)

    @ti.kernel
    def run():
        for i in out:
            x = ti.Vector([1, 2, 3, 4], ti.f64) * (i + 1)
            out[i] = operation(x)
            kept[i] = x

    run()
    expected = np.outer([1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0])
    assert (out.to_numpy() == 3 * expected).all()
    assert (kept.to_numpy() == expected).all()


@needs_clang
@test_utils.test(arch=ARCHS)
def test_two_shapes_of_one_body(tmp_path):
    source = 'extern "C" void nwx_f(double *x, double *y) { for (int i = 0; i < 6; ++i) y[i] = x[i]; }'
    found = []
    # The kernels differ in nothing but the shape of the output.
    for shape in ("2 3", "3 2"):
        operation = load_pack(_build(tmp_path / shape, source, ["x f64 6"], [f"y f64 {shape}"])).operation

        @ti.kernel
        def run() -> ti.f64:
            return operation(ti.Vector([0, 1, 2, 3, 4, 5], ti.f64))[1, 0]

        found.append(run())
    assert found == [3.0, 2.0]


@needs_clang
def test_one_pack_on_two_archs(tmp_path):
    for arch in (HOST, "cuda"):
        probe._arch_param(arch)
    cases = [{"inputs": {"a": 2.0, "x": 3.0, "b": 1.0}, "outputs": {"y": 7.0}}]
    pack = load_pack(_affine(tmp_path / "pack", arch=f"{HOST} cuda", cases=cases))
    affine = pack.operation

    @ti.kernel
    def run(x: ti.f64) -> ti.f64:
        return affine(2.0, x, 1.0)

    for arch in (HOST, "cuda", HOST):
        ti.init(arch=getattr(ti, arch), enable_fallback=False)
        assert run(3.0) == 7.0
        report = pack.check()
        assert report.passed and report.arch == arch


@needs_clang
@test_utils.test(arch=ARCHS)
def test_calls_in_control_flow(tmp_path):
    affine = load_pack(_affine(tmp_path / "pack")).operation
    out = ti.field(ti.f64, shape=8)

    @ti.kernel
    def iterate(steps: ti.i32) -> ti.f64:
        x = ti.cast(0.0, ti.f64)
        k = 0
        while k < steps:
            x = affine(2.0, x, 1.0)
            k += 1
        return x

    @ti.kernel
    def branch():
        for i in out:
            x = ti.cast(i, ti.f64)
            y = ti.cast(-1.0, ti.f64)
            if i % 2 == 0:
                y = affine(2.0, x, 1.0)
                if i > 3:
                    y = affine(y, x, 0.0)
            elif i > 4:
                y = affine(3.0, x, y)
            out[i] = y

    assert [iterate(n) for n in (0, 1, 10)] == [0.0, 1.0, 1023.0]
    branch()
    assert out.to_numpy().tolist() == [1.0, -1.0, 5.0, -1.0, 36.0, 14.0, 78.0, 20.0]


# Bodies with functions of libdevice.


@needs_clang
@test_utils.test(arch=ti.cuda)
def test_the_engine_answers_reflect(tmp_path):
    source = """
    extern "C" void nwx_f(int *flush) { *flush = __nvvm_reflect("__CUDA_FTZ"); }
    """
    # The passes of Clang for this target would answer the question themselves.
    options = ("-O2", "-Xclang", "-disable-llvm-passes")
    operation = load_pack(_build(tmp_path / "pack", source, [], ["flush i32"], *options)).operation

    @ti.kernel
    def run() -> ti.i32:
        return operation()

    # The engine flushes denormal f32 numbers in every kernel.
    assert run() == 1


def _llvm_tool(name):
    """The tool ``name`` beside the compiler of the bodies, or None."""
    compiler = CLANGPP and shutil.which(CLANGPP)
    if not compiler:
        return None
    # Either beside the name that is given or beside the file that it links to.
    folders = [os.path.dirname(compiler), os.path.dirname(os.path.realpath(compiler))]
    return shutil.which(name, path=os.pathsep.join(folders))


@needs_clang
@pytest.mark.skipif(
    not (_llvm_tool("llvm-link") and _llvm_tool("opt")), reason="No llvm-link and opt beside TI_TEST_CLANGPP."
)
@pytest.mark.parametrize("dtype", ["f32", "f64"])
@test_utils.test(arch=ti.cuda, fast_math=False)
def test_exp_of_libdevice(tmp_path, dtype):
    kind, function = {"f32": ("float", "__nv_expf"), "f64": ("double", "__nv_exp")}[dtype]
    source = f"""
    extern "C" {kind} {function}({kind});
    extern "C" void nwx_f({kind} *x, {kind} *y) {{ *y = {function}(*x); }}
    """
    folder = _build(tmp_path / "pack", source, [f"x {dtype}"], [f"y {dtype}"])
    assert f"it uses {function} without" in _error(folder)
    library = os.path.join(os.path.dirname(ti.__file__), "_lib", "runtime", "slim_libdevice.10.bc")
    for command in (
        ["llvm-link", "cuda.bc", "--internalize", "--only-needed", library, "-o", "linked.bc"],
        ["opt", "-passes=globaldce", "linked.bc", "-o", "cuda.bc"],
    ):
        subprocess.run([_llvm_tool(command[0]), *command[1:]], check=True, cwd=folder)
    manifest = json.loads((folder / "pack.json").read_text())
    manifest["targets"]["cuda"]["sha256"] = _sha256((folder / "cuda.bc").read_bytes())
    (folder / "pack.json").write_text(json.dumps(manifest))
    operation = load_pack(folder).operation

    x, packed, builtin = (ti.field(getattr(ti, dtype), shape=10000) for _ in range(3))
    limit = 90 if dtype == "f32" else 720
    x.from_numpy(np.linspace(-limit, limit, 10000, dtype=dtype.replace("f", "float")))

    @ti.kernel
    def run():
        for i in x:
            packed[i] = operation(x[i])
            builtin[i] = ti.exp(x[i])

    run()
    # Bit for bit, with infinities and denormal numbers.
    assert packed.to_numpy().tobytes() == builtin.to_numpy().tobytes()
    assert np.isinf(builtin.to_numpy()[-1]) and builtin.to_numpy()[5000] > 1


# exp is written out on CUDA, so that the body needs no library there.
_UPDATE = """
#ifdef __NVPTX__
static double exponential(double x) {
  long long n = (long long)(x * 1.4426950408889634 + (x < 0 ? -0.5 : 0.5));
  double r = (x - n * 6.93147180369123816490e-01) - n * 1.90821492927058770002e-10;
  double p = 1.0;
  for (int i = 14; i > 0; --i) p = 1.0 + p * r / i;
  long long bits = (n + 1023) << 52;
  double scale;
  __builtin_memcpy(&scale, &bits, sizeof scale);
  return p * scale;
}
#else
static double exponential(double x) { return __builtin_exp(x); }
#endif

extern "C" void nwx_update(double *A, double *B, double *T, double *h, double *H, double *a0,
                           double *k, double *z, double *a1, double *q, int *status) {
  *a1 = *a0;
  *status = 1;
  if (!(*T > 0.0) || !(*A >= 0.0) || !(*h >= 0.0) || !(*B >= 0.0) || *B > 700.0 * *T) return;
  *status = 0;
  *k = *A * exponential(-*B / *T);
  *z = *h * *k;
  *a1 = (*a0 + *z) / (1.0 + *z);
  *q = *H * *k * (1.0 - *a0) / (1.0 + *z);
}
"""


def _update(A, B, T, h, H, a0):
    if T <= 0 or A < 0:
        return {"k": 0.0, "z": 0.0, "a1": a0, "q": 0.0, "status": 1}
    k = A * math.exp(-B / T)
    z = h * k
    return {"k": k, "z": z, "a1": (a0 + z) / (1 + z), "q": H * k * (1 - a0) / (1 + z), "status": 0}


_UPDATE_INPUTS = [
    dict(A=1e5, B=8000.0, T=600.0, h=0.1, H=3e5, a0=0.2),
    dict(A=2.0, B=0.0, T=300.0, h=1.0, H=1.0, a0=0.0),
    dict(A=1e8, B=12000.0, T=900.0, h=0.01, H=5e5, a0=0.9),
    dict(A=1e5, B=8000.0, T=0.0, h=0.1, H=3e5, a0=0.2),
    dict(A=-1.0, B=8000.0, T=600.0, h=0.1, H=3e5, a0=0.5),
]


@needs_clang
@OPTIMIZATION
@test_utils.test(arch=ARCHS)
def test_update_with_a_status(tmp_path, optimization):
    folder = _build(
        tmp_path / "pack",
        _UPDATE,
        [f"{name} f64" for name in ("A", "B", "T", "h", "H", "a0")],
        ["k f64", "z f64", "a1 f64", "q f64", "status i32"],
        optimization,
        name="demo.update",
        symbol="nwx_update",
        cases=[{"inputs": case, "outputs": _update(**case)} for case in _UPDATE_INPUTS],
        relative=1e-13,
    )
    pack = load_pack(folder)
    report = pack.check()
    assert report.passed, report
    assert (report.arch, report.cases) == (_present_arch(), len(_UPDATE_INPUTS))
    assert [output.name for output in report.outputs] == ["k", "z", "a1", "q", "status"]

    update = pack.operation

    @ti.kernel
    def run(T: ti.f64) -> ti.types.vector(5, ti.f64):
        k, z, a1, q, status = update(1e5, 8000.0, T, 0.1, 3e5, 0.2)
        return ti.Vector([k, z, a1, q, ti.cast(status, ti.f64)], ti.f64)

    for T in (600.0, 0.0, -5.0):
        found = run(T).to_list()
        assert np.isfinite(found).all()
        assert found == pytest.approx(list(_update(1e5, 8000.0, T, 0.1, 3e5, 0.2).values()), rel=1e-13)


# pack.check.


@needs_clang
@test_utils.test(arch=ARCHS)
def test_check_reports_the_largest_error(tmp_path):
    cases = [
        {"inputs": {"a": 2.0, "x": 3.0, "b": 1.0}, "outputs": {"y": 7.0}},
        {"inputs": {"a": 2, "x": 0, "b": 1}, "outputs": {"y": 1.5}},
    ]
    pack = load_pack(_affine(tmp_path / "loose", cases=cases, absolute=0.25, relative=0.5))
    report = pack.check()
    assert report.passed
    (output,) = report.outputs
    assert (output.name, output.error, output.allowed, output.case) == ("y", 0.5, 1.0, 1)
    pack = load_pack(_affine(tmp_path / "tight", cases=cases, absolute=0.25))
    report = pack.check()
    assert not report.passed
    (output,) = report.outputs
    assert (output.error, output.allowed, output.case, output.passed) == (0.5, 0.25, 1, False)


@needs_clang
@pytest.mark.parametrize(
    "dtype, values",
    [
        ("f32", [0.1, -3.0e38, 1e-30]),
        ("f64", [0.1, -1e300, 1e-300]),
        ("i32", [-(2**31), 2**31 - 1]),
        ("i64", [-(2**63), 2**63 - 1]),
        ("u32", [0, 2**32 - 1]),
        ("u64", [2**53 + 1, 2**64 - 1]),
    ],
)
@test_utils.test(arch=ARCHS)
def test_check_passes_every_type_without_loss(tmp_path, dtype, values):
    cases = [{"inputs": {"x": value}, "outputs": {"y": value}} for value in values]
    assert load_pack(_copy_pack(tmp_path / "right", dtype, cases=cases)).check().passed
    if not dtype.startswith("f"):
        cases[-1]["outputs"]["y"] -= 1
        report = load_pack(_copy_pack(tmp_path / "wrong", dtype, cases=cases)).check()
        assert report.outputs[0].error == 1.0 and not report.passed


@needs_clang
@test_utils.test(arch=ARCHS)
def test_check_of_matrices(tmp_path):
    inputs, outputs = ["m f64 2 3", "v f64 3", "n i32 2 3"], ["t f64 3 2", "w f64 2", "total i64"]
    case = {
        "inputs": {"m": [[1, 2, 3], [4, 5, 6]], "v": [1, 0, -1], "n": [[1, 1, 1], [2, 2, 2]]},
        "outputs": {"t": [[1, 4], [2, 5], [3, 6]], "w": [-2, -2], "total": 9},
    }
    report = load_pack(_build(tmp_path / "pack", _MATRIX, inputs, outputs, cases=[case])).check()
    assert report.passed, report


# Symbols of several packs.


@needs_clang
@test_utils.test(arch=ARCHS)
def test_two_packs_with_one_symbol(tmp_path):
    first = load_pack(_affine(tmp_path / "first"))
    same = load_pack(_affine(tmp_path / "same"))
    second = _affine(tmp_path / "second", "+ 1", name="demo.other")
    message = _error(second)
    assert "nwx_affine" in message and "demo.affine" in message and "demo.other" in message
    assert str(tmp_path / "first") in message or str(tmp_path / "same") in message
    first.unload()
    assert str(tmp_path / "same") in _error(second)
    same.unload()
    corrected = load_pack(second)
    old, new = first.operation, corrected.operation

    @ti.kernel
    def run() -> ti.f64:
        return new(2.0, 3.0, 1.0)

    @ti.kernel
    def run_old() -> ti.f64:
        return old(2.0, 3.0, 1.0)

    @ti.kernel
    def run_both() -> ti.f64:
        return new(2.0, 3.0, 1.0) + old(2.0, 3.0, 1.0)

    assert [run(), run_old()] == [8.0, 7.0]
    with pytest.raises(ti.TaichiSyntaxError, match="both define the symbol nwx_affine"):
        run_both()


@needs_clang
@test_utils.test(arch=ARCHS)
def test_a_released_pack_does_not_block_its_symbol(tmp_path):
    second = _affine(tmp_path / "second", "+ 1")
    pack = load_pack(_affine(tmp_path / "first"))
    # check() makes a kernel, which Taichi keeps.
    pack.check()
    operation = pack.operation
    del pack
    # The operation keeps its pack.
    _error(second)
    # Garbage that is a part of a cycle counts as released.
    cycle = [operation]
    cycle.append(cycle)
    del operation, cycle
    corrected = load_pack(second)
    assert list(external._loaded) == [corrected]


@needs_clang
@test_utils.test(arch=ARCHS)
def test_unload_frees_only_the_symbol(tmp_path):
    first = load_pack(_affine(tmp_path / "first"))
    affine = first.operation

    @ti.kernel
    def run(x: ti.f64, factor: ti.template()) -> ti.f64:
        return affine(2.0, x, 1.0) * factor

    assert run(3.0, 1) == 7.0
    first.unload()
    corrected = load_pack(_affine(tmp_path / "second", "+ 1")).operation

    @ti.kernel
    def run_corrected(x: ti.f64) -> ti.f64:
        return corrected(2.0, x, 1.0)

    # The second one is a new instance of the kernel.
    assert [run_corrected(3.0), run(3.0, 1), run(3.0, 2)] == [8.0, 7.0, 14.0]
    first.prepare()
    assert first.check().cases == 1
    ti.init(arch=ti.lang.impl.current_cfg().arch, enable_fallback=False)
    assert [run_corrected(3.0), run(3.0, 1)] == [8.0, 7.0]


# Contexts that are refused.


@needs_clang
@test_utils.test(arch=ARCHS)
def test_derivatives_are_refused(tmp_path):
    affine = load_pack(_affine(tmp_path / "pack")).operation
    x = ti.field(ti.f64, shape=(), needs_grad=True, needs_dual=True)
    loss = ti.field(ti.f64, shape=(), needs_grad=True, needs_dual=True)
    x[None] = 3.0

    @ti.kernel
    def run():
        loss[None] += affine(2.0, x[None], 1.0)

    run()
    assert loss[None] == 7.0

    def refused():
        return pytest.raises(ti.TaichiSyntaxError, match="demo.affine: it has no derivative")

    with refused():
        run.grad()
    with refused():
        with ti.ad.Tape(loss):
            run()
    with refused():
        with ti.ad.FwdMode(loss=loss, param=x):
            run()
    loss[None] = 0.0
    run()
    assert loss[None] == 7.0


@needs_clang
@test_utils.test(arch=ARCHS)
def test_real_functions_are_refused(tmp_path):
    affine = load_pack(_affine(tmp_path / "pack")).operation

    @ti.real_func
    def outer(x: ti.f64) -> ti.f64:
        return affine(2.0, x, 1.0)

    @ti.kernel
    def run() -> ti.f64:
        return outer(ti.cast(3.0, ti.f64))

    with pytest.raises(ti.TaichiSyntaxError, match="demo.affine: it cannot be called in a ti.real_func"):
        run()


# Caches and processes.

_PROCESS = """
import sys
import taichi as ti
from taichi.nw.external import load_pack

ti.init(arch=getattr(ti, sys.argv[1]), enable_fallback=False,
        offline_cache=True, offline_cache_file_path=sys.argv[2])
affine = load_pack({folder!r}).operation

@ti.kernel
def run(x: ti.f64) -> ti.f64:
    return affine(2.0, x, 1.0)

assert run(3.0) == {expected}, run(3.0)
ti.reset()
"""


@needs_clang
@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda"])
def test_new_processes_and_the_cache(tmp_path, monkeypatch, arch):
    probe._arch_param(arch)
    folder = tmp_path / "pack"

    def run(expected):
        monkeypatch.setattr(probe, "_SCRIPT", _PROCESS.format(folder=str(folder), expected=expected))
        (line,) = probe._run(tmp_path, arch, tmp_path / "cache", "1")
        stats = probe._parse(line)
        return stats["cache_misses"], stats["cache_disk_hits"]

    _affine(folder, arch=arch)
    assert run(7.0) == (1, 0)
    assert run(7.0) == (0, 1)
    # The body decides, not the version.
    _affine(folder, arch=arch, version=2)
    assert run(7.0) == (0, 1)
    _affine(folder, "+ 1", arch=arch, version=2)
    assert run(8.0) == (1, 0)


@needs_clang
@test_utils.test(arch=ARCHS)
def test_kernels_that_differ_in_an_output_type_only(tmp_path):
    # One body for two manifests: it copies eight bytes.
    source = 'extern "C" void nwx_f(double *x, void *y) { __builtin_memcpy(y, x, 8); }'
    runs = []
    for dtype in ("f64", "i64"):
        operation = load_pack(_build(tmp_path / dtype, source, ["x f64"], [f"y {dtype}"])).operation

        @ti.kernel
        def run() -> ti.f64:
            return ti.cast(operation(1.0), ti.f64)

        runs.append(run())
    assert runs == [1.0, float(0x3FF0000000000000)]


@needs_clang
@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda"])
def test_two_processes_at_once(tmp_path, arch):
    probe._arch_param(arch)
    _affine(tmp_path / "pack", arch=arch)
    script = tmp_path / "process.py"
    script.write_text(_PROCESS.format(folder=str(tmp_path / "pack"), expected=7.0))
    env = dict(os.environ)
    for name in ("TI_ARCH", "TI_OFFLINE_CACHE_FILE_PATH"):
        env.pop(name, None)
    command = [sys.executable, str(script), arch, str(tmp_path / "cache")]
    for _ in range(2):
        options = dict(env=env, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        processes = [subprocess.Popen(command, **options) for _ in range(2)]
        outputs = [process.communicate(timeout=300)[0] for process in processes]
        assert [process.returncode for process in processes] == [0, 0], outputs


def test_the_public_name():
    assert ti.nw.external.load_pack is load_pack
    assert ti.nw.external.__all__ == ["load_pack"]
    assert ti.nw.supports("external.load_pack", dtype=ti.f64, arch=ti.cpu)
