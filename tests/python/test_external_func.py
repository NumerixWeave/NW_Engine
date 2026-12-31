# Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.
import ctypes
import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction

import numpy as np
import pytest
from taichi.lang.util import get_clangpp, has_clangpp

import taichi as ti
from tests import test_utils
from tests.python import test_nw_cuda_jit_stats as probe

CPU_ARCHS = [ti.x64, ti.arm64]
ARCHS = [*CPU_ARCHS, ti.cuda]


@functools.lru_cache(maxsize=None)
def _why_not_usable(compiler):
    """Why the LLVM of this build cannot read the bitcode of ``compiler``, or None.

    The version that Apple's Clang names is not that of its LLVM, so this compiles something.
    """
    source = """
    extern "C" void f(double *x, int *n, double *y) {
        for (int i = 0; i < *n; i++) y[i] = __builtin_exp(x[i]) * 2.0 + 1.0;
        __builtin_memcpy(x, y, 8);
    }
    """
    for optimization in ("-O0", "-O2"):
        command = [compiler, "-x", "c++", "-c", "-emit-llvm", optimization, "-", "-o", "-"]
        result = subprocess.run(command, input=source.encode(), capture_output=True)
        if result.returncode != 0:
            return f"{compiler} fails: {result.stderr.decode(errors='replace').strip()}"
        try:
            ti._lib.core.ExternalBitcode.load(result.stdout, f"The bitcode of {compiler}", ti.cpu)
        except Exception as e:
            return str(e)
    return None


# The compiler of the bitcode that the tests make themselves. TI_TEST_CLANGPP
# names one whose bitcode the LLVM of this build can read. Without it, that of
# the system is used on macOS if its bitcode can be read.
CLANGPP = os.environ.get("TI_TEST_CLANGPP") or get_clangpp()
_no_clang = "No clang++-10, and TI_TEST_CLANGPP is not set."
if CLANGPP is None and sys.platform == "darwin" and shutil.which("clang++"):
    _no_clang = _why_not_usable(shutil.which("clang++")) or ""
    if not _no_clang:
        CLANGPP = shutil.which("clang++")
needs_clang = pytest.mark.skipif(CLANGPP is None, reason=_no_clang)
# A shared library needs any C++ compiler.
CXX = CLANGPP or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
needs_cxx = pytest.mark.skipif(CXX is None, reason="No C++ compiler installed.")
LIBRARY = "library.dylib" if sys.platform == "darwin" else "library.so"


def _need_compiler_of_source_builder():
    """Skip the test if SourceBuilder finds no compiler for C++ sources, or one that is too new."""
    if has_clangpp():
        return
    reason = "Clang not installed."
    if ti.cpu == ti.arm64 and shutil.which("clang++"):
        reason = _why_not_usable(shutil.which("clang++"))
    if reason:
        pytest.skip(reason)


@test_utils.test(arch=ARCHS)
def test_source_builder_from_source():
    _need_compiler_of_source_builder()
    source_bc = """
    extern "C" {
        void add_and_mul(float *a, float *b, float *c, float *d, int *e) {
            *c = (*a) + (*b);
            *d = (*a) * (*b);
            *e = int((*a) * (*b) + (*a));
        }
        void pow_int(int *a, int *b, int *c) {
            int ret = 1;
            for (int i = 0; i < (*b); i++)
                ret = ret * (*a);
            *c = ret;
        }
    }
    """
    sb_bc = ti.lang.source_builder.SourceBuilder.from_source(source_bc)

    @ti.kernel
    def func_bc() -> ti.i32:
        a = 2.0
        b = 3.0
        c = 0.0
        d = 0.0
        e = 3
        sb_bc.add_and_mul(a, b, c, d, e)
        p = 0
        c_plus_d = int(c + d)
        sb_bc.pow_int(c_plus_d, e, p)
        return p

    assert func_bc() == 11**8


@test_utils.test(arch=ARCHS)
def test_source_builder_from_file():
    _need_compiler_of_source_builder()
    source_code = """
    extern "C" {
        void add_and_mul(float *a, float *b, float *c, float *d, int *e) {
            *c = (*a) + (*b);
            *d = (*a) * (*b);
            *e = int((*a) * (*b) + (*a));
        }
        void pow_int(int *a, int *b, int *c) {
            int ret = 1;
            for (int i = 0; i < (*b); i++)
                ret = ret * (*a);
            *c = ret;
        }
    }
    """

    td = tempfile.mkdtemp()
    fn = os.path.join(td, "source.cpp")
    with open(fn, "w") as f:
        f.write(source_code)
    sb_bc = ti.lang.source_builder.SourceBuilder.from_file(fn)

    @ti.kernel
    def func_bc() -> ti.i32:
        a = 2.0
        b = 3.0
        c = 0.0
        d = 0.0
        e = 3
        sb_bc.add_and_mul(a, b, c, d, e)
        p = 0
        c_plus_d = int(c + d)
        sb_bc.pow_int(c_plus_d, e, p)
        return p

    assert func_bc() == 11**8

    shutil.rmtree(td)


# Two bodies of one function and the result of the kernels below for them.
FIRST = "*y = *x * 2.0; *m = *n + 1;", 6006.0
SECOND = "*y = *x + 104.5; *m = *n * 8;", 107540.0


def _compile_body(path, body, arch):
    """Write the bitcode of ``combine`` with ``body`` to ``path``."""
    source = path.with_suffix(".cpp")
    source.write_text('extern "C" void combine(double *x, int *n, double *y, int *m) { ' + body + " }")
    command = [CLANGPP, "-flto", "-c", str(source), "-o", str(path)]
    if arch in (ti.cuda, "cuda"):
        command += ["-target", "nvptx64-nvidia-cuda"]
    subprocess.run(command, check=True)


_TWO_FUNCTIONS = "".join(
    f'extern "C" void {name}(double x_, int n_, double *y, int *m) '
    f"{{ double *x = &x_; int *n = &n_; {body} }}\n"
    for name, (body, _) in (("first", FIRST), ("second", SECOND))
)


def _compile_library(path, source=_TWO_FUNCTIONS, *options):
    """A shared library, by default with the functions ``first`` and ``second``."""
    cpp = path.with_suffix(".cpp")
    cpp.write_text(source)
    subprocess.run([CXX, "-shared", "-fPIC", *options, str(cpp), "-o", str(path)], check=True)


# Kernels as source text, for this process and for new ones. ``call`` is the external call.
_DIRECT = """
@ti.kernel
def run() -> ti.f64:
    x = ti.cast(3.0, ti.f64)
    n = ti.cast(5, ti.i32)
    y = ti.cast(0.0, ti.f64)
    m = ti.cast(0, ti.i32)
    {call}
    return y * 1000 + m
"""
_REAL_FUNC = """
@ti.real_func
def outer(x_: ti.f64) -> ti.f64:
    x = x_
    n = ti.cast(5, ti.i32)
    y = ti.cast(0.0, ti.f64)
    m = ti.cast(0, ti.i32)
    {call}
    return y * 1000 + m

@ti.kernel
def run() -> ti.f64:
    return outer(ti.cast(3.0, ti.f64))
"""
_BITCODE_CALL = "builder.combine(x, n, y, m)"
_SHARED_CALL = "builder.{name}(args=(x, n), outputs=(y, m))"

in_both_places = pytest.mark.parametrize("kernel", [_DIRECT, _REAL_FUNC], ids=["kernel", "real_func"])


def _define(tmp_path, kernel, call, builder):
    """The kernel ``run`` of the text ``kernel``. Taichi reads its source from a file."""
    path = tmp_path / f"kernel_{len(list(tmp_path.glob('kernel_*.py')))}.py"
    source = kernel.format(call=call)
    path.write_text(source)
    scope = {"ti": ti, "builder": builder, "__name__": path.stem}
    exec(compile(source, str(path), "exec"), scope)
    return scope["run"]


def _from_file(path):
    return ti.lang.source_builder.SourceBuilder.from_file(str(path))


@needs_clang
@in_both_places
@test_utils.test(arch=ARCHS, offline_cache=False)
def test_changed_bitcode_in_one_process(tmp_path, kernel):
    path = tmp_path / "body.bc"
    runs = []
    for body, expected in (FIRST, SECOND):
        _compile_body(path, body, ti.lang.impl.current_cfg().arch)
        run = _define(tmp_path, kernel, _BITCODE_CALL, _from_file(path))
        assert run() == expected
        runs.append(run)
    assert [run() for run in runs] == [FIRST[1], SECOND[1]]


@needs_clang
@in_both_places
@pytest.mark.parametrize("change", ["replaced", "deleted"])
@test_utils.test(arch=ARCHS)
def test_bitcode_is_read_once(tmp_path, kernel, change):
    path = tmp_path / "body.bc"
    arch = ti.lang.impl.current_cfg().arch
    _compile_body(path, FIRST[0], arch)
    builder = _from_file(path)
    assert builder.bc == str(path)
    if change == "replaced":
        _compile_body(path, SECOND[0], arch)
    else:
        path.unlink()
    assert _define(tmp_path, kernel, _BITCODE_CALL, builder)() == FIRST[1]


@test_utils.test(arch=ARCHS)
def test_missing_bitcode_is_reported_at_once(tmp_path):
    with pytest.raises(FileNotFoundError):
        _from_file(tmp_path / "missing.bc")


@pytest.mark.parametrize("suffix", [".cpp", ".cu", ".ll"])
@test_utils.test(arch=ARCHS)
def test_failed_compiler_is_reported(tmp_path, monkeypatch, suffix):
    if suffix == ".cu" and ti.lang.impl.current_cfg().arch != ti.cuda:
        pytest.skip("CUDA sources need the CUDA backend")
    # The shell ignores the arguments behind the comment sign.
    monkeypatch.setattr(ti.lang.source_builder, "get_clangpp", lambda: "exit 3 #")
    path = tmp_path / f"source{suffix}"
    path.write_text("no source code")
    # llvm-as fails here whether it is installed or not.
    message = r"exit code \d+: llvm-as " if suffix == ".ll" else "exit code 3: exit 3 #"
    with pytest.raises(ti.TaichiRuntimeError, match=message):
        _from_file(path)


@pytest.mark.parametrize("suffix", [".cpp", ".cu"])
@test_utils.test(arch=ARCHS)
def test_missing_compiler_is_reported(tmp_path, monkeypatch, suffix):
    if suffix == ".cu" and ti.lang.impl.current_cfg().arch != ti.cuda:
        pytest.skip("CUDA sources need the CUDA backend")
    monkeypatch.setenv("PATH", "")
    path = tmp_path / f"source{suffix}"
    path.write_text("no source code")
    with pytest.raises(ti.TaichiRuntimeError, match=r"compiler of an external function was not found: no clang\+\+-10"):
        _from_file(path)


@needs_clang
@test_utils.test(arch=ARCHS)
def test_one_body_in_several_loops_and_kernels(tmp_path):
    arch = ti.lang.impl.current_cfg().arch
    _compile_body(tmp_path / "body.bc", FIRST[0], arch)
    shutil.copy(tmp_path / "body.bc", tmp_path / "copy.bc")
    builder = _from_file(tmp_path / "body.bc")
    copy = _from_file(tmp_path / "copy.bc")
    a = ti.field(ti.f64, shape=8)
    b = ti.field(ti.f64, shape=8)

    @ti.kernel
    def loops():
        for i in a:
            x = ti.cast(i, ti.f64)
            n = ti.cast(i, ti.i32)
            y = ti.cast(0.0, ti.f64)
            m = ti.cast(0, ti.i32)
            builder.combine(x, n, y, m)
            a[i] = y * 1000 + m
        for i in b:
            x = ti.cast(i, ti.f64) + 1.0
            n = ti.cast(i, ti.i32)
            y = ti.cast(0.0, ti.f64)
            m = ti.cast(0, ti.i32)
            builder.combine(x, n, y, m)
            b[i] = y * 1000 + m

    @ti.kernel
    def equal_content_in_one_task() -> ti.f64:
        x = ti.cast(3.0, ti.f64)
        n = ti.cast(5, ti.i32)
        y = ti.cast(0.0, ti.f64)
        m = ti.cast(0, ti.i32)
        z = ti.cast(0.0, ti.f64)
        k = ti.cast(0, ti.i32)
        builder.combine(x, n, y, m)
        copy.combine(y, m, z, k)
        return z * 1000 + k

    loops()
    assert a.to_numpy().tolist() == [2000.0 * i + i + 1 for i in range(8)]
    assert b.to_numpy().tolist() == [2000.0 * (i + 1) + i + 1 for i in range(8)]
    assert equal_content_in_one_task() == 12007.0


@needs_cxx
@in_both_places
@test_utils.test(arch=CPU_ARCHS)
def test_two_functions_of_a_shared_library(tmp_path, kernel):
    _compile_library(tmp_path / LIBRARY)
    builder = _from_file(tmp_path / LIBRARY)
    runs = [_define(tmp_path, kernel, _SHARED_CALL.format(name=name), builder) for name in ("first", "second")]
    for _ in range(2):
        assert [run() for run in runs] == [FIRST[1], SECOND[1]]


_SMALL_INTEGERS = """
@ti.kernel
def run(n: ti.i32) -> ti.types.vector(5, ti.i64):
    a = ti.cast(-7, ti.i64)
    b = ti.cast(-7, ti.i64)
    c = ti.cast(-7, ti.i64)
    d = ti.cast(-7, ti.i64)
    e = ti.cast(-7, ti.i64)
    {call}
    return ti.Vector([a, b, c, d, e], ti.i64)
"""


# An optimized function of Clang for x86-64 or for macOS on ARM64 relies on the
# caller to extend these integers.
# The first six or eight integers of a call are in registers, the others on the stack.
@needs_cxx
@pytest.mark.parametrize("num_before", [0, 8], ids=["registers", "stack"])
@test_utils.test(arch=CPU_ARCHS)
def test_small_integers_for_a_shared_library(tmp_path, num_before):
    before = "".join(f"int i{k}, " for k in range(num_before))
    source = f"""
    extern "C" void f({before}signed char a_, short b_, unsigned char c_, unsigned short d_, bool e_,
                      long long *a, long long *b, long long *c, long long *d, long long *e) {{
        *a = a_; *b = b_; *c = c_; *d = d_; *e = e_;
    }}
    """
    _compile_library(tmp_path / LIBRARY, source, "-O2")
    small = [f"ti.cast(n, ti.{name})" for name in ("i8", "i16", "u8", "u16", "u1")]
    call = f"builder.f(args=({', '.join(['n'] * num_before + small)}), outputs=(a, b, c, d, e))"
    run = _define(tmp_path, _SMALL_INTEGERS, call, _from_file(tmp_path / LIBRARY))
    # The bits above each small integer are not those of its extension.
    assert run(0x7654F381).to_list() == [0x81 - 2**8, 0xF381 - 2**16, 0x81, 0xF381, 1]
    assert run(0x7FFF0000).to_list() == [0, 0, 0, 0, 1]
    assert run(0).to_list() == [0, 0, 0, 0, 0]


_PROCESS = """
import sys
import taichi as ti

ti.init(arch=getattr(ti, sys.argv[1]), enable_fallback=False,
        offline_cache=True, offline_cache_file_path=sys.argv[2])
builder = ti.lang.source_builder.SourceBuilder.{make}
{kernel}
assert run() == {expected}, run()
ti.reset()
"""


def _run_process(tmp_path, monkeypatch, arch, make, kernel, call, expected):
    """Run ``kernel`` in a new process, check its result and return the cache counters."""
    probe._arch_param(arch)
    script = _PROCESS.format(make=make, kernel=kernel.format(call=call), expected=expected)
    monkeypatch.setattr(probe, "_SCRIPT", script)
    (line,) = probe._run(tmp_path, arch, tmp_path / "cache", "1")
    stats = probe._parse(line)
    assert stats["ptx_cache_hits"] == stats["ptx_cache_saved"] == 0
    return stats


def _assert_compiled(stats):
    assert stats["cache_disk_hits"] == 0
    assert stats["cache_misses"] == stats["cache_files_written"] == 1


def _assert_from_disk(stats):
    assert stats["cache_disk_hits"] == 1
    assert stats["cache_misses"] == stats["cache_files_written"] == 0


@needs_clang
@in_both_places
@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda"])
def test_bitcode_in_a_new_process(tmp_path, monkeypatch, arch, kernel):
    probe._arch_param(arch)

    def run(path, expected):
        make = f"from_file({str(path)!r})"
        return _run_process(tmp_path, monkeypatch, arch, make, kernel, _BITCODE_CALL, expected)

    path = tmp_path / "body.bc"
    _compile_body(path, FIRST[0], arch)
    _assert_compiled(run(path, FIRST[1]))
    _assert_from_disk(run(path, FIRST[1]))
    copy = tmp_path / "copy.bc"
    shutil.copy(path, copy)
    _assert_from_disk(run(copy, FIRST[1]))
    _compile_body(path, SECOND[0], arch)
    _assert_compiled(run(path, SECOND[1]))
    _assert_from_disk(run(copy, FIRST[1]))


# from_source compiles with the command built into SourceBuilder.
@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda"])
def test_equal_source_in_a_new_process(tmp_path, monkeypatch, arch):
    _need_compiler_of_source_builder()
    source = 'extern "C" void combine(double *x, int *n, double *y, int *m) { ' + FIRST[0] + " }"
    args = (f"from_source({source!r})", _DIRECT, _BITCODE_CALL, FIRST[1])
    _assert_compiled(_run_process(tmp_path, monkeypatch, arch, *args))
    _assert_from_disk(_run_process(tmp_path, monkeypatch, arch, *args))


@needs_cxx
@in_both_places
def test_shared_library_leaves_nothing_on_disk(tmp_path, monkeypatch, kernel):
    probe._arch_param("cpu")
    path = tmp_path / LIBRARY
    _compile_library(path)
    make = f"from_file({str(path)!r})"
    for name, expected in (("first", FIRST[1]), ("first", FIRST[1]), ("second", SECOND[1])):
        call = _SHARED_CALL.format(name=name)
        stats = _run_process(tmp_path, monkeypatch, "cpu", make, kernel, call, expected)
        assert stats["cache_misses"] == 1
        assert stats["cache_disk_hits"] == stats["cache_files_written"] == 0
        assert not list(tmp_path.rglob("*.tic"))


# Wrong calls of bitcode. Every case compiles its own source.


def _compile(path, source, *options, arch=None):
    """Write the bitcode of the C++ text ``source`` to ``path`` and return ``path``."""
    arch = arch or ti.lang.impl.current_cfg().arch
    cpp = path.with_suffix(".cpp")
    cpp.write_text(source)
    command = [CLANGPP, "-c", "-emit-llvm", *options, str(cpp), "-o", str(path)]
    if arch == ti.cuda:
        command += ["-target", "nvptx64-nvidia-cuda"]
    subprocess.run(command, check=True)
    return path


_TWICE = 'extern "C" void f(double *x, double *y) { *y = *x * 2.0; }'

_CALL = """
@ti.kernel
def run() -> ti.f64:
    x = ti.cast(3.0, ti.f64)
    y = ti.cast(0.0, ti.f64)
    n = ti.cast(5, ti.i32)
    s = ti.cast(3.0, ti.f32)
    w = ti.cast(5, ti.i64)
    {call}
    return y
"""

OPTIMIZATION = pytest.mark.parametrize("optimization", ["-O0", "-O2"])


@needs_clang
@pytest.mark.parametrize(
    "call, error, words",
    [
        ("builder.f(x)", ti.TaichiTypeError, ["expects 2 arguments", "1 given"]),
        ("builder.f(x, y, n)", ti.TaichiTypeError, ["expects 2 arguments", "3 given"]),
        ("builder.g(x, y)", ti.TaichiSyntaxError, ["does not define the function g", "defines: f"]),
        ("builder.f(n, y)", ti.TaichiTypeError, ["Argument 1", "f64", "i32 given"]),
        ("builder.f(x, s)", ti.TaichiTypeError, ["Argument 2", "f64", "f32 given"]),
        ("builder.f(x + 1.0, y)", ti.TaichiSyntaxError, ["Argument 1", "local variable"]),
    ],
)
@OPTIMIZATION
@test_utils.test(arch=ARCHS)
def test_wrong_call_is_an_error(tmp_path, call, error, words, optimization):
    builder = _from_file(_compile(tmp_path / "body.bc", _TWICE, optimization))
    wrong = _define(tmp_path, _CALL, call, builder)
    # The second call of the kernel fails in the same way.
    for _ in range(2):
        with pytest.raises(error) as info:
            wrong()
        # The last two are the position in the kernel.
        for word in [*words, "body.bc", "kernel_0.py", call]:
            assert word in str(info.value)
    # The process goes on.
    assert _define(tmp_path, _CALL, "builder.f(x, y)", builder)() == 6.0


@needs_clang
@test_utils.test(arch=ARCHS)
def test_uncallable_functions(tmp_path):
    source = """
    static void hidden(double *x) { *x = 1.0; }
    void mangled(double *x) { hidden(x); }
    extern "C" void by_value(double x, double *y) { *y = x; }
    """
    builder = _from_file(_compile(tmp_path / "body.bc", source))
    with pytest.raises(ti.TaichiTypeError, match="Parameter 1 of by_value .* by value"):
        _define(tmp_path, _CALL, "builder.by_value(x, y)", builder)()
    with pytest.raises(ti.TaichiSyntaxError, match='_Z7mangledPd.*extern "C"'):
        _define(tmp_path, _CALL, "builder.mangled(y)", builder)()


@needs_clang
@test_utils.test(arch=ARCHS)
def test_loop_index_has_no_address(tmp_path):
    source = 'extern "C" void f(int *i, int *y) { *y = *i; }'
    builder = _from_file(_compile(tmp_path / "body.bc", source))

    @ti.kernel
    def wrong():
        for i in range(4):
            y = 0
            builder.f(i, y)

    with pytest.raises(ti.TaichiSyntaxError, match="Argument 1 of f .* loop index"):
        wrong()


@needs_clang
@OPTIMIZATION
@pytest.mark.parametrize(
    "dtype, cpp_type",
    [(ti.f64, "double"), (ti.f32, "float"), (ti.i32, "int"), (ti.u32, "unsigned"), (ti.i64, "long long")],
    ids=lambda value: value if isinstance(value, str) else "",
)
@test_utils.test(arch=ARCHS)
def test_correct_calls(tmp_path, dtype, cpp_type, optimization):
    source = """
    extern "C" void sum(T *m, T *result) {
        T total = 0;
        for (int i = 0; i < 4; i++) total += m[i];
        *result = total;
    }
    extern "C" void copy(T *from, T *to) { *to = *from; }
    extern "C" void clear(T *m) { for (int i = 0; i < 4; i++) m[i] = 0; }
    """.replace("T ", cpp_type + " ")
    builder = _from_file(_compile(tmp_path / "body.bc", source, optimization))

    @ti.kernel
    def run() -> ti.f64:
        m = ti.Matrix([[1, 2], [3, 4]], ti.f64).cast(dtype)
        total = ti.cast(0, dtype)
        builder.sum(m, total)
        result = ti.cast(0, dtype)
        builder.copy(total, result)
        builder.clear(m)
        return ti.cast(result, ti.f64) * 100 + ti.cast(m.sum(), ti.f64)

    assert run() == 1000.0


# m[i] = m[i] * 10 + i for a 2x3 matrix, so the result shows the order of the elements.
_NUMBER = """
extern "C" void number(double *m) { for (int i = 0; i < 6; i++) m[i] = m[i] * 10 + i; }
extern "C" void add(double *m, double *x, double *sum) {
    *sum = 0;
    for (int i = 0; i < 6; i++) { m[i] += *x; *sum += m[i]; }
}
"""


@needs_clang
@OPTIMIZATION
@pytest.mark.parametrize("scalarize", [True, False])
@test_utils.test(arch=ARCHS)
def test_entries_of_a_matrix_around_a_call(tmp_path, optimization, scalarize):
    ti.lang.impl.current_cfg().real_matrix_scalarize = scalarize
    builder = _from_file(_compile(tmp_path / "body.bc", _NUMBER, optimization))
    single = ti.field(ti.f64, shape=4)
    whole = ti.Matrix.field(2, 3, ti.f64, shape=2)

    @ti.kernel
    def run(k: ti.i32):
        m = ti.Matrix([[0, 0, 0], [0, 0, 0]], ti.f64)
        m[0, 0] = 1.0
        m[0, 1] = 2.0
        m[0, 2] = 3.0
        m[1, 0] = 4.0
        m[1, 1] = 5.0
        m[1, 2] = 6.0
        builder.number(m)
        single[0] = m[0, 1]
        single[1] = m[1, 0]
        whole[0] = m
        m[0, 1] = 7.0
        builder.number(m)
        single[2] = m[0, 1]
        single[3] = m[1, k]
        whole[1] = m

    run(2)
    assert single.to_numpy().tolist() == [21.0, 43.0, 71.0, 655.0]
    assert whole.to_numpy().tolist() == [
        [[10.0, 21.0, 32.0], [43.0, 54.0, 65.0]],
        [[100.0, 71.0, 322.0], [433.0, 544.0, 655.0]],
    ]


@needs_clang
@OPTIMIZATION
@test_utils.test(arch=ARCHS)
def test_matrix_and_numbers_in_a_parallel_loop(tmp_path, optimization):
    builder = _from_file(_compile(tmp_path / "body.bc", _NUMBER, optimization))
    entry = ti.field(ti.f64, shape=4)
    total = ti.field(ti.f64, shape=4)

    @ti.kernel
    def run():
        for i in entry:
            m = ti.Matrix([[0, 1, 2], [3, 4, 5]], ti.f64)
            m[1, 0] = 10.0 * i
            x = ti.cast(i, ti.f64)
            s = ti.cast(0.0, ti.f64)
            for _ in range(2):
                builder.add(m, x, s)
            entry[i] = m[1, 0]
            total[i] = s + m.sum()

    run()
    assert entry.to_numpy().tolist() == [12.0 * i for i in range(4)]
    assert total.to_numpy().tolist() == [2 * (12.0 + 22.0 * i) for i in range(4)]


# A variable that a later parallel loop reads is in global memory.
@needs_clang
@OPTIMIZATION
@test_utils.test(arch=ARCHS)
def test_variables_shared_with_another_loop(tmp_path, optimization):
    source = _NUMBER + 'extern "C" void twice(double *x) { *x *= 2.0; }'
    builder = _from_file(_compile(tmp_path / "body.bc", source, optimization))
    entries = ti.field(ti.f64, shape=(2, 3))
    numbers = ti.field(ti.f64, shape=4)
    seen = ti.field(ti.f64, shape=4)

    @ti.kernel
    def run(n: ti.i32):
        m = ti.Matrix([[1, 2, 3], [4, 5, 6]], ti.f64)
        y = ti.cast(n, ti.f64)
        z = ti.cast(n, ti.f64)
        if n > 0:
            m[0, 1] = 7.0
            builder.number(m)
            seen[0] = m[0, 1]
            builder.number(m)
            seen[1] = m[0, 1]
            builder.twice(y)
            seen[2] = y
            builder.twice(y)
            seen[3] = y
            for _i in range(2):
                for _j in range(2):
                    z = z + 1.0
                    builder.twice(z)
        for i, j in entries:
            entries[i, j] = m[i, j]
        for i in numbers:
            numbers[i] = y * 1000 + z

    run(1)
    assert seen.to_numpy().tolist() == [71.0, 711.0, 2.0, 4.0]
    assert entries.to_numpy().tolist() == [[100.0, 711.0, 322.0], [433.0, 544.0, 655.0]]
    assert numbers.to_numpy().tolist() == [4046.0] * 4


@needs_clang
@OPTIMIZATION
@test_utils.test(arch=ARCHS)
def test_wrong_matrix_type(tmp_path, optimization):
    source = 'extern "C" void f(double *m, double *y) { *y = m[0] + m[3]; }'
    builder = _from_file(_compile(tmp_path / "body.bc", source, optimization))

    @ti.kernel
    def run():
        m = ti.Matrix([[1, 2], [3, 4]], ti.i32)
        y = ti.cast(0.0, ti.f64)
        builder.f(m, y)

    with pytest.raises(ti.TaichiTypeError, match="Argument 1 of f .* f64 there, i32 given"):
        run()


# The body hides the type of the numbers or uses several. Such calls pass.
@needs_clang
@OPTIMIZATION
@pytest.mark.parametrize(
    "body",
    [
        "long long bits; __builtin_memcpy(&bits, x, 8); __builtin_memcpy(y, &bits, 8);",
        "__builtin_memcpy(y, x, 8);",
        "char *from = (char *)x, *to = (char *)y; for (int i = 0; i < 8; i++) to[i] = from[i];",
    ],
    ids=["bits", "memcpy", "bytes"],
)
@test_utils.test(arch=ARCHS)
def test_unclear_types_are_accepted(tmp_path, body, optimization):
    source = 'extern "C" void f(void *x, void *y) { ' + body + " }"
    builder = _from_file(_compile(tmp_path / "body.bc", source, optimization))
    assert _define(tmp_path, _CALL, "builder.f(x, y)", builder)() == 3.0


# The bodies read and write the bits of a number as an integer.
_BITS = """
typedef unsigned long long Integer;
union Number { double value; Integer bits; };
extern "C" void by_cast(double *x, double *y) { *(Integer *)y = *(Integer *)x ^ (1ull << 63); }
extern "C" void by_union(Number *x, Number *y) { y->bits = x->bits ^ (1ull << 63); }
extern "C" void by_both(Number *x, Number *y) { y->bits = x->bits ^ (1ull << 63); y->value = y->value * x->value; }
extern "C" void narrow(int *x, double *y) { *y = *x; }
"""


@needs_clang
@OPTIMIZATION
@pytest.mark.parametrize("function, expected", [("by_cast", -3.0), ("by_union", -3.0), ("by_both", -9.0)])
@test_utils.test(arch=ARCHS)
def test_bits_of_a_number(tmp_path, function, expected, optimization):
    builder = _from_file(_compile(tmp_path / "body.bc", _BITS, optimization))
    assert _define(tmp_path, _CALL, f"builder.{function}(x, y)", builder)() == expected


@needs_clang
@OPTIMIZATION
@pytest.mark.parametrize(
    "call, words",
    [
        ("builder.by_cast(n, y)", "i64/u64 there, i32 given"),
        ("builder.by_cast(s, y)", "i64/u64 there, f32 given"),
        ("builder.narrow(w, y)", "i32/u32 there, i64 given"),
        ("builder.narrow(x, y)", "i32/u32 there, f64 given"),
        ("builder.narrow(n, w)", "f64 there, i64 given"),
    ],
)
@test_utils.test(arch=ARCHS)
def test_wrong_width_or_kind(tmp_path, call, words, optimization):
    builder = _from_file(_compile(tmp_path / "body.bc", _BITS, optimization))
    with pytest.raises(ti.TaichiTypeError, match=words):
        _define(tmp_path, _CALL, call, builder)()


@needs_clang
@OPTIMIZATION
@test_utils.test(arch=ARCHS)
def test_initialiser_at_program_start_is_refused_at_once(tmp_path, optimization):
    source = """
    volatile double seed = 2.0;
    double factor = seed * 2.0;
    extern "C" void f(double *x, double *y) { *y = *x * factor; }
    """
    path = _compile(tmp_path / "body.bc", source, optimization)
    with pytest.raises(ti.TaichiSyntaxError, match=r"body\.bc cannot be used: .* initialised by code at program start"):
        _from_file(path)


@needs_clang
@test_utils.test(arch=ARCHS)
def test_invalid_bitcode_is_refused_at_once(tmp_path):
    path = _compile(tmp_path / "body.bc", _TWICE)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    with pytest.raises(ti.TaichiSyntaxError, match=r"body\.bc is not valid LLVM bitcode: ."):
        _from_file(path)


@test_utils.test(arch=ARCHS)
def test_other_file_is_refused_at_once(tmp_path):
    path = tmp_path / "body.bc"
    path.write_text("no bitcode")
    with pytest.raises(ti.TaichiSyntaxError, match=r"body\.bc is not valid LLVM bitcode: ."):
        _from_file(path)


@needs_clang
@test_utils.test(arch=ARCHS)
def test_other_target_is_refused_at_once(tmp_path):
    is_x64 = ti.lang.impl.current_cfg().arch == ti.x64
    target = "nvptx64-nvidia-cuda" if is_x64 else "x86_64-unknown-linux-gnu"
    path = _compile(tmp_path / "body.bc", _TWICE, "-target", target, arch=ti.x64)
    with pytest.raises(ti.TaichiSyntaxError, match=rf"body\.bc cannot be used: .*{target}"):
        _from_file(path)


@needs_clang
@pytest.mark.parametrize("target", ["x86_64-pc-linux-gnu", "x86_64-redhat-linux", "x86_64-unknown-linux-musl"])
@test_utils.test(arch=ti.x64)
def test_other_vendor_is_accepted(tmp_path, capfd, target):
    builder = _from_file(_compile(tmp_path / "body.bc", _TWICE, "-target", target))
    assert _define(tmp_path, _CALL, "builder.f(x, y)", builder)() == 6.0
    assert "different target triples" not in capfd.readouterr().err


@needs_clang
@pytest.mark.parametrize("target", ["aarch64-unknown-linux-gnu", "aarch64-redhat-linux", "arm64-apple-macosx14.0.0"])
@test_utils.test(arch=ti.arm64)
def test_other_vendor_and_system_on_arm64(tmp_path, capfd, target):
    source = """
    extern "C" double exp(double);
    extern "C" void f(double *x, double *y) { *y = exp(*x) * 0.0 + *x * 2.0; }
    """
    builder = _from_file(_compile(tmp_path / "body.bc", source, "-target", target))
    assert _define(tmp_path, _CALL, "builder.f(x, y)", builder)() == 6.0
    assert "different target triples" not in capfd.readouterr().err


@needs_clang
@test_utils.test(arch=ti.arm64)
def test_variadic_function_of_another_system(tmp_path):
    source = """
    static double sum(int n, ...) {
        __builtin_va_list list;
        __builtin_va_start(list, n);
        double total = 0;
        for (int i = 0; i < n; i++) total += __builtin_va_arg(list, double);
        __builtin_va_end(list);
        return total;
    }
    extern "C" void f(double *x, double *y) { *y = sum(3, *x, 2.0, 0.5); }
    """
    targets = ["aarch64-unknown-linux-gnu", "arm64-apple-macosx14.0.0"]
    if sys.platform == "darwin":
        targets.reverse()
    own, other = (
        _compile(tmp_path / f"{name}.bc", source, "-O0", "-target", target)
        for name, target in zip(("own", "other"), targets)
    )
    assert _define(tmp_path, _CALL, "builder.f(x, y)", _from_file(own))() == 5.5
    with pytest.raises(ti.TaichiSyntaxError, match=rf"other\.bc cannot be used: .*variadic.*{targets[1]}"):
        _from_file(other)


# A recursive function stays a call and keeps the features that Clang gave it.
@needs_clang
@OPTIMIZATION
@test_utils.test(arch=ti.arm64)
def test_atomic_operations_need_no_library(tmp_path, optimization):
    source = """
    extern "C" void f(int *n, int *y) {
        if (*n <= 0) return;
        __atomic_fetch_add(y, *n, __ATOMIC_SEQ_CST);
        int next = *n - 1;
        f(&next, y);
        __atomic_fetch_add(y, 1, __ATOMIC_SEQ_CST);
    }
    """
    outline = ("-Xclang", "-target-feature", "-Xclang", "+outline-atomics")
    builder = _from_file(_compile(tmp_path / "body.bc", source, optimization, *outline))

    @ti.kernel
    def run(n: ti.i32) -> ti.i32:
        k = n
        y = 0
        builder.f(k, y)
        return y

    assert run(4) == 14


# Apple's Clang gives every function this attribute, which LLVM refuses for ARM64.
# For x86-64 it calls the function that the attribute names, if the frame is large.
@needs_clang
@OPTIMIZATION
@pytest.mark.parametrize("recursive", [False, True], ids=["inlined", "call"])
@test_utils.test(arch=CPU_ARCHS)
def test_stack_probes_are_removed(tmp_path, optimization, recursive):
    source = """
    extern "C" void f(int *n, double *y) {
        volatile double large[4096];
        large[*n] = *n + 1;
        %s
        *y += large[*n];
    }
    """
    source %= "if (*n > 0) { int next = *n - 1; f(&next, y); }" if recursive else ""
    # The text of the compiler itself, because the syntax depends on the version of LLVM.
    text = _compile(tmp_path / "plain.ll", source, optimization, "-S").read_text()
    text = re.sub(r'"(probe-stack|stack-probe-size)"="[^"]*" ?', "", text)
    probes = '"probe-stack"="__chkstk_darwin" "stack-probe-size"="4096"'
    text, count = re.subn(r"^(attributes #\d+ = \{)", rf"\1 {probes}", text, flags=re.MULTILINE)
    assert count > 0
    (tmp_path / "body.ll").write_text(text)
    command = [CLANGPP, "-x", "ir", "-c", "-emit-llvm", optimization, "body.ll", "-o", "body.bc"]
    subprocess.run(command, check=True, cwd=tmp_path)
    builder = _from_file(tmp_path / "body.bc")

    @ti.kernel
    def run(n: ti.i32) -> ti.f64:
        k = n
        y = ti.cast(0.0, ti.f64)
        builder.f(k, y)
        return y

    assert run(4) == (15.0 if recursive else 5.0)


# The square of 1 + 2^-30 is 1 + 2^-29 + 2^-60, and f64 has no room for the last term.
@needs_clang
@OPTIMIZATION
@pytest.mark.parametrize("contract, expected", [("on", 2.0**-60), ("off", 0.0)])
@pytest.mark.parametrize("fast_math", [True, False])
@test_utils.test(arch=CPU_ARCHS)
def test_multiply_add_of_a_body(tmp_path, optimization, contract, expected, fast_math):
    arch = ti.lang.impl.current_cfg().arch
    if contract == "on" and arch == ti.x64:
        pytest.skip("On x86-64 it depends on the processor and on inlining")
    ti.init(arch=arch, enable_fallback=False, fast_math=fast_math)
    source = 'extern "C" void f(double *a, double *b, double *y) { *y = *a * *a + *b; }'
    builder = _from_file(_compile(tmp_path / "body.bc", source, optimization, f"-ffp-contract={contract}"))

    @ti.kernel
    def run(a_: ti.f64, b_: ti.f64) -> ti.types.vector(2, ti.f64):
        a = a_
        b = b_
        y = ti.cast(0.0, ti.f64)
        builder.f(a, b, y)
        return ti.Vector([y, a_ * a_ + b_], ti.f64)

    # The kernel rounds the product and the sum.
    assert run(1 + 2.0**-30, -(1 + 2.0**-29)).to_list() == [expected, 0.0]


# On CUDA fast_math decides, for the body as for the kernel.
@needs_clang
@OPTIMIZATION
@pytest.mark.parametrize("contract", ["on", "off"])
@pytest.mark.parametrize("fast_math", [True, False])
@test_utils.test(arch=ti.cuda)
def test_multiply_add_of_a_body_on_cuda(tmp_path, optimization, contract, fast_math):
    ti.init(arch=ti.cuda, enable_fallback=False, fast_math=fast_math)
    source = 'extern "C" void f(double *a, double *b, double *y) { *y = *a * *a + *b; }'
    builder = _from_file(_compile(tmp_path / "body.bc", source, optimization, f"-ffp-contract={contract}"))
    # The sums nearly cancel, so that the rounding of the product shows.
    numbers = np.random.default_rng(1).uniform(1.0, 2.0, 1000)
    numbers[0] = 1 + 2.0**-30
    summands = -(numbers * numbers)
    twice = numbers * numbers + summands
    once = np.array([float(Fraction(a) * Fraction(a) + Fraction(b)) for a, b in zip(numbers, summands)])
    assert once[0] == 2.0**-60 and np.all(twice == 0) and np.count_nonzero(once) > 900
    a, b, body, inline = (ti.field(ti.f64, shape=1000) for _ in range(4))
    a.from_numpy(numbers)
    b.from_numpy(summands)

    @ti.kernel
    def run():
        for i in a:
            p = a[i]
            q = b[i]
            y = ti.cast(0.0, ti.f64)
            builder.f(p, q, y)
            body[i] = y
            inline[i] = a[i] * a[i] + b[i]

    run()
    expected = once if fast_math else twice
    assert body.to_numpy().tobytes() == inline.to_numpy().tobytes() == expected.tobytes()


@needs_clang
@test_utils.test(arch=ARCHS)
def test_two_bodies_with_one_symbol(tmp_path):
    first = _from_file(_compile(tmp_path / "first.bc", _TWICE))
    second = _from_file(_compile(tmp_path / "second.bc", _TWICE.replace("2.0", "5.0")))
    a = ti.field(ti.f64, shape=4)
    b = ti.field(ti.f64, shape=4)

    @ti.kernel
    def one_loop():
        for i in a:
            x = ti.cast(i, ti.f64)
            y = ti.cast(0.0, ti.f64)
            z = ti.cast(0.0, ti.f64)
            first.f(x, y)
            second.f(x, z)
            a[i] = y + z

    @ti.kernel
    def two_loops():
        for i in a:
            x = ti.cast(i, ti.f64)
            y = ti.cast(0.0, ti.f64)
            first.f(x, y)
            a[i] = y
        for i in b:
            x = ti.cast(i, ti.f64)
            y = ti.cast(0.0, ti.f64)
            second.f(x, y)
            b[i] = y

    for _ in range(2):
        with pytest.raises(ti.TaichiSyntaxError) as info:
            one_loop()
        for word in ["first.bc", "second.bc", "both define the symbol f"]:
            assert word in str(info.value)
    # Each loop is compiled with its own body.
    two_loops()
    assert a.to_numpy().tolist() == [0.0, 2.0, 4.0, 6.0]
    assert b.to_numpy().tolist() == [0.0, 5.0, 10.0, 15.0]


@needs_clang
@test_utils.test(arch=ARCHS)
def test_inline_and_static_symbols_do_not_clash(tmp_path):
    source = """
    inline double factor() {{ return {factor}; }}
    static double offset() {{ return {offset}; }}
    extern "C" void {name}(double *x, double *y) {{ *y = *x * factor() + offset(); }}
    """
    first = _from_file(_compile(tmp_path / "first.bc", source.format(name="f", factor="2.0", offset="1.0")))
    second = _from_file(_compile(tmp_path / "second.bc", source.format(name="g", factor="5.0", offset="3.0")))

    @ti.kernel
    def run() -> ti.f64:
        x = ti.cast(1.0, ti.f64)
        y = ti.cast(0.0, ti.f64)
        z = ti.cast(0.0, ti.f64)
        first.f(x, y)
        second.g(x, z)
        return y * 100 + z

    assert run() == 308.0


# max_i32 is a function of the engine's runtime.
@needs_clang
@test_utils.test(arch=ARCHS)
def test_symbol_with_the_name_of_an_engine_function(tmp_path):
    source = """
    extern "C" int max_i32(int a, int b) { return -7; }
    extern "C" void f(int *a, int *b, int *c) { *c = max_i32(*a, *b); }
    """
    builder = _from_file(_compile(tmp_path / "body.bc", source))

    @ti.kernel
    def run(n: ti.i32) -> ti.i32:
        a = n
        b = n + 1
        c = 0
        builder.f(a, b, c)
        return ti.max(a, b) * 100 + c

    assert run(3) == 393


@needs_clang
@test_utils.test(arch=ARCHS)
def test_used_symbol_in_several_loops(tmp_path):
    source = """
    __attribute__((used)) double kept(double x) { return x * 3.0; }
    extern "C" void f(double *x, double *y) { *y = kept(*x); }
    """
    builder = _from_file(_compile(tmp_path / "body.bc", source))
    a = ti.field(ti.f64, shape=4)

    @ti.kernel
    def run():
        for i in a:
            x = ti.cast(i, ti.f64)
            y = ti.cast(0.0, ti.f64)
            builder.f(x, y)
            a[i] = y
        for i in a:
            x = a[i]
            y = ti.cast(0.0, ti.f64)
            builder.f(x, y)
            a[i] = y

    run()
    assert a.to_numpy().tolist() == [0.0, 9.0, 18.0, 27.0]


# Clang sets nvvm-reflect-ftz in a module made from CUDA source, and marks
# __global__ functions as kernels. The macros stand for the CUDA headers.
_CUDA_SOURCE = """
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
extern "C" __device__ void f(double *x, double *y) { *y = *x * 2.0; }
extern "C" __global__ void entry(double *x) { *x = 1.0; }
"""


@needs_clang
@pytest.mark.parametrize("flush", ["-fgpu-flush-denormals-to-zero", "-fno-gpu-flush-denormals-to-zero"])
@OPTIMIZATION
@test_utils.test(arch=ti.cuda)
def test_body_from_cuda_source(tmp_path, optimization, flush):
    source = tmp_path / "source.cu"
    source.write_text(_CUDA_SOURCE)
    path = tmp_path / "body.bc"
    command = [CLANGPP, "-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_50", "-nocudainc", "-nocudalib"]
    command += [flush, optimization, "-c", "-emit-llvm", str(source), "-o", str(path)]
    subprocess.run(command, check=True)
    builder = _from_file(path)
    assert _define(tmp_path, _CALL, "builder.f(x, y)", builder)() == 6.0
    with pytest.raises(ti.TaichiTypeError, match="Argument 1 of f .* f64 there, i32 given"):
        _define(tmp_path, _CALL, "builder.f(n, y)", builder)()
    with pytest.raises(ti.TaichiSyntaxError, match="entry .* GPU kernel"):
        _define(tmp_path, _CALL, "builder.entry(y)", builder)()


_RECOVERY = """
import sys
import taichi as ti

ti.init(arch=getattr(ti, sys.argv[1]), enable_fallback=False, offline_cache=False)
first, second = (ti.lang.source_builder.SourceBuilder.from_file(path) for path in sys.argv[2:])

@ti.kernel
def missing_argument():
    x = ti.cast(3.0, ti.f64)
    first.f(x)

@ti.kernel
def clash():
    x = ti.cast(3.0, ti.f64)
    y = ti.cast(0.0, ti.f64)
    first.f(x, y)
    second.f(x, y)

@ti.kernel
def correct() -> ti.f64:
    x = ti.cast(3.0, ti.f64)
    y = ti.cast(0.0, ti.f64)
    second.f(x, y)
    return y

for wrong, error in ((missing_argument, ti.TaichiTypeError), (clash, ti.TaichiSyntaxError)):
    for _ in range(2):
        try:
            wrong()
        except error:
            print("caught")
print(correct())
"""


@needs_clang
@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda"])
def test_a_process_survives_wrong_calls(tmp_path, arch):
    probe._arch_param(arch)
    paths = [tmp_path / "first.bc", tmp_path / "second.bc"]
    for path, factor in zip(paths, ("2.0", "5.0")):
        _compile(path, _TWICE.replace("2.0", factor), arch=getattr(ti, arch))
    script = tmp_path / "recovery.py"
    script.write_text(_RECOVERY)
    env = {name: value for name, value in os.environ.items() if name != "TI_ARCH"}
    result = subprocess.run(
        [sys.executable, str(script), arch, *map(str, paths)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-5:] == ["caught"] * 4 + ["15.0"]
