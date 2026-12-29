# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The bitcode file of the native ti.nw bodies, runtime_nw_<arch>.bc.

The engine opens it when it links the first kernel that calls a native body.
Each case runs in a fresh process on a copy of the installed bitcode
directory, so the file can be removed or damaged. Every test here needs a
build of the engine. That the three inline policies return the same bits is
covered for every generated body by test_nw_native_generated.py.
"""

import os
import pathlib
import shutil
import struct
import subprocess
import sys
import textwrap

import pytest

import taichi as ti
from taichi.nw import _native_probe
from tests import test_utils

LIBRARY = pathlib.Path(ti.__file__).resolve().parent / "_lib"
ARCHS = [name for name in ("cpu", "cuda") if getattr(ti, name) in test_utils.expected_archs()]

# Arguments: arch, bitcode directory, mode, cache directory ("" for none). Prints the bits of the
# results. The probe calls every function that a generated body can call (sqrt, exp, pow, ...).
_SCRIPT = textwrap.dedent(
    """
    import sys
    import taichi as ti
    from taichi._lib import core as _ti_core
    from taichi.nw import _native_probe

    arch, library, mode, cache = sys.argv[1:5]
    _ti_core.set_lib_dir(library.encode())
    options = dict(offline_cache=True, offline_cache_file_path=cache) if cache else dict(offline_cache=False)
    ti.init(arch=getattr(ti, arch), enable_fallback=False, num_compile_threads=4, **options)
    if mode == "other_identity":
        _ti_core.nw_set_native_identity_override("abi=1;body=" + "0" * 64 + ";build=test")
    n, loops = 16, 8
    x = ti.field(ti.f64, shape=n)
    out = ti.Vector.field(3, ti.f64, shape=(loops, 12, n))

    @ti.func
    def probe(k, i):
        a = ti.Vector([x[i], -x[i], 0.5], ti.f64)
        b = ti.Vector([0.25, x[i], 1.0 + k], ti.f64)
        values = _native_probe.math_functions(a, b, ti.abs(a) + 1.0, native=True)
        for j in ti.static(range(12)):
            out[k, j, i] = values[j]

    @ti.kernel
    def plain():
        for i in x:
            x[i] = 0.05 * i + 0.1

    # One task per loop, so that four threads compile tasks with native bodies.
    @ti.kernel
    def native():
        for i in x:
            probe(0, i)
        for i in x:
            probe(1, i)
        for i in x:
            probe(2, i)
        for i in x:
            probe(3, i)
        for i in x:
            probe(4, i)
        for i in x:
            probe(5, i)
        for i in x:
            probe(6, i)
        for i in x:
            probe(7, i)

    plain()
    print("PLAIN", x.to_numpy().tobytes().hex())
    if mode == "caught":
        try:
            native()
        except Exception as error:
            print("RAISED", " ".join(str(error).split()))

        @ti.kernel
        def after() -> ti.i32:
            total = 0
            for i in range(7):
                total += 1
            return total

        print("ALIVE", after())
    elif mode != "plain":
        native()
        print("BITS", out.to_numpy().tobytes().hex())
    ti.reset()
    """
)


def _bitcode(directory, arch):
    names = ["cuda"] if arch == "cuda" else ["x64", "arm64"]
    found = [path for path in (directory / f"runtime_nw_{name}.bc" for name in names) if path.exists()]
    assert len(found) == 1, directory
    return found[0]


@pytest.fixture
def library(tmp_path):
    return pathlib.Path(shutil.copytree(LIBRARY / "runtime", tmp_path / "runtime"))


def _run(arch, library, mode="native", cache="", **variables):
    env = {name: value for name, value in os.environ.items() if name != "TI_OFFLINE_CACHE_FILE_PATH"}
    env.update(variables)
    # A file, not a -c command: Taichi reads the source of a kernel from its file.
    script = library.parent / "case.py"
    script.write_text(_SCRIPT)
    return subprocess.run(
        [sys.executable, str(script), arch, str(library), mode, str(cache)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )


def _bits(result):
    assert result.returncode == 0, result.stdout + result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith("BITS ")]
    assert len(lines) == 1, result.stdout
    return lines[0]


@pytest.mark.parametrize("arch", ARCHS)
def test_failed_lazy_link_gives_the_same_bits(library, arch):
    """A failed lazy link is replayed with the whole file, once per program."""
    lazy = _run(arch, library)
    replayed = _run(arch, library, TI_NW_FAIL_LAZY_NATIVE_BODIES="1")
    assert "Lazy link of" not in lazy.stdout + lazy.stderr
    assert (replayed.stdout + replayed.stderr).count("Lazy link of") == 1
    assert _bits(lazy) == _bits(replayed)


@pytest.mark.parametrize("arch", ARCHS)
def test_kernel_without_native_body_does_not_need_the_file(library, arch):
    _bitcode(library, arch).unlink()
    result = _run(arch, library, "plain")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("damage", ["missing", "truncated", "empty", "other_file"])
def test_unusable_file_is_named_in_the_error(library, arch, damage):
    path = _bitcode(library, arch)
    message = "Broken bitcode file"
    if damage == "missing":
        path.unlink()
        message = "not found"
    elif damage == "truncated":
        path.write_bytes(path.read_bytes()[: path.stat().st_size // 2 // 4 * 4])
    elif damage == "empty":
        path.write_bytes(b"")
    else:
        # A valid bitcode file that does not hold the bodies of this build.
        shutil.copy(path.with_name(path.name.replace("runtime_nw_", "runtime_")), path)
        message = "does not belong to this build"
    result = _run(arch, library)
    assert result.returncode != 0
    assert "PLAIN" in result.stdout and "BITS" not in result.stdout
    assert message in result.stderr and path.name in result.stderr, result.stderr


def _damage_function_bodies(path):
    """Overwrites the start of every function body; everything else in the file stays as it is.

    A module holds its functions as consecutive blocks. Each starts at a multiple of four bytes with
    one word that names the block type, then the number of words in the block. The linker reads a
    body only when a kernel needs it, so the damage shows after the file was opened and its hash
    was compared.
    """
    data = bytearray(path.read_bytes())

    def is_function(start):
        # "Enter a block" (1) in 3 bits, the type 12 in 8 bits, the width of the block's codes in 4.
        (word,) = struct.unpack_from("<I", data, start)
        return word & 0x7FF == 1 | 12 << 3 and 0 < word >> 11 < 16

    def blocks(start):
        found = []
        while start + 8 <= len(data) and is_function(start):
            (words,) = struct.unpack_from("<I", data, start + 4)
            found.append((start + 8, 4 * words))
            start += 8 + 4 * words
        return found

    functions = max((blocks(i) for i in range(0, len(data) - 8, 4) if is_function(i)), key=len)
    assert len(functions) > 100, len(functions)
    for start, length in functions:
        size = min(length, 64)
        data[start : start + size] = b"\xff" * size
    path.write_bytes(data)


@pytest.mark.parametrize("arch", ARCHS)
def test_damaged_body_raises_and_the_process_survives(library, arch):
    path = _bitcode(library, arch)
    _damage_function_bodies(path)
    result = _run(arch, library, "caught")
    output = result.stdout + result.stderr
    assert "Lazy link of" in output, output
    raised = [line for line in result.stdout.splitlines() if line.startswith("RAISED ")]
    assert len(raised) == 1 and "Broken bitcode file" in raised[0] and path.name in raised[0], output
    # A kernel without a native body compiles and runs after the error.
    assert result.returncode == 0 and "ALIVE 7" in result.stdout, output


@pytest.mark.parametrize("arch", ARCHS)
def test_cached_kernel_does_not_need_the_file(library, tmp_path, arch):
    """A cached kernel holds its bodies; under another identity it is compiled again."""
    cache = tmp_path / "cache"
    first = _bits(_run(arch, library, cache=cache))
    _bitcode(library, arch).unlink()
    assert _bits(_run(arch, library, cache=cache)) == first
    missed = _run(arch, library, "other_identity", cache)
    assert missed.returncode != 0 and "not found" in missed.stderr, missed.stderr


# Runs the kernel "native" of an AOT module on an f64 array through the C API; prints its bits.
_AOT_SCRIPT = textwrap.dedent(
    """
    import ctypes
    import sys

    path, arch, module, count = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    lib = ctypes.CDLL(path)
    handle, u32 = ctypes.c_void_p, ctypes.c_uint32

    class Shape(ctypes.Structure):
        _fields_ = [("dim_count", u32), ("dims", u32 * 16)]

    class NdArray(ctypes.Structure):
        _fields_ = [("memory", handle), ("shape", Shape), ("elem_shape", Shape), ("elem_type", u32)]

    class Value(ctypes.Union):
        _fields_ = [("ndarray", NdArray), ("other_members", ctypes.c_uint64 * 64)]

    class Argument(ctypes.Structure):
        _fields_ = [("type", u32), ("value", Value)]

    class Allocation(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint64), ("host_write", u32), ("host_read", u32), ("export", u32), ("usage", u32)]

    for name, result, arguments in [
        ("ti_create_runtime", handle, [u32, u32]),
        ("ti_allocate_memory", handle, [handle, handle]),
        ("ti_map_memory", handle, [handle, handle]),
        ("ti_load_aot_module", handle, [handle, ctypes.c_char_p]),
        ("ti_get_aot_module_kernel", handle, [handle, ctypes.c_char_p]),
        ("ti_launch_kernel", None, [handle, handle, u32, handle]),
        ("ti_wait", None, [handle]),
        ("ti_get_last_error", ctypes.c_int, [handle, handle]),
    ]:
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    runtime = lib.ti_create_runtime(arch, 0)
    loaded = lib.ti_load_aot_module(runtime, module.encode())
    kernel = lib.ti_get_aot_module_kernel(loaded, b"native")
    memory = lib.ti_allocate_memory(runtime, ctypes.byref(Allocation(8 * count, 1, 1, 0, 1)))
    assert runtime and loaded and kernel and memory, lib.ti_get_last_error(None, None)
    argument = Argument(type=2)  # an ndarray
    argument.value.ndarray = NdArray(memory, Shape(1, (count,)), Shape(0), 2)  # of f64
    lib.ti_launch_kernel(runtime, kernel, 1, ctypes.byref(argument))
    lib.ti_wait(runtime)
    data = lib.ti_map_memory(runtime, memory)
    assert data and lib.ti_get_last_error(None, None) == 0
    print("BITS", ctypes.string_at(data, 8 * count).hex(), flush=True)
    """
)


@pytest.mark.parametrize("arch", ARCHS)
def test_aot_module_does_not_need_the_file(library, tmp_path, arch):
    """Needs an engine built with TI_WITH_C_API=ON, the default, which installs _lib/c_api."""
    if not (LIBRARY / "c_api").is_dir():
        pytest.skip("needs an engine built with TI_WITH_C_API=ON: this one has no taichi/_lib/c_api")
    libraries = sorted((LIBRARY / "c_api").glob("lib*/libtaichi_c_api.*"))
    assert libraries, f"{LIBRARY / 'c_api'} is installed without libtaichi_c_api"
    count = 36
    ti.init(arch=getattr(ti, arch), enable_fallback=False, offline_cache=False)
    try:

        @ti.kernel
        def native(out: ti.types.ndarray(dtype=ti.f64, ndim=1)):
            for k in range(1):
                a = ti.Vector([0.1 + k, 0.5, 1.0], ti.f64)
                b = ti.Vector([1.0, 2.0 + k, 3.0], ti.f64)
                values = _native_probe.math_functions(a, b, b, native=True)
                for j in ti.static(range(12)):
                    for i in ti.static(range(3)):
                        out[3 * j + i] = values[j][i]

        out = ti.ndarray(ti.f64, shape=count)
        native(out)
        expected = out.to_numpy().tobytes().hex()
        module = ti.aot.Module()
        module.add_kernel(native)
        module.save(str(tmp_path / "module"))
    finally:
        ti.reset()
    path = _bitcode(library, arch)
    code = {"cuda": 3, "x64": 4, "arm64": 5}[path.stem.replace("runtime_nw_", "")]
    path.unlink()
    result = subprocess.run(
        [sys.executable, "-c", _AOT_SCRIPT, str(libraries[0]), str(code), str(tmp_path / "module"), str(count)],
        capture_output=True,
        text=True,
        env={**os.environ, "TI_LIB_DIR": str(library)},
        timeout=600,
    )
    assert _bits(result) == "BITS " + expected
