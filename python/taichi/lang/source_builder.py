# Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.
import atexit
import ctypes
import os
import shutil
import subprocess
import tempfile

from taichi._lib import core as _ti_core
from taichi.lang import impl
from taichi.lang.exception import (
    TaichiRuntimeError,
    TaichiSyntaxError,
    handle_exception_from_cpp,
)
from taichi.lang.expr import make_expr_group
from taichi.lang.util import get_clangpp

# The archs of the processor of the host.
_CPU_ARCHS = (_ti_core.Arch.x64, _ti_core.Arch.arm64)


def _find_clangpp():
    """The compiler of sources: clang++-10 or, on an ARM64 host without it, the clang++ of the system.

    The host decides and not the arch, because the compiler runs on the host for CUDA too.
    """
    path = get_clangpp()
    if path is not None:
        return path
    missing = "no clang++-10"
    if _ti_core.host_arch() == _ti_core.Arch.arm64:
        path = shutil.which("clang++")
        if path is not None:
            return path
        missing += " and no clang++"
    raise TaichiRuntimeError(
        f"The compiler of an external function was not found: {missing} in PATH. "
        "Install it, or pass compile_fn or a .bc file"
    )


def _run_compiler(command, cwd=None):
    """Run the shell command ``command``. Its output goes to the terminal."""
    code = subprocess.call(command, cwd=cwd, shell=True)
    if code != 0:
        raise TaichiRuntimeError(f"The compiler of an external function failed with exit code {code}: {command}")


class SourceBuilder:
    """Functions of external C++, CUDA or LLVM code that kernels can call.

    Make one with :meth:`from_file` or :meth:`from_source`, and call its
    functions in a kernel by their names.

    With bitcode (every file type except shared libraries) a call is
    ``builder.f(x, y)``. The arguments are local variables of the kernel, and
    ``f`` receives their addresses. A matrix gives the address of its first
    element; the elements are contiguous and in row-major order, so
    ``m[i, j]`` of a matrix with ``c`` columns is element ``i * c + j``. ``f``
    can read and write all of them. A returned value is ignored.

    ``f`` is compiled as a part of the kernel and normally inlined into it. On a
    CPU it then gets the CPU features of the kernel, which are those of the host.
    A function that stays a call, for example a recursive one, keeps the features
    that it was compiled for. By default those are of plain x86-64 or ARM64; plain
    x86-64 has no FMA. On CUDA the features of the device and the way the kernel
    treats denormal numbers apply to ``f`` in every case.

    ``f`` and the same formula in Taichi can differ in the last bits, because
    ``a * b + c`` can be rounded twice or, as a fused multiply-add, once. Clang 14
    and later allow the latter within one expression (``-ffp-contract=on``).

    - On a CPU the kernel's own ``a * b + c`` is rounded twice, whatever
      ``fast_math`` of :func:`taichi.init` is. That of ``f`` is rounded once on
      ARM64 with Clang's default; on x86-64 it can be, depending on the processor
      and on whether ``f`` is inlined. With ``-ffp-contract=off`` it is rounded
      twice.
    - On CUDA ``fast_math`` decides for ``f`` as for the kernel. With True, the
      default, a product is fused with a later addition, also across expressions
      and also with ``-ffp-contract=off``. With False both are rounded twice, also
      with ``-ffp-contract=on``. Code compiled with ``-ffp-contract=fast``, the
      default of Clang for ``.cu`` sources, can be fused even then.

    An explicit ``__builtin_fma`` is rounded once everywhere.

    The archs are x64, arm64 and cuda, and for shared libraries x64 and arm64.
    Sources are compiled with ``clang++-10`` or, on an ARM64 host without it,
    with ``clang++``; ``compile_fn`` replaces this step. The LLVM of the engine
    must be able to read the bitcode, so that of a newer Clang can be refused.

    Errors are reported as follows:

    - Invalid bitcode, bitcode for another processor architecture than the
      current arch, and bitcode with a global variable that is initialised by
      code at program start: when the object is made. Only the architecture is
      compared, for example x86_64; the operating system and the CPU or GPU
      features are not. One case is refused on ARM64: bitcode made for macOS
      that defines a variadic function on Linux, and the reverse.
    - An unknown function, a wrong number of arguments, an argument that is not
      a local variable and a parameter passed by value: when the kernel is
      built.
    - An argument of the wrong type: when the kernel is built, but only if the
      code of ``f`` shows the type. It does if ``f`` itself loads or stores
      16-, 32- or 64-bit numbers of one width through the address and does
      nothing else with it, and Clang compiled it without optimization or with
      strict aliasing. If ``f`` uses floating-point numbers only, the argument
      must have that type. If ``f`` uses integers, only the width is compared,
      because code also reads the bits of a floating-point number through a
      union or a cast.
    - A loop index as an argument, and two different bodies that define the
      same external symbol and are called in one parallel loop or serial part:
      when the kernel is compiled, at its first call.

    Not checked: an address that ``f`` passes on to another function or to
    ``memcpy``, uses for numbers of several widths, or accesses in another way
    than above; a floating-point argument where ``f`` expects an integer of the
    same width; signed against unsigned integers; the shape of a matrix; an
    alignment greater than the size of one number; on ARM64, a ``long double``
    that code made for macOS passes to a library function on Linux or the
    reverse, as the type differs; and whether ``f`` stays within the variable.
    ``f`` can still end the process, for example through an invalid address or
    ``abort()``.

    With a shared library a call is ``builder.f(args=(x,), outputs=(y,))``. The
    library has no type information, so nothing is checked: a wrong number or
    type of arguments gives wrong values or ends the process. On macOS with
    ARM64 so does a variadic function, such as ``printf``.
    """

    def __init__(self):
        # Path of the bitcode file. Kernels link ``_bitcode``, which holds the
        # content that the file had when it was read.
        self.bc = None
        self._bitcode = None
        self.so = None
        self.mode = None
        self.td = None

        def cleanup():
            if self.td is not None:
                shutil.rmtree(self.td)

        atexit.register(cleanup)

    def _read_bitcode(self, path, source):
        """Read and check the bitcode at ``path``. Later changes of the file have no effect on this object.

        Messages name the file ``source``, which the bitcode was made from.
        """
        with open(path, "rb") as f:
            content = f.read()
        try:
            self._bitcode = _ti_core.ExternalBitcode.load(content, str(source), impl.current_cfg().arch)
        except Exception as e:
            raise handle_exception_from_cpp(e) from None
        self.bc = path
        self.mode = "bc"

    @classmethod
    def from_file(cls, filename, compile_fn=None, _temp_dir=None):
        self = cls()
        self.td = _temp_dir
        if self.td is None:
            self.td = tempfile.mkdtemp()

        if filename.endswith((".cpp", ".c", ".cc")):
            if impl.current_cfg().arch not in [*_CPU_ARCHS, _ti_core.Arch.cuda]:
                raise TaichiSyntaxError("Unsupported arch for external function call")
            if compile_fn is None:

                def compile_fn_impl(filename):
                    # Clang writes the source path as given on the command line
                    # into the bitcode. Without the directory, which is a new
                    # temporary one in from_source, equal sources give equal bytes.
                    directory, filename = os.path.split(filename)
                    if impl.current_cfg().arch in _CPU_ARCHS:
                        _run_compiler(
                            _find_clangpp() + " -flto -c " + filename + " -o " + os.path.join(self.td, "source.bc"),
                            cwd=directory or None,
                        )
                    else:
                        _run_compiler(
                            _find_clangpp()
                            + " -flto -c "
                            + filename
                            + " -o "
                            + os.path.join(self.td, "source.bc")
                            + " -target nvptx64-nvidia-cuda",
                            cwd=directory or None,
                        )
                    return os.path.join(self.td, "source.bc")

                compile_fn = compile_fn_impl
            self._read_bitcode(compile_fn(filename), filename)
        elif filename.endswith(".cu"):
            if impl.current_cfg().arch not in [_ti_core.Arch.cuda]:
                raise TaichiSyntaxError("Unsupported arch for external function call")
            if compile_fn is None:
                shutil.copy(filename, os.path.join(self.td, "source.cu"))

                def compile_fn_impl(filename):
                    # Cannot use -o to specify multiple output files. The
                    # source path is relative because Clang writes it into the
                    # bitcode.
                    _run_compiler(
                        _find_clangpp() + " source.cu -c -emit-llvm -std=c++17 --cuda-gpu-arch=sm_50 -nocudalib",
                        cwd=self.td,
                    )
                    return os.path.join(self.td, "source-cuda-nvptx64-nvidia-cuda-sm_50.bc")

                compile_fn = compile_fn_impl
            self._read_bitcode(compile_fn(filename), filename)
        elif filename.endswith((".so", ".dylib", ".dll")):
            if impl.current_cfg().arch not in _CPU_ARCHS:
                raise TaichiSyntaxError("Unsupported arch for external function call")
            self.so = ctypes.CDLL(filename)
            self.mode = "so"
        elif filename.endswith(".ll"):
            if impl.current_cfg().arch not in [*_CPU_ARCHS, _ti_core.Arch.cuda]:
                raise TaichiSyntaxError("Unsupported arch for external function call")
            _run_compiler("llvm-as " + filename + " -o " + os.path.join(self.td, "source.bc"))
            self._read_bitcode(os.path.join(self.td, "source.bc"), filename)
        elif filename.endswith(".bc"):
            if impl.current_cfg().arch not in [*_CPU_ARCHS, _ti_core.Arch.cuda]:
                raise TaichiSyntaxError("Unsupported arch for external function call")
            self._read_bitcode(filename, filename)
        else:
            raise TaichiSyntaxError("Unsupported file type for external function call.")
        return self

    @classmethod
    def from_source(cls, source_code, compile_fn=None):
        if impl.current_cfg().arch not in [*_CPU_ARCHS, _ti_core.Arch.cuda]:
            raise TaichiSyntaxError("Unsupported arch for external function call")
        _temp_dir = tempfile.mkdtemp()
        _temp_source = os.path.join(_temp_dir, "_temp_source.cpp")
        with open(_temp_source, "w") as f:
            f.write(source_code)
        return SourceBuilder.from_file(_temp_source, compile_fn, _temp_dir)

    def __getattr__(self, item):
        def bitcode_func_call_wrapper(*args):
            impl.get_runtime().compiling_callable.ast_builder().insert_external_func_call(
                0,
                "",
                self._bitcode,
                item,
                make_expr_group(args),
                make_expr_group([]),
                _ti_core.DebugInfo(impl.get_runtime().get_current_src_info()),
            )

        if self.mode == "bc":
            return bitcode_func_call_wrapper

        def external_func_call_wrapper(args=[], outputs=[]):
            func_addr = ctypes.cast(self.so.__getattr__(item), ctypes.c_void_p).value
            impl.get_runtime().compiling_callable.ast_builder().insert_external_func_call(
                func_addr,
                "",
                None,
                "",
                make_expr_group(args),
                make_expr_group(outputs),
                _ti_core.DebugInfo(impl.get_runtime().get_current_src_info()),
            )

        if self.mode == "so":
            return external_func_call_wrapper

        raise TaichiSyntaxError("Error occurs when calling external function.")


__all__ = []
