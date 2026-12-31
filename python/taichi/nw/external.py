# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Operations with checked LLVM bitcode bodies, loaded from a folder.

Experimental: the names in this module and the keys of the manifest may change
in a later release. ``schema`` in the manifest is the version of its format. An
engine refuses a pack with a schema that it does not know, so an old pack is
never read in a wrong way; it must then be written again.

:func:`load_pack` loads a pack, and the operation in it can be called in a
kernel::

    pack = ti.nw.external.load_pack("demo_affine")
    affine = pack.operation

    @ti.kernel
    def run(x: ti.f64) -> ti.f64:
        return affine(2.0, x, 1.0)

A pack is a folder with ``pack.json`` and the files that it names::

    {"schema": 1, "operation": "demo.affine", "version": 1,
     "symbol": "nwx_demo_affine_v1_f64",
     "inputs": [{"name": "a", "type": "f64"}, {"name": "x", "type": "f64"},
                {"name": "b", "type": "f64"}],
     "outputs": [{"name": "y", "type": "f64"}],
     "autodiff": "unsupported",
     "targets": {
       "x64": {"file": "x64.bc", "sha256": "...", "llvm": 22},
       "arm64": {"file": "arm64.bc", "sha256": "...", "llvm": 22},
       "cuda": {"file": "cuda.bc", "sha256": "...", "llvm": 22,
                "min_compute_capability": [8, 0]}},
     "vectors": {"file": "vectors.json", "sha256": "..."}}

Every key is required, except ``shape`` of an input or output, which is absent
for a scalar, ``[n]`` for a vector and ``[n, m]`` for a matrix, and all targets
but one. The types are f32, f64, i32, i64, u32 and u64.

The body is an ``extern "C"`` function named ``symbol`` that takes one pointer
per input and then one per output, in the order of the manifest. The elements of
a matrix are contiguous and in row-major order. The pointers of one call never
overlap, the outputs are zero before the call, and the body may write to its
inputs: they are copies. A returned value is ignored.

``vectors.json`` holds test cases for :meth:`ExternalPack.check`::

    {"schema": 1,
     "tolerances": {"y": {"absolute": 0.0, "relative": 1e-15}},
     "cases": [{"inputs": {"a": 2.0, "x": 3.0, "b": 1.0}, "outputs": {"y": 7.0}}]}

A matrix is a list of rows. ``NaN``, ``Infinity`` and ``-Infinity`` are allowed
for floating-point numbers.

One C++ source can give the bodies of all targets::

    extern "C" void nwx_demo_affine_v1_f64(double *a, double *x, double *b, double *y) {
        *y = *a * *x + *b;
    }

    clang++ -O2 -ffp-contract=off -c -emit-llvm -target x86_64-unknown-linux-gnu body.cpp -o x64.bc
    clang++ -O2 -ffp-contract=off -c -emit-llvm -target aarch64-unknown-linux-gnu body.cpp -o arm64.bc
    clang++ -O2 -ffp-contract=off -c -emit-llvm -target nvptx64-nvidia-cuda body.cpp -o cuda.bc

``llvm`` in the manifest is the major version of the LLVM of this Clang. It must
not be greater than that of the engine. The version that Apple's Clang prints is
not that of its LLVM. The headers of another processor or system are often not
installed; a body can do without them and declare what it calls, such as
``extern "C" double exp(double);``. :func:`load_pack` says which functions it may
call, how a body for CUDA gets exp and the like, and how a body is rounded.

The checks guard against mistakes. They are no sandbox: a body runs with all
rights of the process, and one that leaves its variables or does not return can
still corrupt or stop it. Load packs from trusted sources only.
"""

import gc as _gc
import hashlib as _hashlib
import json as _json
import math as _math
import os as _os
import re as _re
import threading as _threading
import weakref as _weakref
from dataclasses import dataclass as _dataclass

import numpy as _np

from taichi._lib import core as _ti_core
from taichi.lang import impl as _impl
from taichi.lang import ops as _ops
from taichi.lang import runtime_ops as _runtime_ops
from taichi.lang.enums import AutodiffMode as _AutodiffMode
from taichi.lang.exception import TaichiRuntimeError as _TaichiRuntimeError
from taichi.lang.exception import TaichiSyntaxError as _TaichiSyntaxError
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.lang.expr import make_constant_expr as _make_constant_expr
from taichi.lang.expr import make_expr_group as _make_expr_group
from taichi.lang.kernel_impl import kernel as _kernel
from taichi.lang.matrix import make_matrix_with_shape as _make_matrix_with_shape
from taichi.lang.util import is_matrix_class as _is_matrix_class
from taichi.lang.util import python_scope as _python_scope
from taichi.lang.util import to_numpy_type as _to_numpy_type
from taichi.types import primitive_types as _primitive_types
from taichi.types.ndarray_type import NdarrayType as _NdarrayType

_MANIFEST = "pack.json"
_SCHEMA = 1
_SYMBOL_PREFIX = "nwx_"
_TYPES = {name: getattr(_primitive_types, name) for name in ("f32", "f64", "i32", "i64", "u32", "u64")}
_ARCHS = {"x64": _ti_core.Arch.x64, "arm64": _ti_core.Arch.arm64, "cuda": _ti_core.Arch.cuda}

# The C functions that a body for the CPU may call. The process provides them.
# Left out are functions with a state, such as lgamma, which sets signgem.
_LIBM = frozenset(
    name + suffix
    for name in (
        "acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh erf erfc exp exp2 expm1 fabs fdim floor "
        "fma fmax fmin fmod frexp hypot ilogb ldexp llrint llround log log10 log1p log2 logb lrint lround modf "
        "nearbyint nextafter pow remainder rint round scalbn sin sinh sqrt tan tanh tgamma trunc"
    ).split()
    for suffix in ("", "f")
)
# LLVM intrinsics that no body may use, and why.
_REFUSED_INTRINSICS = tuple(
    (_re.compile(pattern), reason)
    for pattern, reason in (
        (r"llvm\.(coro|call\.preallocated)\.", "which allocates memory"),
        (
            r"llvm\.(.*\.)?([lms]?fence|membar|atomic)\b|llvm\.x86\.(a(add|and|or|xor)|cmpccxadd)\d"
            r"|llvm\.nvvm\.(.*\.)?(m?barrier\d*|bar|vote|match|shfl)\b"
            r"|llvm\.aarch64\.(d[ms]b|isb|clrex|lda?x[rp]|stl?x[rp])\b"
            # Transactions, and waiting for a write of another thread.
            r"|llvm\.x86\.(xbegin|xend|xabort|xtest|(sse3\.)?u?(monitor|mwait)x?|tpause)\b"
            r"|llvm\.aarch64\.t(start|commit|cancel|test)\b",
            "a fence, an atomic operation or a synchronisation of threads",
        ),
        (
            r"llvm\.((re)?set\.(rounding|fpenv|fpmode)|x86\.sse\.(ld|st)mxcsr|aarch64\.[gs]et\.fp[cs]r)\b",
            "which acts on the floating-point environment that later work on the thread shares",
        ),
        (
            r"llvm\.(x86\.(rdrand|rdseed|rdtscp?)|aarch64\.rndr(rs)?|readcyclecounter|readsteadycounter)\b",
            "whose value does not depend on the inputs only",
        ),
    )
)
# How a body for ARM64 reads and writes system registers, such as fpcr, which holds
# the rounding mode, and the counter cntvct_el0. The name of the register is an
# argument, which the list of used functions does not show.
_REGISTER_ACCESS = _re.compile(r"llvm\.(read|write|read_volatile|write_volatile)_register\b")
# NVPTX has no library of functions that LLVM could call, and code generation
# ends the process at an operation that needs one. The list holds the intrinsics
# that need one for some type or are not known to work without.
_NOT_ON_CUDA = _re.compile(
    r"llvm\.(a?(sin|cos|tan)h?|atan2|sincos|sincospi|exp|exp2|exp10|log|log2|log10|pow|powi|ldexp|frexp|modf"
    r"|l?l(round|rint)|canonicalize|get\.(rounding|fpenv|fpmode)|experimental\.constrained)\."
)


@_dataclass(frozen=True)
class Parameter:
    """An input or output of an operation. ``shape`` is empty for a scalar."""

    name: str
    type: str
    shape: tuple

    @property
    def dtype(self):
        return _TYPES[self.type]

    @property
    def is_real(self):
        return self.type.startswith("f")

    @property
    def size(self):
        return _math.prod(self.shape)

    def __str__(self):
        return _describe(self.type, self.shape)


@_dataclass(frozen=True)
class _Target:
    file: str
    llvm: int
    # Major and minor, or None on the CPU.
    min_compute_capability: tuple
    # None if this engine cannot read the bitcode because its LLVM is older, or
    # if the body was refused.
    bitcode: object
    # The external symbols that the bitcode defines.
    symbols: frozenset
    # Why the body was refused, or None. No exception, which would keep the pack
    # alive through its traceback.
    refusal: str


class _BodyRefused(Exception):
    """The body of one target breaks a rule or is no bitcode for that target."""


@_dataclass(frozen=True)
class OutputCheck:
    """The entry of one output that is worst against its tolerance, over all test cases.

    ``error`` is its absolute error and ``allowed`` is the absolute tolerance
    plus the relative one times the expected value.
    """

    name: str
    error: float
    allowed: float
    case: int

    @property
    def passed(self):
        return self.error <= self.allowed


@_dataclass(frozen=True)
class PackCheck:
    """The result of :meth:`ExternalPack.check`: the arch, the number of test cases and one entry per output."""

    arch: str
    cases: int
    outputs: tuple

    @property
    def passed(self):
        return all(output.passed for output in self.outputs)


def _describe(type_name, shape):
    if not shape:
        return type_name
    kind = "vector" if len(shape) == 1 else "matrix"
    return f"{'x'.join(map(str, shape))} {kind} of {type_name}"


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _fits(parameter, value):
    """Whether the Python number ``value`` is in the range of the type of ``parameter``."""
    limits = (_np.finfo if parameter.is_real else _np.iinfo)(_to_numpy_type(parameter.dtype))
    if parameter.is_real:
        return not _math.isfinite(value) or float(limits.min) <= value <= float(limits.max)
    return limits.min <= value <= limits.max


def _parse(content, what, fail):
    def unique(pairs):
        names = [name for name, _ in pairs]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"the key {name!r} is repeated")
        return dict(pairs)

    try:
        return _json.loads(content.decode("utf-8"), object_pairs_hook=unique)
    except (ValueError, RecursionError) as e:
        fail(f"{what} is not valid JSON: {e}")


def _check_keys(value, what, required, fail, optional=()):
    """Refuse a ``value`` that is no JSON object with the keys ``required`` and maybe ``optional``."""
    if not isinstance(value, dict):
        fail(f"{what} must be a JSON object")
    for key in value:
        if key not in required and key not in optional:
            fail(f"{what} has the unknown key {key!r}")
    for key in required:
        if key not in value:
            fail(f"{what} lacks the key {key!r}")


def _read_file(folder, relative, what, fail):
    """The bytes of a file, whose path is relative to ``folder`` and does not go up."""
    if not isinstance(relative, str) or not relative:
        fail(f"the file of {what} must be a path")
    if _os.path.isabs(relative) or ".." in _re.split(r"[/\\]", relative):
        fail(f"the path {relative!r} of {what} must be relative and without '..'")
    path = _os.path.join(folder, relative)
    if not _os.path.isfile(path):
        fail(f"the file {relative!r} of {what} does not exist")
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        fail(f"the file {relative!r} of {what} cannot be read: {e}")


def _read_checked(folder, entry, what, fail):
    """The bytes of the file of ``entry``, if they have the SHA-256 of ``entry``."""
    expected = entry["sha256"]
    if not isinstance(expected, str) or not _re.fullmatch("[0-9a-f]{64}", expected):
        fail(f"the sha256 of {what} must be 64 lower-case hexadecimal digits")
    content = _read_file(folder, entry["file"], what, fail)
    found = _hashlib.sha256(content).hexdigest()
    if found != expected:
        fail(f"the file {entry['file']!r} of {what} has the SHA-256 {found}, the manifest names {expected}")
    return content


def _read_parameters(entries, what, fail):
    if not isinstance(entries, list):
        fail(f"{what} must be a list")
    result = []
    for i, entry in enumerate(entries):
        where = f"{what}[{i}]"
        _check_keys(entry, where, ("name", "type"), fail, optional=("shape",))
        name, type_name, shape = entry["name"], entry["type"], entry.get("shape", [])
        if not isinstance(name, str) or not name.isidentifier():
            fail(f"the name of {where} must be an identifier")
        if not isinstance(type_name, str) or type_name not in _TYPES:
            fail(f"the type of {where} must be one of {', '.join(_TYPES)}, not {type_name!r}")
        if "shape" in entry and not (
            isinstance(shape, list) and len(shape) in (1, 2) and all(_is_int(n) and n > 0 for n in shape)
        ):
            fail(f"the shape of {where} must be [n] or [n, m] with positive integers; a scalar has no shape")
        result.append(Parameter(name, type_name, tuple(shape)))
    return tuple(result)


def _engine_llvm():
    """The major version of the engine's LLVM, 0 for a build without LLVM."""
    match = _re.match(r"\d+", _ti_core.get_llvm_target_support())
    return int(match.group()) if match else 0


def _check_body(bitcode, arch, symbol, parameters, fail):
    """Refuse a body that breaks the rules for packs. Returns the external symbols that it defines."""
    contents = bitcode.contents()
    error = bitcode.call_error("the body", symbol, [p.type for p in parameters])
    if error:
        fail(error)
    symbols = contents["symbols"]
    if symbol not in symbols:
        fail(f"{symbol} is an inline or weak function")
    for name in symbols:
        if not name.startswith(_SYMBOL_PREFIX):
            fail(f"it defines the external symbol {name}: make it static or let its name begin with {_SYMBOL_PREFIX}")
    for key, reason in (
        ("variadic", "has a variable number of arguments in"),
        ("mutable_globals", "has global variables that can change or are thread-local"),
        ("inline_assembly", "has inline assembly in"),
        ("indirect_calls", "calls a function through a pointer in"),
        ("atomics", "has a fence or an atomic operation in"),
    ):
        if contents[key]:
            fail(f"it {reason}: {', '.join(contents[key])}")
    for name in contents["undefined"]:
        if name.startswith("llvm."):
            for pattern, reason in _REFUSED_INTRINSICS:
                if pattern.match(name):
                    fail(f"it uses {name}, {reason}")
            if arch == "arm64" and _REGISTER_ACCESS.match(name):
                fail(f"it uses {name}, which accesses a system register, such as the floating-point control register")
            if arch == "cuda" and _NOT_ON_CUDA.match(name):
                fail(
                    f"it uses {name}, for which LLVM has no code on CUDA or none that is known to work: call the "
                    "function of libdevice and link the body with it, see load_pack"
                )
        elif name not in (("__nvvm_reflect",) if arch == "cuda" else _LIBM):
            allowed = "LLVM intrinsics" if arch == "cuda" else "LLVM intrinsics and the functions of libm"
            fail(f"it uses {name} without defining it; only {allowed} are allowed")
    return frozenset(symbols)


def _read_entries(parameter, value, what, fail):
    """The numbers of a JSON ``value`` for ``parameter`` in row-major order."""

    def refuse():
        fail(f"{what} must be a {parameter}")

    rows = [value]
    for extent in parameter.shape:
        if any(not isinstance(row, list) or len(row) != extent for row in rows):
            refuse()
        rows = [entry for row in rows for entry in row]
    for entry in rows:
        # JSON writers may leave out the point of a whole floating-point number.
        is_whole = _is_int(entry) and (not parameter.is_real or abs(entry) <= 2**53)
        if not is_whole and not (parameter.is_real and isinstance(entry, float)):
            refuse()
        if not _fits(parameter, entry):
            refuse()
    return rows


def _read_vectors(content, inputs, outputs, fail):
    """The tolerances per output, and a pair of input and output numbers per case."""
    vectors = _parse(content, "the file of the vectors", fail)
    _check_keys(vectors, "the file of the vectors", ("schema", "tolerances", "cases"), fail)
    if not _is_int(vectors["schema"]) or vectors["schema"] != _SCHEMA:
        fail(f"the schema of the vectors must be {_SCHEMA}, not {vectors['schema']!r}")
    tolerances = vectors["tolerances"]
    _check_keys(tolerances, "tolerances", [p.name for p in outputs], fail)
    for name, tolerance in tolerances.items():
        _check_keys(tolerance, f"the tolerance of {name}", ("absolute", "relative"), fail)
        for kind, value in tolerance.items():
            try:
                number = float(value) if _is_int(value) or isinstance(value, float) else _math.nan
            except OverflowError:
                number = _math.inf
            if not 0 <= number < _math.inf:
                fail(f"the {kind} tolerance of {name} must be a finite number that is not negative")
            tolerance[kind] = number
    if not isinstance(vectors["cases"], list) or not vectors["cases"]:
        fail("cases must be a list with at least one test case")
    cases = []
    for i, case in enumerate(vectors["cases"]):
        _check_keys(case, f"case {i}", ("inputs", "outputs"), fail)
        numbers = []
        for key, parameters in (("inputs", inputs), ("outputs", outputs)):
            _check_keys(case[key], f"{key} of case {i}", [p.name for p in parameters], fail)
            numbers.append([_read_entries(p, case[key][p.name], f"{p.name} of case {i}", fail) for p in parameters])
        cases.append(tuple(numbers))
    return tolerances, cases


# The packs that hold their symbols. Weak, so that a pack that nobody refers to
# does not block another one.
_loaded = _weakref.WeakSet()
# Reentrant, because a garbage collection under the lock may run any finalizer.
_loaded_lock = _threading.RLock()


def _find_clash(pack):
    """Why ``pack`` cannot be loaded beside the packs that are alive, or None."""
    for other in list(_loaded):
        for arch, target in pack._targets.items():
            theirs = other._targets.get(arch)
            if not theirs or not target.bitcode or not theirs.bitcode or target.bitcode.hash == theirs.bitcode.hash:
                continue
            shared = sorted(target.symbols & theirs.symbols)
            if shared:
                return (
                    f"it defines {shared[0]} for {arch}, and so does the loaded pack {other.folder} "
                    f"(operation {other.name}) with different content. Call unload() of that pack first or rename the "
                    "symbol"
                )
    return None


class ExternalOperation:
    """The operation of a pack. Call it in a kernel or :func:`taichi.func`.

    ``operation(x, y, ...)`` takes one value per input: an expression of any
    form or a matrix. The element type and shape must be those of the manifest;
    nothing is converted, broadcast or reshaped. It returns the output, or a
    tuple if there are several. The variables of the caller are never changed.

    A Python number, such as a literal or a constant of the enclosing scope, has
    no Taichi type yet. A Python int is accepted for a scalar of an integer type
    that can hold it, and a Python float for f32, where it is rounded to the
    nearest number and must not overflow, and for f64. An int for a
    floating-point input, a float for an integer one and a bool are refused. A
    numpy scalar must have exactly the declared type. The defaults
    ``default_ip`` and ``default_fp`` have no influence. They do act on a local
    variable that is made from a literal and on a matrix of literals or from
    Python scope: these have a Taichi type, which is compared.

    There is no derivative: a kernel that is compiled for automatic
    differentiation cannot call the operation, and neither can a
    :func:`taichi.real_func`.
    """

    def __init__(self, pack):
        self._pack = pack
        # For the error messages of the AST transformer.
        self.__name__ = pack.name

    def __repr__(self):
        return f"<operation {self._pack.name} of pack {self._pack.folder}>"

    @property
    def pack(self):
        return self._pack

    def __call__(self, *values):
        pack = self._pack
        if not _impl.inside_kernel():
            raise pack._error("it is called outside a kernel")
        runtime = _impl.get_runtime()
        if runtime.current_kernel.autodiff_mode != _AutodiffMode.NONE:
            raise pack._error(
                "it has no derivative and cannot be used in a kernel that is compiled for automatic differentiation"
            )
        if not isinstance(runtime.compiling_callable, _ti_core.Kernel):
            raise pack._error("it cannot be called in a ti.real_func. Use ti.func")
        bitcode = pack._usable_bitcode()
        if len(values) != len(pack.inputs):
            names = ", ".join(p.name for p in pack.inputs)
            raise pack._error(f"{len(pack.inputs)} inputs expected ({names}), {len(values)} given", _TaichiTypeError)
        inputs = [self._input(p, value) for p, value in zip(pack.inputs, values)]
        # New variables, which only this call can reach. The stores of zero are
        # needed: a local matrix is not zero by itself, and the cache key of the
        # kernel holds the type of a variable only through what is stored in it.
        variables = [_impl.expr_init(value) for value in inputs]
        outputs = [_impl.expr_init(self._zero(p)) for p in pack.outputs]
        runtime.compiling_callable.ast_builder().insert_external_func_call(
            0,
            "",
            bitcode,
            pack.symbol,
            _make_expr_group(variables + outputs),
            _make_expr_group([]),
            _ti_core.DebugInfo(runtime.get_current_src_info()),
        )
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    @staticmethod
    def _zero(parameter):
        zero = _make_constant_expr(0.0 if parameter.is_real else 0, parameter.dtype)
        if not parameter.shape:
            return zero
        return _make_matrix_with_shape([zero] * parameter.size, list(parameter.shape), parameter.dtype)

    def _input(self, parameter, value):
        """The expression of ``value`` if it fits ``parameter``."""

        def refuse(given):
            raise self._pack._error(f"input {parameter.name} is a {parameter}, {given} given", _TaichiTypeError)

        if isinstance(value, _Expr) or _is_matrix_class(value):
            value = _Expr(value)
            given = value.ptr.get_rvalue_type()
            shape = tuple(given.shape())
            if shape != parameter.shape or given.element_type() != parameter.dtype:
                refuse(_describe(str(given.element_type()), shape))
            return value
        if isinstance(value, _np.generic):
            if value.dtype != _np.dtype(_to_numpy_type(parameter.dtype)):
                refuse(f"a numpy {value.dtype}")
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            refuse(f"a Python {type(value).__name__}")
        if parameter.shape or parameter.is_real != isinstance(value, float):
            refuse(f"the Python number {value!r}")
        if not _fits(parameter, value):
            refuse(f"the Python number {value!r}")
        return _make_constant_expr(value, parameter.dtype)


class ExternalPack:
    """A loaded pack. Make one with :func:`load_pack`.

    ``operation`` is its :class:`ExternalOperation`. ``folder``, ``name``,
    ``version``, ``symbol``, ``inputs`` and ``outputs`` are those of the
    manifest. The files are read once; later changes have no effect.
    """

    def __init__(self, folder):
        self.folder = _os.fspath(folder)
        self.name = None
        if not _os.path.isdir(self.folder):
            self._fail("the folder does not exist")
        manifest = _parse(_read_file(self.folder, _MANIFEST, "the manifest", self._fail), _MANIFEST, self._fail)
        # The name first, because all other messages contain it.
        name = manifest.get("operation") if isinstance(manifest, dict) else None
        if isinstance(name, str) and _re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*", name, _re.ASCII):
            self.name = name
        # A manifest of another schema may have other keys.
        schema = manifest.get("schema") if isinstance(manifest, dict) else None
        if not _is_int(schema) or schema != _SCHEMA:
            self._fail(f"the schema of {_MANIFEST} must be {_SCHEMA}, not {schema!r}")
        _check_keys(
            manifest,
            _MANIFEST,
            ("schema", "operation", "version", "symbol", "inputs", "outputs", "autodiff", "targets", "vectors"),
            self._fail,
        )
        if self.name is None:
            self._fail("operation must be a name such as demo.affine")
        self.version = manifest["version"]
        if not _is_int(self.version) or self.version < 1:
            self._fail("version must be a positive integer")
        self.symbol = manifest["symbol"]
        if not isinstance(self.symbol, str) or not _re.fullmatch(_SYMBOL_PREFIX + r"\w+", self.symbol, _re.ASCII):
            self._fail(f"symbol must be a C identifier that begins with {_SYMBOL_PREFIX}")
        self.inputs = _read_parameters(manifest["inputs"], "inputs", self._fail)
        self.outputs = _read_parameters(manifest["outputs"], "outputs", self._fail)
        if not self.outputs:
            self._fail("outputs must not be empty")
        names = [p.name for p in self.inputs + self.outputs]
        for name in names:
            if names.count(name) > 1:
                self._fail(f"the name {name} is used for more than one input or output")
        if manifest["autodiff"] != "unsupported":
            self._fail('autodiff must be "unsupported"')
        _check_keys(manifest["vectors"], "vectors", ("file", "sha256"), self._fail)
        content = _read_checked(self.folder, manifest["vectors"], "the vectors", self._fail)
        self._tolerances, self._cases = _read_vectors(content, self.inputs, self.outputs, self._fail)
        targets = manifest["targets"]
        _check_keys(targets, "targets", (), self._fail, optional=_ARCHS)
        if not targets:
            self._fail("targets must not be empty")
        # Before any bitcode is parsed, so that a wrong manifest is reported first.
        contents = {arch: self._read_target(arch, entry) for arch, entry in targets.items()}
        self._targets = {arch: self._make_target(arch, targets[arch], contents[arch]) for arch in targets}
        # A refused body is an error when its target is used, and here if no other target is left.
        refusals = [target.refusal for target in self._targets.values() if target.refusal]
        if refusals and all(target.bitcode is None for target in self._targets.values()):
            self._fail(refusals[0])

    def __repr__(self):
        return f"<pack {self.folder}: operation {self.name}, version {self.version}>"

    def _error(self, reason, kind=_TaichiSyntaxError):
        operation = f", operation {self.name}" if self.name else ""
        return kind(f"Pack {self.folder}{operation}: {reason}")

    def _fail(self, reason):
        raise self._error(reason) from None

    def _read_target(self, arch, entry):
        """Check the manifest's ``entry`` for ``arch`` and return the bytes of its file."""
        what = f"target {arch}"
        extra = ("min_compute_capability",) if arch == "cuda" else ()
        _check_keys(entry, what, ("file", "sha256", "llvm") + extra, self._fail)
        if not _is_int(entry["llvm"]) or entry["llvm"] < 1:
            self._fail(f"llvm of {what} must be the major version of LLVM")
        if extra:
            capability = entry["min_compute_capability"]
            if (
                not isinstance(capability, list)
                or len(capability) != 2
                or not all(_is_int(n) for n in capability)
                or capability[0] < 1
                or not 0 <= capability[1] <= 9
            ):
                self._fail(f"min_compute_capability of {what} must be [major, minor], such as [8, 0]")
        return _read_checked(self.folder, entry, what, self._fail)

    def _make_target(self, arch, entry, content):
        bitcode, symbols, refusal = None, frozenset(), None
        if entry["llvm"] <= _engine_llvm():

            def fail(reason):
                raise _BodyRefused(f"target {arch} ({entry['file']}): {reason}")

            try:
                try:
                    name = f"the body of {self.name} in {_os.path.join(self.folder, entry['file'])}"
                    loaded = _ti_core.ExternalBitcode.load(content, name, _ARCHS[arch])
                except Exception as e:
                    fail(str(e))
                symbols = _check_body(loaded, arch, self.symbol, self.inputs + self.outputs, fail)
                bitcode = loaded
            except _BodyRefused as e:
                refusal = str(e)
        capability = entry.get("min_compute_capability")
        return _Target(entry["file"], entry["llvm"], capability and tuple(capability), bitcode, symbols, refusal)

    def _usable_bitcode(self):
        """The bitcode for the present arch, or an error if there is none that the engine and the device can use."""
        if _impl.get_runtime().prog is None:
            raise self._error("call ti.init() first", _TaichiRuntimeError)
        arch = _ti_core.arch_name(_impl.current_cfg().arch)
        target = self._targets.get(arch)
        if target is None:
            self._fail(f"it has no target for the present arch {arch}, only for {', '.join(self._targets)}")
        if target.refusal:
            self._fail(target.refusal)
        if target.bitcode is None:
            self._fail(f"target {arch} is bitcode of LLVM {target.llvm}, and this engine has LLVM {_engine_llvm()}")
        if target.min_compute_capability:
            major, minor = target.min_compute_capability
            # The capability that the engine generates code for: that of the
            # device or a lower one that TI_NW_CUDA_TARGET names.
            present = _ti_core.query_int64("cuda_emitted_compute_capability")
            if present < major * 10 + minor:
                self._fail(
                    f"target {arch} needs compute capability {major}.{minor}, and code is generated for "
                    f"{present // 10}.{present % 10}"
                )
        return target.bitcode

    @property
    def operation(self):
        # Made anew, because a reference from here to the operation, which
        # refers to this pack, would delay the release of both.
        return ExternalOperation(self)

    @_python_scope
    def prepare(self):
        """Raise an error if the operation cannot be used on the present arch and device.

        The first call in a kernel makes the same check.
        """
        self._usable_bitcode()

    @_python_scope
    def unload(self):
        """Free the symbols of this pack, so that another version of it can be loaded.

        The pack, its operation and all kernels that call it keep working, with
        the old body: loading another version changes no kernel that was made
        with this one. One program can then mix the results of two versions. To
        avoid it, make the kernels again with the operation of the new pack.

        If a kernel calls this operation and one of another pack with the same symbol
        in one parallel loop or serial part, compiling it is an error. A pack
        that nothing refers to frees its symbols without this call, but Taichi
        keeps every kernel, and with it the pack that it names, until the
        process ends.
        """
        with _loaded_lock:
            _loaded.discard(self)

    @_python_scope
    def check(self):
        """Run the test vectors on the present arch and return a :class:`PackCheck`.

        A result outside its tolerance is reported in the return value,
        ``passed`` and ``outputs``, and is no exception.
        """
        self._usable_bitcode()
        found = _run_cases(self)
        reports = []
        for i, parameter in enumerate(self.outputs):
            tolerance = self._tolerances[parameter.name]
            worst = None
            for case, (_, expected) in enumerate(self._cases):
                # Rounded to the declared type, as the body can give no other value.
                numbers = _np.array(expected[i], dtype=_to_numpy_type(parameter.dtype)).tolist()
                for value, target in zip(found[case][i], numbers):
                    error, allowed = _compare(value, target, tolerance)
                    if worst is None or error - allowed > worst.error - worst.allowed:
                        worst = OutputCheck(parameter.name, error, allowed, case)
            reports.append(worst)
        return PackCheck(_ti_core.arch_name(_impl.current_cfg().arch), len(self._cases), tuple(reports))


def _compare(value, expected, tolerance):
    """The error of ``value`` and the error that is allowed."""
    allowed = float(tolerance["absolute"])
    if _math.isfinite(expected):
        allowed += tolerance["relative"] * abs(expected)
    if value == expected or (value != value and expected != expected):
        return 0.0, allowed
    if not _math.isfinite(value) or not _math.isfinite(expected):
        return _math.inf, allowed
    # The difference of integers is exact.
    return float(abs(value - expected)), allowed


class _CaseBody:
    """What the kernel of :func:`_make_case_kernel` does for one test case.

    Every case has a row in two arrays, one of f64 and one of i64, which hold the
    numbers of all inputs and then of all outputs without loss.
    """

    __name__ = "case"

    def __init__(self, pack):
        self.operation = pack.operation

    @staticmethod
    def places(parameters):
        """For each parameter whether it is in the array of f64, and its first column."""
        used = {True: 0, False: 0}
        result = []
        for parameter in parameters:
            result.append((parameter.is_real, used[parameter.is_real]))
            used[parameter.is_real] += parameter.size
        return result, used

    def __call__(self, case, reals, integers):
        pack = self.operation.pack
        places, _ = self.places(pack.inputs + pack.outputs)

        def entry(place, i):
            is_real, first = place
            return _impl.subscript(None, reals if is_real else integers, case, first + i)

        values = []
        for parameter, place in zip(pack.inputs, places):
            numbers = [_ops.cast(entry(place, i), parameter.dtype) for i in range(parameter.size)]
            if parameter.shape:
                values.append(_make_matrix_with_shape(numbers, list(parameter.shape), parameter.dtype))
            else:
                values.append(numbers[0])
        results = self.operation(*values)
        if len(pack.outputs) == 1:
            results = (results,)
        for parameter, place, result in zip(pack.outputs, places[len(pack.inputs) :], results):
            for i in range(parameter.size):
                number = result
                if parameter.shape:
                    index = [int(n) for n in _np.unravel_index(i, parameter.shape)]
                    number = _impl.subscript(None, result, *index)
                stored = _primitive_types.f64 if parameter.is_real else _primitive_types.i64
                entry(place, i)._assign(_ops.cast(number, stored))


def _make_case_kernel(body):
    @_kernel
    def run_cases(
        reals: _NdarrayType(dtype=_primitive_types.f64, ndim=2),
        integers: _NdarrayType(dtype=_primitive_types.i64, ndim=2),
    ):
        for case in range(reals.shape[0]):
            body(case, reals, integers)

    return run_cases


def _run_cases(pack):
    """The numbers of every output for every test case."""
    parameters = pack.inputs + pack.outputs
    places, used = _CaseBody.places(parameters)
    # At least one column: a kernel takes no empty array.
    arrays = {
        True: _np.zeros((len(pack._cases), max(1, used[True])), dtype=_np.float64),
        False: _np.zeros((len(pack._cases), max(1, used[False])), dtype=_np.int64),
    }
    for row, (inputs, _) in enumerate(pack._cases):
        for parameter, (is_real, first), numbers in zip(pack.inputs, places, inputs):
            # Through the declared type: f32 is rounded, and u64 keeps its bits.
            values = _np.array(numbers, dtype=_to_numpy_type(parameter.dtype))
            arrays[is_real][row, first : first + parameter.size] = values.astype(arrays[is_real].dtype)
    body = _CaseBody(pack)
    try:
        _make_case_kernel(body)(arrays[True], arrays[False])
        _runtime_ops.sync()
    finally:
        # Taichi keeps the kernel, which must not keep the pack.
        body.operation = None
    result = []
    for row in range(len(pack._cases)):
        numbers = []
        for parameter, (is_real, first) in list(zip(parameters, places))[len(pack.inputs) :]:
            values = arrays[is_real][row, first : first + parameter.size]
            numbers.append(values.astype(_to_numpy_type(parameter.dtype)).tolist())
        result.append(numbers)
    return result


def load_pack(folder):
    """Load the pack in ``folder`` and return an :class:`ExternalPack`. Experimental.

    It can be called before or after :func:`taichi.init`. The manifest and the
    SHA-256 of all files are checked at once, for every target. What was checked
    is kept and used; the files are not read again. Whether the pack fits the
    present arch and device is checked by :meth:`ExternalPack.prepare` and by the
    first call in a kernel.

    The body of every target is checked at once too. One that breaks a rule does
    not stop the pack on the other targets: the reason is reported when its
    target is used, or here if the pack has no other usable target. So test a
    pack on every arch that it is made for. A target for an LLVM newer than that
    of the engine cannot be read; its body is not checked, and using it is an
    error.

    The rules for a body, which are read from its bitcode:

    - ``symbol`` is defined there and takes as many pointers as the manifest has
      inputs and outputs. Where the code shows the type behind a pointer, it
      fits the manifest. Shapes are not visible in bitcode and are not checked.
    - No function in it has a variable number of arguments.
    - Every external symbol that it defines begins with ``nwx_``.
    - No global variables that can change, no thread-local ones and none that are
      initialised by code at program start.
    - No inline assembly, no calls through pointers, no fences, no atomic
      operations and no transactions.
    - No use of undefined functions or variables except the functions of libm on
      the CPU, ``__nvvm_reflect`` on CUDA, and LLVM intrinsics. Intrinsics that
      allocate memory, synchronise threads, act on the floating-point environment
      or read a clock or random numbers are refused, on ARM64 also those that
      access a system register, and on CUDA also those for which LLVM has no
      code there, such as exp, sin, pow and ldexp.

    These rules guard against mistakes and are no sandbox.

    The target arm64 serves Linux and macOS with one file. Clang for macOS can
    replace code by calls of functions that Linux lacks, for example a loop that
    stores one number by ``memset_pattern16``. Such a body is refused on both
    systems. Clang does not do so with ``-target aarch64-unknown-linux-gnu``.

    ``a * b + c`` in a body can be rounded once (a fused multiply-add) where a
    kernel rounds it twice, so the last bits can differ. With Clang's default it
    is on ARM64, and on x86-64 it can be. Compiled with ``-ffp-contract=off``, the
    body is rounded like the kernel. On CUDA ``fast_math`` decides for both; see
    :class:`~taichi.lang.source_builder.SourceBuilder`.

    A body for CUDA gets exp and the like from libdevice, which must be linked
    into it before it is packed. The body declares and calls the function with
    its name there, ``extern "C" double __nv_exp(double);``, and the file is
    ``_lib/runtime/slim_libdevice.10.bc`` of the installed ``taichi`` package::

        clang++ -O2 -c -emit-llvm -target nvptx64-nvidia-cuda body.cpp -o body.bc
        llvm-link body.bc --internalize --only-needed slim_libdevice.10.bc -o linked.bc
        opt -passes=globaldce linked.bc -o cuda.bc

    libdevice asks ``__nvvm_reflect`` how to treat denormal numbers. The engine
    answers for the kernel as a whole, so the body then agrees with ``ti.exp``.
    The pipelines ``-O1`` to ``-O3`` of opt may answer earlier and otherwise.

    Two packs that define one external symbol for one arch with different content
    cannot be loaded at the same time; see :meth:`ExternalPack.unload`.

    All errors are :class:`~taichi.TaichiSyntaxError` or, for wrong arguments of
    a call, :class:`~taichi.TaichiTypeError`, and name the pack, the operation
    and the reason. Using a pack in Python scope before :func:`taichi.init` is a
    :class:`~taichi.TaichiRuntimeError`.
    """
    pack = ExternalPack(folder)
    with _loaded_lock:
        if _find_clash(pack):
            # The other pack may be garbage that is a part of a cycle.
            _gc.collect()
            reason = _find_clash(pack)
            if reason:
                pack._fail(reason)
        _loaded.add(pack)
    return pack


__all__ = ["load_pack"]
