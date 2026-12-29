# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""cuDSS 1.0 backend for fixed-pattern direct solves."""

import atexit
import ctypes as ct
import importlib.util
import os
import threading
import weakref
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

from taichi.lang import impl
from taichi.lang.exception import TaichiRuntimeError
from taichi.nw import _status as st
from taichi.nw._direct import _address

_LIBRARY_ENV = "TI_CUDSS_LIBRARY"
_SONAME = "libcudss.so.1"
_CU13_PATH = "cu13/lib/" + _SONAME
_DEPENDENCIES = ("libcublas.so.13", "libnvrtc.so.13")
_REQUIRED_VERSION = (1, 0)
_DRIVER = "libcuda.so.1"
_REQUIRED_MAJOR, _REQUIRED_MINOR = _REQUIRED_VERSION
_VERSION_PREFIX = f"{_REQUIRED_MAJOR}.{_REQUIRED_MINOR}"
_PIP_HINT = f"nvidia-cudss-cu13>={_VERSION_PREFIX},<{_REQUIRED_MAJOR}.{_REQUIRED_MINOR + 1}"
# NVIDIA's host threading layer, shipped beside libcudss.so.1 in the wheel; it needs libgomp.so.1.
_THREADING_ENV = "TI_CUDSS_THREADING_LIBRARY"
_NVIDIA_THREADING_ENV = "CUDSS_THREADING_LIB"
_THREADING_SONAME = "libcudss_mtlayer_gomp.so.1"

_IR_STEPS = 1
_ENUM = {
    "CUDSS_CONFIG_IR_N_STEPS": 5,
    "CUDSS_CONFIG_HOST_NTHREADS": 14,
    "CUDSS_DATA_INFO": 0,
    "CUDSS_DATA_LU_NNZ": 1,
    "CUDSS_DATA_NPIVOTS": 2,
    "CUDSS_DATA_INERTIA": 3,
    "CUDSS_DATA_COMM_DEVICE": 11,
    "CUDSS_DATA_COMM_HOST": 12,
    "CUDSS_PHASE_ANALYSIS": 3,
    "CUDSS_PHASE_FACTORIZATION": 4,
    "CUDSS_PHASE_REFACTORIZATION": 8,
    "CUDSS_PHASE_SOLVE": 1008,
    "CUDSS_STATUS_IR_FAILED": 7,
    "CUDSS_MTYPE_GENERAL": 0,
    "CUDSS_MTYPE_SYMMETRIC": 1,
    "CUDSS_MVIEW_FULL": 0,
    "CUDSS_BASE_ZERO": 0,
    "CUDSS_LAYOUT_COL_MAJOR": 0,
}
# CUDA library_types.h
_R64F, _R32I = 1, 10
_MAJOR, _MINOR, _PATCH = 0, 1, 2

_P, _I, _L, _Z = ct.c_void_p, ct.c_int, ct.c_int64, ct.c_size_t
_OUT = ct.POINTER(_P)
_SIGNATURES = {
    "cudssGetProperty": (_I, ct.POINTER(_I)),
    "cudssCreate": (_OUT,),
    "cudssDestroy": (_P,),
    "cudssSetStream": (_P, _P),
    "cudssConfigCreate": (_OUT,),
    "cudssConfigDestroy": (_P,),
    "cudssConfigSet": (_P, _I, _P, _Z),
    "cudssDataCreate": (_P, _OUT),
    "cudssDataDestroy": (_P, _P),
    "cudssDataSet": (_P, _P, _I, _P, _Z),
    "cudssDataGet": (_P, _P, _I, _P, _Z, ct.POINTER(_Z)),
    "cudssMatrixCreateCsr": (_OUT, _L, _L, _L, _P, _P, _P, _P, _I, _I, _I, _I, _I, _I),
    "cudssMatrixCreateDn": (_OUT, _L, _L, _L, _P, _I, _I),
    "cudssMatrixSetValues": (_P, _P),
    "cudssMatrixDestroy": (_P,),
    "cudssExecute": (_P, _I, _P, _P, _P, _P, _P),
}
# Bound only for a solver on several processes.
_DISTRIBUTED_SIGNATURES = {
    "cudssSetCommLayer": (_P, ct.c_char_p),
    "cudssMatrixSetDistributionRow1d": (_P, _L, _L),
}
# Bound only for a solver with host threads.
_THREADING_SIGNATURES = {
    "cudssSetThreadingLayer": (_P, ct.c_char_p),
}


def _bind(lib, signatures):
    for name, args in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, _I


def _bind_symbols(lib, signatures, path):
    try:
        _bind(lib, signatures)
    except AttributeError as exc:
        raise TaichiRuntimeError(f"Missing cuDSS symbol in {path}: {exc}") from exc


def _call(fn, *args):
    code = fn(*args)
    if code:
        raise TaichiRuntimeError(f"{fn.__name__} returned status {code}")


def _candidates(override):
    if override is not None:
        yield override
        return
    spec = importlib.util.find_spec("nvidia")
    if spec:
        for root in spec.submodule_search_locations or ():
            yield str(Path(root) / _CU13_PATH)
    yield _SONAME


def _open(path):
    if not path:
        raise OSError(f"empty {_LIBRARY_ENV}")
    try:
        return ct.CDLL(path, mode=ct.RTLD_LOCAL)
    except OSError:
        if not os.path.dirname(path) or not os.path.isfile(path):
            raise
    deps = []
    for name in _DEPENDENCIES:
        local = str(Path(path).with_name(name))
        if os.path.isfile(local):
            try:
                deps.append(ct.CDLL(local, mode=ct.RTLD_LOCAL))
                continue
            except OSError:
                pass
        deps.append(ct.CDLL(name, mode=ct.RTLD_LOCAL))
    lib = ct.CDLL(path, mode=ct.RTLD_LOCAL)
    lib._dependencies = deps
    return lib


def _load():
    return _load_library(os.getenv(_LIBRARY_ENV))


@lru_cache(maxsize=1)
def _load_library(override):
    errors = []
    for path in _candidates(override):
        try:
            lib = _open(path)
        except OSError as exc:
            errors.append(f"{path} ({exc})")
            continue
        _bind_symbols(lib, _SIGNATURES, path)
        version = []
        for prop in (_MAJOR, _MINOR, _PATCH):
            value = _I()
            _call(lib.cudssGetProperty, prop, ct.byref(value))
            version.append(value.value)
        if tuple(version[:2]) != _REQUIRED_VERSION:
            raise TaichiRuntimeError(f"Expected cuDSS {_VERSION_PREFIX}.x, found {tuple(version)} in {path}")
        return lib, tuple(version), path
    raise TaichiRuntimeError(
        f"Cannot load cuDSS for CUDA. Run pip install '{_PIP_HINT}' or set {_LIBRARY_ENV}. "
        + " ".join(errors)
    )


def _threading_layer(cudss_path):
    """Return the threading layer's file name, as cuDSS will open it, after loading it.

    TI_CUDSS_THREADING_LIBRARY, else CUDSS_THREADING_LIB, names the only
    candidate. Otherwise the layer beside the loaded libcudss.so.1 is tried,
    then the system loader. A name with a directory part is made absolute
    against the current directory, so cuDSS opens the file loaded here. Each
    call loads again; nothing is cached. A missing or unloadable layer raises.
    """
    override = os.getenv(_THREADING_ENV)
    variable = _THREADING_ENV
    if override is None:
        override, variable = os.getenv(_NVIDIA_THREADING_ENV), _NVIDIA_THREADING_ENV
    if override is not None:
        if not override:
            raise TaichiRuntimeError(f"host_threads: {variable} is empty")
        candidates = [override]
    else:
        variable = None
        candidates = []
        if os.path.dirname(cudss_path):
            candidates.append(str(Path(cudss_path).with_name(_THREADING_SONAME)))
        candidates.append(_THREADING_SONAME)
    errors = []
    for path in candidates:
        # A bare name goes to the loader search, which does not depend on the current directory.
        if os.path.dirname(path):
            path = os.path.abspath(path)
        try:
            # cuDSS opens the layer again by the same name; this load reports a missing libgomp clearly.
            ct.CDLL(path, mode=ct.RTLD_LOCAL)
        except OSError as exc:
            errors.append(f"{path} ({exc})")
            continue
        return path
    where = f"set by {variable}" if variable else f"beside {cudss_path} or on the loader path"
    raise TaichiRuntimeError(
        f"DirectSolver host_threads needs the cuDSS threading layer {_THREADING_SONAME} ({where}) and libgomp.so.1. "
        f"It comes with pip install '{_PIP_HINT}'; {_THREADING_ENV} names another file. " + " ".join(errors)
    )


def _context():
    try:
        driver = ct.CDLL(_DRIVER, mode=ct.RTLD_LOCAL)
        _bind(driver, {"cuCtxGetCurrent": (_OUT,), "cuDevicePrimaryCtxRetain": (_OUT, _I),
                       "cuDevicePrimaryCtxRelease_v2": (_I,)})
    except (OSError, AttributeError) as exc:
        raise TaichiRuntimeError(f"Cannot check CUDA context: {exc}") from exc
    primary = _P()
    _call(driver.cuDevicePrimaryCtxRetain, ct.byref(primary), 0)
    try:
        _check_context(driver, primary)
    finally:
        _call(driver.cuDevicePrimaryCtxRelease_v2, 0)
    return driver, primary


def _check_context(driver, primary):
    current = _P()
    _call(driver.cuCtxGetCurrent, ct.byref(current))
    if not current.value or current.value != primary.value:
        raise TaichiRuntimeError("DirectSolver requires the current CUDA context to be device 0's primary context")


_live = weakref.WeakSet()
_distributed = weakref.WeakSet()


def _release(prog, thread, context, stack):
    from taichi.nw import cuda_stream

    rt = impl.get_runtime()
    if rt.prog is None or prog() is not rt.prog or threading.current_thread() is not thread:
        return
    if cuda_stream() != 0:
        return
    _check_context(*context)
    # Teardown must not materialize pending fields.
    rt.prog.synchronize()
    stack.close()


def close_all():
    with ExitStack() as cleanup:
        for solver in list(_distributed):
            cleanup.callback(solver._abandon)
        for backend in list(_live):
            cleanup.callback(backend.close)


atexit.register(close_all)


class CuDSS:
    def __init__(self, ptr, cols, n, nnz, kind, context, distribution=None, host_threads=None):
        self.distribution = distribution
        self.context = context
        lib, version, path = _load()
        self.lib = lib
        layer = None if host_threads is None else _threading_layer(path)
        self.diag = dict(backend="cudss", cudss_version=version, cudss_path=path, ir_steps=_IR_STEPS,
                         host_threads=host_threads, threading_layer=layer,
                         info=None, npivots=None, inertia=None, lu_nnz=None, factor_bytes=None)
        self.n, self.nnz, self.kind = n, nnz, kind
        self.ptr, self.cols = ptr, cols
        self.matrix = self.x = self.b = None
        self.stack = ExitStack()
        self.release = weakref.finalize(self, _release, weakref.ref(impl.get_runtime().prog),
                                        threading.current_thread(), context, self.stack)
        try:
            self.handle = self._create(lib.cudssCreate, lib.cudssDestroy)
            if distribution:
                _bind_symbols(lib, _DISTRIBUTED_SIGNATURES, path)
                _call(lib.cudssSetCommLayer, self.handle, distribution.path)
            if layer is not None:
                # The layer belongs to the handle and is set before any data object exists.
                _bind_symbols(lib, _THREADING_SIGNATURES, path)
                code = lib.cudssSetThreadingLayer(self.handle, os.fsencode(layer))
                if code:
                    raise TaichiRuntimeError(f"cudssSetThreadingLayer({layer}) returned status {code}")
            _call(lib.cudssSetStream, self.handle, None)
            self.config = self._create(lib.cudssConfigCreate, lib.cudssConfigDestroy, stack=self.stack)
            steps = _I(_IR_STEPS)
            _call(lib.cudssConfigSet, self.config, _ENUM["CUDSS_CONFIG_IR_N_STEPS"], ct.byref(steps), ct.sizeof(steps))
            if layer is not None:
                threads = _I(host_threads)
                _call(lib.cudssConfigSet, self.config, _ENUM["CUDSS_CONFIG_HOST_NTHREADS"], ct.byref(threads),
                      ct.sizeof(threads))
            self.analysis_stack = self.stack.enter_context(ExitStack())
            _live.add(self)
        except BaseException:
            self.close()
            raise

    def _create(self, create, destroy, *args, stack=None):
        obj = _P()
        _call(create, ct.byref(obj), *args)
        (stack or self.stack).callback(_call, destroy, obj)
        return obj

    def guard(self):
        _check_context(*self.context)

    def _execute(self, phase, x=None, b=None):
        code = self.lib.cudssExecute(self.handle, _ENUM[phase], self.config, self.data, self.matrix, x, b)
        if code == _ENUM["CUDSS_STATUS_IR_FAILED"] and x is not None:
            return st.STATUS_INACCURATE
        if code:
            raise TaichiRuntimeError(f"cudssExecute {phase} returned status {code}")
        return st.STATUS_OK

    def drop_analysis(self):
        if self.matrix is not None:
            impl.get_runtime().sync()
            self.analysis_stack.close()
            self.matrix = self.x = self.b = None
        self.clear_factor_diagnostics()

    def clear_factor_diagnostics(self):
        self.diag.update(info=None, npivots=None, inertia=None, lu_nnz=None)

    def analyse(self, values):
        if not self.nnz:
            return st.STATUS_OK
        lib = self.lib
        self.data = _P()
        _call(lib.cudssDataCreate, self.handle, ct.byref(self.data))
        self.analysis_stack.callback(_call, lib.cudssDataDestroy, self.handle, self.data)
        self.matrix = self._create(
            lib.cudssMatrixCreateCsr, lib.cudssMatrixDestroy, self.n, self.n, self.nnz,
            _address(self.ptr), None, _address(self.cols), _address(values), _R32I, _R32I, _R64F,
            _ENUM["CUDSS_MTYPE_" + self.kind.upper()], _ENUM["CUDSS_MVIEW_FULL"], _ENUM["CUDSS_BASE_ZERO"],
            stack=self.analysis_stack,
        )
        if self.distribution:
            d = self.distribution
            d.assign(lib, self.matrix, d.rows)
            for key, address in (("CUDSS_DATA_COMM_HOST", d.host), ("CUDSS_DATA_COMM_DEVICE", d.device)):
                _call(lib.cudssDataSet, self.handle, self.data, _ENUM[key], address, ct.sizeof(_P))
        status = self._execute("CUDSS_PHASE_ANALYSIS")
        impl.get_runtime().sync()
        return status

    def _read(self, key, value):
        written = _Z()
        size = ct.sizeof(value)
        _call(self.lib.cudssDataGet, self.handle, self.data, _ENUM[key], ct.byref(value), size, ct.byref(written))
        if written.value != size:
            raise TaichiRuntimeError(f"{key} returned {written.value} bytes, expected {size}")
        return tuple(value) if isinstance(value, ct.Array) else value.value

    def _factor(self, phase, values):
        if not self.nnz:
            return st.STATUS_SINGULAR
        _call(self.lib.cudssMatrixSetValues, self.matrix, _address(values))
        zero = ct.c_int32()
        _call(self.lib.cudssDataSet, self.handle, self.data, _ENUM["CUDSS_DATA_INFO"], ct.byref(zero), ct.sizeof(zero))
        self._execute(phase)
        impl.get_runtime().sync()
        d = self.diag
        d["info"] = self._read("CUDSS_DATA_INFO", ct.c_int32())
        d["npivots"] = self._read("CUDSS_DATA_NPIVOTS", ct.c_int32())
        d["lu_nnz"] = self._read("CUDSS_DATA_LU_NNZ", _L())
        if self.kind == "symmetric":
            d["inertia"] = self._read("CUDSS_DATA_INERTIA", (ct.c_int32 * 2)())
        return st.STATUS_SINGULAR if d["info"] or d["npivots"] else st.STATUS_OK

    def factorise(self, values):
        return self._factor("CUDSS_PHASE_FACTORIZATION", values)

    def refactorise(self, values):
        return self._factor("CUDSS_PHASE_REFACTORIZATION", values)

    def _dense(self, descriptor, address, rows=None):
        if descriptor is None:
            ld = rows[1] - rows[0] if rows else self.n
            obj = self._create(self.lib.cudssMatrixCreateDn, self.lib.cudssMatrixDestroy,
                                self.n, 1, ld, address, _R64F, _ENUM["CUDSS_LAYOUT_COL_MAJOR"],
                                stack=self.analysis_stack)
            if rows:
                self.distribution.assign(self.lib, obj, rows)
            return obj
        _call(self.lib.cudssMatrixSetValues, descriptor, address)
        return descriptor

    def solve(self, b_address, x_address):
        self.x = self._dense(self.x, x_address)
        self.b = self._dense(self.b, b_address)
        return self._execute("CUDSS_PHASE_SOLVE", self.x, self.b)

    def diagnostics(self):
        return self.diag.copy()

    def close(self):
        _live.discard(self)
        self.release()
        self.ptr = self.cols = None


class Distribution:
    def __init__(self, path, host, device):
        self.path = os.fsencode(path)
        if any(type(p) is not int or p <= 0 or _P(p).value != p for p in (host, device)):
            raise ValueError("comm_host and comm_device must be positive pointer addresses")
        self.host, self.device = host, device
        try:
            self.layer = ct.CDLL(path)
            # Open MPI represents MPI_Comm as a pointer held at the supplied address.
            comm = _P.from_address(host)
            self.rank = self._query("MPI_Comm_rank", comm)
            self.size = self._query("MPI_Comm_size", comm)
        except (OSError, AttributeError) as exc:
            raise TaichiRuntimeError(f"Cannot load cuDSS communication layer {path}: {exc}") from exc

    def _query(self, name, comm):
        result = _I()
        _call(getattr(self.layer, name), comm, ct.byref(result))
        return result.value

    @staticmethod
    def assign(lib, matrix, rows):
        _call(lib.cudssMatrixSetDistributionRow1d, matrix, rows[0], rows[1] - 1)


class DistributedCuDSS(CuDSS):
    def __init__(self, *args):
        self.local = []
        super().__init__(*args)
        _live.discard(self)
        self.release.detach()

    def _create(self, create, destroy, *args, stack=None):
        obj = super()._create(create, destroy, *args, stack=stack)
        if stack is not None:
            self.local.append((destroy, obj))
            stack.callback(self.local.pop)
        return obj

    def solve(self, b_address, x_address):
        self.x = self._dense(self.x, x_address, self.distribution.hull)
        self.b = self._dense(self.b, b_address, self.distribution.rows)
        return self._execute("CUDSS_PHASE_SOLVE", self.x, self.b)
