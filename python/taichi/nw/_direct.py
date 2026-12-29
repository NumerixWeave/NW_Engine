# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Synchronous direct solves on a fixed CSR pattern."""

import ctypes
import math
import operator
import sys
import threading
import time
import warnings
import weakref
from contextlib import contextmanager

import numpy as np

from taichi._lib import core as _ti_core
from taichi.lang import impl
from taichi.lang._ndarray import ScalarNdarray
from taichi.lang.exception import TaichiRuntimeError, TaichiSyntaxError
from taichi.lang.kernel_impl import func, kernel
from taichi.lang.ops import atomic_add, atomic_max, bit_cast, cast
from taichi.nw import _status as st, linalg
from taichi.nw.linalg import FieldLayoutError, _abs_bits, _infinity_bits
from taichi.types.annotations import template
from taichi.types.ndarray_type import NdarrayType as Array
from taichi.types.primitive_types import f32, f64, i32


@func
def _magnitude(x):
    # Map NaNs to infinity so a maximum reduction detects them even under fast math.
    bits = _abs_bits(x, f64)
    return bit_cast(min(bits, _infinity_bits(f64)), f64)


@kernel
def _matrix_norm(ptr: Array(), values: Array(), norms: Array()):
    norms[0] = 0
    norms[1] = 0
    for i in range(ptr.shape[0] - 1):
        total = cast(0, f64)
        for k in range(ptr[i], ptr[i + 1]):
            total += _magnitude(values[k])
        atomic_max(norms[0], total)
        if ptr[i] != ptr[i + 1] and total == 0:
            atomic_add(norms[1], cast(1.0, f64))


@kernel
def _residual(ptr: Array(), cols: Array(), values: Array(), b: Array(), x: Array(), norms: Array(), check: template()):
    norms[0] = 0
    norms[1] = 0
    norms[2] = 0
    for i in range(x.shape[0]):
        atomic_max(norms[1], _magnitude(x[i]))
        if impl.static(check):
            ax = cast(0, f64)
            for k in range(ptr[i], ptr[i + 1]):
                ax += values[k] * x[cols[k]]
            atomic_max(norms[0], _magnitude(b[i] - ax))
            atomic_max(norms[2], _magnitude(b[i]))


_SCATTER = hasattr(_ti_core.dColMajor_EigenSparseMatrix, "set_value_map")


@kernel
def _read_norms(norms: Array()) -> tuple[f64, f64, f64]:
    # Kernel results avoid staging a NumPy output array on the device.
    return norms[0], norms[1], norms[2]


def _address(a):
    if isinstance(a, linalg._FieldView):
        return a.ptr
    return impl.get_runtime().prog.get_ndarray_data_ptr_as_int(a.arr)


def _host_vector(a):
    """Borrow CPU storage for an Eigen call. The caller synchronizes first."""
    return np.ctypeslib.as_array((ctypes.c_double * a.shape[0]).from_address(_address(a)))


def _refresh_csc_values(matrix, ptr, cols, values, slots):
    """Write CSR-ordered values into the f64 column-major Eigen matrix.

    The first call inserts every slot in CSC order, explicit zeros included,
    then copies the matrix, which compresses it. It caches the CSC order and
    each CSR slot's offset in Eigen's value array and, when the binary has
    set_value_map, gives the matrix its own copy of those offsets. Later
    calls scatter ndarrays or borrowed field storage in bulk. Binaries
    missing the corresponding scatter binding set one coefficient per call.
    Returns the matrix, the cache and the path taken, "bulk" or "per_entry".
    """
    if not isinstance(matrix, _ti_core.dColMajor_EigenSparseMatrix):
        raise TaichiRuntimeError("Expected the typed f64 column-major Eigen matrix")
    first = slots is None
    if first:
        order = np.argsort(cols, kind="stable")
        rows = np.repeat(np.arange(len(ptr) - 1, dtype=np.int32), np.diff(ptr))
        # Compressed column-major storage holds the slots in CSC order.
        offsets = np.empty(len(order), np.int32)
        offsets[order] = np.arange(len(order), dtype=np.int32)
        slots = order, rows[order], cols[order], offsets
    order, rows, columns, offsets = slots
    if isinstance(values, ScalarNdarray):
        if not first and _SCATTER:
            runtime = impl.get_runtime()
            runtime.sync()
            matrix.scatter_values(runtime.prog, values.arr)
            return matrix, slots, "bulk"
        data = values.to_numpy()
    else:
        impl.get_runtime().sync()
        data = _host_vector(values)
        if not first and _SCATTER and hasattr(matrix, "scatter_host_values"):
            matrix.scatter_host_values(data)
            return matrix, slots, "bulk"
    for row, col, slot in zip(rows, columns, order):
        matrix.set_element(int(row), int(col), float(data[slot]))
    if first:
        matrix = type(matrix)(matrix)
        if _SCATTER:
            matrix.set_value_map(offsets)
    return matrix, slots, "per_entry"


class _Eigen:
    def __init__(self, ptr, cols):
        self.ptr, self.cols = ptr, cols
        self.matrix = self.solver = self.slots = self.refresh_path = None
        self.singular = np.any(np.diff(ptr) == 0) or np.any(np.bincount(cols, minlength=len(ptr) - 1) == 0)

    def _refresh(self, values):
        self.matrix, self.slots, self.refresh_path = _refresh_csc_values(
            self.matrix, self.ptr, self.cols, values, self.slots)

    def drop_analysis(self):
        self.solver = self.matrix = self.slots = None

    def analyse(self, values):
        if not self.singular:
            n = len(self.ptr) - 1
            self.matrix = impl.get_runtime().prog.create_sparse_matrix(n, n, f64, "col_major")
            # The cached slots belong to the replaced matrix.
            self.slots = None
            self._refresh(values)
            self.solver = _ti_core.make_sparse_solver(f64, "LU", "COLAMD")
            self.solver.analyze_pattern(self.matrix)
        return st.STATUS_OK

    def factorise(self, values):
        if self.singular:
            return st.STATUS_SINGULAR
        self._refresh(values)
        self.solver.factorize(self.matrix)
        return st.STATUS_OK if self.solver.info() else st.STATUS_SINGULAR

    refactorise = factorise

    def solve(self, b, x):
        runtime = impl.get_runtime()
        runtime.sync()
        if isinstance(b, ScalarNdarray) and isinstance(x, ScalarNdarray):
            self.solver.solve_rf(runtime.prog, self.matrix, b.arr, x.arr)
        else:
            _host_vector(x)[:] = self.solver.solve(_host_vector(b))
        return st.STATUS_OK

    def diagnostics(self):
        return {"backend": "eigen", "factor_bytes": None, "inertia": None}

    def close(self):
        self.solver = self.matrix = self.slots = self.ptr = self.cols = None


def _program():
    rt = impl.get_runtime()
    if rt.prog is None:
        raise TaichiRuntimeError("DirectSolver requires a live program")
    if rt.target_tape is not None or rt.fwd_mode_manager is not None:
        raise TaichiSyntaxError("DirectSolver does not support differentiation")
    arch = impl.current_cfg().arch
    if arch == _ti_core.Arch.cuda:
        from taichi.nw import cuda_stream

        if cuda_stream() != 0:
            raise TaichiRuntimeError("DirectSolver requires CUDA stream 0")
        return rt.prog
    if arch not in (_ti_core.Arch.x64, _ti_core.Arch.arm64):
        raise TaichiSyntaxError("DirectSolver requires x64, arm64 or CUDA")
    return rt.prog


def _vector(name, a, dtype, size):
    if a is None and size == 0:
        return
    if not isinstance(a, ScalarNdarray):
        raise FieldLayoutError(f"{name} must be a scalar Taichi ndarray")
    if a._owner() is not impl.get_runtime().prog or a.arr is None:
        raise TaichiRuntimeError(f"{name} belongs to another program")
    if a.dtype == f32:
        raise TypeError("DirectSolver does not support f32")
    if a.dtype != dtype or a.shape != (size,):
        raise FieldLayoutError(f"{name} must be a {dtype} vector of length {size}")


def _operand(name, a, size):
    if a is None or isinstance(a, ScalarNdarray):
        _vector(name, a, f64, size)
        return a
    if not isinstance(a, (linalg._ScalarField, linalg._MatrixField)):
        raise FieldLayoutError(f"{name} must be a scalar Taichi ndarray or a dense scalar or AoS field")
    if any(member._field_owner() is not impl.get_runtime().prog for member in a._get_field_members()):
        raise TaichiRuntimeError(f"{name} belongs to another program")
    try:
        desc = linalg._describe(a, linalg._VIEW_TYPES, "expected f64")
    except (FieldLayoutError, RuntimeError) as exc:
        raise FieldLayoutError(f"{name} requires a live dense f64 scalar or AoS field") from exc
    if desc.dtype == f32:
        raise TypeError("DirectSolver does not support f32")
    # The scalar view checks every component address and the full cell stride.
    view = linalg._view(a, desc.element_shape, scalar_rank=1)
    if desc.layout == "soa" or any(desc.offset) or view is None:
        raise FieldLayoutError(f"{name} requires a contiguous dense scalar or AoS field without offset")
    if desc.dtype != f64 or view.shape != (size,):
        raise FieldLayoutError(f"{name} must be a {f64} vector of length {size}")
    return view


def _pattern(indptr, indices, n, local=None):
    _vector("indptr", indptr, i32, (n if local is None else local) + 1)
    ptr = indptr.to_numpy()
    if ptr[0] != 0 or np.any(ptr[1:] < ptr[:-1]):
        raise FieldLayoutError("indptr must start at zero and be nondecreasing")
    nnz = int(ptr[-1])
    _vector("indices", indices, i32, nnz)
    cols = np.empty(0, np.int32) if not nnz else indices.to_numpy()
    if np.any(cols < 0) or np.any(cols >= n):
        raise FieldLayoutError("Column index outside [0, n)")
    if nnz:
        bad = cols[1:] <= cols[:-1]
        boundaries = ptr[1:-1]
        bad[boundaries[(boundaries > 0) & (boundaries < nnz)] - 1] = False
        if bad.any():
            raise FieldLayoutError("Columns must be strictly increasing within each row")
    return ptr, cols


def _device_indices(host):
    if not host.size:
        return None
    result = impl.ndarray(i32, host.shape)
    result.from_numpy(host)
    return result


def _options(n, matrix_type, check, check_tol):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be an integer")
    if not 0 <= n < 2**31 - 1:
        raise ValueError("n and n + 1 must fit signed i32")
    if matrix_type not in ("general", "symmetric"):
        raise ValueError("matrix_type must be general or symmetric")
    if not isinstance(check, bool):
        raise TypeError("check must be a bool")
    if not math.isfinite(check_tol) or check_tol < 0:
        raise ValueError("check_tol must be finite and nonnegative")


def _host_threads(host_threads, cuda):
    if host_threads is None:
        return
    if isinstance(host_threads, bool) or not isinstance(host_threads, int):
        raise TypeError("host_threads must be None or an integer")
    if not 1 <= host_threads < 2**31:
        raise ValueError("host_threads must be a positive i32")
    if not cuda:
        raise TaichiSyntaxError("DirectSolver: host_threads needs CUDA (cuDSS analysis); Eigen on the CPU takes no "
                                "thread count")


def _distributed_host_threads(host_threads):
    if host_threads is not None:
        raise ValueError("DirectSolver: host_threads is supported in one process only, not with several processes "
                         "(cuDSS MGMN)")


class DirectSolver:
    """Synchronous Eigen SparseLU or CUDA cuDSS on sorted, unique i32 CSR with f64 values.

    Each of values (nnz), b and x (n) independently accepts a scalar f64
    ndarray vector or a contiguous dense f64 scalar or AoS vector/matrix
    field without offset. Fields flatten in C order with components last.
    Keep their trees alive through use. CUDA borrows the storage directly.
    Eigen inserts entries individually during analysis, then refreshes in
    bulk. Older binaries without the relevant scatter binding refresh
    that operand kind one entry at a time.

    Construction snapshots the pattern on the host and in device i32 arrays.
    Use full storage (both triangles) for symmetric indefinite systems. Use None for
    zero-length arrays, including indices, values, b and x at n=0, with
    indptr=[0]. Use one thread and one live Taichi program throughout.

    Analyse, then factorise. Re-analysis drops the old factor. Refactorise requires a valid factor.
    Keep values unchanged through the last solve using that factor. Each
    phase waits for its inputs and completes synchronously. On both backends,
    analyse, factorise and refactorise return 19 for a nonempty row of
    explicit zeros (full storage for symmetric matrices). Nonfinite input
    takes precedence (2). Empty rows
    pass analysis and give 19 at factorisation. The CPU
    singularity test (19) detects an exactly zero pivot, including structural
    zeros. A nearly singular matrix can factorise with status 0. Even a
    successful checked solve bounds only backward error. Forward error
    can be large for an ill-conditioned system. On cuDSS, after 19 from
    factorise or refactorise, run analyse(values) then factorise(values).
    If 19 recurs, treat the matrix as singular and do not solve.
    CUDA refinement reads the current values. Nonfinite values
    or output give 2. With check=True a backward error above check_tol
    gives 23 and leaves the computed x available for inspection. The error
    is ||b - A x||inf / (||A||inf ||x||inf + ||b||inf), zero for 0/0.
    No refinement is promised. Pattern and value reads synchronize
    at construction and numeric phases. A solve waits before Eigen reads b
    and again when reading the result norms. CUDA requires stream zero
    and the device-0 primary context. It waits after numeric factorisation,
    after the solve check and before teardown. Perturbed pivots give 19.
    Repeated cuDSS solves with the same factor and right-hand side can differ bitwise.

    host_threads=None (the default) sets no threading layer. A positive
    integer on CUDA loads NVIDIA's threading layer libcudss_mtlayer_gomp.so.1
    (it needs libgomp.so.1), passes it to cuDSS and requests that many host
    threads through CUDSS_CONFIG_HOST_NTHREADS; cuDSS decides how many it
    uses, chiefly in the reordering of the analysis. TI_CUDSS_THREADING_LIBRARY,
    else CUDSS_THREADING_LIB, names the layer; otherwise it is taken beside
    the loaded libcudss.so.1, then from the system loader. A missing layer, a
    cuDSS without cudssSetThreadingLayer, or a nonzero status from cuDSS
    raises TaichiRuntimeError; there is no fallback to the unthreaded
    analysis. In one measurement on a GB10 (10 cores, cuDSS 1.0.0.35), 8
    threads took the analysis of a 331,776-unknown system from 4.0
    to 1.7 s, and factorisation and solve times did not change measurably;
    other matrices and machines can differ. The CPU backend and several
    processes reject the keyword.

    For distributed CUDA solves launch with mpiexec and pass all five keywords.
    rows=(start, stop) partitions [0, n) in rank order with complete, nonempty
    ranges, local CSR offsets and global columns. Values are local, b and x
    contain owned rows. comm_layer names the cuDSS NCCL or Open MPI library.
    comm_host and comm_device are integer addresses of dedicated Open MPI
    MPI_Comm and NCCL ncclComm_t (or MPI_Comm) storage. Keep both alive until
    collective close() returns, before reset. reduce_max takes a list of
    floats and returns their elementwise maximum across the same ranks.
    Call methods in identical order with matching options. Diagnostics include
    rank, size, rows, global eta and local cuDSS counters.
    An exception outside a gate releases local resources on context exit.
    Peers may see an error or need the launcher to abort. Interrupts inside
    a reduction or cuDSS call may also require a launcher abort.
    Local cleanup leaves the data object and handle allocated.
    """

    def __new__(cls, *args, **kwargs):
        keys = ("rows", "comm_layer", "comm_host", "comm_device", "reduce_max")
        if cls is not DirectSolver:
            if any(key in kwargs for key in keys):
                raise TypeError("Distributed arguments require DirectSolver itself, not a subclass")
        elif any(kwargs.get(key) is not None for key in keys):
            if kwargs.get("reduce_max") is not None and not callable(kwargs["reduce_max"]):
                raise TypeError("reduce_max must be callable")
            if any(kwargs.get(key) is None for key in keys):
                raise TypeError("DirectSolver: rows, comm_layer, comm_host, comm_device and reduce_max go together; "
                                "comm_host is an MPI communicator, so start the processes with mpiexec")
            return object.__new__(_Distributed)
        return object.__new__(cls)

    def __init__(self, indptr, indices, *, n, matrix_type="general", check=True, check_tol=4e-14, host_threads=None,
                 rows=None, comm_layer=None, comm_host=None, comm_device=None, reduce_max=None):
        self._prog = weakref.ref(_program())
        self._thread = threading.current_thread()
        _options(n, matrix_type, check, check_tol)
        self._cuda = impl.current_cfg().arch == _ti_core.Arch.cuda
        _host_threads(host_threads, self._cuda)
        if self._cuda:
            from taichi.nw import _cudss

            context = _cudss._context()
        ptr, cols = _pattern(indptr, indices, n)
        self._ptr, self._cols = _device_indices(ptr), _device_indices(cols)
        self._n, self._nnz = n, len(cols)
        self._matrix_type = matrix_type
        self._check, self._tol = check, check_tol
        if self._cuda:
            self._backend = _cudss.CuDSS(self._ptr, self._cols, n, self._nnz, matrix_type, context,
                                         host_threads=host_threads)
        else:
            self._backend = _Eigen(ptr, cols)
        self._norms = impl.ndarray(f64, 3) if n else None
        self._state, self._status = "new", st.STATUS_UNINITIALIZED
        self._values = self._eta = self._anorm = None
        self._times = dict.fromkeys(("analyse", "factorise", "refactorise", "solve"))

    def _guard(self, *allowed):
        if threading.current_thread() is not self._thread:
            raise TaichiRuntimeError("DirectSolver belongs to another thread")
        if _program() is not self._prog():
            raise TaichiRuntimeError("DirectSolver belongs to another program")
        if self._cuda and self._state != "closed":
            self._backend.guard()
        if allowed and self._state not in allowed:
            raise TaichiRuntimeError(f"Invalid DirectSolver call in state {self._state}")

    def _phase(self, name, values):
        operand = _operand("values", values, self._nnz)
        start = time.perf_counter()
        # An interrupt between factorize and info must invalidate the old factor.
        self._state = "broken"
        try:
            status = st.STATUS_OK
            if name == "analyse":
                self._backend.drop_analysis()
                self._values = self._eta = None
            if self._nnz:
                _matrix_norm(self._ptr, operand, self._norms)
                norms = self._norms.to_numpy()
                self._anorm = float(norms[0])
                if not math.isfinite(self._anorm):
                    status = st.STATUS_NONFINITE
                elif norms[1] > 0:
                    if self._cuda and name != "analyse":
                        self._backend.clear_factor_diagnostics()
                    status = st.STATUS_SINGULAR
            if self._n and status == st.STATUS_OK:
                status = getattr(self._backend, name)(operand)
        finally:
            self._times[name] = time.perf_counter() - start
        self._status = status
        if name == "analyse":
            self._state = "analysed" if status == st.STATUS_OK else "new"
        else:
            self._values = values if status == st.STATUS_OK else None
            self._state = "factorised" if status == st.STATUS_OK else "failed"
        return status

    def analyse(self, values):
        """Discard the factor and analyse with ndarray or field values.

        Nonfinite input returns 2. A nonempty row of explicit zeros returns 19.
        Both leave the solver in state new.

        cuDSS chooses pivot matching from these values. In GB10 tests with
        default matching, a saddle-point zero block present at analysis and
        small or negative diagonals caused no perturbed pivots. Re-analysis
        recovered every tested zero-diagonal matching failure, even using
        the same cuDSS data object.
        """
        self._guard("new", "analysed", "factorised", "failed")
        return self._phase("analyse", values)

    def factorise(self, values):
        """Factorise ndarray or field values with the current analysis. This preserves cuDSS pivot matching."""
        self._guard("analysed", "factorised", "failed")
        return self._phase("factorise", values)

    def refactorise(self, values):
        """Reuse the analysis to replace a valid numeric factor with ndarray or field values.

        A newly zero diagonal can invalidate cuDSS matching. Even reverting
        to earlier values can do this after re-analysis. After 19 from
        refactorise or factorise, run analyse(values) then factorise(values).
        Plain factorise cannot repair the matching. If 19 recurs, treat the
        matrix as singular. Solving despite perturbed pivots gave backward
        errors up to 0.43 in GB10 tests.
        """
        self._guard("factorised")
        return self._phase("refactorise", values)

    def solve(self, b, x):
        """Solve into x disjoint from b and values. Both b and x may be fields or ndarrays."""
        self._guard("factorised")
        b_view = _operand("b", b, self._n)
        x_view = _operand("x", x, self._n)
        if self._n:
            start_b, start_x = _address(b_view), _address(x_view)
            if abs(start_b - start_x) < 8 * self._n:
                raise FieldLayoutError("b and x must be disjoint")
            values = _operand("values", self._values, self._nnz)
            start_values = _address(values)
            if start_values < start_x + 8 * self._n and start_x < start_values + 8 * self._nnz:
                raise FieldLayoutError("x must not overwrite factor values")
        start = time.perf_counter()
        self._state = "broken"
        try:
            self._eta = 0.0 if self._check and not self._n else None
            self._status = st.STATUS_OK
            if self._n:
                if self._cuda:
                    status = self._backend.solve(start_b, start_x)
                else:
                    status = self._backend.solve(b_view, x_view)
                # A nonfinite result takes precedence over failed refinement.
                self._status = self._check_result(values, b_view, x_view) or status
        finally:
            self._times["solve"] = time.perf_counter() - start
        self._state = "factorised"
        return self._status

    def _check_result(self, values, b, x):
        _residual(self._ptr, self._cols, values, b, x, self._norms, self._check)
        residual, xmax, bmax = _read_norms(self._norms)
        return self._error(residual, xmax, bmax)

    def _error(self, residual, xmax, bmax):
        if not all(map(math.isfinite, (residual, xmax, bmax))):
            return st.STATUS_NONFINITE
        if self._check:
            scale = self._anorm * xmax + bmax
            if math.isinf(scale):
                # Scale by the larger matrix or RHS norm before forming the product.
                divisor = max(self._anorm, bmax)
                self._eta = (residual / divisor) / ((self._anorm / divisor) * xmax + bmax / divisor)
            else:
                self._eta = residual / scale if scale else 0.0
            if self._eta > self._tol:
                return st.STATUS_INACCURATE
        return st.STATUS_OK

    def diagnostics(self):
        """Return a snapshot with last phase wall times in seconds."""
        self._guard()
        return dict(state=self._state, status=self._status, n=self._n, nnz=self._nnz,
                    matrix_type=self._matrix_type, eta=self._eta, wall_times=self._times.copy(),
                    **self._backend.diagnostics())

    def close(self):
        """Release owned resources even after reset, preserving an active exception."""
        if self._state == "closed":
            return
        stale = self._prog() is None or self._prog() is not impl.get_runtime().prog
        unwinding = sys.exc_info()[0] is not None
        if not stale and threading.current_thread() is not self._thread:
            if unwinding:
                return
            raise TaichiRuntimeError("DirectSolver belongs to another thread")
        if self._cuda and not stale:
            try:
                self._guard()
            except Exception:
                if unwinding:
                    return
                raise
        self._state = "closed"
        try:
            self._backend.close()
        except BaseException:
            if not (unwinding or stale):
                raise
        finally:
            self._values = self._ptr = self._cols = self._norms = None

    def __enter__(self):
        self._guard("new", "analysed", "factorised", "failed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


@kernel
def _owned_residual(ptr: Array(), cols: Array(), values: Array(), b: Array(), x: Array(),
                    hull: Array(), first: i32, offset: i32, norms: Array(), check: template()):
    norms[0] = 0
    norms[1] = 0
    norms[2] = 0
    for i in range(x.shape[0]):
        x[i] = hull[i + offset]
        atomic_max(norms[1], _magnitude(x[i]))
        if impl.static(check):
            ax = cast(0, f64)
            for k in range(ptr[i], ptr[i + 1]):
                ax += values[k] * hull[cols[k] - first]
            atomic_max(norms[0], _magnitude(b[i] - ax))
            atomic_max(norms[2], _magnitude(b[i]))


_PHASES = ("construct", "analyse", "factorise", "refactorise", "solve", "diagnostics", "close", "enter")
_PRIORITY = (st.STATUS_OK, st.STATUS_INACCURATE, st.STATUS_SINGULAR, st.STATUS_NONFINITE)


@contextmanager
def _gate(reduce_max, rank, phase, solver=None):
    code = _PHASES.index(phase)
    lanes = [0, 0, 0, 0]
    error = None
    try:
        yield lanes
    except BaseException as exc:
        error = exc
    result = reduce_max([float(code), float(-code), float(1 + (rank or 0) if error is not None else 0),
                         float(_PRIORITY.index(lanes[0])), *map(float, lanes[1:])])
    high, negative, failed, priority, *norms = result
    if high != -negative:
        if solver is not None:
            solver._desync = True
        error = TaichiRuntimeError("DirectSolver: mismatched collective call order")
    elif failed and error is None:
        who = "a rank" if rank is None else f"rank {int(failed)-1}"
        error = TaichiRuntimeError(f"DirectSolver: {who} failed in {phase}")
    if error is not None:
        if solver is not None:
            solver._gate_error = error
        raise error
    lanes[:] = [_PRIORITY[int(priority)], *norms]


def _partition(reduce_max, d, n, nnz, empty, matrix_type, check, check_tol):
    # Each rank writes its own lanes, so MAX also gathers the local nnz counts.
    local = np.zeros((d.size, 8))
    local[d.rank] = (*d.rows, n, nnz, empty, matrix_type == "symmetric", check, check_tol)
    parts = np.asarray(reduce_max(local.ravel().tolist())).reshape(local.shape)
    for i, name in enumerate(("matrix_type", "check", "check_tol"), 5):
        if np.any(parts[:, i] != parts[0, i]):
            raise ValueError(f"{name} must agree across ranks")
    if (parts[0, 0] or parts[-1, 1] != n or np.any(parts[:, 2] != n)
            or np.any(parts[:-1, 1] != parts[1:, 0])):
        raise ValueError("rows must partition [0, n) in ascending rank order, overlapping rows are not supported")
    return int(parts[:, 3].sum()), bool(parts[:, 4].any())


def _column_hull(rows, cols):
    start, stop = rows
    return (min(start, int(cols.min())), max(stop, int(cols.max()) + 1)) if cols.size else rows


def _release_local(local):
    try:
        from taichi.nw import _cudss

        # Destroying the data object and handle may be collective, so leave them allocated.
        while local:
            _cudss._call(*local.pop())
    finally:
        warnings.warn("Distributed DirectSolver requires collective close() before reset or exit", ResourceWarning)


class _Distributed(DirectSolver):
    _desync = False
    _gate_error = None

    def __init__(self, indptr, indices, *, n, rows, comm_layer, comm_host, comm_device, reduce_max,
                 matrix_type="general", check=True, check_tol=4e-14, host_threads=None):
        from taichi.nw import _cudss

        if impl.current_cfg().arch != _ti_core.Arch.cuda:
            raise TaichiSyntaxError("DirectSolver: several processes need CUDA (cuDSS MGMN), Eigen is one process only")
        with _gate(reduce_max, None, "construct"):
            # Inside the gate, so every rank raises when any rank passed it.
            _distributed_host_threads(host_threads)
            self._d = d = _cudss.Distribution(comm_layer, comm_host, comm_device)
        self._reduce = reduce_max
        self._state = "new"
        with self._collect("construct"):
            self._prog = weakref.ref(_program())
            self._thread = threading.current_thread()
            self._cuda = True
            _options(n, matrix_type, check, check_tol)
            if isinstance(rows, (tuple, list)) and len(rows) == 2:
                rows = tuple(map(operator.index, rows))
            else:
                raise ValueError("rows must be a pair of integer indices")
            if not 0 <= rows[0] < rows[1] <= n:
                raise ValueError("rows must be a nonempty [start, stop) inside [0, n)")
            d.rows = rows
            self._local = rows[1] - rows[0]
            context = _cudss._context()
            ptr, cols = _pattern(indptr, indices, n, self._local)
            d.hull = _column_hull(rows, cols)
            self._ptr, self._cols = _device_indices(ptr), _device_indices(cols)
            self._hull = impl.ndarray(f64, d.hull[1] - d.hull[0])
            self._norms = impl.ndarray(f64, 3)
        self._n, self._nnz = n, len(cols)
        total, self._empty = _partition(reduce_max, d, n, len(cols), np.any(np.diff(ptr) == 0),
                                        matrix_type, check, check_tol)
        self._matrix_type, self._check, self._tol = matrix_type, check, check_tol
        self._status = st.STATUS_UNINITIALIZED
        self._values = self._eta = self._anorm = None
        self._times = dict.fromkeys(("analyse", "factorise", "refactorise", "solve"))
        with self._collect("construct"):
            self._backend = _cudss.DistributedCuDSS(self._ptr, self._cols, n, total, matrix_type, context, d)
            self._warning = weakref.finalize(self, _release_local, self._backend.local)
        _cudss._distributed.add(self)

    def _collect(self, phase):
        if self._state == "closed":
            raise TaichiRuntimeError("DirectSolver is closed")
        if self._desync:
            raise TaichiRuntimeError("DirectSolver: mismatched collective call order")
        self._gate_error = None
        return _gate(self._reduce, self._d.rank, phase, self)

    def analyse(self, values):
        return self._phase("analyse", values, "new", "analysed", "factorised", "failed")

    def factorise(self, values):
        return self._phase("factorise", values, "analysed", "factorised", "failed")

    def refactorise(self, values):
        return self._phase("refactorise", values, "factorised")

    def _phase(self, name, values, *allowed):
        start = time.perf_counter()
        with self._collect(name) as pre:
            self._guard(*allowed)
            operand = _operand("values", values, self._nnz)
            if self._nnz:
                _matrix_norm(self._ptr, operand, self._norms)
                norm, zeros, _ = self._norms.to_numpy()
                pre[1] = norm
                if not math.isfinite(norm):
                    pre[0] = st.STATUS_NONFINITE
                elif zeros:
                    pre[0] = st.STATUS_SINGULAR
            if self._empty and name != "analyse" and not pre[0]:
                pre[0] = st.STATUS_SINGULAR
        self._state = "broken"
        self._anorm = pre[1]
        with self._collect(name) as post:
            if name == "analyse":
                self._backend.drop_analysis()
                self._values = self._eta = None
            else:
                self._backend.clear_factor_diagnostics()
            post[0] = pre[0]
            if not pre[0] and not self._empty:
                post[0] = getattr(self._backend, name)(operand)
        self._times[name] = time.perf_counter() - start
        self._status = post[0]
        if name == "analyse":
            self._state = "new" if self._status else "analysed"
        else:
            self._values = None if self._status else values
            self._state = "failed" if self._status else "factorised"
        return self._status

    def solve(self, b, x):
        start = time.perf_counter()
        with self._collect("solve"):
            self._guard("factorised")
            rhs = _operand("b", b, self._local)
            out = _operand("x", x, self._local)
            values = _operand("values", self._values, self._nnz)
            xb, bb, vb = _address(out), _address(rhs), _address(values)
            if abs(xb - bb) < 8 * self._local:
                raise FieldLayoutError("b and x must be disjoint")
            if vb < xb + 8 * self._local and xb < vb + 8 * self._nnz:
                raise FieldLayoutError("x must not overwrite factor values")
            hull = _address(self._hull)
        self._state = "broken"
        self._eta = None
        with self._collect("solve") as post:
            post[0] = self._backend.solve(bb, hull)
            _owned_residual(self._ptr, self._cols, values, rhs, out, self._hull, self._d.hull[0],
                            self._d.rows[0] - self._d.hull[0], self._norms, self._check)
            post[1:] = _read_norms(self._norms)
        self._status = self._error(*post[1:]) or post[0]
        self._times["solve"] = time.perf_counter() - start
        self._state = "factorised"
        return self._status

    def diagnostics(self):
        with self._collect("diagnostics"):
            result = super().diagnostics()
        return dict(result, rank=self._d.rank, size=self._d.size, rows=self._d.rows)

    def __enter__(self):
        with self._collect("enter"):
            return super().__enter__()

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_value is not None and exc_value is not self._gate_error:
            self._abandon()
        else:
            self.close()

    def _abandon(self):
        self._state = "closed"
        self._reduce = self._gate_error = None
        self._warning()
        self._backend.ptr = self._backend.cols = None
        self._values = self._ptr = self._cols = self._norms = self._hull = None

    def close(self):
        from taichi.nw import _cudss

        if self._state == "closed":
            return
        if self._desync:
            self._abandon()
            return
        try:
            with self._collect("close"):
                self._guard()
                impl.get_runtime().prog.synchronize()
        except BaseException:
            if self._desync:
                self._abandon()
            raise
        _cudss._distributed.discard(self)
        self._warning.detach()
        try:
            with self._collect("close"):
                self._backend.stack.close()
        finally:
            self._abandon()
