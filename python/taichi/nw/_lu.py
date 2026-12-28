# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Partial-pivot LU for local square matrices of orders 1 through 9.

Equilibration divides each entry by its row scale times its column scale,
using row maxima followed by column maxima of the row-scaled matrix.
Zero scales become one. Pivoting maximizes the absolute column entry
relative to its equilibrated row maximum. Without equilibration both scales
are one and pivot magnitudes are absolute. The first tied row wins.
Elimination stops if the pivot metric does not exceed the tolerance.
The defaults are 16 machine epsilons when equilibrated and zero otherwise.

Status is STATUS_OK on success, STATUS_ZERO_PIVOT for a failed pivot or
negative device tolerance, and STATUS_NONFINITE for a nonfinite input matrix
or tolerance, or a nonfinite unscaled pivot candidate. Finiteness checks use
the exponent bits. A failed factor or out-of-range permutation gives a zero
solution. Otherwise each RHS column is permuted and row-scaled, solved by
forward then backward substitution, and divided by the column scales.
Nonfinite RHS values propagate within their own column.

Orders 2 to 5 have a second, fully unrolled body that chooses the pivot row
by selects, so that inlined its operands need no local memory. The solves use
it on every backend, and the factorizations on CUDA except order 5 in f32.
That case and the CPU backends factor with the general body, which measured
faster there. The unrolled bodies perform
the same operations in the same order as the general one, so with
the same arithmetic (backend, ``fast_math``, and no operand known at compile
time; see the native bodies) the factor and the solution are the same bits.

The native factor and solve bodies are inlined into the calling kernel on
every backend: as calls, their operands pass through a per-thread frame of
the caller (local memory on CUDA). Each call site then holds its own copy of
the body, so the compile time of a kernel grows with its number of LU call
sites. ``taichi.nw._native.set_inline_policy("outline")`` keeps them calls in
kernels compiled after it, together with every other native operation; the
two forms give the same results up to rounding, and on some targets they
differ in the last bits (a multiply-add may be fused in one form and not the
other).
"""

from taichi.lang import impl as _impl
from taichi.lang import ops as _ops
from taichi.lang.exception import TaichiSyntaxError as _TaichiSyntaxError
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.nw import _native
from taichi.nw import solvers as _solvers
from taichi.types import primitive_types as _primitive_types

MAX_ORDER = 9

# 16 machine epsilons of each type, exact powers of two.
DEFAULT_PIVOT_TOL = {"f32": 2.0**-19, "f64": 2.0**-48}


def _dtype_key(dtype):
    if dtype == _primitive_types.f32:
        return "f32"
    if dtype == _primitive_types.f64:
        return "f64"
    return None


def _shape(expr):
    return tuple(expr.get_shape()) if expr.is_tensor() else ()


def _require_kernel(name):
    if not _impl.inside_kernel():
        raise _TaichiSyntaxError(f"ti.nw.solvers.{name} is available only inside kernels and ti.func")


def _factor_operands(name, A, equilibrate, pivoting, pivot_tol):
    """``(a, tol, n, dtype)`` for a factorization called ``name``, checked and converted as ``lu_factor`` does."""
    _require_kernel(name)
    if not isinstance(equilibrate, bool):
        raise _TaichiSyntaxError(f"{name}: equilibrate must be a Python bool")
    expected = "scaled_partial" if equilibrate else "partial"
    if pivoting is not None and (not isinstance(pivoting, str) or pivoting != expected):
        raise _TaichiSyntaxError(f"{name}: equilibrate={equilibrate} requires pivoting={expected!r}")
    a = _Expr(A)
    dtype = a.element_type()
    key = _dtype_key(dtype)
    if key is None:
        raise _TaichiTypeError(f"{name} supports f32 and f64 matrices, got element type {dtype}")
    shape = _shape(a)
    if len(shape) != 2 or shape[0] != shape[1] or not 1 <= shape[0] <= MAX_ORDER:
        raise _TaichiTypeError(f"{name} needs a square matrix of order 1 to 9, got shape {shape}")
    if pivot_tol is None:
        tol = _Expr(DEFAULT_PIVOT_TOL[key] if equilibrate else 0.0, dtype=dtype)
    elif isinstance(pivot_tol, (int, float)) and not isinstance(pivot_tol, bool):
        # A negative tolerance would let a zero pivot pass; a value of the
        # kernel that is negative gives STATUS_ZERO_PIVOT instead.
        if pivot_tol < 0:
            raise _TaichiTypeError(f"{name}: pivot_tol must be >= 0")
        if isinstance(pivot_tol, int):
            # Beyond the significand width, only multiples of the spacing are exact.
            precision, max_bits = (24, 128) if key == "f32" else (53, 1024)
            bits = pivot_tol.bit_length()
            shift = max(0, bits - precision)
            if bits > max_bits or (pivot_tol >> shift) << shift != pivot_tol:
                raise _TaichiTypeError(f"{name}: integer pivot_tol is not exactly representable as {key}")
        tol = _Expr(float(pivot_tol), dtype=dtype)
    elif isinstance(pivot_tol, bool):
        raise _TaichiTypeError(f"{name}: pivot_tol must be a number, got bool")
    else:
        tol = _Expr(pivot_tol)
        if tol.is_tensor() or tol.element_type() != dtype:
            raise _TaichiTypeError(f"{name}: pivot_tol must be a scalar of {dtype}")
    return a, tol, shape[0], dtype


def _vector_rhs(name, n, dtype, rhs):
    """``rhs`` as an expression, checked to be an n-vector of ``dtype``."""
    b = _Expr(rhs)
    shape = _shape(b)
    if shape != (n,) or b.element_type() != dtype:
        raise _TaichiTypeError(f"{name} needs a {n}-vector of {dtype}, got shape {shape} of {b.element_type()}")
    return b


def lu_factor(A, *, equilibrate=True, pivoting=None, pivot_tol=None):
    """Factor a local square f32 or f64 matrix with partial pivoting.

    Equilibration scales rows then columns and uses scaled partial pivoting
    with a relative tolerance of 16 machine epsilons by default. Without
    equilibration the pivot tolerance is absolute and defaults to zero.
    Arithmetic may flush subnormal inputs or results on arm64 (f32/f64)
    and CUDA (f32), and subnormal results on x64 (f32/f64).
    Equal pivot metrics select the lowest candidate row. Negative Python
    tolerances raise TaichiTypeError. A negative device tolerance gives
    STATUS_ZERO_PIVOT. Nonfinite inputs and unscaled pivot overflow give
    STATUS_NONFINITE. Only status is defined on failure.
    """
    a, tol, n, dtype = _factor_operands("lu_factor", A, equilibrate, pivoting, pivot_tol)
    op = "lu_factor_equilibrated" if equilibrate else "lu_factor_unscaled"
    outputs = _native.insert(op, (a, tol), "ti.nw.solvers.lu_factor")
    return _solvers.LUFactor.from_tuple(outputs, n, dtype)


def lu_solve(factor, rhs, *, scaled=True):
    """Solve with a vector or an n-by-m matrix (1 through 9 columns).

    A one-column matrix result keeps its (n, 1) shape in the kernel and on
    field export with ``to_numpy(keep_dims=True)``.
    Pass scaled=False for a factor with unit row and column scales to omit
    both scaling steps. By default the solve uses the current factor scales.
    Failed factors and out-of-range permutations give zeros in the RHS shape.
    With a valid factor, nonfinite RHS values propagate within their column.
    """
    _require_kernel("lu_solve")
    if not isinstance(factor, _solvers.LUFactor):
        raise _TaichiTypeError(f"lu_solve needs an LUFactor, got {type(factor).__name__}")
    if not isinstance(scaled, bool):
        raise _TaichiSyntaxError("lu_solve: scaled must be a Python bool")
    n = factor.n
    if not 1 <= n <= MAX_ORDER:
        raise _TaichiTypeError(f"lu_solve supports factors of order 1 to 9, got {n}")
    b = _Expr(rhs)
    shape = _shape(b)
    matrix = len(shape) == 2 and shape[0] == n and 1 <= shape[1] <= MAX_ORDER
    if (shape != (n,) and not matrix) or b.element_type() != factor.dtype:
        raise _TaichiTypeError(
            f"lu_solve needs a {n}-vector or {n}-row matrix (1 to 9 columns) of {factor.dtype}, "
            f"got shape {shape} of {b.element_type()}"
        )
    lu, perm, row_scale, col_scale, status, _ = factor.as_tuple()
    if scaled:
        op = "lu_solve_mat" if matrix else "lu_solve_vec"
        inputs = (lu, perm, row_scale, col_scale, status, b)
    else:
        op = "lu_solve_unscaled"
        inputs = (lu, perm, status, b)
    (x,) = _native.insert(op, inputs, "ti.nw.solvers.lu_solve")
    return x


# Orders of the combined factor and solve.
FACTOR_SOLVE_ORDERS = (2, 3, 4, 5)


def _factor_solve(A, b):
    """``(status, x)``: ``lu_factor(A)`` (equilibrated, default tolerance) followed by ``lu_solve`` of ``b``.

    Internal helper. ``A`` is a local f32 or f64 matrix of order 2 to 5.
    ``b`` is a vector of the same dtype and order. One native body performs
    ``lu_factor`` and ``lu_solve`` in order, divisions included, on the same pivot
    rows, without writing the factor out: ``status`` is the one
    ``lu_factor`` writes and ``x`` the vector ``lu_solve`` returns, bit for
    bit when both are compiled with the same arithmetic (see the native
    body); ``x`` is zero unless ``status`` is ``STATUS_OK``.
    """
    a, tol, n, dtype = _factor_operands("lu_factor", A, True, None, None)
    if n not in FACTOR_SOLVE_ORDERS:
        raise _TaichiTypeError(f"_factor_solve needs a matrix of order 2 to 5, got order {n}")
    rhs = _vector_rhs("_factor_solve", n, dtype, b)
    x, status = _native.insert("lu_factor_solve_vec", (a, tol, rhs), "ti.nw.solvers._factor_solve")
    return status, x


# Most right-hand-side columns of the row-scaled elimination.
MAX_ROW_SCALED_COLUMNS = 10


def _row_scaled_solve(A, B, every=True, *, pivot_tol=None):
    """``(status, X)`` with ``X = A^{-1} B`` by one elimination of ``[A | B]``, keeping no factor.

    Internal helper. ``A`` is a local f32 or f64 matrix of order 1 to 9 and
    ``B`` an ``n x m`` matrix of the same dtype, ``1 <= m <= 10``. Rows are
    scaled by the reciprocal of their largest entry; the pivots and the
    singular test are those of ``lu_factor(A, pivot_tol=pivot_tol)`` in exact
    arithmetic, with ``2 n`` divisions in all. ``every`` is a Python bool or
    an i32 value read at run time: where it is zero only the first column is
    solved and the others are zero. ``status`` is ``STATUS_NONFINITE`` for an
    infinite or NaN entry of ``A``, ``STATUS_ZERO_PIVOT`` for a failed pivot
    (one below ``2^-126`` in f32 or ``2^-1022`` in f64 always fails, whatever
    the size of its column) or a row whose largest entry is outside
    ``[2^-126, 2^126]`` in f32 or ``[2^-1022, 2^1022]`` in f64, else ``STATUS_OK``; ``X`` is zero unless it
    is ``STATUS_OK``. Nonfinite values of ``B`` stay in their column.
    """
    name = "_row_scaled_solve"
    a, tol, n, dtype = _factor_operands(name, A, True, None, pivot_tol)
    b = _Expr(B)
    shape = _shape(b)
    if len(shape) != 2 or shape[0] != n or not 1 <= shape[1] <= MAX_ROW_SCALED_COLUMNS or b.element_type() != dtype:
        raise _TaichiTypeError(
            f"{name} needs a {n}-row matrix (1 to {MAX_ROW_SCALED_COLUMNS} columns) of {dtype}, "
            f"got shape {shape} of {b.element_type()}"
        )
    i32 = _primitive_types.i32
    flag = _Expr(int(every), dtype=i32) if isinstance(every, bool) else _ops.cast(_Expr(every), i32)
    x, status = _native.insert("lu_row_scaled_solve", (a, tol, b, flag), f"ti.nw.solvers.{name}")
    return status, x


def _lu_factor_rolled(A, *, pivot_tol=None):
    """``lu_factor(A, pivot_tol=pivot_tol)`` (equilibrated) through the general body at every order 1 to 9.

    Not public: the reference that tests and benchmarks compare the body of
    orders 2 to 5 with. Operands are checked and the tolerance converted by
    the code of ``lu_factor`` (a negative Python tolerance raises
    ``TaichiTypeError``, a device scalar of the matrix dtype is passed as
    is), so both bodies see the same tolerance value.
    """
    a, tol, n, dtype = _factor_operands("lu_factor", A, True, None, pivot_tol)
    outputs = _native.insert("lu_factor_rolled", (a, tol), "ti.nw.solvers.lu_factor")
    return _solvers.LUFactor.from_tuple(outputs, n, dtype)


def _lu_solve_rolled(factor, rhs):
    """``lu_solve(factor, rhs)`` for a vector ``rhs`` through the general body at every order 1 to 9.

    Not public; see ``_lu_factor_rolled``.
    """
    _require_kernel("lu_solve")
    if not isinstance(factor, _solvers.LUFactor):
        raise _TaichiTypeError(f"_lu_solve_rolled needs an LUFactor, got {type(factor).__name__}")
    b = _vector_rhs("_lu_solve_rolled", factor.n, factor.dtype, rhs)
    lu, perm, row_scale, col_scale, status, _ = factor.as_tuple()
    inputs = (lu, perm, row_scale, col_scale, status, b)
    (x,) = _native.insert("lu_solve_vec_rolled", inputs, "ti.nw.solvers.lu_solve")
    return x


__all__ = ["lu_factor", "lu_solve"]
