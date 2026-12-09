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
    _require_kernel("lu_factor")
    if not isinstance(equilibrate, bool):
        raise _TaichiSyntaxError("lu_factor: equilibrate must be a Python bool")
    expected = "scaled_partial" if equilibrate else "partial"
    if pivoting is not None and (not isinstance(pivoting, str) or pivoting != expected):
        raise _TaichiSyntaxError(f"lu_factor: equilibrate={equilibrate} requires pivoting={expected!r}")
    a = _Expr(A)
    dtype = a.element_type()
    key = _dtype_key(dtype)
    if key is None:
        raise _TaichiTypeError(f"lu_factor supports f32 and f64 matrices, got element type {dtype}")
    shape = _shape(a)
    if len(shape) != 2 or shape[0] != shape[1] or not 1 <= shape[0] <= MAX_ORDER:
        raise _TaichiTypeError(f"lu_factor needs a square matrix of order 1 to 9, got shape {shape}")
    if pivot_tol is None:
        tol = _Expr(DEFAULT_PIVOT_TOL[key] if equilibrate else 0.0, dtype=dtype)
    elif isinstance(pivot_tol, (int, float)) and not isinstance(pivot_tol, bool):
        # A negative tolerance would let a zero pivot pass; a value of the
        # kernel that is negative gives STATUS_ZERO_PIVOT instead.
        if pivot_tol < 0:
            raise _TaichiTypeError("lu_factor: pivot_tol must be >= 0")
        if isinstance(pivot_tol, int):
            # Beyond the significand width, only multiples of the spacing are exact.
            precision, max_bits = (24, 128) if key == "f32" else (53, 1024)
            bits = pivot_tol.bit_length()
            shift = max(0, bits - precision)
            if bits > max_bits or (pivot_tol >> shift) << shift != pivot_tol:
                raise _TaichiTypeError(f"lu_factor: integer pivot_tol is not exactly representable as {key}")
        tol = _Expr(float(pivot_tol), dtype=dtype)
    elif isinstance(pivot_tol, bool):
        raise _TaichiTypeError("lu_factor: pivot_tol must be a number, got bool")
    else:
        tol = _Expr(pivot_tol)
        if tol.is_tensor() or tol.element_type() != dtype:
            raise _TaichiTypeError(f"lu_factor: pivot_tol must be a scalar of {dtype}")
    op = "lu_factor_equilibrated" if equilibrate else "lu_factor_unscaled"
    outputs = _native.insert(op, (a, tol), "ti.nw.solvers.lu_factor")
    return _solvers.LUFactor.from_tuple(outputs, shape[0], dtype)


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


__all__ = ["lu_factor", "lu_solve"]
