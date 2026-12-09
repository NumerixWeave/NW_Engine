# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Cholesky factorization and solve of a small local symmetric positive definite matrix.

``cholesky_factor(A, diag_tol=0.0)`` returns a ``CholeskyFactor`` ``(l, status)``
with ``A = L L^T``. Only the lower triangle of ``A`` (``A[i, j]`` with
``i >= j``) is read; the strict upper triangle is ignored, never symmetrised,
and may hold anything. A symmetric matrix is not factored this way unless the
caller asks for it: nothing here chooses Cholesky from a matrix's shape or
symmetry.

Status (codes of :mod:`taichi.nw.solvers`):

* ``STATUS_NONFINITE`` if ``diag_tol`` or an entry of the lower triangle of
  ``A`` is infinite or NaN;
* otherwise ``STATUS_NOT_SPD`` if a diagonal value
  ``d = A[j, j] - sum_{k < j} L[j, k]^2`` is not finite or ``d <= diag_tol``
  or ``d <= 0``, or if ``diag_tol`` is negative (a device value; a negative
  Python number raises ``TaichiTypeError`` when the kernel is compiled, like
  the other operand errors);
* otherwise ``STATUS_OK``.

A failed diagonal does not stop the factorization, and with any status other
than ``STATUS_OK`` every entry of ``l`` is zero. The strict upper triangle of
``l`` is always zero. Finiteness is tested on the bit pattern, so the result
does not depend on ``fast_math``.

``diag_tol`` is the caller's threshold. A relative test such as
``d <= 1e-12 * max(1, max |A|)`` is written by computing that scale in the
kernel (over whichever entries the caller's rule names) and passing the
product as ``diag_tol``.

``cholesky_solve(factor, rhs)`` solves ``L L^T x = rhs`` with one
forward and one backward substitution, reading only the lower triangle of
``factor.l``. It returns the zero vector when ``factor.status`` is not
``STATUS_OK`` (a failed factor or a never written slot of
``CholeskyFactorFields``), so the factor's status tells the caller why. With a
valid factor nothing is checked for finiteness: an infinite or NaN entry of
``rhs`` reaches the result, as with ``lu_solve``.

Both run as one native operation each on the x64, arm64 and CUDA backends,
for ``f32`` and ``f64`` and orders 1 to 32; other backends and differentiated
kernels raise ``TaichiSyntaxError`` when the kernel is compiled.
"""

from taichi.lang import impl as _impl
from taichi.lang.exception import TaichiSyntaxError as _TaichiSyntaxError
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.nw import _native
from taichi.nw import solvers as _solvers
from taichi.types import primitive_types as _primitive_types

_FACTOR_NAME = "ti.nw.solvers.cholesky_factor"
_SOLVE_NAME = "ti.nw.solvers.cholesky_solve"


def _require_kernel(name):
    if not _impl.inside_kernel():
        raise _TaichiSyntaxError(f"{name} is available only inside kernels and ti.func")


def _shape_and_dtype(value):
    expr = _Expr(value)
    shape = tuple(expr.get_shape()) if expr.is_tensor() else ()
    return expr, shape, expr.element_type()


def cholesky_factor(A, *, diag_tol=0.0):
    """Cholesky factor of the lower triangle of the square matrix ``A``.

    ``A`` is a local ``n x n`` matrix of ``ti.f32`` or ``ti.f64``. ``diag_tol``
    is a non-negative Python number (a negative one raises ``TaichiTypeError``)
    or a Taichi scalar of ``A``'s dtype; a
    diagonal value ``d <= diag_tol`` marks the matrix not positive definite.
    Returns a ``CholeskyFactor``; see the module documentation for the status.
    """
    _require_kernel(_FACTOR_NAME)
    a, shape, dtype = _shape_and_dtype(A)
    if len(shape) != 2 or shape[0] != shape[1]:
        raise _TaichiTypeError(f"{_FACTOR_NAME}: A must be a square matrix, got shape {shape}")
    if dtype not in (_primitive_types.f32, _primitive_types.f64):
        raise _TaichiTypeError(f"{_FACTOR_NAME} supports f32 and f64, got {dtype}")
    if isinstance(diag_tol, bool):
        raise _TaichiTypeError(f"{_FACTOR_NAME}: diag_tol must be a number, got {diag_tol!r}")
    if isinstance(diag_tol, (int, float)):
        if diag_tol < 0:
            raise _TaichiTypeError(f"{_FACTOR_NAME}: diag_tol must be >= 0, got {diag_tol!r}")
        # A Python int becomes a float first: an integer literal cannot carry
        # a floating-point type.
        tol = _Expr(float(diag_tol), dtype=dtype)
    else:
        tol, tol_shape, tol_dtype = _shape_and_dtype(diag_tol)
        if tol_shape or tol_dtype != dtype:
            raise _TaichiTypeError(
                f"{_FACTOR_NAME}: diag_tol must be a scalar of {dtype}, got shape {tol_shape} of {tol_dtype}"
            )
    l, status = _native.insert("cholesky_factor", (a, tol), _FACTOR_NAME)
    return _solvers.CholeskyFactor.from_tuple((l, status), shape[0], dtype)


def cholesky_solve(factor, rhs):
    """Solution ``x`` of ``L L^T x = rhs`` for a ``CholeskyFactor`` ``factor``.

    ``rhs`` is a local ``n``-vector of the factor's dtype. Returns the zero
    vector when ``factor.status`` is not ``STATUS_OK``; an infinite or NaN
    entry of ``rhs`` reaches the result.
    """
    _require_kernel(_SOLVE_NAME)
    if not isinstance(factor, _solvers.CholeskyFactor):
        raise _TaichiTypeError(f"{_SOLVE_NAME}: factor must be a CholeskyFactor, got {factor!r}")
    b, shape, dtype = _shape_and_dtype(rhs)
    if shape != (factor.n,) or dtype != factor.dtype:
        raise _TaichiTypeError(
            f"{_SOLVE_NAME}: rhs must be a {factor.n}-vector of {factor.dtype}, got shape {shape} of {dtype}"
        )
    (x,) = _native.insert("cholesky_solve_vec", (factor.l, factor.status, b), _SOLVE_NAME)
    return x


__all__ = ["cholesky_factor", "cholesky_solve"]
