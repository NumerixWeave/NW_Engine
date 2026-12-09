# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Signed triangular substitution and real Givens rotations."""

from taichi.lang import impl, ops
from taichi.lang.exception import TaichiSyntaxError, TaichiTypeError
from taichi.lang.expr import Expr
from taichi.lang.kernel_impl import _FieldView, func, kernel
from taichi.nw import _native, linalg
from taichi.types import primitive_types as types
from taichi.types.annotations import template
from taichi.types.ndarray_type import NdarrayType


def _check_flags(lower, trans, unit_diagonal):
    if not all(isinstance(v, bool) for v in (lower, trans, unit_diagonal)):
        raise TaichiSyntaxError("lower, trans and unit_diagonal must be Python bools")


def triangular_solve(A, b, *, lower=True, trans=False, unit_diagonal=False, diag_tol=0.0):
    """Solve the selected triangle of A for b. A failed solve returns a zero vector and its status.

    ``diag_tol`` is a non-negative Python number (a negative one raises
    ``TaichiTypeError``) or a scalar of A's dtype (a negative value gives
    status 1, a non-finite one status 2). A pivot ``p`` with ``p == 0`` or
    ``|p| <= diag_tol`` gives status 1. Arithmetic may flush subnormal
    inputs or results on arm64 (f32/f64) and CUDA (f32), and subnormal
    results on x64 (f32/f64).
    """
    if not impl.inside_kernel():
        raise TaichiSyntaxError("triangular_solve is available only inside kernels and ti.func")
    _check_flags(lower, trans, unit_diagonal)
    flags = lower | (trans << 1) | (unit_diagonal << 2)
    if isinstance(diag_tol, bool):
        raise TaichiTypeError("triangular_solve: diag_tol must be a number, got bool")
    if isinstance(diag_tol, (float, int)):
        dt = Expr(A).element_type()
        if dt not in (types.f32, types.f64):
            raise TaichiTypeError("triangular_solve requires f32 or f64 operands")
        if diag_tol < 0:
            raise TaichiTypeError(f"triangular_solve: diag_tol must be >= 0, got {diag_tol!r}")
        diag_tol = Expr(float(diag_tol), dtype=dt)
    x, status = _native.insert(
        "triangular_solve", (A, b, diag_tol, Expr(flags, dtype=types.i32)), "ti.nw.solvers.triangular_solve"
    )
    return x, status


@func
def _givens(a, b, one, dtype: template()):
    c = one
    s = one - one
    r = a
    if (b != 0) | (linalg._abs_bits(b, dtype) > linalg._infinity_bits(dtype)):
        if abs(b) > abs(a):
            t = a / b
            s = one / ops.sqrt(one + t * t)
            c = s * t
        else:
            t = b / a
            c = one / ops.sqrt(one + t * t)
            s = c * t
        r = c * a + s * b
    return c, s, r


def givens_rotation(a, b):
    """Return c, s and r such that the rotation with rows (c, s), (-s, c) maps (a, b) to (r, 0).

    A non-NaN ``b`` that compares equal to zero gives ``(1, 0, a)``, including
    for a non-finite ``a``. Otherwise a NaN input or two infinite inputs give
    three NaNs. With ``fast_math=False``, a single infinite input gives its
    signed infinity for ``r``.

    Arithmetic may flush subnormal inputs or results on arm64 (f32/f64)
    and CUDA (f32), and subnormal results on x64 (f32/f64).
    """
    if not impl.inside_kernel():
        raise TaichiSyntaxError("givens_rotation is available only inside kernels and ti.func")
    a, b = Expr(a), Expr(b)
    dt = a.element_type()
    if a.is_tensor() or b.is_tensor() or dt not in (types.f32, types.f64) or dt != b.element_type():
        raise TaichiTypeError("givens_rotation requires two scalars of one float dtype")
    return _givens(a, b, Expr(1.0, dtype=dt), dt)


@func
def _finite(value, dtype: template()):
    return linalg._abs_bits(value, dtype) < linalg._infinity_bits(dtype)


@func
def _substitute(
    A: template(),
    b: template(),
    x: template(),
    status: template(),
    active: template(),
    valid: template(),
    at: template(),
    k_host,
    cols,
    tol,
    flags: template(),
    given: template(),
    dtype: template(),
):
    if linalg._enabled(valid, at, impl.static(given[1])):
        k = k_host
        if impl.static(given[0]):
            k = active[at]
        code = 0
        if k < 0 or k > cols:
            code = 1
        elif k > 0:
            if not _finite(tol, dtype):
                code = 2
            for step in range(k):
                i = step
                start = 0
                end = i
                if impl.static(flags[0] == flags[1]):
                    i = k - 1 - step
                    start = i + 1
                    end = k
                total = b[i]
                if not _finite(total, dtype):
                    code = 2
                for j in range(start, end):
                    v = ops.cast(0, dtype)
                    if impl.static(flags[1]):
                        v = A[j, i]
                    else:
                        v = A[i, j]
                    if not _finite(v, dtype):
                        code = 2
                    if code == 0:
                        total -= v * x[j]
                if impl.static(not flags[2]):
                    pivot = A[i, i]
                    if not _finite(pivot, dtype):
                        code = 2
                    if code == 0:
                        if pivot == 0 or abs(pivot) <= tol:
                            code = 1
                        else:
                            total /= pivot
                if not _finite(total, dtype):
                    code = 2
                if code == 0:
                    x[i] = total
            if code != 0:
                for i in range(k):
                    x[i] = 0
        status[at] = code


@kernel
def _view_kernel(
    A: NdarrayType(),
    b: NdarrayType(),
    x: NdarrayType(),
    status: NdarrayType(),
    active: NdarrayType(),
    valid: NdarrayType(),
    k: types.i32,
    cols: types.i32,
    tol: types.f64,
    flags: template(),
    given: template(),
    dtype: template(),
):
    _substitute(A, b, x, status, active, valid, 0, k, cols, ops.cast(tol, dtype), flags, given, dtype)


@kernel
def _field_kernel(
    A: template(),
    b: template(),
    x: template(),
    status: template(),
    active: template(),
    valid: template(),
    k: types.i32,
    cols: types.i32,
    tol: types.f64,
    flags: template(),
    given: template(),
    dtype: template(),
):
    _substitute(A, b, x, status, active, valid, None, k, cols, ops.cast(tol, dtype), flags, given, dtype)


def _triangular_solve_field(
    A, b, x, status, *, active_n=None, lower=True, trans=False, unit_diagonal=False, diag_tol=0.0, valid=None
):
    """Solve the leading ``k x k`` triangle of ``A`` for ``b`` into ``x`` on the device, with no host read.

    ``A`` is a zero-offset scalar field of shape ``(rows, cols)``,
    ``rows >= cols >= 1``; ``b`` and ``x`` are zero-offset scalar fields with
    at least ``cols`` elements, all of one float dtype; ``status`` is a 0-D
    i32 field. ``k`` is ``active_n``: a Python int (``cols`` when None) or a
    separate 0-D i32 field read on the device; outside ``[0, cols]`` it sets
    status 1. ``lower``, ``trans`` and ``unit_diagonal`` select the triangle
    as in :func:`triangular_solve`, and ``diag_tol`` (a non-negative Python
    number; a negative one raises ``TaichiTypeError``) is the absolute pivot
    tolerance. Status 0 on success, 1 for a pivot ``p`` with
    ``p == 0`` or ``|p| <= diag_tol``, 2 for an infinite or NaN value read.
    On failure ``x[:k]`` is zero and ``x[k:]`` is not written. When
    ``valid`` (a 0-D integer field) holds 0, nothing is written.
    """
    flags = (lower, trans, unit_diagonal)
    _check_flags(*flags)
    if isinstance(diag_tol, bool):
        raise TaichiTypeError("triangular_solve_field: diag_tol must be a number, got bool")
    if isinstance(diag_tol, (int, float)) and diag_tol < 0:
        raise TaichiTypeError(f"triangular_solve_field: diag_tol must be >= 0, got {diag_tol!r}")
    da, db, dx = map(linalg.describe, (A, b, x))
    if dx.aliases(da) or dx.aliases(db):
        raise linalg.FieldLayoutError("x must not share storage with A or b")
    if any(d.kind != "scalar" or any(d.offset) or d.dtype != da.dtype for d in (da, db, dx)):
        raise linalg.FieldLayoutError("A, b and x must be zero-offset scalar fields of one float dtype")
    if len(da.shape) != 2 or not 1 <= da.shape[1] <= da.shape[0]:
        raise linalg.FieldLayoutError("A must have shape (rows, cols) with rows >= cols >= 1")
    cols = da.shape[1]
    if any(len(d.shape) != 1 or d.shape[0] < cols for d in (db, dx)):
        raise linalg.FieldLayoutError("b and x must be vectors with at least cols elements")
    ds = linalg._describe(status, (types.i32,), "status must have dtype i32")
    if ds.kind != "scalar" or ds.shape:
        raise linalg.FieldLayoutError("status must be a 0-D i32 field")
    k = cols if active_n is None else active_n
    active = None
    if type(k) is not int:
        active, k = k, 0
        dk = linalg._describe(active, (types.i32,), "active_n must have dtype i32")
        if dk.kind != "scalar" or dk.shape or ds.aliases(dk):
            raise linalg.FieldLayoutError("active_n must be a separate 0-D i32 field")
    elif not 0 <= k <= cols:
        k = -1
    if valid is not None:
        dv = linalg._describe(valid, types.integer_types, "valid must have an integer dtype")
        if dv.kind != "scalar" or dv.shape or ds.aliases(dv):
            raise linalg.FieldLayoutError("valid must be a separate 0-D integer field")
    given = (active is not None, valid is not None)
    args = (k, cols, diag_tol, flags, given, da.dtype)
    fields = (A, b, x, status, active, valid)
    views = linalg._optional_views(*((field, ()) for field in fields))
    if views is None:
        _field_kernel(*fields, *args)
    else:
        flat = views[0]
        views[0] = _FieldView(flat.ptr, flat.nbytes, da.shape, flat.element_type)
        # Absent device scalars are never read. The status view supplies their argument type.
        _view_kernel(*(v if v is not None else views[3] for v in views), *args)
