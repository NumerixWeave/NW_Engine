# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Symmetric eigenvalues and least squares of bounded size.

Two local operations for small symmetric systems whose size is known only at
run time, such as the Gram system of an Anderson mixing window, and two
drivers that run them on fields in one launch without a host read:

* :func:`sym_eigvals`: eigenvalues of the leading ``k x k`` block of a
  symmetric matrix, ascending, as ``numpy.linalg.eigvalsh`` returns them.
* :func:`sym_lstsq`: minimum-norm least-squares solution of ``A x = b`` for
  the symmetric block, as ``numpy.linalg.lstsq`` returns it for the same
  ``rcond``, with the rank.
* :func:`sym_eigvals_field` and :func:`sym_lstsq_field`: the same on dense
  fields, in a kernel of one thread.

The matrix is a local ``N x N`` matrix with ``1 <= N <= 9`` (f32 or f64);
``N`` is the capacity and ``active_n`` (``0 <= k <= N``, read at run time)
the order of the block in use. Only the lower triangle of the block is read
(``A[i, j]`` with ``j <= i < k``): the caller symmetrizes, and entries
outside the block, NaNs included, take no part. Output entries from ``k`` on
are zero.

Both run one native body each (cyclic Jacobi rotations on the block scaled
by its largest magnitude), whose instructions carry no fast-math flags and
which test finiteness on bit patterns, so they behave the same in kernels
compiled with ``fast_math``. The eigenvalues are those of a matrix within a
small multiple of ``k * eps * |A|`` of ``A``, the accuracy of
``numpy.linalg.eigvalsh``; the two agree to that bound, which is absolute
in the largest eigenvalue. The solve applies the pseudo-inverse through the
eigenvectors, which for a symmetric matrix is the solution a singular value
decomposition gives; no ``A^T A`` is formed and nothing is regularized. Its
solution agrees with that of ``numpy.linalg.lstsq`` to a small multiple of
``k * eps * cond``, with ``cond`` the ratio of the largest to the smallest
kept ``|eigenvalue|`` (``cond**2`` when ``b`` has a part outside the range
of a rank-deficient ``A``), provided no eigenvalue lies within rounding of
the cutoff; an eigenvalue at the cutoff may be kept by one and dropped by
the other.

Status (i32, the codes of ``ti.nw.solvers``): ``STATUS_OK`` 0;
``STATUS_ZERO_PIVOT`` 1 when ``active_n`` is outside ``[0, N]`` or the
iteration did not converge; ``STATUS_NONFINITE`` 2 when an entry that is
read (of the block, of ``b[:k]``, or ``rcond``) is infinite or NaN, or a
result overflows. With a status other than 0 every output is zero.
``active_n == 0`` and an all-zero block give zero outputs with status 0.

Native on x64, arm64 and CUDA; other backends and differentiated kernels
raise ``TaichiSyntaxError`` when the kernel is compiled.
"""

from taichi.lang import impl as _impl
from taichi.lang.exception import TaichiSyntaxError as _TaichiSyntaxError
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.lang.field import Field as _Field
from taichi.lang.kernel_impl import func as _func
from taichi.lang.kernel_impl import kernel as _kernel
from taichi.lang.matrix import make_matrix as _make_matrix
from taichi.lang.ops import cast as _cast
from taichi.nw import _native
from taichi.nw.linalg import FieldLayoutError as _FieldLayoutError
from taichi.nw.linalg import _describe, _enabled, _optional_views, _validity_flag
from taichi.nw.linalg import describe as _describe_float
from taichi.types import primitive_types as _primitive_types
from taichi.types.annotations import template as _template
from taichi.types.ndarray_type import NdarrayType as _NdarrayType

# Largest order of the matrix container; the native bodies keep work
# matrices of this order.
MAX_ORDER = 9

_FLOAT_TYPES = (_primitive_types.f32, _primitive_types.f64)
_FLAG_TYPES = (_primitive_types.i32, _primitive_types.i64, _primitive_types.u1, _primitive_types.i8)


def _epsilon(dtype):
    """Machine epsilon of the float type ``dtype``."""
    return 2.0**-23 if dtype == _primitive_types.f32 else 2.0**-52


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _matrix(name, A):
    """``A`` as an expression, its order and its element type, or TaichiTypeError."""
    if not _impl.inside_kernel():
        raise _TaichiSyntaxError(f"{name} is available only inside kernels and ti.func")
    expr = _Expr(A)
    shape = tuple(expr.get_shape()) if expr.is_tensor() else ()
    dtype = expr.element_type()
    if dtype not in _FLOAT_TYPES:
        raise _TaichiTypeError(f"{name} supports f32 and f64, got {dtype}")
    if len(shape) != 2 or shape[0] != shape[1] or not 1 <= shape[0] <= MAX_ORDER:
        raise _TaichiTypeError(f"{name}: A must be a square matrix of order 1 to {MAX_ORDER}, got shape {shape}")
    return expr, shape[0], dtype


def _active(name, active_n, n):
    """The active order as an i32 operand: ``n`` when not given, a constant for a Python int.

    A Python int outside ``[0, n]`` raises TaichiTypeError, since as an i32
    constant it could be narrowed into the range; a value of the kernel is
    checked by the native body.
    """
    if active_n is None:
        active_n = n
    if _is_int(active_n):
        if not 0 <= active_n <= n:
            raise _TaichiTypeError(f"{name}: active_n must be in [0, {n}], got {active_n}")
        return _Expr(active_n, dtype=_primitive_types.i32)
    return _Expr(active_n)


def sym_eigvals(A, *, active_n=None):
    """Eigenvalues of the leading ``active_n x active_n`` block of the symmetric matrix ``A``.

    ``A`` is a local ``N x N`` matrix, ``1 <= N <= 9``, f32 or f64, of which
    the lower triangle of the block is read. ``active_n`` is a Python int in
    ``[0, N]`` (another raises ``TaichiTypeError``) or an i32 scalar of the
    kernel (outside ``[0, N]``: status 1), and defaults to ``N``.

    Returns ``(evals, status)``: ``evals`` is an ``N``-vector of the dtype of
    ``A`` holding the eigenvalues in ascending order in ``evals[:active_n]``
    and zeros after them; ``status`` is the i32 code described in the module.
    Inside kernels and ``ti.func`` only.
    """
    name = "ti.nw.solvers.sym_eigvals"
    A, n, _ = _matrix(name, A)
    evals, status = _native.insert("sym_eigvals_bounded", (A, _active(name, active_n, n)), name)
    return evals, status


def sym_lstsq(A, b, *, active_n=None, rcond=None):
    """Minimum-norm least-squares solution of ``A x = b`` on the leading ``active_n x active_n`` block.

    ``A`` is as in :func:`sym_eigvals` and may be definite, semi-definite or
    indefinite; ``b`` is an ``N``-vector of the dtype of ``A``, of which
    ``b[:active_n]`` is read. Eigenvalues with
    ``|eigenvalue| <= rcond * max |eigenvalue|`` are treated as zero.
    ``rcond`` is a Python number or a scalar of the dtype of ``A``; a
    negative value acts as zero. It defaults to ``eps * active_n`` with
    ``eps`` the machine epsilon of the dtype, the default of
    ``numpy.linalg.lstsq(..., rcond=None)`` for a matrix of that dtype and
    order.

    Returns ``(x, rank, status)``: ``x`` is an ``N``-vector with the solution
    in ``x[:active_n]`` and zeros after it, ``rank`` (i32) the number of
    eigenvalues kept, ``status`` the i32 code described in the module.
    Inside kernels and ``ti.func`` only.
    """
    name = "ti.nw.solvers.sym_lstsq"
    A, n, dtype = _matrix(name, A)
    if active_n is None:
        active_n = n
    if rcond is None:
        if _is_int(active_n):
            rcond = _Expr(_epsilon(dtype) * active_n, dtype=dtype)
        else:
            rcond = _cast(_Expr(active_n), dtype) * _Expr(_epsilon(dtype), dtype=dtype)
    elif isinstance(rcond, (int, float)) and not isinstance(rcond, bool):
        rcond = _Expr(float(rcond), dtype=dtype)
    x, rank, status = _native.insert("sym_lstsq_bounded", (A, b, rcond, _active(name, active_n, n)), name)
    return x, rank, status


# Field drivers. A kernel of one thread loads the fields into local values,
# runs the local operation and stores its results. The body is shared by two
# kernels: one takes the fields as flat arrays of their scalars (field views,
# see taichi.nw.linalg), where element (i, j) of the matrix is at i * n + j
# and a 0-D field is element 0; the other takes the fields themselves. `at`
# is 0 on the first route and None on the second.


def _load_matrix(A, n, dtype, at):
    """The local ``n x n`` matrix of the field or array ``A``."""
    if at is None:
        rows = [[_impl.subscript(None, A, i, j) for j in range(n)] for i in range(n)]
    else:
        rows = [[_impl.subscript(None, A, i * n + j) for j in range(n)] for i in range(n)]
    return _make_matrix(rows, dtype)


def _load_vector(b, n, dtype):
    """The local ``n``-vector of the 1-D field or array ``b``."""
    return _make_matrix([_impl.subscript(None, b, i) for i in range(n)], dtype)


def _store_vector(out, value, n):
    """Store the local ``n``-vector ``value`` in the 1-D field or array ``out``."""
    for i in range(n):
        _impl.subscript(None, out, i)._assign(_impl.subscript(None, value, i))


def _solve(A, b, k, rcond_value, has_rcond, dtype):
    """:func:`sym_lstsq` with ``rcond_value`` (an f64 kernel argument) when ``has_rcond``, else its default."""
    rcond = _cast(rcond_value, dtype) if has_rcond else None
    return sym_lstsq(A, b, active_n=k, rcond=rcond)


@_func
def _eigvals_body(
    A: _template(),
    evals: _template(),
    status: _template(),
    active: _template(),
    valid: _template(),
    k_value,
    n: _template(),
    given: _template(),
    at: _template(),
    dtype: _template(),
):
    # given says whether active and valid were passed; an absent one is not read.
    if _enabled(valid, at, _impl.static(given[1])) != 0:
        k = k_value
        if _impl.static(given[0]):
            k = active[at]
        w, st = sym_eigvals(_load_matrix(A, n, dtype, at), active_n=k)
        _store_vector(evals, w, n)
        status[at] = st


@_func
def _lstsq_body(
    A: _template(),
    b: _template(),
    x: _template(),
    rank: _template(),
    status: _template(),
    active: _template(),
    valid: _template(),
    k_value,
    rcond_value,
    n: _template(),
    given: _template(),
    at: _template(),
    dtype: _template(),
):
    # given says whether active, valid and rcond were passed.
    if _enabled(valid, at, _impl.static(given[1])) != 0:
        k = k_value
        if _impl.static(given[0]):
            k = active[at]
        matrix = _load_matrix(A, n, dtype, at)
        rhs = _load_vector(b, n, dtype)
        sol, rk, st = _solve(matrix, rhs, k, rcond_value, given[2], dtype)
        _store_vector(x, sol, n)
        rank[at] = rk
        status[at] = st


@_kernel
def _eigvals_view_kernel(
    A: _NdarrayType(),
    evals: _NdarrayType(),
    status: _NdarrayType(),
    active: _NdarrayType(),
    valid: _NdarrayType(),
    k_value: _primitive_types.i32,
    n: _template(),
    given: _template(),
    dtype: _template(),
):
    _eigvals_body(A, evals, status, active, valid, k_value, n, given, 0, dtype)


@_kernel
def _eigvals_kernel(
    A: _template(),
    evals: _template(),
    status: _template(),
    active: _template(),
    valid: _template(),
    k_value: _primitive_types.i32,
    n: _template(),
    given: _template(),
    dtype: _template(),
):
    _eigvals_body(A, evals, status, active, valid, k_value, n, given, None, dtype)


@_kernel
def _lstsq_view_kernel(
    A: _NdarrayType(),
    b: _NdarrayType(),
    x: _NdarrayType(),
    rank: _NdarrayType(),
    status: _NdarrayType(),
    active: _NdarrayType(),
    valid: _NdarrayType(),
    k_value: _primitive_types.i32,
    rcond_value: _primitive_types.f64,
    n: _template(),
    given: _template(),
    dtype: _template(),
):
    _lstsq_body(A, b, x, rank, status, active, valid, k_value, rcond_value, n, given, 0, dtype)


@_kernel
def _lstsq_kernel(
    A: _template(),
    b: _template(),
    x: _template(),
    rank: _template(),
    status: _template(),
    active: _template(),
    valid: _template(),
    k_value: _primitive_types.i32,
    rcond_value: _primitive_types.f64,
    n: _template(),
    given: _template(),
    dtype: _template(),
):
    _lstsq_body(A, b, x, rank, status, active, valid, k_value, rcond_value, n, given, None, dtype)


def _matrix_field(name, A):
    """Order, dtype and descriptor of the matrix field ``A``, a dense ``(N, N)`` scalar field."""
    d = _describe_float(A)
    if (
        d.kind != "scalar"
        or len(d.shape) != 2
        or d.shape[0] != d.shape[1]
        or not 1 <= d.shape[0] <= MAX_ORDER
        or d.offset != (0, 0)
    ):
        raise _FieldLayoutError(
            f"{name}: A must be a scalar field of shape (N, N) with 1 <= N <= {MAX_ORDER} and offset 0, "
            f"got a {d.kind} field of shape {d.shape}+{d.offset}"
        )
    return d.shape[0], d.dtype, d


def _vector_field(name, role, field, n, dtype):
    d = _describe_float(field)
    if d.kind != "scalar" or d.shape != (n,) or d.offset != (0,):
        raise _FieldLayoutError(
            f"{name}: {role} must be a scalar field of shape ({n},) with offset 0, "
            f"got a {d.kind} field of shape {d.shape}+{d.offset}"
        )
    if d.dtype != dtype:
        raise _FieldLayoutError(f"{name}: {role} must have the dtype of A {dtype}, got {d.dtype}")
    return d


def _int_scalar_field(name, role, field):
    d = _describe(field, (_primitive_types.i32,), f"{name}: {role} must be an i32 field")
    if d.kind != "scalar" or d.shape != ():
        raise _FieldLayoutError(f"{name}: {role} must be a 0-D i32 field (ti.field(ti.i32, shape=()))")
    return d


def _control_operands(name, active_n, valid, n, inputs):
    """Kernel arguments ``(active field or None, active number)`` of ``active_n``.

    Appends the descriptors of an ``active_n`` field and of ``valid`` to
    ``inputs``, a list of ``(role, descriptor)``.
    """
    active, k_value = None, n
    if isinstance(active_n, _Field):
        active = active_n
        inputs.append(("active_n", _int_scalar_field(name, "active_n", active_n)))
    elif _is_int(active_n):
        # The number becomes an i32 kernel argument; out of range it would be
        # narrowed, not rejected.
        if not 0 <= active_n <= n:
            raise _TaichiTypeError(f"{name}: active_n must be in [0, {n}], got {active_n}")
        k_value = active_n
    elif active_n is not None:
        raise _TaichiTypeError(
            f"{name}: active_n must be an int or a 0-D i32 field, got {type(active_n).__name__}"
        )
    if valid is not None:
        _validity_flag(valid)
        inputs.append(("valid", _describe(valid, _FLAG_TYPES, "valid must be an integer field")))
    return active, k_value


def _check_storage(name, outputs, inputs):
    """Raise unless every output is stored apart from every input and every other output.

    The kernels load every input before they store an output, and on the
    field-view route the compiler takes different array arguments to be
    different storage, so an output stored in an input is rejected instead
    of being given a meaning.
    """
    for i, (role, d) in enumerate(outputs):
        for other, do in inputs:
            if d.aliases(do):
                raise _FieldLayoutError(f"{name}: output {role} is stored in {other}")
        for other, do in outputs[i + 1 :]:
            if d.aliases(do):
                raise _FieldLayoutError(f"{name}: outputs {role} and {other} share storage")


def sym_eigvals_field(A, evals, status, *, active_n=None, valid=None):
    """``evals, status <- sym_eigvals(A, active_n=active_n)`` on the device, with no host read or wait.

    ``A`` is a dense scalar field of shape ``(N, N)``, ``1 <= N <= 9``, f32
    or f64; ``evals`` a scalar field of shape ``(N,)`` of the same dtype;
    ``status`` a 0-D i32 field; all with offset 0. ``active_n`` is a Python
    int in ``[0, N]`` (another raises ``TaichiTypeError`` before the launch)
    or a 0-D i32 field read on the device (outside ``[0, N]``: status 1),
    and defaults to ``N``.
    ``valid`` is a 0-D integer field; when it holds 0 on the device nothing
    is written. The results are those of :func:`sym_eigvals`.

    ``evals`` and ``status`` must share storage with no other operand
    (:class:`taichi.nw.linalg.FieldLayoutError` otherwise, as for a field of
    a destroyed SNode tree). One launch of a kernel of one thread; fields
    that have field views share one compiled kernel per ``N`` and dtype.
    """
    name = "sym_eigvals_field"
    n, dtype, da = _matrix_field(name, A)
    outputs = [
        ("evals", _vector_field(name, "evals", evals, n, dtype)),
        ("status", _int_scalar_field(name, "status", status)),
    ]
    inputs = [("A", da)]
    active, k_value = _control_operands(name, active_n, valid, n, inputs)
    _check_storage(name, outputs, inputs)
    _native.check_native_arch(f"ti.nw.linalg.{name}")
    given = (active is not None, valid is not None)
    views = _optional_views((A, ()), (evals, ()), (status, ()), (active, ()), (valid, ()))
    if views is None:
        _eigvals_kernel(A, evals, status, active, valid, k_value, n, given, dtype)
        return
    # An absent active_n or valid is not read; the view of status fills its argument.
    views = [views[2] if view is None else view for view in views]
    _eigvals_view_kernel(*views, k_value, n, given, dtype)


def sym_lstsq_field(A, b, x, rank, status, *, active_n=None, rcond=None, valid=None):
    """``x, rank, status <- sym_lstsq(A, b, active_n=active_n, rcond=rcond)`` on the device, with no host read or wait.

    ``A``, ``active_n`` and ``valid`` are as in :func:`sym_eigvals_field`;
    ``b`` and ``x`` are scalar fields of shape ``(N,)`` of the dtype of
    ``A``; ``rank`` and ``status`` are 0-D i32 fields. ``rcond`` is a Python
    number (a kernel argument: changing it does not recompile) or None for
    the default of :func:`sym_lstsq`. The results are those of
    :func:`sym_lstsq`.

    ``x``, ``rank`` and ``status`` must share storage with no other operand
    (:class:`taichi.nw.linalg.FieldLayoutError` otherwise); ``b`` may not be
    solved in place.
    """
    name = "sym_lstsq_field"
    n, dtype, da = _matrix_field(name, A)
    outputs = [
        ("x", _vector_field(name, "x", x, n, dtype)),
        ("rank", _int_scalar_field(name, "rank", rank)),
        ("status", _int_scalar_field(name, "status", status)),
    ]
    inputs = [("A", da), ("b", _vector_field(name, "b", b, n, dtype))]
    active, k_value = _control_operands(name, active_n, valid, n, inputs)
    if rcond is not None and (isinstance(rcond, bool) or not isinstance(rcond, (int, float))):
        raise _TaichiTypeError(f"{name}: rcond must be a number or None, got {type(rcond).__name__}")
    _check_storage(name, outputs, inputs)
    _native.check_native_arch(f"ti.nw.linalg.{name}")
    given = (active is not None, valid is not None, rcond is not None)
    rcond_value = 0.0 if rcond is None else float(rcond)
    views = _optional_views((A, ()), (b, ()), (x, ()), (rank, ()), (status, ()), (active, ()), (valid, ()))
    if views is None:
        _lstsq_kernel(A, b, x, rank, status, active, valid, k_value, rcond_value, n, given, dtype)
        return
    # An absent active_n or valid is not read; the view of status fills its argument.
    views = [views[4] if view is None else view for view in views]
    _lstsq_view_kernel(*views, k_value, rcond_value, n, given, dtype)


__all__ = ["MAX_ORDER", "sym_eigvals", "sym_eigvals_field", "sym_lstsq", "sym_lstsq_field"]
