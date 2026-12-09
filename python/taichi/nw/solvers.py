# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Small local linear solvers: operations, factor values and status codes.

Operations, called inside kernels and ``ti.func`` on local matrices and
vectors (each a native operation on x64, arm64 and CUDA unless noted):

* ``lu_factor(A, equilibrate=True, pivoting=None, pivot_tol=None)`` and
  ``lu_solve(factor, b, *, scaled=True)``: partial-pivot LU for orders 1 through 9. The
  right-hand side may be a vector or a matrix with 1 through 9 columns.
  Pass scaled=False when the factor has unit scales. Both are inlined into
  the calling kernel on every backend; see ``taichi.nw._lu``.
* ``triangular_solve(A, b, lower=True, trans=False, unit_diagonal=False,
  diag_tol=0.0)``: one triangle of an ``n x n`` matrix, ``1 <= n <= 16``;
  returns ``(x, status)``.
* ``cholesky_factor(A, diag_tol=0.0)`` and ``cholesky_solve(factor, b)``: of
  the lower triangle of an ``n x n`` matrix, ``1 <= n <= 32``.
* ``sym_eigvals(A, active_n=None)`` and ``sym_lstsq(A, b, active_n=None,
  rcond=None)``: eigenvalues and minimum-norm least-squares solution of the
  leading ``active_n x active_n`` block of a symmetric ``N x N`` matrix,
  ``1 <= N <= 9``, ``active_n`` read at run time.
* ``givens_rotation(a, b)``: ``(c, s, r)`` of a real plane rotation; plain
  Taichi code, on every backend.

The tolerances keep their meaning across operations: ``pivot_tol`` of
``lu_factor`` bounds a pivot relative to its equilibrated row (default 16
machine epsilons), or by magnitude without equilibration (default zero); ``diag_tol`` of ``triangular_solve`` and
``cholesky_factor`` is absolute, on a diagonal value (default 0); ``rcond`` of
``sym_lstsq`` is relative to the largest eigenvalue magnitude (default
``eps * active_n``, as ``numpy.linalg.lstsq(rcond=None)``).

A solve with a factor whose ``status`` is not ``STATUS_OK`` returns zeros in the RHS shape; the factor's status tells the caller so. A failed
``triangular_solve`` or ``sym_lstsq`` returns zeros together with its own
status. Each operation's module documentation (``taichi.nw._lu``,
``_triangular``, ``_cholesky``, ``_anderson_ls``) gives the arithmetic, the
handling of infinite and NaN values and the status codes it sets. Wrong
operand types or shapes raise ``TaichiTypeError``; a call outside kernels and
``ti.func``, an unsupported option, a backend without the native bodies or a
kernel compiled for automatic differentiation raises ``TaichiSyntaxError``;
a negative Python number as ``diag_tol`` of ``cholesky_factor`` raises
``TaichiTypeError`` like the other operand errors. With a valid factor,
``lu_solve`` and ``cholesky_solve`` pass an infinite or NaN right-hand side
through to the result.

``LUFactor`` and ``CholeskyFactor`` are local values inside kernels and
``ti.func``: a fixed tuple of ordinary local variables (matrices, vectors and
scalars) wrapped in a Python object, with no struct type in the IR. Assigning
one to a new variable copies it, reassigning copies member by member, and a
``ti.func`` receives a copy and may return one. ``fac.lu = m`` or
``fac.status = s`` inside a kernel writes that member, like a struct member;
the attributes cannot be rebound in Python.

A factor is built from its members with ``from_tuple(values, n, dtype)`` and
taken apart with ``as_tuple()``, both in the member order of the native
operations that produce them. ``LUFactorFields`` and ``CholeskyFactorFields``
keep one factor per element of a shape across kernels, in one dense field per
member; ``load`` and ``store`` move a factor inside kernels and ``ti.func``.
Whether a stored factor still matches its matrix after the matrix changes is
the caller's: nothing tracks the source matrix.

Status codes (``status`` member, i32): ``STATUS_OK`` 0, ``STATUS_ZERO_PIVOT``
1 (zero or below-threshold pivot), ``STATUS_NONFINITE`` 2 (non-finite input),
``STATUS_NOT_SPD`` 3 (not positive definite). Negative codes are reserved for
states that are not the result of a factorization; ``STATUS_UNINITIALIZED``
(-1) is the first of them and marks a factor that was never written, so that
``ok`` is false for it.

``ti.nw.capabilities()`` lists what is available; code that may run on
another build checks it there.
"""

from taichi.lang import impl as _impl
from taichi.lang import kernel_impl as _kernel_impl
from taichi.lang.exception import TaichiSyntaxError as _TaichiSyntaxError
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.lang.matrix import Matrix as _Matrix
from taichi.lang.matrix import Vector as _Vector
from taichi.lang.util import cook_dtype as _cook_dtype
from taichi.types import primitive_types as _primitive_types

STATUS_UNINITIALIZED = -1
STATUS_OK = 0
STATUS_ZERO_PIVOT = 1
STATUS_NONFINITE = 2
STATUS_NOT_SPD = 3


def _check_structure(owner, n, dtype):
    """Validate ``n`` and ``dtype``; return the cooked dtype."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"{owner}: n must be an integer >= 1, got {n!r}")
    dtype = _cook_dtype(dtype)
    if dtype not in (_primitive_types.f32, _primitive_types.f64):
        raise _TaichiTypeError(f"{owner} supports f32 and f64, got {dtype}")
    return dtype


def _member_type(kind, n, dtype):
    """Shape and element type of a member of kind ``kind``."""
    i32 = _primitive_types.i32
    return {
        "matrix": ((n, n), dtype),
        "index_vector": ((n,), i32),
        "vector": ((n,), dtype),
        "status": ((), i32),
        "scalar": ((), dtype),
    }[kind]


def _describe(shape, dtype):
    if not shape:
        return f"a scalar of {dtype}"
    if len(shape) == 1:
        return f"a {shape[0]}-vector of {dtype}"
    return f"a {'x'.join(str(s) for s in shape)} matrix of {dtype}"


def _member_expr(owner, name, value, shape, dtype):
    """``value`` as a Taichi expression of the member type, or TaichiTypeError.

    A Python number is accepted for a scalar member and becomes a constant of
    the member's type (an integer only for i32 members).
    """
    if not shape and isinstance(value, (int, float)) and not isinstance(value, bool):
        if dtype == _primitive_types.i32 and not isinstance(value, int):
            raise _TaichiTypeError(f"{owner}.{name} must be {_describe(shape, dtype)}, got {value!r}")
        return _Expr(value, dtype=dtype)
    expr = _Expr(value)
    actual_shape = tuple(expr.get_shape()) if expr.is_tensor() else ()
    actual_dtype = expr.element_type()
    if actual_shape != shape or actual_dtype != dtype:
        raise _TaichiTypeError(
            f"{owner}.{name} must be {_describe(shape, dtype)}, got {_describe(actual_shape, actual_dtype)}"
        )
    return expr


def _member(index, doc):
    return property(lambda self: self._values[index], doc=doc)


class _Factor:
    """Local value made of the members named in ``_MEMBERS``, in that order."""

    _MEMBERS = ()

    def __init__(self, values, n, dtype):
        # Members are already checked Taichi expressions.
        self._values = tuple(values)
        self._n = n
        self._dtype = dtype

    @classmethod
    def from_tuple(cls, values, n, dtype):
        """A factor of order ``n`` and ``dtype`` (f32 or f64) from its members.

        ``values`` holds the members in the order of ``as_tuple()``; each must
        have exactly the member's shape and element type. Inside kernels and
        ``ti.func`` only.
        """
        owner = cls.__name__
        dtype = _check_structure(owner, n, dtype)
        if not _impl.inside_kernel():
            raise _TaichiSyntaxError(f"{owner} values exist only inside kernels and ti.func")
        values = tuple(values)
        if len(values) != len(cls._MEMBERS):
            names = ", ".join(name for name, _ in cls._MEMBERS)
            raise _TaichiTypeError(f"{owner} has {len(cls._MEMBERS)} members ({names}), got {len(values)} values")
        exprs = tuple(
            _member_expr(owner, name, value, *_member_type(kind, n, dtype))
            for (name, kind), value in zip(cls._MEMBERS, values)
        )
        return cls(exprs, n, dtype)

    @property
    def n(self):
        """Order of the factored matrix (a Python int)."""
        return self._n

    @property
    def dtype(self):
        """Floating-point type of the factor (``ti.f32`` or ``ti.f64``)."""
        return self._dtype

    @property
    def ok(self):
        """Whether ``status`` is ``STATUS_OK``; usable as ``if fac.ok:``."""
        return self.status == STATUS_OK

    def as_tuple(self):
        """The members, in the order of ``from_tuple``."""
        return self._values

    def _ti_expr_init(self):
        return type(self)(tuple(_impl.expr_init(value) for value in self._values), self._n, self._dtype)

    def _assign(self, other):
        if type(other) is not type(self) or other._n != self._n or other._dtype != self._dtype:
            raise _TaichiTypeError(f"cannot assign {other!r} to a variable holding {self!r}")
        for mine, theirs in zip(self._values, other._values):
            mine._assign(theirs)
        return self

    def __repr__(self):
        return f"ti.nw.solvers.{type(self).__name__}[n={self._n}, {self._dtype}]"


class LUFactor(_Factor):
    """LU factor of an ``n x n`` matrix, with row permutation and scaling.

    Members, in order: ``lu`` (n x n; L unit-lower and U packed, row-major),
    ``perm`` (i32 n-vector), ``row_scale`` and ``col_scale`` (n-vectors, all
    ones when not equilibrated), ``status`` (i32) and ``min_scaled_pivot``.
    """

    _MEMBERS = (
        ("lu", "matrix"),
        ("perm", "index_vector"),
        ("row_scale", "vector"),
        ("col_scale", "vector"),
        ("status", "status"),
        ("min_scaled_pivot", "scalar"),
    )

    lu = _member(0, "Packed L (unit lower) and U factors, n x n.")
    perm = _member(1, "Row permutation, i32 n-vector.")
    row_scale = _member(2, "Row scaling, n-vector.")
    col_scale = _member(3, "Column scaling, n-vector.")
    status = _member(4, "Status code, i32.")
    min_scaled_pivot = _member(5, "Smallest scaled pivot.")


class CholeskyFactor(_Factor):
    """Cholesky factor of a symmetric ``n x n`` matrix.

    Members, in order: ``l`` (n x n, lower triangular) and ``status`` (i32).
    """

    _MEMBERS = (
        ("l", "matrix"),
        ("status", "status"),
    )

    l = _member(0, "Lower-triangular factor, n x n.")
    status = _member(1, "Status code, i32.")


def _member_field(member_shape, member_dtype, shape, offset):
    if not member_shape:
        return _impl.field(member_dtype, shape=shape, offset=offset)
    if len(member_shape) == 1:
        return _Vector.field(member_shape[0], member_dtype, shape=shape, offset=offset)
    return _Matrix.field(member_shape[0], member_shape[1], member_dtype, shape=shape, offset=offset)


class _FactorFields:
    """One dense field per member of ``_FACTOR``, all of one shape and offset."""

    _FACTOR = None

    def __init__(self, n, dtype, shape, *, offset=None):
        owner = type(self).__name__
        dtype = _check_structure(owner, n, dtype)
        if _impl.inside_kernel():
            raise _TaichiSyntaxError(f"{owner} allocates fields; create it outside kernels")
        self.n = n
        self.dtype = dtype
        self.shape = shape
        self.offset = offset
        fields = []
        for name, kind in self._FACTOR._MEMBERS:
            field = _member_field(*_member_type(kind, n, dtype), shape, offset)
            setattr(self, name, field)
            fields.append(field)
        self._fields = tuple(fields)
        self.status.fill(STATUS_UNINITIALIZED)

    def load(self, *idx):
        """The factor stored at ``idx`` (unpacked indices or one ``ti.grouped`` index).

        Inside kernels and ``ti.func`` only. A slot never stored has status
        ``STATUS_UNINITIALIZED``, so its ``ok`` is false.
        """
        owner = type(self).__name__
        if not _impl.inside_kernel():
            raise _TaichiSyntaxError(f"{owner}.load is available only inside kernels and ti.func")
        values = tuple(_impl.subscript(None, field, *idx) for field in self._fields)
        return self._FACTOR.from_tuple(values, self.n, self.dtype)

    def store(self, factor, *idx):
        """Copy ``factor`` into the slot at ``idx``; inside kernels and ``ti.func`` only.

        ``factor`` must be of this container's kind, order and dtype.
        """
        owner = type(self).__name__
        if not _impl.inside_kernel():
            raise _TaichiSyntaxError(f"{owner}.store is available only inside kernels and ti.func")
        if not isinstance(factor, self._FACTOR) or factor.n != self.n or factor.dtype != self.dtype:
            raise _TaichiTypeError(f"{owner}(n={self.n}, {self.dtype}) cannot store {factor!r}")
        for field, value in zip(self._fields, factor.as_tuple()):
            _impl.subscript(None, field, *idx)._assign(value)


@_kernel_impl.data_oriented
class LUFactorFields(_FactorFields):
    """Fields that keep an ``LUFactor`` per element of ``shape`` across kernels.

    ``LUFactorFields(n, dtype, shape, offset=None)`` allocates the dense fields
    ``lu``, ``perm``, ``row_scale``, ``col_scale``, ``status`` and
    ``min_scaled_pivot`` (the member types of ``LUFactor``), each of ``shape``
    and ``offset``; ``status`` starts at ``STATUS_UNINITIALIZED``. ``load`` and
    ``store`` move one factor; nothing tracks the matrix a stored factor came
    from.
    """

    _FACTOR = LUFactor


@_kernel_impl.data_oriented
class CholeskyFactorFields(_FactorFields):
    """Fields that keep a ``CholeskyFactor`` per element of ``shape`` across kernels.

    ``CholeskyFactorFields(n, dtype, shape, offset=None)`` allocates the dense
    fields ``l`` and ``status`` of ``shape`` and ``offset``; ``status`` starts
    at ``STATUS_UNINITIALIZED``. ``load`` and ``store`` move one factor;
    nothing tracks the matrix a stored factor came from.
    """

    _FACTOR = CholeskyFactor


# The operations build the factor classes above, so they are imported last.
# pylint: disable=wrong-import-position
from taichi.nw._anderson_ls import sym_eigvals, sym_lstsq  # noqa: E402
from taichi.nw._cholesky import cholesky_factor, cholesky_solve  # noqa: E402
from taichi.nw._lu import lu_factor, lu_solve  # noqa: E402
from taichi.nw._triangular import givens_rotation, triangular_solve  # noqa: E402

__all__ = [
    "CholeskyFactor",
    "CholeskyFactorFields",
    "LUFactor",
    "LUFactorFields",
    "STATUS_NONFINITE",
    "STATUS_NOT_SPD",
    "STATUS_OK",
    "STATUS_UNINITIALIZED",
    "STATUS_ZERO_PIVOT",
    "cholesky_factor",
    "cholesky_solve",
    "givens_rotation",
    "lu_factor",
    "lu_solve",
    "sym_eigvals",
    "sym_lstsq",
    "triangular_solve",
]
