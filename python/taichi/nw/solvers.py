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

Local algorithms (inline Taichi code, tier ``"provisional"`` in ``ti.nw.capabilities()``):

* ``weighted_simplex_project(phi, M, max_iter=None)`` returns a normalized
  vector and status using masked LU solves.
* ``min_curvature_dir(H, active_n, tol, max_iter)`` returns a direction,
  Rayleigh quotient and status from a tridiagonal reduction. ``tol`` sets the eigenvalue
  interval width relative to the largest active entry, with a floor of four
  machine epsilons. ``max_iter`` limits Laguerre steps; 64 is
  enough also for close eigenvalues.
* ``local_trust_minimize(x0, params, evaluate_fn, decrease_fn, *, tol,
  max_iter, ...)``: trust-region minimization of a local energy with
  ``1 <= n <= 9`` unknowns, by Cholesky steps and, where the Hessian is not
  positive definite, steps along its least curvature; returns
  ``(x, status, iterations)``.
* ``local_newton(x0, params, residual_fn, jacobian_fn, *, tol, max_iter,
  ...)``: damped Newton iteration for ``R(x) = 0`` with ``1 <= n <= 9``
  unknowns, the law passed as ``ti.func`` callables, ending by default with
  one full Newton update after convergence; returns ``(x, residual norm,
  status, iterations[, LUFactor of the Jacobian at the converged iterate])``.
  ``linear_solve="direct"`` solves 1 to 3 unknowns by the adjugate,
  ``"row_scaled"`` 1 to 9 by one elimination with few divisions.
* ``local_newton_tangent(x0, params, residual_fn, jacobian_fn, tangent_fn, *,
  tol, max_iter, ...)``: the same iteration with ``"row_scaled"`` steps that
  also returns ``A - B J^{-1} D`` at the converged iterate, solved in the one
  elimination of the last Jacobian; returns ``(x, residual norm, status,
  iterations, C, tangent status)``.
* ``condense_tangent(A, B, factor, D)`` and ``condense_tangent_apply(A, B,
  factor, D, v)``: ``A - B J^{-1} D`` and its product with ``v``, with ``J``
  given by its ``LUFactor``; return ``(value, status)``.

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
``ok`` is false for it. -1, 0 and 2 mean the same in every ``ti.nw`` module;
1 and 3 are local to this module. The module also exports the codes unique
across modules that the local algorithms return: ``STATUS_ITERATION_LIMIT``
16 (iteration limit reached before convergence),
``STATUS_LINE_SEARCH_FAILED`` 17 (no step length met the decrease rule),
``STATUS_OUTSIDE_BOUNDS`` 18 (invalid parameters, zero projection mass, a seed outside
the bounds, or no step length that stays inside them)
and ``STATUS_SINGULAR`` 19 (singular matrix). The
local algorithms ``local_newton``, ``local_newton_tangent``,
``condense_tangent`` and ``condense_tangent_apply`` never return 1 or 3: a factor status
``STATUS_ZERO_PIVOT`` reaches their status as ``STATUS_SINGULAR``, while the
``status`` member of an ``LUFactor`` they return keeps the value the
factorization wrote. Every value is defined in ``taichi.nw._status``, which
lists every code.

``ti.nw.capabilities()`` lists what is available; code that may run on
another build checks it there.
"""

from taichi.lang import impl as _impl
from taichi.lang import kernel_impl as _kernel_impl
from taichi.lang import ops as _ops
from taichi.lang.exception import TaichiSyntaxError as _TaichiSyntaxError
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.lang.matrix import Matrix as _Matrix
from taichi.lang.matrix import Vector as _Vector
from taichi.lang.matrix import make_matrix as _make_matrix
from taichi.lang.util import cook_dtype as _cook_dtype
from taichi.lang.util import taichi_scope as _taichi_scope
from taichi.nw._status import (
    STATUS_ITERATION_LIMIT,
    STATUS_LINE_SEARCH_FAILED,
    STATUS_NONFINITE,
    STATUS_OK,
    STATUS_OUTSIDE_BOUNDS,
    STATUS_SINGULAR,
    STATUS_UNINITIALIZED,
)
from taichi.types import primitive_types as _primitive_types
from taichi.types.annotations import template as _template

# Module-local codes released in 0.1.0; 1 and 3 mean something else in
# ti.nw.spectral (see taichi.nw._status).
STATUS_ZERO_PIVOT = 1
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
from taichi.nw._lu import DEFAULT_PIVOT_TOL as _LU_DEFAULT_PIVOT_TOL  # noqa: E402
from taichi.nw._lu import FACTOR_SOLVE_ORDERS as _FACTOR_SOLVE_ORDERS  # noqa: E402
from taichi.nw._lu import MAX_ORDER as _LU_MAX_ORDER  # noqa: E402
from taichi.nw._lu import _factor_solve, _row_scaled_solve  # noqa: E402
from taichi.nw._lu import lu_factor, lu_solve  # noqa: E402
from taichi.nw._triangular import givens_rotation, triangular_solve  # noqa: E402

# Local algorithms: damped Newton iteration and tangent condensation. Inline
# Taichi code; the linear algebra is lu_factor and lu_solve above.

# Exponent bits of an infinite or NaN value, with the integer type to read
# them; the test holds under fast math, where x != x may be folded away.
_EXPONENT_BITS = {"f32": (_primitive_types.i32, 0x7F800000), "f64": (_primitive_types.i64, 0x7FF0000000000000)}
_I32_MAX = 2**31 - 1


def _float_key(dtype):
    if dtype == _primitive_types.f32:
        return "f32"
    if dtype == _primitive_types.f64:
        return "f64"
    return None


def _shape_of(expr):
    return tuple(expr.get_shape()) if expr.is_tensor() else ()


def _at(value, *indices):
    return _impl.subscript(None, value, *indices)


def _finite(value, dt):
    """Whether the scalar ``value`` of ``dt`` is neither infinite nor NaN (exponent bits)."""
    itype, bits = _EXPONENT_BITS[_float_key(dt)]
    mask = _Expr(bits, dtype=itype)
    return _ops.bit_and(_ops.bit_cast(value, itype), mask) != mask


def _all_of_finite(values, dt):
    """Whether no scalar of the Python list ``values`` is infinite or NaN."""
    finite = None
    for value in values:
        ok = _finite(value, dt)
        finite = ok if finite is None else finite & ok
    return finite


def _all_finite(v, n, dt):
    """Whether no component of the n-vector ``v`` is infinite or NaN (exponent bits)."""
    return _all_of_finite([_at(v, i) for i in range(n)], dt)


def _residual_norm(r, n):
    """Euclidean norm of the n-vector ``r``: ``|r_0|`` for n = 1, else ``sqrt(sum_i r_i^2)``."""
    if n == 1:
        return _ops.abs(_at(r, 0))
    total = _at(r, 0) * _at(r, 0)
    for i in range(1, n):
        total = total + _at(r, i) * _at(r, i)
    return _ops.sqrt(total)


def _status_of(finite, rho, tol):
    """STATUS_NONFINITE, STATUS_OK (rho <= tol) or STATUS_ITERATION_LIMIT (not yet converged) for a residual.

    ``finite`` is whether every component of the residual is finite and
    ``rho`` its norm. STATUS_ITERATION_LIMIT doubles as the running state of
    the iteration: it is final only when the iteration stops on its limit.
    """
    i32 = _primitive_types.i32
    return _ops.select(
        finite,
        _ops.select(rho <= tol, _Expr(STATUS_OK, dtype=i32), _Expr(STATUS_ITERATION_LIMIT, dtype=i32)),
        _Expr(STATUS_NONFINITE, dtype=i32),
    )


def _shared_status(factor_status):
    """A factor's status as the local algorithms return it: STATUS_ZERO_PIVOT (1) becomes STATUS_SINGULAR (19).

    The local algorithms never return the module-local codes 1 and 3; every
    other value, ``STATUS_NONFINITE`` and ``STATUS_UNINITIALIZED`` among
    them, passes through unchanged.
    """
    i32 = _primitive_types.i32
    s = _impl.expr_init(_Expr(factor_status))
    return _ops.select(s == STATUS_ZERO_PIVOT, _Expr(STATUS_SINGULAR, dtype=i32), s)


def _inside(x, lower, upper, n, dt, bounds):
    """Whether ``x`` is finite and ``lower <= x <= upper`` componentwise, for the bounds present."""
    has_lower, has_upper = bounds
    x = _impl.expr_init(x)
    inside = _all_finite(x, n, dt)
    for i in range(n):
        if has_lower:
            inside = inside & (_at(x, i) >= _at(lower, i))
        if has_upper:
            inside = inside & (_at(x, i) <= _at(upper, i))
    return inside


def _admissible(y, lower, upper, n, dt, bounds, has_bounds):
    """Whether ``y`` is finite and, with bounds, inside them."""
    if has_bounds:
        return _inside(y, lower, upper, n, dt, bounds)
    return _all_finite(_impl.expr_init(y), n, dt)


def _law_value(role, value, shape, dt, owner):
    """The value a law function returned, checked against the shape and dtype it must have."""
    expr = _Expr(value)
    actual = _shape_of(expr)
    if actual != shape or expr.element_type() != dt:
        raise _TaichiTypeError(
            f"{owner}: {role} must return {_describe(shape, dt)}, got {_describe(actual, expr.element_type())}"
        )
    return expr


def _law_residual(residual_fn, params, x, n, dt, scalar, owner):
    """``R(x)`` as an n-vector; in the scalar form the law sees ``x[0]`` and returns a scalar."""
    if scalar:
        value = _law_value("residual_fn", residual_fn(_at(x, 0), params), (), dt, owner)
        return _make_matrix([value], dt)
    return _law_value("residual_fn", residual_fn(x, params), (n,), dt, owner)


def _law_jacobian(jacobian_fn, params, x, n, dt, scalar, owner):
    """``J(x)`` as an n x n matrix; in the scalar form the law sees ``x[0]`` and returns a scalar."""
    if scalar:
        value = _law_value("jacobian_fn", jacobian_fn(_at(x, 0), params), (), dt, owner)
        return _make_matrix([[value]], dt)
    return _law_value("jacobian_fn", jacobian_fn(x, params), (n, n), dt, owner)


def _blank_lu_factor(n, dt):
    """An LUFactor of order n with status STATUS_UNINITIALIZED: zero lu and perm, unit scales."""
    return LUFactor.from_tuple(
        (
            _make_matrix([[0.0] * n for _ in range(n)], dt),
            _make_matrix([0] * n, _primitive_types.i32),
            _make_matrix([1.0] * n, dt),
            _make_matrix([1.0] * n, dt),
            STATUS_UNINITIALIZED,
            0.0,
        ),
        n,
        dt,
    )


# Largest order that local_newton solves with inline code (_small_direction or
# _direct_direction) when no factor is returned. _small_direction forms n
# reciprocals of row maxima and works on the row-scaled matrix, where the
# combined native body (_factor_solve, which is lu_factor then lu_solve) does
# the column scaling and the divisions of lu_factor's equilibration (about
# 2 n^2 more divisions).
_SMALL_ORDER = 3
# Orders that local_newton factors and solves with _factor_solve when no
# factor is returned.
_COMBINED_ORDERS = tuple(n for n in _FACTOR_SOLVE_ORDERS if n > _SMALL_ORDER)


def _zeros(n, dt):
    return _make_matrix([_Expr(0.0, dtype=dt)] * n, dt)


def _small_direction(J, r, n, dt):
    """``(factor status, p, exact)`` for ``J p = -r`` with ``1 <= n <= 3``, in straight-line code.

    The status is the one ``lu_factor(J)`` (equilibrated, default pivot
    tolerance) writes, 0, 1 (``STATUS_ZERO_PIVOT``) or 2 (``STATUS_NONFINITE``),
    and ``p`` the step ``-lu_solve(factor, r)``, from the same pivot order and
    pivot test in exact arithmetic; ``exact`` (i32) is 0 where this code cannot
    decide and the caller must use ``lu_factor`` and ``lu_solve``.

    The equivalence. ``lu_factor`` works on ``W = D_r^{-1} J D_c^{-1}`` with
    the row maxima ``D_r`` and the column maxima ``D_c`` of ``R = D_r^{-1} J``,
    and divides each pivot candidate by its row's maximum ``eq`` in ``W``.
    That maximum is 1 for every nonzero row (the largest entry of the row
    gives a column maximum of 1) and 0 for a zero row, whose candidates are 0
    either way, and column ``k`` of ``W`` is that of ``R`` divided by
    ``cs_k``. Hence the pivot of column ``k`` is the first row of largest
    ``|R_pk|``, the pivot test ``|W_kk| / eq_k > tol`` is
    ``|R_kk| > tol * cs_k``, and the elimination of ``R`` with the right-hand
    side ``D_r^{-1} r`` gives the solution without column scaling. The work is
    ``n`` reciprocals of row maxima and ``n`` of pivots, against about
    ``3n^2 + n`` divisions in the factorization and ``3n`` in the solve of
    the native body; the results differ from it by rounding only (``eq`` is
    1 there to within an ulp, and products replace quotients).

    ``exact`` is 0 when the input is finite and a reciprocal or a solution
    component is not (a row maximum or a pivot near the bottom of the
    exponent range, or a zero pivot, which leaves the singular verdict to
    ``lu_factor``). For ``n = 1`` the factor fails exactly when ``J`` is zero
    and ``p = -r / J``; ``exact`` is always 1, and the caller compiles no
    fallback.
    """
    i32 = _primitive_types.i32
    zero = _Expr(0.0, dtype=dt)
    one = _Expr(1.0, dtype=dt)
    init = _impl.expr_init
    a = [[_at(J, i, j) for j in range(n)] for i in range(n)]
    finite = init(_all_of_finite([a[i][j] for i in range(n) for j in range(n)], dt))
    bad_input = _Expr(STATUS_NONFINITE, dtype=i32)
    if n == 1:
        pivot = a[0][0]
        status = _ops.select(
            finite,
            _ops.select(pivot != zero, _Expr(STATUS_OK, dtype=i32), _Expr(STATUS_ZERO_PIVOT, dtype=i32)),
            bad_input,
        )
        p = _make_matrix([init(-(_at(r, 0) / pivot))], dt)
        return init(status), p, _Expr(1, dtype=i32)

    def larger(current, value):
        # lu_factor's max: the candidate wins only if strictly larger.
        return _ops.select(value > current, value, current)

    tol = _Expr(_LU_DEFAULT_PIVOT_TOL[_float_key(dt)], dtype=dt)
    # Row maxima, a zero maximum read as one, and their reciprocals.
    inv_rows = []
    for i in range(n):
        m = zero
        for j in range(n):
            m = larger(m, _ops.abs(a[i][j]))
        m = init(m)
        inv_rows.append(init(one / _ops.select(m > zero, m, one)))
    # Augmented rows of R = D_r^{-1} J | D_r^{-1} r.
    rows = [[init(a[i][j] * inv_rows[i]) for j in range(n)] + [init(_at(r, i) * inv_rows[i])] for i in range(n)]
    col_max = []
    for j in range(n):
        m = zero
        for i in range(n):
            m = larger(m, _ops.abs(rows[i][j]))
        m = init(m)
        col_max.append(init(_ops.select(m > zero, m, one)))
    passed = None
    inv_pivots = []
    for k in range(n):
        if k < n - 1:
            # First row p >= k of largest |R_pk| (lu_factor starts from 0 and row k).
            best = _Expr(k, dtype=i32)
            best_value = zero
            for p in range(k, n):
                magnitude = init(_ops.abs(rows[p][k]))
                take = magnitude > best_value
                best_value = init(_ops.select(take, magnitude, best_value))
                best = init(_ops.select(take, _Expr(p, dtype=i32), best))
            # Exchange rows k and best, as lu_factor does (columns k.. and the right-hand side).
            old_k = rows[k]
            new_k = []
            for c in range(k, n + 1):
                value = old_k[c]
                for p in range(k + 1, n):
                    value = _ops.select(best == p, rows[p][c], value)
                new_k.append(init(value))
            for p in range(k + 1, n):
                rows[p] = rows[p][:k] + [init(_ops.select(best == p, old_k[c], rows[p][c])) for c in range(k, n + 1)]
            rows[k] = old_k[:k] + new_k
        pivot = rows[k][k]
        ok = _ops.abs(pivot) > tol * col_max[k]
        passed = ok if passed is None else passed & ok
        inv_pivot = init(one / pivot)
        inv_pivots.append(inv_pivot)
        for p in range(k + 1, n):
            f = init(rows[p][k] * inv_pivot)
            rows[p] = rows[p][: k + 1] + [init(rows[p][c] - f * rows[k][c]) for c in range(k + 1, n + 1)]
    z = [None] * n
    for step in range(n):
        i = n - 1 - step
        acc = rows[i][n]
        for j in range(i + 1, n):
            acc = acc - rows[i][j] * z[j]
        z[i] = init(acc * inv_pivots[i])
    computed = _all_of_finite(inv_rows + inv_pivots + z, dt)
    status = _ops.select(
        finite,
        _ops.select(passed, _Expr(STATUS_OK, dtype=i32), _Expr(STATUS_ZERO_PIVOT, dtype=i32)),
        bad_input,
    )
    exact = _ops.select(finite, _ops.select(computed, _Expr(1, dtype=i32), _Expr(0, dtype=i32)), _Expr(1, dtype=i32))
    p = _make_matrix([-z[i] for i in range(n)], dt)
    return init(status), p, init(exact)


# Values of local_newton's linear_solve keyword and its default.
_LINEAR_SOLVES = ("pivoted", "direct", "row_scaled")
_DEFAULT_LINEAR_SOLVE = "pivoted"


# Smallest and largest row maximum of a 2x2 or 3x3 Jacobian that
# _direct_direction solves. Within them the products of two and three row
# maxima, times the pivot tolerance or the 6 terms of a determinant, are
# normal numbers.
_DIRECT_ROW_RANGE = {"f32": (2.0**-20, 2.0**40), "f64": (2.0**-200, 2.0**200)}


def _direct_direction(J, r, n, dt):
    """``(status, p)`` for ``J p = -r`` with ``1 <= n <= 3`` from the adjugate of ``J``.

    For n = 2 and 3, ``p = -adj(J) r / det J`` with one reciprocal, of the
    determinant; no row scaling, no pivoting and no branch. For n = 1,
    ``p = -r / J``. With ``m_i = max_j |J_ij|`` and ``M = prod_i m_i``, the
    status is, in this order:

    * ``STATUS_NONFINITE`` (2) if an entry of ``J`` is infinite or NaN;
    * ``STATUS_ZERO_PIVOT`` (1) if an ``m_i`` is outside
      ``_DIRECT_ROW_RANGE`` or ``|det J| <= tol M``, ``tol`` the default pivot
      tolerance of ``lu_factor`` (16 eps); for n = 1 if ``J == 0``;
    * ``STATUS_NONFINITE`` (2) if a component of ``p`` is infinite or NaN;
    * ``STATUS_OK`` (0) otherwise.

    The entries of ``J`` are tested themselves: under fast math a product
    with a constant zero of the Jacobian may be folded away together with the
    infinite or NaN factor. The determinant needs no such test, since the
    range of the ``m_i`` keeps it finite.

    Why a singular ``J`` is always reported, with ``u = eps / 2`` and rounding
    to nearest. Each product of the determinant takes one entry per row, so
    it is at most ``M`` whatever the ratios of the rows, and so are the
    roundings relative to it. If ``det J = 0``, the computed determinant is,
    to first order, at most ``2 u M`` for n = 2 (the two products) and
    ``20 u M`` for n = 3 (12 from the cofactors, 6 from their products with
    the first row, 2 from the first sum; the last sum is itself of order u).
    Both are below ``tol M = 32 u M``. This needs products that do not
    underflow: the range of the ``m_i`` limits what underflow adds, flushed
    subnormals included, to less than ``2^-60 M``. Without the range a
    singular matrix can pass, also one whose rows all have the same scale:
    ``2^-47 [[1, 1, 3 2^-10], [1, 0, 1 + 3 2^-11], [0, 1, 3 2^-11 - 1]]``
    has in f32, with gradual underflow, the computed determinant ``2^-149``,
    that is ``2^-8 M``.
    """
    i32 = _primitive_types.i32
    init = _impl.expr_init
    a = [[_at(J, i, j) for j in range(n)] for i in range(n)]
    b = [_at(r, i) for i in range(n)]
    finite = init(_all_of_finite([a[i][j] for i in range(n) for j in range(n)], dt))
    if n == 1:
        det = init(a[0][0])
        regular = _ops.abs(det) > _Expr(0.0, dtype=dt)
        p = [init(-(b[0] / det))]
    else:
        m = [init(_ops.max(*[_ops.abs(a[i][j]) for j in range(n)])) for i in range(n)]
        if n == 2:
            adj = [[a[1][1], -a[0][1]], [-a[1][0], a[0][0]]]
            det = init(a[0][0] * a[1][1] - a[0][1] * a[1][0])
        else:
            # adj[i][j] is the cofactor of a[j][i], from cyclic indices.
            adj = [[None] * 3 for _ in range(3)]
            for i in range(3):
                for j in range(3):
                    j1, j2, i1, i2 = (j + 1) % 3, (j + 2) % 3, (i + 1) % 3, (i + 2) % 3
                    adj[i][j] = init(a[j1][i1] * a[j2][i2] - a[j1][i2] * a[j2][i1])
            det = init(a[0][0] * adj[0][0] + a[0][1] * adj[1][0] + a[0][2] * adj[2][0])
        threshold = _Expr(_LU_DEFAULT_PIVOT_TOL[_float_key(dt)], dtype=dt)
        for m_i in m:
            threshold = threshold * m_i
        low, high = _DIRECT_ROW_RANGE[_float_key(dt)]
        in_range = (_ops.min(*m) >= _Expr(low, dtype=dt)) & (_ops.max(*m) <= _Expr(high, dtype=dt))
        regular = in_range & (_ops.abs(det) > threshold)
        inv_det = init(_Expr(1.0, dtype=dt) / det)
        p = []
        for i in range(n):
            total = adj[i][0] * b[0]
            for j in range(1, n):
                total = total + adj[i][j] * b[j]
            p.append(init(-(total * inv_det)))
    nonfinite = _Expr(STATUS_NONFINITE, dtype=i32)
    solved = _ops.select(_all_of_finite(p, dt), _Expr(STATUS_OK, dtype=i32), nonfinite)
    verdict = _ops.select(regular, solved, _Expr(STATUS_ZERO_PIVOT, dtype=i32))
    return init(_ops.select(finite, verdict, nonfinite)), _make_matrix(p, dt)


def _negated_column(r, n, dt):
    """``-r`` as an ``n x 1`` matrix."""
    return _make_matrix([[-_at(r, i)] for i in range(n)], dt)


def _negative_zeros(n, dt):
    return _make_matrix([_Expr(-0.0, dtype=dt)] * n, dt)


def _final_columns(r, D, n, dt, polish, k):
    """The right-hand side of the elimination for the tangent: ``[-r | D]`` with ``polish``, else ``D``."""
    first = [[-_at(r, i)] if polish else [] for i in range(n)]
    return _make_matrix([first[i] + [_at(D, i, j) for j in range(k)] for i in range(n)], dt)


def _column(X, n, dt, j):
    return _make_matrix([_at(X, i, j) for i in range(n)], dt)


def _zero_matrix(rows, cols, dt):
    """A zero matrix; a zero size is read as one."""
    return _make_matrix([[_Expr(0.0, dtype=dt)] * max(cols, 1) for _ in range(max(rows, 1))], dt)


def _tangent_blocks(tangent_fn, params, x, n, dt, scalar, m, k):
    """``(A, B, D)`` of ``tangent_fn`` at ``x``, checked."""
    blocks = tangent_fn(_at(x, 0) if scalar else x, params)
    if not isinstance(blocks, (tuple, list)) or len(blocks) != 3:
        raise _TaichiTypeError("local_newton_tangent: tangent_fn must return the three matrices (A, B, D)")
    checked = []
    for role, value, shape in zip("ABD", blocks, ((m, k), (m, n), (n, k))):
        expr = _Expr(value)
        if _shape_of(expr) != shape or expr.element_type() != dt:
            raise _TaichiTypeError(
                f"local_newton_tangent: {role} of tangent_fn must be {_describe(shape, dt)}, "
                f"got {_describe(_shape_of(expr), expr.element_type())}"
            )
        checked.append(expr)
    return tuple(checked)


def _condensed(A, B, X, polish, n, m, k, dt):
    """``A - B Z`` with ``Z`` the last ``k`` columns of ``X``, which has one more in front with ``polish``."""
    first = 1 if polish else 0
    rows = []
    for i in range(m):
        row = []
        for j in range(k):
            BZ = _at(B, i, 0) * _at(X, 0, first + j)
            for l in range(1, n):
                BZ = BZ + _at(B, i, l) * _at(X, l, first + j)
            row.append(_at(A, i, j) - BZ)
        rows.append(row)
    return _make_matrix(rows, dt)


@_kernel_impl.func
def _newton_loop(
    x0,
    tol,
    max_iter,
    c,
    max_backtracks,
    lower,
    upper,
    max_bound_halvings,
    params: _template(),
    residual_fn: _template(),
    jacobian_fn: _template(),
    n: _template(),
    dt: _template(),
    scalar: _template(),
    bounds: _template(),
    has_bounds: _template(),
    accept_failed_step: _template(),
    want_factor: _template(),
    polish: _template(),
    final_pass: _template(),
    small: _template(),
    combined: _template(),
    direct: _template(),
    owner: _template(),
):
    """The iteration of ``local_newton`` on an n-vector seed; returns ``(x, rho, status, iters, factor)``.

    One loop body holds the only Jacobian evaluation and linear solve: each
    pass either takes a damped Newton step or, once converged with
    ``final_pass`` (``want_factor`` or ``polish``), solves with the Jacobian
    at the converged iterate, takes the full polishing step when ``polish``
    and stops. The linear solve is ``lu_factor`` then ``lu_solve``, except
    when no factor is wanted: with ``direct`` (``n <= 3``) it is
    ``_direct_direction``, which factors nothing; else with ``small`` (the
    same sizes) it is ``_small_direction``, with ``lu_factor`` and
    ``lu_solve`` only where it reports that it cannot decide, which happens
    for ``n`` of 2 and 3 only; with ``combined`` (``n`` of 4 or 5) it is one
    ``_factor_solve``. In these cases the returned factor stays blank. While
    loops keep the body serial when the caller is the outermost level of a
    kernel.
    """
    one = _ops.cast(1.0, dt)
    half = _ops.cast(0.5, dt)
    x = x0
    r = _law_residual(residual_fn, params, x, n, dt, scalar, owner)
    rho = _residual_norm(r, n)
    # Finiteness of r_try (of r before the first trial), tested once per residual and reused for the status.
    finite_try = _all_finite(r, n, dt)
    status = _status_of(finite_try, rho, tol)
    if _impl.static(has_bounds):
        if not _inside(x, lower, upper, n, dt, bounds):
            status = STATUS_OUTSIDE_BOUNDS
    iters = 0
    fac = _blank_lu_factor(n, dt)
    x_try = x
    r_try = r
    rho_try = rho
    running = 1
    while running == 1:
        iterate = 0
        if status == STATUS_ITERATION_LIMIT and iters < max_iter:
            iterate = 1
        final = 0
        if _impl.static(final_pass):
            if status == STATUS_OK:
                final = 1
        if iterate == 0 and final == 0:
            running = 0
        else:
            # Status of the linear solve (a factor's codes) and the full step; p is used only with status 0.
            fstatus = 0
            p = _zeros(n, dt)
            if _impl.static(direct):
                J = _law_jacobian(jacobian_fn, params, x, n, dt, scalar, owner)
                s_direct, p_direct = _direct_direction(J, r, n, dt)
                fstatus = s_direct
                p = p_direct
            elif _impl.static(small):
                J = _law_jacobian(jacobian_fn, params, x, n, dt, scalar, owner)
                s_small, p_small, exact = _small_direction(J, r, n, dt)
                fstatus = s_small
                p = p_small
                # For n = 1 the small step always decides. For n of 2 and 3 a
                # finite J can need this branch if a row maximum is so small that its reciprocal
                # overflows.
                if _impl.static(n > 1):
                    if exact == 0:
                        fallback = lu_factor(J)
                        fstatus = fallback.status
                        p = -lu_solve(fallback, r)
            elif _impl.static(combined):
                # lu_factor then lu_solve: zero when the factorization failed.
                s_combined, x_combined = _factor_solve(_law_jacobian(jacobian_fn, params, x, n, dt, scalar, owner), r)
                fstatus = s_combined
                p = -x_combined
            else:
                fac = lu_factor(_law_jacobian(jacobian_fn, params, x, n, dt, scalar, owner))
                fstatus = fac.status
                # Zero when the factor failed (lu_solve's contract).
                p = -lu_solve(fac, r)
            if final == 1:
                running = 0
                if _impl.static(polish):
                    x_polished = x + p
                    if fstatus == STATUS_OK and _admissible(x_polished, lower, upper, n, dt, bounds, has_bounds):
                        x = x_polished
            else:
                iters += 1
                if fstatus != STATUS_OK:
                    status = _shared_status(fstatus)
                else:
                    alpha = one
                    if _impl.static(has_bounds):
                        # The admissibility of the current length is kept, not tested again.
                        halvings = 0
                        inside = _inside(x + alpha * p, lower, upper, n, dt, bounds)
                        while halvings < max_bound_halvings and not inside:
                            alpha = alpha * half
                            halvings += 1
                            inside = _inside(x + alpha * p, lower, upper, n, dt, bounds)
                        if not inside:
                            status = STATUS_OUTSIDE_BOUNDS
                    if status == STATUS_ITERATION_LIMIT:
                        accepted = 0
                        backtracks = 0
                        searching = 1
                        while searching == 1:
                            x_try = x + alpha * p
                            r_try = _law_residual(residual_fn, params, x_try, n, dt, scalar, owner)
                            rho_try = _residual_norm(r_try, n)
                            finite_try = _all_finite(r_try, n, dt)
                            if finite_try and rho_try <= (one - c * alpha) * rho:
                                accepted = 1
                                searching = 0
                            elif backtracks < max_backtracks:
                                alpha = alpha * half
                                backtracks += 1
                            else:
                                searching = 0
                        if _impl.static(accept_failed_step):
                            accepted = 1
                        if accepted == 1:
                            x = x_try
                            r = r_try
                            rho = rho_try
                            status = _status_of(finite_try, rho, tol)
                        else:
                            status = STATUS_LINE_SEARCH_FAILED
    if _impl.static(want_factor):
        if status != STATUS_OK:
            fac = _blank_lu_factor(n, dt)
    return x, rho, status, iters, fac


@_kernel_impl.func
def _row_scaled_loop(
    x0,
    tol,
    max_iter,
    c,
    max_backtracks,
    lower,
    upper,
    max_bound_halvings,
    params: _template(),
    residual_fn: _template(),
    jacobian_fn: _template(),
    n: _template(),
    dt: _template(),
    scalar: _template(),
    bounds: _template(),
    has_bounds: _template(),
    accept_failed_step: _template(),
    polish: _template(),
    tangent_fn: _template(),
    outputs: _template(),
    inputs: _template(),
    owner: _template(),
):
    """The iteration of ``local_newton`` with ``linear_solve="row_scaled"``.

    Returns ``(x, rho, status, iters, C, tstatus)``.

    A pass begins with the residual trials of the step that the pass before
    it prepared, or with the residual at the seed as a step of length zero, and
    ends with the Jacobian at the accepted point and the next step. The
    callbacks run in the order of ``_newton_loop``: ``R(x_0)``, ``J(x_0)``, the
    trials, ``J(x_1)`` and so on. The difference is that the Jacobian follows the
    residual at the same point within one pass, without a loop between them,
    so that the compiler can evaluate once what the two have in common.
    The trials keep a loop of their own, so on a GPU the threads that
    backtrack rejoin the others before the Jacobian.

    With ``inputs`` (k) nonzero the converged pass keeps its Jacobian and the
    tangent is solved after the loop with every column, once. A thread of a GPU
    leaves the loop when all of its group have converged, and then the group
    can do that elimination together instead of one by one as they converge.
    ``C`` is ``outputs x k``, and a 1 x 1 zero without a tangent.
    """
    one = _ops.cast(1.0, dt)
    half = _ops.cast(0.5, dt)
    x = x0
    # The seed is the trial x + alpha p with alpha = 0; adding -0 leaves every x as it is.
    alpha = _ops.cast(0.0, dt)
    p = _negative_zeros(n, dt)
    rho = _ops.cast(0.0, dt)
    status = STATUS_ITERATION_LIMIT
    iters = 0
    J_end = _zero_matrix(n, n, dt)
    r_end = _zeros(n, dt)
    seeding = 1
    running = 1
    while running == 1:
        x_try = x
        r_try = _zeros(n, dt)
        rho_try = rho
        finite_try = _all_finite(r_try, n, dt)
        accepted = 0
        backtracks = 0
        searching = 1
        while searching == 1:
            x_try = x + alpha * p
            r_try = _law_residual(residual_fn, params, x_try, n, dt, scalar, owner)
            rho_try = _residual_norm(r_try, n)
            finite_try = _all_finite(r_try, n, dt)
            if seeding == 1 or (finite_try and rho_try <= (one - c * alpha) * rho):
                accepted = 1
                searching = 0
            elif backtracks < max_backtracks:
                alpha = alpha * half
                backtracks += 1
            else:
                searching = 0
        if _impl.static(accept_failed_step):
            accepted = 1
        if accepted == 0:
            status = STATUS_LINE_SEARCH_FAILED
            running = 0
        else:
            x = x_try
            rho = rho_try
            status = _status_of(finite_try, rho, tol)
            if _impl.static(has_bounds):
                if seeding == 1:
                    if not _inside(x, lower, upper, n, dt, bounds):
                        status = STATUS_OUTSIDE_BOUNDS
            seeding = 0
            solving = 0
            final = 0
            if status == STATUS_ITERATION_LIMIT and iters < max_iter:
                solving = 1
            else:
                running = 0
                if _impl.static(polish or inputs > 0):
                    if status == STATUS_OK:
                        solving = 1
                        final = 1
            if solving == 1:
                J = _law_jacobian(jacobian_fn, params, x, n, dt, scalar, owner)
                if _impl.static(inputs > 0):
                    if final == 1:
                        J_end = J
                        r_end = r_try
                        solving = 0
                if solving == 1:
                    s_step, X = _row_scaled_solve(J, _negated_column(r_try, n, dt))
                    if final == 1:
                        x_polished = x + _column(X, n, dt, 0)
                        if s_step == STATUS_OK and _admissible(x_polished, lower, upper, n, dt, bounds, has_bounds):
                            x = x_polished
                    else:
                        iters += 1
                        if s_step != STATUS_OK:
                            status = _shared_status(s_step)
                            running = 0
                        else:
                            p = _column(X, n, dt, 0)
                            alpha = one
                            if _impl.static(has_bounds):
                                halvings = 0
                                inside = _inside(x + alpha * p, lower, upper, n, dt, bounds)
                                while halvings < max_bound_halvings and not inside:
                                    alpha = alpha * half
                                    halvings += 1
                                    inside = _inside(x + alpha * p, lower, upper, n, dt, bounds)
                                if not inside:
                                    status = STATUS_OUTSIDE_BOUNDS
                                    running = 0
    C = _zero_matrix(outputs, inputs, dt)
    tstatus = STATUS_UNINITIALIZED
    if _impl.static(inputs > 0):
        if status == STATUS_OK:
            A, B, D = _tangent_blocks(tangent_fn, params, x, n, dt, scalar, outputs, inputs)
            s_tangent, Z = _row_scaled_solve(J_end, _final_columns(r_end, D, n, dt, polish, inputs))
            tstatus = _shared_status(s_tangent)
            if s_tangent == STATUS_OK:
                C = _condensed(A, B, Z, polish, n, outputs, inputs, dt)
                if _impl.static(polish):
                    x_end = x + _column(Z, n, dt, 0)
                    if _admissible(x_end, lower, upper, n, dt, bounds, has_bounds):
                        x = x_end
    return x, rho, status, iters, C, tstatus


def _real_operand(name, value, dt, low, high=None, owner="local_newton"):
    """A scalar of ``dt``: a Python number in ``[low, high)`` or a Taichi scalar of ``dt``."""
    if isinstance(value, bool):
        raise _TaichiTypeError(f"{owner}: {name} must be a number, got bool")
    if isinstance(value, (int, float)):
        number = float(value)
        if not number >= low or (high is not None and not number < high):
            interval = f"in [{low}, {high})" if high is not None else f">= {low}"
            raise _TaichiTypeError(f"{owner}: {name} must be {interval}, got {value!r}")
        return _Expr(number, dtype=dt)
    expr = _Expr(value)
    if expr.is_tensor() or expr.element_type() != dt:
        raise _TaichiTypeError(f"{owner}: {name} must be a scalar of {dt}")
    return expr


def _count_operand(name, value, owner="local_newton"):
    """A count: a Python int in ``[0, 2**31 - 1]`` or a Taichi i32 or i64 scalar."""
    if isinstance(value, bool):
        raise _TaichiTypeError(f"{owner}: {name} must be an integer, got bool")
    if isinstance(value, int):
        if not 0 <= value <= _I32_MAX:
            raise _TaichiTypeError(f"{owner}: {name} must be in [0, 2**31 - 1], got {value}")
        return _Expr(value, dtype=_primitive_types.i32)
    expr = _Expr(value)
    if expr.is_tensor() or expr.element_type() not in (_primitive_types.i32, _primitive_types.i64):
        raise _TaichiTypeError(f"{owner}: {name} must be a Python int or an i32 or i64 scalar")
    return expr


def _bound_operand(name, value, n, dt, scalar, owner):
    """``(n-vector of dt, present)``: None (absent), a number or scalar (every component), or an n-vector."""
    if value is None:
        return _make_matrix([_Expr(0.0, dtype=dt)] * n, dt), False
    if isinstance(value, bool):
        raise _TaichiTypeError(f"{owner}: {name} must be a number, a scalar or a vector, got bool")
    if isinstance(value, (int, float)):
        return _make_matrix([_Expr(float(value), dtype=dt)] * n, dt), True
    expr = _Expr(value)
    shape = _shape_of(expr)
    if expr.element_type() == dt and shape == ():
        expr = _impl.expr_init(expr)
        return _make_matrix([expr] * n, dt), True
    if expr.element_type() == dt and shape == (n,) and not scalar:
        return expr, True
    expected = f"a scalar of {dt}" if scalar else f"a scalar or {n}-vector of {dt}"
    got = _describe(shape, expr.element_type())
    raise _TaichiTypeError(f"{owner}: {name} must be a Python number or {expected}, got {got}")


@_taichi_scope
def local_newton(
    x0,
    params,
    residual_fn,
    jacobian_fn,
    *,
    tol,
    max_iter,
    c=1e-4,
    max_backtracks=10,
    lower=None,
    upper=None,
    max_bound_halvings=60,
    accept_failed_step=False,
    return_factor=False,
    polish=True,
    linear_solve=_DEFAULT_LINEAR_SOLVE,
):
    """Damped Newton iteration for ``R(x) = 0`` at one point; inside kernels and ``ti.func``.

    Operands:

    * ``x0``: the seed, a local or field-element f32 or f64 scalar (scalar
      form, ``n = 1``) or n-vector, ``1 <= n <= 9`` (vector form; ``n`` is
      its static length). Its dtype is the dtype of every computation.
    * ``params``: point data handed unchanged to the law functions as their
      second argument (a local value, a tuple, a field, a struct). It is
      passed by reference; the law functions declare it ``ti.template()`` to
      receive fields or tuples. Nothing here writes it.
    * ``residual_fn(x, params)``: a ``ti.func`` returning ``R(x)``, a scalar
      in the scalar form, an n-vector in the vector form, of the dtype of
      ``x0``.
    * ``jacobian_fn(x, params)``: a ``ti.func`` returning
      ``J(x)[i, j] = dR_i/dx_j``, a scalar in the scalar form, an ``n x n``
      matrix in the vector form, of that dtype.
    * ``tol >= 0``, ``0 <= c < 1``: Python numbers (converted to the dtype)
      or scalars of the dtype. ``max_iter``, ``max_backtracks``,
      ``max_bound_halvings``: Python ints >= 0 or i32/i64 scalars.
    * ``lower``, ``upper``: None (no bound), a Python number or a scalar of
      the dtype (the same bound for every component) or, in the vector form,
      an n-vector of the dtype.
    * ``accept_failed_step``, ``return_factor``, ``polish``: Python bools.
    * ``linear_solve``: ``"pivoted"`` (default), ``"direct"`` or
      ``"row_scaled"``, a Python string fixed at compile time: how steps 2 and
      3 below are computed. ``"direct"`` is for ``n <= 3``; it and
      ``"row_scaled"`` go without ``return_factor`` (see the end).

    With ``||v|| = sqrt(sum_i v_i^2)`` (``|v_0|`` when ``n = 1``),
    ``r_k = R(x_k)`` and ``rho_k = ||r_k||``, the iteration from ``x_0 = x0``
    is, for ``k = 0, 1, ...``:

    1. If a component of ``r_k`` is infinite or NaN: ``STATUS_NONFINITE``.
       Else if ``rho_k <= tol``: ``STATUS_OK``. Else if ``k = max_iter``:
       ``STATUS_ITERATION_LIMIT``. Each ends the iteration at ``x_k``.
    2. ``J_k = J(x_k)`` is factored by ``lu_factor`` (equilibrated, default
       pivot tolerance). A factor status of ``STATUS_ZERO_PIVOT`` ends the
       iteration with ``STATUS_SINGULAR`` (19) at ``x_k``, one of
       ``STATUS_NONFINITE`` with ``STATUS_NONFINITE``; the module-local 1 is
       never returned.
    3. ``p_k = -J_k^{-1} r_k`` (``lu_solve``).
    4. With a bound: ``h`` is the smallest integer in
       ``[0, max_bound_halvings]`` for which ``y = x_k + 2^{-h} p_k`` is
       finite and ``lower_i <= y_i <= upper_i`` for every ``i`` and every
       bound given; if there is none, ``STATUS_OUTSIDE_BOUNDS`` at ``x_k``.
       Without bounds ``h = 0``.
    5. For ``j = 0, 1, ..., max_backtracks``, with ``a_j = 2^{-(h + j)}`` and
       ``t_j = R(x_k + a_j p_k)``: the step is ``a_j`` for the first ``j``
       with every component of ``t_j`` finite and
       ``||t_j|| <= (1 - c a_j) rho_k``. If there is none:
       ``STATUS_LINE_SEARCH_FAILED`` at ``x_k``, or with
       ``accept_failed_step=True`` the step ``a_M``, ``M = max_backtracks``,
       the last one tried (its residual ``t_M`` is kept, finite or not).
    6. ``x_{k+1} = x_k + a_j p_k`` and ``r_{k+1} = t_j``: the residual of
       the accepted trial is kept, not evaluated again.

    With a bound, a seed that is not finite or not within the bounds gives
    ``STATUS_OUTSIDE_BOUNDS`` with no iteration, whatever its residual. Steps
    are shortened only by halving; no component is ever clamped. Since the
    bounds form a box, a step shorter than an admitted one stays inside it.

    Polishing step (``polish=True``, the default). Let ``x_c`` be the
    iterate at which step 1 gave ``STATUS_OK`` and ``r_c = R(x_c)``. With
    ``F_c`` the factor of ``J_c = J(x_c)``, the returned point is

        ``x = x_c - J_c^{-1} r_c``   (one full Newton update, no backtracking)

    when ``F_c`` has ``STATUS_OK`` and ``x`` is finite and, with bounds,
    within them; otherwise ``x = x_c``. ``R`` is not evaluated at ``x``.
    Near a regular root the first-order error at ``x_c`` is at most about ``tol * ||J^{-1}||``.
    A full Newton step reduces the error to second order in ``||r_c||`` for a smooth residual.
    Without this step the error can jump where the iteration count changes between
    neighbouring inputs. Near a regular root and for a smooth residual, polishing reduces
    these jumps to second order in ``tol``, which is rounding error once ``tol`` is small
    enough. ``polish=False`` returns ``x_c``.

    Returns ``(x, rho, status, iters)``, with ``return_factor=True``
    ``(x, rho, status, iters, factor)``:

    * ``x``: with ``STATUS_OK``, the polished point above (``x_c`` without
      polish); otherwise the last iterate (``x0`` when no step was taken). A
      scalar in the scalar form.
    * ``rho``: ``||R(x_k)||`` at the last iterate ``x_k`` of steps 1 to 6
      (never a rejected trial). With ``STATUS_OK`` that is ``||r_c|| <= tol``, the
      norm that met the test; with the polish it is the norm before the
      update. The solver does not check the residual after polishing.
    * ``status``: an i32 code above; the polish never changes it.
    * ``iters`` (i32): the number of iterations that reached step 2, the
      Jacobian evaluations of the iteration; the evaluation at ``x_c`` for
      the polish and the factor is not counted.
    * ``factor``: with ``STATUS_OK``, ``F_c``, the ``LUFactor`` (order n, 1
      in the scalar form) of ``J(x_c)``, the Jacobian at the iterate that met
      the test and of the polishing step, not at the polished ``x``; its own
      ``status`` member says whether ``J(x_c)`` was factored, with the value
      ``lu_factor`` wrote (``STATUS_ZERO_PIVOT`` stays 1 there: ``LUFactor``
      is the released type and its codes are those of 0.1.0). For any other
      ``status`` its status is ``STATUS_UNINITIALIZED``, so ``factor.ok`` is
      false. The caller keeps the factor for ``condense_tangent`` or stores
      it with ``LUFactorFields``.

    With ``"pivoted"`` and ``"direct"`` a call inlines ``residual_fn`` twice (seed and trials) and
    ``jacobian_fn`` and the linear solve of steps 2 and 3 once each; which
    code that solve is, and whether it holds the native LU, depends on ``n``,
    ``return_factor`` and ``linear_solve`` as described below. An iteration
    costs one Jacobian, one linear solve and one residual per trial step; a
    converged call with ``polish`` or ``return_factor`` costs one more
    Jacobian and linear solve, and no residual.

    With ``"pivoted"``, for ``n <= 3`` without ``return_factor``, steps 2
    and 3 run as straight-line code that makes the pivot choices and the pivot test of
    ``lu_factor`` in exact arithmetic, with ``n`` reciprocals of row maxima
    and ``n`` of pivots in place of the divisions of the native bodies: the
    statuses are those above and ``p_k`` differs from ``lu_solve``'s by
    rounding. For n = 2 or 3 and a finite ``J_k`` where a reciprocal or a component of
    ``p_k`` is not finite (entries near the bottom of the exponent range,
    or a zero pivot), that iteration uses ``lu_factor`` and ``lu_solve``.
    For ``n`` of 4 or 5 without ``return_factor``, steps 2 and 3 are one
    native body that runs ``lu_factor`` and ``lu_solve`` without keeping
    the factor; status and ``p_k`` are theirs, bit for bit with the same
    arithmetic.

    ``linear_solve="direct"`` (``n <= 3``, no ``return_factor``) computes
    ``p_k = -adj(J) r / det J`` with one reciprocal, of the determinant: no
    scaling, no pivoting and no native LU (``n = 1``: the one division
    ``-r / J``). It is for well-scaled and well-conditioned Jacobians, and
    refuses a Jacobian outside its range instead of solving it wrongly. Every
    other step is unchanged; ``p_k``, and so the iterates and possibly the
    iteration count, differ from ``"pivoted"`` by rounding. With
    ``m_i = max_j |J_ij|``, ``R`` the matrix ``J_ij / m_i``,
    ``d = |det R| = |det J| / prod_i m_i`` (``d = 1`` for ``n = 1``) and
    ``eps`` the machine epsilon of the dtype:

    * Range (``n`` of 2 and 3): every row of ``J`` must have its largest
      entry ``m_i`` between ``2^-20`` and ``2^40`` (9.5e-7 and 1.1e12) in f32,
      between ``2^-200`` and ``2^200`` (6.2e-61 and 1.6e60) in f64. The
      products of two and of three row maxima are then normal numbers. Any
      other finite ``J`` gives ``STATUS_SINGULAR``, also a regular one: in f32
      ``2^50 I`` and ``2^-50 I`` are refused, and ``"pivoted"`` solves both.
      Single entries may be smaller than the range, or zero, and a product of
      small entries can underflow; what the determinant loses by that is
      negligible against ``16 eps prod_i m_i``. Choose the units
      of the unknowns and equations accordingly, or use ``"pivoted"``.
    * Singular test: ``STATUS_SINGULAR`` if ``d <= 16 eps``, the default
      pivot tolerance of ``lu_factor``, evaluated as
      ``|det J| <= 16 eps prod_i m_i``. Within the range the determinant of
      an exactly singular ``J`` is computed as at most ``eps prod_i m_i``
      (``n = 2``) or ``10 eps prod_i m_i`` (``n = 3``), whatever the ratios
      of the rows, so a Newton iteration always reports it. The polishing
      step at a converged iterate does not: there a singular or refused ``J``
      only omits the update, and the status stays ``STATUS_OK``. The
      pivoted test asks of each pivot ``u_kk`` of ``R`` that
      ``|u_kk| > 16 eps cs_k``, ``cs_k`` the largest entry of its column;
      since ``d = prod_k |u_kk|``, this one bounds the product of the pivots
      and does not scale columns. It therefore rejects regular matrices that
      ``"pivoted"`` solves: those with a column small against the others in
      every row, and those with several moderately small pivots. In the other
      direction it can accept, for ``n = 3``, a pivot down to a quarter of
      the pivoted threshold. For ``n = 1`` both tests are ``J == 0``.
    * ``STATUS_NONFINITE``: the exponent bits are tested of every component
      of the residual (step 1), every entry of ``J`` and every component of
      ``p_k``, and of nothing else. Within the range the cofactors and the
      determinant cannot overflow and need no test of their own; the
      products of a cofactor with ``r`` can in f32 (entries of ``J`` near
      ``2^40`` with a residual above about ``2^45``), and show in ``p_k``.
      With ``fast_math=True`` the compiler may assume that no value is
      infinite or NaN and may reorder operations: the entries of ``J`` and
      ``r`` are still tested as the law returned them, but a value that
      overflows inside the law or in forming ``p_k`` is not guaranteed to be
      reported.
    * Accuracy: ``max_i |dp_i| <= K eps / d * max_i |p_i|`` with
      ``K = 1, 8, 64`` for ``n = 1, 2, 3``. This holds to first order in
      ``eps`` (``K eps / d`` well below 1), with rounding to nearest, when
      every nonzero operand, product, quotient and sum of the solve is a
      normal number. For ``n`` of 2 and 3 it also holds where products and
      sums underflow, if ``max_i |r_i|`` is at least ``2^-60`` (8.7e-19) in
      f32 or ``2^-500`` (3.1e-151) in f64. On a backend that flushes
      subnormal operands to zero, both statements require every nonzero
      component of ``r`` to be normal: at least ``2^-126`` (1.2e-38) in f32,
      ``2^-1022`` (2.2e-308) in f64, as the law returns it, since ``r`` is
      not scaled. Outside these conditions a component of ``p_k`` can lose
      all its digits or be zero with ``STATUS_OK``. In f32,
      ``J = diag(2^40, 2^-20)`` with ``-r = (2^-60, 2^-127)`` gives
      ``(2^-100, 0)`` on such a backend instead of ``(2^-100, 2^-107)``,
      8192 times the bound. Flushing is the usual case: Taichi enables it
      for f32 on CUDA and for f32 and f64 on CPUs, with either ``fast_math``
      setting. ARM64 and CUDA flush operands and results, x86 results only,
      which includes a subnormal residual formed inside the law.

    When to use ``"direct"``: only where the law guarantees a modest
    ``kappa``, the 2-norm condition number of ``R``. Since
    ``1 / d <= (kappa^2 + 1) / (2 kappa)`` for ``n = 2`` and
    ``1 / d <= (kappa^2 + 2)^(3/2) / (5.1 kappa)`` for ``n = 3``, the error
    can grow as ``kappa^2`` for 3 unknowns, against ``kappa`` for pivoted
    elimination. Four digits (1e-4) in f32 are guaranteed for ``kappa`` up to
    2e2 with 2 unknowns but only up to 7 with 3 unknowns (``1 / d <= 11``),
    where ``kappa = 1e2`` guarantees 1.5 percent; in f64 it guarantees
    3e-11.

    When not to use it: a passed singular test says nothing about accuracy.
    In f32 the matrix with rows ``(0.85709494, 0.8888029)`` and
    ``(1.1550795, 1.1978139)`` has ``d = 2.1e-6``, just above
    ``16 eps = 1.9e-6``, and gives ``STATUS_OK`` with a bound of 0.46, that
    is no guaranteed digit. For ``-r = (1.7458978, 2.3528934)`` the step is
    ``(1.111, 1.111)`` where the solution is ``(0.968, 1.031)``, 14 percent
    off. Keep ``"pivoted"`` where ``kappa`` is not known to be modest.

    ``linear_solve="row_scaled"`` (any ``n``, no ``return_factor``) computes
    ``p_k`` by one elimination of ``[J | -r]`` in a native body: rows scaled
    by the reciprocal of their largest entry, partial pivoting by selects and
    ``2 n`` divisions, against ``2 n^2 + n (n + 1) / 2 + n + n (n - 1) / 2 + 3 n``
    in ``lu_factor`` and ``lu_solve`` (14 and 175 for ``n = 7``). In exact
    arithmetic its pivots, its singular test and ``p_k`` are those of
    ``"pivoted"``, so it asks nothing more of the law; the iterates differ by
    rounding, and a Jacobian at the rounding limit of the singular test can
    get the other verdict. It refuses with ``STATUS_SINGULAR`` a row whose
    largest entry is outside ``[2^-126, 2^126]`` in f32 or
    ``[2^-1022, 2^1022]`` in f64, and a pivot of the scaled rows below
    ``2^-126`` or ``2^-1022``, as an unknown gives whose whole column is that
    small against the largest entries of its rows.

    The callbacks run as often and in the same order as with ``"pivoted"``:
    ``R(x_0)``, ``J(x_0)``, the trials of the first step, ``J(x_1)`` and so
    on, which also holds for a law with side effects. But ``residual_fn``
    is inlined once, and ``J(x_k)`` directly follows ``R(x_k)`` in the generated
    code. What the two compute alike at ``x_k`` (a flow direction, an
    exponential) is then evaluated once, if the compiler finds it; a law
    without such work gains nothing by it and loses nothing.

    Wrong operand types, shapes or dtypes, and law functions returning the
    wrong shape or dtype, raise ``TaichiTypeError`` when the kernel is
    compiled; a flag that is not a Python bool, an unknown ``linear_solve``,
    ``"direct"`` with ``n > 3``, and ``"direct"`` or ``"row_scaled"`` with
    ``return_factor=True`` raise ``TaichiSyntaxError``.
    """
    x, rho, status, iters, fac, _, _ = _run_newton(
        "local_newton",
        x0,
        params,
        residual_fn,
        jacobian_fn,
        tol=tol,
        max_iter=max_iter,
        c=c,
        max_backtracks=max_backtracks,
        lower=lower,
        upper=upper,
        max_bound_halvings=max_bound_halvings,
        accept_failed_step=accept_failed_step,
        return_factor=return_factor,
        polish=polish,
        linear_solve=linear_solve,
    )
    if return_factor:
        return x, rho, status, iters, fac
    return x, rho, status, iters


@_taichi_scope
def local_newton_tangent(
    x0,
    params,
    residual_fn,
    jacobian_fn,
    tangent_fn,
    *,
    tol,
    max_iter,
    c=1e-4,
    max_backtracks=10,
    lower=None,
    upper=None,
    max_bound_halvings=60,
    accept_failed_step=False,
    polish=True,
    tangent_shape=(6, 6),
):
    """``local_newton`` that also returns the tangent of the local state, from one elimination per Jacobian.

    For ``R(x, e) = 0`` and an output ``s(x, e)`` of an input ``e``, it does
    the work of ``local_newton(..., return_factor=True)`` followed by
    ``condense_tangent`` without a factor: the last Jacobian is eliminated
    together with ``-r`` and ``dR/de``. Inside kernels and ``ti.func``.

    Operands as in ``local_newton``, where the iteration, the bounds, the
    polish and the statuses are defined, and:

    * ``tangent_fn(x, params)``: a ``ti.func`` returning the tuple
      ``(A, B, D)`` of ``condense_tangent``: ``A[i, j] = ds_i/de_j``
      (``m x k``), ``B[i, l] = ds_i/dx_l`` (``m x n``) and
      ``D[l, j] = dR_l/de_j`` (``n x k``), matrices of the dtype of ``x0``. It
      gets ``x`` as ``residual_fn`` does. It is inlined once and runs once, at
      the converged iterate.
    * ``tangent_shape``: the pair ``(m, k)`` of Python ints, ``m >= 1`` and
      ``1 <= k <= 9``.

    Every linear solve is that of ``linear_solve="row_scaled"``. An iteration
    costs one Jacobian, one elimination with one right-hand side and one
    residual per trial. After the iteration come one evaluation of
    ``tangent_fn`` and one elimination with ``k`` right-hand sides (``k + 1``
    with ``polish``) of the Jacobian at the converged iterate, evaluated there
    once. On a GPU the threads of a group can do this last part together. The
    native body is inlined twice.

    Returns ``(x, rho, status, iters, C, tangent_status)``: the first four as
    ``local_newton``; ``C = A - B J^{-1} D`` (``m x k``) with every block at
    ``x_c``, the iterate that met the tolerance, which with ``polish`` is the
    point before the last update; ``tangent_status`` (i32) ``STATUS_OK``,
    ``STATUS_SINGULAR`` or ``STATUS_NONFINITE`` from the elimination of
    ``J(x_c)``, and ``STATUS_UNINITIALIZED`` where ``status`` is not
    ``STATUS_OK``. ``C`` is zero unless ``tangent_status`` is ``STATUS_OK``.
    The blocks are not tested: an infinite or NaN entry of them reaches ``C``.

    With ``polish=True``, ``C`` is therefore not the tangent at the returned
    ``x``: where the blocks or ``J`` depend on ``x`` the two differ to first
    order in ``x - x_c``, that is in ``tol``. ``condense_tangent`` with blocks
    evaluated at the polished ``x`` mixes them with the factor at ``x_c`` and
    differs from ``C`` by the same order. A smaller ``tol`` reduces both.

    Prefer ``local_newton`` with ``return_factor=True`` where the factor is
    used again, stored, or applied by ``condense_tangent_apply``. Wrong types,
    shapes or dtypes raise as in ``local_newton``.
    """
    name = "local_newton_tangent"
    if not callable(tangent_fn):
        raise _TaichiTypeError(f"{name}: tangent_fn must be a ti.func callable")
    good = (
        isinstance(tangent_shape, (tuple, list))
        and len(tangent_shape) == 2
        and all(isinstance(size, int) and not isinstance(size, bool) and size >= 1 for size in tangent_shape)
        and tangent_shape[1] <= _LU_MAX_ORDER
    )
    if not good:
        raise _TaichiTypeError(
            f"{name}: tangent_shape must be (m, k) with m >= 1 and 1 <= k <= 9, got {tangent_shape!r}"
        )
    x, rho, status, iters, _, C, tangent_status = _run_newton(
        name,
        x0,
        params,
        residual_fn,
        jacobian_fn,
        tol=tol,
        max_iter=max_iter,
        c=c,
        max_backtracks=max_backtracks,
        lower=lower,
        upper=upper,
        max_bound_halvings=max_bound_halvings,
        accept_failed_step=accept_failed_step,
        return_factor=False,
        polish=polish,
        linear_solve="row_scaled",
        tangent_fn=tangent_fn,
        tangent_shape=tuple(tangent_shape),
    )
    return x, rho, status, iters, C, tangent_status


def _run_newton(
    name,
    x0,
    params,
    residual_fn,
    jacobian_fn,
    *,
    tol,
    max_iter,
    c,
    max_backtracks,
    lower,
    upper,
    max_bound_halvings,
    accept_failed_step,
    return_factor,
    polish,
    linear_solve,
    tangent_fn=None,
    tangent_shape=(0, 0),
):
    """Check the operands of ``local_newton`` and run the iteration.

    Returns ``(x, rho, status, iters, factor, C, tangent_status)``. The row-scaled solver
    returns ``None`` for ``factor``. The other solvers return ``None`` for ``C`` and
    ``tangent_status``. Without a tangent, ``tangent_shape`` is ``(0, 0)`` and the
    row-scaled solver returns a zero matrix and ``STATUS_UNINITIALIZED`` for these two.
    """
    flags = (("accept_failed_step", accept_failed_step), ("return_factor", return_factor), ("polish", polish))
    for flag_name, flag in flags:
        if not isinstance(flag, bool):
            raise _TaichiSyntaxError(f"{name}: {flag_name} must be a Python bool")
    if not isinstance(linear_solve, str) or linear_solve not in _LINEAR_SOLVES:
        raise _TaichiSyntaxError(
            f"{name}: linear_solve must be 'pivoted', 'direct' or 'row_scaled', got {linear_solve!r}"
        )
    direct = linear_solve == "direct"
    row_scaled = linear_solve == "row_scaled"
    if (direct or row_scaled) and return_factor:
        raise _TaichiSyntaxError(f"{name}: linear_solve={linear_solve!r} forms no LU factor for return_factor=True")
    if not callable(residual_fn) or not callable(jacobian_fn):
        raise _TaichiTypeError(f"{name}: residual_fn and jacobian_fn must be ti.func callables")
    if isinstance(x0, (bool, int, float)):
        raise _TaichiTypeError(f"{name}: x0 must be a Taichi f32 or f64 scalar or vector, got the Python value {x0!r}")
    seed = _Expr(x0)
    shape = _shape_of(seed)
    dt = seed.element_type()
    if _float_key(dt) is None:
        raise _TaichiTypeError(f"{name} supports f32 and f64, got element type {dt}")
    if shape == ():
        scalar, n = True, 1
        seed = _make_matrix([seed], dt)
    elif len(shape) == 1 and 1 <= shape[0] <= _LU_MAX_ORDER:
        scalar, n = False, shape[0]
    else:
        raise _TaichiTypeError(f"{name}: x0 must be a scalar or a vector of length 1 to 9, got shape {shape}")
    if direct and n > _SMALL_ORDER:
        raise _TaichiSyntaxError(f"{name}: linear_solve='direct' supports 1 to {_SMALL_ORDER} unknowns, got {n}")
    tol_value = _real_operand("tol", tol, dt, 0.0, owner=name)
    c_value = _real_operand("c", c, dt, 0.0, 1.0, name)
    max_iter_value = _count_operand("max_iter", max_iter, name)
    backtracks_value = _count_operand("max_backtracks", max_backtracks, name)
    halvings_value = _count_operand("max_bound_halvings", max_bound_halvings, name)
    lower_value, has_lower = _bound_operand("lower", lower, n, dt, scalar, name)
    upper_value, has_upper = _bound_operand("upper", upper, n, dt, scalar, name)
    limits = (seed, tol_value, max_iter_value, c_value, backtracks_value, lower_value, upper_value, halvings_value)
    law = (params, residual_fn, jacobian_fn, n, dt, scalar, (has_lower, has_upper), has_lower or has_upper)
    if row_scaled:
        fac = None
        x, rho, status, iters, C, tangent_status = _row_scaled_loop(
            *limits, *law, accept_failed_step, polish, tangent_fn, *tangent_shape, name
        )
    else:
        C = tangent_status = None
        x, rho, status, iters, fac = _newton_loop(
            *limits,
            *law,
            accept_failed_step,
            return_factor,
            polish,
            return_factor or polish,
            n <= _SMALL_ORDER and not return_factor,
            n in _COMBINED_ORDERS and not return_factor,
            direct,
            name,
        )
    if scalar:
        x = _at(x, 0)
    return x, rho, status, iters, fac, C, tangent_status


def _condense_factor(name, factor):
    if not isinstance(factor, LUFactor):
        raise _TaichiTypeError(f"{name} needs an LUFactor, got {type(factor).__name__}")
    return factor.n, factor.dtype


def _block_operand(name, role, value, dt, rows, cols):
    """A local copy of the matrix ``value`` of ``dt`` and its shape; ``rows`` or ``cols`` None is free."""
    expr = _Expr(value)
    shape = _shape_of(expr)
    good = (
        len(shape) == 2
        and expr.element_type() == dt
        and (rows is None or shape[0] == rows)
        and (cols is None or shape[1] == cols)
    )
    if not good:
        want = f"{rows if rows is not None else 'm'} x {cols if cols is not None else 'k'}"
        got = _describe(shape, expr.element_type())
        raise _TaichiTypeError(f"{name}: {role} must be a {want} matrix of {dt}, got {got}")
    return _impl.expr_init(expr), shape


def _dot_row(M, i, v, count):
    """``sum_l M[i, l] v[l]`` over ``l < count``, in order."""
    total = _at(M, i, 0) * _at(v, 0)
    for l in range(1, count):
        total = total + _at(M, i, l) * _at(v, l)
    return total


@_taichi_scope
def condense_tangent(A, B, factor, D):
    """Tangent of an implicitly defined local state: ``C = A - B J^{-1} D``, with ``J`` given by its factor.

    For a local state ``x`` (n unknowns) defined by ``R(x, e) = 0`` and an
    output ``s(x, e)`` (m components) of an input ``e`` (k components), all
    blocks at the converged point:

    * ``A[i, j] = ds_i/de_j`` (``m x k``), ``B[i, l] = ds_i/dx_l``
      (``m x n``), ``D[l, j] = dR_l/de_j`` (``n x k``), matrices of the
      factor's dtype;
    * ``factor``: an ``LUFactor`` of ``J[l, q] = dR_l/dx_q`` (``n x n``),
      for instance the one returned by ``local_newton(...,
      return_factor=True)`` or loaded from ``LUFactorFields``.

    Then ``dx/de = -J^{-1} D`` and the total derivative is
    ``C = ds/de = A - B J^{-1} D``, computed as ``Z = J^{-1} D`` (one
    ``lu_solve`` with the k columns of ``D`` as a matrix right-hand side, the
    factor used for every column) and
    ``C[i, j] = A[i, j] - sum_{l=0}^{n-1} B[i, l] Z[l, j]``.

    Every size is compile-time: ``n = factor.n`` (1 to 9), ``m`` and ``k``
    the static shapes of ``A``, ``B`` and ``D``, with ``1 <= k <= 9``.

    Returns ``(C, status)``: ``C`` the ``m x k`` matrix, ``status`` (i32) the
    factor's status with ``STATUS_ZERO_PIVOT`` (1) translated to
    ``STATUS_SINGULAR`` (19): ``STATUS_OK``, ``STATUS_SINGULAR``,
    ``STATUS_NONFINITE`` or ``STATUS_UNINITIALIZED`` for a factor from
    ``lu_factor``, ``local_newton`` or ``LUFactorFields``; any other value a
    caller wrote into the factor passes through. The factor itself is not
    changed. ``C`` is zero unless
    ``status`` is ``STATUS_OK``. Whether the factor belongs to the point of
    ``A``, ``B`` and ``D`` is the caller's. Wrong types, shapes or dtypes
    raise ``TaichiTypeError`` when the kernel is compiled.
    """
    name = "condense_tangent"
    n, dt = _condense_factor(name, factor)
    B, (m, _) = _block_operand(name, "B", B, dt, None, n)
    D, (_, k) = _block_operand(name, "D", D, dt, n, None)
    A, _ = _block_operand(name, "A", A, dt, m, k)
    if k > _LU_MAX_ORDER:
        raise _TaichiTypeError(f"{name}: D may have 1 to 9 columns, got {k}; use condense_tangent_apply per direction")
    Z = _impl.expr_init(lu_solve(factor, D))
    ok = _impl.expr_init(factor.status == STATUS_OK)
    zero = _Expr(0.0, dtype=dt)
    rows = []
    for i in range(m):
        row = []
        for j in range(k):
            BZ = _at(B, i, 0) * _at(Z, 0, j)
            for l in range(1, n):
                BZ = BZ + _at(B, i, l) * _at(Z, l, j)
            row.append(_ops.select(ok, _at(A, i, j) - BZ, zero))
        rows.append(row)
    return _impl.expr_init(_make_matrix(rows, dt)), _impl.expr_init(_shared_status(factor.status))


@_taichi_scope
def condense_tangent_apply(A, B, factor, D, v):
    """The condensed tangent applied to ``v``: ``y = (A - B J^{-1} D) v``, without forming the matrix.

    Blocks and factor as in ``condense_tangent``; ``v`` is a k-vector of the
    factor's dtype. With ``w = D v`` (``w[l] = sum_j D[l, j] v[j]``),
    ``z = J^{-1} w`` (one vector ``lu_solve``),

        ``y[i] = sum_{j=0}^{k-1} A[i, j] v[j] - sum_{l=0}^{n-1} B[i, l] z[l]``.

    Every size is compile-time: ``n = factor.n`` (1 to 9), ``m`` and ``k``
    (any ``k >= 1``) the static shapes of ``A``, ``B``, ``D`` and ``v``.

    Returns ``(y, status)``: ``y`` the m-vector, ``status`` (i32) the
    factor's status translated as in ``condense_tangent``
    (``STATUS_ZERO_PIVOT`` becomes ``STATUS_SINGULAR``); ``y`` is zero unless ``status`` is ``STATUS_OK``. Wrong
    types, shapes or dtypes raise ``TaichiTypeError`` when the kernel is
    compiled.
    """
    name = "condense_tangent_apply"
    n, dt = _condense_factor(name, factor)
    B, (m, _) = _block_operand(name, "B", B, dt, None, n)
    D, (_, k) = _block_operand(name, "D", D, dt, n, None)
    A, _ = _block_operand(name, "A", A, dt, m, k)
    direction = _Expr(v)
    if _shape_of(direction) != (k,) or direction.element_type() != dt:
        raise _TaichiTypeError(
            f"{name}: v must be a {k}-vector of {dt}, got {_describe(_shape_of(direction), direction.element_type())}"
        )
    direction = _impl.expr_init(direction)
    w = _impl.expr_init(_make_matrix([_dot_row(D, l, direction, k) for l in range(n)], dt))
    z = _impl.expr_init(lu_solve(factor, w))
    ok = _impl.expr_init(factor.status == STATUS_OK)
    zero = _Expr(0.0, dtype=dt)
    y = [_ops.select(ok, _dot_row(A, i, direction, k) - _dot_row(B, i, z, n), zero) for i in range(m)]
    return _impl.expr_init(_make_matrix(y, dt)), _impl.expr_init(_shared_status(factor.status))


from taichi.nw._curvature import min_curvature_dir  # noqa: E402
from taichi.nw._simplex import weighted_simplex_project  # noqa: E402
from taichi.nw._trust import local_trust_minimize  # noqa: E402


__all__ = [
    "CholeskyFactor",
    "CholeskyFactorFields",
    "LUFactor",
    "LUFactorFields",
    "STATUS_ITERATION_LIMIT",
    "STATUS_LINE_SEARCH_FAILED",
    "STATUS_NONFINITE",
    "STATUS_NOT_SPD",
    "STATUS_OK",
    "STATUS_OUTSIDE_BOUNDS",
    "STATUS_SINGULAR",
    "STATUS_UNINITIALIZED",
    "STATUS_ZERO_PIVOT",
    "cholesky_factor",
    "cholesky_solve",
    "condense_tangent",
    "condense_tangent_apply",
    "givens_rotation",
    "local_newton",
    "local_newton_tangent",
    "local_trust_minimize",
    "lu_factor",
    "lu_solve",
    "min_curvature_dir",
    "sym_eigvals",
    "sym_lstsq",
    "triangular_solve",
    "weighted_simplex_project",
]
