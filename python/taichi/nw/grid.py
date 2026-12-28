# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Stencils and spectral-space operators on regular grids.

Scope: conservative diffusion, the Laplacian and the shifted Helmholtz
operator, gradients and divergences, coupled transport, box means of
squares, periodic and compact finite differences evaluated one cell at a
time, and, per Fourier bin, Fourier symbols, projectors, the acoustic
inverse and Green operator actions.

Operations, called inside kernels and ``ti.func``:

* ``diffusion_row(D, u, h, *, scheme="compact")``: the conservative
  variable-coefficient diffusion row ``div(D grad u)`` at one cell of a 1-D,
  2-D or 3-D uniform grid, from the cell's neighbourhood patch; returns
  ``(value, status)``.
* ``derivative_symbol(k, shape, h, *, scheme, nyquist="component", dtype)``:
  the factor per axis by which a derivative multiplies one Fourier bin of a
  2-D or 3-D periodic grid, for the exact derivative and for three difference
  schemes; returns ``(d_re, d_im)``.
* ``gradient_mode(x_re, x_im, d_re, d_im)``: the gradient ``x d`` of a scalar or
  vector bin; returns ``(g_re, g_im)``.
* ``gradient_adjoint_mode(f_re, f_im, d_re, d_im)``: its adjoint, ``sum_l f_l
  conj(d_l)`` over the last index; returns ``(y_re, y_im)``.
* ``project_gradient_mode(B_re, B_im, d_re, d_im, r)``: the projection of a
  matrix bin on gradients, ``r (B conj(d)) d``; returns ``(T_re, T_im)``.
* ``project_sym_gradient_mode(B_re, B_im, d_re, d_im, r)``: the projection of a
  matrix bin on symmetric gradients; returns ``(T_re, T_im)``.
* ``isotropic_green_mode(B_re, B_im, d_re, d_im, lam, mu, *, floor=0.0)``: the
  displacement gradient ``u d`` that balances the matrix bin ``B`` in an
  isotropic elastic medium, solved in closed form; returns
  ``(T_re, T_im, status)``.

Called from Python, on whole fields:

* ``compact_diffusion_into(y, x, q, cell_to_dof, dof_to_cell, h, *, periodic,
  mass=None, mass_scale=1.0, add=False, rows=None)``: a mass term plus a
  diffusion operator on the active cells of a grid whose unknowns are numbered
  compactly, in one kernel launch. No flux crosses a face to an inactive cell.

Every per-cell and per-bin operation but ``derivative_symbol`` takes ``native=``:
``False`` (default) is inline Taichi code on every backend, ``True`` a native
body with the same arithmetic on x64, arm64 and CUDA, ``"auto"`` the form the
route table names for the backend. The operands of ``derivative_symbol`` but
one are compile-time constants, so it stays inline.

Conventions shared by every operation of the module:

* Operands are plain tensors, fields and counts (Taichi matrices, vectors,
  scalars, fields and Python integers). No operation takes an application's
  objects, enums or configuration. Grid sizes and spacings, and the cell or
  Fourier bin an operation evaluates, are arguments.
* An operation that needs an element takes it as data, as in
  :mod:`taichi.nw.elements`: the counts ``n_nodes`` and ``n_qp`` as
  ``ti.template()``, shape values ``N[qp, a]``, reference gradients
  ``dN_dxi[qp, a, d]``, weights ``w[qp]`` and connectivity ``conn[e, a]``.
* Arithmetic is done in the dtype of the operands (f32 or f64); constants are
  formed in that dtype and nothing is promoted to a wider type.
* Symmetric second-order tensors as 6-vectors and fourth-order tensors as 6x6
  matrices use the pair order of :data:`taichi.nw.tensors.MANDEL_PAIRS`
  (``xx, yy, zz, xy, xz, yz``). An operation that takes or returns another
  layout (Voigt, engineering shear) says so in its name.
* An operation that can fail returns an i32 status as the operations of
  :mod:`taichi.nw.solvers` do: ``STATUS_OK`` (0) on success, a non-zero code
  documented with the operation otherwise. The codes are those of the
  shared list in ``taichi.nw._status``: -1, 0 and 2 as in every module, any
  other code unique across modules (16 and above), never 1 or 3. Operations
  do not raise inside kernels and do not clamp invalid input silently: the
  status reports it.
* A single-cell operation (name ending in ``_row``) takes the values of the
  cell and its neighbours as a patch: a vector of the ``3**d`` cells of the
  ``3 x ... x 3`` block centred on the cell, ``d`` the grid dimension, where
  the cell at offset ``o = (o_0, ..., o_{d-1})``, each ``o_a`` in
  ``{-1, 0, 1}``, is entry ``p(o) = sum_a (o_a + 1) * 3**(d - 1 - a)`` (row
  major, axis 0 slowest; the centre is entry ``(3**d - 1) / 2``). The caller
  gathers the patch, so indexing, boundaries and halos stay with the caller.

Status codes (i32, values from ``taichi.nw._status``): ``STATUS_OK`` 0,
``STATUS_NONFINITE`` 2 (an infinite or NaN operand was read),
``STATUS_SINGULAR`` 19 (elastic constants without a Green operator),
``STATUS_BAD_SPACING`` 21 (a finite grid spacing at or below zero; an
infinite or NaN spacing is ``STATUS_NONFINITE``).

``ti.nw.capabilities()`` lists the operations of this module under keys
``"grid.<name>"``, each with its ``tier``.
"""

import ctypes as _ctypes
import math as _math

from taichi.lang import impl as _impl
from taichi.lang import ops as _ops
from taichi.lang.exception import TaichiSyntaxError as _TaichiSyntaxError
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.lang.matrix import make_matrix as _make_matrix
from taichi.nw._grid_diffusion import compact_diffusion_into
from taichi.nw._grid_green import isotropic_green_mode
from taichi.nw._grid_spectral import (
    _native_form,
    derivative_symbol,
    gradient_adjoint_mode,
    gradient_mode,
    project_gradient_mode,
    project_sym_gradient_mode,
)
from taichi.nw._status import STATUS_BAD_SPACING, STATUS_NONFINITE, STATUS_OK, STATUS_SINGULAR
from taichi.nw.tensors import _with_native_note
from taichi.types import primitive_types as _primitive_types

# Values of the scheme= keyword of diffusion_row.
_DIFFUSION_SCHEMES = ("compact", "isotropic")

# Patch length -> grid dimension.
_PATCH_DIMS = {3: 1, 9: 2, 27: 3}

# Exponent mask of each float type: a value is infinite or NaN when all its
# exponent bits are set. Only integer operations, so fast math cannot fold it.
_EXPONENT = {"f32": (_primitive_types.i32, 0x7F800000), "f64": (_primitive_types.i64, 0x7FF0000000000000)}

# Signs of the four diagonal offsets of a plane, in summation order.
_DIAGONAL_SIGNS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def _dtype_key(dtype):
    if dtype == _primitive_types.f32:
        return "f32"
    if dtype == _primitive_types.f64:
        return "f64"
    return None


def _at(value, *indices):
    return _impl.subscript(None, value, *indices)


def _c(dt, value):
    # A literal of the operand's type, so f64 operands never meet an f32 constant.
    return _Expr(value, dtype=dt)


def _local(value):
    # Each intermediate becomes a local variable, so an expression used
    # several times is evaluated once.
    return _impl.expr_init(value)


def _sum(terms):
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


def _patch_index(offset):
    """Entry ``p(o) = sum_a (o_a + 1) 3**(d-1-a)`` of the offset ``o`` in a patch."""
    p = 0
    for o in offset:
        p = 3 * p + (o + 1)
    return p


def _axis_offset(dim, axis, sign):
    offset = [0] * dim
    offset[axis] = sign
    return tuple(offset)


def _plane_offset(dim, axes, signs):
    offset = [0] * dim
    for axis, sign in zip(axes, signs):
        offset[axis] = sign
    return tuple(offset)


def _patch(name, role, value):
    """``value`` copied into a fresh local, its grid dimension and its dtype."""
    expr = _Expr(value)
    shape = tuple(expr.get_shape()) if expr.is_tensor() else ()
    dtype = expr.element_type()
    if _dtype_key(dtype) is None:
        raise _TaichiTypeError(f"ti.nw.grid.{name} supports f32 and f64, got {dtype}")
    if len(shape) != 1 or shape[0] not in _PATCH_DIMS:
        raise _TaichiTypeError(
            f"ti.nw.grid.{name}: {role} must be a vector of 3, 9 or 27 entries (a 1-D, 2-D or 3-D patch),"
            f" got shape {shape}"
        )
    return _local(expr), _PATCH_DIMS[shape[0]], dtype


def _python_spacing(name, value, dt):
    """The spacing as a float. It is tested after rounding to ``dt``, the value the row divides by.
    A subnormal one is refused because CUDA flushes it to zero in f32."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _TaichiTypeError(f"ti.nw.grid.{name}: a spacing must be a number, got {value!r}")
    if not _math.isfinite(value) or value <= 0:
        raise _TaichiTypeError(f"ti.nw.grid.{name}: a spacing must be finite and > 0, got {value!r}")
    single = _dtype_key(dt) == "f32"
    rounded = _ctypes.c_float(value).value if single else float(value)
    if not (2.0**-126 if single else 2.0**-1022) <= rounded < _math.inf:
        raise _TaichiTypeError(
            f"ti.nw.grid.{name}: a spacing must be finite and > 0, and a normal number of {dt}, got {value!r}"
        )
    return float(value)


def _spacing(name, h, dim, dt, per_axis_allowed):
    """``(spacings, checked)``: one spacing expression per axis and whether they need a status check.

    A Python number or a Taichi scalar is the spacing of every axis. A Python
    sequence of ``dim`` numbers or a Taichi ``dim``-vector gives one spacing
    per axis, when ``per_axis_allowed``. Python numbers are checked here
    (finite, > 0 and normal in ``dt``), so they need no run-time test.
    """
    if isinstance(h, (list, tuple)):
        if not per_axis_allowed:
            raise _TaichiTypeError(f"ti.nw.grid.{name}: this scheme takes one spacing h for every axis, got {h!r}")
        if len(h) != dim:
            raise _TaichiTypeError(f"ti.nw.grid.{name}: h must have {dim} spacings for a {dim}-D patch, got {h!r}")
        return [_c(dt, _python_spacing(name, v, dt)) for v in h], False
    if isinstance(h, (bool, int, float)):
        return [_c(dt, _python_spacing(name, h, dt))] * dim, False
    expr = _Expr(h)
    shape = tuple(expr.get_shape()) if expr.is_tensor() else ()
    if expr.element_type() != dt:
        raise _TaichiTypeError(f"ti.nw.grid.{name}: h must have the dtype of the patches {dt}, got {expr.element_type()}")
    if shape == ():
        return [_local(expr)] * dim, True
    if shape == (dim,) and per_axis_allowed:
        local = _local(expr)
        return [_at(local, a) for a in range(dim)], True
    if not per_axis_allowed:
        raise _TaichiTypeError(f"ti.nw.grid.{name}: this scheme takes one scalar spacing h, got shape {shape}")
    raise _TaichiTypeError(f"ti.nw.grid.{name}: h must be a scalar or a {dim}-vector, got shape {shape}")


def _row_status(values, spacings, checked, dt):
    """Local i32: STATUS_NONFINITE, else STATUS_BAD_SPACING, else STATUS_OK."""
    itype, bits = _EXPONENT[_dtype_key(dt)]
    mask = _Expr(bits, dtype=itype)
    distinct = []
    for s in spacings:
        if all(s is not t for t in distinct):
            distinct.append(s)
    read = list(values) + (distinct if checked else [])
    bad = None
    for v in read:
        hit = _ops.bit_and(_ops.bit_cast(v, itype), mask) == mask
        bad = hit if bad is None else bad | hit
    i32 = _primitive_types.i32
    status = _Expr(STATUS_OK, dtype=i32)
    if checked:
        zero = _c(dt, 0.0)
        nonpositive = None
        for s in distinct:
            hit = s <= zero
            nonpositive = hit if nonpositive is None else nonpositive | hit
        status = _ops.select(nonpositive, _Expr(STATUS_BAD_SPACING, dtype=i32), status)
    return _local(_ops.select(bad, _Expr(STATUS_NONFINITE, dtype=i32), status))


def _compact_row(D, u, dim, spacings, dt):
    """Axial links only; returns the row value and the patch entries read."""
    centre = _patch_index((0,) * dim)
    d0 = _at(D, centre)
    u0 = _at(u, centre)
    read = [centre]
    axis_sums = []
    for a in range(dim):
        terms = []
        for s in (1, -1):
            p = _patch_index(_axis_offset(dim, a, s))
            read.append(p)
            terms.append((d0 + _at(D, p)) * (_at(u, p) - u0))
        axis_sums.append(_sum(terms))
    two = _c(dt, 2.0)
    if all(s is spacings[0] for s in spacings):
        h = spacings[0]
        value = _sum(axis_sums) / (two * (h * h))
    else:
        value = _sum([axis_sums[a] / (two * (spacings[a] * spacings[a])) for a in range(dim)])
    return value, read


def _karma_row(D, u, h, dt):
    """2-D nine-point row; returns the row value and the patch entries read."""
    centre = _patch_index((0, 0))
    d0 = _at(D, centre)
    u0 = _at(u, centre)

    def d(ox, oy):
        return _at(D, _patch_index((ox, oy)))

    def v(ox, oy):
        return _at(u, _patch_index((ox, oy)))

    quarter = _c(dt, 0.25)
    # Plaquette means m(sx, sy) of the four cells around the corner (sx/2, sy/2).
    m = {
        (sx, sy): _local((d0 + d(sx, 0) + d(0, sy) + d(sx, sy)) * quarter) for sx, sy in _DIAGONAL_SIGNS
    }
    axial = []
    for s in (1, -1):
        g = (d0 + d(s, 0) + m[(s, 1)] + m[(s, -1)]) * quarter
        axial.append(g * (v(s, 0) - u0))
    for s in (1, -1):
        g = (d0 + d(0, s) + m[(1, s)] + m[(-1, s)]) * quarter
        axial.append(g * (v(0, s) - u0))
    diagonal = [m[(sx, sy)] * (v(sx, sy) - u0) for sx, sy in _DIAGONAL_SIGNS]
    value = (_c(dt, 4.0) * _sum(axial) + _sum(diagonal)) / (_c(dt, 6.0) * (h * h))
    return value, list(range(9))


def _nineteen_point_row(D, u, h, dt):
    """3-D nineteen-point row; returns the row value and the patch entries read."""
    centre = _patch_index((0, 0, 0))
    d0 = _at(D, centre)
    u0 = _at(u, centre)
    read = [centre]

    def link(offset):
        p = _patch_index(offset)
        read.append(p)
        return (d0 + _at(D, p)) * (_at(u, p) - u0)

    axial = [link(_axis_offset(3, a, s)) for a in range(3) for s in (1, -1)]
    diagonal = [
        link(_plane_offset(3, axes, signs)) for axes in ((0, 1), (0, 2), (1, 2)) for signs in _DIAGONAL_SIGNS
    ]
    value = (_c(dt, 2.0) * _sum(axial) + _sum(diagonal)) / (_c(dt, 12.0) * (h * h))
    return value, read


@_with_native_note
def diffusion_row(D, u, h, *, scheme="compact", native=False):
    """Conservative variable-coefficient diffusion ``div(D grad u)`` at one cell; returns ``(value, status)``.

    Operands. ``D`` and ``u`` are patches (see the module documentation) of
    one float dtype and one length ``3**d``: ``d = 1`` (3 entries), ``2`` (9)
    or ``3`` (27). ``D_o`` and ``u_o`` denote the entries ``p(o)`` of the
    offset ``o``; ``0`` is the centre and ``e_a`` the unit offset along axis
    ``a``. ``h`` is the grid spacing: a Python number or a scalar of the
    patch dtype, for every axis, or, with ``scheme="compact"`` only, a Python
    sequence of ``d`` numbers or a ``d``-vector of the patch dtype,
    ``h_a`` per axis. ``scheme`` is a Python string.

    Every scheme is a sum over links from the centre to neighbours ``o``,

        value = sum_o w_o * g_o * (u_o - u_0),

    with a weight ``w_o`` fixed by the scheme and the spacing and a face
    coefficient ``g_o`` formed from ``D`` by arithmetic averaging:

    * ``scheme="compact"`` (``2d + 1`` points, any ``d``): the links
      ``o = +e_a, -e_a`` for each axis ``a``, ``w_o = 1 / h_a**2`` and
      ``g_o = (D_0 + D_o) / 2``::

          value = sum_a (1 / (2 h_a**2)) * sum_{s=+1,-1} (D_0 + D_{s e_a}) (u_{s e_a} - u_0)

    * ``scheme="isotropic"``, ``d = 1``: identical to ``"compact"``.
    * ``scheme="isotropic"``, ``d = 2`` (nine points, one spacing ``h``):
      with the plaquette means, for ``sx, sy`` in ``{+1, -1}``,
      ``m(sx, sy) = (D_(0,0) + D_(sx,0) + D_(0,sy) + D_(sx,sy)) / 4``, the
      axial links have ``w = 2 / (3 h**2)`` and
      ``g_(sx,0) = (D_(0,0) + D_(sx,0) + m(sx,+1) + m(sx,-1)) / 4``,
      ``g_(0,sy) = (D_(0,0) + D_(0,sy) + m(+1,sy) + m(-1,sy)) / 4``; the four
      diagonal links ``(sx, sy)`` have ``w = 1 / (6 h**2)`` and
      ``g_(sx,sy) = m(sx, sy)``::

          value = (4 * sum_axial g_o (u_o - u_0) + sum_diagonal g_o (u_o - u_0)) / (6 h**2)

    * ``scheme="isotropic"``, ``d = 3`` (nineteen points, one spacing ``h``):
      the six axial links with ``w = 1 / (3 h**2)`` and the twelve
      face-diagonal links (offsets with exactly two non-zero components) with
      ``w = 1 / (6 h**2)``, all with ``g_o = (D_0 + D_o) / 2``::

          value = (2 * sum_axial (D_0 + D_o)(u_o - u_0) + sum_face_diagonal (D_0 + D_o)(u_o - u_0)) / (12 h**2)

    For constant ``D = c`` the rows are ``c`` times the compact
    (``2d + 1``-point), the two-dimensional nine-point (axial ``2/3``,
    diagonal ``1/6``) and the three-dimensional nineteen-point (axial
    ``1/3``, face-diagonal ``1/6``) Laplacians, each divided by ``h**2``.
    Each scheme is exact for ``D`` affine and ``u`` quadratic in the cell
    coordinates ``x_a = o_a h_a``: ``value = D_0 * lap(u) + grad D . grad u``.
    The isotropic weights are derived for one spacing on every axis, so that
    scheme takes a scalar ``h`` only.

    Patch entries the scheme does not read never enter the arithmetic and may
    hold any value: the diagonal entries for ``"compact"`` and the eight
    corners (all three offsets non-zero) for the 3-D ``"isotropic"`` row.

    Conservation. ``g_o`` is a symmetric function of the cells of its link
    (the two end cells, and in 2-D isotropic the two plaquettes that share
    the axial link or the one plaquette the diagonal crosses), so cell ``J =
    I + o`` evaluating the link back to ``I`` forms the same ``w_o g_o``. The
    rows of a set of cells therefore sum to zero up to rounding whenever every
    link with an end in the set has its other end in the set, and both ends
    read the same coefficient values: on a periodic grid, and on a closed
    grid whose exterior neighbours are clamped to the nearest interior index
    along each axis (a link that lands on the cell itself has
    ``u_o - u_0 = 0``: zero flux through the boundary). A reflection about
    the boundary cell's centre (exterior index ``-1`` read as ``1``) counts
    the link to the first interior cell twice on one side and is not
    conservative. The caller keeps this property by gathering every patch
    from the same fields through one neighbour rule. The row is linear in ``u``: the same call
    gives the explicit rate (``u`` the state) and the product of the implicit
    operator with an iterate (``u`` the iterate's patch); its matrix entries
    are ``w_o g_o`` off the diagonal and ``-sum_o w_o g_o`` on it, symmetric
    in the cell pair, so ``-value`` is positive semidefinite for ``D >= 0``.

    Status (i32): ``STATUS_NONFINITE`` (2) when an entry the scheme reads,
    or a run-time spacing, is infinite or NaN; otherwise
    ``STATUS_BAD_SPACING`` (21) when a run-time spacing is ``<= 0``;
    otherwise ``STATUS_OK`` (0). The value is the formula above in every
    case (an infinite or NaN operand gives an infinite or NaN value, a
    negative spacing the value of its magnitude); the status only reports.
    A positive f32 run-time spacing below the smallest normal number counts
    as zero on CUDA, which flushes such numbers (status 21), and is accepted
    on the CPU (status 0 with an infinite or NaN value), in both forms.
    A negative ``D`` is not an error. The value does not depend on the
    status computation, so a caller that discards the status leaves it to
    dead-code elimination.

    A Python spacing that is not finite and positive, or that is infinite,
    zero or below the smallest normal number after rounding to the patch
    dtype (about 1.2e-38 in f32), a ``scheme`` that is
    not ``"compact"`` or ``"isotropic"``, patches of different lengths,
    dtypes or a non-float dtype, a spacing of another dtype, or a per-axis
    spacing with ``"isotropic"`` raise ``TaichiTypeError`` (``scheme``:
    ``TaichiSyntaxError``) when the kernel is compiled. Inside kernels and
    ``ti.func`` only.

    The caller keeps the neighbour indexing, boundary and halo values, the
    choice of scheme and dtype, and any factor in front of the row (a
    Helmholtz operator ``x - c * value`` forms the product itself).
    """
    name = "diffusion_row"
    if not _impl.inside_kernel():
        raise _TaichiSyntaxError(f"ti.nw.grid.{name} is available only inside kernels and ti.func")
    if not isinstance(scheme, str) or scheme not in _DIFFUSION_SCHEMES:
        raise _TaichiSyntaxError(f"ti.nw.grid.{name}: scheme must be 'compact' or 'isotropic', got {scheme!r}")
    D, dim_d, dt_d = _patch(name, "D", D)
    u, dim_u, dt_u = _patch(name, "u", u)
    if dt_d != dt_u:
        raise _TaichiTypeError(f"ti.nw.grid.{name}: D and u mix element types {dt_d} and {dt_u}")
    if dim_d != dim_u:
        raise _TaichiTypeError(f"ti.nw.grid.{name}: D and u are patches of {dim_d}-D and {dim_u}-D grids")
    dim, dt = dim_d, dt_d
    isotropic = scheme == "isotropic" and dim > 1
    spacings, checked = _spacing(name, h, dim, dt, per_axis_allowed=not isotropic)
    per_axis = any(s is not spacings[0] for s in spacings)
    op = f"{name}_{'isotropic' if isotropic else 'compact'}_{dim}d" + "_per_axis" * per_axis
    spacing = _make_matrix(spacings, dt) if per_axis else spacings[0]
    out = _native_form(name, op, dt, native, (D, u, spacing))
    if out is not None:
        return out
    if not isotropic:
        value, read = _compact_row(D, u, dim, spacings, dt)
    elif dim == 2:
        value, read = _karma_row(D, u, spacings[0], dt)
    else:
        value, read = _nineteen_point_row(D, u, spacings[0], dt)
    values = [_at(D, p) for p in read] + [_at(u, p) for p in read]
    status = _row_status(values, spacings, checked, dt)
    return _local(value), status


__all__ = [
    "STATUS_BAD_SPACING",
    "STATUS_NONFINITE",
    "STATUS_OK",
    "STATUS_SINGULAR",
    "compact_diffusion_into",
    "derivative_symbol",
    "diffusion_row",
    "gradient_adjoint_mode",
    "gradient_mode",
    "isotropic_green_mode",
    "project_gradient_mode",
    "project_sym_gradient_mode",
]
