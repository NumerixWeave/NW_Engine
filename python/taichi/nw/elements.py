# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Element operations, called inside kernels and ``ti.func``.

Scope: isoparametric maps, nodal gathers, gradients and force assembly, stiffness, mass and
diffusion blocks, matrix application, surface frames, face jumps and actions, dilatation and
characteristic lengths.

Operations of this version (inline Taichi code on every backend; some take
``native=`` for a native body of the same arithmetic):

* ``element_gather(field, conn, e, n_nodes)``: the nodal values of element
  ``e``, read once each, as a local matrix (or vector).
* ``isoparametric_map(X_el, dN_dxi, rtol=None)``: ``(detJ, dN_dX, status)``
  at one quadrature point of a three-dimensional element.
* ``element_pullback_map``, ``element_pullback_grad`` and
  ``element_pullback_force`` work directly with reference gradients and
  the inverse Jacobian, without forming physical shape gradients.
* ``element_gather_grad(V_el, dN_dX)``: the gradient
  ``sum_a V_el[a] (x) dN_dX[a]`` of gathered nodal values.
* ``element_force_accumulate(f_el, P, dN_dX, dV)`` and
  ``element_force_scatter(out, f_el, conn, e)``: nodal forces
  ``dV P dN_dX[a]`` summed over the points of an element in a local value,
  then added once per node and component to a global field.
* ``fbar_dilatation`` integrates volume and its logarithmic derivative.
* ``pk1_stiffness_block`` and ``pk1_stiffness_column`` use the full first
  Piola tangent for a single pair or a reusable weighted column.
* ``stiffness_column`` and its block contractions reuse one weighted
  material column across row nodes, optionally at finite deformation.
* ``stiffness_block``, ``stiffness_block_accumulate`` and
  ``geometric_stiffness_block`` form one node pair at one point.
* ``scalar_mass_block`` and ``scalar_diffusion_block`` return the symmetric
  ``n x n`` blocks ``w N N^T`` and ``w G G^T`` of a scalar unknown at one point.
  ``scalar_mass_row`` and ``scalar_diffusion_row`` return one row of them, for
  loops with one thread per element row.
* ``element_matrix_apply`` multiplies gathered nodal values by a stored
  element matrix.
* ``element_cfl_length`` bounds the time step using stiffness quadrature.
* ``corner_dilatational_length`` evaluates a corner-based length for linear and
  quadratic tetrahedra and hexahedra.
* ``surface_frame``, ``face_local_jump``, ``face_tangent_action`` and ``face_mass_apply`` work
  with TRI3, TRI6, QUAD4 and QUAD8 tables. Callers supply valid CSR indices
  and consistent runtime ndarray extents.

A typical element loop reads every node once, runs its quadrature points on
the local values and scatters once. The caller reads the i32 field ``failed``
afterwards and discards the forces unless it is zero::

    @ti.kernel
    def internal_force(n_nodes: ti.template(), n_qp: ti.template()):
        failed[None] = 0
        for e in range(n_elements):
            X_el = elements.element_gather(X, conn, e, n_nodes)
            U_el = elements.element_gather(U, conn, e, n_nodes)
            f_el = ti.Matrix.zero(ti.f64, n_nodes, 3)
            for q in ti.static(range(n_qp)):
                detJ, dN_dX, status = elements.isoparametric_map(X_el, dN_dxi[q])
                ti.atomic_max(failed[None], status)
                F = elements.element_gather_grad(U_el, dN_dX) + ti.Matrix.identity(ti.f64, 3)
                f_el = elements.element_force_accumulate(f_el, pk1(F), dN_dX, w[q] * detJ)
            elements.element_force_scatter(force, f_el, conn, e)

The element is passed as data, never as an element object, enum or
configuration class, so one operation serves every element type
(HEX8, HEX20, TET4, TET10, QUAD4, ...):

* counts ``n_nodes``, ``n_qp`` and ``dim`` (and ``block_dim`` where an
  operation has nodal blocks), Python integers passed as ``ti.template()``
  so that loops over them have a static trip count;
* reference shape values ``N[qp, a]``;
* reference shape gradients ``dN_dxi[qp, a, d]``;
* quadrature weights ``w[qp]``;
* connectivity ``conn[e, a]`` (i32 node index of local node ``a`` of element
  ``e``), with nodal fields or the gathered local arrays of one element.

Sizes. Local matrices need their sizes when the kernel is compiled. The
operations on local values, including the three
pull-back helpers, read ``n_nodes``, ``dim`` and the number of components
from the static shapes of their operands. ``element_gather`` takes ``n_nodes`` as a Python int: a
``ti.template()`` argument of the kernel, a ``ti.static`` value or a
constant of the enclosing Python scope. ``n_qp`` is the trip count of the
caller's ``ti.static(range(n_qp))`` loop. The table row ``dN_dxi[q]`` of one
point is an ``n_nodes x dim`` local matrix, for example an element of a
``ti.Matrix.field(n_nodes, dim, dtype, shape=n_qp)`` or a matrix built from a
scalar field ``dN_dxi[q, a, d]``. Each distinct ``n_nodes`` compiles its own
kernel.

Storage of values per point. A matrix or vector field stores the components
of one entry next to each other by default. A CUDA kernel writes them one at
a time, so the 32 threads of a warp write to places as far apart as an entry
is long: for an 8 x 3 matrix one store spreads over 3 KB in f32. With
``ti.Matrix.field(8, 3, ti.f64, shape=n, layout=ti.Layout.SOA)`` each
component is contiguous and so are the writes of a warp. For fields that a
loop over all points reads and writes in order, that alone made the same
operations up to 1.7 times faster. Milliseconds for 1,048,576 points on a
GB10, default / SOA for inputs and outputs:

=============================  =============  =============
operation                      f32            f64
=============================  =============  =============
``face_tangent_action`` TRI3   0.56 / 0.55    1.54 / 1.03
``face_tangent_action`` QUAD8  1.98 / 1.42    3.86 / 2.68
``face_local_jump`` QUAD8      1.62 / 0.99    3.10 / 1.83
``surface_frame`` QUAD4        0.53 / 0.46    1.05 / 0.86
``surface_frame`` QUAD8        0.95 / 0.69    1.74 / 1.27
=============================  =============  =============

Keep the default for nodal fields read through a connectivity, where one
entry is read at a time, and for fields handed to :mod:`taichi.nw.linalg`: a
field stored by component has no array view there, so its operations compile
a kernel for each set of fields. On a CPU the layouts were not compared.

Conventions shared by every operation of the module:

* Operands are plain tensors, fields and counts (Taichi matrices, vectors,
  scalars, fields and Python integers). No operation takes an application's
  objects, enums or configuration.
* Arithmetic is done in the dtype of the operands (f32 or f64); constants are
  formed in that dtype and nothing is promoted to a wider type. Sums are
  taken left to right in the order of their index.
* Symmetric second-order tensors as 6-vectors and fourth-order tensors as 6x6
  matrices use the pair order of :data:`taichi.nw.tensors.MANDEL_PAIRS`
  (``xx, yy, zz, xy, xz, yz``). Some operations select a Voigt layout through ``storage``.
* Index conventions: row ``a`` of a local nodal matrix is local node ``a``;
  a gradient ``G[i, j]`` is ``d v_i / d X_j`` (row: component, column:
  direction), so the deformation gradient is ``I + G`` of the displacement.
* An operation that can fail returns an i32 status as the operations of
  :mod:`taichi.nw.solvers` do: ``STATUS_OK`` (0) on success, a non-zero code
  documented with the operation otherwise. The codes are those of the
  shared list in ``taichi.nw._status``: -1, 0 and 2 as in every module, any
  other code unique across modules (16 and above), never 1 or 3. Operations
  do not raise inside kernels and do not clamp invalid input silently: the
  status reports it.
* Operand errors (a wrong shape, a non-float dtype, operands of two dtypes,
  a count that is not a Python int) raise ``TaichiTypeError`` when the kernel
  is compiled.

Status codes (i32, defined in ``taichi.nw._status``): ``STATUS_OK`` 0;
``STATUS_NONFINITE`` 2 (an infinite or NaN value); ``STATUS_SINGULAR`` 19
(singular isoparametric map under the relative test shared by
``isoparametric_map`` and ``element_pullback_map``, collapsed geometry or undefined
sliding direction); ``STATUS_INVERTED`` 20 (negative Jacobian
determinant of a map that is not singular).

``ti.nw.capabilities()`` lists the operations of this module under keys
``"elements.<name>"``, each with its ``tier``.
"""

import math as _math
from types import MappingProxyType as _MappingProxyType

from taichi.lang import impl as _impl
from taichi.lang import ops as _ops
from taichi.lang.any_array import AnyArray as _AnyArray
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.lang.matrix import make_matrix as _make_matrix
from taichi.lang.util import taichi_scope as _taichi_scope
from taichi.nw import _native, _native_table
from taichi.nw._elem_cfl import element_cfl_length
from taichi.nw._elem_corner_length import corner_dilatational_length
from taichi.nw._elem_fbar import fbar_dilatation
from taichi.nw._elem_surface import face_local_jump, face_mass_apply, face_tangent_action, surface_frame
from taichi.nw._status import (
    STATUS_INVERTED,
    STATUS_NONFINITE,
    STATUS_OK,
    STATUS_SINGULAR,
)
from taichi.types import primitive_types as _primitive_types

# The status values are those of taichi.nw._status. Here STATUS_SINGULAR
# means |det J| <= rtol * prod_j ||col_j(J)|| (the map is singular to working
# accuracy), and STATUS_INVERTED means det J < 0 for a map that is not
# singular (an inverted element, or nodes numbered with the opposite
# orientation). Both maps use these statuses.

# Default rtol of both maps by dtype name, 64 machine epsilons;
# read-only. The determinant of a computed J carries an absolute error of
# the order of 10 eps * prod_j ||col_j(J)|| (cofactor expansion; the sum of
# the absolute values of its six products is at most 3**1.5 times that
# product), so below this value its sign and size are rounding.
ISOPARAMETRIC_RTOL = _MappingProxyType({"f32": 64 * 2.0**-23, "f64": 64 * 2.0**-52})

_FLOAT_DTYPES = (_primitive_types.f32, _primitive_types.f64)
_INDEX_DTYPES = (
    _primitive_types.i8,
    _primitive_types.i16,
    _primitive_types.i32,
    _primitive_types.i64,
    _primitive_types.u8,
    _primitive_types.u16,
    _primitive_types.u32,
    _primitive_types.u64,
)
# Exponent bits of an infinite or NaN value, with the integer type to read them.
_EXPONENT = {"f32": (_primitive_types.i32, 0x7F800000), "f64": (_primitive_types.i64, 0x7FF0000000000000)}


def _key(dtype):
    return "f32" if dtype == _primitive_types.f32 else "f64"


def _local(value):
    # Each intermediate becomes a local variable, so an expression used
    # several times is evaluated once.
    return _impl.expr_init(value)


def _at(value, *indices):
    return _impl.subscript(None, value, *indices)


def _sel(cond, a, b):
    return _ops.select(cond, a, b)


def _c(dt, value):
    return _Expr(value, dtype=dt)


def _sum(terms):
    # Left to right, in the order of the index.
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


def _shape_of(expr):
    return tuple(expr.get_shape()) if expr.is_tensor() else ()


def _operand(name, what, value, ndims):
    """``value`` copied into a fresh local, its shape and its element type.

    Raises TaichiTypeError when the number of dimensions is not in ``ndims``
    or the element type is not f32 or f64.
    """
    expr = _Expr(value)
    shape = _shape_of(expr)
    dtype = expr.element_type()
    if dtype not in _FLOAT_DTYPES:
        raise _TaichiTypeError(f"ti.nw.elements.{name} supports f32 and f64, got {dtype} for {what}")
    if len(shape) not in ndims:
        kinds = " or ".join({0: "a scalar", 1: "a vector", 2: "a matrix"}[n] for n in ndims)
        raise _TaichiTypeError(f"ti.nw.elements.{name}: {what} must be {kinds}, got shape {shape}")
    return _local(expr), shape, dtype


def _common_dtype(name, *dtypes):
    for dtype in dtypes[1:]:
        if dtype != dtypes[0]:
            raise _TaichiTypeError(f"ti.nw.elements.{name}: operands mix element types {dtypes[0]} and {dtype}")
    return dtypes[0]


def _count(name, what, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise _TaichiTypeError(
            f"ti.nw.elements.{name}: {what} must be a Python int >= 1 (a ti.template() argument or"
            f" ti.static value), got {value!r}"
        )
    return value


def _scalar(name, what, value, dt):
    """A scalar of dtype ``dt``: a Python number as a constant, or a scalar expression of ``dt``."""
    if isinstance(value, bool):
        raise _TaichiTypeError(f"ti.nw.elements.{name}: {what} must be a number, got {value!r}")
    if isinstance(value, (int, float)):
        return _c(dt, float(value))
    expr = _Expr(value)
    if expr.is_tensor() or expr.element_type() != dt:
        raise _TaichiTypeError(
            f"ti.nw.elements.{name}: {what} must be a scalar of {dt}, got shape {_shape_of(expr)}"
            f" of {expr.element_type()}"
        )
    return _local(expr)


# Node counts whose operations on 3 components in 3 dimensions have native bodies.
_NATIVE_NODES = (4, 8, 10, 20)


def _nodal_form(name, n, sizes, dt, native, operands):
    # The one result of _nodal_results.
    results = _nodal_results(name, n, sizes, dt, native, operands)
    return None if results is None else results[0]


def _nodal_results(name, n, sizes, dt, native, operands, part=None):
    # As _native_results, for the body of n nodes and ``sizes`` = (components, dimensions).
    # ``part`` names the bodies of one part of the function ``name``.
    if n in _NATIVE_NODES and sizes == (3, 3):
        return _native_results(name, f"{part or name}_{n}", dt, native, operands)
    if native is True:
        raise _TaichiTypeError(
            f"ti.nw.elements.{name}: native=True needs {_NATIVE_NODES} nodes, 3 components and 3 dimensions,"
            f" got {n} nodes and sizes {sizes}"
        )
    return _native_results(name, name, dt, native, operands)


def _node(name, conn, e, a):
    """The global index ``conn[e, a]``; TaichiTypeError for a non-integer connectivity."""
    index = _Expr(_at(conn, e, a))
    if index.is_tensor() or index.element_type() not in _INDEX_DTYPES:
        raise _TaichiTypeError(
            f"ti.nw.elements.{name}: conn must be a two-dimensional integer field read as conn[e, a],"
            f" got entries of shape {_shape_of(index)} and type {index.element_type()}"
        )
    return _local(index)


def _nonfinite(x, key):
    # True when x has all exponent bits set (infinite or NaN); exact under fast math.
    itype, bits = _EXPONENT[key]
    mask = _Expr(bits, dtype=itype)
    return _ops.bit_and(_ops.bit_cast(x, itype), mask) == mask


@_taichi_scope
def element_gather(field, conn, e, n_nodes):
    """Nodal values of element ``e``: ``V_el[a] = field[conn[e, a]]`` for ``a = 0 .. n_nodes - 1``.

    ``field`` is a scalar or vector field (or ndarray) of f32 or f64 indexed by
    a global node number; ``conn`` a two-dimensional integer field with
    ``conn[e, a]`` the global node of local node ``a``; ``e`` the element (a
    Taichi or Python integer); ``n_nodes`` a Python int (``ti.template()``
    argument, ``ti.static`` value or constant of the enclosing scope).

    Returns, as a local value of the field's dtype:

    * an ``n_nodes``-vector ``V_el[a] = field[conn[e, a]]`` for a scalar field;
    * an ``n_nodes x m`` matrix ``V_el[a, i] = field[conn[e, a]][i]`` for a
      field of ``m``-vectors (row ``a`` is node ``a``).

    Each node value is read from ``field`` once; the caller keeps ``V_el``
    and reuses it at every quadrature point of the element. Node numbers are
    used as given: an index outside ``field`` is the caller's error, as for
    any field access (``debug=True`` checks bounds).
    """
    name = "element_gather"
    n = _count(name, "n_nodes", n_nodes)
    values = []
    for a in range(n):
        node = _node(name, conn, e, a)
        values.append(_local(_at(field, node)))
    first = _Expr(values[0])
    shape = _shape_of(first)
    dt = first.element_type()
    if dt not in _FLOAT_DTYPES:
        raise _TaichiTypeError(f"ti.nw.elements.{name} supports f32 and f64 fields, got {dt}")
    if shape == ():
        return _make_matrix(values, dt)
    if len(shape) == 1:
        return _make_matrix([[_at(v, i) for i in range(shape[0])] for v in values], dt)
    raise _TaichiTypeError(f"ti.nw.elements.{name}: field must hold scalars or vectors, got entries of shape {shape}")


@_taichi_scope
def isoparametric_map(X_el, dN_dxi, rtol=None, *, native=False):
    """``(detJ, dN_dX, status)`` of the isoparametric map at one quadrature point.

    Operands (one dtype, f32 or f64; ``n = n_nodes >= 2`` from their static
    shapes):

    * ``X_el``: ``n x 3`` reference nodal coordinates, ``X_el[a, i]`` the
      coordinate ``i`` of local node ``a``;
    * ``dN_dxi``: ``n x 3`` reference shape gradients at the point,
      ``dN_dxi[a, k] = dN_a / dxi_k`` (row ``q`` of the table
      ``dN_dxi[qp, a, d]``);
    * ``rtol``: tolerance of the singularity test. ``None`` (default) takes
      ``ISOPARAMETRIC_RTOL`` of the dtype (64 eps: ``2**-17`` in f32,
      ``2**-46`` in f64); a Python number must be finite and ``>= 0``; a
      scalar expression of the operands' dtype is used as given.

    Mathematics (exact; the computation follows it term by term)::

        J[i, k]     = sum_{a=1}^{n-1} (X_el[a, i] - X_el[0, i]) dN_dxi[a, k]
        C[i, k]     = J[i+1, k+1] J[i+2, k+2] - J[i+1, k+2] J[i+2, k+1]
                      (indices mod 3: the cofactor matrix of J)
        detJ        = J[0, 0] C[0, 0] + J[0, 1] C[0, 1] + J[0, 2] C[0, 2]
        Jinv[k, j]  = C[j, k] / detJ
        dN_dX[a, j] = sum_{k=0}^{2} dN_dxi[a, k] Jinv[k, j]

    ``J[i, k] = dX_i / dxi_k``. For shape functions that sum to one, the
    gradients of each column of ``dN_dxi`` sum to zero and ``J = X_el^T
    dN_dxi``; node 0 is taken as the origin so that ``J`` keeps its
    relative accuracy for an element far from the coordinate origin (a
    micron-sized element at millimetre coordinates in f32). ``detJ`` and
    ``Jinv`` share one cofactor pass; ``1 / detJ`` is formed once and
    ``Jinv`` is ``C^T`` times it. ``dN_dX[a, j] = dN_a / dX_j``.

    Status, first that applies:

    * ``STATUS_NONFINITE`` (2): an entry of ``J`` or ``detJ`` is infinite or
      NaN (non-finite input, or overflow);
    * ``STATUS_SINGULAR`` (19):
      ``|detJ| <= rtol * ||J[:, 0]|| ||J[:, 1]|| ||J[:, 2]||`` (Euclidean
      column norms). The ratio ``|detJ| / prod_k ||J[:, k]||`` lies in
      ``[0, 1]`` (Hadamard), is 1 for orthogonal columns and does not change
      when the element is scaled, so a micron-sized element passes like a
      metre-sized one and a thin but well-shaped element passes; it measures
      how close the three reference directions are to a plane. For entries
      smaller in magnitude than about 1.1e-19 (f32) or 1.5e-154 (f64),
      the squares can be subnormal or zero. If all three squares vanish,
      the column norm is zero and any nonzero determinant passes the
      singularity test. For a sufficiently small element the determinant
      itself rounds to zero and the element reads as singular. For ``J = s I``
      this happens below ``s`` of about 2.3e-13 (f32) or 2.8e-103 (f64) where
      subnormals are flushed, and 8.9e-16 or 1.35e-108 otherwise. Overflow
      can make the threshold infinite, so every finite determinant reads
      as singular, or NaN after multiplication by zero, so even a zero
      determinant passes.
    * ``STATUS_INVERTED`` (20): ``detJ < 0`` (inverted element, or nodes
      numbered with the opposite orientation). A zero determinant never gives
      ``STATUS_INVERTED``.
    * ``STATUS_OK`` (0) otherwise.

    Results by status: ``detJ`` is always the computed determinant (NaN or
    infinite with ``STATUS_NONFINITE``). ``dN_dX`` is the formula above with
    ``STATUS_OK`` and ``STATUS_INVERTED`` (a valid map; the volume factor is
    then ``|detJ|``) and zero with ``STATUS_SINGULAR`` and
    ``STATUS_NONFINITE``. The caller keeps ``detJ`` (the volume factor
    ``w[q] * detJ`` of the point), ``dN_dX`` (for gradients and forces at the
    point) and ``status``; ``J`` and ``Jinv`` are not returned.

    ``native`` is as in :func:`stiffness_block`. The native bodies are for 4,
    8, 10 or 20 nodes and take ``rtol``, or its default, as an operand. For
    other sizes ``native=True`` raises and ``"auto"`` is the inline form.
    """
    return _map("isoparametric_map", X_el, dN_dxi, rtol, False, native)


@_taichi_scope
def element_pullback_map(X_el, dN_dxi, rtol=None, *, native=False):
    """Return (detJ, Jinv, status) for two n x 3 matrices at one point.

    Coordinates already relative to node zero are valid. Subtracting
    the zero first row leaves them unchanged. Row zero of dN_dxi is not
    read. Its implied value is minus the sum of all other rows, even when
    the stored table has rounding residuals. As in :func:`isoparametric_map`,
    J uses differences from node zero, with the same tolerance and statuses.
    Jinv is zero on singular or nonfinite maps and valid on inverted maps.

    ``native`` is as in :func:`stiffness_block`. The native bodies are for 4,
    8, 10 or 20 nodes and take ``rtol``, or its default, as an operand. For
    other sizes ``native=True`` raises and ``"auto"`` is the inline form.
    """
    return _map("element_pullback_map", X_el, dN_dxi, rtol, True, native)


def _relative_product(V, D, n, d, m):
    """Rows of (V - V[0])^T D, with one row for scalar data."""
    rows = []
    for i in range(m or 1):
        v = [_at(V, a, i) if m else _at(V, a) for a in range(n)]
        rel = [_local(v[a] - v[0]) for a in range(1, n)]
        rows.append([_local(_sum([rel[a - 1] * _at(D, a, k) for a in range(1, n)])) for k in range(d)])
    return rows


def _tolerance(name, rtol, dt):
    """``rtol`` of a map as a value of ``dt``: the default for None, a constant for a Python number."""
    if rtol is None:
        return _c(dt, ISOPARAMETRIC_RTOL[_key(dt)])
    if isinstance(rtol, (int, float)) and not isinstance(rtol, bool):
        if not _math.isfinite(rtol) or rtol < 0:
            raise _TaichiTypeError(f"ti.nw.elements.{name}: rtol must be finite and >= 0, got {rtol!r}")
        return _c(dt, float(rtol))
    return _scalar(name, "rtol", rtol, dt)


def _map(name, X_el, dN_dxi, rtol, inverse, native):
    X, xs, dt_x = _operand(name, "X_el", X_el, (2,))
    D, ds, dt_d = _operand(name, "dN_dxi", dN_dxi, (2,))
    dt = _common_dtype(name, dt_x, dt_d)
    if xs[1] != 3 or xs[0] < 2:
        raise _TaichiTypeError(f"ti.nw.elements.{name}: X_el must be an n_nodes x 3 matrix with n_nodes >= 2, got {xs}")
    if ds != xs:
        raise _TaichiTypeError(f"ti.nw.elements.{name}: dN_dxi must have the shape of X_el, {xs}, got {ds}")
    key = _key(dt)
    tol = _tolerance(name, rtol, dt)
    n = xs[0]
    results = _nodal_results(name, n, (3, 3), dt, native, (X, D, tol))
    if results is not None:
        return tuple(results)
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    i32 = _primitive_types.i32

    J = _relative_product(X, D, n, 3, 3)
    C = [
        [
            _local(
                J[(i + 1) % 3][(k + 1) % 3] * J[(i + 2) % 3][(k + 2) % 3]
                - J[(i + 1) % 3][(k + 2) % 3] * J[(i + 2) % 3][(k + 1) % 3]
            )
            for k in range(3)
        ]
        for i in range(3)
    ]
    det = _local(J[0][0] * C[0][0] + J[0][1] * C[0][1] + J[0][2] * C[0][2])
    norms = [_ops.sqrt(J[0][k] * J[0][k] + J[1][k] * J[1][k] + J[2][k] * J[2][k]) for k in range(3)]
    bound = _local(tol * (norms[0] * norms[1] * norms[2]))

    nonfinite = _nonfinite(det, key)
    for i in range(3):
        for k in range(3):
            nonfinite = nonfinite | _nonfinite(J[i][k], key)
    singular = _ops.abs(det) <= bound
    inverted = det < zero
    status = _local(
        _sel(
            nonfinite,
            _Expr(STATUS_NONFINITE, dtype=i32),
            _sel(
                singular,
                _Expr(STATUS_SINGULAR, dtype=i32),
                _sel(inverted, _Expr(STATUS_INVERTED, dtype=i32), _Expr(STATUS_OK, dtype=i32)),
            ),
        )
    )
    usable = _local((status == STATUS_OK) | (status == STATUS_INVERTED))
    # 1 / detJ only where the map is usable, so no infinity is formed otherwise.
    inv_det = _local(one / _sel(usable, det, one))
    Jinv = [[_local(C[j][k] * inv_det) for j in range(3)] for k in range(3)]
    if inverse:
        return det, _make_matrix([[_sel(usable, x, zero) for x in row] for row in Jinv], dt), status
    dN_dX = _make_matrix(
        [[_sel(usable, _sum([_at(D, a, k) * Jinv[k][j] for k in range(3)]), zero) for j in range(3)] for a in range(n)],
        dt,
    )
    return det, dN_dX, status


@_taichi_scope
def element_gather_grad(V_el, dN_dX, *, native=False):
    """Gradient of gathered nodal values: ``G = sum_a V_el[a] (x) dN_dX[a]``.

    ``dN_dX`` is ``n x d`` (``dN_dX[a, j] = dN_a / dX_j`` at one point, from
    :func:`isoparametric_map`); ``V_el`` holds the nodal values of the same
    ``n`` nodes (from :func:`element_gather`), in the dtype of ``dN_dX``:

    * ``V_el`` an ``n x m`` matrix (vector field, row ``a`` node ``a``):
      ``G[i, j] = sum_{a=0}^{n-1} V_el[a, i] dN_dX[a, j]``, an ``m x d``
      matrix, the gradient ``d v_i / d X_j``. For the displacement the
      deformation gradient is ``F = I + G``.
    * ``V_el`` an ``n``-vector (scalar field):
      ``g[j] = sum_{a=0}^{n-1} V_el[a] dN_dX[a, j]``, a ``d``-vector.

    Sums run over ``a`` left to right. No status: non-finite values pass
    through. The caller keeps ``V_el`` across the points of the element and
    calls this once per point.

    ``native`` is as in :func:`stiffness_block`. The native bodies are for
    3 components in 3 dimensions and 4, 8, 10 or 20 nodes. For other sizes
    ``native=True`` raises and ``"auto"`` is the inline form.
    """
    name = "element_gather_grad"
    V, vs, dt_v = _operand(name, "V_el", V_el, (1, 2))
    G, gs, dt_g = _operand(name, "dN_dX", dN_dX, (2,))
    dt = _common_dtype(name, dt_v, dt_g)
    n, d = gs
    if vs[0] != n:
        raise _TaichiTypeError(f"ti.nw.elements.{name}: V_el must have {n} rows (the rows of dN_dX), got shape {vs}")
    grad = _nodal_form(name, n, (*vs[1:], d), dt, native, (V, G))
    if grad is not None:
        return grad
    if len(vs) == 1:
        return _make_matrix([_sum([_at(V, a) * _at(G, a, j) for a in range(n)]) for j in range(d)], dt)
    m = vs[1]
    return _make_matrix(
        [[_sum([_at(V, a, i) * _at(G, a, j) for a in range(n)]) for j in range(d)] for i in range(m)], dt
    )


@_taichi_scope
def element_force_accumulate(f_el, P, dN_dX, dV, *, native=False):
    """``f_el`` plus the nodal forces of one quadrature point: ``f_el[a] + dV P dN_dX[a]``.

    ``dN_dX`` is ``n x d`` at the point; ``dV`` the volume of the point,
    ``w[q] * detJ`` (a scalar of the operands' dtype or a Python number); all
    tensors of one dtype:

    * ``P`` an ``m x d`` matrix (a first Piola-Kirchhoff stress for ``m = d =
      3``) and ``f_el`` an ``n x m`` matrix: returns the ``n x m`` matrix
      ``f_el[a, i] + sum_{j=0}^{d-1} (dV P[i, j]) dN_dX[a, j]``;
    * ``P`` a ``d``-vector (a flux) and ``f_el`` an ``n``-vector: returns
      ``f_el[a] + sum_{j=0}^{d-1} (dV P[j]) dN_dX[a, j]``.

    ``dV P`` is formed once per point. Summed over the points of an element,
    ``f[a, i] = sum_q w[q] detJ_q sum_j P_q[i, j] dN_dX_q[a, j]``, the nodal
    vector ``B^T P`` of virtual work: ``sum_a f[a] . v[a] = sum_q w[q] detJ_q
    P_q : grad v_q`` for every nodal ``v``. Start from a zero ``f_el`` and
    reassign it at each point (``f_el = element_force_accumulate(f_el, ...)``)
    in a loop over the points that is serial: inside the element loop, or
    ``ti.static``. Taichi runs the outermost loop of a kernel in parallel, and
    there the reassignment loses points. For a single element without an
    element loop, add the term of a point with ``+=``, which is atomic:
    ``f_el += element_force_accumulate(ti.Matrix.zero(dt, n, m), ...)``.
    ``f_el`` stays in local storage until :func:`element_force_scatter`. No status:
    the caller decides from the status of :func:`isoparametric_map` whether a
    point contributes; non-finite values pass through.

    ``native`` is as in :func:`stiffness_block`. The native bodies are for
    3 components in 3 dimensions and 4, 8, 10 or 20 nodes. For other sizes
    ``native=True`` raises and ``"auto"`` is the inline form.
    """
    name = "element_force_accumulate"
    F, fs, dt_f = _operand(name, "f_el", f_el, (1, 2))
    S, ps, dt_p = _operand(name, "P", P, (1, 2))
    G, gs, dt_g = _operand(name, "dN_dX", dN_dX, (2,))
    dt = _common_dtype(name, dt_f, dt_p, dt_g)
    n, d = gs
    scale = _scalar(name, "dV", dV, dt)
    if len(ps) == 2:
        m = ps[0]
        if ps[1] != d:
            raise _TaichiTypeError(f"ti.nw.elements.{name}: P must have {d} columns (the columns of dN_dX), got {ps}")
        if fs != (n, m):
            raise _TaichiTypeError(f"ti.nw.elements.{name}: f_el must be {n} x {m} for this P and dN_dX, got {fs}")
        force = _nodal_form(name, n, (m, d), dt, native, (F, S, G, scale))
        if force is not None:
            return force
        sp = [[_local(scale * _at(S, i, j)) for j in range(d)] for i in range(m)]
        return _make_matrix(
            [[_at(F, a, i) + _sum([sp[i][j] * _at(G, a, j) for j in range(d)]) for i in range(m)] for a in range(n)],
            dt,
        )
    if ps != (d,):
        raise _TaichiTypeError(f"ti.nw.elements.{name}: a vector P must have {d} entries, got {ps}")
    if fs != (n,):
        raise _TaichiTypeError(f"ti.nw.elements.{name}: f_el must be an {n}-vector for a vector P, got {fs}")
    _nodal_form(name, n, (d,), dt, native, ())  # no body: raises for native=True
    sp = [_local(scale * _at(S, j)) for j in range(d)]
    return _make_matrix([_at(F, a) + _sum([sp[j] * _at(G, a, j) for j in range(d)]) for a in range(n)], dt)


def _mirror(lower, n, dt):
    # One value per unordered pair, written to both triangles.
    return _make_matrix([[lower[max(a, b)][min(a, b)] for b in range(n)] for a in range(n)], dt)


# Node counts with native bodies of the scalar blocks, in three dimensions for the diffusion
# block.
_SCALAR_NATIVE_NODES = (4, 8, 10, 20)


def _scalar_native_form(name, n, d, dt, native, operands):
    # The block of the native body for n nodes, or None for the inline form.
    if n in _SCALAR_NATIVE_NODES and d in (None, 3):
        return _native_form(name, f"{name}_{n}", dt, native, operands)
    if _native.use_native(name, dt, native, f"ti.nw.elements.{name}"):
        raise _TaichiTypeError(
            f"ti.nw.elements.{name}: native=True needs one of {_SCALAR_NATIVE_NODES} nodes"
            + ("" if d is None else " in 3 dimensions") + f", got {n}" + ("" if d is None else f" in {d}")
        )
    return None


@_taichi_scope
def scalar_mass_block(N, weight, *, native=False):
    """Return the symmetric n x n block K[a,b] = weight N[a] N[b] of a scalar unknown at one point.

    N holds the n shape values at the point and weight is a number or a
    scalar of the dtype of N, for example a capacity or reaction
    coefficient times the point volume. weight N[a] is formed once per
    row, and each pair is computed once and written to both triangles, so
    the block is exactly symmetric. Add the result to the element matrix
    at each point. No status: nonfinite values pass through.

    ``native`` is as in :func:`stiffness_block`, with native bodies for 4, 8,
    10 and 20 nodes. For another count ``native=True`` raises and ``"auto"``
    is the inline form.

    On a GPU a loop with one thread per row can be much faster, above all for
    20 nodes: see :func:`scalar_mass_row`.
    """
    name = "scalar_mass_block"
    N, shape, dt = _operand(name, "N", N, (1,))
    w = _scalar(name, "weight", weight, dt)
    n = shape[0]
    block = _scalar_native_form(name, n, None, dt, native, (N, w))
    if block is not None:
        return block
    rows = [_local(w * _at(N, a)) for a in range(n)]
    lower = [[_local(rows[a] * _at(N, b)) for b in range(a + 1)] for a in range(n)]
    return _mirror(lower, n, dt)


@_taichi_scope
def scalar_diffusion_block(dN_dX, weight, *, native=False):
    """Return the symmetric n x n block K[a,b] = weight sum_j dN_dX[a,j] dN_dX[b,j] at one point.

    dN_dX is the n x d matrix of physical shape gradients from
    :func:`isoparametric_map` and weight a number or a scalar of its dtype,
    for example an isotropic conductivity times the point volume. The
    weighted gradients are formed once per row, and each pair is computed
    once and written to both triangles. The matching residual
    ``weight G (G^T x)`` is :func:`element_gather_grad` followed by
    :func:`element_force_accumulate` with a vector flux. No status:
    nonfinite values pass through.

    ``native`` is as in :func:`stiffness_block`, with native bodies for 4, 8,
    10 and 20 nodes in three dimensions. For other sizes ``native=True``
    raises and ``"auto"`` is the inline form.
    """
    name = "scalar_diffusion_block"
    G, (n, d), dt = _operand(name, "dN_dX", dN_dX, (2,))
    w = _scalar(name, "weight", weight, dt)
    block = _scalar_native_form(name, n, d, dt, native, (G, w))
    if block is not None:
        return block
    rows = [[_local(w * _at(G, a, j)) for j in range(d)] for a in range(n)]
    lower = [[_local(_sum([rows[a][j] * _at(G, b, j) for j in range(d)])) for b in range(a + 1)] for a in range(n)]
    return _mirror(lower, n, dt)


def _row_operands(name, what, table, node, ndims, node_shape):
    # The table of the point and the entry of the row's node, in fresh locals.
    table, shape, dt = _operand(name, what, table, (ndims,))
    node, other_shape, other = _operand(name, what + "_a", node, (ndims - 1,))
    _common_dtype(name, dt, other)
    if other_shape != node_shape(shape):
        raise _TaichiTypeError(
            f"ti.nw.elements.{name}: {what}_a must have shape {node_shape(shape)}, the entry of one node, got {other_shape}"
        )
    return table, node, shape, dt


@_taichi_scope
def scalar_mass_row(N, N_a, weight):
    """Return the row ``K[a, :] = weight N[a] N`` of :func:`scalar_mass_block` as an n-vector.

    N holds the n shape values at the point, N_a the one of the node of the
    row, and weight is a number or a scalar of their dtype. The caller reads
    N_a from its table with the run-time index a: an index into a local
    vector would keep the vector in per-thread memory. No status: nonfinite
    values pass through.

    For loops with one thread per element row. Such a thread holds n sums, a
    thread that forms the whole matrix n (n + 1) / 2. For 20 nodes that is 210
    sums, in f64 more than the 255 registers of 32 bits of a CUDA thread; in
    f32 the sums alone would fit. The matrix is symmetric, so
    row a can be stored as column a: neighbouring threads then write
    neighbouring entries, where whole-element threads each write to a place
    of their own. The geometry is computed once per point in a loop before,
    not once per row. The caller reads the i32 field failed after it and
    discards K unless it is zero::

        failed[None] = 0
        for e in range(n_elements):
            X_el = elements.element_gather(X, conn, e, n_nodes)
            for q in range(n_qp):
                detJ, Jinv, status = elements.element_pullback_map(X_el, dN_dxi[q])
                ti.atomic_max(failed[None], status)
                dV[e, q] = w[q] * detJ
                metric[e, q] = w[q] * detJ * (Jinv @ Jinv.transpose())
        for e, a in ti.ndrange(n_elements, n_nodes):
            row = ti.Vector.zero(ti.f64, n_nodes)
            for q in range(n_qp):
                dN_a = ti.Vector([dN_dxi[q][a, d] for d in range(3)])
                row += elements.scalar_mass_row(N[q], N[q][a], capacity * dV[e, q])
                row += elements.scalar_diffusion_row(dN_dxi[q], dN_a, conductivity * metric[e, q])
            for b in ti.static(range(n_nodes)):
                K[e, b, a] = row[b]

    The blocks remain the better form where arithmetic is the limit: the rows
    form both triangles and so do nearly twice the products. Both blocks
    summed over the points of an element, with one gradient table for all
    elements, on a GB10 (milliseconds for 262,144 points, blocks / rows). The
    loop above, with the geometry of each element, was not timed:

    ======  =============  =============
    nodes   f32            f64
    ======  =============  =============
    8       0.161 / 0.057  0.609 / 0.857
    10      0.441 / 0.149  1.049 / 1.334
    20      2.916 / 0.286  11.83 / 5.273
    ======  =============  =============

    A GB10 has few f64 units; a data-centre GPU, where rows in f64 may win at
    8 and 10 nodes too, was not timed. On a CPU, which has neither limit, use
    the blocks.

    The product N[a] N[b] is formed before the weight, so without
    ``fast_math`` the entry (a, b) of one row has the bits of the entry
    (b, a) of the other, in f32 on CUDA to rounding. It can differ from the
    block in the last bits.
    """
    name = "scalar_mass_row"
    N, value, (n,), dt = _row_operands(name, "N", N, N_a, 1, lambda shape: ())
    w = _scalar(name, "weight", weight, dt)
    return _make_matrix([_local(w * (value * _at(N, b))) for b in range(n)], dt)


@_taichi_scope
def scalar_diffusion_row(dN, dN_a, weight):
    """Return one row of a diffusion block as an n-vector: ``K[a, b] = dN[a] . (weight dN[b])``.

    dN is an n x d matrix of shape gradients at one point and the d-vector
    dN_a its row a, read by the caller. weight is one of

    * a number or a scalar of their dtype, with physical gradients: the row of
      :func:`scalar_diffusion_block`;
    * a d x d matrix M of their dtype: ``K[a, b] = sum_ij dN[a, i] M[i, j]
      dN[b, j]``. With reference gradients and ``M = k dV Jinv Jinv^T`` this
      is the block of an isotropic conductivity k without forming physical
      gradients, and with ``M = dV Jinv C Jinv^T`` that of a conductivity
      matrix C.

    When to use rows, and the loop around them, is described at
    :func:`scalar_mass_row`. Storing row a as column a needs a symmetric M.
    Without ``fast_math`` the entries (a, b) and (b, a) of two rows have the
    same bits for a scalar weight, except in f32 on CUDA, where they agree
    to rounding. For a symmetric matrix they agree to rounding. No status: nonfinite values pass through.
    """
    name = "scalar_diffusion_row"
    G, g, (n, d), dt = _row_operands(name, "dN", dN, dN_a, 2, lambda shape: shape[1:])
    if not isinstance(weight, (int, float)) and _Expr(weight).is_tensor():
        M, shape, other = _operand(name, "weight", weight, (2,))
        _common_dtype(name, dt, other)
        if shape != (d, d):
            raise _TaichiTypeError(f"ti.nw.elements.{name}: weight must be a scalar or a {d} x {d} matrix, got {shape}")
        flux = [_local(_sum([_at(g, i) * _at(M, i, j) for i in range(d)])) for j in range(d)]
        return _make_matrix([_local(_sum([flux[j] * _at(G, b, j) for j in range(d)])) for b in range(n)], dt)
    w = _scalar(name, "weight", weight, dt)
    return _make_matrix([_local(w * _sum([_at(g, j) * _at(G, b, j) for j in range(d)])) for b in range(n)], dt)


@_taichi_scope
def element_matrix_apply(K, e, x_el):
    """Return y_el = K_e x_el for the stored matrix of element ``e``.

    K is a scalar field or ndarray read as K[e, r, c], the dense element
    matrix of element e with rows and columns ordered node by node:
    r = a m + i for local node a and component i. x_el holds the gathered
    nodal values of the element (from :func:`element_gather`): an n x m
    matrix for a field of m-vectors or an n-vector for a scalar field
    (m = 1). The result has the shape and dtype of x_el:

        y_el[a, i] = sum_{b, j} K[e, a m + i, b m + j] x_el[b, j]

    with the sum taken over c = b m + j in increasing order. Every entry
    of K_e is read once and x_el is not read from the field again, so a
    whole product needs one gather and one :func:`element_force_scatter`
    per element. The code is straight-line: (n m)^2 loads and products,
    3600 for a 20-node element with three components, all of which are
    compiled into the calling kernel. K must hold at least n m rows and
    columns per element and entries of the dtype of x_el; the index e is
    used as given. No status: nonfinite values pass through.

    A whole product y = sum_e P_e^T K_e P_e x is a loop over elements of
    gather, this function and scatter. The caller owns four things there:

    * x and y are different fields. Elements run in parallel, so with one
      field an element would gather values that another has already added
      to, and zeroing y would erase x. Copy x first when the result must
      replace it.
    * y is set to zero once before the loop; the scatter only adds.
    * Every connectivity entry is a valid node. There is no skip value: a
      negative or padding index is read and written like any other.
    * Constraints and contributions that are not in K (a stabilization
      term, a prescribed row) are applied by the caller around the loop.

    A node that occurs in several elements, or twice in one, receives one
    atomic addition per occurrence, in no fixed order.

    For the same stored matrices a plain loop with one thread per row was
    faster in every case measured, on a GB10 and on an A100, where it took 39
    to 62 % of the time. Prefer it for whole products on a GPU, and use this
    function where one thread already works on the whole element::

        y.fill(0)
        for e, r in ti.ndrange(n_elements, 3 * n_nodes):
            total = ti.cast(0, ti.f64)
            for c in range(3 * n_nodes):
                total += K[e, r, c] * x[conn[e, c // 3]][c % 3]
            y[conn[e, r // 3]][r % 3] += total

    Milliseconds for one product with three components and 262,144 quadrature
    points (1 per TET4, 4 per TET10, 8 per HEX8 and HEX20), f32 / f64. The two
    devices ran different engine versions:

    =================  =============  =============  =============  =============
    form               TET4           TET10          HEX8           HEX20
    =================  =============  =============  =============  =============
    GB10
    this function      1.12 / 2.31    2.09 / 4.26    0.65 / 1.30    4.18 / 8.90
    row loop           1.03 / 2.27    1.61 / 3.51    0.53 / 1.01    3.40 / 7.70
    BSR matrix         0.17 / 0.49    1.00 / 1.97    0.33 / 0.63    3.32 / 6.06
    no matrix          0.13 / 0.53    0.12 / 0.99    0.05 / 0.89    0.15 / 1.99
    A100
    this function      0.30 / 0.47    0.67 / 0.86    0.27 / 0.28    0.86 / 1.96
    row loop           0.18 / 0.27    0.26 / 0.43    0.11 / 0.18    0.50 / 0.95
    BSR matrix         0.17 / 0.21    0.33 / 0.43    0.20 / 0.24    0.80 / 1.06
    =================  =============  =============  =============  =============

    An assembled :class:`taichi.nw.linalg.BSR3Matrix` beats the row loop in
    all of these on the GB10. On the A100 it does so for TET4 only, the two
    are equal for TET10 in f64, and the row loop wins for HEX8, HEX20 and
    TET10 in f32.

    "No matrix" computes the action of the stiffness from the coordinates and
    was not timed on an A100. It needs no assembly when the material changes::

        y.fill(0)
        failed[None] = 0
        for e in range(n_elements):
            X_el = elements.element_gather(X, conn, e, n_nodes)
            x_el = elements.element_gather(x, conn, e, n_nodes)
            y_el = ti.Matrix.zero(ti.f64, n_nodes, 3)
            for q in range(n_qp):
                detJ, dN_dX, status = elements.isoparametric_map(X_el, dN_dxi[q])
                ti.atomic_max(failed[None], status)
                G = elements.element_gather_grad(x_el, dN_dX)
                stress = mu * (G + G.transpose()) + lam * G.trace() * ti.Matrix.identity(ti.f64, 3)
                y_el = elements.element_force_accumulate(y_el, stress, dN_dX, w[q] * detJ)
            elements.element_force_scatter(y, y_el, conn, e)

    The caller reads the i32 field failed after the loop and discards y
    unless it is zero. For a nonlinear material, stress is the directional
    derivative of the first Piola stress along G. It loses to a stored form

    * in f64 on a device with few f64 units, for elements with few nodes: to
      BSR for TET4 and HEX8 above;
    * with a costly material law, which it evaluates at every point of every
      product. The law timed, isotropic linear elasticity, is about the
      cheapest there is;
    * with more points per element: its cost grows with them, that of a stored
      matrix does not. HEX20 was timed with 8 points. Scaled to 27, an
      estimate and not a measurement, it takes 6.7 ms in f64 on the GB10,
      more than BSR;
    * when a direct solver or a preconditioner needs the matrix anyway.

    The times are for the same loop with :func:`element_pullback_map`,
    :func:`element_pullback_grad` and :func:`element_pullback_force`, each
    reading its own copy of the table dN_dxi, so that no copy has to be held
    from one step to the next.
    """
    name = "element_matrix_apply"
    x, xs, dt = _operand(name, "x_el", x_el, (1, 2))
    n = xs[0]
    m = xs[1] if len(xs) == 2 else 1
    values = [_at(x, c // m, c % m) if len(xs) == 2 else _at(x, c) for c in range(n * m)]
    result = []
    for r in range(n * m):
        terms = []
        for c in range(n * m):
            entry = _Expr(_at(K, e, r, c))
            if entry.is_tensor() or entry.element_type() != dt:
                raise _TaichiTypeError(
                    f"ti.nw.elements.{name}: K must hold scalars of {dt} read as K[e, r, c], got entries of"
                    f" shape {_shape_of(entry)} and type {entry.element_type()}"
                )
            terms.append(entry * values[c])
        result.append(_local(_sum(terms)))
    if len(xs) == 1:
        return _make_matrix(result, dt)
    return _make_matrix([[result[a * m + i] for i in range(m)] for a in range(n)], dt)


# Symmetric pair lookup in xx, yy, zz, xy, xz, yz order.
_PAIR = ((0, 3, 4), (3, 1, 5), (4, 5, 2))


def _block_operand(name, label, value, shape):
    value, actual, dt = _operand(name, label, value, (len(shape),))
    if actual != shape:
        raise _TaichiTypeError(f"ti.nw.elements.{name}: {label} must have shape {shape}, got {actual}")
    return value, dt


def _block_inputs(name, a, b, label, tensor, size, weight):
    a, da = _block_operand(name, "grad_a", a, (3,))
    b, db = _block_operand(name, "grad_b", b, (3,))
    tensor, dc = _block_operand(name, label, tensor, (size, size))
    dt = _common_dtype(name, da, db, dc)
    return a, b, tensor, _scalar(name, "weight", weight, dt), dt


def _native_form(name, op, dt, native, operands):
    # The one result of the native operation ``op``, or None where the inline form is asked for.
    results = _native_results(name, op, dt, native, operands)
    return None if results is None else results[0]


def _native_results(name, op, dt, native, operands):
    # The results of the native operation ``op``, or None where the inline form is asked for.
    public = f"ti.nw.elements.{name}"
    if _native.use_native(op, dt, native, public):
        return _native.insert(op, operands, public)
    return None


def _weighted_products(a, b, w):
    wa = [_local(w * _at(a, j)) for j in range(3)]
    return [[_local(wa[j] * _at(b, l)) for l in range(3)] for j in range(3)]


_PK1_STORAGE = ("flat81", "t4")
_MATERIAL_STORAGE = ("mandel", "voigt", "voigt_gamma")


def _pk1_tangent(name, A, storage):
    if not isinstance(storage, str) or storage not in _PK1_STORAGE:
        raise _TaichiTypeError(f"ti.nw.elements.{name}: storage must be flat81 or t4")
    flat = storage == "flat81"
    A, dt = _block_operand(name, "A", A, (81,) if flat else (9, 9))

    def component(row, col):
        return _at(A, 9*row + col) if flat else _at(A, row, col)

    return A, component, dt


def _pk1_block(name, K, grad_a, grad_b, A, weight, storage, native):
    A, component, dt = _pk1_tangent(name, A, storage)
    a, da = _block_operand(name, "grad_a", grad_a, (3,))
    b, db = _block_operand(name, "grad_b", grad_b, (3,))
    _common_dtype(name, dt, da, db)
    if K is not None:
        K, dk = _block_operand(name, "K", K, (3, 3))
        _common_dtype(name, dt, dk)
    w = _scalar(name, "weight", weight, dt)
    if native is not False:
        storage = _native_table.canonical(storage, _PK1_STORAGE)
        block = _native_form(name, f"{name}_{storage}", dt, native, (a, b, A, w) if K is None else (K, a, b, A, w))
        if block is not None:
            return block
    products = _weighted_products(a, b, w)

    def entry(i, k):
        terms = []
        for j in range(3):
            for l in range(3):
                terms.append(products[j][l] * component(3*i + j, 3*k + l))
        block = _sum(terms)
        return block if K is None else _at(K, i, k) + block

    return _make_matrix([[entry(i, k) for k in range(3)] for i in range(3)], dt)


@_taichi_scope
def pk1_stiffness_block(grad_a, grad_b, A, weight, storage="flat81", *, native=False):
    """Return K[i,k] = weight sum_jl grad_a[j] (dP_ij/dF_kl) grad_b[l].

    Use this form for a single pair. For loops over node pairs, compute
    pk1_stiffness_column once per point and b and reuse it across a.
    The gradients are reference 3-vectors. Static storage selects the
    81-vector flat81 A[27*i + 9*j + 3*k + l] or the 9x9 t4 (T4/T4_9)
    A[3*i + j, 3*k + l]. Both entries are dP_ij/dF_kl, unscaled.
    No symmetry is assumed. The full tangent includes initial stress.
    Returns only the 3x3 block. The 93 multiplications comprise three
    weight products, nine shared gradient products and 81 tangent products.
    ``native`` is as in :func:`stiffness_block`.
    """
    return _pk1_block("pk1_stiffness_block", None, grad_a, grad_b, A, weight, storage, native)


@_taichi_scope
def pk1_stiffness_block_accumulate(K, grad_a, grad_b, A, weight, storage="flat81", *, native=False):
    """Return 3x3 K plus pk1_stiffness_block for the same reference gradients.

    Static flat81 uses A[27*i + 9*j + 3*k + l] and t4 uses A[3*i + j, 3*k + l]
    for dP_ij/dF_kl. Assign the returned matrix back to K.
    Reassign K in a serial loop only. In a loop that Taichi runs in parallel (the
    outermost loop of a kernel) use ``K += pk1_stiffness_block(...)``, which is atomic.
    ``native`` is as in :func:`stiffness_block`.
    """
    if K is None:
        raise _TaichiTypeError("ti.nw.elements.pk1_stiffness_block_accumulate: K must be a 3x3 matrix")
    return _pk1_block("pk1_stiffness_block_accumulate", K, grad_a, grad_b, A, weight, storage, native)


@_taichi_scope
def pk1_stiffness_column(grad_b, A, weight, storage="flat81", *, native=False):
    """Return 9x3 H with H[3*i+j,k] = weight sum_l (dP_ij/dF_kl) grad_b[l].

    Static flat81 reads A[27*i+9*j+3*k+l] and t4 reads A[3*i+j,3*k+l].
    Compute once per point and b. Weighting the three gradient components
    and contracting the full tangent costs 84 multiplications.
    If the gradients of an element are in a local matrix, read the row where it is
    (``ti.Vector([grad[a, 0], grad[a, 1], grad[a, 2]])``) or in a ``ti.func`` that takes
    the matrix as ``ti.template()``. Passed by value, the whole matrix is copied for
    every node pair, which can cost more than this operation saves.
    ``native`` is as in :func:`stiffness_block`.
    """
    name = "pk1_stiffness_column"
    A, component, dt = _pk1_tangent(name, A, storage)
    b, db = _block_operand(name, "grad_b", grad_b, (3,))
    _common_dtype(name, dt, db)
    w = _scalar(name, "weight", weight, dt)
    if native is not False:
        storage = _native_table.canonical(storage, _PK1_STORAGE)
        H = _native_form(name, f"{name}_{storage}", dt, native, (b, A, w))
        if H is not None:
            return H
    wb = [_local(w * _at(b, l)) for l in range(3)]
    return _make_matrix(
        [[_sum([component(row, 3*k + l) * wb[l] for l in range(3)]) for k in range(3)] for row in range(9)], dt
    )


def _pk1_from_column(name, K, grad_a, H, native):
    a, dt = _block_operand(name, "grad_a", grad_a, (3,))
    H, dh = _block_operand(name, "H", H, (9, 3))
    _common_dtype(name, dt, dh)
    if K is not None:
        K, dk = _block_operand(name, "K", K, (3, 3))
        _common_dtype(name, dt, dk)
    block = _native_form(name, name, dt, native, (a, H) if K is None else (K, a, H))
    if block is not None:
        return block

    def entry(i, k):
        value = _sum([_at(a, j) * _at(H, 3*i + j, k) for j in range(3)])
        return value if K is None else _at(K, i, k) + value

    return _make_matrix([[entry(i, k) for k in range(3)] for i in range(3)], dt)


@_taichi_scope
def pk1_stiffness_block_from_column(grad_a, H, *, native=False):
    """Return K[i,k] = sum_j grad_a[j] H[3*i+j,k] in 27 multiplications.

    ``native`` is as in :func:`stiffness_block`.
    """
    return _pk1_from_column("pk1_stiffness_block_from_column", None, grad_a, H, native)


@_taichi_scope
def pk1_stiffness_block_accumulate_from_column(K, grad_a, H, *, native=False):
    """Return 3x3 K plus the contraction of grad_a with weighted 9x3 H[3*i+j,k].

    Reassign K in a serial loop only. In a loop that Taichi runs in parallel (the
    outermost loop of a kernel) use ``K += pk1_stiffness_block_from_column(...)``, which is atomic.
    ``native`` is as in :func:`stiffness_block`.
    """
    if K is None:
        raise _TaichiTypeError("ti.nw.elements.pk1_stiffness_block_accumulate_from_column: K must be a 3x3 matrix")
    return _pk1_from_column("pk1_stiffness_block_accumulate_from_column", K, grad_a, H, native)


def _material_block(name, K, grad_a, grad_b, C, weight, storage, native):
    if not isinstance(storage, str) or storage not in _MATERIAL_STORAGE:
        raise _TaichiTypeError(f"ti.nw.elements.{name}: storage must be mandel, voigt or voigt_gamma")
    a, b, C, w, dt = _block_inputs(name, grad_a, grad_b, "C", C, 6, weight)
    if K is not None:
        K, dk = _block_operand(name, "K", K, (3, 3))
        _common_dtype(name, dt, dk)
    if native is not False:
        storage = _native_table.canonical(storage, _MATERIAL_STORAGE)
        block = _native_form(name, f"{name}_{storage}", dt, native, (a, b, C, w) if K is None else (K, a, b, C, w))
        if block is not None:
            return block

    # Scale the nine products once per distinct shear factor, shared by all entries.
    products = _weighted_products(a, b, w)
    factors = [products]
    if storage == "mandel":
        factors.append([[_local(x * _c(dt, 2 ** -0.5)) for x in row] for row in products])
    if storage != "voigt_gamma":
        factors.append([[_local(x * _c(dt, 0.5)) for x in row] for row in products])

    def entry(i, k):
        terms = []
        for j, p in enumerate(_PAIR[i]):
            for l, q in enumerate(_PAIR[k]):
                scale = (p >= 3) + (q >= 3) if storage == "mandel" else int(storage == "voigt" and q >= 3)
                terms.append(factors[scale][j][l] * _at(C, p, q))
        value = _sum(terms)
        return value if K is None else _at(K, i, k) + value

    return _make_matrix([[entry(i, k) for k in range(3)] for i in range(3)], dt)


@_taichi_scope
def stiffness_block(grad_a, grad_b, C, weight, storage="mandel", *, native=False):
    """Return one 3x3 small-strain block w sum_jl grad_a[j] C_ijkl grad_b[l].

    Both gradients are 3-vectors. C has minor symmetries and need not have
    major symmetry. Its 6x6 order is xx, yy, zz, xy, xz, yz. Static storage
    is mandel (sqrt(2) per shear index), voigt (double shear columns for
    tensorial strain) or voigt_gamma (unscaled for engineering strain).
    The contraction uses 111, 102 or 93 multiplications respectively,
    including the weight. No strain matrix is formed.

    ``native=False`` is the inline form. ``native=True`` inserts one native
    statement whose body is generated from the inline form for this storage:
    the same arithmetic in the same order, so the same bits without
    ``fast_math``, and agreement to rounding with it and in f32 on CUDA. It raises on a backend
    without native bodies and in a kernel compiled for differentiation.
    ``native="auto"`` takes the form that the route table of ``ti.nw`` names
    for the backend, and the inline form where no native body can be used.
    """
    return _material_block("stiffness_block", None, grad_a, grad_b, C, weight, storage, native)


@_taichi_scope
def stiffness_block_accumulate(K, grad_a, grad_b, C, weight, storage="mandel", *, native=False):
    """Return the caller's 3x3 K plus stiffness_block with the same storage conventions.

    Reassign K in a serial loop only. In a loop that Taichi runs in parallel (the
    outermost loop of a kernel) use ``K += stiffness_block(...)``, which is atomic.
    ``native`` is as in :func:`stiffness_block`.
    """
    if K is None:
        raise _TaichiTypeError("ti.nw.elements.stiffness_block_accumulate: K must be a 3x3 matrix")
    return _material_block("stiffness_block_accumulate", K, grad_a, grad_b, C, weight, storage, native)


def _column_F(name, F, dt):
    if F is None:
        return None
    F, df = _block_operand(name, "F", F, (3, 3))
    _common_dtype(name, dt, df)
    return F


@_taichi_scope
def stiffness_column(grad_b, C, weight, storage="mandel", *, F=None, native=False):
    """Return weighted 6x3 H = weight C_gamma B_L(grad_b, F).

    C uses stiffness_block storage (xx, yy, zz, xy, xz, yz). C_gamma
    maps engineering strains to tensorial stresses. Relative to C_gamma,
    mandel scales by sqrt(2) per shear index, voigt doubles shear columns,
    and voigt_gamma has no scaling. For a reference
    gradient g, B_L = B(g) F^T, with normal row i given by g[i] F[k,i]
    and shear row ij by g[i] F[k,j] + g[j] F[k,i] in column k.
    Omitting F gives small strain. Reuse H for all row nodes at this point.
    Read the gradient rows of a local matrix as :func:`pk1_stiffness_column` says.
    ``native`` is as in :func:`stiffness_block`; each storage, with and
    without F, has a native body of its own.
    """
    name = "stiffness_column"
    if not isinstance(storage, str) or storage not in _MATERIAL_STORAGE:
        raise _TaichiTypeError(f"ti.nw.elements.{name}: storage must be mandel, voigt or voigt_gamma")
    b, dt = _block_operand(name, "grad_b", grad_b, (3,))
    C, dc = _block_operand(name, "C", C, (6, 6))
    _common_dtype(name, dt, dc)
    F = _column_F(name, F, dt)
    w = _scalar(name, "weight", weight, dt)
    if native is not False:
        storage = _native_table.canonical(storage, _MATERIAL_STORAGE)
        op = f"{name}_{storage}" + ("" if F is None else "_with_F")
        H = _native_form(name, op, dt, native, (b, C, w) if F is None else (b, C, w, F))
        if H is not None:
            return H
    normal = [_local(w * _at(b, j)) for j in range(3)]
    shear = normal
    if storage != "voigt_gamma":
        scale = _c(dt, 0.5 if storage == "voigt" else 2 ** -0.5)
        shear = [_local(x * scale) for x in normal]

    def entry(r, k):
        terms = [_at(C, r, p) * (normal[j] if p < 3 else shear[j]) for j, p in enumerate(_PAIR[k])]
        value = _sum(terms)
        if storage == "mandel" and r >= 3:
            value = value * _c(dt, 2 ** -0.5)
        return _local(value)

    rows = [[entry(r, k) for k in range(3)] for r in range(6)]
    if F is not None:
        rows = [[_sum([row[j] * _at(F, k, j) for j in range(3)]) for k in range(3)] for row in rows]
    return _make_matrix(rows, dt)


def _material_from_column(name, K, grad_a, H, F, native):
    a, dt = _block_operand(name, "grad_a", grad_a, (3,))
    H, dh = _block_operand(name, "H", H, (6, 3))
    _common_dtype(name, dt, dh)
    F = _column_F(name, F, dt)
    if K is not None:
        K, dk = _block_operand(name, "K", K, (3, 3))
        _common_dtype(name, dt, dk)
    operands = tuple(x for x in (K, a, H, F) if x is not None)
    block = _native_form(name, name if F is None else f"{name}_with_F", dt, native, operands)
    if block is not None:
        return block
    rows = [[_sum([_at(a, j) * _at(H, p, k) for j, p in enumerate(pair)])
             for k in range(3)] for pair in _PAIR]
    if F is not None:
        base = [[_local(x) for x in row] for row in rows]
        rows = [[_sum([_at(F, i, j) * base[j][k] for j in range(3)]) for k in range(3)] for i in range(3)]
    if K is not None:
        rows = [[_at(K, i, k) + rows[i][k] for k in range(3)] for i in range(3)]
    return _make_matrix(rows, dt)


@_taichi_scope
def stiffness_block_from_column(grad_a, H, *, F=None, native=False):
    """Return B_L(grad_a, F)^T H. Use the same F as stiffness_column.

    This is the material block only. Initial stress contributes separately
    through geometric_stiffness_block. ``native`` is as in :func:`stiffness_block`.
    """
    return _material_from_column("stiffness_block_from_column", None, grad_a, H, F, native)


@_taichi_scope
def stiffness_block_accumulate_from_column(K, grad_a, H, *, F=None, native=False):
    """Return the caller's 3x3 K plus stiffness_block_from_column(grad_a, H, F=F).

    Reassign K in a serial loop only. In a loop that Taichi runs in parallel (the
    outermost loop of a kernel) use ``K += stiffness_block_from_column(...)``, which is atomic.
    ``native`` is as in :func:`stiffness_block`.
    """
    if K is None:
        raise _TaichiTypeError("ti.nw.elements.stiffness_block_accumulate_from_column: K must be a 3x3 matrix")
    return _material_from_column("stiffness_block_accumulate_from_column", K, grad_a, H, F, native)


@_taichi_scope
def geometric_stiffness_block(grad_a, grad_b, sigma, weight, *, native=False):
    """Return weight times (grad_a dot sigma grad_b) times I for a 3x3 initial stress.

    ``native`` is as in :func:`stiffness_block`.
    """
    a, b, stress, w, dt = _block_inputs("geometric_stiffness_block", grad_a, grad_b, "sigma", sigma, 3, weight)
    name = "geometric_stiffness_block"
    block = _native_form(name, name, dt, native, (a, b, stress, w))
    if block is not None:
        return block
    value = _local(w * _sum([_at(a, i) * _sum([_at(stress, i, j) * _at(b, j) for j in range(3)]) for i in range(3)]))
    return _make_matrix([[value if i == j else _c(dt, 0.0) for j in range(3)] for i in range(3)], dt)


def _pullback_geometry(name, dN_dxi, Jinv):
    D, (n, d), dt = _operand(name, "dN_dxi", dN_dxi, (2,))
    A, shape, dt_a = _operand(name, "Jinv", Jinv, (2,))
    _common_dtype(name, dt, dt_a)
    if n < 2 or shape != (d, d):
        raise _TaichiTypeError(f"ti.nw.elements.{name}: expected n x d gradients (n >= 2) and d x d Jinv")
    return D, A, n, d, dt


@_taichi_scope
def element_pullback_grad(V_el, dN_dxi, Jinv, *, native=False):
    """Return ((V_el - V_el[0])^T dN_dxi) Jinv at one point.

    Values already relative to node zero are valid. Subtracting the zero
    first row leaves them unchanged.
    Row zero of dN_dxi is not read. It is implicitly minus the sum of the
    remaining rows, so constant finite data give exactly zero gradient
    with a finite inverse even if the stored column sums differ from zero.

    For n x d reference gradients and a d x d inverse, n scalar values
    give a d-vector and n x m values give an
    m x d gradient. All operands share one float dtype. Check map status
    before use. Nonfinite arithmetic propagates.

    ``native`` is as in :func:`stiffness_block`. The native bodies are for
    3 components in 3 dimensions and 4, 8, 10 or 20 nodes. For other sizes
    ``native=True`` raises and ``"auto"`` is the inline form.
    """
    name = "element_pullback_grad"
    D, A, n, d, dt = _pullback_geometry(name, dN_dxi, Jinv)
    V, vs, dt_v = _operand(name, "V_el", V_el, (1, 2))
    _common_dtype(name, dt, dt_v)
    if vs[0] != n:
        raise _TaichiTypeError(f"ti.nw.elements.{name}: V_el must have {n} rows, got {vs}")
    G = _nodal_form(name, n, (*vs[1:], d), dt, native, (V, D, A))
    if G is not None:
        return G
    rows = _relative_product(V, D, n, d, vs[1] if len(vs) == 2 else None)
    grad = [[_sum([row[k] * _at(A, k, j) for k in range(d)]) for j in range(d)] for row in rows]
    return _make_matrix(grad[0] if len(vs) == 1 else grad, dt)


@_taichi_scope
def element_pullback_force(f_el, P, dN_dxi, Jinv, dV, *, native=False):
    """Return f_el plus dV (P Jinv^T) dN_dxi[a] at each node a.

    All stored rows of dN_dxi contribute, including row zero. Rounded
    tables make force and gradient adjoint only to rounding accuracy.
    Form the pulled-back m x d stress or d-vector flux once per point.
    Shapes, dtype and accumulation follow :func:`element_force_accumulate`,
    also in that a loop which reassigns f_el must be serial.
    The caller checks map status and supplies dV (weight times determinant).

    ``native`` is as in :func:`stiffness_block`. The native bodies are for
    3 components in 3 dimensions and 4, 8, 10 or 20 nodes. For other sizes
    ``native=True`` raises and ``"auto"`` is the inline form.
    """
    name = "element_pullback_force"
    D, A, n, d, dt = _pullback_geometry(name, dN_dxi, Jinv)
    S, ps, dt_p = _operand(name, "P", P, (1, 2))
    _common_dtype(name, dt, dt_p)
    if ps[-1] != d:
        raise _TaichiTypeError(f"ti.nw.elements.{name}: P must have last dimension {d}, got {ps}")
    if native is not False:
        f_el, fs, dt_f = _operand(name, "f_el", f_el, (1, 2))
        _common_dtype(name, dt, dt_f)
        if fs != (n, *ps[:-1]):
            raise _TaichiTypeError(f"ti.nw.elements.{name}: f_el must have shape {(n, *ps[:-1])}, got {fs}")
        dV = _scalar(name, "dV", dV, dt)
        force = _nodal_form(name, n, ps, dt, native, (f_el, S, D, A, dV))
        if force is not None:
            return force
    rows = []
    for i in range(ps[0] if len(ps) == 2 else 1):
        row = [_at(S, i, j) if len(ps) == 2 else _at(S, j) for j in range(d)]
        rows.append([_sum([row[j] * _at(A, k, j) for j in range(d)]) for k in range(d)])
    stress = _make_matrix(rows[0] if len(ps) == 1 else rows, dt)
    return element_force_accumulate(f_el, stress, D, dV)


@_taichi_scope
def element_force_scatter(out, f_el, conn, e):
    """Add the nodal forces of element ``e`` to a global field: ``out[conn[e, a]] += f_el[a]``.

    ``f_el`` is the local result of :func:`element_force_accumulate`:

    * an ``n x m`` matrix and ``out`` a field of ``m``-vectors:
      ``out[conn[e, a]][i] += f_el[a, i]`` for every ``a`` and ``i``;
    * an ``n``-vector and ``out`` a scalar field: ``out[conn[e, a]] += f_el[a]``.

    ``out`` has the dtype of ``f_el``; ``conn`` and ``e`` are as in
    :func:`element_gather`. Each addition is one atomic add, ``n * m`` per
    element (24 for HEX8 with 3 components), so elements that share nodes may
    run in parallel; the order of the additions at a shared node is not fixed,
    so the last bits of ``out`` can differ between runs. ``out`` must not be
    a field that the same loop gathers from: another element would read
    values that already hold additions. The sign is the caller's (pass
    ``-f_el`` to subtract). Returns nothing.
    """
    name = "element_force_scatter"
    F, fs, dt = _operand(name, "f_el", f_el, (1, 2))
    n = fs[0]
    for a in range(n):
        node = _node(name, conn, e, a)
        target = _at(out, node)
        texpr = _Expr(target)
        tshape = _shape_of(texpr)
        want = () if len(fs) == 1 else (fs[1],)
        if tshape != want or texpr.element_type() != dt:
            raise _TaichiTypeError(
                f"ti.nw.elements.{name}: out must hold entries of shape {want} and type {dt} for f_el of shape"
                f" {fs}, got shape {tshape} and type {texpr.element_type()}"
            )
        if len(fs) == 1:
            _ops.atomic_add(target, _at(F, a))
        else:
            for i in range(fs[1]):
                _ops.atomic_add(_at(target, i), _at(F, a, i))


@_taichi_scope
def _require_table(condition, operation):
    if not condition:
        raise _TaichiTypeError(f"ti.nw.elements.{operation}: incompatible shape or dtype")


@_taichi_scope
def _not_finite(value):
    return _nonfinite(value, _key(value.element_type()))


@_taichi_scope
def _table_dtype(table):
    if isinstance(table, _AnyArray):
        return table.get_type().element_type.element_type()
    return table.dtype


def _dynamic_tables(*tables):
    return any(isinstance(t, _AnyArray) for t in tables)


def _indices(first, second, rank):
    return _table_matches(first, 1, _primitive_types.i32) and _table_matches(second, rank, _primitive_types.i32)


def _table_matches(table, rank, dtype, shape=()):
    if len(table.shape) != rank:
        return False
    if isinstance(table, _AnyArray):
        dt = table.get_type().element_type
        return tuple(table.element_shape()) == shape and dt.element_type() == dtype
    if shape:
        return table.dtype == dtype and (getattr(table, "n", None), getattr(table, "m", None)) == shape
    return table.dtype == dtype and not hasattr(table, "n")


__all__ = [
    "ISOPARAMETRIC_RTOL",
    "STATUS_INVERTED",
    "STATUS_NONFINITE",
    "STATUS_OK",
    "STATUS_SINGULAR",
    "corner_dilatational_length",
    "element_cfl_length",
    "face_local_jump",
    "face_mass_apply",
    "face_tangent_action",
    "fbar_dilatation",
    "geometric_stiffness_block",
    "pk1_stiffness_block",
    "pk1_stiffness_block_accumulate",
    "pk1_stiffness_block_accumulate_from_column",
    "pk1_stiffness_block_from_column",
    "pk1_stiffness_column",
    "scalar_diffusion_block",
    "scalar_diffusion_row",
    "scalar_mass_block",
    "scalar_mass_row",
    "stiffness_block",
    "stiffness_block_accumulate",
    "stiffness_block_accumulate_from_column",
    "stiffness_block_from_column",
    "stiffness_column",
    "surface_frame",
    "element_force_accumulate",
    "element_force_scatter",
    "element_gather",
    "element_gather_grad",
    "element_matrix_apply",
    "element_pullback_force",
    "element_pullback_grad",
    "element_pullback_map",
    "isoparametric_map",
]
