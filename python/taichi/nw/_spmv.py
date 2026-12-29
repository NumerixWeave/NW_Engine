# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Sparse matrix-vector products over existing fields: :class:`CSRMatrix`, :class:`BSR3Matrix` and :func:`matvec`.

Re-exported by :mod:`taichi.nw.linalg`. A matrix is a description of fields
the caller owns (row pointers, column indices and values); nothing is copied
or converted, and no scratch memory is allocated. A product
``y <- beta * y + alpha * (A @ x)`` is one kernel launch: one parallel
iteration per row (CSR) or block row (BSR3), each summing its row serially
and writing only its own entries of ``y``.

The row sums are plain sums in the dtype of the values, in the order of the
stored entries, as ``scipy.sparse`` forms them. A row has only as many terms
as it has stored entries, its result is written once by one iteration and
needs no reduction across threads, and the error of a plain sum of k terms
is bounded by about k units of rounding of the sum of their magnitudes; the
compensated modes of :func:`taichi.nw.linalg.dot_into` are for long sums.

Kernel routes are those of the other ``ti.nw.linalg`` operations. When every
operand has a field view, the vectors and values are passed as flat arrays
of their scalars and the row pointers and column indices as i32 arrays, so
one kernel instance per element type serves every matrix of a format, every
size and both value layouts and both vector layouts of BSR3, for one way of
passing the coefficients and the flag: a Python number and a 0-D field
coefficient, a literal beta of 0 and any other beta, and calls with and
without ``valid`` compile separate instances. Otherwise the fields are passed as
``ti.template()`` arguments. y is the only operand written; it may share
storage with no other operand, which is the condition under which the view
route keeps the order of loads and stores (see ``linalg._views``). The read
operands (x, values, indptr, indices, the coefficients and the flag) may
share storage with each other.
"""

import numpy as _np

from taichi._lib import core as _ti_core
from taichi.lang import impl as _impl
from taichi.lang.field import Field as _Field
from taichi.lang.kernel_impl import _FieldView
from taichi.lang.kernel_impl import func as _func
from taichi.lang.kernel_impl import kernel as _kernel
from taichi.lang.matrix import MatrixField as _MatrixField
from taichi.lang.ops import cast as _cast
from taichi.nw.linalg import FieldLayoutError as _FieldLayoutError
from taichi.nw.linalg import _coefficient, _coefficient_arg, _describe, _enabled, _given, _optional_views
from taichi.nw.linalg import _plain_number, _validity_flag
from taichi.nw.linalg import describe as _describe_float
from taichi.types import primitive_types as _primitive_types
from taichi.types.annotations import template as _template
from taichi.types.ndarray_type import NdarrayType as _NdarrayType

_INDEX_TYPES = (_primitive_types.i32,)
# The kernels form array indices in i32 (9 j + 3 r + k into block values,
# 3 c + k into vectors) and the launcher passes array extents as i32, so
# every extent must stay at or below this.
_INDEX_LIMIT = 2**31 - 1


def _check_extent(count, role):
    """Raise ValueError unless the index extent ``count`` fits in i32."""
    if count > _INDEX_LIMIT:
        raise ValueError(f"{role} = {count} exceeds 2**31 - 1; the kernels index in i32")


@_func
def _entry(v: _template(), c, k: _template(), kind: _template()):
    """Component k of entry c of a vector: ``"flat"`` (3 scalars per entry), ``"vector"`` or ``"scalar"``."""
    if _impl.static(kind == "flat"):
        return v[3 * c + k]
    if _impl.static(kind == "vector"):
        return v[c][k]
    return v[c]


@_func
def _set_entry(v: _template(), c, k: _template(), value, kind: _template()):
    if _impl.static(kind == "flat"):
        v[3 * c + k] = value
    elif _impl.static(kind == "vector"):
        v[c][k] = value
    else:
        v[c] = value


@_func
def _block(values: _template(), j, r: _template(), k: _template(), kind: _template()):
    """Entry (r, k) of block j: ``"flat"`` (9 scalars per block, row-major), ``"matrix"`` or ``"grid"`` (a 3-D field)."""
    if _impl.static(kind == "flat"):
        return values[9 * j + 3 * r + k]
    if _impl.static(kind == "matrix"):
        return values[j][r, k]
    return values[j, r, k]


@_func
def _store(y: _template(), i, k: _template(), acc, ca, cb, beta_zero: _template(), kind: _template()):
    """``y_ik <- cb * y_ik + ca * acc``, or ``ca * acc`` without reading y when beta is the number 0."""
    if _impl.static(beta_zero):
        _set_entry(y, i, k, ca * acc, kind)
    else:
        _set_entry(y, i, k, cb * _entry(y, i, k, kind) + ca * acc, kind)


@_func
def _matvec_row(
    y: _template(),
    x: _template(),
    values: _template(),
    indptr: _template(),
    indices: _template(),
    i,
    ca,
    cb,
    kinds: _template(),
    beta_zero: _template(),
    dtype: _template(),
):
    """Row i (CSR) or block row i (BSR3): a serial sum over its stored entries, then the store.

    ``kinds`` is ``(values kind, vector kind)``: ``("scalar", "scalar")``
    for CSR, otherwise the kinds of :func:`_block` and :func:`_entry`.
    """
    if _impl.static(kinds[0] == "scalar"):
        acc = _cast(0, dtype)
        for j in range(indptr[i], indptr[i + 1]):
            acc += values[j] * x[indices[j]]
        _store(y, i, 0, acc, ca, cb, beta_zero, "scalar")
    else:
        s0 = _cast(0, dtype)
        s1 = _cast(0, dtype)
        s2 = _cast(0, dtype)
        for j in range(indptr[i], indptr[i + 1]):
            c = indices[j]
            x0 = _entry(x, c, 0, kinds[1])
            x1 = _entry(x, c, 1, kinds[1])
            x2 = _entry(x, c, 2, kinds[1])
            s0 += (
                _block(values, j, 0, 0, kinds[0]) * x0
                + _block(values, j, 0, 1, kinds[0]) * x1
                + _block(values, j, 0, 2, kinds[0]) * x2
            )
            s1 += (
                _block(values, j, 1, 0, kinds[0]) * x0
                + _block(values, j, 1, 1, kinds[0]) * x1
                + _block(values, j, 1, 2, kinds[0]) * x2
            )
            s2 += (
                _block(values, j, 2, 0, kinds[0]) * x0
                + _block(values, j, 2, 1, kinds[0]) * x1
                + _block(values, j, 2, 2, kinds[0]) * x2
            )
        _store(y, i, 0, s0, ca, cb, beta_zero, kinds[1])
        _store(y, i, 1, s1, ca, cb, beta_zero, kinds[1])
        _store(y, i, 2, s2, ca, cb, beta_zero, kinds[1])


@_kernel
def _matvec_view_kernel(
    y: _NdarrayType(),
    x: _NdarrayType(),
    values: _NdarrayType(),
    indptr: _NdarrayType(),
    indices: _NdarrayType(),
    a: _NdarrayType(),
    a_value: _primitive_types.f64,
    b: _NdarrayType(),
    b_value: _primitive_types.f64,
    valid: _NdarrayType(),
    n_rows: _primitive_types.i32,
    kinds: _template(),
    given: _template(),
    dtype: _template(),
):
    # given says which of a, b and valid the caller passed (an absent one is
    # not read; another view fills its argument) and whether beta is the
    # number 0.
    ca = _cast(_coefficient(a, a_value, _impl.static(given[0]), 0), dtype)
    cb = _cast(_coefficient(b, b_value, _impl.static(given[1]), 0), dtype)
    go = _enabled(valid, 0, _impl.static(given[2]))
    for i in range(n_rows):
        if go != 0:
            _matvec_row(y, x, values, indptr, indices, i, ca, cb, kinds, _impl.static(given[3]), dtype)


@_kernel
def _matvec_kernel(
    y: _template(),
    x: _template(),
    values: _template(),
    indptr: _template(),
    indices: _template(),
    a: _template(),
    a_value: _primitive_types.f64,
    b: _template(),
    b_value: _primitive_types.f64,
    valid: _template(),
    n_rows: _primitive_types.i32,
    kinds: _template(),
    beta_zero: _template(),
):
    ca = _cast(_coefficient(a, a_value, _impl.static(_given(a)), None), y.dtype)
    cb = _cast(_coefficient(b, b_value, _impl.static(_given(b)), None), y.dtype)
    go = _enabled(valid, None, _impl.static(_given(valid)))
    for i in range(n_rows):
        if go != 0:
            _matvec_row(y, x, values, indptr, indices, i, ca, cb, kinds, beta_zero, y.dtype)


def _flat(view):
    """``view`` as a one-dimensional array of its scalars."""
    count = view.nbytes // _ti_core.data_type_size(view.element_type)
    return _FieldView(view.ptr, view.nbytes, (count,), view.element_type)


def _positive_pair(value, role):
    try:
        pair = tuple(value)
    except TypeError:
        pair = ()
    if len(pair) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in pair):
        raise ValueError(f"{role} must be two positive ints, got {value!r}")
    return pair


def _index_field(field, role, length):
    d = _describe(field, _INDEX_TYPES, f"{role} must be an i32 field")
    if d.kind != "scalar" or len(d.shape) != 1 or d.offset != (0,):
        raise _FieldLayoutError(f"{role} must be a 1-D i32 field with offset 0, got shape {d.shape}+{d.offset}")
    if length is not None and d.shape[0] != length:
        raise _FieldLayoutError(f"{role} must have {length} entries, got {d.shape[0]}")
    return d


def _vector_field(field, role, length, dtype):
    d = _describe_float(field)
    if d.dtype != dtype:
        raise _FieldLayoutError(f"matvec {role} must have the dtype of the values {dtype}, got {d.dtype}")
    if len(d.shape) != 1 or d.offset != (0,) or d.shape[0] != length:
        raise _FieldLayoutError(f"matvec {role} must be a 1-D field of {length} entries with offset 0, got {d.shape}+{d.offset}")
    return d


class _RowGatherMatrix:
    """Fields and checks shared by :class:`CSRMatrix` and :class:`BSR3Matrix`."""

    format = None

    def _bind(self, indptr, indices, values, n_rows, n_cols, check_structure):
        self._closed = False
        self._n_rows, self._n_cols = n_rows, n_cols
        self._nnz = 0
        self._check_extents()
        self._indptr, self._indices = indptr, indices
        dp = _index_field(indptr, "indptr", n_rows + 1)
        di = _index_field(indices, "indices", None)
        self._nnz = di.shape[0]
        self._check_extents()
        dv = self._values_descriptor(values)
        self._check_values_storage(dv, dp, di)
        self._values, self._values_desc = values, dv
        if check_structure:
            self._check_structure()

    def _check_values_storage(self, dv, dp, di):
        for role, d in (("indptr", dp), ("indices", di)):
            if dv.aliases(d):
                raise _FieldLayoutError(f"{self.format} values are stored in {role}")

    def _check_structure(self):
        # One read of the index fields from the device, at construction.
        ptr = self._indptr.to_numpy().astype(_np.int64)
        if ptr[0] != 0:
            raise ValueError(f"{self.format} indptr[0] must be 0, got {ptr[0]}")
        if _np.any(ptr[1:] < ptr[:-1]):
            raise ValueError(f"{self.format} indptr must be non-decreasing")
        if ptr[-1] > self._nnz:
            raise ValueError(f"{self.format} indptr[-1] = {ptr[-1]} exceeds the {self._nnz} stored entries")
        used = self._indices.to_numpy()[: ptr[-1]]
        if used.size and (used.min() < 0 or used.max() >= self._n_cols):
            raise ValueError(f"{self.format} column indices must lie in [0, {self._n_cols})")

    def _check_extents(self):
        for role, count in self._extents():
            _check_extent(count, role)

    def _check_open(self):
        if self._closed:
            raise ValueError(f"the {self.format} matrix is closed")

    def _live(self):
        """Descriptors of the structure and value fields; a destroyed SNode tree raises here."""
        dp = _index_field(self._indptr, "indptr", self._n_rows + 1)
        di = _index_field(self._indices, "indices", self._nnz)
        return dp, di, self._values_descriptor(self._values)

    @property
    def nnz(self):
        return self._nnz

    @property
    def dtype(self):
        return self._values_desc.dtype

    @property
    def indptr(self):
        return self._indptr

    @property
    def indices(self):
        return self._indices

    @property
    def values(self):
        return self._values

    def update_values(self, values=None):
        """Use new numeric values with the same structure.

        With ``values=None`` the values field was changed in place: its tree
        is checked to be alive, and the next product reads the new values
        (every product reads them from the device). With a field, it must
        have the shape, offset, dtype and layout of the current values and
        not be stored in the index fields; it replaces them.
        """
        self._check_open()
        dp, di, current = self._live()
        if values is None:
            return
        dv = self._values_descriptor(values)
        same = ("kind", "shape", "offset", "element_shape", "dtype", "layout")
        if any(getattr(dv, key) != getattr(current, key) for key in same):
            raise _FieldLayoutError(
                f"{self.format} update_values needs the shape, offset, dtype and layout of the current values"
            )
        self._check_values_storage(dv, dp, di)
        self._values, self._values_desc = values, dv

    def close(self):
        """Mark the matrix closed; it owns no storage, so nothing is released."""
        self._closed = True

    def matvec(self, x, y, *, alpha=1.0, beta=0.0, valid=None):
        """``y <- beta * y + alpha * (A @ x)`` on the device, with no host read or wait.

        ``alpha`` and ``beta`` are Python numbers or 0-D float fields read on
        the device; each is formed in f64 and rounded to the dtype of the
        values once. A number and a 0-D field compile different kernel
        instances (a number is a kernel argument and changing it does not
        recompile). When ``beta`` is the number 0, ``y`` is written without
        being read, so NaNs in the old y do not propagate; a 0-D field
        holding 0 multiplies the old y, so a NaN there gives NaN. ``valid``,
        a 0-D integer field holding 0,
        leaves y unwritten. y must share storage with none of x, the values,
        the index fields, alpha and beta.
        """
        alpha, beta = _plain_number(alpha), _plain_number(beta)
        self._check_open()
        self._check_extents()
        dp, di, dv = self._live()
        dx, dy, kinds = self._vectors(x, y, dv)
        for role, d in (("x", dx), ("values", dv), ("indptr", dp), ("indices", di)):
            if dy.aliases(d):
                raise _FieldLayoutError(f"matvec y is stored in {role}")
        a = _coefficient_arg("matvec", "alpha", alpha, 1.0, "y", dy)
        b = _coefficient_arg("matvec", "beta", beta, 1.0, "y", dy)
        beta_zero = not isinstance(beta, _Field) and beta == 0.0
        _validity_flag(valid)
        _launch(self, x, y, a, b, valid, kinds, beta_zero, dv.dtype)


def _launch(op, x, y, a, b, valid, kinds, beta_zero, dtype):
    (a_field, a_value), (b_field, b_value) = a, b
    views = _optional_views(
        (y, ()), (x, ()), (op._values, ()), (op._indptr, ()), (op._indices, ()), (a_field, ()), (b_field, ()), (valid, ())
    )
    if views is None:
        _matvec_kernel(
            y, x, op._values, op._indptr, op._indices, a_field, a_value, b_field, b_value, valid, op._n_rows, kinds, beta_zero
        )
        return
    # The vectors and values as arrays of scalars, whatever their element
    # shape; absent coefficients and flag are not read, the view of y fills them.
    view_y, view_x, view_values = (_flat(view) for view in views[:3])
    view_a, view_b, view_valid = (view_y if view is None else view for view in views[5:])
    given = (a_field is not None, b_field is not None, valid is not None, beta_zero)
    view_kinds = ("scalar", "scalar") if op.format == "csr" else ("flat", "flat")
    _matvec_view_kernel(
        view_y,
        view_x,
        view_values,
        views[3],
        views[4],
        view_a,
        a_value,
        view_b,
        b_value,
        view_valid,
        op._n_rows,
        view_kinds,
        given,
        dtype,
    )


class CSRMatrix(_RowGatherMatrix):
    """A compressed-sparse-row matrix over existing fields.

    ``indptr`` (``n_rows + 1`` entries) and ``indices`` (``nnz`` entries) are
    1-D i32 fields and ``values`` a 1-D f32 or f64 field of ``nnz`` entries,
    all with offset 0; ``shape`` is ``(n_rows, n_cols)``. Row i holds the
    entries ``indptr[i] <= j < indptr[i + 1]`` at columns ``indices[j]``;
    rows may be empty and columns within a row need not be sorted (repeated
    columns add up).

    The structure is fixed at construction. With ``check_structure=True``
    (the default) the index fields are read once, here, and must satisfy
    ``indptr[0] == 0``, non-decreasing ``indptr``, ``indptr[n_rows] <= nnz``
    and ``0 <= indices[j] < n_cols`` for the entries in use; this is the
    only host read the matrix makes. With ``False`` nothing is read and
    those four properties are trusted. Either way the index fields must not
    be modified afterwards: products read them from the device without
    checking them again, and a product after such a modification (or with a
    trusted structure that is wrong) can read and write outside the fields.
    Shapes, dtypes, offsets, layouts and storage are checked on the host at
    construction and before every product, without device reads. Index
    fields of another integer type are rejected: the kernels take i32 arrays
    and form indices in i32, so ``n_rows + 1``, ``n_cols`` and ``nnz`` must
    be at most 2**31 - 1 (ValueError otherwise).
    """

    format = "csr"

    def __init__(self, indptr, indices, values, shape, *, check_structure=True):
        n_rows, n_cols = _positive_pair(shape, "CSRMatrix shape")
        self._bind(indptr, indices, values, n_rows, n_cols, check_structure)

    def _values_descriptor(self, values):
        dv = _describe_float(values)
        if dv.kind != "scalar" or dv.shape != (self._nnz,) or dv.offset != (0,):
            raise _FieldLayoutError(
                f"csr values must be a 1-D scalar field of {self._nnz} entries with offset 0, got {dv.shape}+{dv.offset}"
            )
        return dv

    @property
    def shape(self):
        return (self._n_rows, self._n_cols)

    def _extents(self):
        return (("n_rows + 1", self._n_rows + 1), ("n_cols", self._n_cols), ("nnz", self._nnz))

    def _vectors(self, x, y, dv):
        dx = _vector_field(x, "x", self._n_cols, dv.dtype)
        dy = _vector_field(y, "y", self._n_rows, dv.dtype)
        for role, d in (("x", dx), ("y", dy)):
            if d.kind != "scalar":
                raise _FieldLayoutError(f"csr matvec {role} must be a scalar field, got a {d.kind} field")
        return dx, dy, ("scalar", "scalar")


class BSR3Matrix(_RowGatherMatrix):
    """A block-sparse-row matrix of 3x3 blocks over existing fields.

    ``block_shape`` is ``(n_block_rows, n_block_cols)``, so the matrix is
    ``3 n_block_rows`` by ``3 n_block_cols``. ``indptr`` (``n_block_rows + 1``
    entries) and ``indices`` (``nnz_blocks`` entries) are 1-D i32 fields with
    offset 0, as in :class:`CSRMatrix` with blocks for entries. ``values``
    holds the blocks, f32 or f64, offset 0, either as
    ``ti.Matrix.field(3, 3, dtype, shape=(nnz_blocks,))`` (AoS or SoA) or as
    ``ti.field(dtype, shape=(nnz_blocks, 3, 3))``, entry ``[j, r, c]`` being
    row r and column c of block j (row-major blocks). The structure checks,
    the one read of the index fields at construction and the rule that they
    must not be modified afterwards are those of :class:`CSRMatrix`, on
    block rows and block columns. The kernels index values and vectors as
    arrays of scalars in i32, so ``9 * nnz_blocks``, ``3 * n_block_rows``
    and ``3 * n_block_cols`` must be at most 2**31 - 1 (ValueError
    otherwise, at construction and at every product): at most 238,609,294
    blocks and 715,827,882 block rows or columns.

    A product takes x and y both as ``ti.Vector.field(3, dtype)`` of
    ``n_block_cols`` and ``n_block_rows`` entries (AoS or SoA) or both as
    scalar fields of ``3 n_block_cols`` and ``3 n_block_rows`` entries.
    """

    format = "bsr3"

    def __init__(self, indptr, indices, values, block_shape, *, check_structure=True):
        n_rows, n_cols = _positive_pair(block_shape, "BSR3Matrix block_shape")
        self._bind(indptr, indices, values, n_rows, n_cols, check_structure)

    def _values_descriptor(self, values):
        dv = _describe_float(values)
        nnz = self._nnz
        if dv.kind == "matrix" and dv.element_shape == (3, 3) and dv.shape == (nnz,) and dv.offset == (0,):
            return dv
        if dv.kind == "scalar" and dv.shape == (nnz, 3, 3) and dv.offset == (0, 0, 0):
            return dv
        raise _FieldLayoutError(
            f"bsr3 values must be a 3x3 matrix field of shape ({nnz},) or a scalar field of shape ({nnz}, 3, 3), "
            f"offset 0; got a {dv.kind} field of shape {dv.shape}+{dv.offset} and element shape {dv.element_shape}"
        )

    @property
    def block_shape(self):
        return (self._n_rows, self._n_cols)

    @property
    def shape(self):
        return (3 * self._n_rows, 3 * self._n_cols)

    @property
    def nnz_blocks(self):
        return self._nnz

    def _extents(self):
        return (
            ("n_block_rows + 1", self._n_rows + 1),
            ("3 * n_block_rows", 3 * self._n_rows),
            ("3 * n_block_cols", 3 * self._n_cols),
            ("9 * nnz_blocks", 9 * self._nnz),
        )

    def _vectors(self, x, y, dv):
        vector = isinstance(x, _MatrixField)
        if vector != isinstance(y, _MatrixField):
            raise _FieldLayoutError("bsr3 matvec takes x and y both as Vector.field(3) or both as scalar fields")
        factor = 1 if vector else 3
        dx = _vector_field(x, "x", factor * self._n_cols, dv.dtype)
        dy = _vector_field(y, "y", factor * self._n_rows, dv.dtype)
        expected = ("vector", (3,)) if vector else ("scalar", ())
        for role, d in (("x", dx), ("y", dy)):
            if (d.kind, d.element_shape) != expected:
                raise _FieldLayoutError(
                    f"bsr3 matvec {role} must be a Vector.field(3) or a scalar field, got element shape {d.element_shape}"
                )
        values_kind = "matrix" if dv.kind == "matrix" else "grid"
        return dx, dy, (values_kind, "vector" if vector else "flat")


def matvec(op, x, y, *, alpha=1.0, beta=0.0, valid=None):
    """``y <- beta * y + alpha * (op @ x)`` for a :class:`CSRMatrix` or :class:`BSR3Matrix` ``op``.

    The same as ``op.matvec(x, y, alpha=alpha, beta=beta, valid=valid)``.
    """
    if not isinstance(op, (CSRMatrix, BSR3Matrix)):
        raise TypeError(f"matvec takes a CSRMatrix or BSR3Matrix, got {type(op).__name__}")
    op.matvec(x, y, alpha=alpha, beta=beta, valid=valid)
