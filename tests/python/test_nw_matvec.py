# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.linalg CSRMatrix, BSR3Matrix and matvec: parity with NumPy on both
kernel routes, the beta = 0 overwrite, numeric updates, the validity flag,
device-only chains, compiled-kernel counts and operand checks."""

import contextlib

import numpy as np
import pytest

import taichi as ti
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField
from taichi.nw import _spmv
from taichi.nw import linalg as la
from tests import test_utils
from tests.python import test_nw_linalg_ops as ops

_ARCHS = [ti.cpu, ti.cuda]
_FLOAT_CASES = [(ti.f32, np.float32), (ti.f64, np.float64)]
_ROUTES = (contextlib.nullcontext, ops._template_route)


def _instances(name):
    return len(getattr(_spmv, name)._primal.compiled_kernels)


def _compressed(mask, reverse_odd_rows=True):
    """indptr and indices of the nonzero pattern ``mask`` (rows by columns).

    Odd rows list their columns in decreasing order: the operators do not
    need sorted columns.
    """
    indptr, indices = [0], []
    for i, row in enumerate(mask):
        cols = list(np.nonzero(row)[0])
        if reverse_odd_rows and i % 2 == 1:
            cols.reverse()
        indices += cols
        indptr.append(len(indices))
    return np.array(indptr, np.int32), np.array(indices, np.int32)


def _int_field(values):
    f = ti.field(ti.i32, shape=values.shape)
    f.from_numpy(values.astype(np.int32))
    return f


def _float_field(values, dtype):
    f = ti.field(dtype, shape=values.shape)
    f.from_numpy(values)
    return f


def _csr_case(rng, n_rows, n_cols, np_dtype, integer=True):
    """A matrix with an empty row (1) and a single-entry row (2) and its CSR arrays."""
    mask = rng.random((n_rows, n_cols)) < 0.4
    mask[1] = False
    mask[2] = False
    mask[2, n_cols - 1] = True
    mask[0, 0] = True
    if integer:
        dense = rng.integers(1, 5, (n_rows, n_cols)) * rng.choice([-1, 1], (n_rows, n_cols))
    else:
        dense = rng.standard_normal((n_rows, n_cols))
    dense = np.where(mask, dense, 0).astype(np_dtype)
    indptr, indices = _compressed(mask)
    values = np.array([dense[i, j] for i in range(n_rows) for j in indices[indptr[i] : indptr[i + 1]]], np_dtype)
    return dense, indptr, indices, values


def _csr(rng, n_rows, n_cols, dtype, np_dtype, integer=True):
    dense, indptr, indices, values = _csr_case(rng, n_rows, n_cols, np_dtype, integer)
    op = la.CSRMatrix(_int_field(indptr), _int_field(indices), _float_field(values, dtype), (n_rows, n_cols))
    return dense, op


def _bsr3_case(rng, n_block_rows, n_block_cols, np_dtype):
    """Blocks with an empty block row (1); integer entries, so every product is exact."""
    mask = rng.random((n_block_rows, n_block_cols)) < 0.5
    mask[1] = False
    mask[0, 0] = True
    indptr, indices = _compressed(mask)
    nnz = len(indices)
    blocks = (rng.integers(-3, 4, (nnz, 3, 3))).astype(np_dtype)
    dense = np.zeros((3 * n_block_rows, 3 * n_block_cols), np_dtype)
    for i in range(n_block_rows):
        for j in range(indptr[i], indptr[i + 1]):
            c = indices[j]
            dense[3 * i : 3 * i + 3, 3 * c : 3 * c + 3] += blocks[j]
    return dense, indptr, indices, blocks


def _block_values(blocks, layout, dtype):
    nnz = blocks.shape[0]
    if layout == "aos":
        f = ti.Matrix.field(3, 3, dtype, shape=nnz)
    elif layout == "soa":
        f = ti.Matrix.field(3, 3, dtype, shape=nnz, layout=ti.Layout.SOA)
    else:
        f = ti.field(dtype, shape=(nnz, 3, 3))
    f.from_numpy(blocks)
    return f


def _vector(values, layout, dtype):
    """A field holding ``values`` (length 3 n): Vector.field(3) in AoS or SoA, or a flat scalar field."""
    n = values.size // 3
    if layout == "flat":
        f = ti.field(dtype, shape=3 * n)
        f.from_numpy(values)
        return f
    soa = ti.Layout.SOA if layout == "soa" else ti.Layout.AOS
    f = ti.Vector.field(3, dtype, shape=n, layout=soa)
    f.from_numpy(values.reshape(n, 3))
    return f


def _read(field):
    return field.to_numpy().reshape(-1)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_csr_matvec_matches_numpy(dtype, np_dtype):
    rng = np.random.default_rng(81)
    alpha_field = ti.field(ti.f64, shape=())
    alpha_field[None] = 0.75
    beta_field = ti.field(dtype, shape=())
    beta_field[None] = -1.25
    valid = ti.field(ti.i32, shape=())
    coefficients = [(1.0, 0.0), (-0.5, 2.0), (alpha_field, beta_field), (alpha_field, 0.0), (2.0, beta_field)]

    def number(c):
        return c[None] if isinstance(c, ti.Field) else c

    for n_rows, n_cols in ((7, 7), (5, 9), (9, 4)):
        dense, op = _csr(rng, n_rows, n_cols, dtype, np_dtype)
        assert op.format == "csr" and op.shape == (n_rows, n_cols) and op.dtype == dtype
        assert op.nnz == int(np.count_nonzero(dense))
        xv = rng.integers(-4, 5, n_cols).astype(np_dtype)
        y0 = rng.integers(-4, 5, n_rows).astype(np_dtype)
        x = _float_field(xv, dtype)
        y = ti.field(dtype, shape=n_rows)
        for alpha, beta in coefficients:
            # Integer data and coefficients with short binary expansions: the
            # result is exact in both dtypes, whatever the order of the additions.
            expected = number(beta) * y0.astype(np.float64) + number(alpha) * (dense.astype(np.float64) @ xv)
            for route in _ROUTES:
                with route():
                    y.from_numpy(y0)
                    valid[None] = 0
                    la.matvec(op, x, y, alpha=alpha, beta=beta, valid=valid)
                    np.testing.assert_array_equal(y.to_numpy(), y0)
                    valid[None] = 1
                    la.matvec(op, x, y, alpha=alpha, beta=beta, valid=valid)
                    np.testing.assert_array_equal(y.to_numpy(), expected.astype(np_dtype))
                    y.from_numpy(y0)
                    op.matvec(x, y, alpha=alpha, beta=beta)
                    np.testing.assert_array_equal(y.to_numpy(), expected.astype(np_dtype))


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_csr_matvec_random_values_within_rounding(dtype, np_dtype):
    rng = np.random.default_rng(82)
    n_rows, n_cols = 40, 33
    dense, op = _csr(rng, n_rows, n_cols, dtype, np_dtype, integer=False)
    xv = rng.standard_normal(n_cols).astype(np_dtype)
    y0 = rng.standard_normal(n_rows).astype(np_dtype)
    x = _float_field(xv, dtype)
    y = ti.field(dtype, shape=n_rows)
    a64, d64, x64, y64 = 0.3, dense.astype(np.float64), xv.astype(np.float64), y0.astype(np.float64)
    alpha, beta = np.float64(np_dtype(a64)), np.float64(np_dtype(-0.7))
    expected = beta * y64 + alpha * (d64 @ x64)
    # Plain row sums of k terms: within about (k + 3) units of rounding of
    # the sum of the magnitudes of the terms.
    k = np.count_nonzero(dense, axis=1)
    magnitude = np.abs(beta * y64) + np.abs(alpha) * (np.abs(d64) @ np.abs(x64))
    bound = (k + 3) * np.finfo(np_dtype).eps * magnitude
    for route in _ROUTES:
        y.from_numpy(y0)
        with route():
            la.matvec(op, x, y, alpha=a64, beta=-0.7)
        assert np.all(np.abs(y.to_numpy() - expected) <= bound)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_csr_matvec_zero_beta_overwrites_nan_output(dtype, np_dtype):
    rng = np.random.default_rng(83)
    dense, op = _csr(rng, 6, 8, dtype, np_dtype)
    xv = rng.integers(-4, 5, 8).astype(np_dtype)
    x = _float_field(xv, dtype)
    y = ti.field(dtype, shape=6)
    for route in _ROUTES:
        y.fill(np.nan)
        with route():
            la.matvec(op, x, y, alpha=1.0, beta=0.0)
        result = y.to_numpy()
        assert np.all(np.isfinite(result))
        np.testing.assert_array_equal(result, dense @ xv)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("values_layout", ["aos", "soa", "grid"])
@pytest.mark.parametrize("vector_layout", ["aos", "soa", "flat"])
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_bsr3_matvec_vector_aos_soa_and_flat_match_numpy(values_layout, vector_layout, dtype, np_dtype):
    rng = np.random.default_rng(84)
    n_block_rows, n_block_cols = 5, 7
    dense, indptr, indices, blocks = _bsr3_case(rng, n_block_rows, n_block_cols, np_dtype)
    values = _block_values(blocks, values_layout, dtype)
    op = la.BSR3Matrix(_int_field(indptr), _int_field(indices), values, (n_block_rows, n_block_cols))
    assert op.format == "bsr3" and op.block_shape == (5, 7) and op.shape == (15, 21)
    assert op.nnz_blocks == len(indices) and op.dtype == dtype
    xv = rng.integers(-4, 5, 3 * n_block_cols).astype(np_dtype)
    y0 = rng.integers(-4, 5, 3 * n_block_rows).astype(np_dtype)
    x = _vector(xv, vector_layout, dtype)
    y = _vector(y0, vector_layout, dtype)
    alpha_field = ti.field(dtype, shape=())
    alpha_field[None] = -0.5
    valid = ti.field(ti.i32, shape=())
    for alpha, beta, a in ((1.0, 0.0, 1.0), (2.0, -1.0, 2.0), (alpha_field, 0.25, -0.5)):
        expected = (beta * y0.astype(np.float64) + a * (dense.astype(np.float64) @ xv)).astype(np_dtype)
        for route in _ROUTES:
            with route():
                y.from_numpy(y0 if vector_layout == "flat" else y0.reshape(-1, 3))
                valid[None] = 0
                la.matvec(op, x, y, alpha=alpha, beta=beta, valid=valid)
                np.testing.assert_array_equal(_read(y), y0)
                valid[None] = 1
                la.matvec(op, x, y, alpha=alpha, beta=beta, valid=valid)
                np.testing.assert_array_equal(_read(y), expected)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_matvec_numeric_update_in_place_and_rebind(dtype, np_dtype):
    rng = np.random.default_rng(85)
    dense, indptr, indices, values = _csr_case(rng, 6, 6, np_dtype)
    values_field = _float_field(values, dtype)
    indptr_field, indices_field = _int_field(indptr), _int_field(indices)
    op = la.CSRMatrix(indptr_field, indices_field, values_field, (6, 6))
    xv = rng.integers(-4, 5, 6).astype(np_dtype)
    x = _float_field(xv, dtype)
    y = ti.field(dtype, shape=6)

    # In place: the next product reads the new values.
    values_field.from_numpy(2 * values)
    op.update_values()
    la.matvec(op, x, y)
    np.testing.assert_array_equal(y.to_numpy(), (2 * dense) @ xv)

    # A new field with the same structure replaces the values.
    values2 = _float_field(-3 * values, dtype)
    op.update_values(values2)
    assert op.values is values2 and op.indptr is indptr_field and op.indices is indices_field
    la.matvec(op, x, y)
    np.testing.assert_array_equal(y.to_numpy(), (-3 * dense) @ xv)

    # BSR3: a 3-D values field replaced by another.
    bdense, bptr, bidx, blocks = _bsr3_case(rng, 3, 3, np_dtype)
    bop = la.BSR3Matrix(_int_field(bptr), _int_field(bidx), _block_values(blocks, "grid", dtype), (3, 3))
    bx = _vector(rng.integers(-4, 5, 9).astype(np_dtype), "flat", dtype)
    by = ti.field(dtype, shape=9)
    bop.update_values(_block_values(2 * blocks, "grid", dtype))
    la.matvec(bop, bx, by)
    np.testing.assert_array_equal(by.to_numpy(), (2 * bdense) @ bx.to_numpy())


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_matvec_valid_guard_and_zero_host_reads():
    """matvec -> dot_into -> axpy -> BSR3 matvec, guarded by a device flag, with no host read."""
    rng = np.random.default_rng(86)
    dense, op = _csr(rng, 12, 12, ti.f64, np.float64)
    bdense, bptr, bidx, blocks = _bsr3_case(rng, 4, 4, np.float64)
    bop = la.BSR3Matrix(_int_field(bptr), _int_field(bidx), _block_values(blocks, "aos", ti.f64), (4, 4))
    xv = rng.integers(-4, 5, 12).astype(np.float64)
    x = _float_field(xv, ti.f64)
    y, z = ti.field(ti.f64, shape=12), ti.field(ti.f64, shape=12)
    bx, by = _vector(xv, "aos", ti.f64), _vector(np.zeros(12), "aos", ti.f64)
    rho = ti.field(ti.f64, shape=())
    alpha = ti.field(ti.f64, shape=())
    alpha[None] = 0.5
    valid = ti.field(ti.i32, shape=())
    valid[None] = 1
    ti.sync()

    reads = []
    originals = {}
    for cls in (ScalarField, MatrixField):
        for name in ("__getitem__", "to_numpy"):
            original = getattr(cls, name)
            originals[(cls, name)] = original

            def counting(self, *args, _original=original, _name=name, **kwargs):
                reads.append(_name)
                return _original(self, *args, **kwargs)

            setattr(cls, name, counting)
    try:
        la.matvec(op, x, y, alpha=alpha, beta=0.0, valid=valid)
        la.dot_into(rho, y, y)
        la.axpy(rho, y, z, valid=valid)
        la.matvec(bop, bx, by, alpha=alpha, beta=1.0, valid=valid)
    finally:
        for (cls, name), original in originals.items():
            setattr(cls, name, original)
    assert reads == []
    yv = 0.5 * (dense @ xv)
    np.testing.assert_array_equal(y.to_numpy(), yv)
    assert rho[None] == float(yv @ yv)
    np.testing.assert_array_equal(z.to_numpy(), rho[None] * yv)
    np.testing.assert_array_equal(by.to_numpy().reshape(-1), 0.5 * (bdense @ xv))


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_matvec_view_route_shares_compiled_kernel_across_matrices(dtype, np_dtype):
    rng = np.random.default_rng(87)
    template_before = _instances("_matvec_kernel")

    # Two CSR matrices of different sizes and numbers of entries: one instance.
    before = _instances("_matvec_view_kernel")
    for n_rows, n_cols in ((10, 10), (23, 17)):
        dense, op = _csr(rng, n_rows, n_cols, dtype, np_dtype)
        x = _float_field(rng.integers(-4, 5, n_cols).astype(np_dtype), dtype)
        y = ti.field(dtype, shape=n_rows)
        y.fill(1.0)
        la.matvec(op, x, y, alpha=2.0, beta=-1.0)
        np.testing.assert_array_equal(y.to_numpy(), -1.0 + 2.0 * (dense @ x.to_numpy()))
    assert _instances("_matvec_view_kernel") == before + 1

    # Two BSR3 matrices of different sizes, one with Matrix.field values and
    # Vector.field vectors, the other with 3-D values and flat vectors: one
    # instance, since both reach the kernel as arrays of scalars.
    before = _instances("_matvec_view_kernel")
    for (n_block_rows, n_block_cols), values_layout, vector_layout in (((4, 4), "aos", "aos"), ((9, 6), "grid", "flat")):
        dense, indptr, indices, blocks = _bsr3_case(rng, n_block_rows, n_block_cols, np_dtype)
        op = la.BSR3Matrix(
            _int_field(indptr), _int_field(indices), _block_values(blocks, values_layout, dtype), (n_block_rows, n_block_cols)
        )
        xv = rng.integers(-4, 5, 3 * n_block_cols).astype(np_dtype)
        x = _vector(xv, vector_layout, dtype)
        y = _vector(np.ones(3 * n_block_rows, np_dtype), vector_layout, dtype)
        la.matvec(op, x, y, alpha=2.0, beta=-1.0)
        np.testing.assert_array_equal(_read(y), -1.0 + 2.0 * (dense @ xv))
    assert _instances("_matvec_view_kernel") == before + 1
    assert _instances("_matvec_kernel") == template_before


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_matvec_rejects_bad_operands_aliasing_closed_and_destroyed_tree():
    sparse = ti.field(ti.f64)
    ti.root.pointer(ti.i, 2).dense(ti.i, 2).place(sparse)
    # The 4 x 4 identity: 4 entries, as many as rows, so y can be the values.
    ptr = _int_field(np.arange(5))
    idx = _int_field(np.arange(4))
    vals = _float_field(np.ones(4), ti.f64)
    x, y = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
    x32 = ti.field(ti.f32, shape=4)
    op = la.CSRMatrix(ptr, idx, vals, (4, 4))

    with pytest.raises(la.FieldLayoutError, match="dense fields only"):
        la.CSRMatrix(ptr, idx, sparse, (4, 4))
    with pytest.raises(la.FieldLayoutError, match="indices must be an i32 field"):
        la.CSRMatrix(ptr, ti.field(ti.i64, shape=4), vals, (4, 4))
    with pytest.raises(la.FieldLayoutError, match="indptr must have 4 entries"):
        la.CSRMatrix(ptr, idx, vals, (3, 4))
    with pytest.raises(la.FieldLayoutError, match="csr values"):
        la.CSRMatrix(ptr, idx, ti.field(ti.f64, shape=5), (4, 4))
    with pytest.raises(la.FieldLayoutError, match="dtype of the values"):
        la.matvec(op, x32, y)
    with pytest.raises(la.FieldLayoutError, match="4 entries"):
        la.matvec(op, x, ti.field(ti.f64, shape=5))
    with pytest.raises(la.FieldLayoutError, match="y is stored in x"):
        la.matvec(op, x, x)
    with pytest.raises(la.FieldLayoutError, match="y is stored in values"):
        la.matvec(op, x, vals)
    for index_field in (ptr, idx):
        with pytest.raises(la.FieldLayoutError):
            la.matvec(op, x, index_field)
    with pytest.raises(la.FieldLayoutError, match="0-D integer field"):
        la.matvec(op, x, y, valid=x)
    with pytest.raises(la.FieldLayoutError, match="same shape|shape, offset, dtype and layout"):
        op.update_values(ti.field(ti.f32, shape=4))
    with pytest.raises(TypeError, match="CSRMatrix or BSR3Matrix"):
        la.matvec("A", x, y)

    for bad in ((0, 4), (4, -1), (4,), (True, 4), (4.0, 4)):
        with pytest.raises(ValueError, match="positive ints"):
            la.CSRMatrix(ptr, idx, vals, bad)
    # Structure checks: one host read, at construction.
    for bad_ptr, bad_idx, message in (
        ([1, 1, 2, 3, 4], [0, 1, 2, 3], "indptr\\[0\\] must be 0"),
        ([0, 2, 1, 3, 4], [0, 1, 2, 3], "non-decreasing"),
        ([0, 1, 2, 3, 5], [0, 1, 2, 3], "exceeds"),
        ([0, 1, 2, 3, 4], [0, 1, 2, 4], "column indices"),
        ([0, 1, 2, 3, 4], [0, -1, 2, 3], "column indices"),
    ):
        with pytest.raises(ValueError, match=message):
            la.CSRMatrix(_int_field(np.array(bad_ptr)), _int_field(np.array(bad_idx)), vals, (4, 4))
    # Without the check the structure is trusted and nothing is read.
    la.CSRMatrix(_int_field(np.array([1, 1, 2, 3, 4])), idx, vals, (4, 4), check_structure=False)

    # Extents past i32, checked before any field: no such field is allocated.
    with pytest.raises(ValueError, match="n_rows \\+ 1 = 2147483648 exceeds 2\\*\\*31 - 1"):
        la.CSRMatrix(ptr, idx, vals, (2**31 - 1, 4))
    with pytest.raises(ValueError, match="3 \\* n_block_rows = 2147483649"):
        la.BSR3Matrix(ptr, idx, vals, (715827883, 1))
    with pytest.raises(ValueError, match="3 \\* n_block_cols = 2147483649"):
        la.BSR3Matrix(ptr, idx, vals, (1, 715827883))
    _spmv._check_extent(9 * 238609294, "9 * nnz_blocks")
    _spmv._check_extent(3 * 715827882, "3 * n_block_rows")
    with pytest.raises(ValueError, match="9 \\* nnz_blocks = 2147483655"):
        _spmv._check_extent(9 * 238609295, "9 * nnz_blocks")
    # A matrix whose stored block count is past the limit (set here in place
    # of a field that large) is rejected at the call too.
    huge = la.BSR3Matrix(_int_field(np.array([0, 1])), _int_field(np.array([0])), ti.Matrix.field(3, 3, ti.f64, shape=1), (1, 1))
    huge._nnz = 238609295
    with pytest.raises(ValueError, match="9 \\* nnz_blocks"):
        la.matvec(huge, ti.field(ti.f64, shape=3), ti.field(ti.f64, shape=3))

    # BSR3: value and vector layouts.
    bptr, bidx = _int_field(np.array([0, 1, 2])), _int_field(np.array([0, 1]))
    blocks = ti.Matrix.field(3, 3, ti.f64, shape=2)
    bop = la.BSR3Matrix(bptr, bidx, blocks, (2, 2))
    with pytest.raises(la.FieldLayoutError, match="bsr3 values"):
        la.BSR3Matrix(bptr, bidx, ti.field(ti.f64, shape=(2, 9)), (2, 2))
    with pytest.raises(la.FieldLayoutError, match="bsr3 values"):
        la.BSR3Matrix(bptr, bidx, ti.Vector.field(9, ti.f64, shape=2), (2, 2))
    with pytest.raises(la.FieldLayoutError, match="both as Vector.field"):
        la.matvec(bop, ti.Vector.field(3, ti.f64, shape=2), ti.field(ti.f64, shape=6))
    with pytest.raises(la.FieldLayoutError, match="Vector.field\\(3\\) or a scalar field"):
        la.matvec(bop, ti.Vector.field(2, ti.f64, shape=2), ti.Vector.field(2, ti.f64, shape=2))
    with pytest.raises(la.FieldLayoutError, match="layout"):
        bop.update_values(ti.field(ti.f64, shape=(2, 3, 3)))
    bv = ti.Vector.field(3, ti.f64, shape=2)
    with pytest.raises(la.FieldLayoutError, match="y is stored in x"):
        la.matvec(bop, bv, bv)
    with pytest.raises(ValueError, match="positive ints"):
        la.BSR3Matrix(bptr, bidx, blocks, (0, 2))

    # Closed operators.
    op.close()
    with pytest.raises(ValueError, match="closed"):
        la.matvec(op, x, y)
    with pytest.raises(ValueError, match="closed"):
        op.update_values()

    # A values field of a destroyed SNode tree.
    tree_values = ti.field(ti.f64)
    fb = ti.FieldsBuilder()
    fb.dense(ti.i, 4).place(tree_values)
    tree = fb.finalize()
    tree_values.from_numpy(np.ones(4))
    top = la.CSRMatrix(ptr, idx, tree_values, (4, 4))
    la.matvec(top, x, y)
    ti.sync()
    tree.destroy()
    with pytest.raises(la.FieldLayoutError, match="destroyed"):
        la.matvec(top, x, y)
    with pytest.raises(la.FieldLayoutError, match="destroyed"):
        top.update_values()


@test_utils.test(arch=_ARCHS, default_fp=ti.f64)
def test_components_with_different_offsets_are_rejected():
    # Components placed separately, the second with offset 1: every operation
    # would index it with the offset of the first.
    v, w = ti.Vector.field(3, ti.f64), ti.Vector.field(3, ti.f64)
    for k, start in enumerate((0, 1, 0)):
        ti.root.dense(ti.i, 2).place(v.get_scalar_field(k), offset=(start,))
        ti.root.dense(ti.i, 2).place(w.get_scalar_field(k))
    ptr, idx = _int_field(np.array([0, 1, 2])), _int_field(np.array([0, 1]))
    op = la.BSR3Matrix(ptr, idx, ti.Matrix.field(3, 3, ti.f64, shape=2), (2, 2))
    with pytest.raises(la.FieldLayoutError, match="different shapes or offsets"):
        la.describe(v)
    with pytest.raises(la.FieldLayoutError, match="different shapes or offsets"):
        la.matvec(op, v, w)
    with pytest.raises(la.FieldLayoutError, match="different shapes or offsets"):
        la.axpy(1.0, w, v)
    la.describe(w)


@test_utils.test(arch=_ARCHS)
@pytest.mark.parametrize("dtype, np_dtype", _FLOAT_CASES)
def test_duplicate_columns_nan_beta_and_coefficient_rounding(dtype, np_dtype):
    # Repeated columns add up: [2, 3] at column 0 with x = [4] gives 20.
    op = la.CSRMatrix(_int_field(np.array([0, 2])), _int_field(np.array([0, 0])), _float_field(np.array([2.0, 3.0], np_dtype), dtype), (1, 1))
    x = _float_field(np.array([4.0], np_dtype), dtype)
    y = ti.field(dtype, shape=1)
    zero = ti.field(dtype, shape=())
    # alpha = 1 + 2**-24 rounds to 1 in f32 (a tie, to even) before it
    # multiplies; a product formed in f64 first would round 3 (1 + 2**-24)
    # up to 3 + 2**-22.
    identity = la.CSRMatrix(_int_field(np.array([0, 1])), _int_field(np.array([0])), _float_field(np.array([1.0], np_dtype), dtype), (1, 1))
    three = _float_field(np.array([3.0], np_dtype), dtype)
    alpha = 1.0 + 2.0**-24
    expected_identity = np.float64(np_dtype(alpha)) * 3.0
    for route in _ROUTES:
        with route():
            la.matvec(op, x, y)
            assert y[0] == 20.0
            # Old y NaN: a 0-D field holding 0 multiplies it, the number 0 does not read it.
            y.fill(np.nan)
            la.matvec(op, x, y, beta=zero)
            assert np.isnan(y[0])
            y.fill(np.nan)
            la.matvec(op, x, y, beta=0.0)
            assert y[0] == 20.0
            la.matvec(identity, three, y, alpha=alpha)
            assert y[0] == expected_identity
            if dtype == ti.f32:
                assert y[0] == 3.0
