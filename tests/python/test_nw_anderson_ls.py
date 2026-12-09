# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Symmetric eigenvalues and least squares of bounded size (taichi.nw._anderson_ls).

The references are numpy.linalg.eigvalsh and numpy.linalg.lstsq in float64, on
the matrix the operations see: the lower triangle of the leading block of the
container, as stored in the dtype under test, mirrored. The rest of every
container (the strict upper triangle and the rows and columns from the active
order on) holds distinct large values or NaNs, so an operation that reads them
gives wrong or non-finite results.

Tolerances follow the error bounds of the two methods. Eigenvalues agree to a
multiple of ``k * eps`` of the largest magnitude. Solutions agree to a
multiple of ``k * eps * cond`` (``cond**2`` for a rank-deficient matrix with a
general right-hand side), with ``cond`` taken over the singular values that
are kept; a full-rank solution also satisfies the system to a multiple of
``k * eps``, whatever the condition number.
"""

import re

import numpy as np
import pytest

import taichi as ti
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField
from taichi.nw import _anderson_ls as als
from taichi.nw import _native
from taichi.nw import linalg as la
from taichi.nw import solvers
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f64, ti.f32]
# Container order of the tests that go through every active order.
N = 9


def _np(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _eps(dtype):
    return float(np.finfo(_np(dtype)).eps)


def _with_eigenvalues(rng, eigenvalues):
    """A symmetric float64 matrix with the given eigenvalues and random eigenvectors."""
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
    q, _ = np.linalg.qr(rng.standard_normal((eigenvalues.size, eigenvalues.size)))
    a = (q * eigenvalues) @ q.T
    return 0.5 * (a + a.T)


def _duplicated(rng, k):
    """An exactly rank-deficient ``k x k`` matrix and its rank ``(k + 1) // 2``.

    Rows and columns of a well-conditioned positive definite matrix are
    repeated, as two equal columns of a least-squares basis repeat them in
    its Gram matrix. The entries are exact in f32, so the matrix has the same
    rank in both dtypes; its nonzero eigenvalues lie within a factor 4.
    """
    r = (k + 1) // 2
    core = _with_eigenvalues(rng, np.linspace(1.0, 2.0, r)).astype(np.float32).astype(np.float64)
    index = np.arange(k) % r
    return core[np.ix_(index, index)], r


def _bordered(rng, k):
    """A symmetric indefinite ``k x k`` matrix ``[[G, 1], [1^T, 0]]`` with ``G`` positive definite."""
    out = np.zeros((k, k))
    out[: k - 1, : k - 1] = _with_eigenvalues(rng, rng.uniform(1.0, 10.0, k - 1))
    out[k - 1, : k - 1] = 1.0
    out[: k - 1, k - 1] = 1.0
    return out


def _container(block, n, np_dtype, fill):
    """An ``n x n`` matrix with the lower triangle of ``block`` in its leading block.

    Every other entry is NaN (``fill == "nan"``) or a distinct value above 1e4.
    """
    k = block.shape[0]
    if fill == "nan":
        out = np.full((n, n), np.nan, dtype=np_dtype)
    else:
        out = (1.0e4 + np.arange(n * n).reshape(n, n)).astype(np_dtype)
    lower = np.tril_indices(k)
    out[lower] = block[lower]
    return out


def _padded(values, n, np_dtype, fill):
    """An ``n``-vector starting with ``values``; the rest is NaN or -3e4."""
    out = np.full(n, np.nan if fill == "nan" else -3.0e4, dtype=np_dtype)
    out[: len(values)] = values
    return out


def _block(container, k):
    """The float64 symmetric matrix the operations see in ``container`` for active order ``k``."""
    lower = np.tril(container[:k, :k].astype(np.float64))
    return lower + np.tril(lower, -1).T


def _eigvals(dtype, mats, ks=None):
    """``sym_eigvals`` of every matrix of ``mats`` (count, n, n); ``ks`` holds the active orders or is None."""
    mats = np.asarray(mats, dtype=_np(dtype))
    count, n = mats.shape[0], mats.shape[1]
    A = ti.Matrix.field(n, n, dtype, shape=count)
    k = ti.field(ti.i32, shape=count)
    w = ti.Vector.field(n, dtype, shape=count)
    st = ti.field(ti.i32, shape=count)
    A.from_numpy(mats)
    use_k = ks is not None
    if use_k:
        k.from_numpy(np.asarray(ks, dtype=np.int32))

    @ti.kernel
    def run():
        for i in A:
            if ti.static(use_k):
                evals, status = als.sym_eigvals(A[i], active_n=k[i])
                w[i] = evals
                st[i] = status
            else:
                evals, status = als.sym_eigvals(A[i])
                w[i] = evals
                st[i] = status

    run()
    return w.to_numpy(), st.to_numpy()


def _lstsq(dtype, mats, rhs, ks=None, rconds=None):
    """``sym_lstsq`` of every system; ``ks`` and ``rconds`` hold the active orders and cutoffs or are None."""
    mats = np.asarray(mats, dtype=_np(dtype))
    count, n = mats.shape[0], mats.shape[1]
    A = ti.Matrix.field(n, n, dtype, shape=count)
    b = ti.Vector.field(n, dtype, shape=count)
    k = ti.field(ti.i32, shape=count)
    rc = ti.field(dtype, shape=count)
    x = ti.Vector.field(n, dtype, shape=count)
    rank = ti.field(ti.i32, shape=count)
    st = ti.field(ti.i32, shape=count)
    A.from_numpy(mats)
    b.from_numpy(np.asarray(rhs, dtype=_np(dtype)))
    if ks is not None:
        k.from_numpy(np.asarray(ks, dtype=np.int32))
    if rconds is not None:
        rc.from_numpy(np.asarray(rconds, dtype=_np(dtype)))
    mode = 2 if rconds is not None else (1 if ks is not None else 0)

    @ti.kernel
    def run():
        for i in A:
            if ti.static(mode == 2):
                sol, r, status = als.sym_lstsq(A[i], b[i], active_n=k[i], rcond=rc[i])
                x[i] = sol
                rank[i] = r
                st[i] = status
            elif ti.static(mode == 1):
                sol, r, status = als.sym_lstsq(A[i], b[i], active_n=k[i])
                x[i] = sol
                rank[i] = r
                st[i] = status
            else:
                sol, r, status = als.sym_lstsq(A[i], b[i])
                x[i] = sol
                rank[i] = r
                st[i] = status

    run()
    return x.to_numpy(), rank.to_numpy(), st.to_numpy()


def _ill_condition(dtype):
    return 1.0e10 if dtype == ti.f64 else 1.0e4


def _eigenvalue_blocks(rng, dtype):
    """``(label, block)`` for every active order from 1 to N."""
    decades = np.log10(_ill_condition(dtype))
    blocks = []
    for k in range(1, N + 1):
        blocks.append(("positive definite", _with_eigenvalues(rng, rng.uniform(1.0, 10.0, k))))
        blocks.append(("indefinite", _with_eigenvalues(rng, np.linspace(-3.0, 5.0, k) + 0.25)))
        blocks.append(("repeated", _with_eigenvalues(rng, np.where(np.arange(k) % 2 == 0, 1.0, 2.0))))
        blocks.append(("ill conditioned", _with_eigenvalues(rng, np.logspace(0.0, -decades, k))))
        blocks.append(("zero", np.zeros((k, k))))
        if k >= 2:
            blocks.append(("rank deficient", _duplicated(rng, k)[0]))
    return blocks


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fill", ["finite", "nan"])
def test_sym_eigvals_matches_eigvalsh_for_every_active_order(dtype, fill):
    rng = np.random.default_rng(912)
    blocks = _eigenvalue_blocks(rng, dtype)
    mats = np.stack([_container(block, N, _np(dtype), fill) for _, block in blocks])
    ks = [block.shape[0] for _, block in blocks]
    got, status = _eigvals(dtype, mats, ks)
    for (label, _), mat, k, w, st in zip(blocks, mats, ks, got, status):
        where = f"{label}, k = {k}"
        reference = np.linalg.eigvalsh(_block(mat, k))
        tolerance = 32 * k * _eps(dtype) * np.abs(reference).max()
        assert st == solvers.STATUS_OK, where
        assert np.all(w[k:] == 0.0), where
        assert np.all(np.diff(w[:k]) >= 0.0), where
        assert np.all(np.abs(w[:k] - reference) <= tolerance), (where, w[:k] - reference, tolerance)


def _solution_tolerance(dtype, k, singular_values, rank, x_reference, b):
    """Bound on the distance between two backward-stable solutions of one system.

    ``cond`` is taken over the singular values that are kept. A full-rank
    solution moves by ``cond`` times the rounding; a rank-deficient one also
    by the part of ``b`` outside the range, which enters with another factor
    ``cond`` and is measured against ``|b| / sigma_max`` (the size of the
    solution of a right-hand side in the range).
    """
    if rank == 0:
        return 0.0
    cond = singular_values[0] / singular_values[rank - 1]
    growth = cond if rank == k else cond * cond
    size = max(np.linalg.norm(x_reference), np.linalg.norm(b) / singular_values[0])
    return 64 * k * _eps(dtype) * growth * size


def _lstsq_cases(rng, dtype):
    """``(label, block, rcond or None for the default, rank)`` for every active order from 1 to N."""
    decades = np.log10(1.0e10 if dtype == ti.f64 else 1.0e3)
    # A cutoff far above rounding and an eigenvalue far below it.
    cutoff, negligible = (1.0e-9, 1.0e-14) if dtype == ti.f64 else (1.0e-4, 1.0e-7)
    cases = []
    for k in range(1, N + 1):
        cases.append(("positive definite", _with_eigenvalues(rng, rng.uniform(1.0, 10.0, k)), None, k))
        cases.append(("ill conditioned", _with_eigenvalues(rng, np.logspace(0.0, -decades, k)), None, k))
        cases.append(("zero", np.zeros((k, k)), None, 0))
        if k >= 2:
            cases.append(("indefinite", _bordered(rng, k), None, k))
            block, r = _duplicated(rng, k)
            cases.append(("rank deficient", block, cutoff, r))
            eigenvalues = rng.uniform(1.0, 2.0, k)
            eigenvalues[0] = negligible * eigenvalues.max()
            cases.append(("nearly rank deficient", _with_eigenvalues(rng, eigenvalues), cutoff, k - 1))
    return cases


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fill", ["finite", "nan"])
def test_sym_lstsq_matches_numpy_lstsq_for_every_active_order(dtype, fill):
    rng = np.random.default_rng(913)
    np_dtype, eps = _np(dtype), _eps(dtype)
    cases = _lstsq_cases(rng, dtype)
    ks = [block.shape[0] for _, block, _, _ in cases]
    mats = np.stack([_container(block, N, np_dtype, fill) for _, block, _, _ in cases])
    rhs = np.stack([_padded(rng.standard_normal(k), N, np_dtype, fill) for k in ks])
    # The default cutoff is eps * k, the default of numpy.linalg.lstsq for a
    # matrix of this dtype and order.
    rconds = np.array([eps * k if rcond is None else rcond for (_, _, rcond, _), k in zip(cases, ks)], dtype=np_dtype)
    x, rank, status = _lstsq(dtype, mats, rhs, ks, rconds)
    for i, ((label, _, _, expected_rank), k) in enumerate(zip(cases, ks)):
        where = f"{label}, k = {k}"
        block = _block(mats[i], k)
        b = rhs[i, :k].astype(np.float64)
        x_reference, _, rank_reference, singular_values = np.linalg.lstsq(block, b, rcond=float(rconds[i]))
        assert rank_reference == expected_rank, where
        assert status[i] == solvers.STATUS_OK, where
        assert rank[i] == expected_rank, where
        assert np.all(x[i, k:] == 0.0), where
        solution = x[i, :k].astype(np.float64)
        tolerance = _solution_tolerance(dtype, k, singular_values, expected_rank, x_reference, b)
        error = np.linalg.norm(solution - x_reference)
        assert error <= tolerance, (where, error, tolerance)
        if expected_rank == k:
            residual = np.linalg.norm(block @ solution - b)
            bound = 64 * k * eps * (np.linalg.norm(block, 2) * np.linalg.norm(solution) + np.linalg.norm(b))
            assert residual <= bound, (where, residual, bound)

    # Without rcond the operation forms eps * k itself, from the run-time
    # order, and gives the same bits.
    default = [i for i, (_, _, rcond, _) in enumerate(cases) if rcond is None]
    x_default, rank_default, status_default = _lstsq(dtype, mats[default], rhs[default], [ks[i] for i in default])
    assert np.array_equal(x_default, x[default])
    assert np.array_equal(rank_default, rank[default])
    assert np.array_equal(status_default, status[default])


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_default_active_order_is_the_container_order(dtype, n):
    rng = np.random.default_rng(914 + n)
    np_dtype, eps = _np(dtype), _eps(dtype)
    blocks = [_with_eigenvalues(rng, rng.uniform(1.0, 10.0, n)), _with_eigenvalues(rng, np.linspace(-2.0, 3.0, n) + 0.4)]
    mats = np.stack([_container(block, n, np_dtype, "finite") for block in blocks])
    rhs = rng.standard_normal((len(blocks), n)).astype(np_dtype)
    w, status = _eigvals(dtype, mats)
    x, rank, status_solve = _lstsq(dtype, mats, rhs)
    for i in range(len(blocks)):
        block = _block(mats[i], n)
        reference = np.linalg.eigvalsh(block)
        assert status[i] == solvers.STATUS_OK and status_solve[i] == solvers.STATUS_OK
        assert np.all(np.abs(w[i] - reference) <= 32 * n * eps * np.abs(reference).max())
        b = rhs[i].astype(np.float64)
        x_reference, _, _, singular_values = np.linalg.lstsq(block, b, rcond=eps * n)
        assert rank[i] == n
        tolerance = _solution_tolerance(dtype, n, singular_values, n, x_reference, b)
        assert np.linalg.norm(x[i] - x_reference) <= tolerance


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sign", [-1, 1])
def test_entries_whose_squares_underflow_or_overflow(dtype, sign):
    """A matrix times a power of two has the eigenvalues times that power and
    the solution divided by it; a method that squares unscaled entries
    returns zeros or infinities here."""
    rng = np.random.default_rng(915)
    np_dtype, eps = _np(dtype), _eps(dtype)
    n, k = 8, 6
    factor = 2.0 ** (sign * (600 if dtype == ti.f64 else 100))
    unit = _container(_with_eigenvalues(rng, rng.uniform(1.0, 10.0, k)), n, np_dtype, "finite")
    mats = (unit * np_dtype(factor))[None]
    rhs = _padded(rng.standard_normal(k), n, np_dtype, "finite")[None]
    w, status = _eigvals(dtype, mats, [k])
    x, rank, status_solve = _lstsq(dtype, mats, rhs, [k])
    block = _block(unit, k)
    reference = np.linalg.eigvalsh(block)
    assert status[0] == solvers.STATUS_OK and status_solve[0] == solvers.STATUS_OK
    assert np.all(np.abs(w[0, :k].astype(np.float64) / factor - reference) <= 32 * k * eps * reference.max())
    b = rhs[0, :k].astype(np.float64)
    x_reference, _, _, singular_values = np.linalg.lstsq(block, b, rcond=eps * k)
    assert rank[0] == k
    tolerance = _solution_tolerance(dtype, k, singular_values, k, x_reference, b)
    assert np.linalg.norm(x[0, :k].astype(np.float64) * factor - x_reference) <= tolerance


ZERO_WINDOW, RANK_DEFICIENT, SOLVED, FAILED = 1, 2, 3, 4


def _window_reference(gram, rhs, gram_scale, floor, rank_tol, regularizer):
    """The host solve of an Anderson window in float64: state, rank and coefficients.

    The Gram matrix is symmetrized; a scale at or below the floor is a zero
    window; the rank counts the eigenvalues of the scaled, unregularized
    matrix above ``rank_tol`` times the largest; a full-rank window is solved
    with the regularized matrix by ``numpy.linalg.lstsq(..., rcond=None)``.
    """
    m = gram.shape[0]
    gram = 0.5 * (gram + gram.T)
    if gram_scale <= floor:
        return ZERO_WINDOW, 0, None
    eigenvalues = np.linalg.eigvalsh(gram / gram_scale)
    rank = int(np.sum(eigenvalues > rank_tol * eigenvalues.max()))
    if rank < m:
        return RANK_DEFICIENT, rank, None
    gamma = np.linalg.lstsq(gram + regularizer * np.eye(m), rhs, rcond=None)[0]
    return SOLVED, rank, gamma


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_anderson_window_solve_in_one_kernel_matches_the_host_solve(dtype):
    """The window solve of Anderson mixing written with the two operations:
    symmetrize, test the scale, take the rank from the eigenvalues of the
    scaled unregularized Gram matrix, solve the regularized system. The Gram
    matrices are not symmetric, so the symmetrization takes part."""
    rng = np.random.default_rng(916)
    np_dtype, eps = _np(dtype), _eps(dtype)
    n = 8
    rank_tol = 1.0e-12 if dtype == ti.f64 else 1.0e-5

    windows = []  # (gram m x m, rhs m, residual energy)
    for m in range(1, n + 1):
        basis = rng.standard_normal((40, m))
        gram = basis.T @ basis + 1.0e-3 * np.triu(rng.standard_normal((m, m)), 1)
        windows.append((gram, basis.T @ rng.standard_normal(40), 1.0))
    # Two equal basis columns: an exactly singular Gram matrix.
    basis = rng.standard_normal((40, 4))
    index = np.array([0, 1, 2, 1, 3])
    gram = (basis.T @ basis).astype(np.float32).astype(np.float64)[np.ix_(index, index)]
    windows.append((gram, rng.standard_normal(5), 1.0))
    # A window far below the residual energy, and an all-zero window.
    basis = rng.standard_normal((40, 3))
    windows.append(((1.0e-40 if dtype == ti.f64 else 1.0e-20) * (basis.T @ basis), rng.standard_normal(3), 1.0))
    windows.append((np.zeros((4, 4)), rng.standard_normal(4), 1.0))

    count = len(windows)
    mats = np.empty((count, n, n), dtype=np_dtype)
    rhs = np.empty((count, n), dtype=np_dtype)
    depths = np.empty(count, dtype=np.int32)
    scales = np.empty(count, dtype=np_dtype)
    floors = np.empty(count, dtype=np_dtype)
    regularizers = np.empty(count, dtype=np_dtype)
    for i, (gram, b, energy) in enumerate(windows):
        m = gram.shape[0]
        mats[i] = 1.0e4 + np.arange(n * n).reshape(n, n)
        mats[i, :m, :m] = gram
        rhs[i] = _padded(b, n, np_dtype, "finite")
        depths[i] = m
        stored = mats[i, :m, :m].astype(np.float64)
        scales[i] = np.max(np.diag(0.5 * (stored + stored.T)))
        floors[i] = (8 * eps) ** 2 * energy
        regularizers[i] = 1.0e-6 * scales[i]

    G = ti.Matrix.field(n, n, dtype, shape=count)
    B = ti.Vector.field(n, dtype, shape=count)
    depth = ti.field(ti.i32, shape=count)
    scale = ti.field(dtype, shape=count)
    floor = ti.field(dtype, shape=count)
    tol = ti.field(dtype, shape=count)
    reg = ti.field(dtype, shape=count)
    gamma = ti.Vector.field(n, dtype, shape=count)
    state = ti.field(ti.i32, shape=count)
    found = ti.field(ti.i32, shape=count)
    G.from_numpy(mats)
    B.from_numpy(rhs)
    depth.from_numpy(depths)
    scale.from_numpy(scales)
    floor.from_numpy(floors)
    tol.from_numpy(np.full(count, rank_tol, dtype=np_dtype))
    reg.from_numpy(regularizers)
    gamma.fill(7.0)
    found.fill(-1)

    @ti.kernel
    def solve():
        for i in G:
            m = depth[i]
            g = ti.cast(0.5, dtype) * (G[i] + G[i].transpose())
            state[i] = ZERO_WINDOW
            if scale[i] > floor[i]:
                evals, status = als.sym_eigvals(g / scale[i], active_n=m)
                # Entries of evals from m on are zero and the active ones are
                # not negative beyond rounding, so the loops over the whole
                # container see the largest eigenvalue and count no inactive
                # entry.
                largest = evals[0]
                for j in ti.static(range(1, n)):
                    largest = ti.max(largest, evals[j])
                above = 0
                for j in ti.static(range(n)):
                    if evals[j] > tol[i] * largest:
                        above += 1
                found[i] = above
                state[i] = RANK_DEFICIENT
                if status != 0:
                    state[i] = FAILED
                elif above == m:
                    for j in ti.static(range(n)):
                        g[j, j] += reg[i]
                    x, rank, status_solve = als.sym_lstsq(g, B[i], active_n=m)
                    gamma[i] = x
                    state[i] = SOLVED
                    if status_solve != 0 or rank != m:
                        state[i] = FAILED

    solve()
    got_gamma, got_state, got_found = gamma.to_numpy(), state.to_numpy(), found.to_numpy()
    expected_states = []
    for i in range(count):
        m = int(depths[i])
        stored = mats[i, :m, :m].astype(np.float64)
        b = rhs[i, :m].astype(np.float64)
        expected_state, expected_rank, expected_gamma = _window_reference(
            stored, b, float(scales[i]), float(floors[i]), rank_tol, float(regularizers[i])
        )
        expected_states.append(expected_state)
        assert got_state[i] == expected_state, i
        if expected_state == ZERO_WINDOW:
            assert got_found[i] == -1, i
        else:
            assert got_found[i] == expected_rank, i
        if expected_state != SOLVED:
            assert np.all(got_gamma[i] == 7.0), i
            continue
        symmetric = 0.5 * (stored + stored.T) + float(regularizers[i]) * np.eye(m)
        singular_values = np.linalg.svd(symmetric, compute_uv=False)
        tolerance = _solution_tolerance(dtype, m, singular_values, m, expected_gamma, b)
        error = np.linalg.norm(got_gamma[i, :m] - expected_gamma)
        assert error <= tolerance, (i, error, tolerance)
        assert np.all(got_gamma[i, m:] == 0.0), i
    # Every outcome of the window solve occurs.
    assert expected_states == [SOLVED] * n + [RANK_DEFICIENT, ZERO_WINDOW, ZERO_WINDOW]


def _check_status_codes(dtype):
    rng = np.random.default_rng(917)
    np_dtype = _np(dtype)
    n, k = 6, 4
    info = np.finfo(np_dtype)
    good = _container(_with_eigenvalues(rng, rng.uniform(1.0, 10.0, k)), n, np_dtype, "finite")
    good_rhs = _padded(rng.standard_normal(k), n, np_dtype, "finite")
    rcond = float(info.eps) * k

    mats, rhs, ks, rconds, expected = [], [], [], [], []

    def add(mat, b, order, cutoff, eig_status, solve_status):
        mats.append(mat)
        rhs.append(b)
        ks.append(order)
        rconds.append(cutoff)
        expected.append((eig_status, solve_status))

    ok, bad_order, nonfinite = solvers.STATUS_OK, solvers.STATUS_ZERO_PIVOT, solvers.STATUS_NONFINITE
    add(good, good_rhs, k, rcond, ok, ok)
    add(good, good_rhs, -1, rcond, bad_order, bad_order)
    add(good, good_rhs, n + 1, rcond, bad_order, bad_order)
    # Order 0 reads nothing.
    add(np.full((n, n), np.nan, np_dtype), np.full(n, np.nan, np_dtype), 0, np.nan, ok, ok)
    for value in (np.nan, np.inf, -np.inf):
        for row, col in ((0, 0), (k - 1, 1), (k - 1, k - 1)):
            mat = good.copy()
            mat[row, col] = value
            add(mat, good_rhs, k, rcond, nonfinite, nonfinite)
        b = good_rhs.copy()
        b[k - 1] = value
        add(good, b, k, rcond, ok, nonfinite)
        add(good, good_rhs, k, value, ok, nonfinite)
        # The first row and the first entry outside the active block.
        mat = good.copy()
        mat[k, 0] = value
        b = good_rhs.copy()
        b[k] = value
        add(mat, b, k, rcond, ok, ok)
    # Results that are not representable: the largest eigenvalue of a block
    # of equal entries is k times the entry; the solution of a tiny diagonal
    # system with a large right-hand side overflows.
    add(np.full((n, n), info.max / 2, np_dtype), good_rhs, k, rcond, nonfinite, ok)
    add(np.eye(n, dtype=np_dtype) * info.tiny, np.full(n, info.max / 2, np_dtype), k, rcond, ok, nonfinite)
    # A representable solution next to an overflow: A = diag(2, 1) and
    # b = (0, max) give x = (0, max), while the eigenvalue of the block scaled
    # by its largest entry is 0.5 and max / 0.5 would overflow.
    representable = len(mats)
    mat = np.zeros((n, n), np_dtype)
    mat[0, 0], mat[1, 1] = 2.0, 1.0
    b = np.zeros(n, np_dtype)
    b[1] = info.max
    add(mat, b, 2, rcond, ok, ok)

    mats, rhs = np.stack(mats), np.stack(rhs)
    w, eig_status = _eigvals(dtype, mats, ks)
    x, rank, solve_status = _lstsq(dtype, mats, rhs, ks, rconds)
    assert np.all(np.isfinite(w)) and np.all(np.isfinite(x))
    for i, (eig_expected, solve_expected) in enumerate(expected):
        assert eig_status[i] == eig_expected, i
        assert solve_status[i] == solve_expected, i
        if eig_expected != ok or ks[i] == 0:
            assert np.all(w[i] == 0.0), i
        if solve_expected != ok or ks[i] == 0:
            assert np.all(x[i] == 0.0) and rank[i] == 0, i
    # The cases with status 0 and a positive order are the unchanged system.
    reference = np.linalg.eigvalsh(_block(good, k))
    for i, (eig_expected, solve_expected) in enumerate(expected):
        if eig_expected == ok and ks[i] == k and np.array_equal(np.tril(mats[i, :k, :k]), np.tril(good[:k, :k])):
            assert np.all(np.abs(w[i, :k] - reference) <= 32 * k * info.eps * reference.max()), i
        if solve_expected == ok and ks[i] == k:
            assert rank[i] > 0, i
    assert x[representable, 0] == 0.0 and x[representable, 1] == info.max, x[representable]
    assert rank[representable] == 2


@test_utils.test(arch=ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_status_codes_and_no_nonfinite_output_with_fast_math(dtype):
    _check_status_codes(dtype)


@test_utils.test(arch=ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_status_codes_and_no_nonfinite_output_without_fast_math(dtype):
    _check_status_codes(dtype)


def _check_policies_give_identical_bits(dtype):
    rng = np.random.default_rng(918)
    np_dtype = _np(dtype)
    blocks = [block for _, block in _eigenvalue_blocks(rng, dtype)]
    ks = [block.shape[0] for block in blocks]
    mats = np.stack([_container(block, N, np_dtype, "finite") for block in blocks])
    rhs = np.stack([_padded(rng.standard_normal(k), N, np_dtype, "finite") for k in ks])
    outputs = {}
    for policy in ("outline", "inline", "default"):
        previous = _native.set_inline_policy(policy)
        try:
            outputs[policy] = _eigvals(dtype, mats, ks) + _lstsq(dtype, mats, rhs, ks)
        finally:
            _native.set_inline_policy(previous)
    for policy in ("inline", "default"):
        for got, reference in zip(outputs[policy], outputs["outline"]):
            assert got.tobytes() == reference.tobytes(), policy


@test_utils.test(arch=ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_inline_policies_give_identical_bits_without_fast_math(dtype):
    _check_policies_give_identical_bits(dtype)


@test_utils.test(arch=ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_inline_policies_give_identical_bits_with_fast_math(dtype):
    _check_policies_give_identical_bits(dtype)


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_field_drivers_match_numpy_without_host_reads(dtype):
    rng = np.random.default_rng(919)
    np_dtype, eps = _np(dtype), _eps(dtype)
    n, k = 8, 5
    mat = _container(_with_eigenvalues(rng, rng.uniform(1.0, 10.0, k)), n, np_dtype, "nan")
    b_values = _padded(rng.standard_normal(k), n, np_dtype, "nan")
    A = ti.field(dtype, shape=(n, n))
    b = ti.field(dtype, shape=n)
    x = ti.field(dtype, shape=n)
    evals = ti.field(dtype, shape=n)
    rank = ti.field(ti.i32, shape=())
    status_eig = ti.field(ti.i32, shape=())
    status_solve = ti.field(ti.i32, shape=())
    active = ti.field(ti.i32, shape=())
    valid = ti.field(ti.i32, shape=())
    A.from_numpy(mat)
    b.from_numpy(b_values)
    active[None] = k
    valid[None] = 1
    x.fill(7.0)
    evals.fill(7.0)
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
        als.sym_eigvals_field(A, evals, status_eig, active_n=active, valid=valid)
        als.sym_lstsq_field(A, b, x, rank, status_solve, active_n=active, valid=valid)
    finally:
        for (cls, name), original in originals.items():
            setattr(cls, name, original)
    assert reads == []

    block = _block(mat, k)
    reference = np.linalg.eigvalsh(block)
    rhs = b_values[:k].astype(np.float64)
    x_reference, _, _, singular_values = np.linalg.lstsq(block, rhs, rcond=eps * k)
    tolerance = _solution_tolerance(dtype, k, singular_values, k, x_reference, rhs)
    assert status_eig[None] == solvers.STATUS_OK and status_solve[None] == solvers.STATUS_OK
    assert rank[None] == k
    assert np.all(np.abs(evals.to_numpy()[:k] - reference) <= 32 * k * eps * reference.max())
    assert np.all(evals.to_numpy()[k:] == 0.0)
    assert np.linalg.norm(x.to_numpy()[:k] - x_reference) <= tolerance
    assert np.all(x.to_numpy()[k:] == 0.0)

    # A flag holding 0 leaves every output as it is.
    valid[None] = 0
    x.fill(3.0)
    evals.fill(3.0)
    rank[None] = -5
    status_eig[None] = -5
    status_solve[None] = -5
    als.sym_eigvals_field(A, evals, status_eig, active_n=active, valid=valid)
    als.sym_lstsq_field(A, b, x, rank, status_solve, active_n=active, valid=valid)
    assert np.all(x.to_numpy() == 3.0) and np.all(evals.to_numpy() == 3.0)
    assert (rank[None], status_eig[None], status_solve[None]) == (-5, -5, -5)

    # A Python order and an explicit cutoff, without a flag.
    als.sym_eigvals_field(A, evals, status_eig, active_n=3)
    als.sym_lstsq_field(A, b, x, rank, status_solve, active_n=3, rcond=1.0e-3)
    block = _block(mat, 3)
    reference = np.linalg.eigvalsh(block)
    x_reference, _, rank_reference, singular_values = np.linalg.lstsq(block, rhs[:3], rcond=1.0e-3)
    assert status_eig[None] == solvers.STATUS_OK and status_solve[None] == solvers.STATUS_OK
    assert rank[None] == rank_reference == 3
    assert np.all(np.abs(evals.to_numpy()[:3] - reference) <= 32 * 3 * eps * reference.max())
    assert np.all(evals.to_numpy()[3:] == 0.0)
    tolerance = _solution_tolerance(dtype, 3, singular_values, 3, x_reference, rhs[:3])
    assert np.linalg.norm(x.to_numpy()[:3] - x_reference) <= tolerance

    # An order outside the container is reported on the device.
    active[None] = n + 1
    valid[None] = 1
    als.sym_lstsq_field(A, b, x, rank, status_solve, active_n=active, valid=valid)
    assert status_solve[None] == solvers.STATUS_ZERO_PIVOT and rank[None] == 0
    assert np.all(x.to_numpy() == 0.0)


@test_utils.test(arch=ARCHS)
def test_field_drivers_reject_shared_storage_bad_layouts_and_destroyed_trees():
    n = 4
    A = ti.field(ti.f64, shape=(n, n))
    b = ti.field(ti.f64, shape=n)
    x = ti.field(ti.f64, shape=n)
    evals = ti.field(ti.f64, shape=n)
    rank = ti.field(ti.i32, shape=())
    status = ti.field(ti.i32, shape=())

    with pytest.raises(la.FieldLayoutError, match="output x is stored in b"):
        als.sym_lstsq_field(A, b, b, rank, status)
    with pytest.raises(la.FieldLayoutError, match="outputs rank and status share storage"):
        als.sym_lstsq_field(A, b, x, status, status)
    with pytest.raises(la.FieldLayoutError, match="output status is stored in active_n"):
        als.sym_eigvals_field(A, evals, status, active_n=status)
    with pytest.raises(la.FieldLayoutError, match="output status is stored in valid"):
        als.sym_eigvals_field(A, evals, status, valid=status)

    with pytest.raises(la.FieldLayoutError, match=r"shape \(N, N\)"):
        als.sym_eigvals_field(ti.field(ti.f64, shape=(4, 3)), evals, status)
    with pytest.raises(la.FieldLayoutError, match=r"shape \(N, N\)"):
        als.sym_eigvals_field(ti.field(ti.f64, shape=(10, 10)), ti.field(ti.f64, shape=10), status)
    with pytest.raises(la.FieldLayoutError, match=r"shape \(4,\)"):
        als.sym_eigvals_field(A, ti.field(ti.f64, shape=5), status)
    with pytest.raises(la.FieldLayoutError, match="dtype of A"):
        als.sym_eigvals_field(A, ti.field(ti.f32, shape=n), status)
    with pytest.raises(la.FieldLayoutError, match="status must be an i32 field"):
        als.sym_eigvals_field(A, evals, ti.field(ti.f64, shape=()))
    with pytest.raises(la.FieldLayoutError, match="status must be a 0-D i32 field"):
        als.sym_eigvals_field(A, evals, ti.field(ti.i32, shape=2))
    with pytest.raises(ti.TaichiTypeError, match="active_n must be an int"):
        als.sym_eigvals_field(A, evals, status, active_n=2.5)
    # A Python number outside [0, N] is rejected before the launch; 2**32 + 1
    # would otherwise be narrowed to the i32 value 1.
    for bad in (-1, n + 1, 2**32 + 1):
        with pytest.raises(ti.TaichiTypeError, match=r"active_n must be in \[0, 4\]"):
            als.sym_eigvals_field(A, evals, status, active_n=bad)
        with pytest.raises(ti.TaichiTypeError, match=r"active_n must be in \[0, 4\]"):
            als.sym_lstsq_field(A, b, x, rank, status, active_n=bad)
    with pytest.raises(ti.TaichiTypeError, match="rcond must be a number"):
        als.sym_lstsq_field(A, b, x, rank, status, rcond="auto")

    # A right-hand side in an SNode tree of its own, destroyed after one solve.
    tree_b = ti.field(ti.f64)
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, n).place(tree_b)
    tree = builder.finalize()
    als.sym_lstsq_field(A, tree_b, x, rank, status)
    ti.sync()
    assert status[None] == solvers.STATUS_OK and rank[None] == 0
    tree.destroy()
    with pytest.raises(la.FieldLayoutError, match="destroyed"):
        als.sym_lstsq_field(A, tree_b, x, rank, status)


@test_utils.test(arch=ARCHS, default_fp=ti.f64)
def test_local_operations_reject_bad_operands():
    too_large = ti.Matrix.field(10, 10, ti.f64, shape=())
    rectangular = ti.Matrix.field(3, 4, ti.f64, shape=())
    integers = ti.Matrix.field(3, 3, ti.i32, shape=())
    A = ti.Matrix.field(3, 3, ti.f64, shape=())
    b = ti.Vector.field(3, ti.f64, shape=())
    b4 = ti.Vector.field(4, ti.f64, shape=())
    b32 = ti.Vector.field(3, ti.f32, shape=())
    order = ti.field(ti.f64, shape=())
    out = ti.field(ti.i32, shape=())

    @ti.kernel
    def order_ten():
        evals, status = als.sym_eigvals(too_large[None])
        out[None] = status

    @ti.kernel
    def not_square():
        evals, status = als.sym_eigvals(rectangular[None])
        out[None] = status

    @ti.kernel
    def integer_matrix():
        evals, status = als.sym_eigvals(integers[None])
        out[None] = status

    @ti.kernel
    def wrong_length():
        sol, rank, status = als.sym_lstsq(A[None], b4[None])
        out[None] = status

    @ti.kernel
    def mixed_types():
        sol, rank, status = als.sym_lstsq(A[None], b32[None])
        out[None] = status

    @ti.kernel
    def float_order():
        evals, status = als.sym_eigvals(A[None], active_n=order[None])
        out[None] = status

    @ti.kernel
    def valid_call():
        sol, rank, status = als.sym_lstsq(A[None], b[None])
        out[None] = status

    with pytest.raises(ti.TaichiTypeError, match="order 1 to 9"):
        order_ten()
    with pytest.raises(ti.TaichiTypeError, match="order 1 to 9"):
        not_square()
    with pytest.raises(ti.TaichiTypeError, match="supports f32 and f64"):
        integer_matrix()
    with pytest.raises(ti.TaichiTypeError, match=r"must be a \(3\) tensor"):
        wrong_length()
    with pytest.raises(ti.TaichiTypeError, match="mix element types"):
        mixed_types()
    with pytest.raises(ti.TaichiTypeError, match="must be an i32 scalar"):
        float_order()
    with pytest.raises(ti.TaichiSyntaxError, match="only inside kernels"):
        als.sym_eigvals(np.eye(3))
    with pytest.raises(ti.TaichiSyntaxError, match="only inside kernels"):
        als.sym_lstsq(np.eye(3), np.ones(3))
    valid_call()
    assert out[None] == solvers.STATUS_OK


@test_utils.test(arch=ARCHS, default_fp=ti.f64)
def test_integer_rcond_and_python_active_order_range():
    A = ti.Matrix.field(3, 3, ti.f64, shape=())
    b = ti.Vector.field(3, ti.f64, shape=())
    x = ti.Vector.field(3, ti.f64, shape=())
    out = ti.field(ti.i32, shape=())
    A.from_numpy(np.diag([2.0, 1.0, 4.0]))
    b.from_numpy(np.array([2.0, 3.0, 8.0]))

    @ti.kernel
    def integer_zero_rcond():
        sol, rank, status = als.sym_lstsq(A[None], b[None], rcond=0)
        x[None] = sol
        out[None] = status * 10 + rank

    @ti.kernel
    def order_too_large():
        evals, status = als.sym_eigvals(A[None], active_n=2**32 + 1)
        out[None] = status

    integer_zero_rcond()
    assert out[None] == 3
    assert np.allclose(x.to_numpy(), [1.0, 3.0, 2.0], rtol=1e-15, atol=0)
    with pytest.raises(ti.TaichiTypeError, match=r"active_n must be in \[0, 3\]"):
        order_too_large()


@test_utils.test(arch=ARCHS, default_fp=ti.f64)
def test_local_operations_have_no_derivative():
    A = ti.Matrix.field(3, 3, ti.f64, shape=(), needs_grad=True)
    out = ti.Vector.field(3, ti.f64, shape=(), needs_grad=True)

    @ti.kernel
    def run():
        evals, status = als.sym_eigvals(A[None])
        out[None] = evals

    run()
    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        run.grad()


@test_utils.test(exclude=[ti.cpu, ti.cuda, ti.amdgpu], default_fp=ti.f64)
def test_local_operations_on_other_backends_raise():
    A = ti.Matrix.field(3, 3, ti.f64, shape=())
    out = ti.Vector.field(3, ti.f64, shape=())

    @ti.kernel
    def run():
        evals, status = als.sym_eigvals(A[None])
        out[None] = evals

    with pytest.raises(ti.TaichiSyntaxError, match="native implementation only"):
        run()


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_singular_system_nonpositive_cutoff(dtype):
    matrix = [[4, 1, 0], [1, 2, 0], [0, 0, 0]]
    x, rank, status = _lstsq(dtype, [matrix, matrix], [[6, 5, 7]] * 2, [3, 3], [0, -1])
    np.testing.assert_array_equal(rank, [2, 2])
    np.testing.assert_array_equal(status, [0, 0])
    np.testing.assert_allclose(x, [[1, 2, 0]] * 2, atol=16 * _eps(dtype))


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_lstsq_has_no_derivative(dtype):
    a = ti.Matrix.field(3, 3, dtype, shape=())
    b = ti.Vector.field(3, dtype, shape=(), needs_grad=True)
    x = ti.Vector.field(3, dtype, shape=(), needs_grad=True)

    @ti.kernel
    def run():
        solution, rank, status = als.sym_lstsq(a[None], b[None])
        x[None] = solution

    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        run.grad()


def _check_field_edge_cases(dtype, views, monkeypatch):
    monkeypatch.setattr(la, "_field_views_enabled", views)
    a = ti.field(dtype, shape=(2, 2))
    b, eig, x = (ti.field(dtype, shape=2) for _ in range(3))
    rank, eig_code, solve_code, order = (ti.field(ti.i32, shape=()) for _ in range(4))
    for case in ("zero order", "matrix", "rhs", "cutoff"):
        matrix = np.array([[3, 1], [1, 3]], _np(dtype))
        rhs = np.array([1, 2], _np(dtype))
        if case == "matrix":
            matrix[1, 0] = np.inf
        if case == "rhs":
            rhs[0] = -np.inf
        a.from_numpy(matrix)
        b.from_numpy(rhs)
        x.fill(17)
        eig.fill(19)
        rank[None] = -4
        solve_code[None] = -4
        eig_code[None] = -4
        order[None] = 0 if case == "zero order" else 2
        als.sym_eigvals_field(a, eig, eig_code, active_n=order)
        als.sym_lstsq_field(a, b, x, rank, solve_code, active_n=order, rcond=float("nan") if case == "cutoff" else 0)
        assert eig_code[None] == (2 if case == "matrix" else 0)
        assert solve_code[None] == (0 if case == "zero order" else 2)
        assert rank[None] == 0
        np.testing.assert_array_equal(x.to_numpy(), [0, 0])
        expected = [2, 4] if case in ("rhs", "cutoff") else [0, 0]
        np.testing.assert_allclose(eig.to_numpy(), expected, atol=16 * _eps(dtype))
    kernels = (als._eigvals_view_kernel, als._lstsq_view_kernel) if views else (als._eigvals_kernel, als._lstsq_kernel)
    for kernel in kernels:
        assert len(kernel._primal.compiled_kernels) == 1


@test_utils.test(arch=ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("views", [False, True])
def test_field_edge_cases_strict(dtype, views, monkeypatch):
    _check_field_edge_cases(dtype, views, monkeypatch)


@test_utils.test(arch=ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("views", [False, True])
def test_field_edge_cases_fast(dtype, views, monkeypatch):
    _check_field_edge_cases(dtype, views, monkeypatch)


@test_utils.test(arch=[ti.cuda], print_kernel_asm=True, offline_cache=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_outlined_symmetric_solver_ptx(dtype, tmp_path, monkeypatch):
    from tests.python.test_nw_tensors import _ptx_definitions

    monkeypatch.chdir(tmp_path)
    a = ti.Matrix.field(3, 3, dtype, shape=())
    b, x, eig = (ti.Vector.field(3, dtype, shape=()) for _ in range(3))

    @ti.kernel
    def nw_symmetric_pair():
        values, eig_code = als.sym_eigvals(a[None])
        solution, rank, solve_code = als.sym_lstsq(a[None], b[None])
        x[None] = solution
        eig[None] = values

    previous = _native.set_inline_policy("outline")
    try:
        nw_symmetric_pair()
    finally:
        _native.set_inline_policy(previous)
    bodies = {}
    for path in tmp_path.glob("taichi_kernel_nvptx_*.ptx"):
        bodies.update(_ptx_definitions(path.read_bytes().rstrip(b"\0").decode()))
    entries = [body for name, body in bodies.items() if "nw_symmetric_pair" in name]
    suffix = "f32" if dtype == ti.f32 else "f64"
    callers = [body for body in entries if all(f"nw_{op}_bounded_{suffix}" in body for op in ("sym_eigvals", "sym_lstsq"))]
    assert len(callers) == 1
    frame = sum(map(int, re.findall(r"\.local\s+(?:\.align\s+\d+\s+)?\.b8\s+[\w.$]+\s*\[(\d+)\]", callers[0])))
    # Two matrix inputs, three vectors, rcond, two active orders, two statuses and rank.
    operand_bytes = (2 * 9 + 3 * 3 + 1) * np.dtype(_np(dtype)).itemsize + 5 * 4
    # Both solvers are outlined. The caller's frame must stay proportional to its
    # operands, allowing codegen one extra copy of each.
    budget = 2 * operand_bytes + 64
    assert frame <= budget, f"caller uses {frame} local bytes, budget {budget}; PTX in {tmp_path}"
