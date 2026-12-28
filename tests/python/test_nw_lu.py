# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Equilibrated 9x9 LU factorization and solve (lu_factor, lu_solve).

The reference below transcribes the algorithm of the native body in NumPy,
operation for operation, in the element type under test. Each update
``x - f * y`` of the elimination and the solve is one multiply-add in the
body, which the code generator fuses into one rounding on some targets (a CPU
with FMA, CUDA with fast_math) and rounds twice on others. The transcription
therefore runs in two forms, with the multiply-adds fused (computed exactly
and rounded once) and with the product and the difference rounded
separately, and every output of the operation (scales, permutation, status,
factor, smallest scaled pivot, solution) must equal one of the two bit for
bit, the same form for every matrix of a call. That is the operation's
contract. A bound on the difference would have to grow with the condition
number: on an ill-conditioned matrix a last-bit difference in an early update
is divided by later, small pivots.

Separately, the solution is checked against ``numpy.linalg.solve`` with a
forward-error bound proportional to the condition number of the equilibrated
matrix, and by its residual, whose bound holds whatever the conditioning.
"""

import math
import os
import pathlib
import re
import subprocess
import sys
import textwrap
from fractions import Fraction

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _lu
from taichi.nw import solvers as nws
from tests import test_utils

NATIVE_ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f64, ti.f32]
N = 9


def _np(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _tol(dtype):
    return _lu.DEFAULT_PIVOT_TOL["f64" if dtype == ti.f64 else "f32"]


def _round_to(q, dt):
    """The exact rational ``q`` rounded to the nearest value of ``dt``, ties to even (normal range)."""
    if q == 0:
        return dt(0)
    bits = 24 if dt == np.float32 else 53
    magnitude = abs(q)
    e = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < Fraction(2) ** e:
        e -= 1
    # 2**e <= magnitude < 2**(e + 1); round() of a Fraction rounds ties to even.
    m = round(magnitude * Fraction(2) ** (bits - 1 - e))
    value = math.ldexp(float(m), e - bits + 1)
    return dt(-value if q < 0 else value)


def _sub_mul(x, f, y, fused):
    """``x - f * y`` in x's dtype: one rounding when ``fused``, else the product and the difference each rounded."""
    dt = type(x)
    if not fused:
        return x - f * y
    return _round_to(Fraction(float(x)) - Fraction(float(f)) * Fraction(float(y)), dt)


def ref_factor(J, tol, fused=False, equilibrate=True):
    """NumPy transcription of the native factorization, in J's dtype."""
    n = len(J)
    dt = J.dtype.type
    zero, one = dt(0), dt(1)
    tol = dt(tol)
    if equilibrate:
        rs = np.zeros(n, J.dtype)
        cs = np.zeros(n, J.dtype)
        for r in range(n):
            m = zero
            for c in range(n):
                v = abs(J[r, c])
                if v > m:
                    m = v
            rs[r] = m
        for c in range(n):
            m = zero
            for r in range(n):
                if rs[r] > zero:
                    v = abs(J[r, c]) / rs[r]
                    if v > m:
                        m = v
            cs[c] = m
        for k in range(n):
            if rs[k] <= zero:
                rs[k] = one
            if cs[k] <= zero:
                cs[k] = one
        work = np.empty((n, n), J.dtype)
        eq = np.zeros(n, J.dtype)
        for r in range(n):
            m = zero
            for c in range(n):
                w = J[r, c] / (rs[r] * cs[c])
                work[r, c] = w
                if abs(w) > m:
                    m = abs(w)
            eq[r] = m
    else:
        rs = np.ones(n, J.dtype)
        cs = np.ones(n, J.dtype)
        eq = np.ones(n, J.dtype)
        work = J.copy()
    perm = np.arange(n, dtype=np.int32)
    success = True
    min_pivot = one
    for k in range(n):
        if not success:
            break
        best, best_ratio = k, zero
        for p in range(k, n):
            ratio = zero if eq[p] <= zero else abs(work[p, k]) / eq[p]
            if ratio > best_ratio:
                best, best_ratio = p, ratio
        if best != k:
            work[[k, best]] = work[[best, k]]
            eq[[k, best]] = eq[[best, k]]
            perm[[k, best]] = perm[[best, k]]
        pivot = work[k, k]
        sp = zero if eq[k] <= zero else abs(pivot) / eq[k]
        if sp < min_pivot or (not equilibrate and k == 0):
            min_pivot = sp
        if not (sp > tol):
            success = False
        else:
            for r in range(k + 1, n):
                f = work[r, k] / pivot
                work[r, k] = f
                for e in range(k + 1, n):
                    work[r, e] = _sub_mul(work[r, e], f, work[k, e], fused)
    status = nws.STATUS_OK if success else nws.STATUS_ZERO_PIVOT
    return work, perm, rs, cs, status, min_pivot


def ref_solve(work, perm, rs, cs, b, fused=False):
    n = len(work)
    dt = work.dtype.type
    y = np.zeros(n, work.dtype)
    for i in range(n):
        p = perm[i]
        acc = dt(b[p]) / rs[p]
        for j in range(i):
            acc = _sub_mul(acc, work[i, j], y[j], fused)
        y[i] = acc
    z = np.zeros(n, work.dtype)
    for i in range(n - 1, -1, -1):
        acc = y[i]
        for j in range(i + 1, n):
            acc = _sub_mul(acc, work[i, j], z[j], fused)
        z[i] = acc / work[i, i]
    return z / cs


class _Runner:
    """Factors A[i] and solves with b[i] for every i, one kernel."""

    def __init__(self, dtype, count, pivot_tol=None):
        self.dtype = dtype
        self.count = count
        self.A = ti.Matrix.field(N, N, dtype, shape=count)
        self.b = ti.Vector.field(N, dtype, shape=count)
        self.tol = ti.field(dtype, shape=())
        self.tol[None] = _tol(dtype) if pivot_tol is None else pivot_tol
        self.fields = nws.LUFactorFields(N, dtype, count)
        self.x = ti.Vector.field(N, dtype, shape=count)
        fields, A, b, tol, x = self.fields, self.A, self.b, self.tol, self.x

        @ti.kernel
        def run():
            for i in range(count):
                fac = _lu.lu_factor(A[i], pivot_tol=tol[None])
                fields.store(fac, i)
                x[i] = _lu.lu_solve(fac, b[i])

        self.run = run

    def __call__(self, A, b):
        self.A.from_numpy(A.astype(_np(self.dtype)))
        self.b.from_numpy(b.astype(_np(self.dtype)))
        self.run()
        f = self.fields
        return dict(
            lu=f.lu.to_numpy(),
            perm=f.perm.to_numpy(),
            row_scale=f.row_scale.to_numpy(),
            col_scale=f.col_scale.to_numpy(),
            status=f.status.to_numpy(),
            min_scaled_pivot=f.min_scaled_pivot.to_numpy(),
            x=self.x.to_numpy(),
        )


def _eps(dtype):
    return np.finfo(_np(dtype)).eps


def _mismatches(out, i, J, rhs, tol, fused):
    """Names of the outputs of matrix ``i`` that differ from the transcription in one form."""
    npdt = J.dtype.type
    work, perm, rs, cs, status, msp = ref_factor(J, tol, fused)
    if status == nws.STATUS_OK:
        x = ref_solve(work, perm, rs, cs, rhs, fused)
    else:
        x = np.zeros(N, npdt)
    expected = dict(
        row_scale=rs, col_scale=cs, perm=perm, status=status, lu=work, min_scaled_pivot=npdt(msp), x=x
    )
    return [key for key, value in expected.items() if not np.array_equal(out[key][i], value)]


def _check_against_reference(out, A, b, dtype, pivot_tol=None):
    """Every output bit for bit equal to the transcription, all matrices in one form (fused or not)."""
    npdt = _np(dtype)
    tol = _tol(dtype) if pivot_tol is None else pivot_tol
    forms = {True, False}
    report = {}
    for i in range(A.shape[0]):
        J = A[i].astype(npdt)
        rhs = b[i].astype(npdt)
        for fused in (True, False):
            differing = _mismatches(out, i, J, rhs, tol, fused)
            if differing:
                forms.discard(fused)
                report[(i, "fused" if fused else "separate")] = differing
    assert forms, report


def _check_against_numpy_solve(out, A, b, dtype):
    eps = _eps(dtype)
    for i in range(A.shape[0]):
        assert out["status"][i] == nws.STATUS_OK, i
        J = A[i].astype(_np(dtype)).astype(np.float64)
        x_np = np.linalg.solve(J, b[i].astype(_np(dtype)).astype(np.float64))
        cs = out["col_scale"][i].astype(np.float64)
        rs = out["row_scale"][i].astype(np.float64)
        cond = np.linalg.cond((J / rs[:, None]) / cs[None, :])
        err = np.max(np.abs((out["x"][i] - x_np) * cs)) / np.max(np.abs(x_np * cs))
        assert err <= 64 * cond * eps, (i, err, cond)
        x = out["x"][i].astype(np.float64)
        residual = np.max(np.abs(J @ x - b[i].astype(_np(dtype))))
        scale = np.max(np.abs(J) @ np.abs(x)) + np.max(np.abs(b[i]))
        assert residual <= 256 * eps * scale, (i, residual, scale)


def _random_nonsymmetric(rng, count):
    A = rng.standard_normal((count, N, N))
    # Large entries away from the diagonal, so that pivoting swaps rows.
    for i in range(count):
        A[i, np.arange(N), (np.arange(N) + 3) % N] += 6.0 * np.sign(rng.standard_normal(N))
    return A


def _badly_scaled(rng, count):
    A = _random_nonsymmetric(rng, count)
    for i in range(count):
        dr = 10.0 ** rng.uniform(-6, 6, N)
        dc = 10.0 ** rng.uniform(-6, 6, N)
        A[i] = dr[:, None] * A[i] * dc[None, :]
    return A


def _ill_conditioned(rng, count, cond):
    out = np.empty((count, N, N))
    for i in range(count):
        u, _ = np.linalg.qr(rng.standard_normal((N, N)))
        v, _ = np.linalg.qr(rng.standard_normal((N, N)))
        s = np.logspace(0, -np.log10(cond), N)
        out[i] = (u * s) @ v.T
    return out


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_random_nonsymmetric_matches_reference_and_numpy(dtype):
    rng = np.random.default_rng(91)
    count = 16
    A = _random_nonsymmetric(rng, count)
    assert not np.allclose(A[0], A[0].T)
    b = rng.standard_normal((count, N))
    out = _Runner(dtype, count)(A, b)
    # Pivoting moved rows in every matrix.
    assert all(not np.array_equal(p, np.arange(N)) for p in out["perm"])
    _check_against_reference(out, A, b, dtype)
    _check_against_numpy_solve(out, A, b, dtype)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_badly_scaled_rows_and_columns(dtype):
    rng = np.random.default_rng(92)
    count = 16
    A = _badly_scaled(rng, count)
    b = rng.standard_normal((count, N)) * 10.0 ** rng.uniform(-6, 6, (count, N))
    out = _Runner(dtype, count)(A, b)
    # The scales span many orders of magnitude.
    assert np.max(out["row_scale"]) / np.min(out["row_scale"]) > 1e6
    _check_against_reference(out, A, b, dtype)
    _check_against_numpy_solve(out, A, b, dtype)
    assert np.all(out["min_scaled_pivot"] > _tol(dtype))


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_ill_conditioned(dtype):
    rng = np.random.default_rng(93)
    count = 8
    cond = 1e8 if dtype == ti.f64 else 1e4
    A = _ill_conditioned(rng, count, cond)
    # Badly scaled on top of the conditioning.
    A *= 10.0 ** rng.uniform(-6, 6, (count, N, 1))
    b = rng.standard_normal((count, N))
    out = _Runner(dtype, count)(A, b)
    _check_against_reference(out, A, b, dtype)
    _check_against_numpy_solve(out, A, b, dtype)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_tied_pivots_keep_lowest_row(dtype):
    rng = np.random.default_rng(94)
    count = 4
    A = rng.uniform(-1.0, 1.0, (count, N, N))
    A[:, :, 0] = 0.01
    # Rows 3 and 5 have their largest magnitude in column 0, so both have
    # scaled pivot ratio exactly 1 there; every other row's is below 1.
    A[:, 3, 0] = 2.0
    A[:, 5, 0] = -2.0
    b = rng.standard_normal((count, N))
    out = _Runner(dtype, count)(A, b)
    for i in range(count):
        J = A[i].astype(_np(dtype))
        _, perm, _, _, _, _ = ref_factor(J, _tol(dtype))
        assert perm[0] == 3
    assert np.all(out["perm"][:, 0] == 3)
    _check_against_reference(out, A, b, dtype)
    _check_against_numpy_solve(out, A, b, dtype)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_singular_matrices_fail(dtype):
    rng = np.random.default_rng(95)
    base = _random_nonsymmetric(rng, 1)[0]
    zero = np.zeros((N, N))
    zero_row = base.copy()
    zero_row[4] = 0.0
    zero_col = base.copy()
    zero_col[:, 6] = 0.0
    # An exact copy of a row: both rows receive identical updates, and the
    # later of them becomes exactly zero.
    repeated = base.copy()
    repeated[7] = repeated[2]
    A = np.stack([zero, zero_row, zero_col, repeated])
    b = rng.standard_normal((4, N))
    out = _Runner(dtype, 4)(A, b)
    assert np.all(out["status"] == nws.STATUS_ZERO_PIVOT)
    assert np.all(out["min_scaled_pivot"] == 0)
    assert np.all(out["x"] == 0)
    assert np.all(np.isfinite(out["lu"]))
    _check_against_reference(out, A, b, dtype)
    # The zero matrix fails at the first column; nothing was eliminated.
    assert np.array_equal(out["perm"][0], np.arange(N))
    assert np.all(out["lu"][0] == 0)
    assert np.all(out["row_scale"][0] == 1) and np.all(out["col_scale"][0] == 1)


def _near_singular(d, scale=1.0):
    """Identity with the block [[1, 1], [1, 1 + d]] in rows and columns 7, 8.

    For d a power of two with 1 + d exact and d * d below half the spacing of
    the numbers just under 1 (d <= 2**-28 in f64, 2**-13 in f32), the last
    scaled pivot is exactly d: 1 - fl(1 / (1 + d)) = d. A power-of-two
    ``scale`` of row 8 keeps that exact.
    """
    A = np.eye(N)
    A[7:, 7:] = [[1.0, 1.0], [1.0, 1.0 + d]]
    A[8] *= scale
    return A


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_relative_pivot_threshold_is_strict(dtype):
    tol = _tol(dtype)
    A = np.stack(
        [
            _near_singular(0.5 * tol),
            _near_singular(tol),  # equal to the tolerance: fails
            _near_singular(2.0 * tol),
            # Scaling does not hide it (powers of two keep the pivot exact).
            _near_singular(0.5 * tol, scale=2.0**17),
            _near_singular(4.0 * tol, scale=2.0**-17),
        ]
    )
    b = np.arange(1.0, 1.0 + 5 * N).reshape(5, N)
    out = _Runner(dtype, 5)(A, b)
    assert out["status"].tolist() == [
        nws.STATUS_ZERO_PIVOT,
        nws.STATUS_ZERO_PIVOT,
        nws.STATUS_OK,
        nws.STATUS_ZERO_PIVOT,
        nws.STATUS_OK,
    ]
    npdt = _np(dtype)
    assert out["min_scaled_pivot"].tolist() == [
        npdt(0.5 * tol),
        npdt(tol),
        npdt(2.0 * tol),
        npdt(0.5 * tol),
        npdt(4.0 * tol),
    ]
    _check_against_reference(out, A, b, dtype)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_caller_tolerance_is_used(dtype):
    # The same matrix passes the default tolerance and fails a larger one.
    tol = _tol(dtype)
    A = _near_singular(2.0 * tol)[None]
    b = np.ones((1, N))
    assert _Runner(dtype, 1)(A, b)["status"][0] == nws.STATUS_OK
    assert _Runner(dtype, 1, pivot_tol=4.0 * tol)(A, b)["status"][0] == nws.STATUS_ZERO_PIVOT


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_default_tolerance_is_sixteen_epsilons(dtype):
    assert _tol(dtype) == 16 * _eps(dtype)
    A = _near_singular(_tol(dtype))[None]
    count = 1
    fields = nws.LUFactorFields(N, dtype, count)
    a = ti.Matrix.field(N, N, dtype, shape=count)
    a.from_numpy(A.astype(_np(dtype)))

    @ti.kernel
    def run():
        for i in range(count):
            fields.store(_lu.lu_factor(a[i]), i)

    run()
    assert fields.status.to_numpy()[0] == nws.STATUS_ZERO_PIVOT


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_nonfinite_matrix_or_tolerance(dtype):
    rng = np.random.default_rng(96)
    base = _random_nonsymmetric(rng, 1)[0]
    cases = []
    for value, (r, c) in [(np.nan, (2, 5)), (np.inf, (8, 0)), (-np.inf, (0, 8)), (np.nan, (4, 4))]:
        m = base.copy()
        m[r, c] = value
        cases.append(m)
    A = np.stack(cases)
    b = np.ones((len(cases), N))
    out = _Runner(dtype, len(cases))(A, b)
    assert np.all(out["status"] == nws.STATUS_NONFINITE)
    assert np.all(out["x"] == 0)
    run_nan_tol = _Runner(dtype, 1, pivot_tol=np.nan)
    assert run_nan_tol(base[None], b[:1])["status"][0] == nws.STATUS_NONFINITE


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_nonfinite_rhs_reaches_the_solution(dtype):
    rng = np.random.default_rng(97)
    A = _random_nonsymmetric(rng, 2)
    b = rng.standard_normal((2, N))
    b[0, 3] = np.nan
    b[1, 6] = np.inf
    out = _Runner(dtype, 2)(A, b)
    assert np.all(out["status"] == nws.STATUS_OK)
    assert not np.all(np.isfinite(out["x"][0]))
    assert not np.all(np.isfinite(out["x"][1]))


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_stored_factor_solves_several_rhs_and_unwritten_slot_gives_zero(dtype):
    rng = np.random.default_rng(98)
    count = 3
    A = _random_nonsymmetric(rng, count)
    b1 = rng.standard_normal((count, N))
    b2 = rng.standard_normal((count, N))
    npdt = _np(dtype)
    a = ti.Matrix.field(N, N, dtype, shape=count)
    r1 = ti.Vector.field(N, dtype, shape=count)
    r2 = ti.Vector.field(N, dtype, shape=count)
    x1 = ti.Vector.field(N, dtype, shape=count)
    x2 = ti.Vector.field(N, dtype, shape=count)
    fields = nws.LUFactorFields(N, dtype, count)
    a.from_numpy(A.astype(npdt))
    r1.from_numpy(b1.astype(npdt))
    r2.from_numpy(b2.astype(npdt))

    @ti.kernel
    def factor():
        # Slot 2 is never written.
        for i in range(2):
            fields.store(_lu.lu_factor(a[i]), i)

    @ti.kernel
    def solve():
        for i in range(count):
            fac = fields.load(i)
            x1[i] = _lu.lu_solve(fac, r1[i])
            x2[i] = _lu.lu_solve(fac, r2[i])

    factor()
    solve()
    for i in range(2):
        J = A[i].astype(npdt).astype(np.float64)
        for x, b in ((x1, b1), (x2, b2)):
            x_np = np.linalg.solve(J, b[i].astype(npdt).astype(np.float64))
            assert np.allclose(x.to_numpy()[i], x_np, rtol=0, atol=1e3 * _eps(dtype) * np.max(np.abs(x_np)))
    assert not np.allclose(x1.to_numpy()[0], x2.to_numpy()[0])
    assert fields.status.to_numpy()[2] == nws.STATUS_UNINITIALIZED
    assert np.all(x1.to_numpy()[2] == 0) and np.all(x2.to_numpy()[2] == 0)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_solve_with_out_of_range_perm_gives_zero(dtype):
    # A factor is a value the caller can modify; a perm entry outside 0..8
    # must not index the right-hand side or the scales.
    rng = np.random.default_rng(100)
    npdt = _np(dtype)
    a = ti.Matrix.field(N, N, dtype, shape=())
    b = ti.Vector.field(N, dtype, shape=())
    x = ti.Vector.field(N, dtype, shape=4)
    st = ti.field(ti.i32, shape=4)
    a.from_numpy(_random_nonsymmetric(rng, 1)[0].astype(npdt))
    b.from_numpy(np.ones(N, npdt))

    @ti.kernel
    def run():
        for c in range(4):
            fac = _lu.lu_factor(a[None])
            st[c] = fac.status
            if c == 1:
                fac.perm[0] = 9
            elif c == 2:
                fac.perm[8] = -1
            elif c == 3:
                fac.perm[4] = 2147483647
            x[c] = _lu.lu_solve(fac, b[None])

    run()
    assert np.all(st.to_numpy() == nws.STATUS_OK)
    out = x.to_numpy()
    assert np.all(np.isfinite(out[0])) and np.any(out[0] != 0)
    assert np.all(out[1:] == 0)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_negative_pivot_tolerance_is_rejected(dtype):
    # A zero pivot would pass a negative tolerance (0 > -1).
    singular = np.zeros((1, N, N))
    singular[0, :8, :8] = np.eye(8)
    b = np.ones((1, N))
    out = _Runner(dtype, 1, pivot_tol=-1.0)(singular, b)
    assert out["status"][0] == nws.STATUS_ZERO_PIVOT
    assert np.all(out["x"][0] == 0)
    m9 = ti.Matrix.field(N, N, dtype, shape=())

    @ti.kernel
    def literal():
        _lu.lu_factor(m9[None], pivot_tol=-1.0)

    with pytest.raises(ti.TaichiTypeError, match="pivot_tol must be >= 0"):
        literal()

    # An integer zero is a valid tolerance, like 0.0.
    code = ti.field(ti.i32, shape=())
    m9.from_numpy(np.eye(N, dtype=_np(dtype)))

    @ti.kernel
    def integer_zero():
        code[None] = _lu.lu_factor(m9[None], pivot_tol=0).status

    integer_zero()
    assert code[None] == nws.STATUS_OK


def _check_vector_policy(dtype, policy):
    from taichi.nw import _native  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(99)
    A = _badly_scaled(rng, 8)
    b = rng.standard_normal((8, N))
    previous = _native.set_inline_policy("outline")
    try:
        expected = _Runner(dtype, 8)(A, b)
        _native.set_inline_policy(policy)
        got = _Runner(dtype, 8)(A, b)
    finally:
        _native.set_inline_policy(previous)
    for key, value in expected.items():
        assert got[key].tobytes() == value.tobytes(), key


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_vector_policies_strict(dtype):
    for policy in ("default", "inline"):
        _check_vector_policy(dtype, policy)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_vector_policies_fast(dtype):
    for policy in ("default", "inline"):
        _check_vector_policy(dtype, policy)


@test_utils.test(arch=NATIVE_ARCHS)
def test_rejects_bad_operands_and_options():
    a = ti.Matrix.field(6, 6, ti.f64, shape=1)
    rectangular = ti.Matrix.field(6, 5, ti.f64, shape=1)
    order_ten = ti.Matrix.field(10, 10, ti.f64, shape=1)
    wide_rhs = ti.Matrix.field(6, 10, ti.f64, shape=1)
    short_rhs = ti.Matrix.field(5, 1, ti.f64, shape=1)
    mixed_rhs = ti.Vector.field(6, ti.f32, shape=1)

    @ti.kernel
    def factor(matrix: ti.template()):
        _lu.lu_factor(matrix[0])

    @ti.kernel
    def solve(rhs: ti.template()):
        _lu.lu_solve(_lu.lu_factor(a[0]), rhs[0])

    @ti.kernel
    def wrong_pivoting(equilibrate: ti.template(), pivoting: ti.template()):
        _lu.lu_factor(a[0], equilibrate=equilibrate, pivoting=pivoting)

    @ti.kernel
    def not_a_factor():
        _lu.lu_solve(a[0], mixed_rhs[0])

    @ti.kernel
    def negative_tolerance():
        _lu.lu_factor(a[0], pivot_tol=-1.0)

    for matrix in (rectangular, order_ten):
        with pytest.raises(ti.TaichiTypeError, match="square matrix of order 1 to 9"):
            factor(matrix)
    for rhs in (wide_rhs, short_rhs, mixed_rhs):
        with pytest.raises(ti.TaichiTypeError, match="6-vector or 6-row matrix"):
            solve(rhs)
    with pytest.raises(ti.TaichiSyntaxError, match="requires pivoting='scaled_partial'"):
        wrong_pivoting(True, "partial")
    with pytest.raises(ti.TaichiSyntaxError, match="requires pivoting='partial'"):
        wrong_pivoting(False, "scaled_partial")
    with pytest.raises(ti.TaichiTypeError, match="needs an LUFactor"):
        not_a_factor()
    with pytest.raises(ti.TaichiTypeError, match="pivot_tol must be >= 0"):
        negative_tolerance()
    with pytest.raises(ti.TaichiSyntaxError, match="only inside kernels"):
        _lu.lu_factor(np.eye(N))


@test_utils.test(arch=NATIVE_ARCHS)
def test_autodiff_kernel_is_rejected():
    a = ti.Matrix.field(N, N, ti.f64, shape=1, needs_grad=True)
    s = ti.field(ti.f64, shape=1, needs_grad=True)

    @ti.kernel
    def run():
        fac = _lu.lu_factor(a[0])
        s[0] = fac.min_scaled_pivot

    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        run.grad()


def _matrix_runner(dtype, n, m, equilibrate, *, pivot_tol=None, pivoting=None):
    a = ti.Matrix.field(n, n, dtype, shape=())
    b = ti.Matrix.field(n, m, dtype, shape=())
    x = ti.Matrix.field(n, m, dtype, shape=())
    columns = ti.Vector.field(n, dtype, shape=m)
    fields = nws.LUFactorFields(n, dtype, 1)

    @ti.kernel
    def solve():
        fac = nws.lu_factor(a[None], equilibrate=equilibrate, pivoting=pivoting, pivot_tol=pivot_tol)
        fields.store(fac, 0)
        x[None] = nws.lu_solve(fac, b[None])
        for col in range(m):
            rhs = ti.Vector([b[None][r, col] for r in range(n)])
            columns[col] = nws.lu_solve(fac, rhs)

    def run(matrix, rhs):
        a.from_numpy(matrix.astype(_np(dtype)))
        b.from_numpy(rhs.astype(_np(dtype)))
        solve()
        result = x.to_numpy(keep_dims=True)
        assert result.tobytes() == columns.to_numpy().T.tobytes()
        return fields.status[0], result

    return fields, run


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_single_column_matrix_result_matches_vector(dtype):
    a = ti.Matrix.field(3, 3, dtype, shape=())
    b = ti.Matrix.field(3, 1, dtype, shape=())
    x = ti.Matrix.field(3, 1, dtype, shape=())
    v = ti.Vector.field(3, dtype, shape=())
    a.from_numpy(np.array([[0, 2, 1], [3, 1, 0], [1, 0, 4]], dtype=_np(dtype)))
    b.from_numpy(np.array([[1], [2], [3]], dtype=_np(dtype)))

    @ti.kernel
    def solve():
        fac = nws.lu_factor(a[None])
        column = nws.lu_solve(fac, b[None])
        for i in ti.static(range(3)):
            x[None][i, 0] = column[i, 0]
        v[None] = nws.lu_solve(fac, ti.Vector([b[None][i, 0] for i in range(3)]))

    solve()
    assert x.to_numpy().shape == (3,)
    matrix = x.to_numpy(keep_dims=True)
    assert matrix.shape == (3, 1)
    assert matrix[:, 0].tobytes() == v.to_numpy().tobytes()


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [7, 9])
def test_equilibrated_matrix_rhs_matches_transcription(dtype, n):
    dt = _np(dtype)
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(n, n)) + n * np.eye(n)
    rhs = rng.normal(size=(n, 6)).astype(dt)
    tied = np.eye(n)
    tied[:3, :3] = [[1, 0, 1], [1, 1, 0], [0, 1, 1]]
    left, _, right = np.linalg.svd(matrix)
    cases = [
        matrix,
        matrix * np.geomspace(1e-6, 1e6, n)[:, None] * np.geomspace(1, 1e11, n),
        (left * np.geomspace(1, 1e-5, n)) @ right,
        tied,
        np.zeros((n, n)),
    ]
    for axis in (0, 1):
        singular = np.eye(n)
        singular[-1] = 0
        cases.append(singular if axis == 0 else singular.T)
    repeated = matrix.copy()
    repeated[-1] = repeated[0]
    cases.append(repeated)
    for multiple in (0.5, 1, 2):
        near = np.eye(n)
        near[-2:, -2:] = [[1, 1], [1, 1 + multiple * _tol(dtype)]]
        cases.append(near)

    fields, run = _matrix_runner(dtype, n, 6, True)
    for matrix in cases:
        matrix = matrix.astype(dt)
        status, result = run(matrix, rhs)
        _check_matrix_reference(fields, status, result, matrix, rhs, _tol(dtype), True)


def _check_matrix_reference(fields, status, result, matrix, rhs, tol, equilibrate):
    dt = matrix.dtype.type
    actual = [
        fields.lu.to_numpy(keep_dims=True)[0],
        fields.perm.to_numpy()[0],
        fields.row_scale.to_numpy()[0],
        fields.col_scale.to_numpy()[0],
        np.int32(status),
        dt(fields.min_scaled_pivot[0]),
        result,
    ]
    for fused in (False, True):
        lu, perm, rs, cs, code, minimum = ref_factor(matrix, tol, fused, equilibrate)
        expected = np.zeros_like(rhs)
        if code == nws.STATUS_OK:
            for col in range(rhs.shape[1]):
                expected[:, col] = ref_solve(lu, perm, rs, cs, rhs[:, col], fused)
        reference = [lu, perm, rs, cs, np.int32(code), dt(minimum), expected]
        if all(x.tobytes() == y.tobytes() for x, y in zip(actual, reference)):
            break
    else:
        pytest.fail("factor or solution differs from both multiply-add forms")


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,tol,pivoting", [(1, None, None), (6, 0, "partial")])
def test_unscaled_partial_single_and_multi_rhs(dtype, m, tol, pivoting):
    fields, run = _matrix_runner(dtype, 6, m, False, pivot_tol=tol, pivoting=pivoting)
    rhs = np.arange(1, 6 * m + 1).reshape(6, m)
    matrix = np.eye(6) * 4
    matrix[:2, :2] = [[2, 1], [-2, 3]]
    status, x = run(matrix, rhs)
    assert status == nws.STATUS_OK
    assert fields.min_scaled_pivot[0] == 2
    assert fields.perm.to_numpy()[0, 0] == 0
    assert np.all(fields.row_scale.to_numpy() == 1)
    assert np.all(fields.col_scale.to_numpy() == 1)
    np.testing.assert_allclose(matrix @ x, rhs, rtol=4 * _eps(dtype))
    matrix[:2, :2] = [[1, 2], [3, 4]]
    status, x = run(matrix, rhs)
    np.testing.assert_array_equal(fields.perm.to_numpy()[0], [1, 0, 2, 3, 4, 5])
    _check_matrix_reference(fields, status, x, matrix.astype(_np(dtype)), rhs.astype(_np(dtype)), 0, False)
    matrix[-1, -1] = 1e-20 if dtype == ti.f64 else 1e-10
    status, x = run(matrix, rhs)
    assert status == nws.STATUS_OK
    assert fields.min_scaled_pivot[0] == _np(dtype)(matrix[-1, -1])
    np.testing.assert_allclose(matrix @ x, rhs, rtol=4 * _eps(dtype))
    matrix[-1, -1] = 0
    status, x = run(matrix, rhs)
    assert status == nws.STATUS_ZERO_PIVOT and not x.any()
    limit = np.finfo(_np(dtype)).max
    matrix[:2, :2] = [[limit, limit], [-limit, limit]]
    status, x = run(matrix, rhs)
    assert status == nws.STATUS_NONFINITE and not x.any()


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("equilibrate", [True, False])
def test_lu_other_orders(dtype, n, equilibrate):
    cols = 9 if n == 8 else n
    fields, run = _matrix_runner(dtype, n, cols, equilibrate)
    rng = np.random.default_rng(23)
    matrix = (rng.normal(size=(n, n)) + n * np.eye(n)).astype(_np(dtype))
    rhs = rng.normal(size=(n, cols)).astype(_np(dtype))
    status, x = run(matrix, rhs)
    assert status == nws.STATUS_OK
    _check_matrix_reference(fields, status, x, matrix, rhs, _tol(dtype) if equilibrate else 0, equilibrate)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_matrix_rhs_guards_and_column_isolation(dtype):
    n, m = 7, 6
    fields = nws.LUFactorFields(n, dtype, 2)
    a = ti.Matrix.field(n, n, dtype, shape=())
    b = ti.Matrix.field(n, m, dtype, shape=())
    x = ti.Matrix.field(n, m, dtype, shape=())
    rhs = np.arange(n * m, dtype=_np(dtype)).reshape(n, m)
    rhs[1, 2] = np.nan
    b.from_numpy(rhs)
    a.from_numpy(np.eye(n, dtype=_np(dtype)))

    @ti.kernel
    def factor():
        fields.store(nws.lu_factor(a[None]), 0)

    @ti.kernel
    def solve(slot: ti.i32):
        x[None] = nws.lu_solve(fields.load(slot), b[None])

    factor()
    solve(0)
    result = x.to_numpy()
    assert np.isnan(result[:, 2]).any()
    np.testing.assert_array_equal(np.delete(result, 2, axis=1), np.delete(rhs, 2, axis=1))
    solve(1)
    assert not x.to_numpy().any()
    permutation = fields.perm.to_numpy()
    for index in (-1, n, 2**31 - 1):
        permutation[0, 3] = index
        fields.perm.from_numpy(permutation)
        solve(0)
        assert not x.to_numpy().any()


def _check_device_tolerances(dtype):
    a = ti.Matrix.field(7, 7, dtype, shape=())
    tol = ti.field(dtype, shape=())
    code = ti.field(ti.i32, shape=())

    @ti.kernel
    def run(equilibrate: ti.template()):
        code[None] = nws.lu_factor(a[None], equilibrate=equilibrate, pivot_tol=tol[None]).status

    @ti.kernel
    def literal(value: ti.template()) -> ti.i32:
        return nws.lu_factor(a[None], pivot_tol=value).status

    for equilibrate in (True, False):
        matrix = np.eye(7, dtype=_np(dtype))
        a.from_numpy(matrix)
        for value, expected in (
            (-1, nws.STATUS_ZERO_PIVOT),
            (np.nan, nws.STATUS_NONFINITE),
            (-np.inf, nws.STATUS_NONFINITE),
            (np.inf, nws.STATUS_NONFINITE),
        ):
            tol[None] = value
            run(equilibrate)
            assert code[None] == expected
        tol[None] = 0
        info = np.finfo(_np(dtype))
        large = matrix * _np(dtype)(2.0 ** (info.maxexp - 2))
        large[0, 1] = info.smallest_subnormal
        a.from_numpy(large)
        run(equilibrate)
        assert code[None] == nws.STATUS_OK
        for index in np.ndindex(matrix.shape):
            for value in (np.nan, np.inf, -np.inf):
                bad = matrix.copy()
                bad[index] = value
                a.from_numpy(bad)
                run(equilibrate)
                assert code[None] == nws.STATUS_NONFINITE
        matrix[0] = 0
        for value in (np.nan, np.inf, -np.inf):
            matrix[3, 5] = value
            a.from_numpy(matrix)
            run(equilibrate)
            assert code[None] == nws.STATUS_NONFINITE
        if not equilibrate:
            limit = np.finfo(_np(dtype)).max
            matrix = np.eye(7, dtype=_np(dtype))
            matrix[:2, :2] = [[limit, limit], [-limit, limit]]
            a.from_numpy(matrix)
            run(False)
            assert code[None] == nws.STATUS_NONFINITE

    a.from_numpy(np.full((7, 7), 1, _np(dtype)) + np.eye(7, dtype=_np(dtype)))
    for value in (float("nan"), float("inf")):
        assert literal(value) == nws.STATUS_NONFINITE


def _check_matrix_policies(dtype):
    from taichi.nw import _native

    rng = np.random.default_rng(41)
    previous = _native.get_inline_policy()
    try:
        for n in (6, 7, 9):
            matrix = rng.normal(size=(n, n)) + n * np.eye(n)
            rhs = rng.normal(size=(n, 6))
            for policy in ("outline", "default", "inline"):
                _native.set_inline_policy(policy)
                fields, run = _matrix_runner(dtype, n, 6, n != 6)
                status, x = run(matrix, rhs)
                assert status == nws.STATUS_OK
                buffers = [
                    field.to_numpy().tobytes()
                    for field in (fields.lu, fields.perm, fields.row_scale, fields.col_scale, fields.min_scaled_pivot)
                ] + [x.tobytes()]
                if policy == "outline":
                    expected = buffers
                else:
                    assert buffers == expected
    finally:
        _native.set_inline_policy(previous)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_matrix_lu_policies_and_finiteness_fast_math(dtype):
    _check_device_tolerances(dtype)
    _check_matrix_policies(dtype)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_matrix_lu_policies_and_finiteness_strict_math(dtype):
    _check_device_tolerances(dtype)
    _check_matrix_policies(dtype)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize(
    "opts,error,match",
    [
        ({"equilibrate": 1}, ti.TaichiSyntaxError, "equilibrate must be a Python bool"),
        ({"pivoting": 1}, ti.TaichiSyntaxError, "requires pivoting='scaled_partial'"),
        ({"equilibrate": False, "pivoting": "scaled_partial"}, ti.TaichiSyntaxError, "requires pivoting='partial'"),
        ({"pivot_tol": True}, ti.TaichiTypeError, "pivot_tol must be a number"),
        ({"pivot_tol": -1}, ti.TaichiTypeError, "pivot_tol must be >= 0"),
        ({"pivot_tol": 2**24 + 1}, ti.TaichiTypeError, "not exactly representable as f32"),
        ({"pivot_tol": 2**140}, ti.TaichiTypeError, "not exactly representable as f32"),
    ],
)
def test_lu_rejects_invalid_python_options(opts, error, match):
    a = ti.Matrix.field(6, 6, ti.f32, shape=())

    @ti.kernel
    def run():
        nws.lu_factor(a[None], **opts)

    with pytest.raises(error, match=match):
        run()


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize(
    "n,rows,cols,dtype,match",
    [
        (10, 10, 1, ti.f64, "lu_factor needs a square matrix of order 1 to 9"),
        (6, 6, 10, ti.f64, r"lu_solve needs .*got shape \(6, 10\)"),
        (6, 5, 1, ti.f64, r"lu_solve needs .*got shape \(5, 1\)"),
        (6, 6, 1, ti.f32, r"lu_solve needs .*of f64, got shape \(6, 1\) of f32"),
    ],
)
def test_lu_rejects_invalid_matrix_operands(n, rows, cols, dtype, match):
    a = ti.Matrix.field(n, n, ti.f64, shape=())
    b = ti.Matrix.field(rows, cols, dtype, shape=())

    @ti.kernel
    def run():
        nws.lu_solve(nws.lu_factor(a[None]), b[None])

    with pytest.raises(ti.TaichiTypeError, match=match):
        run()


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype,tol", [(ti.f32, 2**24), (ti.f64, 2**24 + 1)])
def test_lu_accepts_exact_integer_tolerance(dtype, tol):
    a = ti.Matrix.field(1, 1, dtype, shape=())

    @ti.kernel
    def run() -> ti.i32:
        return nws.lu_factor(a[None], equilibrate=False, pivot_tol=tol).status

    for pivot, expected in ((tol, nws.STATUS_ZERO_PIVOT), (tol + 2, nws.STATUS_OK)):
        a.from_numpy(np.array([[pivot]], dtype=_np(dtype)))
        assert run() == expected


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize(
    "cols,perm_size,match",
    [
        (10, 6, "lu_solve_mat needs a 6-row RHS with 1 to 9 columns"),
        (1, 5, r"lu_solve_mat: the permutation .*must be an i32 \(6\) tensor"),
    ],
)
def test_native_matrix_lu_rejects_invalid_shapes(cols, perm_size, match):
    from taichi.nw import _native

    lu = ti.Matrix.field(6, 6, ti.f64, shape=())
    perm = ti.Vector.field(perm_size, ti.i32, shape=())
    scale = ti.Vector.field(6, ti.f64, shape=())
    status = ti.field(ti.i32, shape=())
    rhs = ti.Matrix.field(6, cols, ti.f64, shape=())

    @ti.kernel
    def run():
        _native.insert(
            "lu_solve_mat", (lu[None], perm[None], scale[None], scale[None], status[None], rhs[None]), "lu_solve"
        )

    with pytest.raises(ti.TaichiTypeError, match=match):
        run()


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_lu_solve_rejects_autodiff(dtype, vector):
    fields = nws.LUFactorFields(7, dtype, 1)
    rhs_type = ti.types.vector(7, dtype) if vector else ti.types.matrix(7, 6, dtype)
    b = rhs_type.field(shape=(), needs_grad=True)
    x = rhs_type.field(shape=(), needs_grad=True)

    @ti.kernel
    def run():
        x[None] = nws.lu_solve(fields.load(0), b[None])

    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        run.grad()


@test_utils.test(arch=[ti.cuda], print_kernel_asm=True, offline_cache=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [6, 7, 9])
@pytest.mark.parametrize("vector", [False, True])
def test_lu_cuda_outlined_frame(dtype, n, vector, tmp_path, monkeypatch):
    """The called form (policy "outline"; inlined is the default) keeps the
    caller's local frame proportional to its operands."""
    import re

    from taichi.nw import _native

    monkeypatch.chdir(tmp_path)
    a = ti.Matrix.field(n, n, dtype, shape=())
    rhs_type = ti.types.vector(n, dtype) if vector else ti.types.matrix(n, 6, dtype)
    b = rhs_type.field(shape=())
    x = rhs_type.field(shape=())
    equilibrate = n != 6

    @ti.kernel
    def nw_matrix_lu_once():
        fac = nws.lu_factor(a[None], equilibrate=equilibrate)
        x[None] = nws.lu_solve(fac, b[None])

    previous = _native.set_inline_policy("outline")
    try:
        nw_matrix_lu_once()
    finally:
        _native.set_inline_policy(previous)
    files = sorted(tmp_path.glob("taichi_kernel_nvptx_*.ptx"))
    assert files, f"No CUDA assembly dumps in {tmp_path}"
    # Match entry points by their calls. LLVM can decorate or rename symbols.
    entry = re.compile(r"\.entry\s+([\w.$]+)\s*\([^)]*\)[^{;]*\{(.*?)^\}", re.M | re.S)
    entries = {}
    for path in files:
        entries.update(entry.findall(path.read_bytes().rstrip(b"\0").decode()))
    suffix = "f64" if dtype == ti.f64 else "f32"
    factor = "lu_factor_equilibrated" if equilibrate else "lu_factor_unscaled"
    calls = {}
    for name, body in entries.items():
        calls[name] = re.findall(r"\bcall(?:\.uni)?\s+(?:\([^)]*\)\s*,\s*)?([\w.$]+)", body)
    kernels = [
        name
        for name, symbols in calls.items()
        if all(any(f"nw_{op}_{suffix}" in symbol for symbol in symbols)
               for op in (factor, "lu_solve_vec" if vector else "lu_solve_mat"))
    ]
    assert len(kernels) == 1, f"Expected one entry calling both LU operations; found calls {calls} in {files}"
    # LLVM emits the caller's local frame as a byte array; its symbol name may vary.
    frame = sum(map(int, re.findall(r"\.local\s+(?:\.align\s+\d+\s+)?\.b8\s+[\w.$]+\s*\[(\d+)\]", entries[kernels[0]])))
    scalar_bytes = np.dtype(_np(dtype)).itemsize
    # A, LU, input/output RHS, two scales, tolerance, minimum, permutation and aligned status.
    columns = 1 if vector else 6
    operand_bytes = (2 * n * n + 2 * columns * n + 2 * n + 2) * scalar_bytes + 4 * (n + 1)
    # The call checks above establish that both solvers are outlined. The caller's frame
    # must stay proportional to its operands, allowing codegen one extra copy of each.
    budget = 2 * operand_bytes + 64
    assert frame <= budget, f"{kernels[0]} uses {frame} local bytes, budget {budget}; PTX in {files}"


# Inlined is the default form of every LU operation on every backend; the
# "outline" policy keeps them calls. One factor and two solves (vector and
# 3-column matrix RHS) of order 7, so a called form has three LU calls.
_LU_FORM_ORDER = 7
# A call of an LU body in optimized CPU IR, and the callee of any PTX call
# (its operands may span lines).
_LU_CALL_IR = re.compile(r"\bcall\b[^@\n]*@nw_lu_\w+\(")
_PTX_CALLEE = re.compile(r"\bcall(?:\.uni)?\s+(?:\([^)]*\)\s*,\s*)?([\w.$]+)")


def _lu_forms_kernel(dtype, count, equilibrate):
    n = _LU_FORM_ORDER
    a = ti.Matrix.field(n, n, dtype, shape=count)
    b = ti.Vector.field(n, dtype, shape=count)
    B = ti.Matrix.field(n, 3, dtype, shape=count)
    x = ti.Vector.field(n, dtype, shape=count)
    X = ti.Matrix.field(n, 3, dtype, shape=count)
    status = ti.field(ti.i32, shape=count)

    @ti.kernel
    def forms_of_lu():
        for i in range(count):
            fac = nws.lu_factor(a[i], equilibrate=equilibrate)
            status[i] = fac.status
            x[i] = nws.lu_solve(fac, b[i], scaled=equilibrate)
            X[i] = nws.lu_solve(fac, B[i], scaled=equilibrate)

    return forms_of_lu, (a, b, B), (status, x, X)


_LU_FORMS_CPU_IR_SCRIPT = textwrap.dedent(
    """
    import sys
    import taichi as ti
    from taichi.nw import _native
    from tests.python.test_nw_lu import _lu_forms_kernel

    policy, dtype, equilibrate = sys.argv[1], getattr(ti, sys.argv[2]), sys.argv[3] == "1"
    if policy != "unset":
        _native.set_inline_policy(policy)
    ti.init(arch=ti.cpu, offline_cache=False, print_kernel_llvm_ir_optimized=True)
    run, _, _ = _lu_forms_kernel(dtype, 2, equilibrate)
    run()
    ti.reset()
    """
)


@pytest.mark.parametrize("policy, calls", [("unset", 0), ("default", 0), ("inline", 0), ("outline", 3)])
@pytest.mark.parametrize("dtype", ["f64", "f32"])
@pytest.mark.parametrize("equilibrate", [True, False])
def test_lu_cpu_default_form_is_inlined(policy, calls, dtype, equilibrate, tmp_path):
    """On the CPU the optimized IR of the default form ("unset" leaves the
    policy untouched) keeps no LU call, like "inline"; "outline" keeps one call
    per site."""
    if ti.cpu not in test_utils.expected_archs():
        pytest.skip("CPU not wanted")
    script = tmp_path / "lu_forms_ir.py"
    script.write_text(_LU_FORMS_CPU_IR_SCRIPT)
    env = dict(os.environ)
    for name in ("TI_OFFLINE_CACHE_FILE_PATH", "TI_ARCH"):
        env.pop(name, None)
    # The script imports the kernel builder from the tests package.
    root = str(pathlib.Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    result = subprocess.run(
        [sys.executable, str(script), policy, dtype, "1" if equilibrate else "0"],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    files = [
        p
        for p in sorted(tmp_path.glob("taichi_kernel_cpu_llvm_ir_optimized_*.ll"))
        if "forms_of_lu" in p.read_text()
    ]
    assert len(files) == 1, sorted(p.name for p in tmp_path.iterdir())
    assert len(_LU_CALL_IR.findall(files[0].read_text())) == calls


@test_utils.test(arch=[ti.cuda], print_kernel_asm=True, offline_cache=False)
@pytest.mark.parametrize("policy, called", [(None, False), ("default", False), ("inline", False), ("outline", True)])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("equilibrate", [True, False])
def test_lu_cuda_default_form_is_inlined(policy, called, dtype, equilibrate, tmp_path, monkeypatch):
    """On CUDA the PTX of the default form (policy None: left untouched) calls
    no LU body, like "inline"; under "outline" it calls the factor and both
    solves."""
    from taichi.nw import _native

    monkeypatch.chdir(tmp_path)
    run, _, _ = _lu_forms_kernel(dtype, 2, equilibrate)
    previous = _native.get_inline_policy()
    try:
        if policy is not None:
            _native.set_inline_policy(policy)
        run()
    finally:
        _native.set_inline_policy(previous)
    files = sorted(tmp_path.glob("taichi_kernel_nvptx_*.ptx"))
    assert files, f"No CUDA assembly dumps in {tmp_path}"
    text = "\n".join(path.read_bytes().rstrip(b"\0").decode() for path in files)
    assert "forms_of_lu" in text, files
    symbols = [s for s in _PTX_CALLEE.findall(text) if "nw_lu_" in s]
    if not called:
        assert symbols == [], symbols
        return
    suffix = "f64" if dtype == ti.f64 else "f32"
    if equilibrate:
        ops = ("lu_factor_equilibrated", "lu_solve_vec", "lu_solve_mat")
    else:
        ops = ("lu_factor_unscaled", "lu_solve_unscaled")
    for op in ops:
        assert any(f"nw_{op}_{suffix}" in s for s in symbols), (op, symbols)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("equilibrate", [True, False])
def test_lu_default_and_called_forms_agree(dtype, equilibrate):
    """The default (inlined) form and the called form ("outline") give the
    same statuses and solutions within a dtype tolerance; not compared bit for
    bit, since a multiply-add may be fused in one form and not the other."""
    from taichi.nw import _native

    n, count = _LU_FORM_ORDER, 32
    rng = np.random.default_rng(183)
    A = rng.standard_normal((count, n, n)) + n * np.eye(n)
    # A zero row in the last matrix: both forms must report the failed pivot.
    A[-1, 2] = 0.0
    b = rng.standard_normal((count, n))
    B = rng.standard_normal((count, n, 3))

    def solve(policy):
        previous = _native.get_inline_policy()
        try:
            if policy is not None:
                _native.set_inline_policy(policy)
            run, inputs, outputs = _lu_forms_kernel(dtype, count, equilibrate)
            for field, value in zip(inputs, (A, b, B)):
                field.from_numpy(value.astype(_np(dtype)))
            run()
        finally:
            _native.set_inline_policy(previous)
        return [field.to_numpy() for field in outputs]

    status_d, x_d, X_d = solve(None)
    status_o, x_o, X_o = solve("outline")
    assert np.array_equal(status_d, status_o)
    assert status_d[-1] == nws.STATUS_ZERO_PIVOT
    assert np.all(status_d[:-1] == nws.STATUS_OK)
    eps = _eps(dtype)
    for i in range(count - 1):
        tol = 64 * np.linalg.cond(A[i]) * eps
        for got, ref in ((x_d[i], x_o[i]), (X_d[i], X_o[i])):
            scale = np.max(np.abs(ref.astype(np.float64)))
            err = np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64)))
            assert err <= tol * scale, (i, err, tol * scale)
    # A failed factor gives zeros in both forms.
    assert not x_d[-1].any() and not X_d[-1].any()
    assert not x_o[-1].any() and not X_o[-1].any()


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["T4", "T4_9"])
def test_mixed_unit_tensor_jacobian(dtype, kind):
    from taichi.nw import tensors

    dt = _np(dtype)
    a = getattr(tensors, kind)(dtype).field(shape=())
    b = ti.Vector.field(9, dtype, shape=())
    x = ti.Vector.field(9, dtype, shape=())
    scales = np.geomspace(1, 1e11 if dtype == ti.f64 else 1e6, 9)
    matrix = (_random_nonsymmetric(np.random.default_rng(178), 1)[0] * scales[:, None]).astype(dt)
    expected = np.arange(-4, 5)
    a.from_numpy(matrix)
    b.from_numpy((matrix @ expected).astype(dt))

    @ti.kernel
    def run() -> ti.i32:
        fac = nws.lu_factor(a[None])
        x[None] = nws.lu_solve(fac, b[None])
        return fac.status

    assert run() == nws.STATUS_OK
    np.testing.assert_allclose(x.to_numpy(), expected, atol=64 * _eps(dtype), rtol=0)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_three_tied_pivots_after_swap(dtype):
    a = ti.Matrix.field(4, 4, dtype, shape=())
    perm = ti.Vector.field(4, ti.i32, shape=())
    a.from_numpy(np.array([[0, 1, 1, 1], [0, 1, -1, 0], [0, -1, 0, 1], [1, 0, 1, 0]], _np(dtype)))

    @ti.kernel
    def run() -> ti.i32:
        fac = nws.lu_factor(a[None])
        perm[None] = fac.perm
        return fac.status

    assert run() == nws.STATUS_OK
    np.testing.assert_array_equal(perm.to_numpy()[:2], [3, 1])


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", [0, 1])
def test_subnormal_equilibration_scale(dtype, axis):
    dt = _np(dtype)
    uint = np.uint32 if dtype == ti.f32 else np.uint64
    # Half the smallest normal has only the highest fraction bit set.
    tiny_bits = 1 << (np.finfo(dt).nmant - 1)
    matrix = np.array([[1, 1], [1, -1]], dt)
    if axis == 0:
        matrix.view(uint)[0, :] = tiny_bits
    else:
        matrix.view(uint)[:, 0] = tiny_bits
    a = ti.Matrix.field(2, 2, dtype, shape=())
    a.from_numpy(matrix)
    scale = ti.field(dtype, shape=())

    @ti.kernel
    def run() -> ti.i32:
        fac = nws.lu_factor(a[None])
        if ti.static(axis == 0):
            scale[None] = fac.row_scale[0]
        else:
            scale[None] = fac.col_scale[0]
        return fac.status

    status = run()
    scale_bits = scale.to_numpy().view(uint).item()
    one_bits = np.array(1, dt).view(uint).item()
    allowed = [(nws.STATUS_OK, tiny_bits), (nws.STATUS_ZERO_PIVOT, one_bits)]
    if ti.lang.impl.current_cfg().arch == ti.x64:
        # x86-64 flushes subnormal results but reads subnormal operands, so the scale is
        # found and the scaled pivot can still be lost.
        allowed.append((nws.STATUS_ZERO_PIVOT, tiny_bits))
    assert (status, scale_bits) in allowed


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", range(1, 10))
@pytest.mark.parametrize("vector", [True, False])
def test_lu_scale_specialization_bits(dtype, n, vector):
    rng = np.random.default_rng(n)
    matrix = (rng.normal(size=(n, n)) + n * np.eye(n))[::-1].copy()
    a = ti.Matrix.field(n, n, dtype, shape=())
    rhs_type = ti.types.vector(n, dtype) if vector else ti.types.matrix(n, 7, dtype)
    b, x, reference = (rhs_type.field(shape=()) for _ in range(3))
    a.from_numpy(matrix.astype(_np(dtype)))
    b.from_numpy(rng.normal(size=(n,) if vector else (n, 7)).astype(_np(dtype)))

    @ti.kernel
    def solve() -> ti.i32:
        fac = nws.lu_factor(a[None], equilibrate=False)
        x[None] = nws.lu_solve(fac, b[None], scaled=False)
        reference[None] = nws.lu_solve(fac, b[None])
        return fac.status

    assert solve() == nws.STATUS_OK
    assert x.to_numpy().tobytes() == reference.to_numpy().tobytes()


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_lu_scale_specialization_status(dtype):
    a = ti.Matrix.field(3, 3, dtype, shape=())
    b = ti.Vector.field(3, dtype, shape=())
    x = ti.Vector.field(3, dtype, shape=())
    b.from_numpy(np.ones(3, dtype=_np(dtype)))

    @ti.kernel
    def solve() -> ti.i32:
        fac = nws.lu_factor(a[None], equilibrate=False)
        x[None] = nws.lu_solve(fac, b[None], scaled=False)
        return fac.status

    for value, code in [(np.nan, nws.STATUS_NONFINITE), (np.inf, nws.STATUS_NONFINITE), (0, nws.STATUS_ZERO_PIVOT)]:
        matrix = np.eye(3, dtype=_np(dtype))
        matrix[-1, -1] = value
        a.from_numpy(matrix)
        assert solve() == code
        np.testing.assert_array_equal(x.to_numpy(), np.zeros(3))
    # Finite inputs overflow below a finite candidate in the second column.
    largest = np.finfo(_np(dtype)).max
    a.from_numpy(np.array([[1, largest, 0], [0, 1, 0], [-1, largest, 1]], dtype=_np(dtype)))
    assert solve() == nws.STATUS_NONFINITE
    np.testing.assert_array_equal(x.to_numpy(), np.zeros(3))


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_lu_scale_specialization_equilibrated(dtype):
    a = ti.Matrix.field(2, 2, dtype, shape=())
    b = ti.Vector.field(2, dtype, shape=())
    x = ti.Vector.field(2, dtype, shape=())
    a.from_numpy(np.array([[8, 2], [4, -1]], dtype=_np(dtype)))
    b.from_numpy(np.array([12, 2], dtype=_np(dtype)))

    @ti.kernel
    def solve() -> ti.i32:
        fac = nws.lu_factor(a[None])
        x[None] = nws.lu_solve(fac, b[None])
        return fac.status

    assert solve() == nws.STATUS_OK
    np.testing.assert_array_equal(x.to_numpy(), [1, 2])
