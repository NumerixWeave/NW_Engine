# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""LU of orders 2 to 5: the register bodies against the general (rolled) body.

At orders 2 to 5 ``lu_solve`` takes a fully unrolled body on every backend
and ``lu_factor`` takes one on CUDA except order 5 in f32 (that case and the
CPU backends factor with the general body; ``REGISTER_FACTORS`` is the
table); the unrolled bodies perform the operations of the general body in the
same order. Both run in the same kernel here (the general one through
``_lu._lu_factor_rolled`` and ``_lu._lu_solve_rolled``), so they see the same
backend and ``fast_math`` setting and must give the same bits: the stated
bound is zero. Where an output holds an infinity or a NaN the comparison is
by value with NaN equal to NaN, so that NaN payloads are not part of the
contract. The unscaled factorization, which has no rolled operation, is
compared with the NumPy transcription of ``test_nw_lu`` in one of its two
multiply-add forms.

``_lu._factor_solve`` (the combined body that ``local_newton`` uses for 4 and
5 unknowns) is ``lu_factor`` followed by ``lu_solve`` in one body: its status
and solution must equal theirs bit for bit, under strict and under fast math,
on every family here and on the three inputs that separated an earlier
reciprocal form from them.
"""

import os
import pathlib
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _lu
from taichi.nw import solvers as nws
from tests import test_utils
from tests.python.test_nw_local_newton import _run_both_paths, _well_conditioned
from tests.python.test_nw_lu import ref_factor, ref_solve
from tests.python.test_nw_tensors import _ptx_definitions

NATIVE_ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f64, ti.f32]
ORDERS = [2, 3, 4, 5]
RHS_COLUMNS = 3

# Orders that lu_factor factors with the register body, by runtime bitcode and
# element type; every other order takes the general body. The measurements
# behind the table are in the comment above lu_factor in nw_tensor_ops.h.
REGISTER_FACTORS = {
    "cuda": {"f64": {2, 3, 4, 5}, "f32": {2, 3, 4}},
    "x64": {"f64": set(), "f32": set()},
    "arm64": {"f64": set(), "f32": set()},
}


def _np(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _eps(dtype):
    return float(np.finfo(_np(dtype)).eps)


def _default_tol(dtype):
    return _lu.DEFAULT_PIVOT_TOL["f64" if dtype == ti.f64 else "f32"]


# ---------------------------------------------------------------------------
# Matrices. Every family is built in float64 and rounded to the dtype once.


def _permuted_dominant(rng, n, count):
    """Well conditioned, with rows permuted so that pivoting exchanges rows."""
    A = rng.standard_normal((count, n, n)) + n * np.eye(n)
    return np.stack([a[rng.permutation(n)] for a in A])


def _well_conditioned_family(rng, n, count):
    return np.concatenate([_permuted_dominant(rng, n, count), [_well_conditioned(rng, n, 10.0) for _ in range(count)]])


def _badly_scaled(rng, n, count, dtype):
    """Rows and columns scaled by factors up to 1e30 (f64) or 1e15 (f32) each way."""
    spread = 30.0 if dtype == ti.f64 else 15.0
    A = _permuted_dominant(rng, n, count)
    dr = 10.0 ** rng.uniform(-spread, spread, (count, n))
    dc = 10.0 ** rng.uniform(-spread, spread, (count, n))
    return dr[:, :, None] * A * dc[:, None, :]


def _nearly_singular(rng, n, count, dtype):
    """Smallest singular value 1e-10 (f64) or 1e-4 (f32) of the largest, and a 2x2 block 1 + m tol."""
    smallest = 1e-10 if dtype == ti.f64 else 1e-4
    out = []
    for _ in range(count):
        q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
        q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
        out.append((q1 * np.geomspace(1.0, smallest, n)) @ q2.T)
    # The scaled pivot of the last column is about m tol; m = 1 fails the
    # strict test, m = 0.5 fails, m = 2 passes. Every entry is exact.
    for multiple in (0.5, 1.0, 2.0, 64.0):
        near = np.eye(n)
        near[-2:, -2:] = [[1.0, 1.0], [1.0, 1.0 + multiple * _default_tol(dtype)]]
        out.append(near)
    return np.stack(out)


def _exactly_singular(rng, n):
    """Rank-deficient matrices whose elimination cancels exactly or to a residue of a few eps."""
    base = n * np.eye(n) + rng.uniform(-0.5, 0.5, (n, n))
    cases = []
    zero_row = base.copy()
    zero_row[n // 2] = 0.0
    cases.append(zero_row)
    zero_col = base.copy()
    zero_col[:, n // 2] = 0.0
    cases.append(zero_col)
    repeated = base.copy()
    repeated[-1] = repeated[0]
    cases.append(repeated)
    # Rows that are power-of-two multiples of one integer row: the
    # equilibrated rows are then equal up to sign, exactly.
    u = np.array([1.0, -2.0, 4.0, 0.5, -8.0])[:n]
    v = np.array([3.0, -1.0, 2.0, 5.0, -7.0])[:n]
    cases.append(np.outer(u, v))
    cases.append(np.zeros((n, n)))
    singular_block = np.eye(n)
    singular_block[:2, :2] = [[1.0, 2.0], [2.0, 4.0]]
    cases.append(singular_block)
    return np.stack(cases)


def _nonfinite(n):
    cases = []
    for value in (np.nan, np.inf, -np.inf):
        for position in ((0, 0), (n - 1, 0), (n // 2, n - 1)):
            m = n * np.eye(n) + 0.25
            m[position] = value
            cases.append(m)
    return np.stack(cases)


def _families(dtype, n):
    rng = np.random.default_rng(700 + n)
    return {
        "well_conditioned": _well_conditioned_family(rng, n, 16),
        "badly_scaled": _badly_scaled(rng, n, 16, dtype),
        "nearly_singular": _nearly_singular(rng, n, 8, dtype),
        "exactly_singular": _exactly_singular(rng, n),
        "nonfinite": _nonfinite(n),
    }


# ---------------------------------------------------------------------------
# Kernels.


class _Batch:
    """One kernel: register and rolled factor of A[i], their vector and matrix solves, and the combined body."""

    def __init__(self, dtype, n, count):
        self.dtype, self.n, self.count = dtype, n, count
        m = RHS_COLUMNS
        self.A = ti.Matrix.field(n, n, dtype, shape=count)
        self.b = ti.Vector.field(n, dtype, shape=count)
        self.B = ti.Matrix.field(n, m, dtype, shape=count)
        self.small = nws.LUFactorFields(n, dtype, count)
        self.rolled = nws.LUFactorFields(n, dtype, count)
        self.x_small = ti.Vector.field(n, dtype, shape=count)
        self.x_rolled = ti.Vector.field(n, dtype, shape=count)
        self.X_small = ti.Matrix.field(n, m, dtype, shape=count)
        self.X_rolled = ti.Matrix.field(n, m, dtype, shape=count)
        self.x_of_rolled = ti.Vector.field(n, dtype, shape=count)
        self.x_combined = ti.Vector.field(n, dtype, shape=count)
        self.status_combined = ti.field(ti.i32, shape=count)
        x_of_rolled = self.x_of_rolled
        A, b, B = self.A, self.b, self.B
        small, rolled = self.small, self.rolled
        x_small, x_rolled, X_small, X_rolled = self.x_small, self.x_rolled, self.X_small, self.X_rolled
        x_combined, status_combined = self.x_combined, self.status_combined

        @ti.kernel
        def run():
            for i in A:
                fac = nws.lu_factor(A[i])
                small.store(fac, i)
                fac_rolled = _lu._lu_factor_rolled(A[i])
                rolled.store(fac_rolled, i)
                x_of_rolled[i] = nws.lu_solve(fac_rolled, b[i])
                x_small[i] = nws.lu_solve(fac, b[i])
                x_rolled[i] = _lu._lu_solve_rolled(fac, b[i])
                X_small[i] = nws.lu_solve(fac, B[i])
                for c in ti.static(range(m)):
                    column = _lu._lu_solve_rolled(fac, ti.Vector([B[i][r, c] for r in ti.static(range(n))]))
                    for r in ti.static(range(n)):
                        X_rolled[i][r, c] = column[r]
                s, x = _lu._factor_solve(A[i], b[i])
                status_combined[i] = s
                x_combined[i] = x

        self.run = run

    def __call__(self, A, b, B):
        npdt = _np(self.dtype)
        self.A.from_numpy(A.astype(npdt))
        self.b.from_numpy(b.astype(npdt))
        self.B.from_numpy(B.astype(npdt))
        self.run()

        def factor(fields):
            return dict(
                lu=fields.lu.to_numpy(keep_dims=True),
                perm=fields.perm.to_numpy(),
                row_scale=fields.row_scale.to_numpy(),
                col_scale=fields.col_scale.to_numpy(),
                status=fields.status.to_numpy(),
                min_scaled_pivot=fields.min_scaled_pivot.to_numpy(),
            )

        return dict(
            small=factor(self.small),
            rolled=factor(self.rolled),
            x_small=self.x_small.to_numpy(),
            x_rolled=self.x_rolled.to_numpy(),
            x_of_rolled=self.x_of_rolled.to_numpy(),
            X_small=self.X_small.to_numpy(keep_dims=True),
            X_rolled=self.X_rolled.to_numpy(keep_dims=True),
            x_combined=self.x_combined.to_numpy(),
            status_combined=self.status_combined.to_numpy(),
        )


def _same(a, b, finite):
    """Bit for bit when every value is finite, else equal by value with NaN equal to NaN."""
    if finite:
        return a.tobytes() == b.tobytes()
    return np.array_equal(a, b, equal_nan=True)


def _right_hand_sides(rng, A, dtype):
    count, n, _ = A.shape
    # A solution of moderate size in the column-scaled variables, so that
    # badly scaled matrices still have a representable right-hand side.
    finite = np.where(np.isfinite(A), A, 0.0)
    b = np.einsum("pij,pj->pi", finite, rng.standard_normal((count, n)))
    b = np.where(np.abs(b).max(axis=1, keepdims=True) > 0, b, 1.0)
    B = rng.standard_normal((count, n, RHS_COLUMNS)) * np.abs(b).max(axis=1)[:, None, None]
    return b.astype(_np(dtype)), B.astype(_np(dtype))


# ---------------------------------------------------------------------------
# Register body against the rolled body, equilibrated: zero difference.


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", ORDERS)
def test_register_factor_and_solve_equal_the_rolled_body(dtype, n):
    rng = np.random.default_rng(31 * n)
    for name, A in _families(dtype, n).items():
        A = A.astype(_np(dtype))
        b, B = _right_hand_sides(rng, A, dtype)
        out = _Batch(dtype, n, len(A))(A, b, B)
        finite = name != "nonfinite"
        for key, value in out["small"].items():
            assert _same(value, out["rolled"][key], finite), (name, key, value, out["rolled"][key])
        assert _same(out["x_small"], out["x_rolled"], finite), name
        assert _same(out["x_small"], out["x_of_rolled"], finite), name
        assert _same(out["X_small"], out["X_rolled"], finite), name
        status = out["small"]["status"]
        if name in ("well_conditioned", "badly_scaled"):
            assert np.all(status == nws.STATUS_OK), (name, status)
        elif name == "exactly_singular":
            assert np.all(status == nws.STATUS_ZERO_PIVOT), (name, status)
        elif name == "nonfinite":
            assert np.all(status == nws.STATUS_NONFINITE), (name, status)
        # A failed factor gives zeros, in every solve.
        failed = status != nws.STATUS_OK
        assert not out["x_small"][failed].any() and not out["X_small"][failed].any()


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", ORDERS)
def test_nonfinite_rhs_stays_in_its_column(dtype, n):
    rng = np.random.default_rng(55 + n)
    A = _permuted_dominant(rng, n, 4).astype(_np(dtype))
    b, B = _right_hand_sides(rng, A, dtype)
    b[0, n - 1] = np.nan
    b[1, 0] = np.inf
    B[2, 1, 1] = -np.inf
    B[3, 0, 2] = np.nan
    out = _Batch(dtype, n, len(A))(A, b, B)
    assert np.all(out["small"]["status"] == nws.STATUS_OK)
    assert np.array_equal(out["x_small"], out["x_rolled"], equal_nan=True)
    assert np.all(out["status_combined"] == nws.STATUS_OK)
    assert np.array_equal(out["x_combined"], out["x_small"], equal_nan=True)
    assert np.array_equal(out["X_small"], out["X_rolled"], equal_nan=True)
    assert not np.isfinite(out["x_small"][0]).all() and not np.isfinite(out["x_small"][1]).all()
    # The other columns of a matrix right-hand side keep finite values.
    assert np.isfinite(np.delete(out["X_small"][2], 1, axis=1)).all()
    assert np.isfinite(np.delete(out["X_small"][3], 2, axis=1)).all()


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", ORDERS)
def test_solve_guards_of_the_register_body(dtype, n):
    """An unwritten slot, a failed status or a permutation entry out of range gives zeros."""
    fields = nws.LUFactorFields(n, dtype, 2)
    a = ti.Matrix.field(n, n, dtype, shape=())
    b = ti.Vector.field(n, dtype, shape=())
    B = ti.Matrix.field(n, RHS_COLUMNS, dtype, shape=())
    x = ti.Vector.field(n, dtype, shape=())
    X = ti.Matrix.field(n, RHS_COLUMNS, dtype, shape=())
    a.from_numpy((np.eye(n) * 2).astype(_np(dtype)))
    b.from_numpy(np.arange(1, n + 1, dtype=_np(dtype)))
    B.from_numpy(np.ones((n, RHS_COLUMNS), _np(dtype)))

    @ti.kernel
    def factor():
        fields.store(nws.lu_factor(a[None]), 0)

    @ti.kernel
    def solve(slot: ti.i32):
        fac = fields.load(slot)
        x[None] = nws.lu_solve(fac, b[None])
        X[None] = nws.lu_solve(fac, B[None], scaled=False)

    factor()
    solve(0)
    np.testing.assert_array_equal(x.to_numpy(), np.arange(1, n + 1) / 2)
    solve(1)
    assert not x.to_numpy().any() and not X.to_numpy().any()
    permutation = fields.perm.to_numpy()
    for index in (-1, n, 2**31 - 1):
        permutation[0, n - 1] = index
        fields.perm.from_numpy(permutation)
        solve(0)
        assert not x.to_numpy().any() and not X.to_numpy().any()


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rolled_reference_converts_the_tolerance_as_lu_factor(dtype):
    """The private rolled factor checks and converts pivot_tol with the code of
    lu_factor: a negative Python number raises, and a device scalar reaches
    both bodies unchanged."""
    n = 3
    a = ti.Matrix.field(n, n, dtype, shape=())
    tol = ti.field(dtype, shape=())
    codes = ti.Vector.field(2, ti.i32, shape=())
    a.from_numpy(np.eye(n, dtype=_np(dtype)))

    @ti.kernel
    def negative():
        _lu._lu_factor_rolled(a[None], pivot_tol=-1.0)

    @ti.kernel
    def device():
        public = nws.lu_factor(a[None], pivot_tol=tol[None]).status
        general = _lu._lu_factor_rolled(a[None], pivot_tol=tol[None]).status
        codes[None] = ti.Vector([public, general])

    with pytest.raises(ti.TaichiTypeError, match="pivot_tol must be >= 0"):
        negative()
    for value, expected in ((-1.0, nws.STATUS_ZERO_PIVOT), (np.nan, nws.STATUS_NONFINITE), (0.5, nws.STATUS_OK)):
        tol[None] = value
        device()
        np.testing.assert_array_equal(codes.to_numpy(), [expected, expected])


# ---------------------------------------------------------------------------
# Unscaled factorization and unit-scale solve: the NumPy transcription.


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", ORDERS)
def test_register_unscaled_factor_matches_transcription(dtype, n):
    npdt = _np(dtype)
    rng = np.random.default_rng(91 + n)
    families = _families(dtype, n)
    # Not the badly scaled family: without equilibration its elimination can
    # overflow or reach subnormals, which the exact-rational transcription of
    # the fused form does not model.
    names = ("well_conditioned", "nearly_singular", "exactly_singular")
    cases = np.concatenate([families[k] for k in names]).astype(npdt)
    count = len(cases)
    a = ti.Matrix.field(n, n, dtype, shape=count)
    B = ti.Matrix.field(n, RHS_COLUMNS, dtype, shape=count)
    X = ti.Matrix.field(n, RHS_COLUMNS, dtype, shape=count)
    fields = nws.LUFactorFields(n, dtype, count)
    a.from_numpy(cases)
    rhs = rng.standard_normal((count, n, RHS_COLUMNS)).astype(npdt)
    B.from_numpy(rhs)

    @ti.kernel
    def run():
        for i in a:
            fac = nws.lu_factor(a[i], equilibrate=False)
            fields.store(fac, i)
            X[i] = nws.lu_solve(fac, B[i], scaled=False)

    run()
    actual = [
        fields.lu.to_numpy(keep_dims=True),
        fields.perm.to_numpy(),
        fields.status.to_numpy(),
        fields.min_scaled_pivot.to_numpy(),
        X.to_numpy(keep_dims=True),
    ]
    forms = []
    for fused in (False, True):
        expected = [[], [], [], [], []]
        for i in range(count):
            lu, perm, rs, cs, code, minimum = ref_factor(cases[i], 0.0, fused, equilibrate=False)
            x = np.zeros((n, RHS_COLUMNS), npdt)
            if code == nws.STATUS_OK:
                for col in range(RHS_COLUMNS):
                    x[:, col] = ref_solve(lu, perm, rs, cs, rhs[i, :, col], fused)
            for slot, value in zip(expected, (lu, perm, np.int32(code), npdt(minimum), x)):
                slot.append(value)
        if all(np.stack(e).astype(v.dtype).tobytes() == v.tobytes() for e, v in zip(expected, actual)):
            forms.append(fused)
    assert forms, "unscaled factor or solve differs from both multiply-add forms"


# ---------------------------------------------------------------------------
# Device tolerances and nonfinite inputs: the status codes of lu_factor.


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", ORDERS)
def test_register_factor_status_codes(dtype, n):
    a = ti.Matrix.field(n, n, dtype, shape=())
    tol = ti.field(dtype, shape=())
    code = ti.field(ti.i32, shape=())

    @ti.kernel
    def run(equilibrate: ti.template()):
        code[None] = nws.lu_factor(a[None], equilibrate=equilibrate, pivot_tol=tol[None]).status

    for equilibrate in (True, False):
        matrix = np.eye(n, dtype=_np(dtype))
        a.from_numpy(matrix)
        for value, expected in (
            (-1.0, nws.STATUS_ZERO_PIVOT),
            (np.nan, nws.STATUS_NONFINITE),
            (np.inf, nws.STATUS_NONFINITE),
            (-np.inf, nws.STATUS_NONFINITE),
            (0.0, nws.STATUS_OK),
        ):
            tol[None] = value
            run(equilibrate)
            assert code[None] == expected, (equilibrate, value, code[None])
        tol[None] = 0.0
        for value in (np.nan, np.inf, -np.inf):
            m = matrix.copy()
            m[n - 1, 0] = value
            a.from_numpy(m)
            run(equilibrate)
            assert code[None] == nws.STATUS_NONFINITE
        if not equilibrate:
            # Finite inputs whose elimination overflows in a pivot candidate.
            limit = np.finfo(_np(dtype)).max
            m = np.eye(n, dtype=_np(dtype))
            m[:2, :2] = [[limit, limit], [-limit, limit]]
            a.from_numpy(m)
            run(False)
            assert code[None] == nws.STATUS_NONFINITE


# ---------------------------------------------------------------------------
# Combined factor and solve against lu_factor followed by lu_solve: equal.


def _check_combined_equals_factor_then_solve(dtype, n):
    rng = np.random.default_rng(17 * n)
    for name, A in _families(dtype, n).items():
        A = A.astype(_np(dtype))
        b, B = _right_hand_sides(rng, A, dtype)
        out = _Batch(dtype, n, len(A))(A, b, B)
        assert np.array_equal(out["status_combined"], out["small"]["status"]), name
        assert _same(out["x_combined"], out["x_small"], name != "nonfinite"), (name, out["x_combined"], out["x_small"])


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", ORDERS)
def test_combined_equals_factor_then_solve_strict_math(dtype, n):
    _check_combined_equals_factor_then_solve(dtype, n)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", ORDERS)
def test_combined_equals_factor_then_solve_fast_math(dtype, n):
    _check_combined_equals_factor_then_solve(dtype, n)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
def test_combined_keeps_a_finite_solution_at_pivot_minus_0_999():
    """Second pivot -0.999; the second RHS divided by it is the largest
    finite f64, which a product with the rounded reciprocal of the pivot
    rounds to infinity."""
    A = np.eye(4)[None]
    A[0, :2, :2] = [[1.0, 1.0], [1.0, 0.001]]
    b = np.array([[0.0, float.fromhex("-0x1.ff7ced916872ap+1023"), 0.0, 0.0]])
    B = np.zeros((1, 4, RHS_COLUMNS))
    out = _Batch(ti.f64, 4, 1)(A, b, B)
    assert out["small"]["status"][0] == nws.STATUS_OK
    assert np.isfinite(out["x_small"][0]).all(), out["x_small"]
    assert out["status_combined"][0] == nws.STATUS_OK
    assert out["x_combined"].tobytes() == out["x_small"].tobytes(), (out["x_combined"], out["x_small"])


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
def test_combined_keeps_the_pivot_order_of_lu_factor():
    """With one multiply-add per update, multipliers formed with a rounded
    reciprocal resolved a later near-tie between pivot candidates to another
    row than division did, for this matrix."""
    A = np.array([[[-5.0, -5.0, 0.0, -2.0], [4.0, -2.0, 3.0, -1.0], [3.0, 4.0, -5.0, -4.0], [1.0, 0.0, 5.0, 4.0]]])
    b = np.array([[1.0, -2.0, 3.0, 0.5]])
    B = np.arange(4 * RHS_COLUMNS, dtype=np.float64).reshape(1, 4, RHS_COLUMNS)
    out = _Batch(ti.f64, 4, 1)(A, b, B)
    for key, value in out["small"].items():
        assert value.tobytes() == out["rolled"][key].tobytes(), key
    assert out["status_combined"][0] == out["small"]["status"][0] == nws.STATUS_OK
    assert out["x_combined"].tobytes() == out["x_small"].tobytes()
    assert out["x_small"].tobytes() == out["x_rolled"].tobytes()


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False, default_fp=ti.f64)
@pytest.mark.parametrize("return_factor", [False, True])
def test_newton_four_unknowns_converges_in_one_exact_step(return_factor):
    """R(x) = (x0 + x1, (x0 + 1) + 0.002 (x1 - 1), x2, x3) from 0: pivots 1,
    0.998, 1, 1 and unit scales. Division gives the step (-1, 1, 0, 0)
    exactly, whose residual is zero, so one iteration returns STATUS_OK
    (reciprocal products missed it by one unit in the last place and gave
    STATUS_ITERATION_LIMIT)."""

    @ti.func
    def residual(x, params: ti.template()):
        return ti.Vector([x[0] + x[1], (x[0] + 1.0) + 0.002 * (x[1] - 1.0), x[2], x[3]], dt=ti.f64)

    @ti.func
    def jacobian(x, params: ti.template()):
        return ti.Matrix(
            [[1.0, 1.0, 0.0, 0.0], [1.0, 0.002, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dt=ti.f64
        )

    xf = ti.Vector.field(4, ti.f64, shape=())
    sf = ti.field(ti.i32, shape=())
    itf = ti.field(ti.i32, shape=())

    @ti.kernel
    def run():
        seed = ti.Vector.zero(ti.f64, 4)
        if ti.static(return_factor):
            x, _rho, status, iters, _fac = nws.local_newton(
                seed, 0, residual, jacobian, tol=0.0, max_iter=1, polish=False, return_factor=True
            )
            xf[None], sf[None], itf[None] = x, status, iters
        else:
            x, _rho, status, iters = nws.local_newton(seed, 0, residual, jacobian, tol=0.0, max_iter=1, polish=False)
            xf[None], sf[None], itf[None] = x, status, iters

    run()
    assert sf[None] == nws.STATUS_OK, sf[None]
    assert itf[None] == 1
    np.testing.assert_array_equal(xf.to_numpy(), [-1.0, 1.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# local_newton with 4 and 5 unknowns: the combined body (no factor returned)
# against lu_factor and lu_solve (return_factor=True).


def _scaled_well_conditioned(rng, n, count, dtype):
    spread = 30.0 if dtype == ti.f64 else 6.0
    A = np.stack([_well_conditioned(rng, n, 10.0)[rng.permutation(n)] for _ in range(count)])
    odd = np.arange(count)[:, None] % 2 == 1
    dr = np.where(odd, 10.0 ** rng.uniform(-spread, spread, (count, n)), 1.0)
    dc = np.where(odd, 10.0 ** rng.uniform(-spread, spread, (count, n)), 1.0)
    return A, dr, dc


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [4, 5])
def test_newton_orders_four_and_five_match_the_lu_path(dtype, n):
    """The combined body is lu_factor then lu_solve, so both paths give the
    same iterates, statuses and counts, bit for bit, and both meet the
    forward-error bound against numpy."""
    rng = np.random.default_rng(41 + n)
    count = 32
    npdt = _np(dtype)
    A, dr, dc = _scaled_well_conditioned(rng, n, count, dtype)
    M = (dr[:, :, None] * A * dc[:, None, :]).astype(npdt).astype(np.float64)
    x_star = rng.standard_normal((count, n)) / dc
    b = np.einsum("pij,pj->pi", M, x_star).astype(npdt).astype(np.float64)
    x_ref = np.linalg.solve(M, b[..., None])[..., 0]
    eps = _eps(dtype)
    limits = np.stack(
        [64 * n * eps * np.linalg.cond(A[p]) * np.abs(dc[p] * x_ref[p]).max() / dc[p] for p in range(count)]
    )
    running = (nws.STATUS_OK, nws.STATUS_ITERATION_LIMIT)
    (x_c, s_c, i_c), (x_f, s_f, i_f) = _run_both_paths(dtype, M, b, tol=0.0, max_iter=1)
    assert np.all(np.isin(s_c, running)) and np.all(np.isin(s_f, running)), (s_c, s_f)
    assert np.all(i_c == 1) and np.all(i_f == 1)
    assert np.all(np.abs(x_c - x_ref) <= limits), np.max(np.abs(x_c - x_ref) / limits)
    assert x_c.tobytes() == x_f.tobytes()
    assert np.array_equal(s_c, s_f) and np.array_equal(i_c, i_f)


def _newton_singular_cases(n, dtype):
    """(M, whether lu_factor reports a zero pivot); every entry is exact and every case decided away from rounding."""
    tol_bits = 48 if dtype == ti.f64 else 19
    above = 2.0 ** -(tol_bits - 8)
    below = 2.0 ** -(tol_bits + 3)
    cases = []
    for block, singular in (
        ([[1.0, 2.0], [2.0, 4.0]], True),
        ([[0.0, 0.0], [1.0, 3.0]], True),
        ([[1.0, 0.0], [3.0, 0.0]], True),
        ([[0.0, 1.0], [1.0, 0.0]], False),
        ([[1.0, 1.0], [1.0, 1.0 + above]], False),
        ([[1.0, 1.0], [1.0, 1.0 + below]], True),
    ):
        for start in (0, n - 2):
            m = np.eye(n)
            m[start : start + 2, start : start + 2] = block
            cases.append((m, singular))
    rank_one = np.outer(np.array([1.0, -2.0, 4.0, 0.5, -8.0])[:n], np.array([3.0, -1.0, 2.0, 5.0, -7.0])[:n])
    cases.append((rank_one, True))
    return cases


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [4, 5])
def test_newton_orders_four_and_five_keep_the_singular_verdict(dtype, n):
    cases = _newton_singular_cases(n, dtype)
    M = np.stack([m for m, _ in cases])
    singular = np.array([s for _, s in cases])
    b = np.ones((len(cases), n))
    (x_c, s_c, i_c), (x_f, s_f, i_f) = _run_both_paths(dtype, M, b, tol=0.0, max_iter=1)
    for status in (s_c, s_f):
        assert np.array_equal(status == nws.STATUS_SINGULAR, singular), (status, singular)
    assert np.array_equal(s_c, s_f)
    assert np.all(i_c == 1) and np.all(i_f == 1)
    assert np.all(x_c[singular] == 0.0)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [4, 5])
def test_newton_orders_four_and_five_nonfinite_jacobian(dtype, n):
    M = []
    for value in (np.nan, np.inf, -np.inf):
        m = np.eye(n)
        m[n - 1, 1] = value
        M.append(m)
    M = np.stack(M)
    b = np.ones((len(M), n))
    (x_c, s_c, i_c), (x_f, s_f, i_f) = _run_both_paths(dtype, M, b, tol=0.0, max_iter=1)
    assert np.all(s_c == nws.STATUS_NONFINITE) and np.array_equal(s_c, s_f)
    assert np.array_equal(i_c, i_f)


# ---------------------------------------------------------------------------
# Which body lu_factor takes, read from the bitcode of the native bodies.


def test_factor_body_table():
    """Each native bitcode file of this installation holds lu_factor_small for
    the entries of REGISTER_FACTORS and for no other.

    The dispatch tests a constant of each (element type, order) before it
    names lu_factor_small, so clang emits that function only where lu_factor
    calls it. The bitcode keeps symbol names as plain bytes, and no kernel is
    compiled, so this needs no device and does not depend on what the kernel
    optimizer does. The solves, which take the register body everywhere, show
    that the names are found."""
    directory = pathlib.Path(ti.__file__).resolve().parent / "_lib" / "runtime"
    files = {arch: directory / f"runtime_nw_{arch}.bc" for arch in REGISTER_FACTORS}
    files = {arch: path for arch, path in files.items() if path.exists()}
    assert set(files) & {"x64", "arm64"}, directory
    letters = {"f": "f32", "d": "f64"}

    def orders(function, data):
        pattern = rf"_ZN9nw_native{len(function)}{function}I([fd])Li(\d)E".encode()
        found = {"f32": set(), "f64": set()}
        for letter, order in re.findall(pattern, data):
            found[letters[letter.decode()]].add(int(order))
        return found

    for arch, path in files.items():
        data = path.read_bytes()
        assert orders("lu_solve_small", data) == {"f32": set(ORDERS), "f64": set(ORDERS)}, arch
        assert orders("lu_factor_small", data) == REGISTER_FACTORS[arch], arch


# ---------------------------------------------------------------------------
# CUDA: no local memory for the solve, and for the factor and the combined
# body where the factor is the register body.

_SMALL_LU_PTX_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import taichi as ti
    from taichi.nw import _lu
    from taichi.nw import solvers as nws

    dtype = getattr(ti, sys.argv[1])
    n = int(sys.argv[2])
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False, print_kernel_asm=True)
    count = 256
    np_dtype = np.float64 if dtype == ti.f64 else np.float32
    A = ti.Matrix.field(n, n, dtype, shape=count)
    b = ti.Vector.field(n, dtype, shape=count)
    x = ti.Vector.field(n, dtype, shape=count)
    y = ti.Vector.field(n, dtype, shape=count)
    status = ti.field(ti.i32, shape=count)
    fields = nws.LUFactorFields(n, dtype, count)
    rng = np.random.default_rng(5)
    A.from_numpy((rng.standard_normal((count, n, n)) + n * np.eye(n)).astype(np_dtype))
    b.from_numpy(rng.standard_normal((count, n)).astype(np_dtype))

    @ti.kernel
    def small_lu_factor_kernel():
        for i in A:
            fields.store(nws.lu_factor(A[i]), i)

    @ti.kernel
    def small_lu_solve_kernel():
        for i in b:
            x[i] = nws.lu_solve(fields.load(i), b[i])

    @ti.kernel
    def small_lu_combined_kernel():
        for i in b:
            s, v = _lu._factor_solve(A[i], b[i])
            status[i] = s
            y[i] = v

    small_lu_factor_kernel()
    small_lu_solve_kernel()
    small_lu_combined_kernel()
    assert (fields.status.to_numpy() == 0).all() and (status.to_numpy() == 0).all()
    np.testing.assert_allclose(y.to_numpy(), x.to_numpy(), rtol=1e-3 if dtype == ti.f32 else 1e-10, atol=1e-5)
    ti.reset()
    """
)


@pytest.mark.parametrize("dtype", ["f64", "f32"])
@pytest.mark.parametrize("n", [3, 5])
@pytest.mark.parametrize("unroll", [None, "0"])
def test_cuda_small_lu_has_no_local_depot(dtype, n, unroll, tmp_path):
    """Inlined (the default on CUDA), the register bodies of orders 3 and 5
    address every operand and temporary at constant indices: a kernel of the
    solve, and one of the factor or of the combined body where the factor is
    the register body, has no __local_depot and no local load or store.
    Every loop of the register bodies is marked for full unrolling, so this
    also holds with the pipeline's unrolling switch off
    (TI_NW_CUDA_LOOP_UNROLL=0). The general factor (order 5 in f32) may use
    local memory; which body is taken is test_factor_body_table's subject."""
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("CUDA not available")
    script = tmp_path / "small_lu_ptx.py"
    script.write_text(_SMALL_LU_PTX_SCRIPT)
    env = dict(os.environ)
    for name in (
        "TI_NW_CUDA_TARGET",
        "TI_NW_CUDA_LOOP_UNROLL",
        "TI_NW_CUDA_SLP",
        "TI_OFFLINE_CACHE_FILE_PATH",
        "TI_ARCH",
    ):
        env.pop(name, None)
    if unroll is not None:
        env["TI_NW_CUDA_LOOP_UNROLL"] = unroll
    result = subprocess.run(
        [sys.executable, str(script), dtype, str(n)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    modules = []
    for path in sorted(tmp_path.glob("taichi_kernel_nvptx_*.ptx")):
        modules.append(_ptx_definitions(path.read_bytes().rstrip(b"\0").decode()))
    # No kernel name contains another.
    for kernel in ("small_lu_factor_kernel", "small_lu_solve_kernel", "small_lu_combined_kernel"):
        found = [m for m in modules if any(kernel in name for name in m)]
        assert len(found) == 1, (kernel, [sorted(m) for m in modules])
        module = found[0]
        assert not any("nw_lu_" in name for name in module), sorted(module)
        if kernel != "small_lu_solve_kernel" and n not in REGISTER_FACTORS["cuda"][dtype]:
            continue
        text = "\n".join(module.values())
        assert "__local_depot" not in text, (kernel, text)
        assert not re.search(r"\b(ld|st)\.local\b", text), (kernel, text)
