# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Tangent condensation (ti.nw.solvers.condense_tangent, condense_tangent_apply).

The reference never forms ``A - B J^{-1} D``: for each input direction e_j it
solves the coupled linear system ``J x + D e = 0, e = e_j`` densely in
NumPy float64 (the internal unknown eliminated by the full solve) and takes
``s = B x + A e``. The kernel-level test differentiates a closed-form
implicit state by central differences.
"""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import solvers as nws
from tests import test_utils

NATIVE_ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f64, ti.f32]
# (n internal unknowns, m outputs, k inputs)
SHAPES = [(1, 1, 1), (2, 3, 1), (3, 6, 6), (6, 6, 6), (4, 2, 9), (9, 9, 9)]


def _np_dtype(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _eps(dtype):
    return float(np.finfo(_np_dtype(dtype)).eps)


def _well_conditioned(rng, n, cond):
    q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (q1 * np.logspace(0.0, np.log10(cond), n)) @ q2.T


def _eliminated(J, A, B, D):
    """ds/de of s = B x + A e under J x + D e = 0, column by column from the full coupled system."""
    n, k = D.shape
    m = A.shape[0]
    K = np.zeros((n + k, n + k))
    K[:n, :n] = J
    K[:n, n:] = D
    K[n:, n:] = np.eye(k)
    C = np.empty((m, k))
    for j in range(k):
        rhs = np.zeros(n + k)
        rhs[n + j] = 1.0
        sol = np.linalg.solve(K, rhs)
        C[:, j] = B @ sol[:n] + A @ sol[n:]
    return C


def _run(dtype, J, A, B, D, V):
    """Factor each J and condense in one kernel; returns C, its status, (A - B J^-1 D) v and its status."""
    count, n = J.shape[0], J.shape[1]
    m, k = A.shape[1], A.shape[2]
    npdt = _np_dtype(dtype)
    Jf = ti.Matrix.field(n, n, dtype, shape=count)
    Af = ti.Matrix.field(m, k, dtype, shape=count)
    Bf = ti.Matrix.field(m, n, dtype, shape=count)
    Df = ti.Matrix.field(n, k, dtype, shape=count)
    Vf = ti.Vector.field(k, dtype, shape=count)
    Cf = ti.Matrix.field(m, k, dtype, shape=count)
    Yf = ti.Vector.field(m, dtype, shape=count)
    sf = ti.field(ti.i32, shape=count)
    s2f = ti.field(ti.i32, shape=count)
    for field, value in ((Jf, J), (Af, A), (Bf, B), (Df, D), (Vf, V)):
        field.from_numpy(value.astype(npdt))

    @ti.kernel
    def run():
        for p in Jf:
            fac = nws.lu_factor(Jf[p])
            C, status = nws.condense_tangent(Af[p], Bf[p], fac, Df[p])
            y, status_apply = nws.condense_tangent_apply(Af[p], Bf[p], fac, Df[p], Vf[p])
            Cf[p] = C
            sf[p] = status
            Yf[p] = y
            s2f[p] = status_apply

    run()
    # keep_dims: a one-column matrix field exports as (count, m, 1), not (count, m),
    # which would broadcast against the (m, 1) reference into an m x m difference.
    return (
        Cf.to_numpy(keep_dims=True).astype(np.float64),
        sf.to_numpy(),
        Yf.to_numpy().astype(np.float64),
        s2f.to_numpy(),
    )


def _blocks(rng, count, n, m, k, dtype):
    npdt = _np_dtype(dtype)

    def rounded(a):
        return a.astype(npdt).astype(np.float64)

    J = rounded(np.stack([_well_conditioned(rng, n, 10.0) for _ in range(count)]))
    A = rounded(rng.standard_normal((count, m, k)))
    B = rounded(rng.standard_normal((count, m, n)))
    D = rounded(rng.standard_normal((count, n, k)))
    V = rounded(rng.standard_normal((count, k)))
    return J, A, B, D, V


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,m,k", SHAPES)
def test_matches_elimination_of_the_coupled_system(dtype, n, m, k):
    rng = np.random.default_rng(100 * n + 10 * m + k)
    count = 8
    J, A, B, D, V = _blocks(rng, count, n, m, k, dtype)
    C, status, y, status_apply = _run(dtype, J, A, B, D, V)
    assert np.all(status == nws.STATUS_OK) and np.all(status_apply == nws.STATUS_OK)
    eps = _eps(dtype)
    assert C.shape == (count, m, k), C.shape
    for p in range(count):
        ref = _eliminated(J[p], A[p], B[p], D[p])
        Z = np.linalg.solve(J[p], D[p])
        cond = np.linalg.cond(J[p])
        # Rounding of the solve grows with n and cond(J); the products add m n terms of |B| |Z|.
        scale = np.abs(A[p]).max() + n * np.abs(B[p]).max() * np.abs(Z).max()
        bound = 64 * (n + 2) * eps * cond * scale
        assert np.abs(C[p] - ref).max() <= bound, (p, np.abs(C[p] - ref).max(), bound)
        y_ref = ref @ V[p]
        y_bound = bound * k * max(1.0, np.abs(V[p]).max())
        assert np.abs(y[p] - y_ref).max() <= y_bound, (p, np.abs(y[p] - y_ref).max(), y_bound)


def _check_failed_factors(dtype):
    n, m, k = 3, 2, 3
    rng = np.random.default_rng(5)
    J, A, B, D, V = _blocks(rng, 3, n, m, k, dtype)
    J[0, 2] = J[0, 0]  # two equal rows: zero pivot
    J[1, 1, 2] = np.nan
    J[2, 0, 0] = np.inf
    C, status, y, status_apply = _run(dtype, J, A, B, D, V)
    # The factor's zero pivot (1) is returned as the shared STATUS_SINGULAR (19).
    assert nws.STATUS_SINGULAR == 19
    assert status[0] == nws.STATUS_SINGULAR and status_apply[0] == nws.STATUS_SINGULAR
    assert status[1] == nws.STATUS_NONFINITE and status[2] == nws.STATUS_NONFINITE
    assert np.array_equal(status, status_apply)
    # A failed factor gives zeros, never A alone and never NaN.
    assert np.all(C == 0.0)
    assert np.all(y == 0.0)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_failed_factor_gives_zeros_fast_math(dtype):
    _check_failed_factors(dtype)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_failed_factor_gives_zeros_strict(dtype):
    _check_failed_factors(dtype)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_stored_factor_across_kernels(dtype):
    # The factor is stored by one kernel and used by the next, as a consumer that
    # factors in its Newton kernel and asks for the tangent in another one does.
    n, m, k = 6, 6, 6
    count = 4
    rng = np.random.default_rng(6)
    J, A, B, D, V = _blocks(rng, count, n, m, k, dtype)
    C_one, _, y_one, _ = _run(dtype, J, A, B, D, V)
    npdt = _np_dtype(dtype)
    store = nws.LUFactorFields(n, dtype, count + 1)
    Jf = ti.Matrix.field(n, n, dtype, shape=count)
    Af = ti.Matrix.field(m, k, dtype, shape=count + 1)
    Bf = ti.Matrix.field(m, n, dtype, shape=count + 1)
    Df = ti.Matrix.field(n, k, dtype, shape=count + 1)
    Vf = ti.Vector.field(k, dtype, shape=count + 1)
    Cf = ti.Matrix.field(m, k, dtype, shape=count + 1)
    Yf = ti.Vector.field(m, dtype, shape=count + 1)
    sf = ti.field(ti.i32, shape=count + 1)
    Jf.from_numpy(J.astype(npdt))
    for field, value in ((Af, A), (Bf, B), (Df, D), (Vf, V)):
        padded = np.concatenate([value, value[:1]])
        field.from_numpy(padded.astype(npdt))

    @ti.kernel
    def factor():
        for p in Jf:
            store.store(nws.lu_factor(Jf[p]), p)

    @ti.kernel
    def tangent():
        # Slot `count` is never stored: its status is STATUS_UNINITIALIZED.
        for p in sf:
            fac = store.load(p)
            C, status = nws.condense_tangent(Af[p], Bf[p], fac, Df[p])
            y, _ = nws.condense_tangent_apply(Af[p], Bf[p], fac, Df[p], Vf[p])
            Cf[p] = C
            Yf[p] = y
            sf[p] = status

    factor()
    tangent()
    status = sf.to_numpy()
    C = Cf.to_numpy().astype(np.float64)
    y = Yf.to_numpy().astype(np.float64)
    assert np.all(status[:count] == nws.STATUS_OK)
    assert status[count] == nws.STATUS_UNINITIALIZED
    assert np.all(C[count] == 0.0) and np.all(y[count] == 0.0)
    eps = _eps(dtype)
    assert np.abs(C[:count] - C_one).max() <= 4 * eps * np.abs(C_one).max()
    assert np.abs(y[:count] - y_one).max() <= 4 * eps * np.abs(y_one).max()


# ---------------------------------------------------------------------------
# Kernel-level use with local_newton: R(x, e) = Q phi(x) - G e, phi_i = x_i^3 + x_i,
# output s(x, e) = [x0 x1 + e0 e2, x0^2 + x1 e1]. The root has a closed form
# (Cardano on t = Q^{-1} G e), so ds/de has an independent central-difference
# reference.

_Q = np.array([[2.0, 0.5], [-0.5, 1.0]])
_G = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, -0.25]])


def _closed_form_state(e):
    t = np.linalg.solve(_Q, _G @ e)
    root = np.sqrt(t * t / 4.0 + 1.0 / 27.0)
    return np.cbrt(t / 2.0 + root) + np.cbrt(t / 2.0 - root)


def _output(x, e):
    return np.array([x[0] * x[1] + e[0] * e[2], x[0] * x[0] + x[1] * e[1]])


def _fd_tangent(e, h=1e-5):
    C = np.empty((2, 3))
    for j in range(3):
        d = np.zeros(3)
        d[j] = h
        C[:, j] = (_output(_closed_form_state(e + d), e + d) - _output(_closed_form_state(e - d), e - d)) / (2 * h)
    return C


def _implicit_law(dtype):
    @ti.func
    def residual(x, params: ti.template()):
        Q = ti.Matrix([[2.0, 0.5], [-0.5, 1.0]], dt=dtype)
        G = ti.Matrix([[1.0, 0.0, 0.5], [0.0, 1.0, -0.25]], dt=dtype)
        return Q @ (x * x * x + x) - G @ params

    @ti.func
    def jacobian(x, params: ti.template()):
        three = ti.cast(3.0, dtype)
        one = ti.cast(1.0, dtype)
        Q = ti.Matrix([[2.0, 0.5], [-0.5, 1.0]], dt=dtype)
        J = Q
        for i in ti.static(range(2)):
            for j in ti.static(range(2)):
                J[i, j] = Q[i, j] * (three * x[j] * x[j] + one)
        return J

    return residual, jacobian


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_implicit_tangent_per_point_matches_differences(dtype):
    _check_implicit_tangent(dtype)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
def test_implicit_tangent_per_point_f32_fast_math():
    _check_implicit_tangent(ti.f32)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
def test_implicit_tangent_per_point_f32_strict():
    _check_implicit_tangent(ti.f32)


def _check_implicit_tangent(dtype):
    rng = np.random.default_rng(7)
    count = 32
    npdt = _np_dtype(dtype)
    e = rng.uniform(-1.0, 1.0, (count, 3)).astype(npdt).astype(np.float64)
    v = rng.standard_normal((count, 3)).astype(npdt).astype(np.float64)
    tol = 1e-12 if dtype == ti.f64 else 1e-5
    residual, jacobian = _implicit_law(dtype)
    ef = ti.Vector.field(3, dtype, shape=count)
    vf = ti.Vector.field(3, dtype, shape=count)
    Cf = ti.Matrix.field(2, 3, dtype, shape=count)
    yf = ti.Vector.field(2, dtype, shape=count)
    sf = ti.Vector.field(3, ti.i32, shape=count)
    ef.from_numpy(e.astype(npdt))
    vf.from_numpy(v.astype(npdt))

    @ti.kernel
    def run():
        for p in ef:
            ep = ef[p]
            seed = ti.Vector([0.0, 0.0], dt=dtype)
            x, rho, status, iters, fac = nws.local_newton(
                seed, ep, residual, jacobian, tol=tol, max_iter=50, return_factor=True
            )
            zero = ti.cast(0.0, dtype)
            two = ti.cast(2.0, dtype)
            A = ti.Matrix([[ep[2], zero, ep[0]], [zero, x[1], zero]], dt=dtype)
            B = ti.Matrix([[x[1], x[0]], [two * x[0], ep[1]]], dt=dtype)
            D = -ti.Matrix([[1.0, 0.0, 0.5], [0.0, 1.0, -0.25]], dt=dtype)
            C, cs = nws.condense_tangent(A, B, fac, D)
            y, ys = nws.condense_tangent_apply(A, B, fac, D, vf[p])
            Cf[p] = C
            yf[p] = y
            sf[p] = ti.Vector([status, cs, ys])

    run()
    status = sf.to_numpy()
    assert np.all(status == nws.STATUS_OK), status
    C = Cf.to_numpy().astype(np.float64)
    y = yf.to_numpy().astype(np.float64)
    rel = 1e-7 if dtype == ti.f64 else 2e-3
    for p in range(count):
        ref = _fd_tangent(e[p])
        scale = np.abs(ref).max()
        assert np.abs(C[p] - ref).max() <= rel * scale, (p, np.abs(C[p] - ref).max(), scale)
        y_ref = ref @ v[p]
        assert np.abs(y[p] - y_ref).max() <= rel * scale * np.abs(v[p]).sum(), p


# ---------------------------------------------------------------------------
# Operands


@test_utils.test(arch=NATIVE_ARCHS)
def test_rejects_bad_operands():
    J = ti.Matrix.field(3, 3, ti.f64, shape=())
    A = ti.Matrix.field(2, 4, ti.f64, shape=())
    A32 = ti.Matrix.field(2, 4, ti.f32, shape=())
    B = ti.Matrix.field(2, 3, ti.f64, shape=())
    B_bad = ti.Matrix.field(2, 2, ti.f64, shape=())
    D = ti.Matrix.field(3, 4, ti.f64, shape=())
    D_bad = ti.Matrix.field(2, 4, ti.f64, shape=())
    A10 = ti.Matrix.field(2, 10, ti.f64, shape=())
    D10 = ti.Matrix.field(3, 10, ti.f64, shape=())
    v3 = ti.Vector.field(3, ti.f64, shape=())
    v10 = ti.Vector.field(10, ti.f64, shape=())
    out = ti.Vector.field(2, ti.f64, shape=())

    @ti.kernel
    def not_a_factor():
        nws.condense_tangent(A[None], B[None], J[None], D[None])

    @ti.kernel
    def wrong_b():
        nws.condense_tangent(A[None], B_bad[None], nws.lu_factor(J[None]), D[None])

    @ti.kernel
    def wrong_d():
        nws.condense_tangent(A[None], B[None], nws.lu_factor(J[None]), D_bad[None])

    @ti.kernel
    def wrong_dtype():
        nws.condense_tangent(A32[None], B[None], nws.lu_factor(J[None]), D[None])

    @ti.kernel
    def too_many_columns():
        nws.condense_tangent(A10[None], B[None], nws.lu_factor(J[None]), D10[None])

    @ti.kernel
    def wrong_direction():
        nws.condense_tangent_apply(A[None], B[None], nws.lu_factor(J[None]), D[None], v3[None])

    @ti.kernel
    def apply_many_columns():
        # The apply form has no limit on k.
        y, _ = nws.condense_tangent_apply(A10[None], B[None], nws.lu_factor(J[None]), D10[None], v10[None])
        out[None] = y

    with pytest.raises(ti.TaichiTypeError, match="needs an LUFactor"):
        not_a_factor()
    with pytest.raises(ti.TaichiTypeError, match="B must be a m x 3 matrix"):
        wrong_b()
    with pytest.raises(ti.TaichiTypeError, match="D must be a 3 x k matrix"):
        wrong_d()
    with pytest.raises(ti.TaichiTypeError, match="A must be a 2 x 4 matrix of f64"):
        wrong_dtype()
    with pytest.raises(ti.TaichiTypeError, match="1 to 9 columns"):
        too_many_columns()
    with pytest.raises(ti.TaichiTypeError, match="v must be a 4-vector"):
        wrong_direction()
    J.from_numpy(np.eye(3))
    apply_many_columns()
    assert np.all(out.to_numpy() == 0.0)
