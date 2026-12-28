# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.tensors.two_point_tangent_apply and its isotropic entry.

The reference builds the two-point tangent densely, as the 9x9 matrix

    A[3i + J, 3k + L] = delta_ik S[L, J]
                        + (F[i, M] F[k, N] (C[M, J, N, L] + C[M, J, L, N])) / 2

(the derivative of P = F S(E) with dE = sym(F^T dF)), and applies it to the
row-major 9-vector of grad_v. It is computed in float64 from the inputs as
rounded to the tested dtype. A tolerance is a multiple of the unit roundoff
times the same contraction taken over absolute values.
"""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _status
from taichi.nw import tensors as tt
from tests import test_utils

MANDEL_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_W = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_INDEX = {}
for _a, (_p, _q) in enumerate(MANDEL_PAIRS):
    _INDEX[(_p, _q)] = _INDEX[(_q, _p)] = _a

DTYPES = [ti.f64, ti.f32]
# Stages of the op: F^T grad_v (3 terms), the tangent (6 or 9 terms), the
# Mandel scalings and the final sum of 6 products.
_FACTOR = 64


def _np(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _u(dtype):
    return np.finfo(_np(dtype)).eps / 2


def _cast(a, dtype):
    """``a`` rounded to ``dtype`` and held in float64."""
    return np.asarray(a).astype(_np(dtype)).astype(np.float64)


def _check(result, expected, bound, dtype, factor=_FACTOR):
    assert result.shape == expected.shape
    err = np.abs(result.astype(np.float64) - expected)
    tol = factor * _u(dtype) * bound
    assert np.all(err <= tol), f"largest error over tolerance: {np.max(err - tol)}"


def _lift(C6):
    """Minor-symmetric C[i,j,k,l] = C6[a,b] / (s_a s_b) of a Mandel matrix."""
    C4 = np.empty(C6.shape[:-2] + (3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    a, b = _INDEX[(i, j)], _INDEX[(k, l)]
                    C4[..., i, j, k, l] = C6[..., a, b] / np.sqrt(_W[a] * _W[b])
    return C4


def _isotropic_t4(lam, mu):
    d = np.eye(3)
    return lam * np.einsum("ij,kl->ijkl", d, d) + mu * (np.einsum("ik,jl->ijkl", d, d) + np.einsum("il,jk->ijkl", d, d))


def _dense_tangent(F, S, C4):
    """The 9x9 two-point tangent A of each point (see the module docstring)."""
    n = F.shape[0]
    d = np.eye(3)
    A = np.einsum("ik,nLJ->niJkL", d, S)
    A = A + 0.5 * (np.einsum("niM,nkN,nMJNL->niJkL", F, F, C4) + np.einsum("niM,nkN,nMJLN->niJkL", F, F, C4))
    return A.reshape(n, 9, 9)


def _reference(F, S, C4, G):
    """``(dP, bound)``: the dense tangent applied to grad_v, and the same over absolute values."""
    n = F.shape[0]
    A = _dense_tangent(F, S, C4)
    A_abs = _dense_tangent(np.abs(F), np.abs(S), np.abs(C4))
    dP = (A @ G.reshape(n, 9, 1)).reshape(n, 3, 3)
    bound = (A_abs @ np.abs(G).reshape(n, 9, 1)).reshape(n, 3, 3)
    return dP, bound


def _field(dtype, shape, n):
    if len(shape) == 0:
        return ti.field(dtype, shape=n)
    if len(shape) == 1:
        return ti.Vector.field(shape[0], dtype, shape=n)
    return ti.Matrix.field(shape[0], shape[1], dtype, shape=n)


def _to_field(a, dtype):
    f = _field(dtype, a.shape[1:], a.shape[0])
    f.from_numpy(np.ascontiguousarray(a.astype(_np(dtype))))
    return f


def _apply(dtype, F, S, C, G):
    """``two_point_tangent_apply`` on row i of each input, in a parallel loop: ``(dP, status)``."""
    n = F.shape[0]
    fF, fS, fC, fG = (_to_field(a, dtype) for a in (F, S, C, G))
    out = ti.Matrix.field(3, 3, dtype, shape=n)
    status = ti.field(ti.i32, shape=n)

    @ti.kernel
    def run():
        for i in out:
            dP, st = tt.two_point_tangent_apply(fF[i], fS[i], fC[i], fG[i])
            out[i] = dP
            status[i] = st

    run()
    result = out.to_numpy()
    assert result.dtype == _np(dtype)
    return result, status.to_numpy()


def _apply_isotropic(dtype, F, S, lam, mu, G):
    n = F.shape[0]
    fF, fS, fl, fm, fG = (_to_field(a, dtype) for a in (F, S, lam, mu, G))
    out = ti.Matrix.field(3, 3, dtype, shape=n)
    status = ti.field(ti.i32, shape=n)

    @ti.kernel
    def run():
        for i in out:
            dP, st = tt.two_point_tangent_apply_isotropic(fF[i], fS[i], fl[i], fm[i], fG[i])
            out[i] = dP
            status[i] = st

    run()
    return out.to_numpy(), status.to_numpy()


def _random_state(rng, n, dtype):
    F = _cast(np.eye(3) + 0.3 * rng.standard_normal((n, 3, 3)), dtype)
    S = rng.standard_normal((n, 3, 3))
    S = _cast(S + S.transpose(0, 2, 1), dtype)
    G = _cast(rng.standard_normal((n, 3, 3)), dtype)
    return F, S, G


def test_status_codes_and_capabilities():
    # The module takes its codes from the shared list and defines none.
    assert tt.STATUS_OK is _status.STATUS_OK
    assert tt.STATUS_NONFINITE is _status.STATUS_NONFINITE
    assert (tt.STATUS_OK, tt.STATUS_NONFINITE) == (0, 2)
    assert tt.STATUS_SINGULAR is _status.STATUS_SINGULAR
    assert {name for name in dir(tt) if name.startswith("STATUS_")} == {
        "STATUS_OK",
        "STATUS_NONFINITE",
        "STATUS_SINGULAR",
    }
    assert ti.nw.CAPABILITIES_VERSION >= 23
    operations = ti.nw.capabilities()["operations"]
    for name in ("two_point_tangent_apply", "two_point_tangent_apply_isotropic"):
        assert name in tt.__all__
        assert operations["tensors." + name] == {
            "kind": "local",
            "dtypes": ("f32", "f64"),
            "archs": None,
            "derivative": False,
            "native": (False, True, "auto"),
            "native_archs": ("x64", "arm64", "cuda"),
            "tier": "provisional",
        }
        assert ti.nw.supports("tensors." + name, dtype=ti.f32, arch=ti.cuda)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mandel_matches_dense_two_point_tangent(dtype):
    rng = np.random.default_rng(1101)
    n = 32
    F, S, G = _random_state(rng, n, dtype)
    # No major symmetry: the Mandel matrix is used as given.
    C6 = _cast(rng.standard_normal((n, 6, 6)), dtype)
    got, status = _apply(dtype, F, S, C6, G)
    expected, bound = _reference(F, S, _lift(C6), G)
    _check(got, expected, bound, dtype)
    assert np.all(status == tt.STATUS_OK)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_t4_without_symmetry_matches_dense_two_point_tangent(dtype):
    rng = np.random.default_rng(1102)
    n = 32
    F, S, G = _random_state(rng, n, dtype)
    # A non-symmetric S is used as given, like a C without any symmetry.
    S = _cast(rng.standard_normal((n, 3, 3)), dtype)
    C9 = _cast(rng.standard_normal((n, 9, 9)), dtype)
    got, status = _apply(dtype, F, S, C9, G)
    expected, bound = _reference(F, S, C9.reshape(n, 3, 3, 3, 3), G)
    _check(got, expected, bound, dtype)
    assert np.all(status == tt.STATUS_OK)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mandel_and_t4_of_one_tangent_agree(dtype):
    rng = np.random.default_rng(1103)
    n = 16
    F, S, G = _random_state(rng, n, dtype)
    C6 = rng.standard_normal((n, 6, 6))
    C6 = _cast(C6 + C6.transpose(0, 2, 1), dtype)
    C4 = _lift(C6)
    got6, _ = _apply(dtype, F, S, C6, G)
    got9, _ = _apply(dtype, F, S, _cast(C4.reshape(n, 9, 9), dtype), G)
    _, bound = _reference(F, S, C4, G)
    _check(got6, got9.astype(np.float64), 2 * bound, dtype)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mandel_shear_scaling(dtype):
    # C = the symmetric identity (identity_mandel), F = I, S = 0 and
    # grad_v = e_0 (x) e_1: dE = sym(grad_v) has 1/2 in both shear entries
    # and so has dP. A Voigt-scaled reading of the 6x6 matrix would give 1 or 1/4.
    n = 3
    F = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    S = np.zeros((n, 3, 3))
    C6 = np.broadcast_to(np.eye(6), (n, 6, 6)).copy()
    G = np.zeros((n, 3, 3))
    for m, (p, q) in enumerate(((0, 1), (0, 2), (2, 1))):
        G[m, p, q] = 1.0
    got, status = _apply(dtype, F, S, C6, G)
    expected = 0.5 * (G + G.transpose(0, 2, 1))
    _check(got, expected, np.ones_like(expected), dtype, factor=4)
    assert np.all(status == tt.STATUS_OK)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_isotropic_matches_dense_and_mandel(dtype):
    rng = np.random.default_rng(1104)
    n = 32
    F, S, G = _random_state(rng, n, dtype)
    lam = _cast(rng.uniform(0.5, 2.0, n), dtype)
    mu = _cast(rng.uniform(0.2, 1.0, n), dtype)
    got, status = _apply_isotropic(dtype, F, S, lam, mu, G)
    C4 = np.stack([_isotropic_t4(lam[m], mu[m]) for m in range(n)])
    expected, bound = _reference(F, S, C4, G)
    _check(got, expected, bound, dtype)
    assert np.all(status == tt.STATUS_OK)
    # The same tangent as a Mandel matrix through the general entry.
    C6 = np.zeros((n, 6, 6))
    C6[:, :3, :3] = lam[:, None, None]
    C6 = C6 + 2.0 * mu[:, None, None] * np.eye(6)
    general, _ = _apply(dtype, F, S, _cast(C6, dtype), G)
    _check(got, general.astype(np.float64), 2 * bound, dtype)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_isotropic_takes_python_numbers(dtype):
    rng = np.random.default_rng(1105)
    n = 8
    F, S, G = _random_state(rng, n, dtype)
    lam, mu = 1.25, 0.75
    fF, fS, fG = (_to_field(a, dtype) for a in (F, S, G))
    out = ti.Matrix.field(3, 3, dtype, shape=n)

    @ti.kernel
    def run():
        for i in out:
            dP, _ = tt.two_point_tangent_apply_isotropic(fF[i], fS[i], lam, mu, fG[i])
            out[i] = dP

    run()
    C4 = np.broadcast_to(_isotropic_t4(lam, mu), (n, 3, 3, 3, 3))
    expected, bound = _reference(F, S, C4, G)
    _check(out.to_numpy(), expected, bound, dtype)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_zero_direction_and_reference_spin(dtype):
    rng = np.random.default_rng(1106)
    n = 8
    F, S, _ = _random_state(rng, n, dtype)
    C6 = _cast(rng.standard_normal((n, 6, 6)), dtype)
    # grad_v = 0: dP = 0 exactly.
    got, status = _apply(dtype, F, S, C6, np.zeros((n, 3, 3)))
    assert np.all(got == 0.0)
    assert np.all(status == tt.STATUS_OK)
    # F = I and a skew grad_v: dE = 0 exactly, so dP = grad_v S (no material part).
    W = rng.standard_normal((n, 3, 3))
    W = _cast(W - W.transpose(0, 2, 1), dtype)
    I = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    got, status = _apply(dtype, I, S, C6, W)
    _check(got, W @ S, np.abs(W) @ np.abs(S), dtype, factor=8)
    assert np.all(status == tt.STATUS_OK)
    got, _ = _apply_isotropic(dtype, I, S, np.full(n, 2.0), np.full(n, 1.0), W)
    _check(got, W @ S, np.abs(W) @ np.abs(S), dtype, factor=8)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_nonfinite_status_keeps_the_result(dtype):
    rng = np.random.default_rng(1107)
    n = 4
    F, S, G = _random_state(rng, n, dtype)
    G = G + 1.0  # every entry of grad_v nonzero
    C6 = _cast(rng.standard_normal((n, 6, 6)), dtype)
    big = 1e20 if dtype == ti.f32 else 1e200
    S[0, 0, 0] = np.nan  # reaches column 0 of dP
    G[1, 2, 2] = np.inf
    F[2] = big * np.eye(3)  # finite input, F^T grad_v overflows
    G[2] = big * np.abs(G[2])
    got, status = _apply(dtype, F, S, C6, G)
    assert list(status[:3]) == [tt.STATUS_NONFINITE] * 3
    assert status[3] == tt.STATUS_OK
    # Nothing is zeroed or clamped: the NaN reaches column 0 only through
    # grad_v S, and the other columns of that point are the computed values.
    assert np.all(np.isnan(got[0, :, 0]))
    assert np.all(np.isfinite(got[0, :, 1:]))
    assert not np.all(np.isfinite(got[1]))
    assert not np.all(np.isfinite(got[2]))
    lam = np.ones(n)
    mu = np.ones(n)
    got, status = _apply_isotropic(dtype, F, S, lam, mu, G)
    assert list(status) == [tt.STATUS_NONFINITE] * 3 + [tt.STATUS_OK]


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_matrix_free_product_over_quadrature_points(dtype):
    # The matrix-free tangent product of a finite-element mesh: per element
    # and quadrature point, grad_v = sum_a v[conn[e, a]] (x) g[e, q, a] from
    # the nodal direction, dP from the stored F, S and C, and the nodal
    # forces w dP g[e, q, a] scattered back. Compared with K v for K
    # assembled densely from the 9x9 tangent of each point.
    rng = np.random.default_rng(1108)
    n_el, n_qp, n_en, n_nodes = 5, 2, 8, 20
    conn = np.stack([rng.permutation(n_nodes)[:n_en] for _ in range(n_el)]).astype(np.int32)
    g = _cast(rng.standard_normal((n_el, n_qp, n_en, 3)), dtype)
    w = _cast(rng.uniform(0.5, 1.0, (n_el, n_qp)), dtype)
    F, S, _ = _random_state(rng, n_el * n_qp, dtype)
    C6 = rng.standard_normal((n_el * n_qp, 6, 6))
    C6 = _cast(C6 + C6.transpose(0, 2, 1), dtype)
    v = _cast(rng.standard_normal((n_nodes, 3)), dtype)

    f_conn = ti.field(ti.i32, shape=(n_el, n_en))
    f_conn.from_numpy(conn)
    f_g = ti.Vector.field(3, dtype, shape=(n_el, n_qp, n_en))
    f_g.from_numpy(g.astype(_np(dtype)))
    f_w = ti.field(dtype, shape=(n_el, n_qp))
    f_w.from_numpy(w.astype(_np(dtype)))
    f_F = ti.Matrix.field(3, 3, dtype, shape=(n_el, n_qp))
    f_F.from_numpy(F.reshape(n_el, n_qp, 3, 3).astype(_np(dtype)))
    f_S = ti.Matrix.field(3, 3, dtype, shape=(n_el, n_qp))
    f_S.from_numpy(S.reshape(n_el, n_qp, 3, 3).astype(_np(dtype)))
    f_C = tt.T4_6(dtype).field(shape=(n_el, n_qp))
    f_C.from_numpy(C6.reshape(n_el, n_qp, 6, 6).astype(_np(dtype)))
    f_v = ti.Vector.field(3, dtype, shape=n_nodes)
    f_v.from_numpy(v.astype(_np(dtype)))
    f_out = ti.Vector.field(3, dtype, shape=n_nodes)
    f_status = ti.field(ti.i32, shape=())

    @ti.kernel
    def matvec():
        for e, q in f_w:
            G = ti.Matrix.zero(dtype, 3, 3)
            for a in ti.static(range(n_en)):
                G += f_v[f_conn[e, a]].outer_product(f_g[e, q, a])
            dP, st = tt.two_point_tangent_apply(f_F[e, q], f_S[e, q], f_C[e, q], G)
            # Statuses carry no severity order: count the points that failed.
            if st != tt.STATUS_OK:
                ti.atomic_add(f_status[None], 1)
            for a in ti.static(range(n_en)):
                f_out[f_conn[e, a]] += f_w[e, q] * (dP @ f_g[e, q, a])

    matvec()
    assert f_status[None] == 0

    A = _dense_tangent(F, S, _lift(C6)).reshape(n_el, n_qp, 3, 3, 3, 3)
    A_abs = _dense_tangent(np.abs(F), np.abs(S), np.abs(_lift(C6))).reshape(n_el, n_qp, 3, 3, 3, 3)
    K = np.zeros((n_nodes, 3, n_nodes, 3))
    K_abs = np.zeros_like(K)
    for e in range(n_el):
        for q in range(n_qp):
            for a in range(n_en):
                for b in range(n_en):
                    ga, gb = g[e, q, a], g[e, q, b]
                    K[conn[e, a], :, conn[e, b], :] += w[e, q] * np.einsum("J,iJkL,L->ik", ga, A[e, q], gb)
                    K_abs[conn[e, a], :, conn[e, b], :] += w[e, q] * np.einsum(
                        "J,iJkL,L->ik", np.abs(ga), A_abs[e, q], np.abs(gb)
                    )
    expected = np.einsum("aibk,bk->ai", K, v)
    bound = np.einsum("aibk,bk->ai", K_abs, np.abs(v))
    _check(f_out.to_numpy(), expected, bound, dtype, factor=4 * _FACTOR)


def _error_kernel(fn, fields):
    """A kernel that passes each field of ``fields`` read at ``[None]`` to ``fn``."""
    if len(fields) == 4:
        f0, f1, f2, f3 = fields

        @ti.kernel
        def run4():
            fn(f0[None], f1[None], f2[None], f3[None])

        return run4
    f0, f1, f2, f3, f4 = fields

    @ti.kernel
    def run5():
        fn(f0[None], f1[None], f2[None], f3[None], f4[None])

    return run5


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
def test_operand_errors():
    M = ti.Matrix.field(3, 3, ti.f64, shape=())
    M32 = ti.Matrix.field(3, 3, ti.f32, shape=())
    C6 = tt.T4_6(ti.f64).field(shape=())
    C6_32 = tt.T4_6(ti.f32).field(shape=())
    v6 = tt.SymT2(ti.f64).field(shape=())
    s = ti.field(ti.f64, shape=())
    s32 = ti.field(ti.f32, shape=())
    si = ti.field(ti.i32, shape=())
    v3 = ti.Vector.field(3, ti.f64, shape=())
    Mi = ti.Matrix.field(3, 3, ti.i32, shape=())
    apply = tt.two_point_tangent_apply
    iso = tt.two_point_tangent_apply_isotropic
    cases = [
        (apply, (M, M, M, M), r"two_point_tangent_apply: C must be a \(6, 6\) or \(9, 9\) tensor"),
        (apply, (M, M, v6, M), r"two_point_tangent_apply: C must be"),
        (apply, (v3, M, C6, M), r"two_point_tangent_apply: F must be a \(3, 3\) tensor"),
        (apply, (M, M, C6, v3), r"two_point_tangent_apply: grad_v must be a \(3, 3\) tensor"),
        (apply, (M, M, C6_32, M), "two_point_tangent_apply: operands mix element types"),
        (apply, (M32, M, C6, M), "two_point_tangent_apply: operands mix element types"),
        (apply, (Mi, Mi, C6, Mi), "two_point_tangent_apply supports f32 and f64"),
        (iso, (M, M, s32, s, M), "two_point_tangent_apply_isotropic: operands mix element types"),
        (iso, (M, M, s, si, M), "two_point_tangent_apply_isotropic: operands mix element types"),
        (iso, (M, M, v3, s, M), "two_point_tangent_apply_isotropic: lam must be a scalar"),
        (iso, (M, v3, s, s, M), r"two_point_tangent_apply_isotropic: S must be a \(3, 3\) tensor"),
    ]
    for fn, fields, message in cases:
        kernel = _error_kernel(fn, fields)
        with pytest.raises(ti.TaichiTypeError, match=message):
            kernel()

    @ti.kernel
    def bool_modulus():
        tt.two_point_tangent_apply_isotropic(M[None], M[None], True, 1.0, M[None])

    with pytest.raises(ti.TaichiTypeError, match="lam must be a scalar"):
        bool_modulus()
