# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.elements: isoparametric map, gather and gradient, force accumulation and scatter.

References are computed from the inputs as rounded to the tested dtype, in
float64 or exactly in rational arithmetic, through forms independent of the
operations: numpy's determinant and inverse of ``J = X^T dN_dxi`` (no shift
of the origin, no cofactors), Gauss-Jordan elimination on fractions, and
dense operators built entry by entry and contracted. A tolerance is a
multiple of the machine epsilon of the dtype times the scale of the
quantity, and times the condition number of ``J`` where its inverse enters.
"""

from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

import taichi as ti
from taichi.nw import elements as el
from tests import test_utils

DTYPES = [ti.f64, ti.f32]

# HEX8 reference corners, counter-clockwise at zeta = -1, then at zeta = +1.
_HEX8 = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ]
)
_G = 1.0 / np.sqrt(3.0)
# 2x2x2 Gauss points (weights 1) and the points (+-1/2)^3, where every
# trilinear shape gradient is a short dyadic fraction, exact in f32 and f64.
HEX8_GAUSS = [(x, y, z) for z in (-_G, _G) for y in (-_G, _G) for x in (-_G, _G)]
HEX8_HALF = [(x, y, z) for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)]
# TET4: N = (1 - xi - eta - zeta, xi, eta, zeta), one point, weight 1/6.
TET4_DN = np.array([[[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
TET4_W = np.array([1.0 / 6.0])
_SHEAR = np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.1], [0.0, 0.0, 1.0]])


def _np(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _eps(dtype):
    return float(np.finfo(_np(dtype)).eps)


def _key(dtype):
    return "f64" if dtype == ti.f64 else "f32"


def _cast(a, dtype):
    """``a`` rounded to ``dtype`` and held in float64."""
    return np.asarray(a, dtype=np.float64).astype(_np(dtype)).astype(np.float64)


def _assert_close(result, expected, tol):
    result = np.asarray(result, dtype=np.float64)
    assert result.shape == np.shape(expected)
    err = np.abs(result - expected)
    assert np.all(err <= tol), f"largest error over tolerance: {np.max(err - tol)}"


def _hex8_dN(points):
    """``dN[q, a, k] = dN_a / dxi_k`` of the trilinear HEX8 at ``points``."""
    dN = np.empty((len(points), 8, 3))
    for q, (x, y, z) in enumerate(points):
        for a, (xa, ya, za) in enumerate(_HEX8):
            fx, fy, fz = 1.0 + x * xa, 1.0 + y * ya, 1.0 + z * za
            dN[q, a] = [xa * fy * fz / 8.0, ya * fx * fz / 8.0, za * fx * fy / 8.0]
    return dN


KINDS = ("tet4", "hex8", "tet10", "hex20")
NODE_COUNTS = (4, 8, 10, 20)
_TET = np.vstack((np.zeros(3), np.eye(3)))
_TET_EDGES = list(combinations(range(4), 2))
_HEX_EDGES = [(i, j) for i, j in combinations(range(8), 2) if np.count_nonzero(_HEX8[i] != _HEX8[j]) == 1]


def _reference_nodes(kind):
    corners = _TET if kind.startswith("tet") else _HEX8
    if kind in ("tet4", "hex8"):
        return corners
    edges = _TET_EDGES if kind == "tet10" else _HEX_EDGES
    return np.vstack((corners, [(corners[i] + corners[j]) / 2 for i, j in edges]))


def _tet10_dN():
    # Four symmetric barycentric points, each a permutation of (a, b, b, b).
    b = (5 - np.sqrt(5)) / 20
    bary = b + (1 - 4*b) * np.eye(4)
    grad = TET4_DN[0]
    rows = []
    for L in bary:
        vertices = (4*L[:, None] - 1) * grad
        edges = [4 * (L[i]*grad[j] + L[j]*grad[i]) for i, j in _TET_EDGES]
        rows.append(np.vstack((vertices, edges)))
    return np.array(rows)


def _hex20_dN(points):
    nodes = _reference_nodes("hex20")
    dN = np.empty((len(points), 20, 3))
    for q, point in enumerate(points):
        for a, signs in enumerate(nodes):
            factors = 1 + signs * point
            slopes = signs.copy()
            if a >= 8:
                axis = np.flatnonzero(signs == 0)[0]
                factors[axis] = 1 - point[axis]**2
                slopes[axis] = -2 * point[axis]
            for k in range(3):
                derivative = slopes[k] * np.prod(np.delete(factors, k))
                if a < 8:
                    dN[q, a, k] = (derivative * (signs @ point - 2) + signs[k] * np.prod(factors)) / 8
                else:
                    dN[q, a, k] = derivative / 4
    return dN


def _tables(kind):
    if kind == "tet10":
        return _tet10_dN(), np.full(4, 1/24)
    if kind == "hex20":
        return _hex20_dN(HEX8_GAUSS), np.ones(8)
    if kind == "hex8":
        return _hex8_dN(HEX8_GAUSS), np.ones(8)
    return TET4_DN.copy(), TET4_W.copy()


def _distorted(kind, rng):
    """Nodal coordinates of a distorted, positively oriented element away from the origin."""
    if kind in ("tet10", "hex20"):
        nodes = _reference_nodes(kind)
        return nodes @ _SHEAR.T + rng.uniform(-0.025, 0.025, nodes.shape) + rng.uniform(-1, 1, 3)
    if kind == "hex8":
        X = (_HEX8 * [0.5, 0.65, 0.4]) @ _SHEAR.T + rng.uniform(-0.06, 0.06, (8, 3))
        return X + rng.uniform(-1.0, 1.0, 3)
    while True:
        X = rng.standard_normal((4, 3))
        J = (X[1:] - X[0]).T
        if abs(np.linalg.det(J)) > 0.2 * np.prod(np.linalg.norm(J, axis=0)):
            break
    if np.linalg.det(J) < 0:
        X[[1, 2]] = X[[2, 1]]
    return X


def _exact_inverse(A):
    """Inverse and determinant of a 3x3 matrix of fractions by Gauss-Jordan elimination."""
    n = len(A)
    M = [list(row) + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(A)]
    det = Fraction(1)
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        if p != c:
            M[c], M[p] = M[p], M[c]
            det = -det
        det *= M[c][c]
        pivot = M[c][c]
        M[c] = [v / pivot for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [vr - f * vc for vr, vc in zip(M[r], M[c])]
    return [row[n:] for row in M], det


def _exact_map(X, dN):
    """``(J, detJ, dN_dX)`` of ``J = X^T dN`` in exact rational arithmetic, as float64 arrays."""
    Xf = [[Fraction(float(v)) for v in row] for row in X]
    Df = [[Fraction(float(v)) for v in row] for row in dN]
    n = len(Xf)
    J = [[sum((Xf[a][i] * Df[a][k] for a in range(n)), Fraction(0)) for k in range(3)] for i in range(3)]
    inv, det = _exact_inverse(J)
    G = [[sum((Df[a][k] * inv[k][j] for k in range(3)), Fraction(0)) for j in range(3)] for a in range(n)]
    return (
        np.array([[float(v) for v in row] for row in J]),
        float(det),
        np.array([[float(v) for v in row] for row in G]),
    )


def _run_map(dtype, Xs, dN, rtol=None, runtime_rtol=False):
    """isoparametric_map for every element of ``Xs`` (M, n, 3) at every point of ``dN`` (nq, n, 3)."""
    M, n, _ = Xs.shape
    nq = dN.shape[0]
    X = ti.Matrix.field(n, 3, dtype, shape=M)
    X.from_numpy(np.ascontiguousarray(Xs.astype(_np(dtype))))
    D = ti.Matrix.field(n, 3, dtype, shape=nq)
    D.from_numpy(np.ascontiguousarray(dN.astype(_np(dtype))))
    det = ti.field(dtype, shape=(M, nq))
    G = ti.Matrix.field(n, 3, dtype, shape=(M, nq))
    st = ti.field(ti.i32, shape=(M, nq))
    tol = ti.field(dtype, shape=())

    if runtime_rtol:
        tol[None] = rtol

        @ti.kernel
        def run():
            for e in range(M):
                for q in ti.static(range(nq)):
                    d, g, s = el.isoparametric_map(X[e], D[q], tol[None])
                    det[e, q] = d
                    G[e, q] = g
                    st[e, q] = s

    else:

        @ti.kernel
        def run():
            for e in range(M):
                for q in ti.static(range(nq)):
                    d, g, s = el.isoparametric_map(X[e], D[q], rtol)
                    det[e, q] = d
                    G[e, q] = g
                    st[e, q] = s

    run()
    return det.to_numpy().astype(np.float64), G.to_numpy().astype(np.float64), st.to_numpy()


# --- isoparametric_map ---------------------------------------------------------------------------


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", KINDS)
def test_reference_element_map(dtype, kind):
    dN, _ = _tables(kind)
    Dr = _cast(dN, dtype)
    eps = _eps(dtype)
    _assert_close(Dr.sum(axis=1), np.zeros((len(dN), 3)), 8 * eps * np.abs(Dr).sum(axis=1))
    nodes = _reference_nodes(kind)
    geometries = np.stack([nodes, nodes * [-1, 1, 1], nodes * [1, 1, 0]])
    det, grad, status = _run_map(dtype, geometries, dN)
    for e, (code, value) in enumerate(((el.STATUS_OK, 1), (el.STATUS_INVERTED, -1), (el.STATUS_SINGULAR, 0))):
        assert np.all(status[e] == code)
        _assert_close(det[e], np.full(len(dN), value), 32 * eps * abs(value))
    assert np.all(grad[2] == 0)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", KINDS)
def test_map_matches_numpy_determinant_and_inverse(dtype, kind):
    rng = np.random.default_rng(401 if kind == "hex8" else 402)
    dN, _ = _tables(kind)
    Xs = np.stack([_distorted(kind, rng) for _ in range(16)])
    det, G, st = _run_map(dtype, Xs, dN)
    assert np.all(st == el.STATUS_OK)
    Xr, Dr = _cast(Xs, dtype), _cast(dN, dtype)
    eps = _eps(dtype)
    for e in range(Xs.shape[0]):
        for q in range(dN.shape[0]):
            J = Xr[e].T @ Dr[q]
            cond = np.linalg.cond(J)
            scale = np.prod(np.linalg.norm(J, axis=0))
            assert abs(det[e, q] - np.linalg.det(J)) <= 128 * eps * scale
            G_ref = Dr[q] @ np.linalg.inv(J)
            _assert_close(G[e, q], G_ref, 128 * eps * cond * np.max(np.abs(G_ref)))
            # The gradients reproduce the coordinates: sum_a (X_a - X_0) (x) dN_dX[a] = I.
            rel = Xr[e] - Xr[e][0]
            _assert_close(rel.T @ G[e, q], np.eye(3), 256 * eps * cond * (np.abs(rel).T @ np.abs(G_ref)))


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_map_micron_element_far_from_origin(dtype):
    """A 2 um distorted HEX8 at millimetre coordinates keeps relative accuracy in f32 and f64."""
    rng = np.random.default_rng(403)
    dN = _hex8_dN(HEX8_HALF)
    shape = (_HEX8 * [0.5, 0.65, 0.4]) @ _SHEAR.T + rng.uniform(-0.06, 0.06, (8, 3))
    Xs = (2e-6 * shape + [1e-3, -2e-3, 5e-4])[None]
    det, G, st = _run_map(dtype, Xs, dN)
    assert np.all(st == el.STATUS_OK)
    Xr = _cast(Xs, dtype)[0]
    eps = _eps(dtype)
    for q in range(dN.shape[0]):
        J, d, G_ref = _exact_map(Xr, dN[q])
        assert 0 < d < 1e-17
        assert abs(det[0, q] - d) <= 128 * eps * np.prod(np.linalg.norm(J, axis=0))
        _assert_close(G[0, q], G_ref, 128 * eps * np.linalg.cond(J) * np.max(np.abs(G_ref)))


def _affine(A):
    """Nodes of the HEX8 mapped by x = A xi."""
    return _HEX8 @ np.asarray(A, dtype=np.float64).T


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_map_status_codes(dtype):
    # On the points (+-1/2)^3 every J below is exactly A, so each case sits
    # where its status is not a matter of rounding.
    rtol = el.ISOPARAMETRIC_RTOL[_key(dtype)]
    k = 46 if dtype == ti.f64 else 17
    assert rtol == 2.0**-k
    dN = _hex8_dN(HEX8_HALF)
    cases = [
        ("cube", np.eye(3), el.STATUS_OK),
        ("micron", 2.0**-19 * np.eye(3), el.STATUS_OK),
        ("thin", np.diag([1.0, 1.0, 2.0**-20]), el.STATUS_OK),
        ("sheared, ratio 16 rtol", [[1, 0, 1], [0, 1, 0], [0, 0, 2.0 ** -(k - 4)]], el.STATUS_OK),
        ("sheared, ratio rtol / 16", [[1, 0, 1], [0, 1, 0], [0, 0, 2.0 ** -(k + 4)]], el.STATUS_SINGULAR),
        ("flat", np.diag([1.0, 1.0, 0.0]), el.STATUS_SINGULAR),
        ("mirrored", np.diag([-1.0, 1.0, 1.0]), el.STATUS_INVERTED),
        ("mirrored and singular", [[1, 0, 1], [0, 1, 0], [0, 0, -(2.0 ** -(k + 4))]], el.STATUS_SINGULAR),
    ]
    nan_nodes = _affine(np.eye(3))
    nan_nodes[3, 1] = np.nan
    inf_nodes = _affine(np.eye(3))
    inf_nodes[5, 2] = np.inf
    Xs = np.stack([_affine(A) for _, A, _ in cases] + [nan_nodes, inf_nodes])
    expected = [s for _, _, s in cases] + [el.STATUS_NONFINITE, el.STATUS_NONFINITE]
    det, G, st = _run_map(dtype, Xs, dN)
    eps = _eps(dtype)
    for e, want in enumerate(expected):
        name = cases[e][0] if e < len(cases) else "non-finite"
        assert np.all(st[e] == want), name
        if want in (el.STATUS_SINGULAR, el.STATUS_NONFINITE):
            assert np.all(G[e] == 0.0), name
            continue
        A = np.asarray(cases[e][1], dtype=np.float64)
        det_A = np.linalg.det(A)
        _assert_close(det[e], np.full(dN.shape[0], det_A), 4 * eps * abs(det_A))
        for q in range(dN.shape[0]):
            G_ref = dN[q] @ np.linalg.inv(A)
            _assert_close(G[e, q], G_ref, 8 * eps * np.max(np.abs(G_ref)))
    # Exact determinants where J = A exactly.
    assert np.all(det[4] == 2.0 ** -(k + 4))
    assert np.all(det[5] == 0.0)
    assert np.all(np.isnan(det[8]) | np.isinf(det[8]))


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("runtime_rtol", [False, True])
def test_map_rtol_argument(dtype, runtime_rtol):
    dN = _hex8_dN(HEX8_HALF)
    # Columns (1, 0, 0), (0, 1, 0), (1, 0, 1): |det J| / prod ||col|| = 1 / sqrt(2).
    skewed = _affine([[1, 0, 1], [0, 1, 0], [0, 0, 1]])[None]
    _, _, st = _run_map(dtype, skewed, dN, rtol=0.75, runtime_rtol=runtime_rtol)
    assert np.all(st == el.STATUS_SINGULAR)
    _, G, st = _run_map(dtype, skewed, dN, rtol=0.5, runtime_rtol=runtime_rtol)
    assert np.all(st == el.STATUS_OK)
    assert np.all(np.isfinite(G))
    # rtol = 0: any nonzero determinant passes, an exactly zero one does not.
    k = 46 if dtype == ti.f64 else 17
    tiny = _affine([[1, 0, 1], [0, 1, 0], [0, 0, 2.0 ** -(k + 4)]])
    flat = _affine(np.diag([1.0, 1.0, 0.0]))
    _, _, st = _run_map(dtype, np.stack([tiny, flat]), dN, rtol=0.0, runtime_rtol=runtime_rtol)
    assert np.all(st[0] == el.STATUS_OK)
    assert np.all(st[1] == el.STATUS_SINGULAR)


# --- element_gather and element_gather_grad ------------------------------------------------------


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n_nodes", NODE_COUNTS)
def test_gather_reads_through_connectivity(dtype, n_nodes):
    rng = np.random.default_rng(410 + n_nodes)
    n_global, n_elem = 40, 6
    vec = rng.standard_normal((n_global, 3)).astype(_np(dtype))
    sca = rng.standard_normal(n_global).astype(_np(dtype))
    conn_np = np.stack([rng.choice(n_global, n_nodes, replace=False) for _ in range(n_elem)]).astype(np.int32)
    V = ti.Vector.field(3, dtype, shape=n_global)
    V.from_numpy(vec)
    S = ti.field(dtype, shape=n_global)
    S.from_numpy(sca)
    conn = ti.field(ti.i32, shape=(n_elem, n_nodes))
    conn.from_numpy(conn_np)
    out_v = ti.Matrix.field(n_nodes, 3, dtype, shape=n_elem)
    out_s = ti.Vector.field(n_nodes, dtype, shape=n_elem)

    @ti.kernel
    def run(n: ti.template()):
        for e in range(n_elem):
            out_v[e] = el.element_gather(V, conn, e, n)
            out_s[e] = el.element_gather(S, conn, e, n)

    run(n_nodes)
    # A gather copies values: equal bit for bit.
    assert np.array_equal(out_v.to_numpy(), vec[conn_np])
    assert np.array_equal(out_s.to_numpy(), sca[conn_np])


def _grad_operator(G, m):
    """Dense (m*d) x (n*m) operator: vec(sum_a v_a (x) G[a]) = D vec(V), entry by entry."""
    n, d = G.shape
    D = np.zeros((m * d, n * m))
    for i in range(m):
        for j in range(d):
            for a in range(n):
                D[i * d + j, a * m + i] = G[a, j]
    return D


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n, m", [(8, 3), (4, 3), (20, 3), (10, 3), (10, 2)])
def test_gather_grad_matches_dense_operator(dtype, n, m):
    rng = np.random.default_rng(420 + n + m)
    K = 12
    V_np = _cast(rng.standard_normal((K, n, m)), dtype)
    S_np = _cast(rng.standard_normal((K, n)), dtype)
    G_np = _cast(rng.standard_normal((K, n, 3)), dtype)
    V = ti.Matrix.field(n, m, dtype, shape=K)
    V.from_numpy(V_np.astype(_np(dtype)))
    S = ti.Vector.field(n, dtype, shape=K)
    S.from_numpy(S_np.astype(_np(dtype)))
    G = ti.Matrix.field(n, 3, dtype, shape=K)
    G.from_numpy(G_np.astype(_np(dtype)))
    out = ti.Matrix.field(m, 3, dtype, shape=K)
    out_s = ti.Vector.field(3, dtype, shape=K)

    @ti.kernel
    def run():
        for k in range(K):
            out[k] = el.element_gather_grad(V[k], G[k])
            out_s[k] = el.element_gather_grad(S[k], G[k])

    run()
    eps = _eps(dtype)
    res, res_s = out.to_numpy().astype(np.float64), out_s.to_numpy().astype(np.float64)
    for k in range(K):
        D = _grad_operator(G_np[k], m)
        ref = (D @ V_np[k].reshape(-1)).reshape(m, 3)
        bound = (np.abs(D) @ np.abs(V_np[k]).reshape(-1)).reshape(m, 3)
        _assert_close(res[k], ref, 2 * n * eps * bound)
        Ds = _grad_operator(G_np[k], 1)
        ref_s = Ds @ S_np[k]
        _assert_close(res_s[k], ref_s, 2 * n * eps * (np.abs(Ds) @ np.abs(S_np[k])))


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", KINDS)
def test_gather_grad_of_affine_fields_is_exact_gradient(dtype, kind):
    rng = np.random.default_rng(430 if kind == "hex8" else 431)
    dN, _ = _tables(kind)
    n, nq = dN.shape[1], dN.shape[0]
    M = 8
    Xs = np.stack([_distorted(kind, rng) for _ in range(M)])
    A = rng.standard_normal((3, 3))
    b = rng.standard_normal(3)
    c = rng.standard_normal(3)
    Us = Xs @ A.T + b
    Ts = Xs @ c + 0.5
    X = ti.Matrix.field(n, 3, dtype, shape=M)
    X.from_numpy(Xs.astype(_np(dtype)))
    U = ti.Matrix.field(n, 3, dtype, shape=M)
    U.from_numpy(Us.astype(_np(dtype)))
    T = ti.Vector.field(n, dtype, shape=M)
    T.from_numpy(Ts.astype(_np(dtype)))
    D = ti.Matrix.field(n, 3, dtype, shape=nq)
    D.from_numpy(dN.astype(_np(dtype)))
    grad = ti.Matrix.field(3, 3, dtype, shape=(M, nq))
    grad_s = ti.Vector.field(3, dtype, shape=(M, nq))

    @ti.kernel
    def run():
        for e in range(M):
            for q in ti.static(range(nq)):
                _, dN_dX, _ = el.isoparametric_map(X[e], D[q])
                grad[e, q] = el.element_gather_grad(U[e], dN_dX)
                grad_s[e, q] = el.element_gather_grad(T[e], dN_dX)

    run()
    eps = _eps(dtype)
    Xr, Dr = _cast(Xs, dtype), _cast(dN, dtype)
    res, res_s = grad.to_numpy().astype(np.float64), grad_s.to_numpy().astype(np.float64)
    for e in range(M):
        x_max = np.max(np.abs(Xr[e]))
        for q in range(nq):
            J = Xr[e].T @ Dr[q]
            cond = np.linalg.cond(J)
            # Largest column sum of |dN_dX|: the gain from a perturbation of the
            # nodal values (rounding of X and of the field to the dtype) to the gradient.
            gain = np.max(np.abs(Dr[q] @ np.linalg.inv(J)).sum(axis=0))
            tol_u = 64 * eps * cond * (np.max(np.abs(A)) + gain * (3 * np.max(np.abs(A)) * x_max + np.max(np.abs(Us[e]))))
            tol_t = 64 * eps * cond * (np.max(np.abs(c)) + gain * (3 * np.max(np.abs(c)) * x_max + np.max(np.abs(Ts[e]))))
            _assert_close(res[e, q], A, tol_u)
            _assert_close(res_s[e, q], c, tol_t)


# --- element_force_accumulate and element_force_scatter --------------------------------------------


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", NODE_COUNTS)
def test_force_accumulate_matches_dense_transpose(dtype, n):
    rng = np.random.default_rng(440 + n)
    K = 10
    f0 = _cast(rng.standard_normal((K, n, 3)), dtype)
    s0 = _cast(rng.standard_normal((K, n)), dtype)
    P_np = _cast(rng.standard_normal((K, 3, 3)), dtype)
    q_np = _cast(rng.standard_normal((K, 3)), dtype)
    G_np = _cast(rng.standard_normal((K, n, 3)), dtype)
    dV_np = _cast(rng.uniform(0.1, 2.0, K), dtype)
    fields = {}
    for name, arr, kind in (
        ("f0", f0, (n, 3)),
        ("s0", s0, (n,)),
        ("P", P_np, (3, 3)),
        ("q", q_np, (3,)),
        ("G", G_np, (n, 3)),
    ):
        f = ti.Matrix.field(*kind, dtype, shape=K) if len(kind) == 2 else ti.Vector.field(kind[0], dtype, shape=K)
        f.from_numpy(arr.astype(_np(dtype)))
        fields[name] = f
    dV = ti.field(dtype, shape=K)
    dV.from_numpy(dV_np.astype(_np(dtype)))
    out = ti.Matrix.field(n, 3, dtype, shape=K)
    out_lit = ti.Matrix.field(n, 3, dtype, shape=K)
    out_s = ti.Vector.field(n, dtype, shape=K)
    F0, S0, P, Q, G = (fields[k] for k in ("f0", "s0", "P", "q", "G"))

    @ti.kernel
    def run():
        for k in range(K):
            out[k] = el.element_force_accumulate(F0[k], P[k], G[k], dV[k])
            out_lit[k] = el.element_force_accumulate(F0[k], P[k], G[k], 0.25)
            out_s[k] = el.element_force_accumulate(S0[k], Q[k], G[k], dV[k])

    run()
    eps = _eps(dtype)
    res, res_lit, res_s = (f.to_numpy().astype(np.float64) for f in (out, out_lit, out_s))
    for k in range(K):
        # f = f0 + dV B^T vec(P), with B the dense gradient operator (the adjoint of the gather).
        B = _grad_operator(G_np[k], 3)
        for dv, r in ((dV_np[k], res[k]), (0.25, res_lit[k])):
            ref = f0[k].reshape(-1) + dv * (B.T @ P_np[k].reshape(-1))
            bound = np.abs(f0[k].reshape(-1)) + dv * (np.abs(B.T) @ np.abs(P_np[k]).reshape(-1))
            _assert_close(r.reshape(-1), ref, 16 * eps * bound)
        Bs = _grad_operator(G_np[k], 1)
        ref_s = s0[k] + dV_np[k] * (Bs.T @ q_np[k])
        bound_s = np.abs(s0[k]) + dV_np[k] * (np.abs(Bs.T) @ np.abs(q_np[k]))
        _assert_close(res_s[k], ref_s, 16 * eps * bound_s)
        # Virtual work: sum_a f_a . v_a = f0 : v + dV P : grad v for any nodal v.
        v = rng.standard_normal((n, 3))
        grad_v = (B @ v.reshape(-1)).reshape(3, 3)
        work = np.sum(res[k] * v)
        expected = np.sum(f0[k] * v) + dV_np[k] * np.sum(P_np[k] * grad_v)
        abs_grad_v = (np.abs(B) @ np.abs(v).reshape(-1)).reshape(3, 3)
        work_bound = np.sum(np.abs(f0[k]) * np.abs(v)) + dV_np[k] * np.sum(np.abs(P_np[k]) * abs_grad_v)
        assert abs(work - expected) <= 64 * eps * work_bound


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", NODE_COUNTS)
def test_force_scatter_adds_once_per_node_and_component(dtype, n):
    rng = np.random.default_rng(450 + n)
    n_global, n_elem = max(15, n + 3), 9
    conn_np = np.stack([rng.choice(n_global, n, replace=False) for _ in range(n_elem)]).astype(np.int32)
    f_np = _cast(rng.standard_normal((n_elem, n, 3)), dtype)
    s_np = _cast(rng.standard_normal((n_elem, n)), dtype)
    conn = ti.field(ti.i32, shape=(n_elem, n))
    conn.from_numpy(conn_np)
    f_el = ti.Matrix.field(n, 3, dtype, shape=n_elem)
    f_el.from_numpy(f_np.astype(_np(dtype)))
    s_el = ti.Vector.field(n, dtype, shape=n_elem)
    s_el.from_numpy(s_np.astype(_np(dtype)))
    out = ti.Vector.field(3, dtype, shape=n_global)
    out_s = ti.field(dtype, shape=n_global)

    @ti.kernel
    def run():
        for e in range(n_elem):
            el.element_force_scatter(out, f_el[e], conn, e)
            el.element_force_scatter(out_s, s_el[e], conn, e)

    run()
    ref = np.zeros((n_global, 3))
    np.add.at(ref, conn_np, f_np)
    ref_s = np.zeros(n_global)
    np.add.at(ref_s, conn_np, s_np)
    bound = np.zeros((n_global, 3))
    np.add.at(bound, conn_np, np.abs(f_np))
    bound_s = np.zeros(n_global)
    np.add.at(bound_s, conn_np, np.abs(s_np))
    eps = _eps(dtype)
    _assert_close(out.to_numpy(), ref, n_elem * eps * bound)
    _assert_close(out_s.to_numpy(), ref_s, n_elem * eps * bound_s)


# --- the element loop of a consumer ----------------------------------------------------------------


def _hex8_mesh(rng):
    """2 x 2 x 1 distorted HEX8 mesh: coordinates (18, 3) and connectivity (4, 8)."""
    node = lambda i, j, k: i + 3 * j + 9 * k  # noqa: E731
    X = np.array([[i, j, k] for k in range(2) for j in range(3) for i in range(3)], dtype=np.float64)
    X = X * [1.0, 0.9, 1.1] + rng.uniform(-0.08, 0.08, X.shape)
    offsets = ((_HEX8 + 1) // 2).astype(int)
    conn = [[node(ex + o[0], ey + o[1], o[2]) for o in offsets] for ey in range(2) for ex in range(2)]
    return X, np.array(conn, dtype=np.int32)


def _tet4_mesh(rng):
    """Distorted unit cube in six positively oriented TET4 (Kuhn): coordinates (8, 3), connectivity (6, 4)."""
    X = np.array([[i, j, k] for k in range(2) for j in range(2) for i in range(2)], dtype=np.float64)
    X = X + rng.uniform(-0.05, 0.05, X.shape)
    conn = [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
    for t in conn:
        if np.linalg.det((X[t[1:]] - X[t[0]]).T) < 0:
            t[1], t[2] = t[2], t[1]
    return X, np.array(conn, dtype=np.int32)


def _mesh(kind, rng):
    X, conn = (_tet4_mesh if kind.startswith("tet") else _hex8_mesh)(rng)
    if kind in ("tet4", "hex8"):
        return X, conn
    edges = _TET_EDGES if kind == "tet10" else _HEX_EDGES
    pairs = np.sort(conn[:, edges], axis=2)
    unique, ids = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
    mid = X[unique].mean(axis=1)
    mid += rng.uniform(-0.015, 0.015, mid.shape)
    return np.vstack((X, mid)), np.column_stack((conn, len(X) + ids.reshape(pairs.shape[:2]))).astype(np.int32)


def _svk_pk1(F, lam, mu):
    E = 0.5 * (F.T @ F - np.eye(3))
    return F @ (lam * np.trace(E) * np.eye(3) + 2.0 * mu * E)


def _dense_assembly(Xn, Un, conn, dN, w, pk1):
    """Nodal forces sum_e sum_q w det J B^T vec(P) with dense B, and the sum of absolute terms."""
    f = np.zeros_like(Xn)
    bound = np.zeros_like(Xn)
    conds = []
    for nodes in conn:
        X, U = Xn[nodes], Un[nodes]
        fe = np.zeros(3 * len(nodes))
        be = np.zeros(3 * len(nodes))
        for q in range(dN.shape[0]):
            J = X.T @ dN[q]
            conds.append(np.linalg.cond(J))
            G = dN[q] @ np.linalg.inv(J)
            B = _grad_operator(G, 3)
            F = np.eye(3) + (B @ U.reshape(-1)).reshape(3, 3)
            P = pk1(F)
            dV = w[q] * np.linalg.det(J)
            fe += dV * (B.T @ P.reshape(-1))
            be += abs(dV) * (np.abs(B.T) @ np.abs(P).reshape(-1))
        np.add.at(f, nodes, fe.reshape(-1, 3))
        np.add.at(bound, nodes, be.reshape(-1, 3))
    return f, bound, max(conds)


def _svk_kernel(dtype, lam, mu):
    @ti.kernel
    def assemble(
        X: ti.template(),
        U: ti.template(),
        conn: ti.template(),
        dN_dxi: ti.template(),
        w: ti.template(),
        force: ti.template(),
        status: ti.template(),
        n_nodes: ti.template(),
        n_qp: ti.template(),
    ):
        for e in range(conn.shape[0]):
            X_el = el.element_gather(X, conn, e, n_nodes)
            U_el = el.element_gather(U, conn, e, n_nodes)
            f_el = ti.Matrix.zero(dtype, n_nodes, 3)
            for q in ti.static(range(n_qp)):
                detJ, dN_dX, s = el.isoparametric_map(X_el, dN_dxi[q])
                status[e, q] = s
                if s == el.STATUS_OK:
                    Id = ti.Matrix.identity(dtype, 3)
                    F = el.element_gather_grad(U_el, dN_dX) + Id
                    E = (F.transpose() @ F - Id) * ti.cast(0.5, dtype)
                    S = ti.cast(lam, dtype) * E.trace() * Id + ti.cast(2.0 * mu, dtype) * E
                    f_el = el.element_force_accumulate(f_el, F @ S, dN_dX, w[q] * detJ)
            el.element_force_scatter(force, f_el, conn, e)

    return assemble


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_element_loop_through_one_kernel(dtype):
    """One kernel source, specialised by n_nodes and n_qp, assembles SVK forces on all four meshes.

    Each mesh carries one extra element whose nodes coincide: its points report
    STATUS_SINGULAR and the loop leaves them out.
    """
    lam, mu = 1.3, 0.7
    assemble = _svk_kernel(dtype, lam, mu)
    rng = np.random.default_rng(460)
    eps = _eps(dtype)
    for kind in KINDS:
        Xn, conn_np = _mesh(kind, rng)
        dN, w_np = _tables(kind)
        n_nodes, n_qp = dN.shape[1], dN.shape[0]
        Un = 0.05 * rng.standard_normal(Xn.shape)
        conn_all = np.vstack([conn_np, np.zeros((1, n_nodes), dtype=np.int32)])
        X = ti.Vector.field(3, dtype, shape=len(Xn))
        X.from_numpy(Xn.astype(_np(dtype)))
        U = ti.Vector.field(3, dtype, shape=len(Xn))
        U.from_numpy(Un.astype(_np(dtype)))
        conn = ti.field(ti.i32, shape=conn_all.shape)
        conn.from_numpy(conn_all)
        D = ti.Matrix.field(n_nodes, 3, dtype, shape=n_qp)
        D.from_numpy(dN.astype(_np(dtype)))
        w = ti.field(dtype, shape=n_qp)
        w.from_numpy(w_np.astype(_np(dtype)))
        force = ti.Vector.field(3, dtype, shape=len(Xn))
        status = ti.field(ti.i32, shape=(len(conn_all), n_qp))

        assemble(X, U, conn, D, w, force, status, n_nodes, n_qp)

        st = status.to_numpy()
        assert np.all(st[:-1] == el.STATUS_OK), kind
        assert np.all(st[-1] == el.STATUS_SINGULAR), kind
        ref, bound, cond = _dense_assembly(
            _cast(Xn, dtype),
            _cast(Un, dtype),
            conn_np,
            _cast(dN, dtype),
            _cast(w_np, dtype),
            lambda F: _svk_pk1(F, float(_cast(lam, dtype)), float(_cast(mu, dtype))),
        )
        f = force.to_numpy().astype(np.float64)
        _assert_close(f, ref, 1024 * eps * cond * bound)
        # Internal forces of a free body are self-equilibrated: their sum vanishes.
        _assert_close(f.sum(axis=0), np.zeros(3), 1024 * eps * cond * bound.sum(axis=0))


def _flux_kernel(dtype, conductivity):
    @ti.kernel
    def assemble(
        X: ti.template(),
        T: ti.template(),
        conn: ti.template(),
        dN_dxi: ti.template(),
        w: ti.template(),
        out: ti.template(),
        n_nodes: ti.template(),
        n_qp: ti.template(),
    ):
        for e in range(conn.shape[0]):
            X_el = el.element_gather(X, conn, e, n_nodes)
            T_el = el.element_gather(T, conn, e, n_nodes)
            f_el = ti.Vector.zero(dtype, n_nodes)
            for q in ti.static(range(n_qp)):
                detJ, dN_dX, s = el.isoparametric_map(X_el, dN_dxi[q])
                if s == el.STATUS_OK:
                    flux = ti.cast(-conductivity, dtype) * el.element_gather_grad(T_el, dN_dX)
                    f_el = el.element_force_accumulate(f_el, flux, dN_dX, w[q] * detJ)
            el.element_force_scatter(out, f_el, conn, e)

    return assemble


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", KINDS)
def test_element_loop_scalar_field(dtype, kind):
    """Scalar gather, its gradient, a vector flux and a scalar scatter: the diffusion residual."""
    conductivity = 2.5
    rng = np.random.default_rng(470 if kind == "hex8" else 471)
    Xn, conn_np = _mesh(kind, rng)
    dN, w_np = _tables(kind)
    n_nodes, n_qp = dN.shape[1], dN.shape[0]
    Tn = rng.standard_normal(len(Xn))
    X = ti.Vector.field(3, dtype, shape=len(Xn))
    X.from_numpy(Xn.astype(_np(dtype)))
    T = ti.field(dtype, shape=len(Xn))
    T.from_numpy(Tn.astype(_np(dtype)))
    conn = ti.field(ti.i32, shape=conn_np.shape)
    conn.from_numpy(conn_np)
    D = ti.Matrix.field(n_nodes, 3, dtype, shape=n_qp)
    D.from_numpy(dN.astype(_np(dtype)))
    w = ti.field(dtype, shape=n_qp)
    w.from_numpy(w_np.astype(_np(dtype)))
    out = ti.field(dtype, shape=len(Xn))

    _flux_kernel(dtype, conductivity)(X, T, conn, D, w, out, n_nodes, n_qp)

    Xr, Tr, Dr, wr = _cast(Xn, dtype), _cast(Tn, dtype), _cast(dN, dtype), _cast(w_np, dtype)
    k = float(_cast(conductivity, dtype))
    ref = np.zeros(len(Xn))
    bound = np.zeros(len(Xn))
    cond = 1.0
    for nodes in conn_np:
        for q in range(n_qp):
            J = Xr[nodes].T @ Dr[q]
            cond = max(cond, np.linalg.cond(J))
            Bs = _grad_operator(Dr[q] @ np.linalg.inv(J), 1)
            flux = -k * (Bs @ Tr[nodes])
            dV = wr[q] * np.linalg.det(J)
            np.add.at(ref, nodes, dV * (Bs.T @ flux))
            np.add.at(bound, nodes, abs(dV) * (np.abs(Bs.T) @ np.abs(flux)))
    eps = _eps(dtype)
    res = out.to_numpy().astype(np.float64)
    _assert_close(res, ref, 1024 * eps * cond * bound)
    # The gradients of each point sum to zero over the nodes, so the residual does.
    _assert_close(res.sum(), 0.0, 1024 * eps * cond * bound.sum())


# --- operand errors and the capability entries ----------------------------------------------------


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
def test_operand_errors_raise_at_compile_time():
    X8 = ti.Matrix.field(8, 3, ti.f64, shape=())
    D4 = ti.Matrix.field(4, 3, ti.f64, shape=())
    D8_32 = ti.Matrix.field(8, 3, ti.f32, shape=())
    D8 = ti.Matrix.field(8, 3, ti.f64, shape=())
    V = ti.Vector.field(3, ti.f64, shape=10)
    V32 = ti.Vector.field(3, ti.f32, shape=10)
    conn = ti.field(ti.i32, shape=(2, 8))
    conn_f = ti.field(ti.f64, shape=(2, 8))

    @ti.kernel
    def shape_mismatch():
        d, g, s = el.isoparametric_map(X8[None], D4[None])

    @ti.kernel
    def mixed_dtypes():
        d, g, s = el.isoparametric_map(X8[None], D8_32[None])

    @ti.kernel
    def negative_rtol():
        d, g, s = el.isoparametric_map(X8[None], D8[None], -1.0)

    @ti.kernel
    def runtime_count(k: ti.i32):
        X_el = el.element_gather(V, conn, 0, k)

    @ti.kernel
    def float_connectivity():
        X_el = el.element_gather(V, conn_f, 0, 8)

    @ti.kernel
    def scatter_into_other_dtype():
        el.element_force_scatter(V32, X8[None], conn, 0)

    @ti.kernel
    def accumulate_wrong_rows():
        f = el.element_force_accumulate(D4[None], ti.Matrix.identity(ti.f64, 3), D8[None], 1.0)

    with pytest.raises(ti.TaichiTypeError, match="must have the shape of X_el"):
        shape_mismatch()
    with pytest.raises(ti.TaichiTypeError, match="mix element types"):
        mixed_dtypes()
    with pytest.raises(ti.TaichiTypeError, match="rtol must be finite"):
        negative_rtol()
    with pytest.raises(ti.TaichiTypeError, match="n_nodes must be a Python int"):
        runtime_count(8)
    with pytest.raises(ti.TaichiTypeError, match="conn must be a two-dimensional integer field"):
        float_connectivity()
    with pytest.raises(ti.TaichiTypeError, match="out must hold entries"):
        scatter_into_other_dtype()
    with pytest.raises(ti.TaichiTypeError, match="f_el must be 8 x 3"):
        accumulate_wrong_rows()


@test_utils.test(arch=ti.cpu)
def test_capability_entries():
    operations = ti.nw.capabilities()["operations"]
    names = (
        "isoparametric_map",
        "element_gather",
        "element_gather_grad",
        "element_force_accumulate",
        "element_force_scatter",
    )
    for name in names:
        entry = {key: value for key, value in operations["elements." + name].items() if not key.startswith("native")}
        assert entry == {
            "kind": "local",
            "dtypes": ("f32", "f64"),
            "archs": None,
            "derivative": False,
            "tier": "provisional",
        }
        assert name in el.__all__
        assert ti.nw.supports("elements." + name, dtype=ti.f32, arch=ti.cuda)
    assert el.STATUS_OK == ti.nw.solvers.STATUS_OK == 0
    assert el.STATUS_NONFINITE == ti.nw.solvers.STATUS_NONFINITE
    # The codes are the shared values of taichi.nw._status.
    from taichi.nw import _status

    assert (el.STATUS_OK, el.STATUS_NONFINITE) == (_status.STATUS_OK, _status.STATUS_NONFINITE) == (0, 2)
    assert (el.STATUS_SINGULAR, el.STATUS_INVERTED) == (_status.STATUS_SINGULAR, _status.STATUS_INVERTED) == (19, 20)
    codes = {el.STATUS_OK, el.STATUS_NONFINITE, el.STATUS_SINGULAR, el.STATUS_INVERTED}
    assert len(codes) == 4
    # Codes with another meaning in ti.nw.solvers are not reused.
    assert not codes & {ti.nw.solvers.STATUS_ZERO_PIVOT, ti.nw.solvers.STATUS_NOT_SPD}
