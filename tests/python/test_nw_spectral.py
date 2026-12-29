# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.spectral: SymEig3 as a local value, special inputs, errors and properties.

Eigenvectors are compared only through quantities that do not depend on
their sign or on the basis chosen inside a cluster of equal roots: the
residual ``||A v - lambda v||``, orthonormality ``||V^T V - I||``, the
reconstruction ``sum_k lambda_k v_k v_k^T`` and the projector of a whole
cluster. Inputs are taken as rounded to the tested dtype. A tolerance is
``TOL_EPS`` machine epsilons of the dtype, times the largest absolute entry
of the matrix for quantities with the units of ``A``: every method promises
(the ported closed form outside its isotropy band) an absolute accuracy of a small multiple of eps times that scale, and 64
leaves room for the few dozen roundings of a decomposition.
"""

import inspect
import itertools

import numpy as np
import pytest

import taichi as ti
from taichi.nw import spectral, tensors
from tests import test_utils
from tests.python._nw_svd3_cases import jacobi_cases

METHODS = ["closed_form", "jacobi", "hybrid", "closed_form_tight"]
POLAR_METHODS = ["jacobi", "newton", "qdwh"]
DTYPES = [ti.f64, ti.f32]
TOL_EPS = 64


def _np(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _eps(dtype):
    return float(np.finfo(_np(dtype)).eps)


def _rounded(mats, dtype):
    return np.asarray(mats, dtype=np.float64).astype(_np(dtype)).astype(np.float64)


def _decompose(mats, dtype, method):
    """Every output of the three operations for each matrix, in a parallel loop."""
    n = len(mats)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    A.from_numpy(np.ascontiguousarray(np.asarray(mats).astype(_np(dtype))))
    evals = ti.Vector.field(3, dtype, shape=n)
    evecs = ti.Matrix.field(3, 3, dtype, shape=n)
    status = ti.field(ti.i32, shape=n)
    recon = ti.Matrix.field(3, 3, dtype, shape=n)
    evals_only = ti.Vector.field(3, dtype, shape=n)
    status_only = ti.field(ti.i32, shape=n)

    @ti.kernel
    def run():
        for i in A:
            r = spectral.sym_eig3(A[i], method=method)
            evals[i] = r.evals
            evecs[i] = r.evecs
            status[i] = r.status
            recon[i] = spectral.eig3_reconstruct(r)
            e, s = spectral.sym_eigvals3(A[i], method=method)
            evals_only[i] = e
            status_only[i] = s

    run()
    return {
        "evals": evals.to_numpy().astype(np.float64),
        "evecs": evecs.to_numpy().astype(np.float64),
        "status": status.to_numpy(),
        "recon": recon.to_numpy().astype(np.float64),
        "evals_only": evals_only.to_numpy().astype(np.float64),
        "status_only": status_only.to_numpy(),
    }


def _check_properties(A, out, dtype):
    """Status, order, orthonormality, residual, reconstruction and the values-only form."""
    eps = _eps(dtype)
    scale = np.abs(A).max(axis=(1, 2))
    tol = TOL_EPS * eps * scale
    ev, V = out["evals"], out["evecs"]
    assert np.all(out["status"] == spectral.STATUS_OK)
    assert np.all(np.diff(ev, axis=1) >= 0), "eigenvalues are not ascending"
    orth = np.abs(np.einsum("nik,nil->nkl", V, V) - np.eye(3)).max(axis=(1, 2))
    assert np.all(orth <= TOL_EPS * eps), f"orthonormality error {orth.max()}"
    res = np.abs(np.einsum("nij,njk->nik", A, V) - V * ev[:, None, :]).max(axis=(1, 2))
    assert np.all(res <= tol), f"residual over tolerance by {np.max(res - tol)}"
    if "recon" in out:
        rec = np.abs(out["recon"] - A).max(axis=(1, 2))
        assert np.all(rec <= tol), f"reconstruction over tolerance by {np.max(rec - tol)}"
        assert np.array_equal(out["recon"], np.swapaxes(out["recon"], 1, 2))
    if "evals_only" in out:
        assert np.array_equal(out["status_only"], out["status"])
        diff = np.abs(out["evals_only"] - ev).max(axis=1)
        assert np.all(diff <= tol), f"sym_eigvals3 differs from sym_eig3 by {diff.max()}"


def _cluster_projector(V, ks):
    return sum(np.outer(V[:, k], V[:, k]) for k in ks)


def _random_rotation(rng):
    Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
    return Q * np.sign(np.diag(R))


def _error_kernel(fn, field):
    @ti.kernel
    def run():
        fn(field[None])

    return run


def test_default_method_and_isotropy_tolerances():
    for op in (spectral.sym_eig3, spectral.sym_eigvals3, spectral.principal_values, spectral.sym_expm):
        assert inspect.signature(op).parameters["method"].default == "closed_form_tight", op.__name__
    assert spectral._DEFAULT_METHOD == "closed_form_tight"
    assert spectral._METHODS == ("closed_form", "jacobi", "hybrid", "closed_form_tight")
    assert dict(spectral.CLOSED_FORM_ISOTROPY_RTOL) == {"f32": 2.0**-28, "f64": 1e-12}
    for name in ("CLOSED_FORM_ISOTROPY_RTOL", "CLOSED_FORM_TIGHT_ISOTROPY_RTOL"):
        assert name in spectral.__all__
        with pytest.raises(TypeError):
            getattr(spectral, name)["f64"] = 0.0


def test_tight_isotropy_guard_is_eight_eps():
    assert dict(spectral.CLOSED_FORM_TIGHT_ISOTROPY_RTOL) == {"f32": 2.0**-20, "f64": 2.0**-49}
    for key, np_dtype in (("f32", np.float32), ("f64", np.float64)):
        eps = float(np.finfo(np_dtype).eps)
        assert spectral.CLOSED_FORM_TIGHT_ISOTROPY_RTOL[key] == 8 * eps
        # Inside the guard the mean is within the tight bounds of the tests:
        # 2 p <= 32 eps (eigenvalues), sqrt(6) p <= TOL_EPS eps (residual).
        assert 2 * spectral.CLOSED_FORM_TIGHT_ISOTROPY_RTOL[key] <= 32 * eps
        assert np.sqrt(6) * spectral.CLOSED_FORM_TIGHT_ISOTROPY_RTOL[key] <= TOL_EPS * eps
    # In f64 the ported guard is far above it; in f32 the ported guard,
    # 2**-28, is below the f32 resolution and so below 8 eps.
    assert spectral.CLOSED_FORM_TIGHT_ISOTROPY_RTOL["f64"] < spectral.CLOSED_FORM_ISOTROPY_RTOL["f64"]


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_default_is_closed_form_tight(dtype):
    # A near-isotropic matrix (scaled deviator norm about 130 eps, above the
    # tight guard of 8 eps; in f64 inside the guard of "closed_form", which
    # would discard the deviator) and an ordinary one. The default must
    # resolve the deviator to the tight bounds.
    eps = _eps(dtype)
    Q = _random_rotation(np.random.default_rng(137))
    near = 3.0 * (np.eye(3) + 256 * eps * (Q @ np.diag([-1.0, 0.3, 0.7]) @ Q.T))
    ordinary = np.array([[4.0, 1.0, -2.0], [1.0, 2.0, 0.5], [-2.0, 0.5, -3.0]])
    mats = np.array([near, ordinary])
    n = len(mats)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    A.from_numpy(mats.astype(_np(dtype)))
    default = ti.Vector.field(3, dtype, shape=n)
    tight = ti.Vector.field(3, dtype, shape=n)
    eigvals_default = ti.Vector.field(3, dtype, shape=n)
    pv_default = ti.Vector.field(3, dtype, shape=n)

    @ti.kernel
    def run():
        for i in A:
            r = spectral.sym_eig3(A[i])
            default[i] = r.evals
            rt = spectral.sym_eig3(A[i], method="closed_form_tight")
            tight[i] = rt.evals
            e, s = spectral.sym_eigvals3(A[i])
            eigvals_default[i] = e
            pv_default[i] = spectral.principal_values(A[i])

    run()
    got = {
        name: f.to_numpy().astype(np.float64)
        for name, f in (
            ("default", default),
            ("tight", tight),
            ("eigvals_default", eigvals_default),
            ("pv_default", pv_default),
        )
    }
    rounded = _rounded(mats, dtype)
    scale = np.abs(rounded).max(axis=(1, 2))
    # Same code, so agreement to rounding of the compiled code.
    for name in ("default", "eigvals_default", "pv_default"):
        for i in range(n):
            np.testing.assert_allclose(
                got[name][i], got["tight"][i], rtol=0, atol=TOL_EPS * eps * scale[i], err_msg=f"{name} {i}"
            )
    for i in range(n):
        w = np.linalg.eigvalsh(rounded[i])
        np.testing.assert_allclose(got["default"][i], w, rtol=0, atol=TOL_EPS * eps * scale[i], err_msg=f"matrix {i}")


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
def test_shape_dtype_and_keyword_errors():
    M2 = ti.Matrix.field(2, 2, ti.f64, shape=())
    v3 = ti.Vector.field(3, ti.f64, shape=())
    Mi = ti.Matrix.field(3, 3, ti.i32, shape=())
    M = ti.Matrix.field(3, 3, ti.f64, shape=())
    for op in (spectral.sym_eig3, spectral.sym_eigvals3):
        name = op.__name__
        for field, message in (
            (M2, rf"{name}: A must be a \(3, 3\) matrix, got shape \(2, 2\)"),
            (v3, rf"{name}: A must be a \(3, 3\) matrix, got shape \(3,\)"),
            (Mi, rf"{name} supports f32 and f64, got i32"),
        ):
            with pytest.raises(ti.TaichiTypeError, match=message):
                _error_kernel(op, field)()
        for bad in ("qr", "Jacobi", 3, None):
            with pytest.raises(
                ti.TaichiSyntaxError,
                match=rf"{name}: method must be 'closed_form_tight', 'closed_form', 'jacobi' or 'hybrid'",
            ):
                _error_kernel(lambda A, op=op, bad=bad: op(A, method=bad), M)()
    with pytest.raises(ti.TaichiTypeError, match="eig3_reconstruct needs a SymEig3, got"):
        _error_kernel(spectral.eig3_reconstruct, M)()

    @ti.kernel
    def wrong_member():
        spectral.SymEig3.from_tuple((ti.Vector([0.0, 0.0, 0.0]), M[None], 0.5), ti.f64)

    with pytest.raises(ti.TaichiTypeError, match="SymEig3.status must be a scalar of i32"):
        wrong_member()


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_nonfinite_input_gives_status_2_and_zero_payload(dtype, method):
    base = np.array([[2.0, 0.5, -1.0], [0.5, 3.0, 0.25], [-1.0, 0.25, 1.0]])
    mats = []
    for value in (np.nan, np.inf, -np.inf):
        for i, j in ((0, 0), (0, 1), (1, 2), (2, 0), (2, 2)):
            m = base.copy()
            m[i, j] = value
            # Both triangles are checked, so (2, 0) alone is enough.
            if i != j and (i, j) != (2, 0):
                m[j, i] = value
            mats.append(m)
    out = _decompose(np.array(mats), dtype, method)
    assert np.all(out["status"] == spectral.STATUS_NONFINITE)
    assert np.all(out["status_only"] == spectral.STATUS_NONFINITE)
    for key in ("evals", "evecs", "recon", "evals_only"):
        assert np.all(out[key] == 0.0), key


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_zero_matrix_gives_zero_values_and_identity(dtype, method):
    mats = [np.zeros((3, 3))]
    if method not in ("closed_form", "closed_form_tight"):
        # Jacobi and the hybrid treat a matrix whose largest entry is below
        # the smallest normal number of the dtype as zero; the closed form
        # (both guards) tests only an exact zero.
        tiny = 2.0**-1030 if dtype == ti.f64 else 2.0**-130
        mats.append(tiny * np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.5], [0.0, 0.5, 1.0]]))
    mats = np.array(mats)
    out = _decompose(mats, dtype, method)
    assert np.all(out["status"] == spectral.STATUS_OK)
    assert np.all(out["status_only"] == spectral.STATUS_OK)
    assert np.all(out["evals"] == 0.0)
    assert np.all(out["evals_only"] == 0.0)
    assert np.all(out["evecs"] == np.eye(3))
    assert np.all(out["recon"] == 0.0)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_diagonal_and_permuted_diagonal_inputs(dtype, method):
    diagonals = []
    for d in ((3.0, -1.0, 0.5), (2.0, 2.0, 5.0), (-1.0, 4.0, 4.0), (7.0, 7.0, 7.0), (0.0, 0.0, -2.5)):
        diagonals.extend(sorted(set(itertools.permutations(d))))
    diagonals = np.array(diagonals)
    mats = np.array([np.diag(d) for d in diagonals])
    out = _decompose(mats, dtype, method)
    A = _rounded(mats, dtype)
    _check_properties(A, out, dtype)
    eps = _eps(dtype)
    for d, ev, V in zip(diagonals, out["evals"], out["evecs"]):
        scale = np.abs(d).max()
        np.testing.assert_allclose(ev, np.sort(d), rtol=0, atol=TOL_EPS * eps * scale)
        # The projector of each cluster of equal roots is the sum of the
        # axis projectors of the diagonal entries with that value.
        for value in set(d):
            ks = [k for k in range(3) if np.sort(d)[k] == value]
            expected = np.diag((d == value).astype(np.float64))
            np.testing.assert_allclose(_cluster_projector(V, ks), expected, rtol=0, atol=TOL_EPS * eps)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_repeated_roots_keep_an_orthonormal_basis(dtype, method):
    rng = np.random.default_rng(41)
    mats, clusters = [], []
    for u in ((1.0, 1.0, 0.0), (1.0, 2.0, 2.0)):
        # 2 I + u u^T: roots (2, 2, 2 + |u|^2), simple projector u u^T / |u|^2.
        u = np.array(u)
        mats.append(2.0 * np.eye(3) + np.outer(u, u))
        clusters.append(np.outer(u, u) / (u @ u))
    for _ in range(4):
        Q = _random_rotation(rng)
        c = rng.uniform(0.5, 4.0)
        mats.append(Q @ np.diag([0.0, 0.0, c]) @ Q.T)
        clusters.append(np.outer(Q[:, 2], Q[:, 2]))
        mats.append(Q @ np.diag([-c, c, c]) @ Q.T)
        clusters.append(np.outer(Q[:, 0], Q[:, 0]))
    out = _decompose(np.array(mats), dtype, method)
    A = _rounded(mats, dtype)
    _check_properties(A, out, dtype)
    eps = _eps(dtype)
    for k, (V, P, ev) in enumerate(zip(out["evecs"], clusters, out["evals"])):
        # The simple root is the smallest for the (-c, c, c) matrices (odd k
        # from 3 on) and the largest otherwise; its projector does not depend
        # on the basis chosen inside the double root.
        simple = 0 if k >= 2 and (k - 2) % 2 == 1 else 2
        scale = np.abs(A[k]).max()
        gap = abs(ev[simple] - ev[1])
        np.testing.assert_allclose(_cluster_projector(V, [simple]), P, rtol=0, atol=4 * TOL_EPS * eps * scale / gap)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_near_isotropic_input(dtype, method):
    # Deviations of a few rounding units around c I: inside the isotropy
    # band of the closed form, which then returns the mean and the identity.
    rng = np.random.default_rng(43)
    eps = _eps(dtype)
    mats = []
    for c in (1.01, -3.0, 1.0e6):
        for _ in range(3):
            N = rng.standard_normal((3, 3))
            mats.append(c * (np.eye(3) + 2 * eps * (N + N.T)))
    out = _decompose(np.array(mats), dtype, method)
    _check_properties(_rounded(mats, dtype), out, dtype)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_methods_agree_on_well_conditioned_random_matrices(dtype):
    rng = np.random.default_rng(47)
    n = 65
    mats = []
    for _ in range(n):
        Q = _random_rotation(rng)
        lam = np.array([-1.0, 0.0, 1.0]) + rng.uniform(-0.3, 0.3, 3)
        mats.append(10.0 ** rng.uniform(-3, 3) * (Q @ np.diag(lam) @ Q.T))
    mats = np.array(mats)
    A = _rounded(mats, dtype)
    closed = _decompose(mats, dtype, "closed_form")
    jacobi = _decompose(mats, dtype, "jacobi")
    _check_properties(A, closed, dtype)
    _check_properties(A, jacobi, dtype)
    eps = _eps(dtype)
    scale = np.abs(A).max(axis=(1, 2))
    diff = np.abs(closed["evals"] - jacobi["evals"]).max(axis=1)
    assert np.all(diff <= 2 * TOL_EPS * eps * scale), f"eigenvalues differ by {diff.max()}"
    for i in range(n):
        ev = closed["evals"][i]
        for k in range(3):
            gap = min(abs(ev[k] - ev[j]) for j in range(3) if j != k)
            Pc = _cluster_projector(closed["evecs"][i], [k])
            Pj = _cluster_projector(jacobi["evecs"][i], [k])
            np.testing.assert_allclose(Pc, Pj, rtol=0, atol=4 * TOL_EPS * eps * scale[i] / gap)


def test_hybrid_threshold_is_public_positive_and_above_the_isotropy_guard():
    assert "HYBRID_JACOBI_RTOL" in spectral.__all__
    assert dict(spectral.HYBRID_JACOBI_RTOL) == {"f32": 2.0**-11, "f64": 2.0**-26}
    for key, value in spectral.HYBRID_JACOBI_RTOL.items():
        assert 0.0 < value < 1.0
        # The closed-form branch never reaches the closed form's isotropy guard.
        assert value >= 2.0**10 * spectral.CLOSED_FORM_ISOTROPY_RTOL[key]
    with pytest.raises(TypeError):
        spectral.HYBRID_JACOBI_RTOL["f64"] = 0.0


def _scaled_deviator_rms(A):
    """``p`` of the module documentation: root mean square of the deviator of ``A / max|A_ij|``, per matrix."""
    S = np.abs(A).max(axis=(1, 2))
    mean = np.trace(A, axis1=1, axis2=2) / 3
    B = A - mean[:, None, None] * np.eye(3)
    return np.sqrt((B**2).sum(axis=(1, 2)) / 6) / S


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_hybrid_gives_each_matrix_of_a_mixed_field_the_jacobi_accuracy(dtype):
    # One kernel over a field that mixes near-isotropic matrices (Jacobi
    # branch; in f64 some lie inside the closed form's isotropy band, where
    # the closed form alone misses these bounds), matrices a few times above
    # the threshold and ordinary ones, among them a close pair away from
    # isotropy (closed-form branch). Each matrix must meet the bounds of
    # _check_properties, eigenvalues within TOL_EPS eps S of eigvalsh of the
    # rounded input, and the projector of each root within
    # 4 TOL_EPS eps S / gap of the reference (Davis-Kahan).
    rng = np.random.default_rng(127)
    key = "f64" if dtype == ti.f64 else "f32"
    eps = _eps(dtype)
    rtol = spectral.HYBRID_JACOBI_RTOL[key]
    guard = spectral.CLOSED_FORM_ISOTROPY_RTOL[key]
    # A traceless shape whose root mean square is about 0.51: c (I + delta Q
    # shape Q^T) has p of about 0.51 delta.
    shape = np.diag([-1.0, 0.3, 0.7])
    near, in_guard, above, ordinary = [], [], [], []
    for c in (1.01, -3.0, 1.0e6):
        for delta in (64 * eps, guard / 2, rtol / 64, rtol / 2):
            Q = _random_rotation(rng)
            (in_guard if delta == guard / 2 else near).append(c * (np.eye(3) + delta * (Q @ shape @ Q.T)))
        Q = _random_rotation(rng)
        above.append(c * (np.eye(3) + 8 * rtol * (Q @ shape @ Q.T)))
    for _ in range(4):
        Q = _random_rotation(rng)
        lam = np.array([-1.0, 0.0, 1.0]) + rng.uniform(-0.3, 0.3, 3)
        ordinary.append(10.0 ** rng.uniform(-3, 3) * (Q @ np.diag(lam) @ Q.T))
    for spectrum in ((-1.0, 0.5, 0.5 * (1 + 2.0**-20)), (2.0, 2.0 * (1 + 2.0**-30), 5.0)):
        Q = _random_rotation(rng)
        ordinary.append(Q @ np.diag(spectrum) @ Q.T)
    jacobi_side = near + in_guard
    mats = np.array(jacobi_side + above + ordinary)
    A = _rounded(mats, dtype)
    p = _scaled_deviator_rms(A)
    n_jacobi = len(jacobi_side)
    assert np.all(p[:n_jacobi] <= rtol / 2), "a near-isotropic matrix is not on the Jacobi branch"
    assert np.all(p[n_jacobi:] >= 2 * rtol), "an ordinary matrix is not on the closed-form branch"

    out = _decompose(mats, dtype, "hybrid")
    _check_properties(A, out, dtype)
    scale = np.abs(A).max(axis=(1, 2))
    for i in range(len(A)):
        w, V = np.linalg.eigh(A[i])
        np.testing.assert_allclose(out["evals"][i], w, rtol=0, atol=TOL_EPS * eps * scale[i], err_msg=f"matrix {i}")
        for k in range(3):
            gap = min(abs(w[k] - w[j]) for j in range(3) if j != k)
            if gap > 0:
                np.testing.assert_allclose(
                    _cluster_projector(out["evecs"][i], [k]),
                    np.outer(V[:, k], V[:, k]),
                    rtol=0,
                    atol=4 * TOL_EPS * eps * scale[i] / gap,
                    err_msg=f"projector {k} of matrix {i}",
                )

    if dtype == ti.f64:
        # The same bounds separate the methods: inside its isotropy band the
        # closed form returns the mean, and the discarded deviator (entries of
        # about 0.5 delta c, with delta = 5e-13) is far above TOL_EPS eps S.
        k0 = len(near)
        closed = _decompose(np.array(in_guard), dtype, "closed_form")
        rec = np.abs(closed["recon"] - A[k0:n_jacobi]).max(axis=(1, 2))
        assert np.all(rec > TOL_EPS * eps * scale[k0:n_jacobi])


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_closed_form_tight_meets_the_jacobi_bounds_near_isotropy(dtype):
    # Scaled deviator norms p from just above the tight guard (8 eps) through
    # the band of CLOSED_FORM_ISOTROPY_RTOL to sqrt(eps): the trigonometric
    # path must meet the bounds of _check_properties and eigenvalues within
    # TOL_EPS eps S of eigvalsh of the rounded input. Inside the tight guard
    # (p of 2 eps) the mean must meet them too.
    rng = np.random.default_rng(131)
    eps = _eps(dtype)
    key = "f64" if dtype == ti.f64 else "f32"
    shape = np.diag([-1.0, 0.3, 0.7])  # root mean square about 0.51
    deltas = [4 * eps, 32 * eps, 256 * eps, spectral.CLOSED_FORM_ISOTROPY_RTOL[key], np.sqrt(eps)]
    mats = []
    for c in (1.01, -3.0, 1.0e6):
        for delta in deltas:
            Q = _random_rotation(rng)
            mats.append(c * (np.eye(3) + delta * (Q @ shape @ Q.T)))
    A = _rounded(mats, dtype)
    out = _decompose(np.array(mats), dtype, "closed_form_tight")
    _check_properties(A, out, dtype)
    scale = np.abs(A).max(axis=(1, 2))
    for i in range(len(A)):
        w = np.linalg.eigvalsh(A[i])
        np.testing.assert_allclose(out["evals"][i], w, rtol=0, atol=TOL_EPS * eps * scale[i], err_msg=f"matrix {i}")


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("method", METHODS)
def test_value_made_in_serial_part_is_read_in_parallel_loop(method):
    # f64 members of odd size (3 and 9 elements) next to i32 values, made at
    # the top level of the kernel and read in a parallel loop of odd length:
    # they cross the task boundary as global temporaries.
    n = 33
    mat = np.array([[4.0, 1.0, -2.0], [1.0, 2.0, 0.5], [-2.0, 0.5, -3.0]])
    A = ti.Matrix.field(3, 3, ti.f64, shape=())
    A.from_numpy(mat)
    tag = ti.field(ti.i32, shape=())
    tag[None] = 5
    evals = ti.Vector.field(3, ti.f64, shape=n)
    evecs = ti.Matrix.field(3, 3, ti.f64, shape=n)
    status = ti.field(ti.i32, shape=n)
    tags = ti.field(ti.i32, shape=n)
    evals_only = ti.Vector.field(3, ti.f64, shape=n)
    status_only = ti.field(ti.i32, shape=n)

    @ti.kernel
    def run():
        k = tag[None]
        r = spectral.sym_eig3(A[None], method=method)
        e, s = spectral.sym_eigvals3(A[None], method=method)
        for i in range(n):
            tags[i] = k
            evals[i] = r.evals
            evecs[i] = r.evecs
            status[i] = r.status
            evals_only[i] = e
            status_only[i] = s

    run()
    out = {
        "evals": evals.to_numpy(),
        "evecs": evecs.to_numpy(),
        "status": status.to_numpy(),
        "evals_only": evals_only.to_numpy(),
        "status_only": status_only.to_numpy(),
    }
    assert np.all(tags.to_numpy() == 5)
    for key, values in out.items():
        assert np.array_equal(values, np.broadcast_to(values[0], values.shape)), key
    _check_properties(np.broadcast_to(mat, (n, 3, 3)), out, ti.f64)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_value_passes_through_ti_func(dtype, method):
    mats = np.array([[[4.0, 1.0, -2.0], [1.0, 2.0, 0.5], [-2.0, 0.5, -3.0]], np.diag([1.0, 1.0, 2.0])])
    n = len(mats)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    A.from_numpy(mats.astype(_np(dtype)))
    evals = ti.Vector.field(3, dtype, shape=n)
    evecs = ti.Matrix.field(3, 3, dtype, shape=n)
    status = ti.field(ti.i32, shape=n)
    changed_evals = ti.Vector.field(3, dtype, shape=n)
    changed_status = ti.field(ti.i32, shape=n)
    after_copy = ti.field(ti.i32, shape=n)
    ok = ti.field(ti.i32, shape=n)
    recon = ti.Matrix.field(3, 3, dtype, shape=n)

    @ti.func
    def make(M):
        return spectral.sym_eig3(M, method=method)

    @ti.func
    def changed(r):
        r.status = 9
        r.evals[0] = -r.evals[0]
        return r

    @ti.func
    def rebuilt(r):
        return spectral.eig3_reconstruct(r)

    @ti.kernel
    def run():
        for i in A:
            r = make(A[i])
            r2 = changed(r)
            copy = r
            copy.status = 5
            ok[i] = 0
            if r.ok:
                ok[i] = 1
            evals[i] = r.evals
            evecs[i] = r.evecs
            status[i] = r.status
            changed_evals[i] = r2.evals
            changed_status[i] = r2.status
            after_copy[i] = copy.status
            recon[i] = rebuilt(r)

    run()
    out = {
        "evals": evals.to_numpy().astype(np.float64),
        "evecs": evecs.to_numpy().astype(np.float64),
        "status": status.to_numpy(),
        "recon": recon.to_numpy().astype(np.float64),
    }
    _check_properties(_rounded(mats, dtype), out, dtype)
    assert np.all(ok.to_numpy() == 1)
    assert np.all(changed_status.to_numpy() == 9)
    assert np.all(after_copy.to_numpy() == 5)
    expected = evals.to_numpy().copy()
    expected[:, 0] = -expected[:, 0]
    assert np.array_equal(changed_evals.to_numpy(), expected)


# Spectral functions of a SymEig3. The reference is V diag(f(w)) V^T from
# numpy's f64 eigh of the input rounded to the tested dtype. The error of
# f(A) is bounded by the error of the decomposition (TOL_EPS eps times the
# largest entry, as above) times the largest divided difference of f on the
# spectrum (Daleckii-Krein); where two roots are closer than that error, or
# f is not smooth (the floors, sqrt at 0), the secant of f over the error
# interval stands for the derivative. A further TOL_EPS eps times max |f|
# covers the rounding of the values themselves.

FUNCTIONS = ("spd_log", "sym_exp", "sym_sqrt", "sym_invsqrt")


def _scalar_function(name, floor):
    return {
        "spd_log": lambda a: np.log(np.maximum(a, floor)),
        "sym_exp": np.exp,
        "sym_sqrt": lambda a: np.sqrt(np.maximum(a, 0.0)),
        "sym_invsqrt": lambda a: 1.0 / np.sqrt(np.maximum(a, floor)),
    }[name]


def _divided_difference_bound(f, w, delta):
    bound = 0.0
    for i in range(3):
        for j in range(3):
            if i != j and abs(w[i] - w[j]) > 2 * delta:
                bound = max(bound, abs(f(w[i]) - f(w[j])) / abs(w[i] - w[j]))
            else:
                bound = max(bound, abs(f(w[i] + delta) - f(w[i])) / delta, abs(f(w[i]) - f(w[i] - delta)) / delta)
    return bound


def _function_tolerance(f, w, scale, dtype):
    eps = _eps(dtype)
    delta = TOL_EPS * eps * scale
    return 4 * (3 * delta * _divided_difference_bound(f, w, delta) + TOL_EPS * eps * np.abs(f(w)).max())


def _energies(w, lam, mu):
    tr = w.sum()
    pos = 0.5 * lam * max(tr, 0.0) ** 2 + mu * np.sum(np.maximum(w, 0.0) ** 2)
    neg = 0.5 * lam * min(tr, 0.0) ** 2 + mu * np.sum(np.minimum(w, 0.0) ** 2)
    return pos, neg


def _spectral_outputs(mats, dtype, method, floor, lam, mu):
    """Every function of one sym_eig3 per matrix, in one kernel, with Python and kernel floors."""
    n = len(mats)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    A.from_numpy(np.ascontiguousarray(np.asarray(mats).astype(_np(dtype))))
    fl = ti.field(dtype, shape=())
    fl[None] = floor

    def mat():
        return ti.Matrix.field(3, 3, dtype, shape=n)

    log_m, log_k, exp_m, sqrt_m, inv_m, inv_k, apply_m, ident_m = (mat() for _ in range(8))
    psi_pos = ti.field(dtype, shape=n)
    psi_neg = ti.field(dtype, shape=n)
    pv = ti.Vector.field(3, dtype, shape=n)
    status = ti.field(ti.i32, shape=n)

    @ti.kernel
    def run():
        for i in A:
            r = spectral.sym_eig3(A[i], method=method)
            log_m[i] = spectral.spd_log(r, floor)
            log_k[i] = spectral.spd_log(r, fl[None])
            exp_m[i] = spectral.sym_exp(r)
            sqrt_m[i] = spectral.sym_sqrt(r)
            inv_m[i] = spectral.sym_invsqrt(r, floor)
            inv_k[i] = spectral.sym_invsqrt(r, fl[None])
            apply_m[i] = spectral.eig3_apply(r, 2 * r.evals[0] + 1, 2 * r.evals[1] + 1, 2 * r.evals[2] + 1)
            ident_m[i] = spectral.eig3_apply(r, 1, 1, 1)
            pos, neg = spectral.spectral_energies(r, lam, mu)
            psi_pos[i] = pos
            psi_neg[i] = neg
            pv[i] = spectral.principal_values(A[i], method=method)
            status[i] = r.status

    run()

    def get(f):
        return f.to_numpy().astype(np.float64)

    return {
        "spd_log": get(log_m),
        "spd_log_kernel_floor": get(log_k),
        "sym_exp": get(exp_m),
        "sym_sqrt": get(sqrt_m),
        "sym_invsqrt": get(inv_m),
        "sym_invsqrt_kernel_floor": get(inv_k),
        "apply": get(apply_m),
        "identity": get(ident_m),
        "psi": np.stack([get(psi_pos), get(psi_neg)], axis=1),
        "principal_values": get(pv),
        "status": status.to_numpy(),
    }


def _check_functions(A, out, dtype, floor, lam, mu, exact_spectra=None):
    """Each output against its reference; ``exact_spectra`` (diagonals) replaces eigh where given."""
    eps = _eps(dtype)
    assert np.all(out["status"] == spectral.STATUS_OK)
    for k, a in enumerate(A):
        scale = np.abs(a).max()
        if exact_spectra is None:
            w, V = np.linalg.eigh(a)
        else:
            d = exact_spectra[k]
            order = np.argsort(d, kind="stable")
            w, V = d[order], np.eye(3)[:, order]
        for name in FUNCTIONS:
            f = _scalar_function(name, floor)
            ref = (V * f(w)) @ V.T
            tol = _function_tolerance(f, w, scale, dtype)
            got = out[name][k]
            assert np.array_equal(got, got.T), name
            np.testing.assert_allclose(got, ref, rtol=0, atol=tol, err_msg=f"{name} of matrix {k}")
            kernel_floor = out.get(name + "_kernel_floor")
            if kernel_floor is not None:
                np.testing.assert_allclose(kernel_floor[k], ref, rtol=0, atol=tol, err_msg=f"{name}, kernel floor")
        f = lambda x: 2 * x + 1
        np.testing.assert_allclose(
            out["apply"][k], (V * f(w)) @ V.T, rtol=0, atol=_function_tolerance(f, w, scale, dtype)
        )
        np.testing.assert_allclose(out["identity"][k], np.eye(3), rtol=0, atol=4 * TOL_EPS * eps)
        np.testing.assert_allclose(out["principal_values"][k], w, rtol=0, atol=TOL_EPS * eps * scale)
        delta = TOL_EPS * eps * scale
        wmax = np.abs(w).max() + delta
        psi_tol = 12 * delta * (3 * abs(lam) * 3 * wmax + 2 * abs(mu) * wmax) + TOL_EPS * eps * (
            abs(lam) * 4.5 + abs(mu) * 3
        ) * wmax**2
        np.testing.assert_allclose(out["psi"][k], _energies(w, lam, mu), rtol=0, atol=psi_tol)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_functions_of_diagonal_input_are_the_scalar_functions_of_the_diagonal(dtype, method):
    # The floor 0.25 is met exactly, crossed and undercut; zero, negative and
    # repeated entries.
    floor, lam, mu = 0.25, 1.5, 0.75
    diagonals = []
    for d in ((3.0, -1.0, 0.5), (2.0, 2.0, 4.0), (-1.0, 0.25, 0.25), (1.5, 1.5, 1.5), (0.0, 0.0, -2.5), (0.25, 1.0, 2.0)):
        diagonals.extend(sorted(set(itertools.permutations(d))))
    diagonals = _rounded(np.array(diagonals), dtype)
    mats = np.array([np.diag(d) for d in diagonals])
    out = _spectral_outputs(mats, dtype, method, floor, lam, mu)
    _check_functions(mats, out, dtype, floor, lam, mu, exact_spectra=diagonals)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_one_decomposition_feeds_every_function_on_rotated_input(dtype, method):
    # Rotated spectra: mixed signs, roots below and at the floor, a
    # semidefinite matrix whose zero roots may come out negative by rounding,
    # a double root, and random well-separated SPD matrices over four decades
    # (up to about 33, so exp stays finite in f32).
    rng = np.random.default_rng(53)
    floor, lam, mu = 0.125, 2.0, 0.5
    mats = []
    for spectrum in ((-1.0, 0.0, 2.0), (0.0, 0.0, 3.0), (0.125, 1.0, 1.0), (-2.0, -0.5, 1.5), (0.5, 0.5, 3.0)):
        Q = _random_rotation(rng)
        mats.append(Q @ np.diag(spectrum) @ Q.T)
    for _ in range(8):
        Q = _random_rotation(rng)
        mats.append(10.0 ** rng.uniform(-3, 1) * (Q @ np.diag([1.0, 2.0, 3.0] + rng.uniform(-0.3, 0.3, 3)) @ Q.T))
    mats = np.array(mats)
    out = _spectral_outputs(mats, dtype, method, floor, lam, mu)
    _check_functions(_rounded(mats, dtype), out, dtype, floor, lam, mu)
    for name in FUNCTIONS:
        assert np.all(np.isfinite(out[name])), name


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_round_trips_on_well_conditioned_input(dtype, method):
    rng = np.random.default_rng(59)
    n = 12
    B, P = [], []
    for _ in range(n):
        Q = _random_rotation(rng)
        B.append(Q @ np.diag(rng.uniform(-1.0, 1.0, 3)) @ Q.T)
        Q = _random_rotation(rng)
        P.append(10.0 ** rng.uniform(-2, 2) * (Q @ np.diag(rng.uniform(1.0, 2.0, 3)) @ Q.T))
    B, P = np.array(B), np.array(P)
    Bf = ti.Matrix.field(3, 3, dtype, shape=n)
    Pf = ti.Matrix.field(3, 3, dtype, shape=n)
    Bf.from_numpy(B.astype(_np(dtype)))
    Pf.from_numpy(P.astype(_np(dtype)))
    back, square, whitened, product = (ti.Matrix.field(3, 3, dtype, shape=n) for _ in range(4))

    @ti.kernel
    def run():
        for i in Bf:
            E = spectral.sym_exp(spectral.sym_eig3(Bf[i], method=method))
            back[i] = spectral.spd_log(spectral.sym_eig3(E, method=method), 1e-30)
            rp = spectral.sym_eig3(Pf[i], method=method)
            S = spectral.sym_sqrt(rp)
            R = spectral.sym_invsqrt(rp, 1e-30)
            square[i] = S @ S
            whitened[i] = R @ Pf[i] @ R
            product[i] = R @ S

    run()
    eps = _eps(dtype)
    Bd, Pd = _rounded(B, dtype), _rounded(P, dtype)
    # log(exp(B)): spectra of B in [-1, 1] and of exp(B) in [1/e, e]; each
    # decomposition errs by TOL_EPS eps times the scale, amplified by the
    # divided differences of exp and of log (at most e each): about
    # TOL_EPS eps (e**2 + e) < 16 TOL_EPS eps.
    np.testing.assert_allclose(back.to_numpy().astype(np.float64), Bd, rtol=0, atol=16 * TOL_EPS * eps)
    for k in range(n):
        w = np.linalg.eigvalsh(Pd[k])
        kappa = w[-1] / w[0]
        scale = np.abs(Pd[k]).max()
        # sqrt: divided differences up to 1 / (2 sqrt(lmin)), times 2 |S|:
        # sqrt(kappa) TOL_EPS eps scale, with margin.
        np.testing.assert_allclose(
            square.to_numpy()[k].astype(np.float64), Pd[k], rtol=0, atol=8 * np.sqrt(kappa) * TOL_EPS * eps * scale
        )
        # invsqrt: R P R - I and R S - I are dimensionless; their error is of
        # order kappa**2 TOL_EPS eps (kappa <= 2 here).
        tol = 4 * kappa**2 * TOL_EPS * eps
        np.testing.assert_allclose(whitened.to_numpy()[k].astype(np.float64), np.eye(3), rtol=0, atol=tol)
        np.testing.assert_allclose(product.to_numpy()[k].astype(np.float64), np.eye(3), rtol=0, atol=tol)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_functions_in_ti_func_and_parallel_loop_on_serial_value(dtype, method):
    n = 33
    mat = np.array([[4.0, 1.0, -2.0], [1.0, 2.0, 0.5], [-2.0, 0.5, -3.0]])
    floor, lam, mu = 0.125, 2.0, 0.75
    A = ti.Matrix.field(3, 3, dtype, shape=())
    A.from_numpy(mat.astype(_np(dtype)))
    log_m, exp_m, sqrt_m, inv_m, apply_m, ident_m = (ti.Matrix.field(3, 3, dtype, shape=n) for _ in range(6))
    psi_pos = ti.field(dtype, shape=n)
    psi_neg = ti.field(dtype, shape=n)
    pv = ti.Vector.field(3, dtype, shape=n)
    status = ti.field(ti.i32, shape=n)

    @ti.func
    def functions(r):
        return spectral.spd_log(r, 0.125), spectral.sym_exp(r), spectral.sym_sqrt(r), spectral.sym_invsqrt(r, 0.125)

    @ti.func
    def energies(r):
        return spectral.spectral_energies(r, 2.0, 0.75)

    @ti.kernel
    def run():
        r = spectral.sym_eig3(A[None], method=method)
        values = spectral.principal_values(A[None], method=method)
        for i in range(n):
            L, E, S, R = functions(r)
            log_m[i] = L
            exp_m[i] = E
            sqrt_m[i] = S
            inv_m[i] = R
            apply_m[i] = spectral.eig3_apply(r, 2 * r.evals[0] + 1, 2 * r.evals[1] + 1, 2 * r.evals[2] + 1)
            ident_m[i] = spectral.eig3_apply(r, 1, 1, 1)
            pos, neg = energies(r)
            psi_pos[i] = pos
            psi_neg[i] = neg
            pv[i] = values
            status[i] = r.status

    run()

    def get(f):
        return f.to_numpy().astype(np.float64)

    out = {
        "spd_log": get(log_m),
        "sym_exp": get(exp_m),
        "sym_sqrt": get(sqrt_m),
        "sym_invsqrt": get(inv_m),
        "apply": get(apply_m),
        "identity": get(ident_m),
        "psi": np.stack([get(psi_pos), get(psi_neg)], axis=1),
        "principal_values": get(pv),
        "status": status.to_numpy(),
    }
    for key, values in out.items():
        assert np.array_equal(values, np.broadcast_to(values[0], values.shape)), key
    _check_functions(np.broadcast_to(_rounded(mat, dtype), (n, 3, 3)), out, dtype, floor, lam, mu)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_functions_give_zeros_unless_status_ok(dtype, method):
    A = ti.Matrix.field(3, 3, dtype, shape=2)
    bad = np.array([[[np.nan, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], np.eye(3)])
    bad[1, 0, 2] = bad[1, 2, 0] = np.inf
    A.from_numpy(bad.astype(_np(dtype)))
    mats = ti.Matrix.field(3, 3, dtype, shape=(3, 5))
    psi = ti.field(dtype, shape=(3, 2))
    pv = ti.Vector.field(3, dtype, shape=2)
    status = ti.field(ti.i32, shape=3)

    @ti.func
    def record(row, r):
        mats[row, 0] = spectral.spd_log(r, 1e-3)
        mats[row, 1] = spectral.sym_exp(r)
        mats[row, 2] = spectral.sym_sqrt(r)
        mats[row, 3] = spectral.sym_invsqrt(r, 1e-3)
        mats[row, 4] = spectral.eig3_apply(r, 1, 2, 3)
        pos, neg = spectral.spectral_energies(r, 1.0, 1.0)
        psi[row, 0] = pos
        psi[row, 1] = neg
        status[row] = r.status

    @ti.kernel
    def run():
        for k in ti.static(range(2)):
            record(k, spectral.sym_eig3(A[k], method=method))
            pv[k] = spectral.principal_values(A[k], method=method)
        # A value with a non-zero status whose members are not zero: exp of
        # its eigenvalues overflows, and the output is still zero.
        e = ti.Vector([1.0e3, 2.0e3, 3.0e3], dt=dtype)
        record(2, spectral.SymEig3.from_tuple((e, ti.Matrix.identity(dtype, 3), 1), dtype))

    run()
    assert np.array_equal(status.to_numpy(), [spectral.STATUS_NONFINITE, spectral.STATUS_NONFINITE, 1])
    assert np.all(mats.to_numpy() == 0.0)
    assert np.all(psi.to_numpy() == 0.0)
    assert np.all(pv.to_numpy() == 0.0)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
def test_function_argument_errors():
    M2 = ti.Matrix.field(2, 2, ti.f64, shape=())
    v3 = ti.Vector.field(3, ti.f64, shape=())
    Mi = ti.Matrix.field(3, 3, ti.i32, shape=())
    M = ti.Matrix.field(3, 3, ti.f64, shape=())
    M32 = ti.Matrix.field(3, 3, ti.f32, shape=())
    s32 = ti.field(ti.f32, shape=())
    s64 = ti.field(ti.f64, shape=())
    assert inspect.signature(spectral.principal_values).parameters["method"].default == "closed_form_tight"
    for field, message in (
        (M2, r"principal_values: A must be a \(3, 3\) matrix, got shape \(2, 2\)"),
        (v3, r"principal_values: A must be a \(3, 3\) matrix, got shape \(3,\)"),
        (Mi, r"principal_values supports f32 and f64, got i32"),
    ):
        with pytest.raises(ti.TaichiTypeError, match=message):
            _error_kernel(spectral.principal_values, field)()
    for bad in ("qr", 3, None):
        with pytest.raises(
            ti.TaichiSyntaxError,
            match=r"principal_values: method must be 'closed_form_tight', 'closed_form', 'jacobi' or 'hybrid'",
        ):
            _error_kernel(lambda A, bad=bad: spectral.principal_values(A, method=bad), M)()

    for name, call in (
        ("eig3_apply", lambda A: spectral.eig3_apply(A, 1.0, 1.0, 1.0)),
        ("spd_log", lambda A: spectral.spd_log(A, 1.0)),
        ("sym_exp", spectral.sym_exp),
        ("sym_sqrt", spectral.sym_sqrt),
        ("sym_invsqrt", lambda A: spectral.sym_invsqrt(A, 1.0)),
        ("spectral_energies", lambda A: spectral.spectral_energies(A, 1.0, 1.0)),
    ):
        with pytest.raises(ti.TaichiTypeError, match=rf"{name} needs a SymEig3, got"):
            _error_kernel(call, M)()

    def with_r(field, call, extra=s64):
        # ``call(r, x)`` with ``x = extra[None]`` read in the kernel body.
        @ti.kernel
        def run():
            call(spectral.sym_eig3(field[None]), extra[None])

        return run

    for name in ("spd_log", "sym_invsqrt"):
        op = getattr(spectral, name)
        # Not positive, not finite, subnormal, bool.
        for bad in (0.0, -1.0, float("inf"), float("nan"), 1e-310, True):
            with pytest.raises(ti.TaichiTypeError, match=rf"{name}: floor must be"):
                with_r(M, lambda r, x, op=op, bad=bad: op(r, bad))()
        # 1e-300 is a normal f64 number but zero in f32.
        with_r(M, lambda r, x, op=op: op(r, 1e-300))()
        with pytest.raises(ti.TaichiTypeError, match=rf"{name}: floor must be a positive normal finite number of f32"):
            with_r(M32, lambda r, x, op=op: op(r, 1e-300))()
        with pytest.raises(ti.TaichiTypeError, match=rf"{name}: floor must be a scalar of f64, got shape \(\) of f32"):
            with_r(M, lambda r, x, op=op: op(r, x), s32)()
        with pytest.raises(ti.TaichiTypeError, match=rf"{name}: floor must be a scalar of f64, got shape \(3,\)"):
            with_r(M, lambda r, x, op=op: op(r, x), v3)()
        with_r(M, lambda r, x, op=op: op(r, x), s64)()
    with pytest.raises(ti.TaichiTypeError, match=r"eig3_apply: f2 must be a scalar of f64, got shape \(\) of f32"):
        with_r(M, lambda r, x: spectral.eig3_apply(r, 1.0, 1.0, x), s32)()
    with pytest.raises(ti.TaichiTypeError, match=r"spectral_energies: lam must be a scalar of f64, got shape \(3,\)"):
        with_r(M, lambda r, x: spectral.spectral_energies(r, x, 1.0), v3)()
    with pytest.raises(ti.TaichiTypeError, match=r"spectral_energies: mu must be a number or a scalar of f64"):
        with_r(M, lambda r, x: spectral.spectral_energies(r, 1.0, False))()


# Derivatives of spectral functions. The reference for a pair of roots is the
# divided difference of the scalar function in f64, in a form that does not
# cancel for close roots (log1p, expm1, 1 / (sqrt a + sqrt b)); log and sqrt
# take it at the roots raised to the floor, as the operations do.

DERIVATIVE_FLOOR = 0.0625
TANGENTS = ("dlog", "dexp", "dsqrt", "positive_part_tangent")
H_SYM = np.array([[1.0, 0.5, -0.25], [0.5, -1.0, 0.75], [-0.25, 0.75, 0.5]])
H_GENERAL = np.array([[0.5, -1.0, 0.25], [0.75, 1.0, -0.5], [-0.25, 0.125, -0.75]])


def _dd_log(a, b):
    return 1.0 / a if a == b else np.log1p((a - b) / b) / (a - b)


def _dd_exp(a, b):
    return np.exp(a) if a == b else np.exp(b) * np.expm1(a - b) / (a - b)


def _dd_sqrt(a, b):
    return 1.0 / (np.sqrt(a) + np.sqrt(b))


def _dd_positive(a, b):
    if a == b:
        return 1.0 if a > 0.0 else 0.0
    return (max(a, 0.0) - max(b, 0.0)) / (a - b)


# name: (divided difference, f, |f''| on the roots or None, floored roots,
# near-pair table, scale at least one)
_TANGENT_SPECS = {
    "dlog": (_dd_log, np.log, lambda x: 1.0 / x**2, True, spectral.DIVIDED_DIFFERENCE_NEAR_RTOL, False),
    "dexp": (_dd_exp, np.exp, np.exp, False, spectral.DIVIDED_DIFFERENCE_NEAR_RTOL, True),
    "dsqrt": (_dd_sqrt, np.sqrt, lambda x: 0.25 * x**-1.5, True, spectral.DIVIDED_DIFFERENCE_NEAR_RTOL, False),
    "positive_part_tangent": (
        _dd_positive,
        lambda x: np.maximum(x, 0.0),
        None,
        False,
        spectral.POSITIVE_PART_EQUAL_RTOL,
        False,
    ),
}


def _tangent_roots(name, w):
    w = np.asarray(w, dtype=np.float64)
    return np.maximum(w, DERIVATIVE_FLOOR) if _TANGENT_SPECS[name][3] else w


def _g_reference(name, w):
    """3x3 divided differences g(w_i, w_j) of the tangent ``name``, in the order of ``w``."""
    dd = _TANGENT_SPECS[name][0]
    x = _tangent_roots(name, w)
    return np.array([[dd(x[i], x[j]) for j in range(3)] for i in range(3)])


def _g_tolerance(name, w, dtype, relative_roots=False):
    """Bound on the error of each computed g entry at the exact roots ``w`` (in the units of g).

    Rounding of g itself (TOL_EPS eps |g|); the secant's rounding loss
    eps (1 + max|f|) / gap on the pairs that take it; the limit form's
    error, at most |g| (near_rtol max(1, scale))**2, on distinct pairs that
    take it; and the decomposition's root error, TOL_EPS eps times the
    largest |root|, times the change of g with the roots: |f''| for smooth
    f, one over the smallest gap for the positive part. With
    ``relative_roots`` the roots carry only a relative error of a few
    roundings, which changes the positive part's coefficients (homogeneous
    of degree zero in the roots) by a few eps only.
    """
    _, f, d2, _, near, unit = _TANGENT_SPECS[name]
    key = "f64" if dtype == ti.f64 else "f32"
    eps = _eps(dtype)
    x = _tangent_roots(name, w)
    gmax = np.abs(_g_reference(name, w)).max()
    secant = near_err = 0.0
    gaps = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        gap = abs(x[i] - x[j])
        if gap == 0.0:
            continue
        gaps.append(gap)
        pair_scale = max(abs(x[i]), abs(x[j]), 1.0 if unit else 0.0)
        if gap <= near[key] * pair_scale:
            near_err = max(near_err, gmax * (near[key] * max(pair_scale, 1.0)) ** 2)
        else:
            secant = max(secant, (1.0 + np.abs(f(x)).max()) / gap)
    delta = TOL_EPS * eps * np.abs(w).max()
    if d2 is not None:
        root_err = 4 * delta * np.abs(d2(x)).max()
    elif relative_roots:
        root_err = 4 * TOL_EPS * eps
    else:
        root_err = 4 * delta / min(gaps) if gaps else 0.0
    return 4 * TOL_EPS * eps * (gmax + secant) + near_err + root_err


def test_derivative_thresholds():
    assert dict(spectral.DIVIDED_DIFFERENCE_NEAR_RTOL) == {"f32": 2.0**-7, "f64": 1e-6}
    assert dict(spectral.POSITIVE_PART_EQUAL_RTOL) == {"f32": 2.0**-20, "f64": 1e-8}
    for table in (spectral.DIVIDED_DIFFERENCE_NEAR_RTOL, spectral.POSITIVE_PART_EQUAL_RTOL):
        with pytest.raises(TypeError):
            table["f64"] = 0.0


def _tangent_outputs(mats, dtype, method, H):
    """apply(H) and full of the four tangents, all from one sym_eig3 per matrix, in a parallel loop."""
    n = len(mats)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    A.from_numpy(np.ascontiguousarray(np.asarray(mats).astype(_np(dtype))))
    Hf = ti.Matrix.field(3, 3, dtype, shape=())
    Hf.from_numpy(np.asarray(H).astype(_np(dtype)))
    app = ti.Matrix.field(3, 3, dtype, shape=(n, 4))
    full = ti.Matrix.field(9, 9, dtype, shape=(n, 4))
    status = ti.field(ti.i32, shape=n)
    floor = DERIVATIVE_FLOOR

    @ti.kernel
    def run():
        for i in A:
            r = spectral.sym_eig3(A[i], method=method)
            Hm = Hf[None]
            app[i, 0] = spectral.dlog_apply(r, Hm, floor)
            app[i, 1] = spectral.dexp_apply(r, Hm)
            app[i, 2] = spectral.dsqrt_apply(r, Hm, floor)
            app[i, 3] = spectral.positive_part_tangent_apply(r, Hm)
            full[i, 0] = spectral.dlog_full(r, floor)
            full[i, 1] = spectral.dexp_full(r)
            full[i, 2] = spectral.dsqrt_full(r, floor)
            full[i, 3] = spectral.positive_part_tangent_full(r)
            status[i] = r.status

    run()
    return app.to_numpy().astype(np.float64), full.to_numpy().astype(np.float64), status.to_numpy()


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_tangents_of_diagonal_input_are_the_scalar_divided_differences(dtype, method):
    # For A = diag(d) the eigenvectors are the axes, so DF(A)[H] has entries
    # g(d_i, d_j) H_ij and the full tensor is diagonal with entries g(d_i, d_j)
    # at 3i + j. Separated, repeated and near pairs on both sides of the f64
    # and f32 thresholds (1 + 2**-19 is above the f64 threshold and below the
    # f32 one; 1 + 2**-40 is near in f64 and equal in f32), roots below and at
    # the floor, roots of both signs.
    base = [
        (0.5, 2.0, 3.0),
        (1.0, 1.0, 2.5),
        (2.0, 2.0, 2.0),
        (1.0, 1.0 + 2.0**-12, 3.0),
        (1.0, 1.0 + 2.0**-19, 2.0),
        (1.0, 1.0 + 2.0**-40, 2.0),
        (0.015625, 0.03125, 2.0),
        (0.0625, 0.5, 4.0),
        (-1.0, 0.5, 2.0),
        (3.0, 3.0 + 2.0**-19, -0.5),
        (-0.5, -0.5, 1.0),
        (-2.0, 1.0, 1.0),
    ]
    if method == "jacobi":
        # Jacobi does not rotate a diagonal matrix, so zero and tiny roots come
        # back exactly and the positive-part coefficients at them are
        # determined; the closed form may return them perturbed by rounding,
        # where those coefficients are not specified. -2**-60 and 2**-60 also
        # check that the exponential treats them as a near pair (coefficient
        # about 1, not the cancelled secant 0).
        base += [(-1.0, 0.0, 2.0), (0.0, 0.0, 1.5), (0.0, 0.0, -1.5), (0.0, 0.0, 0.0), (-(2.0**-60), 2.0**-60, 1.0)]
    diagonals = []
    for d in base:
        diagonals.extend(sorted(set(itertools.permutations(d))))
    diagonals = _rounded(np.array(diagonals), dtype)
    mats = np.array([np.diag(d) for d in diagonals])
    H = _rounded(H_SYM, dtype)
    app, full, status = _tangent_outputs(mats, dtype, method, H)
    assert np.all(status == spectral.STATUS_OK)
    for m, d in enumerate(diagonals):
        for k, name in enumerate(TANGENTS):
            G = _g_reference(name, d)
            # Jacobi returns the diagonal divided by and multiplied back by its
            # largest absolute entry: a relative error of two roundings.
            tol = _g_tolerance(name, d, dtype, relative_roots=method == "jacobi")
            np.testing.assert_allclose(
                app[m, k], G * H, rtol=0, atol=2 * tol * np.abs(H).max(), err_msg=f"{name}_apply at diag{tuple(d)}"
            )
            np.testing.assert_allclose(
                full[m, k], np.diag(G.ravel()), rtol=0, atol=2 * tol, err_msg=f"{name}_full at diag{tuple(d)}"
            )


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_full_contracted_equals_apply_from_one_decomposition(dtype, method):
    # One sym_eig3 per matrix feeds the values, the four tangents in both
    # forms, and the building block with f(a) = a**2, whose divided
    # differences are a_i + a_j exactly (also in the limit form, the mean of
    # 2 a_i and 2 a_j), so its derivative is A H + H A for every H.
    rng = np.random.default_rng(67)
    spectra = [(0.5, 1.25, 3.0), (1.0, 1.0, 2.5), (-1.0, 0.25, 1.0), (-1.5, 0.75, 2.0), (0.25, 2.0, 2.0)]
    spectra += [tuple(rng.uniform(0.2, 3.0, 3)) for _ in range(3)]
    mats, Hs = [], []
    for s in spectra:
        Q = _random_rotation(rng)
        mats.append(Q @ np.diag(s) @ Q.T)
        N = rng.standard_normal((3, 3))
        Hs.append([(N + N.T) / np.abs(N + N.T).max(), rng.uniform(-1.0, 1.0, (3, 3))])
    mats, Hs = np.array(mats), np.array(Hs)
    n = len(mats)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    A.from_numpy(mats.astype(_np(dtype)))
    Hf = ti.Matrix.field(3, 3, dtype, shape=(n, 2))
    Hf.from_numpy(Hs.astype(_np(dtype)))
    log_v = ti.Matrix.field(3, 3, dtype, shape=n)
    pos_v = ti.Matrix.field(3, 3, dtype, shape=n)
    full = ti.Matrix.field(9, 9, dtype, shape=(n, 5))
    app = ti.Matrix.field(3, 3, dtype, shape=(n, 5, 2))
    via = ti.Matrix.field(3, 3, dtype, shape=(n, 5, 2))
    floor = DERIVATIVE_FLOOR

    @ti.func
    def applied(r, H):
        return (
            spectral.dlog_apply(r, H, floor),
            spectral.dexp_apply(r, H),
            spectral.dsqrt_apply(r, H, floor),
            spectral.positive_part_tangent_apply(r, H),
        )

    @ti.func
    def fulls(r):
        return (
            spectral.dlog_full(r, floor),
            spectral.dexp_full(r),
            spectral.dsqrt_full(r, floor),
            spectral.positive_part_tangent_full(r),
        )

    @ti.kernel
    def run():
        for i in A:
            r = spectral.sym_eig3(A[i], method=method)
            log_v[i] = spectral.spd_log(r, floor)
            pos_v[i] = spectral.positive_part(r)
            D0, D1, D2, D3 = fulls(r)
            e = r.evals
            g = spectral.eig3_divided_differences(r, e[0] * e[0], e[1] * e[1], e[2] * e[2], 2 * e[0], 2 * e[1], 2 * e[2])
            D4 = spectral.eig3_derivative_full(r, g)
            full[i, 0] = D0
            full[i, 1] = D1
            full[i, 2] = D2
            full[i, 3] = D3
            full[i, 4] = D4
            for h in ti.static(range(2)):
                H = Hf[i, h]
                a0, a1, a2, a3 = applied(r, H)
                app[i, 0, h] = a0
                app[i, 1, h] = a1
                app[i, 2, h] = a2
                app[i, 3, h] = a3
                app[i, 4, h] = spectral.eig3_derivative_apply(r, g, H)
                via[i, 0, h] = tensors.tensor4_apply(D0, H)
                via[i, 1, h] = tensors.tensor4_apply(D1, H)
                via[i, 2, h] = tensors.tensor4_apply(D2, H)
                via[i, 3, h] = tensors.tensor4_apply(D3, H)
                via[i, 4, h] = tensors.tensor4_apply(D4, H)

    run()
    eps = _eps(dtype)
    Ad = _rounded(mats, dtype)
    Hd = _rounded(Hs, dtype)
    full_np = full.to_numpy().astype(np.float64)
    app_np = app.to_numpy().astype(np.float64)
    via_np = via.to_numpy().astype(np.float64)
    log_np = log_v.to_numpy().astype(np.float64)
    pos_np = pos_v.to_numpy().astype(np.float64)
    for i in range(n):
        w, V = np.linalg.eigh(Ad[i])
        scale = np.abs(Ad[i]).max()
        for k in range(5):
            # Exact major symmetry: the upper triangle is mirrored.
            assert np.array_equal(full_np[i, k], full_np[i, k].T)
        for h in range(2):
            H = Hd[i, h]
            for k, name in enumerate(TANGENTS):
                # The two forms sum the same products in a different order.
                gmax = np.abs(_g_reference(name, w)).max()
                np.testing.assert_allclose(
                    via_np[i, k, h], app_np[i, k, h], rtol=0, atol=2 * TOL_EPS * eps * gmax * np.abs(H).sum(),
                    err_msg=f"{name}, matrix {i}, direction {h}",
                )
            # f(a) = a**2: the secant (a_i**2 - a_j**2) / (a_i - a_j) loses
            # eps a**2 / gap on the pairs that take it; near pairs take the
            # mean of the derivatives, exact here.
            near = spectral.DIVIDED_DIFFERENCE_NEAR_RTOL["f64" if dtype == ti.f64 else "f32"]
            gaps = [
                abs(w[a] - w[b])
                for a, b in ((0, 1), (0, 2), (1, 2))
                if abs(w[a] - w[b]) > near * max(abs(w[a]), abs(w[b]))
            ]
            secant = (w**2).max() / min(gaps) if gaps else 0.0
            tol = 4 * TOL_EPS * eps * (scale + secant) * np.abs(H).sum()
            ref = Ad[i] @ H + H @ Ad[i]
            np.testing.assert_allclose(app_np[i, 4, h], ref, rtol=0, atol=tol, err_msg=f"a**2 apply, matrix {i}")
            np.testing.assert_allclose(via_np[i, 4, h], ref, rtol=0, atol=tol, err_msg=f"a**2 full, matrix {i}")
        for got, f in (
            (log_np[i], lambda a: np.log(np.maximum(a, DERIVATIVE_FLOOR))),
            (pos_np[i], lambda a: np.maximum(a, 0.0)),
        ):
            ref = (V * f(w)) @ V.T
            np.testing.assert_allclose(got, ref, rtol=0, atol=_function_tolerance(f, w, scale, dtype))


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("method", METHODS)
def test_tangents_match_central_differences_in_f64(method):
    # (F(A + t H) - F(A - t H)) / (2 t) of spd_log, sym_exp, sym_sqrt and
    # positive_part against dlog_apply, dexp_apply, dsqrt_apply and
    # positive_part_tangent_apply: a coarse check, independent of the
    # divided-difference code. Bound: the truncation error
    # t**2 / 6 |D3F[H, H, H]|, with |D3F[H, H, H]|_F <= M3 ||H||_F**3 by the
    # third-order Daleckii-Krein formula (6 times a sum of third divided
    # differences, each at most M3 / 6 with M3 the largest |f'''| over the
    # spectrum widened by the step, times products of three entries of H in
    # the eigenbasis), with a margin of four; plus the rounding of the two
    # values, TOL_EPS eps (scale max|f'| + max|f|) each, divided by t, which
    # is far smaller. The log and the square root are
    # checked on positive spectra only (with a tiny floor), the positive part
    # on spectra whose roots stay away from zero.
    rng = np.random.default_rng(61)
    t = 2.0**-14
    spectra = [(0.5, 1.25, 3.0), (1.0, 1.0, 2.5), (-1.0, 0.25, 1.0), (-1.5, 0.75, 2.0), (-1.0, -0.4, 1.2)]
    mats, Hs = [], []
    for s in spectra:
        Q = _random_rotation(rng)
        mats.append(Q @ np.diag(s) @ Q.T)
        N = rng.standard_normal((3, 3))
        Hs.append((N + N.T) / np.abs(N + N.T).max())
    mats, Hs = np.array(mats), np.array(Hs)
    n = len(mats)
    fields = {}
    for key, values in (("A", mats), ("plus", mats + t * Hs), ("minus", mats - t * Hs), ("H", Hs)):
        fields[key] = ti.Matrix.field(3, 3, ti.f64, shape=n)
        fields[key].from_numpy(values)
    Af, Pf, Mf, Hf = fields["A"], fields["plus"], fields["minus"], fields["H"]
    tangent = ti.Matrix.field(3, 3, ti.f64, shape=(n, 4))
    plus = ti.Matrix.field(3, 3, ti.f64, shape=(n, 4))
    minus = ti.Matrix.field(3, 3, ti.f64, shape=(n, 4))

    @ti.func
    def values(r):
        return spectral.spd_log(r, 1e-30), spectral.sym_exp(r), spectral.sym_sqrt(r), spectral.positive_part(r)

    @ti.kernel
    def run():
        for i in Af:
            r = spectral.sym_eig3(Af[i], method=method)
            H = Hf[i]
            tangent[i, 0] = spectral.dlog_apply(r, H, 1e-30)
            tangent[i, 1] = spectral.dexp_apply(r, H)
            tangent[i, 2] = spectral.dsqrt_apply(r, H, 1e-30)
            tangent[i, 3] = spectral.positive_part_tangent_apply(r, H)
            p0, p1, p2, p3 = values(spectral.sym_eig3(Pf[i], method=method))
            m0, m1, m2, m3 = values(spectral.sym_eig3(Mf[i], method=method))
            plus[i, 0] = p0
            plus[i, 1] = p1
            plus[i, 2] = p2
            plus[i, 3] = p3
            minus[i, 0] = m0
            minus[i, 1] = m1
            minus[i, 2] = m2
            minus[i, 3] = m3

    run()
    eps = _eps(ti.f64)
    tangent_np, plus_np, minus_np = (f.to_numpy() for f in (tangent, plus, minus))
    fd = (plus_np - minus_np) / (2 * t)
    for i, s in enumerate(spectra):
        w = np.array(s)
        hf = np.linalg.norm(Hs[i])
        lo, hi = w.min() - t * hf, w.max() + t * hf
        scale = np.abs(mats[i]).max()
        checks = {
            # k: (|f'''| bound over [lo, hi], max |f'|, max |f|)
            1: (np.exp(hi), np.exp(hi), np.exp(hi)),
        }
        if lo > 0:
            checks[0] = (2.0 / lo**3, 1.0 / lo, max(abs(np.log(lo)), abs(np.log(hi))))
            checks[2] = (0.375 * lo**-2.5, 0.5 / np.sqrt(lo), np.sqrt(hi))
        if np.abs(w).min() > 4 * t * hf:
            # Third divided differences of max(a, 0) are at most 2 / dz**2,
            # dz the smallest gap between roots of opposite sign (or the
            # distance of a root from zero, if smaller).
            dz = min([abs(a - b) for a in w for b in w if a * b < 0] + [np.abs(w).min()])
            checks[3] = (12.0 / dz**2, 1.0, np.abs(w).max())
        for k, (m3, df, fmax) in checks.items():
            tol = 4 * t**2 / 6 * m3 * hf**3 + 2 * TOL_EPS * eps * (scale * df + fmax) / t
            np.testing.assert_allclose(
                tangent_np[i, k], fd[i, k], rtol=0, atol=tol, err_msg=f"{TANGENTS[k]}, spectrum {s}"
            )


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_positive_part_tangent_on_zero_clusters_is_bounded(dtype, method):
    # Inside a cluster of roots that are zero up to rounding the coefficients
    # are only bounded: each lies in [0, 1]. The full tangent is
    # sum_ab g_ab w_ab w_ab^T with w_ab = vec(v_a v_b^T) orthonormal in R^9,
    # so its eigenvalues are the nine coefficients: checking them is
    # independent of the computed basis. Across the resolved gap to the
    # isolated root c the coefficient is the exact divided difference, 1 for
    # c > 0 and 0 for c < 0; it is read through the exact eigenvectors.
    rng = np.random.default_rng(71)
    eps = _eps(dtype)
    cases = []
    for c in (1.5, -1.5, 0.75):
        Q = _random_rotation(rng)
        cases.append((Q @ np.diag([0.0, 0.0, c]) @ Q.T, Q, c))
        d = eps * abs(c)
        # Roots of opposite sign at rounding level: their secant is 2/3.
        cases.append((Q @ np.diag([-d, 2 * d, c]) @ Q.T, Q, c))
    cases.append((np.diag([0.0, 0.0, 2.0]), np.eye(3), 2.0))
    n = len(cases)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    A.from_numpy(np.array([m for m, _, _ in cases]).astype(_np(dtype)))
    full = ti.Matrix.field(9, 9, dtype, shape=n)
    value = ti.Matrix.field(3, 3, dtype, shape=n)

    @ti.kernel
    def run():
        for i in A:
            r = spectral.sym_eig3(A[i], method=method)
            full[i] = spectral.positive_part_tangent_full(r)
            value[i] = spectral.positive_part(r)

    run()
    full_np = full.to_numpy().astype(np.float64)
    value_np = value.to_numpy().astype(np.float64)
    for i, (_, Q, c) in enumerate(cases):
        M = full_np[i]
        assert np.array_equal(M, M.T)
        coefficients = np.linalg.eigvalsh(M)
        tol = 4 * TOL_EPS * eps
        assert coefficients.min() >= -tol and coefficients.max() <= 1 + tol, (i, coefficients)
        q = Q[:, 2]
        expected = 1.0 if c > 0 else 0.0
        for u in (Q[:, 0], Q[:, 1]):
            for w in (np.outer(q, u).ravel(), np.outer(u, q).ravel()):
                assert abs(w @ M @ w - expected) <= 8 * TOL_EPS * eps, (i, w @ M @ w)
        w = np.outer(q, q).ravel()
        assert abs(w @ M @ w - expected) <= 8 * TOL_EPS * eps, (i, w @ M @ w)
        np.testing.assert_allclose(value_np[i], max(c, 0.0) * np.outer(q, q), rtol=0, atol=4 * TOL_EPS * eps * abs(c))


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_tangents_in_ti_func_and_parallel_loop_on_serial_value(dtype, method):
    n = 33
    mat = np.array([[4.0, 1.0, -2.0], [1.0, 2.0, 0.5], [-2.0, 0.5, -3.0]])
    A = ti.Matrix.field(3, 3, dtype, shape=())
    A.from_numpy(mat.astype(_np(dtype)))
    Hf = ti.Matrix.field(3, 3, dtype, shape=())
    Hf.from_numpy(H_SYM.astype(_np(dtype)))
    app = ti.Matrix.field(3, 3, dtype, shape=(n, 4))
    full = ti.Matrix.field(9, 9, dtype, shape=(n, 4))
    app_direct = ti.Matrix.field(3, 3, dtype, shape=4)
    full_direct = ti.Matrix.field(9, 9, dtype, shape=4)

    @ti.func
    def tangents(r, H):
        return (
            spectral.dlog_apply(r, H, 0.125),
            spectral.dexp_apply(r, H),
            spectral.dsqrt_apply(r, H, 0.125),
            spectral.positive_part_tangent_apply(r, H),
        )

    @ti.func
    def fulls(r):
        return (
            spectral.dlog_full(r, 0.125),
            spectral.dexp_full(r),
            spectral.dsqrt_full(r, 0.125),
            spectral.positive_part_tangent_full(r),
        )

    @ti.kernel
    def run():
        r = spectral.sym_eig3(A[None], method=method)
        H = Hf[None]
        for i in range(n):
            a0, a1, a2, a3 = tangents(r, H)
            D0, D1, D2, D3 = fulls(r)
            app[i, 0] = a0
            app[i, 1] = a1
            app[i, 2] = a2
            app[i, 3] = a3
            full[i, 0] = D0
            full[i, 1] = D1
            full[i, 2] = D2
            full[i, 3] = D3

    @ti.kernel
    def direct():
        r = spectral.sym_eig3(A[None], method=method)
        H = Hf[None]
        app_direct[0] = spectral.dlog_apply(r, H, 0.125)
        app_direct[1] = spectral.dexp_apply(r, H)
        app_direct[2] = spectral.dsqrt_apply(r, H, 0.125)
        app_direct[3] = spectral.positive_part_tangent_apply(r, H)
        full_direct[0] = spectral.dlog_full(r, 0.125)
        full_direct[1] = spectral.dexp_full(r)
        full_direct[2] = spectral.dsqrt_full(r, 0.125)
        full_direct[3] = spectral.positive_part_tangent_full(r)

    run()
    direct()
    eps = _eps(dtype)
    for got, ref in ((app, app_direct), (full, full_direct)):
        got = got.to_numpy().astype(np.float64)
        ref = ref.to_numpy().astype(np.float64)
        assert np.all(np.isfinite(got))
        assert np.array_equal(got, np.broadcast_to(got[0], got.shape))
        for k in range(4):
            # The same code compiled in two places: equal to rounding.
            np.testing.assert_allclose(got[0, k], ref[k], rtol=0, atol=TOL_EPS * eps * np.abs(ref[k]).max())


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_tangents_give_zeros_unless_status_ok(dtype, method):
    A = ti.Matrix.field(3, 3, dtype, shape=())
    bad = np.eye(3)
    bad[0, 1] = bad[1, 0] = np.nan
    A.from_numpy(bad.astype(_np(dtype)))
    mats = ti.Matrix.field(3, 3, dtype, shape=(2, 7))
    fulls = ti.Matrix.field(9, 9, dtype, shape=(2, 5))
    status = ti.field(ti.i32, shape=2)

    @ti.func
    def record(row, r):
        H = ti.Matrix([[1.0, 0.5, 0.0], [0.5, 2.0, 0.25], [0.0, 0.25, 3.0]], dt=dtype)
        G = ti.Matrix([[1.0, 2.0, 3.0], [2.0, 1.0, 4.0], [3.0, 4.0, 1.0]], dt=dtype)
        mats[row, 0] = spectral.eig3_divided_differences(r, 1.0, 2.0, 3.0, 1.0, 1.0, 1.0)
        mats[row, 1] = spectral.eig3_derivative_apply(r, G, H)
        mats[row, 2] = spectral.dlog_apply(r, H, 1e-3)
        mats[row, 3] = spectral.dexp_apply(r, H)
        mats[row, 4] = spectral.dsqrt_apply(r, H, 1e-3)
        mats[row, 5] = spectral.positive_part_tangent_apply(r, H)
        mats[row, 6] = spectral.positive_part(r)
        fulls[row, 0] = spectral.eig3_derivative_full(r, G)
        fulls[row, 1] = spectral.dlog_full(r, 1e-3)
        fulls[row, 2] = spectral.dexp_full(r)
        fulls[row, 3] = spectral.dsqrt_full(r, 1e-3)
        fulls[row, 4] = spectral.positive_part_tangent_full(r)
        status[row] = r.status

    @ti.kernel
    def run():
        record(0, spectral.sym_eig3(A[None], method=method))
        # A non-zero status with members that are not zero: the exponentials
        # overflow, and the outputs are still zero.
        e = ti.Vector([1.0e3, 2.0e3, 3.0e3], dt=dtype)
        record(1, spectral.SymEig3.from_tuple((e, ti.Matrix.identity(dtype, 3), 1), dtype))

    run()
    assert np.array_equal(status.to_numpy(), [spectral.STATUS_NONFINITE, 1])
    assert np.all(mats.to_numpy() == 0.0)
    assert np.all(fulls.to_numpy() == 0.0)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
def test_derivative_argument_errors():
    M = ti.Matrix.field(3, 3, ti.f64, shape=())
    M32 = ti.Matrix.field(3, 3, ti.f32, shape=())
    v3 = ti.Vector.field(3, ti.f64, shape=())
    s32 = ti.field(ti.f32, shape=())
    s64 = ti.field(ti.f64, shape=())

    for name, call in (
        ("eig3_divided_differences", lambda A: spectral.eig3_divided_differences(A, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)),
        ("eig3_derivative_apply", lambda A: spectral.eig3_derivative_apply(A, A, A)),
        ("eig3_derivative_full", lambda A: spectral.eig3_derivative_full(A, A)),
        ("dlog_apply", lambda A: spectral.dlog_apply(A, A, 1.0)),
        ("dlog_full", lambda A: spectral.dlog_full(A, 1.0)),
        ("dexp_apply", lambda A: spectral.dexp_apply(A, A)),
        ("dexp_full", spectral.dexp_full),
        ("dsqrt_apply", lambda A: spectral.dsqrt_apply(A, A, 1.0)),
        ("dsqrt_full", lambda A: spectral.dsqrt_full(A, 1.0)),
        ("positive_part", spectral.positive_part),
        ("positive_part_tangent_apply", lambda A: spectral.positive_part_tangent_apply(A, A)),
        ("positive_part_tangent_full", spectral.positive_part_tangent_full),
    ):
        with pytest.raises(ti.TaichiTypeError, match=rf"{name} needs a SymEig3, got"):
            _error_kernel(call, M)()

    def with_r(call, extra):
        # ``call(r, x)`` with ``x = extra[None]`` read in the kernel body.
        @ti.kernel
        def run():
            call(spectral.sym_eig3(M[None]), extra[None])

        return run

    def eye():
        return ti.Matrix.identity(ti.f64, 3)

    for name, role, call in (
        ("dlog_apply", "H", lambda r, x: spectral.dlog_apply(r, x, 1.0)),
        ("dexp_apply", "H", spectral.dexp_apply),
        ("dsqrt_apply", "H", lambda r, x: spectral.dsqrt_apply(r, x, 1.0)),
        ("positive_part_tangent_apply", "H", spectral.positive_part_tangent_apply),
        ("eig3_derivative_apply", "H", lambda r, x: spectral.eig3_derivative_apply(r, eye(), x)),
        ("eig3_derivative_apply", "g", lambda r, x: spectral.eig3_derivative_apply(r, x, eye())),
        ("eig3_derivative_full", "g", spectral.eig3_derivative_full),
    ):
        for extra, got in ((v3, r"\(3,\) of f64"), (M32, r"\(3, 3\) of f32"), (s64, r"\(\) of f64")):
            with pytest.raises(ti.TaichiTypeError, match=rf"{name}: {role} must be a \(3, 3\) matrix of f64, got shape {got}"):
                with_r(call, extra)()
        with_r(call, M)()

    for name in ("dlog_apply", "dlog_full", "dsqrt_apply", "dsqrt_full"):
        op = getattr(spectral, name)
        if name.endswith("_apply"):

            def call(r, floor, op=op):
                return op(r, eye(), floor)

        else:

            def call(r, floor, op=op):
                return op(r, floor)

        for bad in (0.0, -1.0, float("inf"), float("nan"), 1e-310, True):
            with pytest.raises(ti.TaichiTypeError, match=rf"{name}: floor must be"):
                with_r(lambda r, x, call=call, bad=bad: call(r, bad), s64)()
        with pytest.raises(ti.TaichiTypeError, match=rf"{name}: floor must be a scalar of f64, got shape \(\) of f32"):
            with_r(call, s32)()
        with_r(call, s64)()

    with pytest.raises(
        ti.TaichiTypeError, match=r"eig3_divided_differences: f2 must be a scalar of f64, got shape \(\) of f32"
    ):
        with_r(lambda r, x: spectral.eig3_divided_differences(r, 1.0, 1.0, x, 1.0, 1.0, 1.0), s32)()
    with pytest.raises(ti.TaichiTypeError, match=r"eig3_divided_differences: d1 must be a number or a scalar of f64"):
        with_r(lambda r, x: spectral.eig3_divided_differences(r, 1.0, 1.0, 1.0, 1.0, True, 1.0), s64)()


# Eigenvalue-only scaled Jacobi and its gap rule, skew exponential, symmetric
# exponential of a matrix, polar decomposition and its rotation derivative,
# SVD and the dominant projector: errors, statuses and payloads outside the
# domain, and identities that need no reference data. Decompositions are
# compared only through quantities that do not depend on the signs of the
# columns: reconstruction, orthogonality, singular values and stretches, and
# R itself, which is unique for nonsingular F. Polar works on F itself (scaled
# Newton or QDWH) and SVD on its stretch, so their bounds carry
# kappa = s_max / s_min, not its square; the rank-loss route of SVD goes
# through F^T F.


def _proper_rotation(rng):
    Q = _random_rotation(rng)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def _scaled_jacobi_np(A, np_dtype):
    """The ported eight-sweep eigenvalue algorithm in numpy scalars of ``np_dtype``, as float64."""
    t = np_dtype
    a = np.array(A, dtype=t)
    zero, one = t(0.0), t(1.0)
    scale = max(abs(a[0, 0]), abs(a[1, 1]), abs(a[2, 2]), abs(a[0, 1]), abs(a[0, 2]), abs(a[1, 2]))
    if not scale > zero:
        return np.zeros(3)
    s = np.array([[a[i, j] / scale for j in range(3)] for i in range(3)], dtype=t)
    for _ in range(8):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            r = 3 - p - q
            off = s[p, q]
            tan, cs, sn = zero, one, zero
            if off != zero:
                d = s[q, q] - s[p, p]
                root = np.sqrt(d * d + t(4.0) * off * off)
                den = d - root if d < zero else d + root
                if den != zero:
                    tan = t(2.0) * off / den
                    cs = one / np.sqrt(one + tan * tan)
                    sn = tan * cs
            cp, cq = s[r, p], s[r, q]
            s[p, p] = s[p, p] - tan * off
            s[q, q] = s[q, q] + tan * off
            s[p, q] = s[q, p] = zero
            s[r, p] = s[p, r] = cs * cp - sn * cq
            s[r, q] = s[q, r] = sn * cp + cs * cq
    e = [s[0, 0], s[1, 1], s[2, 2]]
    for i, j in ((0, 1), (1, 2), (0, 1)):
        if e[i] > e[j]:
            e[i], e[j] = e[j], e[i]
    return np.array([x * scale for x in e], dtype=t).astype(np.float64)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_scaled_jacobi_is_the_ported_algorithm(dtype):
    # Random, clustered, graded, near-isotropic and diagonal matrices over six
    # decades. The kernel and a numpy transcription of the ported algorithm in
    # the same dtype agree to a few roundings (the compiled code may contract
    # products differently); sym_eigvals3 agrees to its own accuracy.
    rng = np.random.default_rng(79)
    eps = _eps(dtype)
    mats = []
    for _ in range(12):
        N = rng.standard_normal((3, 3))
        mats.append(10.0 ** rng.uniform(-3, 3) * (N + N.T))
    for u in ((1.0, 1.0, 0.0), (1.0, 2.0, 2.0)):
        u = np.array(u)
        mats.append(2.0 * np.eye(3) + np.outer(u, u))
    for spectrum in ((1e-6, 1.0, 1e3), (-1.0, -1.0, 2.0), (0.0, 0.0, 5.0), (3.0, 3.0, 3.0)):
        Q = _random_rotation(rng)
        mats.append(Q @ np.diag(spectrum) @ Q.T)
    N = rng.standard_normal((3, 3))
    mats.append(-3.0 * (np.eye(3) + 2 * eps * (N + N.T)))
    mats += [np.diag([3.0, -1.0, 0.5]), np.diag([2.0, 2.0, 2.0]), np.zeros((3, 3))]
    mats = np.array(mats)
    power = 40 if dtype == ti.f64 else 20
    n = len(mats)
    A = ti.Matrix.field(3, 3, dtype, shape=(2, n))
    A.from_numpy(np.stack([mats, 2.0**power * mats]).astype(_np(dtype)))
    ev = ti.Vector.field(3, dtype, shape=(2, n))
    st = ti.field(ti.i32, shape=(2, n))
    ref = ti.Vector.field(3, dtype, shape=n)

    @ti.kernel
    def run():
        for k, i in A:
            e, s = spectral.sym_eigvals3_scaled_jacobi(A[k, i])
            ev[k, i] = e
            st[k, i] = s
        for i in ref:
            e2, s2 = spectral.sym_eigvals3(A[0, i])
            ref[i] = e2

    run()
    got = ev.to_numpy().astype(np.float64)
    assert np.all(st.to_numpy() == spectral.STATUS_OK)
    Ad = _rounded(mats, dtype)
    for i in range(n):
        scale = np.abs(Ad[i]).max()
        assert np.all(np.diff(got[0, i]) >= 0)
        port = _scaled_jacobi_np(Ad[i], _np(dtype))
        np.testing.assert_allclose(got[0, i], port, rtol=0, atol=16 * eps * scale, err_msg=f"matrix {i}")
        np.testing.assert_allclose(
            got[0, i], ref.to_numpy()[i].astype(np.float64), rtol=0, atol=TOL_EPS * eps * scale
        )
        # A power-of-two scale leaves the scaled matrix unchanged, so the
        # results agree up to rounding in the units of the scaled matrix.
        np.testing.assert_allclose(
            got[1, i], 2.0**power * got[0, i], rtol=0, atol=4 * eps * 2.0**power * scale, err_msg=f"matrix {i}"
        )
    assert np.all(got[0, -1] == 0.0)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_min_normalized_gap_rule(dtype):
    eps = _eps(dtype)
    cases = [
        ((1.0, 2.0, 4.0), 0.25),
        ((4.0, 1.0, 2.0), 0.25),
        ((-4.0, 1.0, 2.0), 0.25),
        ((-3.0, 0.0, 3.0), 1.0),
        ((0.0, 0.0, 0.0), 0.0),
        ((1.0, 1.0, 2.0), 0.0),
        ((1.0, 1.0 + 2.0**-10, 2.0), 2.0**-11),
        # Gaps of 16 and 64 epsilons relative: at or below the rule, zero.
        ((1.0, 1.0 + 32 * eps, 2.0), 0.0),
        ((1.0, 1.0 + 128 * eps, 2.0), 0.0),
        # 128 epsilons relative: above the rule.
        ((1.0, 1.0 + 256 * eps, 2.0), 128 * eps),
        ((0.0, 0.0, 1e-30), 0.0),
    ]
    n = len(cases)
    e = ti.Vector.field(3, dtype, shape=n)
    e.from_numpy(np.array([c for c, _ in cases]).astype(_np(dtype)))
    gap = ti.field(dtype, shape=n)

    @ti.kernel
    def run():
        for i in e:
            gap[i] = spectral.eig3_min_normalized_gap(e[i])

    run()
    got = gap.to_numpy().astype(np.float64)
    for (c, expected), value in zip(cases, got):
        assert abs(value - expected) <= 2 * eps * expected, (c, value, expected)


def _skew(w):
    return np.array([[0.0, w[0], w[1]], [-w[0], 0.0, w[2]], [-w[1], -w[2], 0.0]])


def _expm_taylor(W, terms=60):
    R = np.eye(3)
    term = np.eye(3)
    for k in range(1, terms):
        term = term @ W / k
        R = R + term
    return R


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_skew_exp_identities(dtype):
    # Angles from zero through both series thresholds to beyond 2 pi; R R^T,
    # det R, exp(W) exp(-W), the skew part (sin t / t) W, which also checks
    # small angles relative to t, a Taylor sum of exp(W) in f64 up to t = 4,
    # coordinate rotations, and that only the upper triangle is read.
    rng = np.random.default_rng(83)
    eps = _eps(dtype)
    d = np.array([0.48, -0.6, 0.64])
    angles = [0.0, 1e-20, 1e-8, 1e-4, 0.5, 1.0, np.pi, 3.5, 50.0]
    for threshold in (2.0**-7, 2.0**-3):
        angles += [threshold * (1 - 2.0**-10), threshold * (1 + 2.0**-10)]
    ws = [t * d for t in angles] + [rng.uniform(-2.0, 2.0, 3) for _ in range(4)]
    ws += [np.array([-theta, 0.0, 0.0]) for theta in (np.pi / 2, 1.0, 3.0)]
    Ws = _rounded(np.array([_skew(w) for w in ws]), dtype)
    garbage = Ws.copy()
    for k in range(len(ws)):
        garbage[k][np.tril_indices(3)] = rng.uniform(-5.0, 5.0, 6)
    n = len(ws)
    W = ti.Matrix.field(3, 3, dtype, shape=n)
    G = ti.Matrix.field(3, 3, dtype, shape=n)
    W.from_numpy(Ws.astype(_np(dtype)))
    G.from_numpy(garbage.astype(_np(dtype)))
    plus, minus, from_upper = (ti.Matrix.field(3, 3, dtype, shape=n) for _ in range(3))

    @ti.kernel
    def run():
        for i in W:
            plus[i] = spectral.skew_exp(W[i])
            minus[i] = spectral.skew_exp(-W[i])
            from_upper[i] = spectral.skew_exp(G[i])

    run()
    Rp, Rm, Rg = (f.to_numpy().astype(np.float64) for f in (plus, minus, from_upper))
    # The lower triangle is not read: the same arithmetic on the same entries,
    # compiled at two call sites, so equal up to rounding (entries of a
    # rotation are at most one in magnitude; a math library may differ in the
    # last bit between call sites or backends).
    np.testing.assert_allclose(Rg, Rp, rtol=0, atol=4 * eps)
    for k in range(n):
        R, Wk = Rp[k], Ws[k]
        w = np.array([Wk[0, 1], Wk[0, 2], Wk[1, 2]])
        t = np.sqrt(w @ w)
        msg = f"w = {w}"
        np.testing.assert_allclose(R @ R.T, np.eye(3), rtol=0, atol=TOL_EPS * eps, err_msg=msg)
        assert abs(np.linalg.det(R) - 1.0) <= TOL_EPS * eps, msg
        np.testing.assert_allclose(R @ Rm[k], np.eye(3), rtol=0, atol=TOL_EPS * eps, err_msg=msg)
        a = np.sin(t) / t if t > 0 else 1.0
        b = 0.5 * (np.sin(t / 2) / (t / 2)) ** 2 if t > 0 else 0.5
        # Rounding of the terms, plus the rounding of t itself (relative eps),
        # which moves sin(t) / t by up to eps for t >= 1 and by eps t**2 / 3 below.
        tol = 8 * eps * ((abs(a) + min(t, 1.0)) * np.abs(w).max() + b * t * t)
        np.testing.assert_allclose(0.5 * (R - R.T), a * Wk, rtol=0, atol=tol, err_msg=msg)
        if t <= 4.0:
            np.testing.assert_allclose(R, _expm_taylor(Wk), rtol=0, atol=TOL_EPS * eps * np.exp(t), err_msg=msg)
        if w[1] == 0.0 and w[2] == 0.0 and w[0] < 0:
            # W[1, 0] = theta: rotation by theta about the z axis.
            c, s = np.cos(-w[0]), np.sin(-w[0])
            expected = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            np.testing.assert_allclose(R, expected, rtol=0, atol=TOL_EPS * eps, err_msg=msg)
    # W = 0: the series gives a = 1, b = 1/2 and R = I up to rounding.
    np.testing.assert_allclose(Rp[0], np.eye(3), rtol=0, atol=eps)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_sym_expm_is_sym_exp_of_the_decomposition(dtype, method):
    rng = np.random.default_rng(89)
    eps = _eps(dtype)
    mats = []
    for spectrum in ((-1.0, 0.0, 1.0), (0.5, 0.5, -0.25), (0.75, 0.75, 0.75), (-1.0, 0.2, 0.9)):
        Q = _random_rotation(rng)
        mats.append(Q @ np.diag(spectrum) @ Q.T)
    mats += [np.diag([1.0, -0.5, 0.25]), np.zeros((3, 3))]
    mats = np.array(mats)
    n = len(mats)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    A.from_numpy(mats.astype(_np(dtype)))
    E, Eneg, via = (ti.Matrix.field(3, 3, dtype, shape=n) for _ in range(3))

    @ti.kernel
    def run():
        for i in A:
            E[i] = spectral.sym_expm(A[i], method=method)
            Eneg[i] = spectral.sym_expm(-A[i], method=method)
            via[i] = spectral.sym_exp(spectral.sym_eig3(A[i], method=method))

    run()
    Ek, En, Ev = (f.to_numpy().astype(np.float64) for f in (E, Eneg, via))
    for k in range(n):
        assert np.array_equal(Ek[k], Ek[k].T)
        # Same code: equal to rounding of the compiled code.
        np.testing.assert_allclose(Ek[k], Ev[k], rtol=0, atol=TOL_EPS * eps * np.abs(Ev[k]).max())
        # Spectra in [-1, 1]: as for log(exp(B)) above, 16 TOL_EPS eps.
        np.testing.assert_allclose(Ek[k] @ En[k], np.eye(3), rtol=0, atol=16 * TOL_EPS * eps)
    np.testing.assert_allclose(Ek[-2], np.diag(np.exp(_rounded([1.0, -0.5, 0.25], dtype))), rtol=0, atol=4 * TOL_EPS * eps)
    np.testing.assert_allclose(Ek[-1], np.eye(3), rtol=0, atol=TOL_EPS * eps)


def _polar_inputs(rng):
    """Well-conditioned F with det F > 0 (stretches in [0.5, 2] over four decades), isotropic and repeated stretches."""
    Fs = []
    for _ in range(8):
        Q1, Q2 = _proper_rotation(rng), _proper_rotation(rng)
        Fs.append(10.0 ** rng.uniform(-2, 2) * (Q1 @ np.diag(rng.uniform(0.5, 2.0, 3)) @ Q2.T))
    Q = _proper_rotation(rng)
    Fs += [np.eye(3), Q, 3.0 * Q, Q @ np.diag([2.0, 2.0, 3.0]) @ Q.T, _proper_rotation(rng) @ np.diag([1.0, 1.5, 1.5])]
    return np.array(Fs)


def _np_polar_rotation(F):
    """Orthogonal polar factor from numpy's f64 SVD (bidiagonalisation, no F^T F)."""
    W, _, Zt = np.linalg.svd(F)
    return W @ Zt


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("polar_method", POLAR_METHODS)
def test_polar3_and_svd3_identities(dtype, polar_method):
    # Well-conditioned inputs and a graded family Q1 diag(1, k**-1/2, 1/k) Q2^T,
    # with every method of polar3 and svd3.
    #
    # Domain. polar3 with "qdwh" accepts every finite F; with "jacobi" and "newton"
    # (and svd3's choice of route with "newton" and "qdwh") it decides on computed
    # quantities: status 3 when the
    # smallest eigenvalue of the computed scaled stretch is at or below eps.
    # That eigenvalue, s_min / amax, carries an absolute error of a small
    # multiple of eps (the stretch is formed and decomposed in the dtype), so
    # only inputs with s_min / amax well above that multiple are certainly
    # inside. Here amax lies in [s_max / 3, s_max], so s_min / amax >= 1 / k,
    # and k is kept at or below 1 / (3 TOL_EPS eps): about 2.3e13 in f64
    # (k up to 1e12) and 4.4e4 in f32 (k up to 1e4). At k = 1e6 in f32,
    # s_min / amax is 8 to 25 eps, inside the band where either status is
    # allowed.
    #
    # Accuracy. R is orthogonal to rounding and the factors reproduce F with
    # a backward error of order eps s_max, whatever k: R U - F = -R skew(R^T F)
    # plus the rounding of forming U and the product, each a few eps s_max.
    # The skew part of R^T F is what the refinement step of polar3 leaves:
    # the rounding of forming R^T F and of the product R exp(Omega), a few
    # eps s_max (without that step it grew with cond: 135 eps s_max at
    # 1e9 and 4500 at 1e12 in f64). 4 TOL_EPS eps s_max covers these (the SVD adds the
    # Jacobi decomposition of the stretch, another TOL_EPS eps s_max, so
    # 8 TOL_EPS). The bound is in s_max, the norm of F, not in the largest
    # entry, which can be smaller by up to a factor 3. The stretch U carries
    # the same backward error, and so do its eigenvalues (Weyl). The forward
    # error of R is bounded by eps times 2 s_max / (s_min + s_mid), the
    # perturbation bound of the polar factor, at most k.
    #
    # QDWH is backward stable without a refinement step, so the same
    # backward bound applies. Its R is sum_k w_k z_k^T with z_k Jacobi
    # eigenvectors (orthonormal to TOL_EPS eps, the bound tested for
    # sym_eig3) and w_k from Gram-Schmidt and a cross product (a few eps):
    # orthogonality 2 TOL_EPS eps, and one more TOL_EPS eps for sigma R V.
    rng = np.random.default_rng(97)
    eps = _eps(dtype)
    mats = list(_polar_inputs(rng))
    for k in (1e3, 1e6, 1e9, 1e12) if dtype == ti.f64 else (1e2, 1e3, 1e4):
        mats.append(_proper_rotation(rng) @ np.diag([1.0, k**-0.5, 1.0 / k]) @ _proper_rotation(rng).T)
    mats = np.array(mats)
    n = len(mats)
    F = ti.Matrix.field(3, 3, dtype, shape=n)
    F.from_numpy(mats.astype(_np(dtype)))
    R, U, Us, V = (ti.Matrix.field(3, 3, dtype, shape=n) for _ in range(4))
    s = ti.Vector.field(3, dtype, shape=n)
    st = ti.field(ti.i32, shape=(n, 2))

    @ti.kernel
    def run():
        for i in F:
            r, u, a = spectral.polar3(F[i], method=polar_method)
            us, sv, v, b = spectral.svd3(F[i], method=polar_method)
            R[i] = r
            U[i] = u
            Us[i] = us
            s[i] = sv
            V[i] = v
            st[i, 0] = a
            st[i, 1] = b

    run()
    Fd = _rounded(mats, dtype)
    status = st.to_numpy()
    r_orth = (1 if polar_method == "newton" else 2) * TOL_EPS * eps
    bad = [
        f"matrix {i} (singular values {np.linalg.svd(Fd[i], compute_uv=False)}): polar3 status {status[i, 0]}, "
        f"svd3 status {status[i, 1]}"
        for i in range(n)
        if np.any(status[i] != spectral.STATUS_OK)
    ]
    assert not bad, "; ".join(bad)
    Rk, Uk, Usk, Vk = (f.to_numpy().astype(np.float64) for f in (R, U, Us, V))
    sk = s.to_numpy().astype(np.float64)
    for i in range(n):
        sv = np.linalg.svd(Fd[i], compute_uv=False)
        tol = TOL_EPS * eps
        back = 4 * tol * sv[0]  # backward error of the polar factors (see above)
        cond_r = 2 * sv[0] / (sv[1] + sv[2])
        msg = f"matrix {i}, singular values {sv}"
        np.testing.assert_allclose(Rk[i].T @ Rk[i], np.eye(3), rtol=0, atol=r_orth, err_msg=msg)
        assert abs(np.linalg.det(Rk[i]) - 1.0) <= 4 * r_orth, msg
        np.testing.assert_allclose(Rk[i] @ Uk[i], Fd[i], rtol=0, atol=back, err_msg=msg)
        np.testing.assert_allclose(Rk[i], _np_polar_rotation(Fd[i]), rtol=0, atol=tol * cond_r, err_msg=msg)
        assert np.array_equal(Uk[i], Uk[i].T), msg
        np.testing.assert_allclose(np.linalg.eigvalsh(Uk[i]), sv[::-1], rtol=0, atol=back, err_msg=msg)
        np.testing.assert_allclose(Uk[i] @ Uk[i], Fd[i].T @ Fd[i], rtol=0, atol=3 * back * sv[0], err_msg=msg)
        # The orthogonal polar factor of a nonsingular F is U V^T; a cluster
        # of singular values leaves it unchanged, and its error is that of R.
        np.testing.assert_allclose(Usk[i] @ Vk[i].T, Rk[i], rtol=0, atol=4 * tol * cond_r, err_msg=msg)
        # Left factor sigma R V: the orthogonality errors of R and V add.
        np.testing.assert_allclose(Usk[i].T @ Usk[i], np.eye(3), rtol=0, atol=r_orth + tol, err_msg=msg)
        np.testing.assert_allclose(Vk[i].T @ Vk[i], np.eye(3), rtol=0, atol=tol, err_msg=msg)
        np.testing.assert_allclose((Usk[i] * sk[i]) @ Vk[i].T, Fd[i], rtol=0, atol=2 * back, err_msg=msg)
        np.testing.assert_allclose(sk[i], sv, rtol=0, atol=2 * back, err_msg=msg)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("polar_method", POLAR_METHODS)
def test_svd3_reconstruction_orthogonality_and_rank_loss(dtype, polar_method):
    # Both polar methods; the routing is the same, so the rank-loss inputs
    # take the rank-loss route with either. On the polar route U = sigma R V:
    # with QDWH's R (orthogonal to 2 TOL_EPS eps, see
    # test_polar3_and_svd3_identities) and V (TOL_EPS eps) the bound for U
    # is 3 TOL_EPS eps.
    rng = np.random.default_rng(101)
    eps = _eps(dtype)
    mats = []
    for _ in range(6):
        mats.append(10.0 ** rng.uniform(-2, 2) * (_random_rotation(rng) @ np.diag(rng.uniform(0.5, 2.0, 3)) @ _random_rotation(rng).T))
    for spectrum in ((2.0, 1.0, 0.0), (3.0, 0.0, 0.0), (1.5, 1.5, 0.0), (2.0, 2.0, 2.0), (3.0, 1.0, 1.0)):
        mats.append(_random_rotation(rng) @ np.diag(spectrum) @ _random_rotation(rng).T)
    if polar_method == "jacobi":
        mats.extend(jacobi_cases(_np(dtype)))
        # The two smaller directions can be indistinguishable in the Gram matrix.
        for d in (eps**0.5, eps, eps**2, 0.0):
            for spec in ((1, d, d), (1, d, d*d), (-1, 1, d)):
                mats.append(_random_rotation(rng) @ np.diag(spec) @ _random_rotation(rng).T)
        parallel = np.array([[1, 1 + eps, 0], [2, 2, 1], [-3, -3, 2]])
        mats.extend([parallel, parallel.T, np.eye(3)[::-1], rng.integers(-4, 5, size=(3, 3))])
        for h in (1e-8, 1e8, 1e30):
            shear = np.eye(3)
            shear[0, 1] = h
            mats.append(shear)
    mats += [np.zeros((3, 3)), np.diag([0.0, 2.0, 0.0]), np.diag([-1.0, 2.0, 0.5]), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])]
    mats = np.array(mats)
    n = len(mats)
    F = ti.Matrix.field(3, 3, dtype, shape=n)
    F.from_numpy(mats.astype(_np(dtype)))
    U, V = (ti.Matrix.field(3, 3, dtype, shape=n) for _ in range(2))
    s = ti.Vector.field(3, dtype, shape=n)
    st = ti.field(ti.i32, shape=n)

    @ti.kernel
    def run():
        for i in F:
            u, sv, v, b = spectral.svd3(F[i], method=polar_method)
            U[i] = u
            s[i] = sv
            V[i] = v
            st[i] = b

    run()
    assert np.all(st.to_numpy() == spectral.STATUS_OK)
    Uk, Vk = (f.to_numpy().astype(np.float64) for f in (U, V))
    sk = s.to_numpy().astype(np.float64)
    Fd = _rounded(mats, dtype)
    u_orth = (3 if polar_method == "qdwh" else 1) * TOL_EPS * eps
    for i in range(n):
        msg = f"matrix {i}"
        amax = np.abs(Fd[i]).max()
        assert np.all(np.diff(sk[i]) <= 0) and np.all(sk[i] >= 0), (msg, sk[i])
        np.testing.assert_allclose(Uk[i].T @ Uk[i], np.eye(3), rtol=0, atol=u_orth, err_msg=msg)
        np.testing.assert_allclose(Vk[i].T @ Vk[i], np.eye(3), rtol=0, atol=TOL_EPS * eps, err_msg=msg)
        np.testing.assert_allclose((Uk[i] * sk[i]) @ Vk[i].T, Fd[i], rtol=0, atol=TOL_EPS * eps * amax, err_msg=msg)
        # Compare absolute errors on the scale of the largest singular value.
        sv = np.linalg.svd(Fd[i], compute_uv=False)
        np.testing.assert_allclose(sk[i], sv, rtol=0, atol=4 * TOL_EPS * eps * sv[0], err_msg=msg)
    assert np.all(sk[n - 4] == 0.0)


def _np_stretch(F):
    """``sqrt(F^T F)`` from numpy's f64 SVD."""
    _, sv, Zt = np.linalg.svd(F)
    return Zt.T @ np.diag(sv) @ Zt


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_polar3_qdwh_on_every_finite_input(dtype):
    # polar3(method="qdwh") on singular, rank-one, zero, det F < 0 and graded
    # input Q1 diag(1, k**-1/2, 1/k) Q2^T up to k = 1e15 (f64) and 1e7 (f32),
    # where s_min / s_max is below eps; svd3 with the same method on all.
    #
    # Status 0 for every finite F, 2 with zeros for non-finite F.
    #
    # Tolerances, with s = s_max (one for F = 0) and tol = TOL_EPS eps:
    # * R^T R = I to 2 tol (Jacobi eigenvectors, TOL_EPS eps as for sym_eig3,
    #   and Gram-Schmidt with a cross product, a few eps); |det R| = 1 to
    #   four times that (det is cubic in R).
    # * Backward error R U - F within back = 4 tol s, the bound of
    #   test_polar3_and_svd3_identities: QDWH is backward stable at every
    #   condition number, and a direction the iteration leaves below one
    #   (s_k of F under eps alpha) changes R U by at most s_k.
    # * U symmetric to tol s (it is mirrored) and equal to sqrt(F^T F): if
    #   R is orthogonal and U PSD, U is the stretch of R U, and the stretch is
    #   Lipschitz with constant sqrt(2) in the Frobenius norm, so
    #   |U - sqrt(F^T F)|_F <= sqrt(2) |R U - F|_F <= sqrt(2) 3 back entrywise;
    #   5 back. Its eigenvalues are at least -5 back (PSD to rounding).
    # * Forward error of R against numpy's polar factor only where F is
    #   nonsingular beyond the backward error, s_min > 2 back: there a
    #   perturbation of size back cannot reverse the orientation of the
    #   smallest direction, and integrating the derivative bound
    #   2 / (s_min + s_mid) gives 4 tol cond_r, cond_r = 2 s_max / (s_min + s_mid),
    #   the bound of test_polar3_and_svd3_identities. Below, R is not unique
    #   to working accuracy (and not unique at all at exact rank loss), and
    #   only the properties above are its contract; det R is then +-1.
    # * svd3: U and V orthogonal (3 tol, TOL_EPS eps) and U diag(s) V^T = F
    #   to 2 back, as in test_polar3_and_svd3_identities; s descending and
    #   non-negative.
    rng = np.random.default_rng(127)
    eps = _eps(dtype)
    Q = _proper_rotation(rng)
    mats = [
        np.zeros((3, 3)),
        np.diag([1.0, 1.0, 0.0]),
        np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        _proper_rotation(rng) @ np.diag([2.0, 1.0, 0.0]) @ _proper_rotation(rng).T,
        _proper_rotation(rng) @ np.diag([1.5, 1.5, 0.0]) @ _proper_rotation(rng).T,
        _proper_rotation(rng) @ np.diag([3.0, 0.0, 0.0]) @ _proper_rotation(rng).T,
        np.outer([1.0, -2.0, 0.5], [0.25, 1.0, -1.0]),
        # Singular to rounding: s_min below the floor eps of l0.
        np.diag([1.0, 1.0, eps / 2]),
        np.diag([-1.0, 1.0, 1.0]),
        Q @ np.diag([1.0, 1.0, -2.0]) @ Q.T,
        _proper_rotation(rng) @ np.diag([2.0, 1.0, -0.5]) @ _proper_rotation(rng).T,
        -_proper_rotation(rng),
    ]
    graded = (1e3, 1e6, 1e9, 1e12, 1e15) if dtype == ti.f64 else (1e2, 1e4, 1e6, 1e7)
    for k in graded:
        mats.append(_proper_rotation(rng) @ np.diag([1.0, k**-0.5, 1.0 / k]) @ _proper_rotation(rng).T)
    k = 1e9 if dtype == ti.f64 else 1e4
    mats.append(_proper_rotation(rng) @ np.diag([1.0, k**-0.5, -1.0 / k]) @ _proper_rotation(rng).T)
    n_finite = len(mats)
    for value, (i, j) in ((np.nan, (0, 0)), (np.inf, (2, 1)), (-np.inf, (1, 2))):
        m = np.eye(3)
        m[i, j] = value
        mats.append(m)
    mats = np.array(mats)
    n = len(mats)
    F = ti.Matrix.field(3, 3, dtype, shape=n)
    F.from_numpy(mats.astype(_np(dtype)))
    R, U, Us, V = (ti.Matrix.field(3, 3, dtype, shape=n) for _ in range(4))
    s = ti.Vector.field(3, dtype, shape=n)
    st = ti.field(ti.i32, shape=(n, 2))

    @ti.kernel
    def run():
        for i in F:
            r, u, a = spectral.polar3(F[i], method="qdwh")
            us, sv, v, b = spectral.svd3(F[i], method="qdwh")
            R[i] = r
            U[i] = u
            Us[i] = us
            s[i] = sv
            V[i] = v
            st[i, 0] = a
            st[i, 1] = b

    run()
    status = st.to_numpy()
    Rk, Uk, Usk, Vk = (f.to_numpy().astype(np.float64) for f in (R, U, Us, V))
    sk = s.to_numpy().astype(np.float64)
    assert np.all(status[:n_finite] == spectral.STATUS_OK), status[:n_finite]
    assert np.all(status[n_finite:] == spectral.STATUS_NONFINITE), status[n_finite:]
    # The payload of a non-zero status is the constant zero, not a computed value.
    assert np.all(Rk[n_finite:] == 0.0) and np.all(Uk[n_finite:] == 0.0)
    Fd = _rounded(mats[:n_finite], dtype)
    tol = TOL_EPS * eps
    orth = 2 * tol
    checked_forward = 0
    for i in range(n_finite):
        sv = np.linalg.svd(Fd[i], compute_uv=False)
        scale = sv[0] if sv[0] > 0 else 1.0
        back = 4 * tol * scale
        msg = f"matrix {i}, singular values {sv}"
        np.testing.assert_allclose(Rk[i].T @ Rk[i], np.eye(3), rtol=0, atol=orth, err_msg=msg)
        assert abs(abs(np.linalg.det(Rk[i])) - 1.0) <= 4 * orth, msg
        np.testing.assert_allclose(Rk[i] @ Uk[i], Fd[i], rtol=0, atol=back, err_msg=msg)
        np.testing.assert_allclose(Uk[i], Uk[i].T, rtol=0, atol=tol * scale, err_msg=msg)
        np.testing.assert_allclose(Uk[i], _np_stretch(Fd[i]), rtol=0, atol=5 * back, err_msg=msg)
        assert np.linalg.eigvalsh(0.5 * (Uk[i] + Uk[i].T)).min() >= -5 * back, msg
        if sv[2] > 2 * back:
            checked_forward += 1
            cond_r = 2 * sv[0] / (sv[1] + sv[2])
            np.testing.assert_allclose(Rk[i], _np_polar_rotation(Fd[i]), rtol=0, atol=4 * tol * cond_r, err_msg=msg)
            assert abs(np.linalg.det(Rk[i]) - np.sign(np.linalg.det(Fd[i]))) <= 4 * orth, msg
        assert np.all(np.diff(sk[i]) <= 0) and np.all(sk[i] >= 0), (msg, sk[i])
        np.testing.assert_allclose(Usk[i].T @ Usk[i], np.eye(3), rtol=0, atol=3 * tol, err_msg=msg)
        np.testing.assert_allclose(Vk[i].T @ Vk[i], np.eye(3), rtol=0, atol=tol, err_msg=msg)
        np.testing.assert_allclose((Usk[i] * sk[i]) @ Vk[i].T, Fd[i], rtol=0, atol=2 * back, err_msg=msg)
    # The nonsingular det F < 0 inputs and the graded ones up to k = 1e12
    # (f64) or 1e4 (f32) have their forward error checked.
    assert checked_forward >= (9 if dtype == ti.f64 else 7), checked_forward


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_qdwh_in_ti_func_and_parallel_loop_on_serial_value(dtype):
    # polar3 and svd3 with method="qdwh" inside a ti.func, called in the
    # serial part of a kernel (values read in a parallel loop) and inside a
    # parallel loop. Inputs: well conditioned (l0 near 0.5, every step in
    # the Cholesky form), graded with det F < 0 (cond 1e3, l0 below 1e-3:
    # the first steps in the QR form, c > 100), and singular.
    #
    # The two compilations of the same code agree to rounding: each result
    # lies within its bound of the exact one (test_polar3_qdwh_on_every_finite_input),
    # so they differ by at most twice that: R by 8 tol cond_r where F is
    # nonsingular, R U - F and U diag(s) V^T - F each within 2 back of zero,
    # U by 10 back. R of the singular input is not unique; it is compared
    # through R^T R and R U.
    n = 17
    eps = _eps(dtype)
    tol = TOL_EPS * eps
    rng = np.random.default_rng(131)
    mats = np.array(
        [
            [[1.2, 0.1, -0.3], [0.2, 0.9, 0.1], [0.1, -0.2, 1.1]],
            _proper_rotation(rng) @ np.diag([1.0, 0.1, -1e-3]) @ _proper_rotation(rng).T,
            _proper_rotation(rng) @ np.diag([2.0, 0.5, 0.0]) @ _proper_rotation(rng).T,
        ]
    )
    m = len(mats)
    Fin = ti.Matrix.field(3, 3, dtype, shape=m)
    Fin.from_numpy(mats.astype(_np(dtype)))

    def make():
        return {
            "R": ti.Matrix.field(3, 3, dtype, shape=(m, n)),
            "U": ti.Matrix.field(3, 3, dtype, shape=(m, n)),
            "S": ti.Matrix.field(3, 3, dtype, shape=(m, n)),
            "ps": ti.field(ti.i32, shape=(m, n)),
            "ss": ti.field(ti.i32, shape=(m, n)),
        }

    looped, direct = make(), make()
    lR, lU, lS, lps, lss = looped["R"], looped["U"], looped["S"], looped["ps"], looped["ss"]
    dR, dU, dS, dps, dss = direct["R"], direct["U"], direct["S"], direct["ps"], direct["ss"]

    @ti.func
    def everything(F):
        R, U, ps = spectral.polar3(F, method="qdwh")
        Us, sv, V, ss = spectral.svd3(F, method="qdwh")
        D = ti.Matrix.zero(dtype, 3, 3)
        for k in ti.static(range(3)):
            D[k, k] = sv[k]
        return R, U, ps, Us @ D @ V.transpose(), ss

    @ti.func
    def put_looped(j, i, R, U, ps, S, ss):
        lR[j, i] = R
        lU[j, i] = U
        lps[j, i] = ps
        lS[j, i] = S
        lss[j, i] = ss

    @ti.func
    def put_direct(j, i, R, U, ps, S, ss):
        dR[j, i] = R
        dU[j, i] = U
        dps[j, i] = ps
        dS[j, i] = S
        dss[j, i] = ss

    @ti.kernel
    def run():
        R0, U0, p0, S0, q0 = everything(Fin[0])
        R1, U1, p1, S1, q1 = everything(Fin[1])
        R2, U2, p2, S2, q2 = everything(Fin[2])
        for i in range(n):
            put_looped(0, i, R0, U0, p0, S0, q0)
            put_looped(1, i, R1, U1, p1, S1, q1)
            put_looped(2, i, R2, U2, p2, S2, q2)
        for i in range(n):
            for j in ti.static(range(m)):
                Rj, Uj, pj, Sj, qj = everything(Fin[j])
                put_direct(j, i, Rj, Uj, pj, Sj, qj)

    run()
    out = {key: (looped[key].to_numpy(), direct[key].to_numpy()) for key in looped}
    for key in ("ps", "ss"):
        assert np.all(out[key][0] == spectral.STATUS_OK) and np.all(out[key][1] == spectral.STATUS_OK), key
    Fd = _rounded(mats, dtype)
    for j in range(m):
        sv = np.linalg.svd(Fd[j], compute_uv=False)
        back = 4 * tol * sv[0]
        cond_r = 2 * sv[0] / (sv[1] + sv[2])
        for i in range(n):
            msg = f"matrix {j}, copy {i}"
            Rl, Rd = (x[j, i].astype(np.float64) for x in out["R"])
            Ul, Ud = (x[j, i].astype(np.float64) for x in out["U"])
            Sl, Sd = (x[j, i].astype(np.float64) for x in out["S"])
            for Rx, Ux, Sx in ((Rl, Ul, Sl), (Rd, Ud, Sd)):
                assert np.all(np.isfinite(Rx)) and np.all(np.isfinite(Ux)) and np.all(np.isfinite(Sx)), msg
                np.testing.assert_allclose(Rx.T @ Rx, np.eye(3), rtol=0, atol=2 * tol, err_msg=msg)
                np.testing.assert_allclose(Rx @ Ux, Fd[j], rtol=0, atol=back, err_msg=msg)
                np.testing.assert_allclose(Sx, Fd[j], rtol=0, atol=2 * back, err_msg=msg)
            np.testing.assert_allclose(Ul, Ud, rtol=0, atol=10 * back, err_msg=msg)
            np.testing.assert_allclose(Sl, Sd, rtol=0, atol=4 * back, err_msg=msg)
            if sv[2] > 2 * back:
                np.testing.assert_allclose(Rl, Rd, rtol=0, atol=8 * tol * cond_r, err_msg=msg)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_polar3_rotation_jvp_identities(dtype):
    # Omega = R^T dR is skew and solves U Omega + Omega U = R^T H - H^T R.
    # At F = I: a skew direction S gives dR = S (the axial-vector convention
    # cancels out), a symmetric one gives zero.
    rng = np.random.default_rng(103)
    eps = _eps(dtype)
    mats = _polar_inputs(rng)
    Hs = []
    for _ in mats:
        N = rng.uniform(-1.0, 1.0, (3, 3))
        Hs.append(N / np.abs(N).max())
    S = np.array([[0.0, 0.5, -0.25], [-0.5, 0.0, 0.75], [0.25, -0.75, 0.0]])
    mats = np.concatenate([mats, [np.eye(3), np.eye(3)]])
    Hs = np.array(Hs + [S, H_SYM])
    n = len(mats)
    F = ti.Matrix.field(3, 3, dtype, shape=n)
    H = ti.Matrix.field(3, 3, dtype, shape=n)
    F.from_numpy(mats.astype(_np(dtype)))
    H.from_numpy(Hs.astype(_np(dtype)))
    R, U, dR = (ti.Matrix.field(3, 3, dtype, shape=n) for _ in range(3))

    @ti.kernel
    def run():
        for i in F:
            r, u, a = spectral.polar3(F[i])
            R[i] = r
            U[i] = u
            dR[i] = spectral.polar3_rotation_jvp(r, u, H[i])

    run()
    Rk, Uk, dRk = (f.to_numpy().astype(np.float64) for f in (R, U, dR))
    Fd, Hd = _rounded(mats, dtype), _rounded(Hs, dtype)
    for i in range(n):
        sv = np.linalg.svd(Fd[i], compute_uv=False)
        kappa = sv[0] / sv[-1]
        Om = Rk[i].T @ dRk[i]
        M = Rk[i].T @ Hd[i] - Hd[i].T @ Rk[i]
        # Units: |U| |Omega| and |M|; at least one so that exact zeros (F = I,
        # symmetric H) are not tested for bitwise equality.
        size = max(np.abs(Uk[i]).max() * np.abs(Om).max() + np.abs(M).max(), 1.0)
        tol = 12 * TOL_EPS * eps * kappa
        msg = f"matrix {i}"
        np.testing.assert_allclose(Om + Om.T, 0.0, rtol=0, atol=tol * max(np.abs(Om).max(), 1.0), err_msg=msg)
        np.testing.assert_allclose(Uk[i] @ Om + Om @ Uk[i], M, rtol=0, atol=tol * size, err_msg=msg)
    np.testing.assert_allclose(dRk[-2], _rounded(S, dtype), rtol=0, atol=TOL_EPS * eps)
    np.testing.assert_allclose(dRk[-1], 0.0, rtol=0, atol=TOL_EPS * eps)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
def test_polar3_rotation_jvp_matches_central_differences_in_f64():
    # (R(F + t H) - R(F - t H)) / (2 t) against polar3_rotation_jvp. The
    # truncation error is t**2 / 6 |D3R[H, H, H]|. R is a smooth function of
    # F whose k-th derivative in direction H is of order
    # k! (|H|_F / (s_min + s_mid))**k (the denominators of the closed-form
    # solve; for 2x2 the angle of R is atan2 of entries of F at distance
    # s_1 + s_2 from the origin), so the bound is t**2 (|H|_F / den)**3 with a
    # margin of four. Rounding: each R carries TOL_EPS eps kappa, divided by t.
    rng = np.random.default_rng(107)
    t = 2.0**-14
    mats, Hs = [], []
    for _ in range(6):
        Q1, Q2 = _proper_rotation(rng), _proper_rotation(rng)
        mats.append(Q1 @ np.diag(rng.uniform(0.75, 2.0, 3)) @ Q2.T)
        N = rng.uniform(-1.0, 1.0, (3, 3))
        Hs.append(N / np.abs(N).max())
    Q = _proper_rotation(rng)
    mats.append(Q @ np.diag([1.0, 1.0, 2.0]) @ Q.T)
    Hs.append(H_GENERAL)
    mats, Hs = np.array(mats), np.array(Hs)
    n = len(mats)
    fields = {}
    for key, values in (("F", mats), ("plus", mats + t * Hs), ("minus", mats - t * Hs), ("H", Hs)):
        fields[key] = ti.Matrix.field(3, 3, ti.f64, shape=n)
        fields[key].from_numpy(values)
    Ff, Pf, Mf, Hf = fields["F"], fields["plus"], fields["minus"], fields["H"]
    jvp, plus, minus = (ti.Matrix.field(3, 3, ti.f64, shape=n) for _ in range(3))

    @ti.kernel
    def run():
        for i in Ff:
            r, u, a = spectral.polar3(Ff[i])
            jvp[i] = spectral.polar3_rotation_jvp(r, u, Hf[i])
            rp, up, b = spectral.polar3(Pf[i])
            rm, um, c = spectral.polar3(Mf[i])
            plus[i] = rp
            minus[i] = rm

    run()
    eps = _eps(ti.f64)
    fd = (plus.to_numpy() - minus.to_numpy()) / (2 * t)
    got = jvp.to_numpy()
    for i in range(n):
        sv = np.linalg.svd(mats[i], compute_uv=False)
        den = sv[1] + sv[2]
        hf = np.linalg.norm(Hs[i])
        kappa = sv[0] / sv[2]
        tol = 4 * t**2 * (hf / den) ** 3 + 4 * TOL_EPS * eps * kappa / t
        np.testing.assert_allclose(got[i], fd[i], rtol=0, atol=tol, err_msg=f"matrix {i}")


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_dominant_projector_simple_double_and_triple(dtype, method):
    rng = np.random.default_rng(109)
    eps = _eps(dtype)
    near = 2.0**-12  # a relative gap resolved by both dtypes
    rtol_merge = 2.0**10 * eps
    cases = []  # (matrix, rtol, expected projector, external gap)
    for spectrum, top in (((1.0, 2.0, 3.0), [2]), ((1.0, 3.0, 3.0), [1, 2]), ((-3.0, 1.0, 2.0), [2]), ((-3.0, -3.0, -1.0), [2])):
        Q = _random_rotation(rng)
        P = sum(np.outer(Q[:, k], Q[:, k]) for k in top)
        others = [spectrum[k] for k in range(3) if k not in top]
        cases.append((Q @ np.diag(spectrum) @ Q.T, rtol_merge, P, spectrum[2] - max(others)))
    for c in (2.0, 0.0):
        cases.append((c * np.eye(3), rtol_merge, np.eye(3), 1.0))
    Q = _random_rotation(rng)
    tied = Q @ np.diag([1.0, 3.0 * (1 - near), 3.0]) @ Q.T
    cases.append((tied, 4 * near, np.eye(3) - np.outer(Q[:, 0], Q[:, 0]), 3.0 * (1 - near) - 1.0))
    cases.append((tied, 0.0, np.outer(Q[:, 2], Q[:, 2]), 3.0 * near))
    n = len(cases)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    A.from_numpy(np.array([m for m, _, _, _ in cases]).astype(_np(dtype)))
    rt = ti.field(dtype, shape=n)
    rt.from_numpy(np.array([r for _, r, _, _ in cases]).astype(_np(dtype)))
    P = ti.Matrix.field(3, 3, dtype, shape=n)

    @ti.kernel
    def run():
        for i in A:
            P[i] = spectral.dominant_projector(spectral.sym_eig3(A[i], method=method), rt[i])

    run()
    Pk = P.to_numpy().astype(np.float64)
    for i, (m, _, expected, gap) in enumerate(cases):
        msg = f"case {i}"
        scale = max(np.abs(m).max(), 1.0)
        assert np.array_equal(Pk[i], Pk[i].T), msg
        np.testing.assert_allclose(Pk[i] @ Pk[i], Pk[i], rtol=0, atol=4 * TOL_EPS * eps, err_msg=msg)
        assert abs(np.trace(Pk[i]) - np.trace(expected)) <= 4 * TOL_EPS * eps, msg
        np.testing.assert_allclose(Pk[i], expected, rtol=0, atol=4 * TOL_EPS * eps * scale / gap, err_msg=msg)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_decompositions_outside_their_domain(dtype):
    eps = _eps(dtype)
    bad = []
    for value, (i, j) in ((np.nan, (0, 0)), (np.inf, (2, 1)), (-np.inf, (1, 2))):
        m = np.eye(3)
        m[i, j] = value
        bad.append(m)
    Q = _proper_rotation(np.random.default_rng(113))
    domain = [
        (np.diag([-1.0, 1.0, 1.0]), spectral.STATUS_OUTSIDE_DOMAIN),
        (Q @ np.diag([1.0, 1.0, -2.0]) @ Q.T, spectral.STATUS_OUTSIDE_DOMAIN),
        (np.diag([1.0, 1.0, 0.0]), spectral.STATUS_OUTSIDE_DOMAIN),
        (np.zeros((3, 3)), spectral.STATUS_OUTSIDE_DOMAIN),
        # Smallest root of F^T F: eps**2 / 4, at or below eps**2; then 16 eps**2.
        (np.diag([1.0, 1.0, eps / 2]), spectral.STATUS_OUTSIDE_DOMAIN),
        (np.diag([1.0, 1.0, 4 * eps]), spectral.STATUS_OK),
    ] + [(m, spectral.STATUS_NONFINITE) for m in bad]
    n = len(domain)
    F = ti.Matrix.field(3, 3, dtype, shape=n)
    F.from_numpy(np.array([m for m, _ in domain]).astype(_np(dtype)))
    R, U, Us, V, E0, E1, E2, E3 = (ti.Matrix.field(3, 3, dtype, shape=n) for _ in range(8))
    s, ev = (ti.Vector.field(3, dtype, shape=n) for _ in range(2))
    st = ti.field(ti.i32, shape=(n, 3))
    misc = ti.Matrix.field(3, 3, dtype, shape=3)

    @ti.kernel
    def run():
        for i in F:
            r, u, a = spectral.polar3(F[i])
            us, sv, v, b = spectral.svd3(F[i])
            e, c = spectral.sym_eigvals3_scaled_jacobi(F[i])
            R[i] = r
            U[i] = u
            Us[i] = us
            s[i] = sv
            V[i] = v
            ev[i] = e
            st[i, 0] = a
            st[i, 1] = b
            st[i, 2] = c
            E0[i] = spectral.sym_expm(F[i], method="closed_form")
            E1[i] = spectral.sym_expm(F[i], method="jacobi")
            E2[i] = spectral.sym_expm(F[i], method="hybrid")
            E3[i] = spectral.sym_expm(F[i])
        H = ti.Matrix([[1.0, 0.5, 0.0], [0.5, 2.0, 0.25], [0.0, 0.25, 3.0]], dt=dtype)
        eye = ti.Matrix.identity(dtype, 3)
        # The payload of polar3 outside the domain, and a negative trace.
        misc[0] = spectral.polar3_rotation_jvp(eye, ti.Matrix.zero(dtype, 3, 3), H)
        misc[1] = spectral.polar3_rotation_jvp(eye, -eye, H)
        e3 = ti.Vector([1.0, 2.0, 3.0], dt=dtype)
        misc[2] = spectral.dominant_projector(spectral.SymEig3.from_tuple((e3, eye, 1), dtype), 0.5)

    run()
    status = st.to_numpy()
    Rk, Uk = R.to_numpy(), U.to_numpy()
    for i, (_, expected) in enumerate(domain):
        assert status[i, 0] == expected, (i, status[i, 0])
        if expected == spectral.STATUS_OK:
            np.testing.assert_allclose(Rk[i], np.eye(3), rtol=0, atol=TOL_EPS * eps)
        else:
            # Every non-zero status: zeros, as for SymEig3.
            assert np.all(Rk[i] == 0.0) and np.all(Uk[i] == 0.0), i
    nonfinite = [i for i, (_, e) in enumerate(domain) if e == spectral.STATUS_NONFINITE]
    finite = [i for i, (_, e) in enumerate(domain) if e != spectral.STATUS_NONFINITE]
    assert np.all(status[nonfinite, 1:] == spectral.STATUS_NONFINITE)
    assert np.all(status[finite, 1:] == spectral.STATUS_OK)
    for f in (Us, V, E0, E1, E2, E3):
        assert np.all(f.to_numpy()[nonfinite] == 0.0)
    for f in (s, ev):
        assert np.all(f.to_numpy()[nonfinite] == 0.0)
    assert np.all(misc.to_numpy() == 0.0)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", METHODS)
def test_decompositions_in_ti_func_and_parallel_loop_on_serial_value(dtype, method):
    n = 33
    A = ti.Matrix.field(3, 3, dtype, shape=())
    W = ti.Matrix.field(3, 3, dtype, shape=())
    F = ti.Matrix.field(3, 3, dtype, shape=())
    H = ti.Matrix.field(3, 3, dtype, shape=())
    A.from_numpy(np.array([[4.0, 1.0, -2.0], [1.0, 2.0, 0.5], [-2.0, 0.5, -3.0]]).astype(_np(dtype)))
    W.from_numpy(_skew([0.3, -0.2, 0.5]).astype(_np(dtype)))
    F.from_numpy(np.array([[1.2, 0.1, -0.3], [0.2, 0.9, 0.1], [0.1, -0.2, 1.1]]).astype(_np(dtype)))
    H.from_numpy(H_GENERAL.astype(_np(dtype)))
    shapes = (
        ("evals", 3), ("eval_status", None), ("gap", 0), ("skew_exp", 9), ("sym_expm", 9), ("R", 9), ("U", 9),
        ("polar_status", None), ("dR", 9), ("svd_U", 9), ("svd_s", 3), ("svd_V", 9), ("svd_status", None), ("P", 9),
    )

    def make(shape):
        if shape is None:
            return ti.field(ti.i32, shape=n)
        if shape == 0:
            return ti.field(dtype, shape=n)
        if shape == 3:
            return ti.Vector.field(3, dtype, shape=n)
        return ti.Matrix.field(3, 3, dtype, shape=n)

    looped = {name: make(shape) for name, shape in shapes}
    direct = {name: make(shape) for name, shape in shapes}

    @ti.func
    def everything(A, W, F, H):
        e, s = spectral.sym_eigvals3_scaled_jacobi(A)
        g = spectral.eig3_min_normalized_gap(e)
        Rw = spectral.skew_exp(W)
        E = spectral.sym_expm(A, method=method)
        R, U, ps = spectral.polar3(F)
        dR = spectral.polar3_rotation_jvp(R, U, H)
        Us, sv, V, ss = spectral.svd3(F)
        P = spectral.dominant_projector(spectral.sym_eig3(A, method=method), 1e-3)
        return e, s, g, Rw, E, R, U, ps, dR, Us, sv, V, ss, P

    l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13 = (looped[name] for name, _ in shapes)
    d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13 = (direct[name] for name, _ in shapes)

    @ti.kernel
    def run():
        e, s, g, Rw, E, R, U, ps, dR, Us, sv, V, ss, P = everything(A[None], W[None], F[None], H[None])
        for i in range(n):
            l0[i] = e
            l1[i] = s
            l2[i] = g
            l3[i] = Rw
            l4[i] = E
            l5[i] = R
            l6[i] = U
            l7[i] = ps
            l8[i] = dR
            l9[i] = Us
            l10[i] = sv
            l11[i] = V
            l12[i] = ss
            l13[i] = P
        for i in range(n):
            # The same function compiled inside the parallel loop.
            e2, s2, g2, Rw2, E2, R2, U2, ps2, dR2, Us2, sv2, V2, ss2, P2 = everything(A[None], W[None], F[None], H[None])
            d0[i] = e2
            d1[i] = s2
            d2[i] = g2
            d3[i] = Rw2
            d4[i] = E2
            d5[i] = R2
            d6[i] = U2
            d7[i] = ps2
            d8[i] = dR2
            d9[i] = Us2
            d10[i] = sv2
            d11[i] = V2
            d12[i] = ss2
            d13[i] = P2

    run()
    eps = _eps(dtype)
    for name, shape in shapes:
        got = looped[name].to_numpy().astype(np.float64)
        ref = direct[name].to_numpy().astype(np.float64)
        assert np.all(np.isfinite(got)), name
        assert np.array_equal(got, np.broadcast_to(got[0], got.shape)), name
        if shape is None:
            assert np.all(got == spectral.STATUS_OK) and np.array_equal(got, ref), name
        elif name in ("svd_U", "svd_V"):
            # Column signs may differ between two compilations; U diag(s) V^T may not.
            continue
        else:
            np.testing.assert_allclose(got[0], ref[0], rtol=0, atol=TOL_EPS * eps * max(np.abs(ref[0]).max(), 1.0), err_msg=name)
    Ul, sl, Vl = (looped[k].to_numpy().astype(np.float64)[0] for k in ("svd_U", "svd_s", "svd_V"))
    Ud, sd, Vd = (direct[k].to_numpy().astype(np.float64)[0] for k in ("svd_U", "svd_s", "svd_V"))
    np.testing.assert_allclose((Ul * sl) @ Vl.T, (Ud * sd) @ Vd.T, rtol=0, atol=2 * TOL_EPS * eps * 1.2)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
def test_decomposition_argument_errors():
    M2 = ti.Matrix.field(2, 2, ti.f64, shape=())
    v3 = ti.Vector.field(3, ti.f64, shape=())
    vi = ti.Vector.field(3, ti.i32, shape=())
    Mi = ti.Matrix.field(3, 3, ti.i32, shape=())
    M = ti.Matrix.field(3, 3, ti.f64, shape=())
    M32 = ti.Matrix.field(3, 3, ti.f32, shape=())
    s32 = ti.field(ti.f32, shape=())
    s64 = ti.field(ti.f64, shape=())
    assert inspect.signature(spectral.sym_expm).parameters["method"].default == "closed_form_tight"
    for name, role, call in (
        ("sym_eigvals3_scaled_jacobi", "A", spectral.sym_eigvals3_scaled_jacobi),
        ("skew_exp", "W", spectral.skew_exp),
        ("sym_expm", "A", spectral.sym_expm),
        ("polar3", "F", spectral.polar3),
        ("svd3", "F", spectral.svd3),
        ("polar3_rotation_jvp", "R", lambda X: spectral.polar3_rotation_jvp(X, X, X)),
    ):
        for field, message in (
            (M2, rf"{name}: {role} must be a \(3, 3\) matrix, got shape \(2, 2\)"),
            (v3, rf"{name}: {role} must be a \(3, 3\) matrix, got shape \(3,\)"),
            (Mi, rf"{name} supports f32 and f64, got i32"),
        ):
            with pytest.raises(ti.TaichiTypeError, match=message):
                _error_kernel(call, field)()
    for bad in ("qr", 3, None):
        with pytest.raises(
            ti.TaichiSyntaxError,
            match=r"sym_expm: method must be 'closed_form_tight', 'closed_form', 'jacobi' or 'hybrid'",
        ):
            _error_kernel(lambda A, bad=bad: spectral.sym_expm(A, method=bad), M)()
    assert inspect.signature(spectral.polar3).parameters["method"].default == "jacobi"
    assert inspect.signature(spectral.svd3).parameters["method"].default == "jacobi"
    assert dict(spectral.POLAR_QDWH_ITERATIONS) == {"f32": 5, "f64": 6}
    for name, call in (("polar3", spectral.polar3), ("svd3", spectral.svd3)):
        for bad in ("bad", "QDWH", 3, None):
            with pytest.raises(ti.TaichiSyntaxError, match=rf"{name}: method must be 'newton', 'qdwh' or 'jacobi'"):
                _error_kernel(lambda A, bad=bad, call=call: call(A, method=bad), M)()
        for good in POLAR_METHODS:
            _error_kernel(lambda A, good=good, call=call: call(A, method=good), M)()
        with pytest.raises(ti.TaichiTypeError, match=rf"{name} supports f32 and f64, got i32"):
            _error_kernel(lambda A, call=call: call(A, method="qdwh"), Mi)()

    def with_two(call, first, second):
        @ti.kernel
        def run():
            call(first[None], second[None])

        return run

    for role, call in (
        ("U", lambda R, X: spectral.polar3_rotation_jvp(R, X, R)),
        ("H", lambda R, X: spectral.polar3_rotation_jvp(R, R, X)),
    ):
        for extra, got in ((v3, r"\(3,\) of f64"), (M32, r"\(3, 3\) of f32"), (s64, r"\(\) of f64")):
            with pytest.raises(
                ti.TaichiTypeError, match=rf"polar3_rotation_jvp: {role} must be a \(3, 3\) matrix of f64, got shape {got}"
            ):
                with_two(call, M, extra)()
        with_two(call, M, M)()

    for field, message in (
        (M, r"eig3_min_normalized_gap: evals must be a 3-vector, got shape \(3, 3\)"),
        (s64, r"eig3_min_normalized_gap: evals must be a 3-vector, got shape \(\)"),
        (vi, r"eig3_min_normalized_gap supports f32 and f64, got i32"),
    ):
        with pytest.raises(ti.TaichiTypeError, match=message):
            _error_kernel(spectral.eig3_min_normalized_gap, field)()
    _error_kernel(spectral.eig3_min_normalized_gap, v3)()

    with pytest.raises(ti.TaichiTypeError, match=r"dominant_projector needs a SymEig3, got"):
        _error_kernel(lambda A: spectral.dominant_projector(A, 0.1), M)()
    for field, bad, message in (
        (M, -1.0, r"rtol must be a non-negative finite number of f64"),
        (M, float("inf"), r"rtol must be a non-negative finite number of f64"),
        (M, float("nan"), r"rtol must be a non-negative finite number of f64"),
        (M32, 1e300, r"rtol must be a non-negative finite number of f32"),
        (M, True, r"rtol must be a number or a scalar of f64"),
    ):
        with pytest.raises(ti.TaichiTypeError, match=rf"dominant_projector: {message}"):
            _error_kernel(lambda A, bad=bad: spectral.dominant_projector(spectral.sym_eig3(A), bad), field)()
    with pytest.raises(ti.TaichiTypeError, match=r"dominant_projector: rtol must be a scalar of f64, got shape \(\) of f32"):
        with_two(lambda A, x: spectral.dominant_projector(spectral.sym_eig3(A), x), M, s32)()
    with_two(lambda A, x: spectral.dominant_projector(spectral.sym_eig3(A), x), M, s64)()
    _error_kernel(lambda A: spectral.dominant_projector(spectral.sym_eig3(A), 0), M)()


@pytest.mark.parametrize("method", spectral._METHODS)
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_every_method_in_a_real_function(method):
    """Called directly in a real function, and in one that another real function calls."""
    mat3 = ti.types.matrix(3, 3, ti.f64)

    @ti.real_func
    def lowest(A: mat3) -> ti.f64:
        evals, _ = ti.nw.spectral.sym_eigvals3(A, method=method)
        return evals[0]

    @ti.real_func
    def spread(A: mat3) -> ti.f64:
        return ti.nw.spectral.sym_eig3(A, method=method).evals[2] - lowest(A)

    @ti.kernel
    def run(a: ti.f64, b: ti.f64) -> ti.types.vector(2, ti.f64):
        A = ti.Matrix([[a, b, 0.0], [b, a, 0.0], [0.0, 0.0, a]], dt=ti.f64)
        return ti.Vector([lowest(A), spread(A)], dt=ti.f64)

    # The eigenvalues are a - b, a and a + b.
    np.testing.assert_allclose(run(2.0, 0.5).to_numpy(), [1.5, 1.0], rtol=1e-13)
    np.testing.assert_allclose(run(2.0, 0.0).to_numpy(), [2.0, 0.0], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_default_svd3_in_a_real_function(dtype, native):
    """The factors in a real function are accurate and have the bits of those in a kernel."""
    eps = float(np.finfo(_np(dtype)).eps)
    cases = np.concatenate([
        jacobi_cases(_np(dtype)),
        np.array([np.eye(3), np.zeros((3, 3)), np.diag([1.0, eps, eps**2]), np.diag([-1.0, 1.0, 2.0]),
                  [[1, 1 + eps, 2], [1, 1, 2], [1, 1, 2]]], dtype=_np(dtype)),
        np.random.default_rng(83).standard_normal((40, 3, 3)).astype(_np(dtype)),
    ])
    n = len(cases)
    mat3, vec3 = ti.types.matrix(3, 3, dtype), ti.types.vector(3, dtype)
    factors = ti.types.struct(U=mat3, s=vec3, V=mat3, status=ti.i32)
    F, U, V = (ti.Matrix.field(3, 3, dtype, shape=n) for _ in range(3))
    s, status = ti.Vector.field(3, dtype, shape=n), ti.field(ti.i32, shape=n)
    F.from_numpy(cases)

    @ti.real_func
    def factor(A: mat3) -> factors:
        u, sv, v, code = spectral.svd3(A, native=ti.static(native))
        return factors(U=u, s=sv, V=v, status=code)

    @ti.kernel
    def run():
        for i in F:
            r = factor(F[i])
            U[i], s[i], V[i], status[i] = r.U, r.s, r.V, r.status

    @ti.kernel
    def run_inlined():
        for i in F:
            U[i], s[i], V[i], status[i] = spectral.svd3(F[i], native=ti.static(native))

    run_inlined()
    inlined = [f.to_numpy() for f in (U, s, V, status)]
    for f in (U, s, V, status):
        f.fill(-1)
    run()
    for f, want in zip((U, s, V, status), inlined):
        assert f.to_numpy().tobytes() == want.tobytes()
    u, sv, v = (f.to_numpy().astype(np.float64) for f in (U, s, V))
    assert np.all(status.to_numpy() == spectral.STATUS_OK)
    assert np.all(sv[:, :-1] >= sv[:, 1:]) and np.all(sv >= 0)
    for i, A in enumerate(cases.astype(np.float64)):
        tol = 32 * eps * max(abs(A).max(), 1e-30)
        np.testing.assert_allclose((u[i] * sv[i]) @ v[i].T, A, rtol=0, atol=tol)
        np.testing.assert_allclose(u[i].T @ u[i], np.eye(3), rtol=0, atol=32 * eps)
        np.testing.assert_allclose(v[i].T @ v[i], np.eye(3), rtol=0, atol=32 * eps)
