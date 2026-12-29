"""Range and conditioning of spectral decompositions."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _curvature, spectral as sp, tensors
from tests import test_utils


def _range(fp, native, method):
    t, power = (np.float32, 125) if fp == ti.f32 else (np.float64, 1021)
    if method == "conditioning":
        return _polar_jacobi(fp, native)
    scales = np.array([2.**power * k for k in (.5, 1, 2, 3)] + [.99 * np.finfo(t).max], dtype=t)
    op, m = method.split("/")
    if op in ("positive", "log", "sqrt", "exp", "rotation"):
        # The derivatives divide by gaps and traces that must stay below the threshold.
        scales = np.array([2.**(power - 2), 2.**(power - 1)], dtype=t)
    if native and (m == "qdwh" or op in ("angle", "curve")):
        pytest.skip("Inline only")
    symmetric = np.array([[1., .03, -.02], [.03, .75, .04], [-.02, .04, .25]])
    forms = [np.diag([1., .75, .25]), symmetric]
    if op in ("svd", "polar"):
        forms.append(np.array([[1., .02, -.04], [-.03, .75, .05], [.02, -.01, .25]]))
    if op == "angle":
        forms = [np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])]
    if op == "positive":
        forms = [np.diag([-k, .5, 1.]) for k in (.25, .75)]
    if op in ("log", "sqrt"):
        forms = [np.diag([1/1024, .5, 1.])]
    if op == "exp":
        forms = [np.diag([-1., -.5, 0.])]
    if op == "rotation":
        forms = [np.diag([1., .5, .25])]
    data = (np.array(forms, dtype=t)[:, None] * scales[None, :, None, None]).reshape(-1, 3, 3)
    if op == "exp":
        data[:, 2, 2] = 8
    n = len(data)
    a, left, right = [ti.Matrix.field(3, 3, fp, shape=n) for _ in range(3)]
    a.from_numpy(data)
    out = ti.Vector.field(3, fp, shape=n)
    status = ti.field(ti.i32, shape=n)
    curvature = _curvature._jacobi_dir if m == "jacobi" else _curvature.min_curvature_dir

    @ti.kernel
    def run():
        for i in a:
            if ti.static(op == "eig"):
                r = sp.sym_eig3(a[i], method=m, native=native)
                out[i], status[i] = r.evals, r.status
                left[i], right[i] = r.evecs, r.evecs
            elif ti.static(op == "values"):
                out[i], status[i] = sp.sym_eigvals3(a[i], method=m, native=native)
            elif ti.static(op == "scaled"):
                out[i], status[i] = sp.sym_eigvals3_scaled_jacobi(a[i], native=native)
            elif ti.static(op == "svd"):
                u, s, v, code = sp.svd3(a[i], method=m, native=native)
                out[i], status[i] = s, code
                left[i], right[i] = u, v
            elif ti.static(op == "curve"):
                v, value, code = curvature(a[i], 3, 0, 64)
                out[i], status[i] = v, code
                left[i][0, 0] = value
            elif ti.static(op == "angle"):
                out[i][0] = tensors.lode_angle(a[i])
            elif ti.static(op == "rotation"):
                h = ti.Matrix.zero(fp, 3, 3)
                h[0, 1] = a[i][0, 0]
                left[i] = sp.polar3_rotation_jvp(ti.Matrix.identity(fp, 3), a[i], h, native=native)
            elif ti.static(op in ("positive", "sqrt", "log", "exp")):
                r = sp.sym_eig3(a[i], method="jacobi", native=native)
                status[i] = r.status
                h = ti.Matrix.zero(fp, 3, 3)
                h[0, 2] = 1
                h[2, 0] = 1
                if ti.static(op == "positive"):
                    out[i][0] = sp.positive_part_tangent_apply(r, h, native=native)[0, 2]
                    out[i][1] = sp.positive_part_tangent_full(r, native=native)[2, 2]
                elif ti.static(op == "exp"):
                    out[i][0] = sp.dexp_apply(r, h, native=native)[0, 2]
                    out[i][1] = sp.dexp_full(r, native=native)[2, 2]
                elif ti.static(op == "sqrt"):
                    out[i][0] = sp.dsqrt_apply(r, h, 1.0, native=native)[0, 2]
                    out[i][1] = sp.dsqrt_full(r, 1.0, native=native)[2, 2]
                else:
                    out[i][0] = sp.dlog_apply(r, h, 1.0, native=native)[0, 2]
                    out[i][1] = sp.dlog_full(r, 1.0, native=native)[2, 2]
            else:
                r, h, code = sp.polar3(a[i], method=m, native=native)
                left[i], right[i] = r, h
                status[i] = code

    run()
    assert not status.to_numpy().any()
    scale = np.tile(scales.astype(float), len(forms))[:, None]
    f = data.astype(float) / scale[:, :, None]
    l, r, y = [field.to_numpy().astype(float) for field in (left, right, out)]
    tol = 64 * np.finfo(t).eps
    if op == "rotation":
        expected = np.array([[0, 2/3, 0], [-2/3, 0, 0], [0, 0, 0]])
        assert abs(l - expected).max() <= tol
    elif op == "positive":
        assert abs(y[:, :2] - 1 / (1 - f[:, 0, 0:1])).max() <= tol
    elif op in ("exp", "sqrt", "log"):
        low, high = data[:, 0, 0].astype(float), data[:, 2, 2].astype(float)
        func = getattr(np, op)
        expected = (func(high) - func(low)) / (high - low)
        assert abs(y[:, :2] / expected[:, None] - 1).max() <= tol
    elif op == "angle":
        assert abs(y[:, 0] - np.pi/6).max() <= tol
    elif op == "curve":
        root = np.linalg.eigvalsh(f)[:, :1]
        assert abs(l[:, 0, 0:1] / scale - root).max() <= tol
        assert abs(np.linalg.norm(y, axis=1) - 1).max() <= tol
        assert abs(np.einsum("nij,nj->ni", f, y) - root * y).max() <= tol
    elif op == "polar":
        stretch = r / scale[:, :, None]
        assert abs(stretch[:len(scales)] - f[:len(scales)]).max() <= tol
        assert abs(l @ stretch - f).max() <= tol
        assert abs(l.transpose(0, 2, 1) @ l - np.eye(3)).max() <= tol
        assert abs(np.linalg.eigvalsh(stretch)[:, ::-1] - np.linalg.svd(f, compute_uv=False)).max() <= tol
    else:
        expected = np.linalg.svd(f, compute_uv=False) if op == "svd" else np.linalg.eigvalsh(f)
        assert abs(y / scale - expected).max() <= tol
        if op in ("svd", "eig"):
            assert abs((l * (y / scale)[:, None, :]) @ r.transpose(0, 2, 1) - f).max() <= tol
            for q in (l, r):
                assert abs(q.transpose(0, 2, 1) @ q - np.eye(3)).max() <= tol


CASES = [op + "/" + m for op in ("eig", "values")
         for m in ("jacobi", "hybrid", "closed_form", "closed_form_tight")]
CASES += ["conditioning", "curve/laguerre", "curve/jacobi", "angle/", "rotation/", "positive/", "log/", "exp/", "sqrt/"]
CASES += ["scaled/", "svd/newton", "svd/qdwh", "svd/jacobi", "polar/newton", "polar/qdwh", "polar/jacobi"]


@pytest.mark.parametrize("fp", [ti.f32, ti.f64])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("method", CASES)
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False, default_fp=ti.f64)
def test_range(fp, native, method):
    _range(fp, native, method)


@pytest.mark.parametrize("fp", [ti.f32, ti.f64])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("method", CASES)
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True, default_fp=ti.f64)
def test_range_fast_math(fp, native, method):
    if "closed_form" in method and not native:
        pytest.skip("fast_math can undo the scaling of the inline closed form")
    _range(fp, native, method)


@pytest.mark.parametrize("method", ["curve/laguerre", "curve/jacobi"])
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False, default_fp=ti.f32)
def test_curvature_f64_with_f32_default(method):
    # test_range exercises the reverse pairing with the same NumPy reference.
    _range(ti.f64, False, method)


def _polar_inputs(t):
    rng = np.random.default_rng(389)
    stop = 6 if t == np.float32 else 14
    cases = []
    for _ in range(8):
        left, right = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2)]
        cases.append((left * [1., .7, .4]) @ right.T)
    for d in 10.0 ** -np.arange(stop + 1):
        for spectrum in ([1, d, d], [1, np.sqrt(d), d], [1, 1, d]):
            left, right = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2)]
            cases.append((left * spectrum) @ right.T)
    for scale in (np.finfo(t).tiny * 16., np.finfo(t).max / 4.):
        cases.append(np.diag([1., .5, .25]) * scale)
    cases.extend([-f for f in cases[:4]])
    cases.extend([np.diag([1., 1., -1.]), np.diag([1., 1., 0.]), np.zeros((3, 3)),
                  np.diag([1., np.inf, 1.]), np.diag([1., np.nan, 1.])])
    return np.asarray(cases, dtype=t)


def _polar_jacobi(fp, native):
    t = np.float32 if fp == ti.f32 else np.float64
    data = _polar_inputs(t)
    a, rotation, stretch = [ti.Matrix.field(3, 3, fp, shape=len(data)) for _ in range(3)]
    status = ti.field(ti.i32, shape=len(data))
    reference = ti.Matrix.field(3, 3, fp, shape=11)
    a.from_numpy(data)

    @ti.kernel
    def run():
        for i in a:
            r, h, code = sp.polar3(a[i], method="jacobi", native=native)
            rotation[i], stretch[i], status[i] = r, h, code
        for i in reference:
            r0, h0, code0 = sp.polar3(a[i], method="newton")
            reference[i] = r0

    run()
    codes = status.to_numpy()
    assert not codes[:-9].any()
    assert list(codes[-9:]) == [sp.STATUS_OUTSIDE_DOMAIN] * 7 + [sp.STATUS_NONFINITE] * 2
    r, h = rotation.to_numpy().astype(float), stretch.to_numpy().astype(float)
    assert not r[-9:].any() and not h[-9:].any()
    r, h, f = r[:-9], h[:-9], data[:-9].astype(float)
    scale = abs(f).max(axis=(1, 2))[:, None, None]
    tol = 64 * np.finfo(t).eps
    assert abs(r[:11] - reference.to_numpy()).max() <= tol
    assert abs(r.transpose(0, 2, 1) @ r - np.eye(3)).max() <= tol
    assert np.all(np.linalg.det(r) > 0)
    assert np.array_equal(h, h.transpose(0, 2, 1))
    assert np.linalg.eigvalsh(h / scale).min() > 0
    assert abs(r @ (h / scale) - f / scale).max() <= tol
