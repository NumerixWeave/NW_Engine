"""Constitutive updates and identities on exact principal-frame fixtures."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from tests import test_utils


DATA = Path(__file__).with_name("data") / "nw_spectral_oracle"
CASE = json.loads((DATA / "composed.json").read_text())
spectral = ti.nw.spectral
backend = test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64, fast_math=False)
methods = pytest.mark.parametrize("method", ["default", "jacobi"])
precisions = pytest.mark.parametrize("dtype", [ti.f32, ti.f64])


def solver(fn, method):
    return fn if method == "default" else partial(fn, method=method)


def ref(key):
    a = np.asarray(CASE[key], dtype=float)
    return a.reshape(3, 3) if a.size == 9 else a


def fields(dtype, *keys):
    result = []
    for key in keys:
        field = ti.Matrix.field(3, 3, dtype, shape=())
        field[None] = ref(key)
        result.append(field)
    return result


def epsilon(dtype):
    return 2.0**(-23 if dtype == ti.f32 else -52)


def score(actual, expected, bound):
    error = np.max(np.abs(np.asarray(actual, dtype=float) - expected))
    if not np.isfinite(error):
        return float("inf")
    return float(error / bound if bound else (float("inf") if error else 0))


def report(tmp_path, scores, **metadata):
    path = tmp_path / "ratios.json"
    path.write_text(json.dumps(dict(error_over_bound={k: v if np.isfinite(v) else "inf"
                                                      for k, v in scores.items()}, **metadata), indent=2))
    assert all(v <= 1 for v in scores.values()), (path, {k: v for k, v in scores.items() if v > 1})


@backend
@precisions
@methods
def test_hencky(dtype, method, tmp_path):
    eig = solver(spectral.sym_eig3, method)
    f, q, direction = fields(dtype, "f", "q", "h")
    out = ti.Matrix.field(3, 3, dtype, shape=4)
    eps = epsilon(dtype)
    step = eps**(1/3)

    @ti.func
    def elastic(h):
        return ti.cast(4, dtype)*h + ti.cast(5/3, dtype)*h.trace()*ti.Matrix.identity(dtype, 3)

    @ti.func
    def stress(b):
        return elastic(spectral.spd_log(eig(b), ti.cast(0.25, dtype)) * ti.cast(0.5, dtype))

    @ti.kernel
    def run():
        b = f[None] @ f[None].transpose()
        qf = q[None] @ f[None]
        h = direction[None]
        t = ti.cast(step, dtype)
        out[0] = stress(b)
        out[1] = stress(qf @ qf.transpose())
        tangent = spectral.dlog_full(eig(b), ti.cast(0.25, dtype))
        out[2] = elastic(ti.nw.tensors.tensor4_apply(tangent, h) * ti.cast(0.5, dtype))
        out[3] = (stress(b+t*h)-stress(b-t*h))/(ti.cast(2, dtype)*t)

    run()
    tau, rotated, tangent, fd = out.to_numpy().astype(float)
    # Log has slope 1/lambda_min (here 1); allow 64 eps ||b|| per
    # eigensolve and Gram product. The stress map on log has norm 9/2.
    norm_h = np.linalg.norm(ref("h"))
    shift = 2*64*eps*9
    stress_bound = 4.5*shift
    derivative_bound = 4.5*(shift+64*eps)*norm_h
    # Resolvent integral bounds ||D^3 log[H,H,H]|| by 2(||H||/lo)^3.
    lo = 1-step*norm_h
    fd_bound = stress_bound/(lo*step) + 4.5*step**2*(norm_h/lo)**3/3
    report(tmp_path, dict(stress=score(tau, ref("tau"), stress_bound),
                          objectivity=score(rotated, ref("q") @ tau @ ref("q").T, 3*stress_bound),
                          tangent=score(tangent, ref("dtau"), derivative_bound),
                          difference=score(fd, ref("dtau"), fd_bound),
                          tangent_difference=score(fd, tangent, fd_bound+derivative_bound)))


@backend
@precisions
@methods
def test_plastic(dtype, method, tmp_path):
    eig = solver(spectral.sym_eig3, method)
    (b,) = fields(dtype, "b")
    flow = ti.Matrix.field(3, 3, dtype, shape=2)
    flow[0], flow[1] = ref("coax"), ref("noncoax")
    out = ti.Matrix.field(3, 3, dtype, shape=(2, 2))

    @ti.kernel
    def run():
        floor = ti.cast(0.25, dtype)
        logb = spectral.spd_log(eig(b[None]), floor)
        for i in range(2):
            increment = flow[i] * ti.cast(0.25, dtype)
            updated = spectral.sym_exp(eig(logb-increment))
            out[i, 0] = updated
            out[i, 1] = spectral.sym_exp(eig(spectral.spd_log(eig(updated), floor)+increment))

    run()
    # 64 eps per spectral reconstruction. Log slope <= 1 and exp
    # slope <= 5; subtraction and second solve act at generator scale.
    bound = 64*epsilon(dtype)*5*(9 + np.log(9) + np.log(5) + 1)
    # Reverse log slope <= 1/2 and reverse exp slope <= 9.
    reverse_bound = 9*(bound/2 + 64*epsilon(dtype)*(5/2 + 2*np.log(9) + 1))
    scores = {}
    for name, (value, back) in zip(("coax", "noncoax"), out.to_numpy()):
        scores[name] = score(value, ref("be_"+name), bound)
        scores[name+"/roundtrip"] = score(back, ref("b"), reverse_bound)
    report(tmp_path, scores)


@backend
@precisions
@methods
def test_damage(dtype, method, tmp_path):
    eig = solver(spectral.sym_eig3, method)
    strain, direction, zero = fields(dtype, "strain", "direction", "zero")
    out = ti.Matrix.field(3, 3, dtype, shape=4)
    energies = ti.Vector.field(2, dtype, shape=())
    cluster = ti.Matrix.field(9, 9, dtype, shape=())

    @ti.kernel
    def run():
        e = strain[None]
        r = eig(e)
        plus = spectral.positive_part(r)
        two = ti.cast(2, dtype)
        four = ti.cast(4, dtype)
        pos, neg = spectral.spectral_energies(r, two, two)
        energies[None] = ti.Vector([pos, neg])
        eye = ti.Matrix.identity(dtype, 3)
        out[0], out[1] = plus, e-plus
        out[2] = two*ti.max(e.trace(), ti.cast(0, dtype))*eye + four*plus
        full = spectral.positive_part_tangent_full(r)
        out[3] = two*direction[None].trace()*eye + four*ti.nw.tensors.tensor4_apply(full, direction[None])
        cluster[None] = spectral.positive_part_tangent_full(eig(zero[None]))

    run()
    eps = epsilon(dtype)
    # Positive part is 1-Lipschitz in Frobenius norm. Gradient norms
    # bound energy errors. Projector variations scale as shift/min gap.
    shift = 64*eps*np.linalg.norm(ref("strain"))
    bounds = [shift, 2*shift, 10*shift, 16*shift*np.linalg.norm(ref("direction"))/2]
    scores = {k: score(v, ref(k), b) for k, v, b in zip(
        ("plus", "minus", "stress", "dstress"), out.to_numpy(), bounds)}
    for name, value in zip(("energy_plus", "energy_minus"), energies.to_numpy()):
        scores[name] = score(value, ref(name), shift * 10*np.linalg.norm(ref("strain")))
    op = cluster.to_numpy().astype(float)
    extrema = np.linalg.eigvalsh((op+op.T)/2) if np.isfinite(op).all() else [-np.inf, np.inf]
    scores["cluster_interval"] = max(0, -extrema[0], extrema[-1]-1)/(128*eps)
    report(tmp_path, scores)


@backend
@precisions
@methods
@pytest.mark.parametrize("polar", ["newton", "qdwh"])
def test_polar_stretch(dtype, method, polar, tmp_path):
    eig = solver(spectral.sym_eig3, method)
    f, w = fields(dtype, "f", "w")
    out = ti.Matrix.field(3, 3, dtype, shape=7)
    status = ti.Vector.field(2, ti.i32, shape=())

    @ti.kernel
    def run():
        c = eig(f[None].transpose() @ f[None])
        u = spectral.sym_sqrt(c)
        r, stretch, code = spectral.polar3(f[None], method=polar)
        l, s, v, svd_code = spectral.svd3(f[None], method=polar)
        out[0], out[1], out[2] = u, stretch, r
        out[3] = v @ ti.Matrix([
            [s[0], 0, 0], [0, s[1], 0], [0, 0, s[2]]], dt=dtype) @ v.transpose()
        floor = ti.cast(0.25, dtype)
        out[4] = spectral.spd_log(eig(u), floor) - spectral.spd_log(c, floor) * ti.cast(0.5, dtype)
        out[5], out[6] = spectral.skew_exp(w[None]), l @ v.transpose()
        status[None] = ti.Vector([code, svd_code])

    run()
    u, stretch, rot, svd_u, log_error, skew, svd_r = out.to_numpy().astype(float)
    # Gram scale 9; sqrt slope <= 1/2. Polar allowance 8 eps ||F||.
    eps = epsilon(dtype)
    gram = 64*eps*9
    polar_bound = 8*eps*np.linalg.norm(ref("f"))
    ub = gram/2 + 64*eps*3
    report(tmp_path, dict(root=score(u, ref("u"), ub), polar=score(stretch, u, polar_bound+ub),
                          svd=score(svd_u, u, polar_bound+ub+64*eps*3),
                          rotation=score(rot, ref("r"), polar_bound),
                          svd_rotation=score(svd_r, rot, 96*eps), log=score(log_error, 0, ub+gram/2+64*eps*3),
                          axis_angle=score(skew, ref("r"), 16*eps), status=float(any(status.to_numpy()))*2))


@backend
@precisions
@methods
def test_shared_decomposition(dtype, method, tmp_path):
    eig = solver(spectral.sym_eig3, method)
    a, direction = fields(dtype, "b", "h")
    out = ti.Matrix.field(3, 3, dtype, shape=11)
    roots = ti.Vector.field(3, dtype, shape=())

    @ti.kernel
    def run():
        r = eig(a[None])
        h = direction[None]
        floor = ti.cast(0.25, dtype)
        loga = spectral.spd_log(r, floor)
        sqrt = spectral.sym_sqrt(r)
        inv = spectral.sym_invsqrt(r, floor)
        dl = spectral.dlog_apply(r, h, floor)
        ds = spectral.dsqrt_apply(r, h, floor)
        roots[None] = r.evals
        out[0], out[1], out[2], out[3] = loga, spectral.sym_exp(r), sqrt, inv
        out[4], out[5], out[6], out[7] = dl, spectral.dexp_apply(r, h), ds, -inv @ ds @ inv
        lr = eig(loga)
        out[8], out[9], out[10] = spectral.sym_exp(lr), sqrt @ inv, spectral.dexp_apply(lr, dl)

    run()
    # Unit minimum root; log/sqrt/invsqrt first and second slopes <= 1.
    # Exp and its second derivative are <= exp(9), or 9 at log(A).
    eps = epsilon(dtype)
    shift = 64*eps*9
    h = np.linalg.norm(ref("h"))
    names = ("logb", "expb", "sqrtb", "invsqrtb", "dlog", "dexp", "dsqrt", "dinvsqrt", "b", "I", "h")
    bounds = [2, 2*np.exp(9), 2, 2, 2*h, 2*h*np.exp(9), 2*h, 6*h, 3*9, 2*(1+3), 6*9*h]
    scores = {k: score(v, np.eye(3) if k == "I" else ref(k), shift*b)
              for k, v, b in zip(names, out.to_numpy(), bounds)}
    scores["roots"] = score(roots.to_numpy(), ref("roots"), 32*eps*9)
    report(tmp_path, scores)


@backend
@precisions
@methods
def test_yield_gap(dtype, method, tmp_path):
    eigvals = solver(spectral.sym_eigvals3, method)
    precision = "f32" if dtype == ti.f32 else "f64"
    eps = epsilon(dtype)
    samples = []
    for name in ("spectra", "ladders"):
        for i, case in enumerate(json.loads((DATA / (name+".json")).read_text())["cases"]):
            if precision in case:
                samples.append((f"{name}/{i}/{case['family']}", case[precision]))
    for delta in (0.9e-6, 1e-6, 1.1e-6):
        delta = float(np.float32(delta)) if dtype == ti.f32 else delta
        samples.append((f"threshold/{delta}", dict(input=[0, 0, 0, delta, 0, 1], roots=[0, delta, 1])))
    count = len(samples)
    a = ti.Matrix.field(3, 3, dtype, shape=count)
    vals = ti.Vector.field(3, dtype, shape=(count, 2))
    gaps = ti.Vector.field(2, dtype, shape=count)
    status = ti.Vector.field(2, ti.i32, shape=count)

    @ti.kernel
    def run():
        for i in range(count):
            x, cx = spectral.sym_eigvals3_scaled_jacobi(a[i])
            y, cy = eigvals(a[i])
            vals[i, 0], vals[i, 1] = x, y
            gaps[i] = ti.Vector([spectral.eig3_min_normalized_gap(x), spectral.eig3_min_normalized_gap(y)])
            status[i] = ti.Vector([cx, cy])

    for i, (_, sample) in enumerate(samples):
        xx, xy, xz, yy, yz, zz = sample["input"]
        a[i] = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
    run()
    scores, ambiguous = {}, []
    threshold = 1e-6
    for (key, sample), (x, y), gs, codes in zip(samples, vals.to_numpy().astype(float),
                                                  gaps.to_numpy(), status.to_numpy()):
        target = np.asarray(sample["roots"], dtype=float)
        scale = np.max(abs(target))
        shift = 32*eps*scale
        scores[key+"/scaled"] = score(x, target, shift)
        scores[key+"/roots"] = score(y, target, shift)
        scores[key+"/agreement"] = score(x, y, 2*shift)
        scores[key+"/status"] = 2*int(any(codes) or not np.isfinite(gs).all())
        # Each gap has two perturbed endpoints and a perturbed denominator.
        # Propagate their intervals through the documented zero cutoff.
        gap = min(np.diff(target))
        lower = max(0., gap-2*shift)/(scale+shift) if scale else 0.
        upper = (gap+2*shift)/(scale-shift) if scale else 0.
        boundary = max(threshold, 64*eps)
        if lower <= boundary <= upper:
            ambiguous.append(key)
        else:
            scores[key+"/branch"] = 2*int(any(bool(v > threshold) != (gap > boundary*scale) for v in gs))
    report(tmp_path, scores, threshold_exceptions=ambiguous)


@backend
@precisions
@methods
def test_spd_edge_compositions(dtype, method, tmp_path):
    eig = solver(spectral.sym_eig3, method)
    eps = epsilon(dtype)
    data = json.loads((DATA/"spectra.json").read_text())["cases"]
    precision = "f32" if dtype == ti.f32 else "f64"
    samples = {}
    for c in data:
        family = c["family"]
        if family in ("simple", "double", "near_isotropic_8", "graded_spd_3", "graded_spd_9"):
            if family == "graded_spd_9" and dtype == ti.f32:
                continue  # 32 eps ||A|| exceeds the smallest root.
            samples.setdefault(family, c[precision])
    samples["isotropic"] = dict(input=[2, 0, 0, 2, 0, 2], roots=[2, 2, 2])
    for power in (-60, 60):
        samples[f"scale_2^{power}"] = {
            k: np.ldexp(np.asarray(samples["simple"][k], dtype=float), power) for k in ("input", "roots")}
    count = len(samples)
    a = ti.Matrix.field(3, 3, dtype, shape=count)
    floor = ti.field(dtype, shape=count)
    out = ti.Matrix.field(3, 3, dtype, shape=(count, 2))

    @ti.kernel
    def run():
        for i in range(count):
            r = eig(a[i])
            loga = spectral.spd_log(r, floor[i])
            out[i, 0] = spectral.sym_exp(eig(loga))
            out[i, 1] = spectral.sym_sqrt(r) @ spectral.sym_invsqrt(r, floor[i])

    for i, c in enumerate(samples.values()):
        xx, xy, xz, yy, yz, zz = c["input"]
        a[i] = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
        floor[i] = float(c["roots"][0])/4
    run()
    scores = {}
    for (family, c), operand, (rebuilt, product) in zip(samples.items(), a.to_numpy(), out.to_numpy()):
        lo, _, hi = np.asarray(c["roots"], dtype=float)
        # The same roots enter sqrt and reciprocal sqrt, so eigenvalue
        # perturbations cancel. Rounded basis products amplify as sqrt(kappa).
        scores[family+"/inverse"] = score(product, np.eye(3), 128*eps*np.sqrt(hi/lo))
        # exp(log(root)) also cancels root perturbations. The first solve
        # contributes its reconstruction error; the second acts on log(A)
        # with exponential slope hi, including when all logs are negative.
        scores[family+"/roundtrip"] = score(rebuilt, operand, 128*eps*hi*(1+max(abs(np.log([lo, hi])))))
    report(tmp_path, scores)
