"""Compare symmetric eigensolvers with the spectrum of each represented input."""

import gzip
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from tests import test_utils


DATA = Path(__file__).with_name("data") / "nw_spectral_oracle" / "spectra.json"
AXES = range(3)
UPPER = [(i, j) for i in AXES for j in range(i, 3)]


def rational(text):
    numerator, _, denominator = text.partition("/")
    return Decimal(numerator) / Decimal(denominator or 1)


def symmetric(entries):
    rows = [[0] * 3 for _ in AXES]
    for (i, j), value in zip(UPPER, entries):
        rows[i][j] = rows[j][i] = value
    return rows


def frobenius(entries):
    return sum(value * value for value in entries).sqrt()


def ratio(error, bound):
    if bound:
        return error / bound
    return Decimal("Infinity") if error else Decimal(0)


def projector_ratios(case, projectors, ref, vec, eps, scale):
    exact = list(map(rational, case["roots"]))
    # Combine unresolved neighbours, including exact multiplicities. Only
    # the external gap controls the conditioning of the summed projector.
    edges = []
    end = 0
    for count, _ in case["clusters"][:-1]:
        end += count
        gap = min(ref[end] - ref[end-1], exact[end] - exact[end-1])
        if gap > 0 and gap >= eps.sqrt() * scale:
            edges.append((end, gap))
    if not edges:
        return
    start = 0
    spaces = [projectors[index] if k == 0 else None
              for count, index in case["clusters"] for k in range(count)]
    left_gap = Decimal("Infinity")
    for stop, right_gap in [*edges, (3, Decimal("Infinity"))]:
        gap = min(left_gap, right_gap)
        target = [space for space in spaces[start:stop] if space is not None]
        error = frobenius(
            sum(vec[i][k] * vec[j][k] for k in range(start, stop)) - sum(p[i][j] for p in target)
            for i in AXES for j in AXES
        )
        # Davis-Kahan scales the backward error by the inverse external gap.
        # 128 includes input rounding and conversion to Frobenius norm.
        yield ratio(error, 128 * eps * scale / gap)
        start, left_gap = stop, right_gap


def measure(case, sample, projectors, eps, rtol, values, vectors, rebuilt, values_only):
    ref = list(map(Decimal, sample["roots"]))
    scale = max(map(abs, ref))
    a = symmetric(map(Decimal.from_float, sample["input"]))
    # The guarded mean discards D = A - mean(A) I. Its Frobenius norm
    # is at most sqrt(6) * rtol * max|A_ij|, bounding root shifts and
    # both matrix errors. max|A_ij| <= scale; 3 rounds sqrt(6) up to
    # allow for rounding the mean. Jacobi has no guard (rtol = 0).
    guard_bound = 3 * rtol * scale
    scores = {}

    def record(name, error, tight_bound):
        scores[name] = ratio(error, max(tight_bound, guard_bound))
        scores[name + "_over_tight_bound"] = ratio(error, tight_bound)

    # Weyl converts a 3x3 normwise backward-error budget to absolute root
    # error. Allow 32 eps for scaling, rotations and rounding the roots.
    for name, roots in (("eigenvalues", values), ("values_only", values_only)):
        record(name, max(abs(x-y) for x, y in zip(roots, ref)), 32 * eps * scale)
        scores[name + "_unordered"] = int(roots != sorted(roots))

    # Three residual columns and two rounded basis factors in reconstruction
    # receive twice the scalar budget in the Frobenius norm.
    residual = frobenius(
        sum(a[i][j] * vectors[j][k] for j in AXES) - vectors[i][k] * values[k]
        for i in AXES for k in AXES
    )
    record("residual", residual, 64 * eps * scale)
    record(
        "reconstruction",
        frobenius(rebuilt[i][j] - a[i][j] for i in AXES for j in AXES), 64 * eps * scale
    )
    # Unit-length columns have unit scale; allow 32 eps for accumulated
    # rotation and normalization error across the nine Gram entries.
    scores["orthonormality"] = frobenius(
        sum(vectors[k][i] * vectors[k][j] for k in AXES) - int(i == j)
        for i in AXES for j in AXES
    ) / (32 * eps)
    # Inside the guard all three roots form one cluster, so no proper
    # subspace projector is specified. Decide from the represented input.
    mean = sum(ref) / 3
    entry_scale = max(abs(x) for row in a for x in row)
    merged = rtol > 0 and sum((x - mean)**2 for x in ref) <= 6 * (rtol * entry_scale)**2
    if not merged:
        scores["projector"] = max(projector_ratios(case, projectors, ref, vectors, eps, scale), default=None)
    if case["family"].startswith("graded_spd") and ref[0]:
        scores["smallest_relative_error"] = abs((values[0] - ref[0]) / ref[0])
    return scores


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("method", ["closed_form", "jacobi", "hybrid", "closed_form_tight"])
@pytest.mark.parametrize("fixture", [DATA, DATA.with_name("ladders.json")], ids=["spectra", "ladders"])
def test_spectral_oracle(dtype, method, fixture, tmp_path):
    precision = "f64" if dtype == ti.f64 else "f32"
    operations = ti.nw.capabilities()["operations"]
    for name in ("spectral.sym_eig3", "spectral.sym_eigvals3"):
        if "default_method" in operations[name]:
            assert operations[name]["default_method"] == "closed_form_tight"
    rtol = Decimal(0)
    if method == "closed_form":
        rtol = Decimal.from_float(ti.nw.spectral.CLOSED_FORM_ISOTROPY_RTOL[precision])
    data = json.loads(fixture.read_text())
    cases = [case for case in data["cases"] if precision in case]
    count = len(cases)
    operands = ti.Matrix.field(3, 3, dtype, shape=count)
    vectors = ti.Matrix.field(3, 3, dtype, shape=count)
    rebuilt = ti.Matrix.field(3, 3, dtype, shape=count)
    values = ti.Vector.field(3, dtype, shape=count)
    values_only = ti.Vector.field(3, dtype, shape=count)
    statuses = ti.Vector.field(2, ti.i32, shape=count)

    @ti.kernel
    def run():
        for i in range(count):
            result = ti.nw.spectral.sym_eig3(operands[i], method=method)
            roots, status = ti.nw.spectral.sym_eigvals3(operands[i], method=method)
            values[i], vectors[i] = result.evals, result.evecs
            values_only[i] = roots
            statuses[i] = ti.Vector([result.status, status])
            rebuilt[i] = ti.nw.spectral.eig3_reconstruct(result)

    for i, case in enumerate(cases):
        operands[i] = symmetric(case[precision]["input"])
    run()
    eig, vec, rec, only, status = [
        field.to_numpy().tolist() for field in (values, vectors, rebuilt, values_only, statuses)
    ]
    maxima, failures = {}, []
    with localcontext() as ctx:
        ctx.prec = 80
        projectors = [symmetric(map(rational, p)) for p in data["projectors"]]
        eps = Decimal(2) ** (-52 if dtype == ti.f64 else -23)
        for i, case in enumerate(cases):
            family = case["family"]
            row = maxima.setdefault(family, {})
            v, w = [list(map(Decimal.from_float, roots)) for roots in (eig[i], only[i])]
            basis, reconstruction = [
                [list(map(Decimal.from_float, r)) for r in matrix] for matrix in (vec[i], rec[i])
            ]
            if status[i] != [0, 0]:
                failures.append((family, i, "statuses", status[i]))
            if not all(x.is_finite() for r in [v, w, *basis, *reconstruction] for x in r):
                failures.append((family, i, "nonfinite output"))
                continue
            scores = measure(case, case[precision], projectors, eps, rtol, v, basis, reconstruction, w)
            for name, score in scores.items():
                if score is None:
                    continue
                row[name] = max(score, row.get(name, 0))
                limit = 0 if name.endswith("_unordered") else 1
                if name != "smallest_relative_error" and not name.endswith("_over_tight_bound") and score > limit:
                    failures.append((family, i, name, str(score)))

    prefix = "" if fixture == DATA else "ladders-"
    report = tmp_path / f"{prefix}{method}-{precision}.json"
    report.write_text(json.dumps(maxima, default=str, indent=2))
    assert not failures, (report, failures[:12])


def function_bound(name, roots, floor, eps, rtol=0):
    scale = max(map(abs, roots))
    # Replacing a near-isotropic matrix by its mean shifts each root by
    # at most 3*rtol*scale, as in the decomposition oracle.
    delta = max(32 * eps * scale, 3 * rtol * scale)
    a, b = roots[0], roots[-1]
    if name == "principal_values":
        return delta  # Weyl's bound on each ordered eigenvalue.
    if name == "eig3_apply":
        # Absolute value has divided differences of magnitude at most one.
        return 64 * eps * scale + 2 * delta
    if name == "sym_exp":
        # The largest slope and largest spectral value both equal exp(b).
        return b.exp() * (64 * eps + 2 * delta)
    if name == "sym_sqrt":
        # At zero use the square-root Holder bound. Away from zero the
        # difference of squares gives |sqrt(x)-sqrt(a)| <= |x-a|/sqrt(a).
        shift = delta.sqrt()
        if a > 0:
            shift = min(shift, delta / a.sqrt())
        return 64 * eps * b.sqrt() + 2 * shift
    if name in ("spd_log", "sym_invsqrt"):
        low, high = max(a, floor), max(b, floor)
        if name == "spd_log":
            # Relative root error eps*S/a_min becomes absolute log error.
            # Clamping limits the local slope to 1/max(a_min,floor).
            magnitude = max(abs(low.ln()), abs(high.ln()))
            slope = 1 / low
        else:
            # Inverse square root has slope bounded locally by 1/(2*x^1.5).
            magnitude = 1 / low.sqrt()
            slope = magnitude / (2 * low)
        return 64 * eps * magnitude + 2 * delta * slope
    # Each signed part is 1-Lipschitz. The trace shifts by at most 3*delta.
    # For each squared part the change is bounded by 2*|part|*shift+shift^2.
    part = max if name == "psi_pos" else min
    t = abs(part(sum(roots), 0))
    parts = [abs(part(x, 0)) for x in roots]
    energy = t*t + 3 * sum(x*x for x in parts)
    return 32 * eps * energy + 3 * delta * (2*t + 3*delta) + 3 * delta * sum(2*x + delta for x in parts)


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("method", ["closed_form", "jacobi", "hybrid", "closed_form_tight"])
@pytest.mark.parametrize("name", ["eig3_apply", "spd_log", "sym_exp", "sym_expm", "sym_sqrt", "sym_invsqrt",
                                  "principal_values", "psi_pos", "psi_neg"])
def test_matrix_function_oracle(dtype, method, name, tmp_path):
    precision = "f64" if dtype == ti.f64 else "f32"
    reference_name = "sym_exp" if name == "sym_expm" else name
    cases = [c for c in json.loads(DATA.with_name("functions.json").read_text())
             if precision in c and reference_name in c[precision]["reference"]]
    count = len(cases)
    operands = ti.Matrix.field(3, 3, dtype, shape=count)
    floors = ti.field(dtype, shape=count)
    matrices = ti.Matrix.field(3, 3, dtype, shape=count)
    values = ti.Vector.field(3, dtype, shape=count)
    energies = ti.field(dtype, shape=count)
    status = ti.field(ti.i32, shape=count)

    @ti.kernel
    def run():
        for i in range(count):
            if ti.static(name == "sym_expm"):
                matrices[i] = ti.nw.spectral.sym_expm(operands[i], method=method)
            elif ti.static(name == "principal_values"):
                values[i] = ti.nw.spectral.principal_values(operands[i], method=method)
            else:
                r = ti.nw.spectral.sym_eig3(operands[i], method=method)
                status[i] = r.status
                if ti.static(name == "eig3_apply"):
                    matrices[i] = ti.nw.spectral.eig3_apply(r, abs(r.evals[0]), abs(r.evals[1]), abs(r.evals[2]))
                elif ti.static(name == "spd_log"):
                    matrices[i] = ti.nw.spectral.spd_log(r, floors[i])
                elif ti.static(name == "sym_exp"):
                    matrices[i] = ti.nw.spectral.sym_exp(r)
                elif ti.static(name == "sym_sqrt"):
                    matrices[i] = ti.nw.spectral.sym_sqrt(r)
                elif ti.static(name == "sym_invsqrt"):
                    matrices[i] = ti.nw.spectral.sym_invsqrt(r, floors[i])
                else:
                    pos, neg = ti.nw.spectral.spectral_energies(r, ti.cast(2, dtype), ti.cast(3, dtype))
                    if ti.static(name == "psi_pos"):
                        energies[i] = pos
                    else:
                        energies[i] = neg

    for i, c in enumerate(cases):
        operands[i] = symmetric(c[precision]["input"])
        floors[i] = c["floor"]
    run()
    if name == "principal_values":
        outputs = values.to_numpy().tolist()
    elif name.startswith("psi_"):
        outputs = energies.to_numpy().tolist()
    else:
        outputs = matrices.to_numpy().tolist()
    statuses = status.to_numpy().tolist()
    failures, scores = [], {}
    with localcontext() as ctx:
        ctx.prec = 80
        eps = Decimal(2) ** (-52 if dtype == ti.f64 else -23)
        rtol = Decimal(0)
        if method == "closed_form":
            rtol = Decimal.from_float(ti.nw.spectral.CLOSED_FORM_ISOTROPY_RTOL[precision])
        for i, c in enumerate(cases):
            sample = c[precision]
            expected = list(map(Decimal, sample["reference"][reference_name]))
            if name == "principal_values":
                actual = outputs[i]
                if actual != sorted(actual):
                    failures.append((c["family"], "unordered", actual))
            elif name.startswith("psi_"):
                actual = [outputs[i]]
            else:
                target = symmetric(expected)
                expected = [x for row in target for x in row]
                actual = [x for row in outputs[i] for x in row]
            roots = list(map(Decimal, sample["roots"]))
            floor = Decimal(c["floor"])
            tight_bound = function_bound(reference_name, roots, floor, eps)
            bound = function_bound(reference_name, roots, floor, eps, rtol) if rtol else tight_bound
            errors = [abs(Decimal.from_float(float(x)) - y) for x, y in zip(actual, expected)]
            error = max(errors) if all(x.is_finite() for x in errors) else Decimal("Infinity")
            score = ratio(error, bound)
            scores[c["family"]] = {"over_model_bound": str(score), "over_tight_bound": str(ratio(error, tight_bound))}
            if statuses[i] or score > 1:
                failures.append((c["family"], statuses[i], str(score)))
    report = tmp_path / f"{name}-{method}-{precision}.json"
    report.write_text(json.dumps(scores, indent=2))
    assert not failures, (report, failures)


def derivative_bound(name, roots, floor, eps, near, shift):
    if name == "positive":
        # On a single open half-line the tangent is constant. For mixed
        # signs, the resolved sign gap controls subspace and slope errors.
        gap = min((b-a for a in roots for b in roots if a < 0 < b), default=math.inf)
        return 128 * eps + 4 * shift / gap
    # The regularised log and sqrt use raised roots in both the gap and secant.
    if name in ("dlog", "dsqrt"):
        roots = [max(x, floor) for x in roots]
    a, b = min(roots), max(roots)
    if name in ("dexp", "generic_exp"):
        f = math.exp
        slope = curvature = third = f(b)
    elif name == "dlog":
        f = math.log
        low = max(a, floor)
        slope, curvature, third = 1/low, 1/low**2, 2/low**3
    else:
        f = math.sqrt
        low = max(a, floor)
        slope, curvature, third = 0.5/low**0.5, 0.25/low**1.5, 0.375/low**2.5
    # Nine projector products and two basis changes on a unit direction.
    # The derivative itself changes with the eigensolver's backward error.
    rounding = 128 * eps * slope + 4 * shift * curvature
    loss = 0
    for i, x in enumerate(roots):
        for y in roots[i+1:]:
            gap = y - x
            if gap == 0:
                continue
            near_scale = max(abs(x), abs(y), 1 if name == "dexp" else 0)
            if gap <= near * near_scale:
                # The secant is the interval mean of f'; midpoint quadrature
                # has absolute error bounded by gap^2 * sup|f'''| / 24.
                # The generic helper averages endpoint derivatives. Relative to
                # the secant the trapezoid bound is /12, so /8 is conservative.
                pair = gap**2 * third / (8 if name == "generic_exp" else 24)
            else:
                pair = 2 * eps * max(abs(f(x)), abs(f(y))) / gap
            loss = max(loss, pair)
    return rounding + loss


def unit_directions():
    basis = [np.diag(row) for row in np.eye(3)]
    for sign in (1, -1):
        for i, j in ((0, 1), (0, 2), (1, 2)):
            h = np.zeros((3, 3))
            h[i, j], h[j, i] = 1/math.sqrt(2), sign/math.sqrt(2)
            basis.append(h)
    return np.asarray(basis)


def resolved_from_zero(roots, shift):
    # Twice the method's root-error budget leaves one additional budget
    # of separation from zero before a sign is considered resolved.
    return np.abs(roots) > 2 * shift


def positive_cluster_scores(sample, roots, resolved, full, actions, basis, eps, shift, equal):
    # All coefficients belong to [0,1] in any orthonormal eigenbasis. Check
    # both operators, recovering the apply matrix from nine unit directions.
    operators = {"full": full, "apply": actions.reshape(9, 9).T @ basis.reshape(9, 9)}
    _, frame = np.linalg.eigh(symmetric(sample["input"]))
    columns, weights = [], []
    gaps = []
    for i in np.flatnonzero(resolved):
        x = roots[i]
        for j, y in enumerate(roots):
            gap = abs(x-y)
            if not resolved[j]:
                gaps.append(gap)
                continue
            columns.append(np.outer(frame[:, i], frame[:, j]).ravel())
            if gap <= equal * max(abs(x), abs(y)):
                weights.append(float(x+y > 0))
            else:
                weights.append((max(x, 0) - max(y, 0)) / (x-y))
            if x*y < 0:
                gaps.append(gap)
    scores = {}
    for name, operator in operators.items():
        if not np.isfinite(operator).all():
            scores[name] = math.inf
            continue
        coeff = np.linalg.eigvalsh((operator + operator.T) / 2)
        scores[name + "_interval"] = max(0, -coeff[0], coeff[-1]-1,
                                         np.linalg.norm(operator-operator.T)) / (128 * eps)
        if columns:
            # Subspace rotation is bounded by backward error / external gap.
            bound = 128 * eps + 4 * shift / min(gaps, default=math.inf)
            vectors = np.asarray(columns).T
            scores[name + "_resolved"] = np.max(np.abs(operator @ vectors - vectors * weights)) / bound
    return scores


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("method", ["closed_form", "jacobi", "hybrid", "closed_form_tight"])
@pytest.mark.parametrize("name", ["dlog", "dexp", "generic_exp", "dsqrt", "positive"])
def test_derivative_oracle(dtype, method, name, tmp_path):
    precision = "f64" if dtype == ti.f64 else "f32"
    eps = 2**(-52 if dtype == ti.f64 else -23)
    near = ti.nw.spectral.DIVIDED_DIFFERENCE_NEAR_RTOL[precision]
    guard = ti.nw.spectral.CLOSED_FORM_ISOTROPY_RTOL[precision] if method == "closed_form" else 0
    equal = ti.nw.spectral.POSITIVE_PART_EQUAL_RTOL[precision]
    reference_name = "dexp" if name == "generic_exp" else name
    with gzip.open(DATA.with_name("derivatives.json.gz"), "rt") as stream:
        cases = [c for c in json.load(stream) if reference_name in c[precision]["reference"]]
    count = len(cases)
    basis = unit_directions()
    directions = ti.Matrix.field(3, 3, dtype, shape=9)
    operands = ti.Matrix.field(3, 3, dtype, shape=count)
    floors = ti.field(dtype, shape=count)
    full = ti.Matrix.field(9, 9, dtype, shape=count)
    action = ti.Matrix.field(3, 3, dtype, shape=(count, 9))
    values = ti.Matrix.field(3, 3, dtype, shape=count)
    status = ti.field(ti.i32, shape=count)

    @ti.kernel
    def run():
        for i in range(count):
            r = ti.nw.spectral.sym_eig3(operands[i], method=method)
            status[i] = r.status
            g = ti.Matrix.zero(dtype, 3, 3)
            if ti.static(name == "generic_exp"):
                f = ti.exp(r.evals)
                g = ti.nw.spectral.eig3_divided_differences(r, f[0], f[1], f[2], f[0], f[1], f[2])
                full[i] = ti.nw.spectral.eig3_derivative_full(r, g)
            elif ti.static(name == "dlog"):
                full[i] = ti.nw.spectral.dlog_full(r, floors[i])
            elif ti.static(name == "dsqrt"):
                full[i] = ti.nw.spectral.dsqrt_full(r, floors[i])
            elif ti.static(name == "dexp"):
                full[i] = ti.nw.spectral.dexp_full(r)
            else:
                values[i] = ti.nw.spectral.positive_part(r)
                full[i] = ti.nw.spectral.positive_part_tangent_full(r)
            for k in range(9):
                if ti.static(name == "generic_exp"):
                    action[i, k] = ti.nw.spectral.eig3_derivative_apply(r, g, directions[k])
                elif ti.static(name == "dlog"):
                    action[i, k] = ti.nw.spectral.dlog_apply(r, directions[k], floors[i])
                elif ti.static(name == "dsqrt"):
                    action[i, k] = ti.nw.spectral.dsqrt_apply(r, directions[k], floors[i])
                elif ti.static(name == "dexp"):
                    action[i, k] = ti.nw.spectral.dexp_apply(r, directions[k])
                else:
                    action[i, k] = ti.nw.spectral.positive_part_tangent_apply(r, directions[k])

    for k, h in enumerate(basis):
        directions[k] = h.tolist()
    for i, case in enumerate(cases):
        operands[i] = symmetric(case[precision]["input"])
        floors[i] = case["floor"]
    run()
    actual, applied, value, statuses = [f.to_numpy().astype(float) for f in (full, action, values, status)]
    scores = {}
    failures = []
    for i, case in enumerate(cases):
        sample = case[precision]
        ref = sample["reference"][reference_name]
        roots = list(map(float, sample["roots"]))
        scale = max(map(abs, roots))
        shift = 32 * eps * scale
        # The closed form may replace a nearly isotropic input by its mean.
        radius = np.linalg.norm(np.array(roots) - np.mean(roots))
        if radius <= math.sqrt(6) * guard * max(map(abs, sample["input"])):
            shift += radius
        row = scores[case["family"]] = {}
        if "value" in ref:
            error = np.max(np.abs(value[i].ravel() - np.array(ref["value"], dtype=float)))
            row["value"] = ratio(error, 64*eps*scale + 2*shift)
        resolved = resolved_from_zero(roots, shift)
        if name == "positive" and not np.all(resolved):
            row.update(positive_cluster_scores(sample, roots, resolved, actual[i], applied[i],
                                               basis, eps, shift, equal))
        else:
            bound = derivative_bound(name, roots, case["floor"], eps, near, shift)
            expected = np.array(ref["action"], dtype=float)
            errors = {"full": np.max(np.abs(actual[i].ravel() - np.array(ref["full"], dtype=float))),
                      "apply": np.max(np.abs(applied[i].reshape(9, 9) - expected)),
                      "contraction": np.max(np.abs(basis.reshape(9, 9) @ actual[i].T - expected))}
            row.update({key: float(err / bound) for key, err in errors.items()})
        if statuses[i] or any(not math.isfinite(v) or v > 1 for v in row.values()):
            failures.append(case["family"])
    report = tmp_path / f"{name}-{method}-{precision}.json"
    report.write_text(json.dumps(scores, default=str, indent=2))
    assert not failures, (report, failures)


def test_positive_rounding_contract():
    roots = [1e-9, 1e-4, 1.]
    sample = {"input": [roots[0], 0, 0, roots[1], 0, roots[2]]}
    eps = 2**-23
    shift = 32 * eps
    resolved = resolved_from_zero(roots, shift)
    assert resolved.tolist() == [False, True, True]
    assert np.all(resolved_from_zero(roots, 32 * 2**-52))
    basis = unit_directions()
    full = np.eye(9)

    def scores():
        actions = basis.reshape(9, 9) @ full.T
        return positive_cluster_scores(sample, roots, resolved, full, actions, basis, eps, shift,
                                       ti.nw.spectral.POSITIVE_PART_EQUAL_RTOL["f32"])

    full[0, 0] = 0
    assert max(scores().values()) <= 1
    full[0, 0] = -0.25
    assert scores()["apply_interval"] > 1
    full[0, 0], full[4, 4] = 1, 0
    assert scores()["full_resolved"] > 1


def normalized_gap(roots, eps):
    scale = max(map(abs, roots))
    if not scale:
        return Decimal(0)
    gap = min(b-a for a, b in zip(roots, roots[1:])) / scale
    return gap if gap > 64*eps else Decimal(0)


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("method", ["scaled-jacobi", "hybrid", "closed_form_tight"])
def test_scaled_jacobi_and_gap(dtype, method, tmp_path):
    precision = "f64" if dtype == ti.f64 else "f32"
    eps = Decimal.from_float(2.0 ** (-52 if dtype == ti.f64 else -23))
    cases = [c for c in json.loads(DATA.read_text())["cases"] if precision in c]
    for n in (63, 64, 65):
        # Exact dyadics on either side of, and at, the inclusive cutoff.
        delta = Decimal.from_float(n*float(eps))
        cases.append(dict(family=f"cutoff_{n}", **{precision: dict(
            input=[0., 0., 0., float(delta), 0., 1.], roots=["0", str(delta), "1"])}))
    count = len(cases)
    a = ti.Matrix.field(3, 3, dtype, shape=count)
    v = ti.Vector.field(3, dtype, shape=count)
    gap = ti.field(dtype, shape=count)
    status = ti.field(ti.i32, shape=count)

    @ti.kernel
    def run():
        for i in range(count):
            if ti.static(method != "scaled-jacobi"):
                v[i], status[i] = ti.nw.spectral.sym_eigvals3(a[i], method=method)
            else:
                v[i], status[i] = ti.nw.spectral.sym_eigvals3_scaled_jacobi(a[i])
            gap[i] = ti.nw.spectral.eig3_min_normalized_gap(v[i])

    for i, c in enumerate(cases):
        a[i] = symmetric(c[precision]["input"])
    run()
    table, families, failures = [], {}, []
    with localcontext() as ctx:
        ctx.prec = 80
        for i, (c, values, g, code) in enumerate(zip(cases, v.to_numpy().tolist(), gap.to_numpy().tolist(),
                                                    status.to_numpy().tolist())):
            family = c["family"]
            if code or not all(map(math.isfinite, [*values, g])) or values != sorted(values):
                failures.append((family, i, "status/order/finiteness", code))
                continue
            roots = list(map(Decimal.from_float, values))
            ref = list(map(Decimal, c[precision]["roots"]))
            scale = max(map(abs, ref))
            exact, own = (normalized_gap(x, eps) for x in (ref, roots))
            g = Decimal.from_float(g)
            # Two root shifts enter the numerator, one enters the scale.
            # Crossing the cutoff can additionally discard a gap of 64 eps.
            bound = 96*eps + (64*eps if bool(exact) != bool(own) else 0)
            scores = dict(roots=ratio(max(abs(a-b) for a, b in zip(roots, ref)), 32*eps*scale),
                          gap_exact=abs(g-exact)/bound, gap_own=ratio(abs(g-own), 2*eps*own))
            row = families.setdefault(family, {})
            for name, value in scores.items():
                row[name] = max(value, row.get(name, 0))
                if value > 1:
                    failures.append((family, i, name, str(value)))
            if family.startswith("near_pair_"):
                def gaps(seq):
                    return [b-a for a, b in zip(seq, seq[1:])]
                table.append(dict(family=family, index=i, returned=gaps(roots), exact=gaps(ref)))
    report = tmp_path / f"{method}-{precision}.json"
    report.write_text(json.dumps(dict(over_bound=families, gaps=table), default=str, indent=2))
    assert not failures, (report, failures[:12])


def decomposition_cases(dtype, group):
    precision = "f64" if dtype == ti.f64 else "f32"
    return json.loads(DATA.with_name("decompositions.json").read_text())[precision][group]


def matrix(entries):
    return np.asarray(entries, dtype=float).reshape(3, 3)


def finish_report(tmp_path, name, dtype, scores):
    report = tmp_path / f"{name}-{dtype}.json"
    report.write_text(json.dumps({family: {key: value if math.isfinite(value) else str(value)
                                         for key, value in row.items()} for family, row in scores.items()}, indent=2))
    failures = [(f, k, v) for f, row in scores.items() for k, v in row.items()
                if not math.isfinite(v) or v > 1]
    assert not failures, (report, failures[:12])


def maxabs(a):
    return np.max(np.abs(a))


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize(("name", "method"), [("skew", "jacobi"), ("projector", "jacobi"), ("projector", "hybrid"),
                                              ("projector", "closed_form_tight")])
def test_rotation_and_projector(dtype, name, method, tmp_path):
    cases = decomposition_cases(dtype, name)
    count = len(cases)
    a = ti.Matrix.field(3, 3, dtype, shape=count)
    out = ti.Matrix.field(3, 3, dtype, shape=count)
    tol = ti.field(dtype, shape=count)

    @ti.kernel
    def run():
        for i in range(count):
            if ti.static(name == "skew"):
                out[i] = ti.nw.spectral.skew_exp(a[i])
            else:
                out[i] = ti.nw.spectral.dominant_projector(ti.nw.spectral.sym_eig3(a[i], method=method), tol[i])

    for i, c in enumerate(cases):
        m = matrix(c["input"])
        if name == "skew":
            m[np.tril_indices(3)] = 7  # Only the strict upper triangle defines W.
        a[i] = m
        tol[i] = c.get("rtol", 0)
    run()
    scores = {}
    eps = 2**(-52 if dtype == ti.f64 else -23)
    for c, result in zip(cases, out.to_numpy().astype(float)):
        if name == "skew":
            w = matrix(c["input"])
            t = np.linalg.norm(w)/math.sqrt(2)
            target = matrix(c["rotation"])
            # Scale each entry by the terms contributing to Rodrigues.
            # Some off-diagonal entries begin at quadratic order. Large
            # angles add phase error proportional to the angle.
            axis = w/t if t else w
            linear = min(t, 1) + (t if t > 1 else 0)
            quadratic = min(t*t, 2) + (t if t > 1 else 0)
            bounds = 16*eps*(np.eye(3) + linear*np.abs(axis) + quadratic*np.abs(axis@axis))
            err = np.abs(result-target)
            entry_score = max(float(ratio(e, b)) for e, b in zip(err.flat, bounds.flat))
            row = dict(entries=entry_score,
                       orthogonal=maxabs(result.T @ result - np.eye(3))/(32*eps),
                       determinant=abs(np.linalg.det(result)-1)/(32*eps))
        else:
            roots = list(map(float, c["roots"]))
            rank = c["rank"]
            # Davis-Kahan for the selected cluster with an external gap;
            # summing the whole frame leaves only orthogonality error.
            bound = 32*eps
            if rank < 3:
                bound += 32*eps*max(map(abs, roots))/(roots[-rank]-roots[-rank-1])
            row = dict(projector=maxabs(result-matrix(c["projector"]))/bound)
        scores[c["family"]] = row
    finish_report(tmp_path, name if method == "jacobi" else f"{name}-{method}", dtype, scores)


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("method", ["newton", "qdwh"])
def test_polar_and_svd(dtype, method, tmp_path):
    cases = decomposition_cases(dtype, "polar")
    if method == "qdwh":
        cases += decomposition_cases(dtype, "qdwh")
    count = len(cases)
    f, r, stretch, left, right = [ti.Matrix.field(3, 3, dtype, shape=count) for _ in range(5)]
    values = ti.Vector.field(3, dtype, shape=count)
    status = ti.Vector.field(2, ti.i32, shape=count)

    @ti.kernel
    def run():
        for i in range(count):
            rot, u, p = ti.nw.spectral.polar3(f[i], method=method)
            l, s, v, code = ti.nw.spectral.svd3(f[i], method=method)
            r[i], stretch[i], left[i], values[i], right[i] = rot, u, l, s, v
            status[i] = ti.Vector([p, code])

    for i, c in enumerate(cases):
        f[i] = matrix(c["input"])
    run()
    scores = {}
    eps = 2**(-52 if dtype == ti.f64 else -23)
    identity = np.eye(3)
    for c, rot, u, l, s, v, code in zip(cases, *(field.to_numpy().astype(float)
                                        for field in (r, stretch, left, values, right, status))):
        ref = np.asarray(c["singular"], dtype=float)
        a = matrix(c["input"])
        scale = np.linalg.norm(a)
        rel = 8 * eps
        norm_bound = rel * scale
        # The stretch eigensolve contributes 64 eps to reconstruction and
        # 32 eps to basis orthogonality. Forming R V adds nine dot errors.
        unit_roundoff = eps / 2
        product = 3 * (3 * unit_roundoff / (1 - 3 * unit_roundoff))
        reconstruction_bound = (rel + 64 * eps + product) * scale
        left_gram_bound = 2 * rel + 32 * eps + 2 * product
        if not all(np.isfinite(x).all() for x in (rot, u, l, s, v)):
            scores[c["family"]] = dict(nonfinite_output=2)
            continue
        polar_status = c["status"] if method == "newton" else 0
        row = dict(status=2 * int(list(code) != [polar_status, 0]),
                   ordered=2 * int(not (s[0] >= s[1] >= s[2] >= 0)),
                   singular=ratio(maxabs(s-ref), norm_bound),
                   reconstruction=ratio(np.linalg.norm((l*s) @ v.T - a), reconstruction_bound),
                   left=np.linalg.norm(l.T @ l - identity) / left_gram_bound,
                   right=np.linalg.norm(v.T @ v - identity) / (32 * eps))
        if polar_status:
            row.update(fallback_rotation=ratio(maxabs(rot), 0),
                       fallback_stretch=ratio(maxabs(u), 0))
        else:
            row.update(stretch=ratio(np.linalg.norm(u - matrix(c["stretch"])), norm_bound),
                       symmetry=ratio(np.linalg.norm(u-u.T), norm_bound),
                       psd=ratio(max(0., -np.linalg.eigvalsh((u+u.T)/2)[0]), norm_bound),
                       polar_reconstruction=ratio(np.linalg.norm(rot @ u - a), norm_bound),
                       orthogonal=np.linalg.norm(rot.T @ rot - identity) / (2 * rel))
            if ref[2] > 0:
                target = matrix(c["rotation"])
                rotation_bound = norm_bound * 2 / (ref[1] + ref[2])
                row.update(rotation=np.linalg.norm(rot-target) / rotation_bound,
                           orientation=abs(np.linalg.det(rot)-np.sign(np.linalg.det(target))) / (3 * rel))
        scores[c["family"]] = {key: float(value) for key, value in row.items()}
    finish_report(tmp_path, f"polar-svd-{method}", dtype, scores)


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_rotation_jvp(dtype, tmp_path):
    cases = [c for c in decomposition_cases(dtype, "polar") if "actions" in c]
    count = len(cases)
    r, u = [ti.Matrix.field(3, 3, dtype, shape=count) for _ in range(2)]
    action = ti.Matrix.field(3, 3, dtype, shape=(count, 9))

    @ti.kernel
    def run():
        for i, k in action:
            h = ti.Matrix.zero(dtype, 3, 3)
            h[k//3, k%3] = ti.cast(1, dtype)
            action[i, k] = ti.nw.spectral.polar3_rotation_jvp(r[i], u[i], h)

    for i, c in enumerate(cases):
        r[i], u[i] = matrix(c["r_input"]), matrix(c["u_input"])
    run()
    eps = 2**(-52 if dtype == ti.f64 else -23)
    scores = {}
    for c, dr in zip(cases, action.to_numpy().astype(float)):
        ref = np.array(c["actions"], dtype=float).reshape(9, 3, 3)
        rot = matrix(c["r_input"])
        # On skew matrices the Sylvester eigenvalues are the pairwise sums.
        s = np.linalg.eigvalsh(matrix(c["u_input"]))
        lo, hi = sum(s[:2]), sum(s[1:])
        bound = 32*eps*(hi/lo)/lo
        tangent = rot.T@dr
        scores[c["family"]] = dict(action=maxabs(dr-ref)/bound,
                                   tangent=maxabs(tangent+tangent.transpose(0, 2, 1))/(2*bound))
    finish_report(tmp_path, "rotation-jvp", dtype, scores)


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("method", ["newton", "qdwh"])
def test_nonfinite_spectral_inputs(dtype, method):
    a = ti.Matrix.field(3, 3, dtype, shape=())
    roots = ti.Vector.field(3, dtype, shape=())
    rot, u, exp, hybrid_exp, left, right = [ti.Matrix.field(3, 3, dtype, shape=()) for _ in range(6)]
    values = ti.Vector.field(3, dtype, shape=())
    status = ti.Vector.field(3, ti.i32, shape=())

    @ti.kernel
    def run():
        v, eig_status = ti.nw.spectral.sym_eigvals3_scaled_jacobi(a[None])
        r, stretch, polar_status = ti.nw.spectral.polar3(a[None], method=method)
        l, singular, frame, svd_status = ti.nw.spectral.svd3(a[None], method=method)
        left[None], values[None], right[None] = l, singular, frame
        roots[None], rot[None], u[None] = v, r, stretch
        exp[None] = ti.nw.spectral.sym_expm(a[None])
        hybrid_exp[None] = ti.nw.spectral.sym_expm(a[None], method="hybrid")
        status[None] = ti.Vector([eig_status, polar_status, svd_status])

    for value in (math.inf, -math.inf, math.nan):
        a[None] = np.diag([1., value, 2.])
        run()
        assert status.to_numpy().tolist() == [2, 2, 2]
        for field in (roots, rot, u, exp, hybrid_exp, left, values, right):
            assert np.all(field.to_numpy() == 0)
