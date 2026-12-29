# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Rounding error of direct spectral and bounded-update kernels next to the ti.nw operations.

Run with ``-s`` to see the table: one line per kernel, with the largest error
in units of eps times a scale. The direct kernels are formulas an application
writes by hand; their errors are printed and must only be finite. The
operations are held to their documented bounds.
"""

from fractions import Fraction
import importlib.util
import pathlib

import numpy as np
import pytest

import taichi as ti
from taichi.nw import grid as gd
from tests import test_utils
from tests.python import nw_spectral_reference as ref

BENCH = pathlib.Path(__file__).resolve().parents[2] / "misc/nw_tools/spectral-mode-bench/bench.py"
SETTINGS = [(dtype, fast) for dtype in ("f32", "f64") for fast in (False, True)]
GRIDS = [
    ((6, 5, 4), (0.5, 0.3, 0.7)),
    ((8, 1, 7), (0.5, 0.3, 0.7)),
    ((512, 512, 512), (0.013, 0.013, 0.013)),
    ((1024, 384, 81), (0.01, 0.03, 0.007)),
    ((2048, 2048, 2048), (1.0, 1.0, 1.0)),
    ((4095, 2187, 1001), (0.003, 0.02, 0.5)),
]
BOUND = {"gradient_mode": 2, "gradient_adjoint_mode": 5, "project_gradient_mode": 6, "project_sym_gradient_mode": 32}


@pytest.fixture(scope="module")
def bench():
    if not BENCH.exists():
        pytest.skip("benchmark source not found next to the tests")
    spec = importlib.util.spec_from_file_location("nw_spectral_bench", BENCH)
    module = importlib.util.module_from_spec(spec)
    # The script imports its neighbours by name.
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(BENCH.parent))
        spec.loader.exec_module(module)
    return module


def _start(dtype, fast):
    """Restart on the arch of the test: the direct kernels need the default float type of their operands."""
    # The attribute refers to the config that ti.init frees, so it is not kept across the call.
    arch = ti.cuda if ti.lang.impl.current_cfg().arch == ti.cuda else ti.cpu
    ti.init(arch=arch, enable_fallback=False, default_fp=getattr(ti, dtype), fast_math=fast, device_memory_GB=0.3)
    fp = {"f32": np.float32, "f64": np.float64}[dtype]
    return getattr(ti, dtype), fp, float(np.finfo(fp).eps), f"{ti.lang.impl.current_cfg().arch} {dtype} fast_math={fast}"


def _report(label, name, **values):
    text = "  ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in values.items())
    print(f"\n{label:34s} {name:34s} {text}", end="")


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("scheme,nyquist", ref.CONVENTIONS)
@pytest.mark.parametrize("dtype,fast", SETTINGS)
def test_symbols(bench, dtype, fast, scheme, nyquist):
    dt, _, eps, label = _start(dtype, fast)
    worst, residue = {"direct": 0.0, "op": 0.0}, {"direct": 0, "op": 0}
    for shape, h in GRIDS:
        k = ref.bins(shape, 60, np.random.default_rng(4))
        exact = [ref.symbol(b, shape, h, scheme, nyquist) for b in k]
        index = ti.Vector.field(3, ti.i32, shape=len(k))
        index.from_numpy(k)
        re, im = (ti.Vector.field(3, dt, shape=len(k)) for _ in range(2))
        direct = bench.direct_symbol(dt, shape, h, scheme, nyquist)

        @ti.kernel
        def run_direct():
            for i in index:
                re[i], im[i] = direct(index[i])

        @ti.kernel
        def run_op():
            for i in index:
                re[i], im[i] = gd.derivative_symbol(index[i], shape, h, scheme=scheme, nyquist=nyquist, dtype=dt)

        for form, run in (("direct", run_direct), ("op", run_op)):
            run()
            a, b = re.to_numpy(), im.to_numpy()
            assert np.isfinite(a).all() and np.isfinite(b).all()
            for i, d in enumerate(exact):
                size = ref.norm(d)
                if size == 0:
                    residue[form] += bool(a[i].any() or b[i].any())
                else:
                    worst[form] = max(worst[form], ref.error(a[i], b[i], d, size, eps))
    _report(label, f"symbol {scheme} {nyquist}", direct=worst["direct"], op=worst["op"],
            direct_null_modes_not_zero=residue["direct"])
    assert worst["op"] <= ref.SYMBOL_BOUND[scheme]
    assert residue["op"] == 0


def _pairs_total(values):
    values = list(values)
    return sum(a for a, _ in values), sum(b for _, b in values)


def _scaled(factor, value):
    return factor * value[0], factor * value[1]


def _exact_action(name, x, d, r):
    """The formula in exact arithmetic with the scale of the error bound."""
    n = range(3)
    X, D = ref.pairs(x.real, x.imag), ref.pairs(d.real, d.imag)

    def contract(M):
        return [_pairs_total(ref.product(M[3 * i + l], ref.conj(D[l])) for l in n) for i in range(len(M) // 3)]

    if name == "gradient_mode":
        return [ref.product(X[0], b) for b in D], ref.norm(X) * ref.norm(D)
    if name == "gradient_adjoint_mode":
        return contract(X), ref.norm(X) * ref.norm(D)
    if name == "project_gradient_mode":
        return [ref.product(_scaled(r, v), b) for v in contract(X) for b in D], ref.norm(X)
    half = Fraction(1, 2)
    v = contract([_scaled(half, _pairs_total((X[3 * i + j], X[3 * j + i]))) for i in n for j in n])
    q = _scaled(-r * r, contract(v)[0])
    u = [_pairs_total((_scaled(2 * r, v[i]), ref.product(D[i], q))) for i in n]
    return [_scaled(half, _pairs_total((ref.product(u[i], D[j]), ref.product(u[j], D[i])))) for i in n for j in n], ref.norm(X)


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("name", sorted(BOUND))
@pytest.mark.parametrize("dtype,fast", SETTINGS)
def test_mode_actions(bench, dtype, fast, name):
    dt, fp, eps, label = _start(dtype, fast)
    rng, n = np.random.default_rng(4), 200
    projector = name.startswith("project")
    shape = {"gradient_mode": (), "gradient_adjoint_mode": (3,)}.get(name, (3, 3))
    out_shape = {"gradient_mode": (3,), "gradient_adjoint_mode": ()}.get(name, (3, 3))

    def field(s):
        if len(s) == 2:
            return ti.Matrix.field(*s, dt, shape=n)
        return ti.Vector.field(s[0], dt, shape=n) if s else ti.field(dt, shape=n)

    parts = [rng.normal(size=(n,) + s).astype(fp) for s in (shape, shape, (3,), (3,))]
    square = np.sum(parts[2] ** 2 + parts[3] ** 2, axis=1)
    r = (fp(1) / square).astype(fp)
    x_re, x_im, d_re, d_im, r_field = (field(s) for s in (shape, shape, (3,), (3,), ()))
    for f, v in zip((x_re, x_im, d_re, d_im, r_field), (*parts, r)):
        f.from_numpy(v)
    re, im = field(out_shape), field(out_shape)
    direct, op = getattr(bench.mode_references(dt), name), getattr(gd, name)

    def kernel(action):
        @ti.kernel
        def run():
            for i in re:
                if ti.static(projector):
                    re[i], im[i] = action(x_re[i], x_im[i], d_re[i], d_im[i], r_field[i])
                else:
                    re[i], im[i] = action(x_re[i], x_im[i], d_re[i], d_im[i])

        return run

    exact = [_exact_action(name, parts[0][i] + 1j * parts[1][i].astype(float),
                           parts[2][i] + 1j * parts[3][i].astype(float), Fraction(float(r[i]))) for i in range(n)]
    worst = {}
    for form, action in (("direct", direct), ("op", op)):
        kernel(action)()
        a, b = re.to_numpy(), im.to_numpy()
        worst[form] = max(ref.error(a[i], b[i], *exact[i], eps) for i in range(n))
    _report(label, name, **worst)
    assert worst["op"] <= BOUND[name] * (1 + 8 * eps)


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype,fast", SETTINGS)
def test_stored_inverse(dtype, fast):
    """The isotropic Green action with ``K^-1`` formed in f64 on the host and stored; error over ``eps |B| / mu``."""
    dt, fp, eps, label = _start(dtype, fast)
    rng, n, worst = np.random.default_rng(4), 200, {}
    vec, mat = ti.types.vector(3, dt), ti.types.matrix(3, 3, dt)
    fields = [f.field(shape=n) for f in (mat, mat, vec, vec, mat, mat, mat, mat)]
    B_re, B_im, d_re, d_im, N_re, N_im, T_re, T_im = fields

    @ti.kernel
    def run():
        for i in B_re:
            v_re = B_re[i] @ d_re[i] + B_im[i] @ d_im[i]
            v_im = B_im[i] @ d_re[i] - B_re[i] @ d_im[i]
            u_re = N_re[i] @ v_re - N_im[i] @ v_im
            u_im = N_re[i] @ v_im + N_im[i] @ v_re
            T_re[i] = u_re.outer_product(d_re[i]) - u_im.outer_product(d_im[i])
            T_im[i] = u_re.outer_product(d_im[i]) + u_im.outer_product(d_re[i])

    for nu in (-0.5, 0.0, 0.3, 0.499):
        mu, lam = 1.3, 2 * 1.3 * nu / (1 - 2 * nu)
        B = [rng.normal(size=(n, 3, 3)).astype(fp) for _ in range(2)]
        d = [rng.normal(size=(n, 3)).astype(fp) for _ in range(2)]
        z = d[0].astype(float) + 1j * d[1]
        outer = z.conj()[:, :, None] * z[:, None, :]
        square = np.sum(np.abs(z) ** 2, axis=1)
        K = lam * outer + mu * outer.transpose(0, 2, 1) + mu * square[:, None, None] * np.eye(3)
        N = np.linalg.inv(K)
        for f, v in zip(fields, (*B, *d, N.real.astype(fp), N.imag.astype(fp))):
            f.from_numpy(np.ascontiguousarray(v))
        run()
        got = [T_re.to_numpy(), T_im.to_numpy()]
        for i in range(n):
            D, BB = ref.pairs(d[0][i], d[1][i]), ref.pairs(B[0][i], B[1][i])
            v = [_pairs_total(ref.product(BB[3 * a + l], ref.conj(D[l])) for l in range(3)) for a in range(3)]
            u = _solve(D, Fraction(lam), Fraction(mu), v)
            exact = [ref.product(a, b) for a in u for b in D]
            error = ref.error(got[0][i], got[1][i], exact, ref.norm(BB) / Fraction(mu), eps)
            worst[nu] = max(worst.get(nu, 0.0), error)
    _report(label, "Green action, stored inverse", **{f"nu={k}": v for k, v in worst.items()})
    assert all(np.isfinite(v) for v in worst.values())


def _solve(D, lam, mu, v):
    """Exact solution of ``(mu |d|^2 I + lam conj(d) d^T + mu d d^H) u = v`` by elimination."""
    square = sum(a * a + b * b for a, b in D)
    rows = []
    for a in range(3):
        row = []
        for b in range(3):
            first = _scaled(lam, ref.product(ref.conj(D[a]), D[b]))
            second = _scaled(mu, ref.product(D[a], ref.conj(D[b])))
            row.append(_pairs_total((first, second, (mu * square * (a == b), Fraction(0)))))
        rows.append(row + [v[a]])

    def divide(x, y):
        size = y[0] ** 2 + y[1] ** 2
        return _scaled(1 / size, ref.product(x, ref.conj(y)))

    for c in range(3):
        rows[c] = [divide(x, rows[c][c]) for x in rows[c]]
        for a in range(3):
            if a != c:
                factor = _scaled(-1, rows[a][c])
                rows[a] = [_pairs_total((x, ref.product(factor, y))) for x, y in zip(rows[a], rows[c])]
    return [row[3] for row in rows]


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype,fast", SETTINGS)
def test_field_kernels(dtype, fast):
    """A seven-point row with a mass term, and one entry of a box natural map."""
    dt, fp, eps, label = _start(dtype, fast)
    rng, n = np.random.default_rng(4), 1000
    weights = (4.0, 11.1, 2.04)
    vec = ti.types.vector(7, dt)
    x, q = (vec.field(shape=n) for _ in range(2))
    data = [rng.random((n, 7)).astype(fp) for _ in range(2)]
    x.from_numpy(data[0])
    q.from_numpy(data[1])
    row, entry = ti.field(dt, shape=n), ti.field(dt, shape=n)

    @ti.kernel
    def run():
        for i in row:
            acc = 0.0
            for j in ti.static(range(6)):
                acc += 0.5 * (q[i][6] + q[i][j]) * (x[i][6] - x[i][j]) * ti.static(weights[j // 2])
            row[i] = q[i][5] * x[i][6] + acc
            r = q[i][0] - q[i][1]
            entry[i] = x[i][0] - ti.min(ti.max(x[i][0] - r * 2.7, 0.2), 0.9)

    run()
    got = row.to_numpy(), entry.to_numpy()
    worst = [0.0, 0.0]
    constant = [Fraction(float(fp(w))) for w in weights]
    scale_, low, high = (Fraction(float(fp(v))) for v in (2.7, 0.2, 0.9))
    for i in range(n):
        X, Q = ([Fraction(float(v)) for v in d[i]] for d in data)
        terms = [(Q[6] + Q[j]) / 2 * (X[6] - X[j]) * constant[j // 2] for j in range(6)] + [Q[5] * X[6]]
        value = sum(terms)
        worst[0] = max(worst[0], float(abs(Fraction(float(got[0][i])) - value) / sum(map(abs, terms))) / eps)
        r = Q[0] - Q[1]
        value = X[0] - min(max(X[0] - r * scale_, low), high)
        size = abs(value) + X[0] + scale_ * (Q[0] + Q[1])
        worst[1] = max(worst[1], float(abs(Fraction(float(got[1][i])) - value) / size) / eps)
    _report(label, "stencil row, natural map entry", row=worst[0], entry=worst[1])
    assert np.isfinite(worst).all()


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype,fast", SETTINGS)
def test_clip_of_a_nan_residual(dtype, fast):
    """What ``max |n|``, ``sum n^2`` and ``sum n`` of a clipped update report for one NaN residual.

    Printed, not asserted: the result depends on how the target treats a NaN in min and max.
    """
    dt, fp, _, label = _start(dtype, fast)
    x, g = ti.field(dt, shape=4), ti.field(dt, shape=4)
    out = ti.field(ti.f64, shape=3)

    @ti.kernel
    def run():
        for s in range(3):
            out[s] = 0.0
        for i in x:
            n = x[i] - ti.min(ti.max(x[i] - g[i], 0.25), 1.0)
            ti.atomic_max(out[0], ti.abs(n))
            ti.atomic_add(out[1], n * n)
            ti.atomic_add(out[2], n)

    for place, value in (("at the bound", 0.25), ("inside", 0.75)):
        x.from_numpy(np.array([0.5, value, 0.5, 0.5], fp))
        g.from_numpy(np.array([0.0, np.nan, 0.0, 0.0], fp))
        run()
        _report(label, f"NaN residual {place}", max=float(out[0]), sum_squares=float(out[1]), sum=float(out[2]))
