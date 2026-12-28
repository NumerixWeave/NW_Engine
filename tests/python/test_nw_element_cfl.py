"""CFL lengths against exact quadrature and the lumped element spectrum."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import elements as el
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, field, refill


def _limit(x, derivatives, weights, phi):
    # nu = 0.3, mu = rho = 1. Assemble the full isotropic stiffness.
    stiffness = np.zeros((x.size, x.size))
    volume = 0.
    for d, w in zip(derivatives, weights):
        j = x.T @ d
        g = d @ np.linalg.inv(j)
        dv = w*np.linalg.det(j)
        volume += dv
        stiffness += dv*(np.kron(g @ g.T, np.eye(3)) + 1.5*np.outer(g, g)
                         + np.einsum("aj,bi->aibj", g, g).reshape(stiffness.shape))
    root = np.sqrt(np.repeat(phi*volume, 3))
    return 2*np.sqrt(3.5/np.linalg.eigvalsh(stiffness/np.outer(root, root))[-1])


def _table(dt, values):
    table = (ti.Matrix.field(*values.shape[1:], dt, shape=len(values))
             if values.ndim == 3 else ti.field(dt, shape=len(values)))
    refill(table, values, dt)
    return table


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dt", [ti.f32, ti.f64])
@pytest.mark.parametrize("case", cases("element_cfl"), ids=lambda c: f"{c['kind']}-{len(c['w'])}-{c['family']}")
def test_length(dt, case, native):
    x, d, weights = (np.asarray(case[k], float) for k in ("X", "D", "w"))
    n, nq = len(x), len(d)
    supplied = case["phi"] is not None
    phi = np.asarray(case["phi"] or [1/n]*n, float)
    X, P = field(dt, x), field(dt, phi)
    D, w = _table(dt, d), _table(dt, weights)
    length, status = ti.field(dt, shape=()), ti.field(ti.i32, shape=())

    @ti.kernel
    def run():
        if ti.static(supplied):
            h, code = el.element_cfl_length(X[None], D, w, nq, P[None], native=native)
            length[None], status[None] = h, code
        else:
            h, code = el.element_cfl_length(X[None], D, w, nq, native=native)
            length[None], status[None] = h, code

    def check(nodes, expected, code=0):
        refill(X, nodes, dt)
        run()
        assert status[None] == code
        np.testing.assert_allclose(length[None], expected, rtol=1e-5 if dt == ti.f32 else 1e-12)

    expected = float(case["h"])
    check(x, expected)
    assert length[None] <= _limit(x, d, weights, phi)
    if case["family"] == "inward":
        inward = length[None]
        straight = next(c for c in cases("element_cfl") if c["kind"] == case["kind"]
                        and len(c["w"]) == nq and c["family"] == "hrz")
        check(np.asarray(straight["X"], float), float(straight["h"]))
        assert inward < length[None]
    check(x[:, [1, 2, 0]] + [2, -1, 3], expected)
    check(3*x, 3*expected)
    bad = x.copy()
    bad[0, 0] = np.nan
    check(bad, 0, 2)
    if n == 4:
        check(x[[0, 2, 1, 3]], 0, 20)
        flat = x.copy()
        flat[3] = [.3, .3, 0]
        check(flat, 0, 19)
        refill(w, weights*0, dt)
        check(x, 0, 19)
        refill(w, weights*np.inf, dt)
        check(x, 0, 2)
    if n == 8:
        check(np.tile(x[:4], (2, 1)), 0, 19)
    if supplied:
        folded = x.copy()
        if n == 10:
            folded[4] = [.5, .5, .5]
            check(folded, 0, 20)
        rows = [-1/20]*4+[1/5]*6 if n == 10 else [-1/8]*8+[1/6]*12
        refill(P, rows, dt)
        check(folded, 0, 19)
        rows[-1] = np.nan
        refill(P, rows, dt)
        check(folded, 0, 2)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dt", [ti.f32, ti.f64])
def test_ndarray_status_priority(dt, native):
    fp = np.float32 if dt == ti.f32 else np.float64
    X = field(dt, np.vstack((np.zeros(3), np.eye(3))))
    matrix = ti.types.matrix(4, 3, dt)
    result = ti.field(dt, shape=())

    @ti.kernel
    def run(d: ti.types.ndarray(dtype=matrix, ndim=1), w: ti.types.ndarray(dtype=dt, ndim=1)) -> ti.i32:
        h, status = el.element_cfl_length(X[None], d, w, 2, (0.25, 0.25, 0.25, 0.25), native=native)
        result[None] = h
        return status

    d = np.vstack((-np.ones(3), np.eye(3))).astype(fp)
    weights = np.ones(2, dtype=fp)
    assert run(np.stack([d, d]), weights) == el.STATUS_OK
    np.testing.assert_allclose(result[None], 1/np.sqrt(6), rtol=1e-5 if dt == ti.f32 else 1e-12)
    for other, code in ((d, el.STATUS_INVERTED), (0*d, el.STATUS_SINGULAR), (d*np.nan, el.STATUS_NONFINITE)):
        for pair in ((-d, other), (other, -d)):
            assert run(np.stack(pair), weights) == code
            assert result[None] == 0


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dt", [ti.f32, ti.f64])
def test_constant_fractions_and_runtime_rtol(dt, native):
    nodes = np.vstack((np.zeros(3), np.eye(3)))
    X = field(dt, nodes)
    D = _table(dt, np.vstack((-np.ones(3), np.eye(3)))[None])
    w = _table(dt, np.ones(1))
    phi = (np.float32(0.125), np.float64(0.25), 0.25, 0.375)
    result = ti.field(dt, shape=())

    @ti.kernel
    def run(tol: dt) -> ti.i32:
        h, status = el.element_cfl_length(X[None], D, w, 1, phi, tol, native=native)
        result[None] = h
        return status

    assert run(0) == el.STATUS_OK
    expected = 2/np.sqrt(3/0.125 + 2/0.25 + 1/0.375)
    np.testing.assert_allclose(result[None], expected, rtol=1e-5 if dt == ti.f32 else 1e-12)
    nodes[3] = [1, 0, 0.01]
    refill(X, nodes, dt)
    assert run(0.001) == el.STATUS_OK
    assert run(0.02) == el.STATUS_SINGULAR
    assert result[None] == 0


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("fault", ["nodes", "columns", "D", "dtype", "weight", "length", "zero", "bool",
                                   "float", "phi", "precision", "constant", "inf", "nan", "sum", "rtol"])
def test_operands(fault):
    n = 3 if fault == "nodes" else 4
    cols = 2 if fault == "columns" else 3
    D = ti.Matrix.field(5 if fault == "D" else n, 3, ti.f64 if fault == "dtype" else ti.f32, shape=1)
    w = ti.field(ti.f64 if fault == "weight" else ti.f32, shape=2 if fault == "length" else 1)
    count = {"zero": 0, "bool": True, "float": 1.0}.get(fault, 1)
    P = ti.Vector.field(3 if fault == "phi" else n, ti.f64 if fault == "precision" else ti.f32, shape=())
    tol = -1 if fault == "rtol" else None
    first = {"constant": 0, "inf": np.inf, "nan": np.nan, "sum": 0.5}.get(fault)

    @ti.kernel
    def bad():
        x = ti.Matrix.zero(ti.f32, n, cols)
        if ti.static(fault in ("constant", "inf", "nan", "sum")):
            el.element_cfl_length(x, D, w, count, (first, 0.25, 0.25, 0.25))
        else:
            el.element_cfl_length(x, D, w, count, P[None], tol)

    with pytest.raises(ti.TaichiTypeError):
        bad()


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("fractions", [None, (0.2,)*5])
def test_native_needs_a_body(fractions):
    """Five nodes have no native body: True raises, "auto" is the inline form."""
    nodes = np.vstack((np.zeros(3), np.eye(3), np.ones(3)))
    gradients = np.vstack((-np.ones(3), np.eye(3), np.zeros(3)))
    X, D, w = field(ti.f64, nodes), _table(ti.f64, gradients[None]), _table(ti.f64, np.ones(1))

    def kernel(native):
        @ti.kernel
        def run() -> ti.f64:
            h, status = el.element_cfl_length(X[None], D, w, 1, fractions, native=native)
            return h

        return run

    with pytest.raises(ti.TaichiTypeError, match="native=True needs"):
        kernel(True)()
    assert kernel("auto")() == kernel(False)() > 0
