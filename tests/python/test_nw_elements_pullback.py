# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Element pull-back against exact fixtures and physical-gradient contractions."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _native_table
from taichi.nw import elements as el
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check, field
from tests.python.nw_native_compare import FUSED_BOUND, GENERATOR, term_magnitudes
from tests.python.test_nw_elements import DTYPES, KINDS, TET4_DN, _mesh, _np, _reference_nodes, _tables
from tests.python.test_nw_native_generated import packs_f32


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", [c for c in cases("elements") if c["family"] in ("distorted", "translated")],
                         ids=lambda c: c["kind"] + "-" + c["family"])
def test_exact(dtype, case):
    q, ref = case["inputs"], case["expected"]
    x, d, v, p, dv = [field(dtype, a) for a in (q["X"], q["ref"], ref["local"], q["stress"], q["volume"])]
    det = ti.field(dtype, shape=())
    inv, grad = [ti.Matrix.field(3, 3, dtype, shape=()) for _ in range(2)]
    force = ti.Matrix.field(len(q["X"]), 3, dtype, shape=())

    @ti.kernel
    def evaluate() -> ti.i32:
        j, a, code = el.element_pullback_map(x[None], d[None])
        det[None], inv[None] = j, a
        grad[None] = el.element_pullback_grad(v[None], d[None], a)
        force[None] = el.element_pullback_force(v[None], p[None], d[None], a, dv[None])
        return code

    assert evaluate() == el.STATUS_OK
    check(dtype, det[None], ref["det"], [ref["J"]])
    check(dtype, inv.to_numpy(), ref["Jinv"], [ref["Jinv"]])
    local = np.asarray(ref["local"], dtype=float)
    check(dtype, grad.to_numpy(), ref["grad"], [local - local[0], ref["Jinv"]])
    check(dtype, force.to_numpy(), ref["force"], [ref["local"], q["stress"], q["volume"]])


def _gamma(k, eps):
    return k * eps / (1 - k * eps)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", KINDS)
def test_mesh(dtype, kind):
    rng = np.random.default_rng(421)
    coords, ids = _mesh(kind, rng)
    deriv, weights = _tables(kind)
    ne, n = ids.shape
    nq = len(weights)
    fp = _np(dtype)
    eps = np.finfo(fp).eps
    values = rng.normal(size=coords.shape).astype(fp)
    stress = rng.normal(size=(3, 3)).astype(fp)
    conn = ti.field(ti.i32, shape=ids.shape)
    conn.from_numpy(ids)
    X, V, out = [ti.Vector.field(3, dtype, shape=len(coords)) for _ in range(3)]
    X.from_numpy(coords.astype(fp))
    V.from_numpy(values)
    D = ti.Matrix.field(n, 3, dtype, shape=nq)
    D.from_numpy(deriv.astype(fp))
    w = ti.field(dtype, shape=nq)
    w.from_numpy(weights.astype(fp))
    P = field(dtype, stress)
    shape = (ne, nq)
    status = ti.Vector.field(2, ti.i32, shape=shape)
    det = ti.Vector.field(2, dtype, shape=shape)
    inv, grad, old_grad = [ti.Matrix.field(3, 3, dtype, shape=shape) for _ in range(3)]
    force, old_force = [ti.Matrix.field(n, 3, dtype, shape=shape) for _ in range(2)]

    @ti.kernel
    def assemble():
        for e in range(ne):
            x = el.element_gather(X, conn, e, ti.static(n))
            v = el.element_gather(V, conn, e, ti.static(n))
            local = ti.Matrix.zero(dtype, n, 3)
            for q in range(nq):
                d = D[q]
                j, a, code = el.element_pullback_map(x, d)
                j0, g, code0 = el.isoparametric_map(x, d)
                status[e, q] = ti.Vector([code, code0])
                det[e, q] = ti.Vector([j, j0])
                inv[e, q] = a
                grad[e, q] = el.element_pullback_grad(v, d, a)
                old_grad[e, q] = el.element_gather_grad(v, g)
                zero = ti.Matrix.zero(dtype, n, 3)
                force[e, q] = el.element_pullback_force(zero, P[None], d, a, w[q] * j)
                old_force[e, q] = el.element_force_accumulate(zero, P[None], g, w[q] * j0)
                local += force[e, q]
            el.element_force_scatter(out, local, conn, e)

    assemble()
    assert np.all(status.to_numpy() == el.STATUS_OK)
    determinants = det.to_numpy()
    np.testing.assert_array_equal(determinants[..., 0], determinants[..., 1])
    # Condition both contractions on the same computed inverse and dV.
    A = inv.to_numpy().astype(float)
    d = deriv.astype(fp).astype(float)
    v = values[ids].astype(float)
    vt = v.transpose(0, 2, 1)[:, None]
    scale = (abs(vt) + abs(vt - vt[..., :1])) @ abs(d) @ abs(A)
    # Rounded shape tables need not have exactly zero column sums.
    residual = abs(vt[..., :1]) @ abs(d.sum(axis=1, keepdims=True)) @ abs(A)
    delta = abs(grad.to_numpy().astype(float) - old_grad.to_numpy())
    assert np.all(delta <= _gamma(n + 3, eps) * scale + residual)

    dv = (determinants[..., 0] * weights.astype(fp)).astype(float)[..., None, None]
    scale = abs(dv) * (abs(d) @ abs(A) @ abs(stress.T))
    loads = force.to_numpy().astype(float)
    assert np.all(abs(loads - old_force.to_numpy()) <= 2 * _gamma(8, eps) * scale)
    expected = np.zeros_like(coords, dtype=float)
    bound = np.zeros_like(expected)
    np.add.at(expected, ids, loads.sum(axis=1))
    np.add.at(bound, ids, abs(loads).sum(axis=1))
    degree = int(np.bincount(ids.ravel()).max())
    assert np.all(abs(out.to_numpy() - expected) <= 2 * _gamma(nq + degree, eps) * bound)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_translated_scalar(dtype):
    # Edge length three makes the physical derivative 1/3 inexact.
    # Avoid exact power-of-two scaling of either product under FMA.
    shift = (2**20 if dtype == ti.f32 else 2**49) + 1
    x = field(dtype, shift + 3 * np.vstack([np.zeros(3), np.eye(3)]))
    v = field(dtype, [shift, shift + 1, shift, shift])
    d = field(dtype, TET4_DN[0])
    result = ti.Vector.field(3, dtype, shape=2)

    @ti.kernel
    def evaluate():
        _, a, _ = el.element_pullback_map(x[None], d[None])
        _, g, _ = el.isoparametric_map(x[None], d[None])
        result[0] = el.element_pullback_grad(v[None], d[None], a)
        result[1] = el.element_gather_grad(v[None], g)

    evaluate()
    new, old = result.to_numpy().astype(float)
    exact = np.array([1 / 3, 0, 0])
    assert np.max(abs(new - exact)) <= np.finfo(_np(dtype)).eps
    assert np.max(abs(new - exact)) < np.max(abs(old - exact))


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_map_status(dtype):
    x = field(dtype, np.zeros((4, 3)))
    d = field(dtype, TET4_DN[0])
    inv = ti.Matrix.field(3, 3, dtype, shape=())

    @ti.kernel
    def evaluate(tol: dtype) -> ti.i32:
        det, a, status = el.element_pullback_map(x[None], d[None], tol)
        inv[None] = a
        return status

    x[None] = np.vstack([np.zeros(3), np.diag([-1., 2., 4.])]).tolist()
    assert evaluate(0) == el.STATUS_INVERTED
    np.testing.assert_array_equal(inv.to_numpy(), np.diag([-1., .5, .25]))
    assert evaluate(1) == el.STATUS_SINGULAR
    assert np.all(inv.to_numpy() == 0)
    x[None] = np.zeros((4, 3)).tolist()
    assert evaluate(0) == el.STATUS_SINGULAR
    assert np.all(inv.to_numpy() == 0)
    x[None] = np.full((4, 3), np.nan).tolist()
    assert evaluate(0) == el.STATUS_NONFINITE
    assert np.all(inv.to_numpy() == 0)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_scalar_flux_2d(dtype):
    d = field(dtype, [[-1, -1], [1, 0], [0, 1]])
    inv = field(dtype, [[1, 2], [0, 1]])
    v = field(dtype, [5, 6, 7])
    result = ti.Vector.field(3, dtype, shape=())

    @ti.kernel
    def evaluate():
        flux = el.element_pullback_grad(v[None], d[None], inv[None])
        result[None] = el.element_pullback_force(v[None], flux, d[None], inv[None], 0.5)

    evaluate()
    # grad = (1, 4), pulled-back flux = (9, 4).
    np.testing.assert_array_equal(result.to_numpy(), [-1.5, 10.5, 9])


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["hex8", "tet10"])
def test_translated_vectors(kind, dtype):
    fp = _np(dtype)
    nodes = _reference_nodes(kind)
    n = len(nodes)
    shift = (2**20 if dtype == ti.f32 else 2**49) + 1
    # Dyadic offsets are exactly representable at this translation.
    slope = np.array([[1, 2, -1], [0, -1, 2], [0, 0, 0]])
    x = field(dtype, nodes + shift)
    v = field(dtype, nodes @ slope.T + shift)
    table = _tables(kind)[0].astype(fp)
    # Include all ordinary Gauss points and a duplicate with an unused NaN row.
    table = np.concatenate([table, table[:1]])
    table[-1, 0] = np.nan
    nq = len(table)
    d = ti.Matrix.field(n, 3, dtype, shape=nq)
    d.from_numpy(table)
    status = ti.field(ti.i32, shape=nq)
    det = ti.field(dtype, shape=nq)
    inv, grad = [ti.Matrix.field(3, 3, dtype, shape=nq) for _ in range(2)]

    @ti.kernel
    def evaluate():
        X, V = x[None], v[None]
        for q in range(nq):
            j, a, code = el.element_pullback_map(X, d[q])
            det[q], inv[q], status[q] = j, a, code
            # Isolate the value shift from error in the coordinate shift.
            grad[q] = el.element_pullback_grad(V, d[q], ti.Matrix.identity(dtype, 3))

    evaluate()
    eps = np.finfo(fp).eps
    assert np.all(status.to_numpy() == el.STATUS_OK)
    assert np.max(abs(det.to_numpy() - 1)) <= 8 * eps
    assert np.max(abs(inv.to_numpy() - np.eye(3))) <= 8 * eps
    result = grad.to_numpy()
    assert np.max(abs(result - slope)) <= 8 * eps
    assert np.all(result[:, 2] == 0)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("components", [None, 2, 3])
def test_sizes_without_native_bodies(components):
    """Scalar data, two components or six nodes: native=True raises, "auto" is the inline form."""
    n = 6 if components == 3 else 8
    rng = np.random.default_rng(68)
    d, a = [field(ti.f64, rng.normal(size=shape)) for shape in ((n, 3), (3, 3))]
    v = field(ti.f64, rng.normal(size=(n, components) if components else n))
    p = field(ti.f64, rng.normal(size=(components, 3) if components else 3))
    calls = {
        "element_gather_grad": lambda V, P, D, A, native: el.element_gather_grad(V, D, native=native),
        "element_pullback_grad": lambda V, P, D, A, native: el.element_pullback_grad(V, D, A, native=native),
        "element_force_accumulate":
            lambda V, P, D, A, native: el.element_force_accumulate(V, P, D, 0.5, native=native),
        "element_pullback_force":
            lambda V, P, D, A, native: el.element_pullback_force(V, P, D, A, 0.5, native=native),
    }
    for name, call in calls.items():
        out = field(ti.f64, np.zeros(p.to_numpy().shape if name.endswith("grad") else v.to_numpy().shape))

        def run(native):
            def body(V, P, D, A):
                return call(V, P, D, A, native)

            # The kernel reads the fields: a plain Python function called from it cannot.
            @ti.kernel
            def evaluate():
                out[None] = body(v[None], p[None], d[None], a[None])

            evaluate()
            return out.to_numpy()

        np.testing.assert_array_equal(run("auto"), run(False))
        with pytest.raises(ti.TaichiTypeError, match=f"{name}: native=True needs"):
            run(True)


def _check_rounding(row, X, dN, rtol, inline, native):
    """f32 results of both forms agree within FUSED_BOUND units of rounding of the terms of each entry."""
    if not GENERATOR.exists():
        pytest.skip("generator source not found next to the tests")
    entry = _native_table.row(row)
    count = len(X)
    data = {"X_el": X, "dN_dxi": np.repeat(dN[None], count, axis=0), "rtol": np.full(count, rtol, np.float32)}
    terms = term_magnitudes([(entry, data)])[0]
    # The magnitudes belong to the status the generator found; any other point must agree exactly.
    evaluated = terms["0/status/value"] == inline[2]
    assert evaluated[inline[2] == el.STATUS_OK].any()
    limits = np.finfo(np.float32)
    for (result, _), a, b in zip(entry["outputs"], inline[:2], native[:2]):
        finite = np.isfinite(a)
        np.testing.assert_array_equal(np.isfinite(b), finite, err_msg=result)
        # A determinant that is not finite is NaN or infinite, whichever the packed operations
        # give; the status and every other entry that is not finite agree.
        kept = ~finite & ((inline[2] != el.STATUS_NONFINITE) if result == "detJ" else True)
        np.testing.assert_array_equal(b[kept], a[kept], err_msg=result)
        size = terms[f"0/{result}/magnitude"]
        # Finite results of overflowing terms are the zeros of a failure, equal in both forms.
        claimed = finite & np.isfinite(size) & (size < float(limits.max) / 4)
        claimed[~evaluated] = False
        np.testing.assert_array_equal(b[finite & ~claimed], a[finite & ~claimed], err_msg=result)
        error = np.abs(b[claimed].astype(np.float64) - a[claimed])
        bound = FUSED_BOUND * float(limits.eps) * size[claimed] + float(limits.tiny)
        assert np.all(error <= bound), (row, result, error.max(), bound[np.argmax(error)])


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rtol", [None, 0.0])
@pytest.mark.parametrize("kind", KINDS)
def test_native_maps_of_degenerate_elements(kind, rtol, dtype):
    """Both maps in both forms, with the default tolerance of the dtype and without one.

    The forms return the same bits, except in f32 where the CUDA compiler may
    pack pairs of operations: there they agree to rounding with the same
    statuses, and a determinant reported as not finite may be NaN in one form
    and infinite in the other.
    """
    nodes = np.asarray(_reference_nodes(kind), dtype=float)
    deriv, _ = _tables(kind)
    n, fp = len(nodes), _np(dtype)
    skew = np.array([[1.0, 0, 0], [1, 2, 0], [0, 1, 1]])
    flat = np.array([[1.0, 0, 0], [0, 1, 0], [1, 1, 0]])
    # A plane tilted out of itself by 16 and by 1024 units of rounding: below and above 64.
    near = [flat + np.diag([0, 0, k * np.finfo(fp).eps]) for k in (16, 1024)]
    # Squares that underflow and a determinant that overflows.
    limits = [skew * s for s in ((1e-25, 1e20) if fp is np.float32 else (1e-170, 1e150))]
    elements = [nodes @ m for m in (skew, np.diag([-1, 1, 1]) @ skew, flat, *near, 0 * skew, *limits)]
    for value in (np.nan, np.inf):
        elements.append(elements[0].copy())
        elements[-1][-1, 1] = value
    x = ti.Matrix.field(n, 3, dtype, shape=len(elements))
    x.from_numpy(np.array(elements).astype(fp))
    d = field(dtype, deriv[0])
    for name, shape in (("isoparametric_map", (n, 3)), ("element_pullback_map", (3, 3))):
        results = []
        for native in (False, True):
            det, code = ti.field(dtype, shape=len(elements)), ti.field(ti.i32, shape=len(elements))
            out = ti.Matrix.field(*shape, dtype, shape=len(elements))

            def call(X, D, name=name, native=native):
                return getattr(el, name)(X, D, rtol, native=native)

            @ti.kernel
            def evaluate():
                for e in x:
                    det[e], out[e], code[e] = call(x[e], d[None])

            evaluate()
            results.append([f.to_numpy() for f in (det, out, code)])
        inline, body = results
        np.testing.assert_array_equal(body[2], inline[2])
        assert list(inline[2][:2]) == [el.STATUS_OK, el.STATUS_INVERTED]
        if rtol is None:
            assert list(inline[2][2:5]) == [el.STATUS_SINGULAR, el.STATUS_SINGULAR, el.STATUS_OK]
        assert list(inline[2][-2:]) == [el.STATUS_NONFINITE] * 2
        if dtype == ti.f32 and packs_f32():
            tol = el.ISOPARAMETRIC_RTOL["f32"] if rtol is None else rtol
            _check_rounding(f"{name}_{n}", x.to_numpy(), deriv[0].astype(fp), tol, inline, body)
            continue
        for a, b in zip(inline[:2], body[:2]):
            np.testing.assert_array_equal(b, a)
            np.testing.assert_array_equal(np.signbit(b[~np.isnan(b)]), np.signbit(a[~np.isnan(a)]))
