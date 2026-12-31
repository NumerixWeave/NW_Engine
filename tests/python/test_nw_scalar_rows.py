"""Rows of the scalar mass and diffusion blocks, one thread per row."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import elements as el
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check


def _rows(dtype, case):
    """The three matrices, each formed row by row with a run-time row index and stored as columns."""
    fp = np.float32 if dtype == ti.f32 else np.float64
    n, d = case["nodes"], case["dim"]
    N, G = ti.Vector.field(n, dtype, shape=1), ti.Matrix.field(n, d, dtype, shape=1)
    M = ti.Matrix.field(d, d, dtype, shape=())
    N.from_numpy(np.asarray(case["N"], dtype=float).astype(fp)[None])
    G.from_numpy(np.asarray(case["dN"], dtype=float).astype(fp)[None])
    M.from_numpy(np.asarray(case["M"], dtype=float).astype(fp))
    out = ti.field(dtype, shape=(3, n, n))

    @ti.kernel
    def run(weight: dtype):
        for q, a in ti.ndrange(1, n):
            g = ti.Vector([G[q][a, j] for j in ti.static(range(d))])
            mass = el.scalar_mass_row(N[q], N[q][a], weight)
            diffusion = el.scalar_diffusion_row(G[q], g, weight)
            matrix = el.scalar_diffusion_row(G[q], g, M[None])
            for b in ti.static(range(n)):
                out[0, b, a], out[1, b, a], out[2, b, a] = mass[b], diffusion[b], matrix[b]

    run(float(case["weight"]))
    return out.to_numpy()


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("case", cases("scalar_rows"), ids=lambda c: f"{c['nodes']}-{c['dim']}d-{c['family']}")
def test_rows(dtype, case):
    mass, diffusion, matrix = _rows(dtype, case)
    operands = [case[k] for k in ("N", "dN", "weight", "M")]
    check(dtype, mass.T, case["scalar_mass_row"], operands)
    check(dtype, diffusion.T, case["scalar_diffusion_row"], operands)
    check(dtype, matrix.T, case["scalar_diffusion_row_matrix"], operands)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_rows_are_symmetric_and_match_the_blocks(dtype):
    # No value, weight or product is exact, so the order of the products shows.
    rng = np.random.default_rng(77)
    n = 10
    case = dict(nodes=n, dim=3, N=rng.uniform(-0.2, 1.0, n), dN=rng.uniform(-1.0, 1.0, (n, 3)),
                weight=0.7, M=0.7*np.eye(3))
    mass, diffusion, matrix = _rows(dtype, case)
    assert np.array_equal(mass, mass.T) and np.array_equal(diffusion, diffusion.T)
    N, G = ti.Vector.field(n, dtype, shape=()), ti.Matrix.field(n, 3, dtype, shape=())
    fp = np.float32 if dtype == ti.f32 else np.float64
    N.from_numpy(case["N"].astype(fp))
    G.from_numpy(case["dN"].astype(fp))
    out = ti.field(dtype, shape=(2, n, n))

    @ti.kernel
    def blocks(weight: dtype):
        K, D = el.scalar_mass_block(N[None], weight), el.scalar_diffusion_block(G[None], weight)
        for a, b in ti.static(ti.ndrange(n, n)):
            out[0, a, b], out[1, a, b] = K[a, b], D[a, b]

    blocks(0.7)
    K, D = out.to_numpy()
    eps = np.finfo(fp).eps
    np.testing.assert_allclose(mass, K, rtol=4*eps, atol=0)
    size = 0.7*np.abs(case["dN"]) @ np.abs(case["dN"]).T
    assert (np.abs(diffusion - D) <= 8*eps*size).all() and (np.abs(matrix - D) <= 8*eps*size).all()


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_rows_from_the_geometry_of_each_element(dtype):
    """The two loops in the docstring of elements.scalar_mass_row give the blocks of
    each element, and STATUS_SINGULAR for a collapsed one."""
    fp = np.float32 if dtype == ti.f32 else np.float64
    rng = np.random.default_rng(78)
    n, nq, count, capacity, conductivity = 4, 2, 3, 1.5, 2.5
    table = np.vstack((-np.ones(3), np.eye(3)))
    positions = np.vstack((np.zeros(3), np.eye(3))) + rng.uniform(-0.2, 0.2, (count, n, 3))
    # Every node belongs to one element, in another order than its number.
    ids = rng.permutation(count * n).reshape(count, n).astype(np.int32)
    nodes = np.empty((count * n, 3))
    nodes[ids] = positions
    shapes, weights = rng.uniform(0.1, 1, (nq, n)), rng.uniform(0.1, 1, nq)
    X, conn = ti.Vector.field(3, dtype, shape=count * n), ti.field(ti.i32, shape=(count, n))
    X.from_numpy(nodes.astype(fp))
    conn.from_numpy(ids)
    dN_dxi, N = ti.Matrix.field(n, 3, dtype, shape=nq), ti.Vector.field(n, dtype, shape=nq)
    dN_dxi.from_numpy(np.stack([table] * nq).astype(fp))
    N.from_numpy(shapes.astype(fp))
    w, dV = ti.field(dtype, shape=nq), ti.field(dtype, shape=(count, nq))
    w.from_numpy(weights.astype(fp))
    metric, K = ti.Matrix.field(3, 3, dtype, shape=(count, nq)), ti.field(dtype, shape=(count, n, n))
    failed = ti.field(ti.i32, shape=())

    @ti.kernel
    def assemble():
        failed[None] = 0
        for e in range(count):
            X_el = el.element_gather(X, conn, e, n)
            for q in range(nq):
                detJ, Jinv, status = el.element_pullback_map(X_el, dN_dxi[q])
                ti.atomic_max(failed[None], status)
                dV[e, q] = w[q] * detJ
                metric[e, q] = w[q] * detJ * (Jinv @ Jinv.transpose())
        for e, a in ti.ndrange(count, n):
            row = ti.Vector.zero(dtype, n)
            for q in range(nq):
                dN_a = ti.Vector([dN_dxi[q][a, d] for d in range(3)])
                row += el.scalar_mass_row(N[q], N[q][a], capacity * dV[e, q])
                row += el.scalar_diffusion_row(dN_dxi[q], dN_a, conductivity * metric[e, q])
            for b in ti.static(range(n)):
                K[e, b, a] = row[b]

    assemble()
    assert failed[None] == el.STATUS_OK
    for e in range(count):
        J = positions[e].T @ table
        g, volume = table @ np.linalg.inv(J), np.linalg.det(J)
        expected = sum(v * volume * (capacity * np.outer(s, s) + conductivity * g @ g.T) for v, s in zip(weights, shapes))
        np.testing.assert_allclose(K.to_numpy()[e], expected, rtol=0, atol=200 * np.finfo(fp).eps * np.abs(expected).max())
    X[int(ids[1, 3])] = X[int(ids[1, 0])]
    assemble()
    assert failed[None] == el.STATUS_SINGULAR


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("fault", ["mass node", "mass dtype", "mass weight", "row length", "row dtype",
                                   "matrix shape", "matrix dtype", "vector weight"])
def test_row_operands(fault):
    @ti.kernel
    def bad():
        # Made inside: a matrix captured from Python scope takes the default precision.
        N = ti.Vector([1.0, 2.0, 3.0], ti.f64)
        G = ti.Matrix([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], ti.f64)
        if ti.static(fault == "mass node"):
            el.scalar_mass_row(N, N, 1.0)
        elif ti.static(fault == "mass dtype"):
            el.scalar_mass_row(N, ti.cast(1.0, ti.f32), 1.0)
        elif ti.static(fault == "mass weight"):
            el.scalar_mass_row(N, ti.cast(1.0, ti.f64), ti.cast(1.0, ti.f32))
        elif ti.static(fault == "row length"):
            el.scalar_diffusion_row(G, N, 1.0)
        elif ti.static(fault == "row dtype"):
            el.scalar_diffusion_row(G, ti.Vector([1.0, 2.0], ti.f32), 1.0)
        elif ti.static(fault == "matrix shape"):
            el.scalar_diffusion_row(G, ti.Vector([1.0, 2.0], ti.f64), ti.Matrix.identity(ti.f64, 3))
        elif ti.static(fault == "matrix dtype"):
            el.scalar_diffusion_row(G, ti.Vector([1.0, 2.0], ti.f64), ti.Matrix.identity(ti.f32, 2))
        else:
            el.scalar_diffusion_row(G, ti.Vector([1.0, 2.0], ti.f64), ti.Vector([1.0, 2.0], ti.f64))

    with pytest.raises(ti.TaichiTypeError, match="scalar_mass_row" if fault.startswith("mass") else "scalar_diffusion_row"):
        bad()
