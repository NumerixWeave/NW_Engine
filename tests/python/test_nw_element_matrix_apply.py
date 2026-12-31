"""Stored element matrix products against a dense assembled matrix."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import elements as el
from tests import test_utils
from tests.python.nw_mechanics_oracle import check


def _mesh(n):
    # Two elements that share half of their nodes, the second one renumbered.
    half = n // 2
    first = np.arange(n)
    second = np.concatenate((np.arange(half, n)[::-1], np.arange(n, n + half)))
    return np.stack((first, second)).astype(np.int32), n + half


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("n,m", [(4, 1), (8, 1), (10, 1), (20, 1), (4, 3), (8, 3), (10, 3), (20, 3)])
def test_element_matrix_apply(dtype, n, m):
    fp = np.float64 if dtype == ti.f64 else np.float32
    ids, nodes = _mesh(n)
    size = n*m
    rng = np.random.default_rng(30*n + m)
    # Small integers over a power of two: every product and partial sum is exact in f32.
    matrices = rng.integers(-4, 5, (2, size, size))/8
    values = rng.integers(-4, 5, (nodes, m))/4
    conn = ti.field(ti.i32, shape=(2, n))
    conn.from_numpy(ids)
    K = ti.field(dtype, shape=(2, size, size))
    K.from_numpy(matrices.astype(fp))
    if m == 1:
        x, y = [ti.field(dtype, shape=nodes) for _ in range(2)]
        x.from_numpy(values[:, 0].astype(fp))
    else:
        x, y = [ti.Vector.field(m, dtype, shape=nodes) for _ in range(2)]
        x.from_numpy(values.astype(fp))

    @ti.kernel
    def product(count: ti.template()):
        for e in range(2):
            x_el = el.element_gather(x, conn, e, count)
            y_el = el.element_matrix_apply(K, e, x_el)
            el.element_force_scatter(y, y_el, conn, e)

    product(n)
    dense = np.zeros((nodes*m, nodes*m))
    for e in range(2):
        dofs = (ids[e][:, None]*m + np.arange(m)).ravel()
        dense[np.ix_(dofs, dofs)] += matrices[e]
    expected = (dense @ values.ravel()).reshape(nodes, m)
    check(dtype, y.to_numpy().reshape(nodes, m), expected, [matrices, values], condition=size)


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("n,m", [(4, 1), (8, 3), (20, 3)])
def test_many_elements_on_few_nodes(dtype, n, m):
    """Every node receives hundreds of concurrent additions, and elements repeat nodes."""
    fp = np.float64 if dtype == ti.f64 else np.float32
    elements, nodes, size = 2048, 31, n*m
    rng = np.random.default_rng(31*n + m)
    # With replacement: some elements name some node more than once.
    ids = rng.integers(0, nodes, (elements, n)).astype(np.int32)
    assert (np.sort(ids, axis=1)[:, 1:] == np.sort(ids, axis=1)[:, :-1]).any(axis=1).mean() > 0.1
    # Multiples of 1/8 and 1/4: every product is a multiple of 1/32, and every sum in any
    # order is exact in f32 (checked below), so a lost addition cannot hide in rounding.
    matrices = rng.integers(-4, 5, (elements, size, size))/8
    values = rng.integers(-4, 5, (nodes, m))/4
    conn = ti.field(ti.i32, shape=(elements, n))
    conn.from_numpy(ids)
    K = ti.field(dtype, shape=(elements, size, size))
    K.from_numpy(matrices.astype(fp))
    if m == 1:
        x, y = [ti.field(dtype, shape=nodes) for _ in range(2)]
        x.from_numpy(values[:, 0].astype(fp))
    else:
        x, y = [ti.Vector.field(m, dtype, shape=nodes) for _ in range(2)]
        x.from_numpy(values.astype(fp))

    @ti.kernel
    def product(count: ti.template()):
        for e in range(elements):
            x_el = el.element_gather(x, conn, e, count)
            y_el = el.element_matrix_apply(K, e, x_el)
            el.element_force_scatter(y, y_el, conn, e)

    local = np.einsum("erc,ec->er", matrices, values[ids].reshape(elements, size)).reshape(elements, n, m)
    expected = np.zeros((nodes, m))
    # add.at adds once per occurrence; expected[ids] += local would keep one per node.
    np.add.at(expected, ids, local)
    largest = np.zeros((nodes, m))
    np.add.at(largest, ids, np.einsum("erc,ec->er", np.abs(matrices), np.abs(values[ids]).reshape(elements, size))
              .reshape(elements, n, m))
    assert largest.max()*32 < 2**24
    for _ in range(3):
        y.fill(0)
        product(n)
        assert np.array_equal(y.to_numpy().reshape(nodes, m), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_product_without_a_matrix(dtype):
    """The two loops of the docstring give the product with the stored stiffness of linear elasticity."""
    fp = np.float64 if dtype == ti.f64 else np.float32
    rng = np.random.default_rng(52)
    signs = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)])
    tables = []
    for point in signs / np.sqrt(3):
        f = 1 + signs * point
        tables.append(np.stack([signs[:, d] * np.delete(f, d, axis=1).prod(axis=1) / 8 for d in range(3)], axis=1))
    # Two cubes with a common face, distorted.
    top = signs[4:] + [0, 0, 2]
    positions = np.concatenate((signs, top)) + rng.uniform(-0.2, 0.2, (12, 3))
    ids = np.array([range(8), range(4, 12)], np.int32)
    values, weights, mu, lam = rng.uniform(-1, 1, (12, 3)), np.ones(8), 3.0, 2.0
    matrices = np.zeros((2, 24, 24))
    for e, q in np.ndindex(2, 8):
        J = positions[ids[e]].T @ tables[q]
        g = tables[q] @ np.linalg.inv(J)
        block = (lam*np.einsum("ai,bj->aibj", g, g) + mu*np.einsum("aj,bi->aibj", g, g)
                 + mu*np.einsum("ab,ij->aibj", g @ g.T, np.eye(3)))
        matrices[e] += weights[q]*np.linalg.det(J)*block.reshape(24, 24)

    conn = ti.field(ti.i32, shape=(2, 8))
    conn.from_numpy(ids)
    X, x, stored, rows, free = [ti.Vector.field(3, dtype, shape=12) for _ in range(5)]
    failed = ti.field(ti.i32, shape=())
    X.from_numpy(positions.astype(fp))
    x.from_numpy(values.astype(fp))
    dN_dxi, w = ti.Matrix.field(8, 3, dtype, shape=8), ti.field(dtype, shape=8)
    dN_dxi.from_numpy(np.array(tables, dtype=fp))
    w.from_numpy(weights.astype(fp))
    K = ti.field(dtype, shape=(2, 24, 24))
    K.from_numpy(matrices.astype(fp))

    @ti.kernel
    def product(n_nodes: ti.template(), n_qp: ti.template()):
        for e in range(2):
            y_el = el.element_matrix_apply(K, e, el.element_gather(x, conn, e, n_nodes))
            el.element_force_scatter(stored, y_el, conn, e)
        for e, r in ti.ndrange(2, 3 * n_nodes):
            total = ti.cast(0, dtype)
            for c in range(3 * n_nodes):
                total += K[e, r, c] * x[conn[e, c // 3]][c % 3]
            rows[conn[e, r // 3]][r % 3] += total
        failed[None] = 0
        for e in range(2):
            X_el = el.element_gather(X, conn, e, n_nodes)
            x_el = el.element_gather(x, conn, e, n_nodes)
            y_el = ti.Matrix.zero(dtype, n_nodes, 3)
            for q in range(n_qp):
                detJ, dN_dX, status = el.isoparametric_map(X_el, dN_dxi[q])
                ti.atomic_max(failed[None], status)
                G = el.element_gather_grad(x_el, dN_dX)
                stress = mu * (G + G.transpose()) + lam * G.trace() * ti.Matrix.identity(dtype, 3)
                y_el = el.element_force_accumulate(y_el, stress, dN_dX, w[q] * detJ)
            el.element_force_scatter(free, y_el, conn, e)

    product(8, 8)
    assert failed[None] == el.STATUS_OK
    expected = np.zeros((12, 3))
    np.add.at(expected, ids, np.einsum("erc,ec->er", matrices, values[ids].reshape(2, 24)).reshape(2, 8, 3))
    bound = 200*np.finfo(fp).eps*np.abs(matrices).sum(axis=2).max()
    for y in (stored, rows, free):
        assert np.abs(y.to_numpy() - expected).max() <= bound


@test_utils.test(arch=ti.cpu)
def test_element_matrix_apply_operands():
    K32 = ti.field(ti.f32, shape=(1, 2, 2))
    blocks = ti.Vector.field(2, ti.f64, shape=(1, 2, 2))

    @ti.kernel
    def mixed():
        el.element_matrix_apply(K32, 0, ti.Vector([1.0, 2.0], ti.f64))

    @ti.kernel
    def tensor_entries():
        el.element_matrix_apply(blocks, 0, ti.Vector([1.0, 2.0], ti.f64))

    for kernel in (mixed, tensor_entries):
        with pytest.raises(ti.TaichiTypeError, match="element_matrix_apply"):
            kernel()
