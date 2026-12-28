"""Scalar mass and diffusion blocks against dense products, on dyadic and on general tables."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import elements as el
from tests import test_utils
from tests.python.nw_mechanics_oracle import check


def _tables(n, dyadic):
    rng = np.random.default_rng(24 + n)
    if not dyadic:
        # No value, weight or product is exact, so the order of the products shows.
        return rng.uniform(-0.2, 1.0, n), rng.uniform(-1.0, 1.0, (n, 3)), 0.7, 2.3
    # Dyadic values: every product and partial sum below is exact in f32.
    N = rng.integers(1, 9, n).astype(float)
    N[0] += 64 - N.sum()
    N /= 64
    G = rng.integers(-8, 9, (n, 3)).astype(float)
    G[0] -= G.sum(axis=0)
    return N, G/16, 0.75, 2.5


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("dyadic", [True, False])
@pytest.mark.parametrize("n", [4, 8, 10, 20])
def test_scalar_blocks(dtype, n, dyadic):
    fp = np.float64 if dtype == ti.f64 else np.float32
    # Scalar fields with the entries as indices: a 20 x 20 matrix field would
    # place 400 components each.
    shape = ti.field(dtype, shape=n)
    grad = ti.field(dtype, shape=(n, 3))
    blocks = ti.field(dtype, shape=(3, n, n))

    @ti.kernel
    def run(a: dtype, k: dtype):
        values = ti.Vector([shape[i] for i in ti.static(range(n))])
        gradients = ti.Matrix.rows([ti.Vector([grad[i, 0], grad[i, 1], grad[i, 2]]) for i in ti.static(range(n))])
        M = el.scalar_mass_block(values, a)
        D = el.scalar_diffusion_block(gradients, k)
        both = M + el.scalar_diffusion_block(gradients, 0.5) + D
        for i, j in ti.static(ti.ndrange(n, n)):
            blocks[0, i, j], blocks[1, i, j], blocks[2, i, j] = M[i, j], D[i, j], both[i, j]

    N, G, a, k = _tables(n, dyadic)
    N, G = N.astype(fp).astype(float), G.astype(fp).astype(float)
    shape.from_numpy(N.astype(fp))
    grad.from_numpy(G.astype(fp))
    run(a, k)
    M, D, total = blocks.to_numpy()
    operands = [N, G, a, k]
    check(dtype, M, a*np.outer(N, N), operands)
    check(dtype, D, k*G @ G.T, operands, condition=8)
    check(dtype, total, a*np.outer(N, N) + (k + 0.5)*G @ G.T, operands, condition=8)
    # Each pair is computed once: both triangles hold the same bits, also on the general
    # tables, where (a N[i]) N[j] and (a N[j]) N[i] round differently.
    assert np.array_equal(M, M.T) and np.array_equal(D, D.T)
    if dyadic:
        # A constant field has no gradient, and the shape values sum to one.
        check(dtype, D.sum(axis=1), np.zeros(n), operands, condition=8)
        check(dtype, M.sum(axis=1), a*N, operands)


@test_utils.test(arch=ti.cpu)
def test_scalar_block_operands():
    @ti.kernel
    def mixed():
        el.scalar_mass_block(ti.Vector([1.0, 2.0], ti.f32), ti.cast(1.0, ti.f64))

    @ti.kernel
    def matrix_values():
        el.scalar_mass_block(ti.Matrix.identity(ti.f64, 2), 1.0)

    @ti.kernel
    def vector_gradients():
        el.scalar_diffusion_block(ti.Vector([1.0, 2.0], ti.f64), 1.0)

    for kernel, name in ((mixed, "scalar_mass_block"), (matrix_values, "scalar_mass_block"),
                         (vector_gradients, "scalar_diffusion_block")):
        with pytest.raises(ti.TaichiTypeError, match=name):
            kernel()
