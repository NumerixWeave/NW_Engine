"""Full first Piola tangent against dense nodal assembly."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import elements as el
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check


def _pairs(dt):
    fp = np.float32 if dt == ti.f32 else np.float64
    G = ti.Vector.field(3, dt, shape=4)
    flat = ti.Vector.field(81, dt, shape=())
    full = ti.Matrix.field(9, 9, dt, shape=())
    small = ti.Matrix.field(6, 6, dt, shape=())
    blocks, total = [ti.Matrix.field(3, 3, dt, shape=(4, 4)) for _ in range(2)]

    @ti.func
    def add(K, a, b, A, w, storage: ti.template()):
        return el.pk1_stiffness_block_accumulate(K, a, b, A, w, storage=storage)

    @ti.kernel
    def assemble(w: dt, storage: ti.template()):
        for i, k in ti.ndrange(4, 4):
            a, b = G[i], G[k]
            seed = ti.Matrix.identity(dt, 3)
            if ti.static(storage == "flat81"):
                blocks[i, k] = el.pk1_stiffness_block(a, b, flat[None], w)
                total[i, k] = add(seed, a, b, flat[None], w, storage)
            elif ti.static(storage == "t4"):
                blocks[i, k] = el.pk1_stiffness_block(a, b, full[None], w, storage="t4")
                total[i, k] = add(seed, a, b, full[None], w, storage)
            else:
                blocks[i, k] = el.stiffness_block(a, b, small[None], w, "voigt_gamma")

    @ti.kernel
    def columns(w: dt, storage: ti.template()):
        for b in range(4):
            H = ti.Matrix.zero(dt, 9, 3)
            if ti.static(storage == "flat81"):
                H = el.pk1_stiffness_column(G[b], flat[None], w)
            else:
                H = el.pk1_stiffness_column(G[b], full[None], w, storage="t4")
            for a in range(4):
                blocks[a, b] = el.pk1_stiffness_block_from_column(G[a], H)
                total[a, b] = el.pk1_stiffness_block_accumulate_from_column(ti.Matrix.identity(dt, 3), G[a], H)

    def evaluate(kernel, w, storage):
        blocks.fill(np.nan)
        total.fill(np.nan)
        kernel(w, storage)
        return blocks.to_numpy()

    for case in cases("pk1"):
        g = np.asarray(case["gradients"], dtype=fp)
        A = np.asarray(case["t4"], dtype=fp)
        w = float(case["weight"])
        G.from_numpy(g)
        flat.from_numpy(np.asarray(case["flat81"], dtype=fp))
        full.from_numpy(A)
        # Each column is the flattened deformation increment of a unit nodal DOF.
        H = np.column_stack([np.outer(e, grad).ravel() for grad in g for e in np.eye(3)])
        dense = (w*H.T @ A @ H).reshape(4, 3, 4, 3).transpose(0, 2, 1, 3)
        expected = np.asarray(case["expected"]).reshape(4, 3, 4, 3).transpose(0, 2, 1, 3)
        operands = [g, A, w]
        for storage in ("flat81", "t4"):
            K = evaluate(assemble, w, storage)
            check(dt, K, expected, operands)
            check(dt, K, dense, operands)
            check(dt, total.to_numpy(), dense + np.eye(3), operands + [1])
            column_K = evaluate(columns, w, storage)
            check(dt, column_K, expected, operands)
            check(dt, column_K, dense, operands)
            check(dt, column_K, K, operands)
            check(dt, total.to_numpy(), dense + np.eye(3), operands + [1])
            check(dt, K.sum(axis=1), np.zeros((4, 3, 3)), operands)
            transpose = K.transpose(1, 0, 3, 2)
            if case["family"] == "major":
                check(dt, transpose, expected, operands)
            else:
                assert np.max(np.abs(K - transpose)) > 100*np.finfo(fp).eps
        if case["family"] == "minor":
            small.from_numpy(np.asarray(case["voigt_gamma"], dtype=fp))
            check(dt, evaluate(assemble, w, "voigt_gamma"), K, operands)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_pk1(dtype):
    _pairs(dtype)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_pk1_fast(dtype):
    _pairs(dtype)


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("fault", ["storage", "flat", "matrix", "a", "b", "mixed", "weight", "K", "missing"])
def test_invalid_pk1(fault):
    na = 2 if fault == "a" else 3
    nb = 2 if fault == "b" else 3
    nk = 2 if fault == "K" else 3
    dtype = ti.f64 if fault == "mixed" else ti.f32

    @ti.kernel
    def bad():
        a = ti.Vector.zero(ti.f32, na)
        b = ti.Vector.zero(dtype, nb)
        A = ti.Vector.zero(ti.f32, 81)
        if ti.static(fault == "storage"):
            el.pk1_stiffness_block(a, b, A, 1.0, "mandel")
        elif ti.static(fault == "flat"):
            el.pk1_stiffness_block(a, b, ti.Vector.zero(ti.f32, 80), 1.0)
        elif ti.static(fault == "matrix"):
            el.pk1_stiffness_block(a, b, ti.Matrix.identity(ti.f32, 6), 1.0, "t4")
        elif ti.static(fault == "weight"):
            el.pk1_stiffness_block(a, b, A, a)
        elif ti.static(fault == "missing"):
            el.pk1_stiffness_block_accumulate(None, a, b, A, 1.0)
        else:
            el.pk1_stiffness_block_accumulate(ti.Matrix.identity(ti.f32, nk), a, b, A, 1.0)

    with pytest.raises(ti.TaichiTypeError, match="pk1_stiffness_block"):
        bad()


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("fault", ["shape", "storage", "mixed", "missing", "seed"])
def test_invalid_column(fault):
    dtype = ti.f64 if fault == "mixed" else ti.f32

    @ti.kernel
    def bad():
        a = ti.Vector.zero(ti.f32, 3)
        H = ti.Matrix.zero(dtype, 9, 3)
        if ti.static(fault == "shape"):
            el.pk1_stiffness_block_from_column(a, H.transpose())
        elif ti.static(fault == "storage"):
            el.pk1_stiffness_column(a, ti.Vector.zero(ti.f32, 81), 1.0, "mandel")
        elif ti.static(fault == "missing"):
            el.pk1_stiffness_block_accumulate_from_column(None, a, H)
        elif ti.static(fault == "seed"):
            el.pk1_stiffness_block_accumulate_from_column(H, a, H)
        else:
            el.pk1_stiffness_block_from_column(a, H)

    with pytest.raises(ti.TaichiTypeError, match="pk1_stiffness"):
        bad()
