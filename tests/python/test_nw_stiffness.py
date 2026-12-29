"""Pointwise node pairs against dense engineering-strain assembly."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import elements as el
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check


def _blocks(dt):
    fp = np.float64 if dt == ti.f64 else np.float32
    gradients = ti.Vector.field(3, dt, shape=8)
    tangent = ti.Matrix.field(6, 6, dt, shape=())
    stress = ti.Matrix.field(3, 3, dt, shape=())
    blocks, total, geometric = [ti.Matrix.field(3, 3, dt, shape=(8, 8)) for _ in range(3)]

    @ti.func
    def add(K, a, b, w, storage: ti.template()):
        return el.stiffness_block_accumulate(K, a, b, tangent[None], w, storage)

    @ti.kernel
    def assemble(n: ti.i32, w: dt, storage: ti.template()):
        for i, k in ti.ndrange(n, n):
            a, b = gradients[i], gradients[k]
            K = el.stiffness_block(a, b, tangent[None], w, storage)
            blocks[i, k] = K
            total[i, k] = add(K, a, b, w, storage)
            geometric[i, k] = el.geometric_stiffness_block(a, b, stress[None], w)

    for case in cases("stiffness"):
        g = np.asarray(case["gradients"], dtype=fp)
        n = len(g)
        gradients.from_numpy(np.pad(g, ((0, 8-n), (0, 0))))
        stress[None] = np.asarray(case["sigma"], dtype=fp).tolist()
        expected = np.asarray(case["material"]).reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
        for storage in ("mandel", "voigt", "voigt_gamma"):
            tangent[None] = np.asarray(case[storage], dtype=fp).tolist()
            assemble(n, float(case["weight"]), storage)
            K = blocks.to_numpy()[:n, :n]
            operands = [g, case[storage], case["weight"]]
            check(dt, K, expected, operands)
            check(dt, total.to_numpy()[:n, :n]/2, expected, operands)
            check(dt, K.sum(axis=1), np.zeros((n, 3, 3)), operands)
            transpose = K.transpose(1, 0, 3, 2)
            if case["family"] == "minor":
                assert np.max(np.abs(K-transpose)) > 100*np.finfo(fp).eps
            else:
                check(dt, transpose, expected, operands)
            geo = np.asarray(case["geometric"], dtype=float)[:, :, None, None]*np.eye(3)
            check(dt, geometric.to_numpy()[:n, :n], geo, [g, case["sigma"], case["weight"]])


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_stiffness(dtype):
    _blocks(dtype)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_stiffness_fast(dtype):
    _blocks(dtype)


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("fault", ["a", "b", "C", "K", "missing", "sigma", "storage", "dtype", "weight"])
def test_invalid_stiffness(fault):
    na = 2 if fault == "a" else 3
    nb = 2 if fault == "b" else 3
    nc = 5 if fault == "C" else 6
    nk = 2 if fault == "K" else 3
    dt = ti.f64 if fault == "dtype" else ti.f32

    @ti.kernel
    def reject():
        a = ti.Vector.zero(ti.f32, na)
        b = ti.Vector.zero(dt, nb)
        C = ti.Matrix.identity(ti.f32, nc)
        if ti.static(fault == "sigma"):
            el.geometric_stiffness_block(a, b, C, 1)
        elif ti.static(fault == "missing"):
            el.stiffness_block_accumulate(None, a, b, C, 1)
        elif ti.static(fault == "storage"):
            el.stiffness_block(a, b, C, 1, "engineering")
        elif ti.static(fault == "weight"):
            el.stiffness_block(a, b, C, a)
        else:
            el.stiffness_block_accumulate(ti.Matrix.identity(ti.f32, nk), a, b, C, 1)

    with pytest.raises(ti.TaichiTypeError, match="stiffness_block"):
        reject()
