"""Reusable material columns for a linear tetrahedron."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import elements as el
from tests import test_utils
from tests.python.nw_mechanics_oracle import check


def _strain_operator(g, F):
    return np.array([g[i]*F[:, i] for i in range(3)] +
                    [g[i]*F[:, j] + g[j]*F[:, i] for i, j in ((0, 1), (0, 2), (1, 2))])


def _stress(F):
    E = (F.T @ F - np.eye(3))/2
    return 2*np.trace(E)*np.eye(3) + 6*E


def _force_derivative(g, F, w):
    def force(A):
        return w*g @ (A @ _stress(A)).T

    result = np.empty((4, 4, 3, 3))
    for b in range(4):
        for k in range(3):
            dF = np.outer(np.eye(3)[k], g[b])

            def difference(h):
                return (force(F+h*dF) - force(F-h*dF))/(2*h)

            # The force is cubic. Two dyadic steps cancel the quadratic error.
            result[:, b, :, k] = (4*difference(1/32) - difference(1/16))/3
    return result


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_material_columns(dtype):
    fp = np.float64 if dtype == ti.f64 else np.float32
    gradients = ti.Vector.field(3, dtype, shape=4)
    tangent = ti.Matrix.field(6, 6, dtype, shape=())
    deformation = ti.Matrix.field(3, 3, dtype, shape=())
    blocks, sums, direct = [ti.Matrix.field(3, 3, dtype, shape=(4, 4)) for _ in range(3)]

    @ti.kernel
    def assemble(w: dtype, storage: ti.template(), finite: ti.template()):
        for b in range(4):
            gb, C, F = gradients[b], tangent[None], deformation[None]
            H = ti.Matrix.zero(dtype, 6, 3)
            if ti.static(finite):
                H = el.stiffness_column(gb, C, w, storage, F=F)
            else:
                H = el.stiffness_column(gb, C, w, storage)
            for a in range(4):
                ga = gradients[a]
                seed = ti.Matrix.identity(dtype, 3)
                if ti.static(finite):
                    K = el.stiffness_block_from_column(ga, H, F=F)
                    sums[a, b] = el.stiffness_block_accumulate_from_column(seed, ga, H, F=F)
                    blocks[a, b] = K
                else:
                    K = el.stiffness_block_from_column(ga, H)
                    sums[a, b] = el.stiffness_block_accumulate_from_column(seed, ga, H)
                    blocks[a, b] = K
                    direct[a, b] = el.stiffness_block(ga, gb, C, w, storage)

    g = np.vstack((-np.ones(3), np.eye(3)))
    F = np.array([[5, 2, -1], [0, 3, 1], [1, 0, 4]])/4
    w = 0.25
    gradients.from_numpy(g.astype(fp))
    deformation[None] = F.tolist()
    iso = np.diag([6., 6., 6., 3., 3., 3.])
    iso[:3, :3] += 2
    geometric = w*(g @ _stress(F) @ g.T)[:, :, None, None]*np.eye(3)
    derivative = _force_derivative(g, F, w)
    scale = np.sqrt([1, 1, 1, 2, 2, 2])
    for C in (iso, np.arange(36).reshape(6, 6)/8):
        for storage, encoded in (("mandel", C*np.outer(scale, scale)),
                                 ("voigt", C*[1, 1, 1, 2, 2, 2]), ("voigt_gamma", C)):
            tangent[None] = encoded.astype(fp).tolist()
            for finite in (False, True):
                assemble(w, storage, finite)
                K = blocks.to_numpy()
                B = [_strain_operator(x, F if finite else np.eye(3)) for x in g]
                expected = np.array([[w*A.T @ C @ D for D in B] for A in B])
                operands = [g, encoded, w, F]
                check(dtype, K, expected, operands)
                check(dtype, sums.to_numpy(), expected + np.eye(3), operands)
                if not finite:
                    check(dtype, K, direct.to_numpy(), operands)
                if C is iso:
                    check(dtype, K, K.transpose(1, 0, 3, 2), operands)
                    if finite:
                        check(dtype, K + geometric, derivative, operands)



@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("op", ["column", "block", "accumulate"])
@pytest.mark.parametrize("fault", ["shape", "mixed", "F_shape", "F_dtype"])
def test_invalid_material_column(op, fault):
    dtype = ti.f64 if fault == "mixed" else ti.f32
    fdtype = ti.f64 if fault == "F_dtype" else ti.f32
    size = 2 if fault == "F_shape" else 3
    rows = 5 if fault == "shape" else 6

    @ti.kernel
    def bad():
        g = ti.Vector.zero(ti.f32, 3)
        F = ti.Matrix.identity(fdtype, size)
        if ti.static(op == "column"):
            el.stiffness_column(g, ti.Matrix.zero(dtype, rows, 6), 1.0, F=F)
        elif ti.static(op == "block"):
            el.stiffness_block_from_column(g, ti.Matrix.zero(dtype, rows, 3), F=F)
        else:
            K = ti.Matrix.zero(ti.f32, 3, 3)
            el.stiffness_block_accumulate_from_column(K, g, ti.Matrix.zero(dtype, rows, 3), F=F)

    with pytest.raises(ti.TaichiTypeError, match="stiffness_"):
        bad()


@test_utils.test(arch=ti.cpu)
def test_invalid_material_column_storage():
    @ti.kernel
    def bad():
        el.stiffness_column(ti.Vector.zero(ti.f32, 3), ti.Matrix.zero(ti.f32, 6, 6), 1.0, "unknown")

    with pytest.raises(ti.TaichiTypeError, match="stiffness_column"):
        bad()
