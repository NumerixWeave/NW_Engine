# Copyright 2026 Shmuel Osovski. Licensed under the Apache License, Version 2.0.
"""Local tensor operations against exact rational inputs."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import tensors as t
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check, field


def _evaluate(dtype, case):
    q, ref = case["inputs"], case["expected"]
    a, n, M, F, Q, C, x, g, V, w, sigma = [
        field(dtype, q[key]) for key in "a n M F Q C x g V w sigma".split()
    ]
    pullback = "stress" in ref
    outputs = {key: field(dtype, np.zeros(np.shape(value))) for key, value in ref.items()}

    @ti.kernel
    def evaluate():
        outputs["sym_outer"][None] = t.sym_outer(a[None], n[None])
        outputs["jump_basis"][None] = t.jump_basis(n[None])
        outputs["axial"][None] = t.axial(M[None])
        outputs["hat"][None] = t.hat(a[None])
        outputs["cofactor"][None] = t.cofactor(F[None])
        outputs["congruence"][None] = t.congruence(M[None], Q[None])
        outputs["mandel"][None] = t.tensor4_transform(C[None], Q[None], "mandel")
        outputs["voigt_average_bulk_modulus"][None] = t.voigt_average_bulk_modulus(C[None])
        outputs["low_rank_update_apply"][None] = t.low_rank_update_apply(C[None], x[None], g[None], V[None], w[None])
        if ti.static(pullback):
            inv = F[None].inverse()
            jac = F[None].determinant()
            outputs["stress"][None] = jac * t.congruence(sigma[None], inv)
            outputs["tangent"][None] = jac * t.tensor4_transform(C[None], inv, "mandel")

    evaluate()
    operands = {
        "sym_outer": "a n",
        "jump_basis": "n",
        "axial": "M",
        "hat": "a",
        "cofactor": "F",
        "congruence": "M Q",
        "mandel": "C Q",
        "voigt_average_bulk_modulus": "C",
        "low_rank_update_apply": "C x g V w",
        "stress": "F sigma",
        "tangent": "F C",
    }
    for key, value in ref.items():
        check(dtype, outputs[key][None], value, [q[arg] for arg in operands[key].split()])


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("case", cases("tensor_actions"), ids=lambda c: c["family"])
def test_actions_precise(dtype, case):
    _evaluate(dtype, case)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("case", cases("tensor_actions"), ids=lambda c: c["family"])
def test_actions_fast(dtype, case):
    _evaluate(dtype, case)


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("name", [
    "sym_outer",
    "jump_basis",
    "axial",
    "hat",
    "cofactor",
    "voigt_average_bulk_modulus",
    "congruence",
    "low_rank_update_apply",
])
def test_invalid_shape(name):
    @ti.kernel
    def invalid():
        bad = ti.Vector.zero(ti.f32, 2)
        if ti.static(name == "sym_outer"):
            t.sym_outer(bad, bad)
        elif ti.static(name == "jump_basis"):
            t.jump_basis(bad)
        elif ti.static(name == "axial"):
            t.axial(bad)
        elif ti.static(name == "hat"):
            t.hat(bad)
        elif ti.static(name == "cofactor"):
            t.cofactor(bad)
        elif ti.static(name == "voigt_average_bulk_modulus"):
            t.voigt_average_bulk_modulus(bad)
        elif ti.static(name == "congruence"):
            t.congruence(bad, bad)
        elif ti.static(name == "low_rank_update_apply"):
            t.low_rank_update_apply(bad, bad, bad, bad, bad)

    with pytest.raises(ti.TaichiTypeError, match=name):
        invalid()


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_native_column_count():
    """More than six columns have no native body: an error for native=True, the inline form for "auto"."""
    out = ti.Vector.field(6, ti.f32, shape=())

    def kernel(native):
        @ti.kernel
        def run():
            out[None] = t.low_rank_update_apply(
                ti.Matrix.identity(ti.f32, 6), ti.Vector.one(ti.f32, 6), 1, ti.Matrix.one(ti.f32, 6, 7),
                ti.Vector.one(ti.f32, 7), native=native)

        return run

    kernel("auto")()
    # I x + sum over the 7 columns of ones of 1 (1 . x) = 1 + 42.
    np.testing.assert_array_equal(out.to_numpy(), np.full(6, 43, np.float32))
    with pytest.raises(ti.TaichiTypeError, match="1 to 6 columns, got 7"):
        kernel(True)()
    # The value of the keyword is checked for every number of columns.
    with pytest.raises(ti.TaichiTypeError, match="native must be"):
        kernel("on")()


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_weight_count():
    @ti.kernel
    def invalid():
        t.low_rank_update_apply(ti.Matrix.identity(ti.f32, 6), ti.Vector.zero(ti.f32, 6),
                              1, ti.Matrix.zero(ti.f32, 6, 2), ti.Vector.zero(ti.f32, 3))

    with pytest.raises(ti.TaichiTypeError, match="low_rank_update_apply"):
        invalid()


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_runtime_ndarray_values(dtype):
    mat = ti.types.matrix(3, 3, dtype)
    src = ti.Matrix.ndarray(3, 3, dtype, shape=1)
    result = ti.Matrix.ndarray(3, 3, dtype, shape=1)

    @ti.kernel
    def transform(data: ti.types.ndarray(dtype=mat), out: ti.types.ndarray(dtype=mat)):
        for i in data:
            out[i] = t.hat(t.axial(data[i]))

    fp = np.float32 if dtype == ti.f32 else np.float64
    for sign in (1, -1):
        value = sign * np.arange(9, dtype=fp).reshape(3, 3)
        src.from_numpy(value[None, :, :])
        transform(src, result)
        check(dtype, result.to_numpy()[0], (value - value.T) / 2, [value])


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_mixed_precision():
    @ti.kernel
    def invalid():
        t.congruence(ti.Matrix.identity(ti.f32, 3), ti.Matrix.identity(ti.f64, 3))

    with pytest.raises(ti.TaichiTypeError, match="mix element types"):
        invalid()


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("case, message", [
    ("normal", "n must"),
    ("normal_dtype", "mix element types"),
    ("transform", "Q must"),
    ("mandel", "tensor4_transform"),
    ("integer", "supports f32 and f64"),
    ("x", "x must"),
    ("x_dtype", "mix element types"),
    ("g_tensor", "g must"),
    ("g_bool", "g must"),
    ("g_dtype", "mix element types"),
    ("w_scalar", "w must"),
    ("w_matrix", "w must"),
    ("w_integer", "supports f32 and f64"),
    ("w_dtype", "mix element types"),
    ("V_dtype", "mix element types"),
    ("V_rows", "V must"),
])
def test_operand_validation(case, message):
    @ti.kernel
    def invalid():
        a = ti.Vector.zero(ti.f32, 3)
        Q = ti.Matrix.identity(ti.f32, 3)
        C = ti.Matrix.identity(ti.f32, 6)
        x = ti.Vector.zero(ti.f32, 6)
        V = ti.Matrix.zero(ti.f32, 6, 3)
        g = ti.cast(1, ti.f32)
        if ti.static(case == "normal"):
            t.sym_outer(a, x)
        elif ti.static(case == "normal_dtype"):
            t.sym_outer(a, ti.Vector.zero(ti.f64, 3))
        elif ti.static(case == "transform"):
            t.congruence(Q, C)
        elif ti.static(case == "mandel"):
            t.congruence(C, Q)
        elif ti.static(case == "integer"):
            t.hat(ti.Vector.zero(ti.i32, 3))
        elif ti.static(case == "x"):
            t.low_rank_update_apply(C, a, g, V, a)
        elif ti.static(case == "x_dtype"):
            t.low_rank_update_apply(C, ti.Vector.zero(ti.f64, 6), g, V, a)
        elif ti.static(case == "g_tensor"):
            t.low_rank_update_apply(C, x, a, V, a)
        elif ti.static(case == "g_bool"):
            t.low_rank_update_apply(C, x, ti.static(True), V, a)
        elif ti.static(case == "g_dtype"):
            t.low_rank_update_apply(C, x, ti.cast(1, ti.f64), V, a)
        elif ti.static(case == "w_scalar"):
            t.low_rank_update_apply(C, x, g, V, g)
        elif ti.static(case == "w_matrix"):
            t.low_rank_update_apply(C, x, g, V, Q)
        elif ti.static(case == "w_integer"):
            t.low_rank_update_apply(C, x, g, V, ti.Vector.zero(ti.i32, 3))
        elif ti.static(case == "w_dtype"):
            t.low_rank_update_apply(C, x, g, V, ti.Vector.zero(ti.f64, 3))
        elif ti.static(case == "V_dtype"):
            t.low_rank_update_apply(C, x, g, ti.Matrix.zero(ti.f64, 6, 3), a)
        elif ti.static(case == "V_rows"):
            t.low_rank_update_apply(C, x, g, Q, a)

    with pytest.raises(ti.TaichiTypeError, match=message):
        invalid()


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_python_scale(dtype):
    out = ti.Vector.field(6, dtype, shape=())

    @ti.kernel
    def evaluate():
        C = ti.Matrix.identity(dtype, 6)
        x = ti.Vector([1, 2, 3, 4, 5, 6], dt=dtype)
        w = ti.Vector.zero(dtype, 6)
        out[None] = t.low_rank_update_apply(C, x, ti.static(0.375), C, w)

    evaluate()
    x = np.arange(1, 7)
    check(dtype, out[None], 0.375 * x, [x])
