# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The whole first Piola tangent of a law given by its PK2 stress and material tangent.

The reference values are exact derivatives of ``P(F) = F S(E(F))``. They hold a
case of a turned orthotropic law and one with no symmetry in ``C`` or ``S``.
"""

import numpy as np
import pytest

import taichi as ti
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check, field

k = ti.nw.kinematics
CASES = cases("pk1_tangent")
IDS = [f"{case['family']}-{case['layout']}" for case in CASES]


def _run(dtype, F, S, C, native):
    """The tangent as t4, as flat81 and from a flat81 ``C``, and the action on the nine unit directions."""
    F, S, C = [field(dtype, value) for value in (F, S, C)]
    paired, action = [ti.Matrix.field(9, 9, dtype, shape=()) for _ in range(2)]
    flat = ti.Vector.field(81, dtype, shape=())
    square = C.n == 9
    from_flat = ti.Vector.field(81, dtype, shape=()) if square else flat

    @ti.kernel
    def run():
        flat[None] = k.pk2_to_pk1_tangent(F[None], S[None], C[None], native=native)
        paired[None] = k.pk2_to_pk1_tangent(F[None], S[None], C[None], storage="t4", native=native)
        if ti.static(square):
            c = ti.nw.tensors.t4_to_flat81(C[None])
            from_flat[None] = k.pk2_to_pk1_tangent(F[None], S[None], c, native=native)
        for b in range(9):
            G = ti.Matrix.zero(dtype, 3, 3)
            G[b // 3, b % 3] = 1
            dP, status = ti.nw.tensors.two_point_tangent_apply(F[None], S[None], C[None], G)
            for i, j in ti.static(ti.ndrange(3, 3)):
                action[None][3 * i + j, b] = dP[i, j]

    run()
    return [paired.to_numpy(), flat.to_numpy().reshape(9, 9), from_flat.to_numpy().reshape(9, 9), action.to_numpy()]


def _oracle(dtype, case, native):
    q = case["inputs"]
    results = _run(dtype, q["F"], q["S"], q["C"], native)
    for result in results:
        check(dtype, result, case["expected"], q.values())
    return results


@pytest.mark.parametrize("native", [False, True, "auto"])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("case", CASES, ids=IDS)
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_exact_derivative(case, dtype, native):
    paired, flat, from_flat, _ = _oracle(dtype, case, native)
    np.testing.assert_array_equal(flat, paired)
    np.testing.assert_array_equal(from_flat, paired)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("case", CASES, ids=IDS)
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
def test_exact_derivative_fast(case, dtype, native):
    _oracle(dtype, case, native)


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("family", ["orthotropic", "unsymmetric"])
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_pullback_returns_the_law(family, dtype):
    """``pk1_to_pk2_pullback`` returns ``S`` and ``C``, with the last two indices of ``C`` symmetrised."""
    (q,) = [c["inputs"] for c in CASES if c["family"] == family and c["layout"] == "full"]
    F, S, C = [field(dtype, q[key]) for key in ("F", "S", "C")]
    stress, law = ti.Matrix.field(3, 3, dtype, shape=()), ti.Matrix.field(9, 9, dtype, shape=())

    @ti.kernel
    def run() -> ti.i32:
        A = k.pk2_to_pk1_tangent(F[None], S[None], C[None], storage="t4")
        stress[None], law[None], status = k.pk1_to_pk2_pullback(F[None] @ S[None], A, F[None])
        return status

    assert run() == 0
    C = np.array(q["C"], dtype=float)
    symmetrised = 0.5 * (C + C.reshape(9, 3, 3).swapaxes(1, 2).reshape(9, 9))
    assert np.array_equal(symmetrised, C) == (family == "orthotropic")
    check(dtype, stress.to_numpy(), np.array(q["S"], dtype=float), q.values())
    check(dtype, law.to_numpy(), symmetrised, q.values())


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_central_differences_of_a_law():
    """A St. Venant-Kirchhoff law with an orthotropic ``C``, against differences of its PK1 stress."""
    (q,) = [c["inputs"] for c in CASES if c["family"] == "orthotropic" and c["layout"] == "full"]
    F, C = np.array(q["F"], dtype=float), np.array(q["C"], dtype=float)

    def stress(X):
        return (C @ (0.5 * (X.T @ X - np.eye(3))).reshape(9)).reshape(3, 3)

    h, differences = 1e-5, np.zeros((9, 9))
    for b in range(9):
        step = h * np.eye(9)[b].reshape(3, 3)
        differences[:, b] = ((F + step) @ stress(F + step) - (F - step) @ stress(F - step)).reshape(9) / (2 * h)
    paired = _run(ti.f64, F, stress(F), C, False)[0]
    np.testing.assert_allclose(paired, differences, rtol=0, atol=1e-8)


@pytest.mark.parametrize("wrong", ["storage", "shape", "dtype"])
@test_utils.test(arch=[ti.cpu])
def test_refuses(wrong):
    storage = "t4_9" if wrong == "storage" else "t4"
    size = 3 if wrong == "shape" else 6
    other = ti.f64 if wrong == "dtype" else ti.f32

    @ti.kernel
    def bad():
        I, S, C = ti.Matrix.identity(ti.f32, 3), ti.Matrix.identity(other, 3), ti.Matrix.identity(ti.f32, size)
        A = k.pk2_to_pk1_tangent(I, S, C, storage=storage)

    with pytest.raises(ti.TaichiCompilationError, match="pk2_to_pk1_tangent"):
        bad()
