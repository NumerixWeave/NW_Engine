import numpy as np
import pytest
import taichi as ti
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check, field


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("case", cases("two_point_tangent"), ids=lambda c: c["family"]+"-"+c["layout"])
def test_two_point(dtype, case):
    tensors = ti.nw.tensors
    q = case["inputs"]
    F, S, G = [field(dtype, q[k]) for k in ("F", "S", "G")]
    result = ti.Matrix.field(3, 3, dtype, shape=())
    if case["layout"] == "isotropic":
        lam, mu = field(dtype, q["lam"]), field(dtype, q["mu"])

        @ti.kernel
        def run() -> ti.i32:
            result[None], code = tensors.two_point_tangent_apply_isotropic(
                F[None], S[None], lam[None], mu[None], G[None])
            return code
    else:
        storage = tensors.T4 if case["layout"] == "full" else tensors.T4_6
        C = storage(dtype).field(shape=())
        C[None] = np.asarray(q["C"], dtype=float).tolist()

        @ti.kernel
        def run() -> ti.i32:
            result[None], code = tensors.two_point_tangent_apply(F[None], S[None], C[None], G[None])
            return code

    assert run() == tensors.STATUS_OK
    check(dtype, result.to_numpy(), case["expected"], q.values())
