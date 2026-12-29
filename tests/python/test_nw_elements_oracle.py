import numpy as np
import pytest
import taichi as ti
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check, field


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("case", cases("elements"), ids=lambda c: c["kind"]+"-"+c["family"])
def test_element(dtype, case):
    q, expected = case["inputs"], case["expected"]
    X, ref = field(dtype, q["X"]), field(dtype, q["ref"])
    n = len(q["X"])
    physical = ti.Matrix.field(n, 3, dtype, shape=())
    det = ti.field(dtype, shape=())

    @ti.kernel
    def geometry() -> ti.i32:
        det[None], physical[None], code = ti.nw.elements.isoparametric_map(X[None], ref[None])
        return code

    assert geometry() == expected["status"]
    if expected["status"]:
        return
    check(dtype, det[None], expected["det"], (q["X"], q["ref"]))
    # Inversion amplifies perturbations by kappa_inf(J) on the nearly coplanar map.
    condition = case["condition"] if case["family"] == "near_degenerate" else 1
    check(dtype, physical.to_numpy(), expected["physical"], (q["X"], q["ref"]), condition)
    check(dtype, physical.to_numpy() @ np.asarray(expected["J"], dtype=float),
          q["ref"], (expected["physical"], expected["J"]))
    # Feed each assembly primitive the rounded reference gradients independently of map error.
    physical[None] = np.asarray(expected["physical"], dtype=float).tolist()
    nodal = ti.Vector.field(3, dtype, shape=n)
    scattered = ti.Vector.field(3, dtype, shape=n)
    conn = ti.field(ti.i32, shape=(1, n))
    conn.from_numpy(np.array([case["conn"]], dtype=np.int32))
    for i, row in enumerate(q["values"]):
        nodal[i] = scattered[i] = list(map(float, row))
    stress, volume = field(dtype, q["stress"]), field(dtype, q["volume"])
    local, force = [ti.Matrix.field(n, 3, dtype, shape=()) for _ in range(2)]
    grad = ti.Matrix.field(3, 3, dtype, shape=())

    @ti.kernel
    def assemble():
        v = ti.nw.elements.element_gather(nodal, conn, 0, n)
        local[None] = v
        grad[None] = ti.nw.elements.element_gather_grad(v, physical[None])
        load = ti.nw.elements.element_force_accumulate(v, stress[None], physical[None], volume[None])
        force[None] = load
        ti.nw.elements.element_force_scatter(scattered, load, conn, 0)

    assemble()
    check(dtype, local.to_numpy(), expected["local"], [q["values"]])
    check(dtype, grad.to_numpy(), expected["grad"], (expected["local"], expected["physical"]))
    check(dtype, force.to_numpy(), expected["force"], (expected["local"], expected["physical"], q["stress"], q["volume"]))
    check(dtype, scattered.to_numpy(), expected["scattered"], (q["values"], expected["force"]))


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_scalar_element(dtype):
    case = next(c for c in cases("elements") if c["kind"] == "tet10" and c["family"] == "distorted")
    q, expected = case["inputs"], case["expected"]
    n = len(q["X"])
    conn = ti.field(ti.i32, shape=(1, n))
    conn.from_numpy(np.array([case["conn"]], dtype=np.int32))
    nodal, scattered = [ti.field(dtype, shape=n) for _ in range(2)]
    for i, row in enumerate(q["values"]):
        nodal[i] = scattered[i] = float(row[0])
    physical = field(dtype, expected["physical"])
    flux, volume = field(dtype, q["stress"][0]), field(dtype, q["volume"])
    local, force = [ti.Vector.field(n, dtype, shape=()) for _ in range(2)]
    gradient = ti.Vector.field(3, dtype, shape=())

    @ti.kernel
    def assemble():
        v = ti.nw.elements.element_gather(nodal, conn, 0, n)
        local[None] = v
        gradient[None] = ti.nw.elements.element_gather_grad(v, physical[None])
        load = ti.nw.elements.element_force_accumulate(v, flux[None], physical[None], volume[None])
        force[None] = load
        ti.nw.elements.element_force_scatter(scattered, load, conn, 0)

    assemble()
    values = np.asarray(q["values"])[:, 0]
    loads = np.asarray(expected["force"])[:, 0]
    check(dtype, local.to_numpy(), np.asarray(expected["local"])[:, 0], [values])
    check(dtype, gradient.to_numpy(), expected["grad"][0], [values, expected["physical"]])
    check(dtype, force.to_numpy(), loads, [values, expected["physical"], q["stress"][0], q["volume"]])
    check(dtype, scattered.to_numpy(), np.asarray(expected["scattered"])[:, 0], [values, loads])
