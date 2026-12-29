import numpy as np
import pytest
import taichi as ti
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check, field


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("case", cases("condense_tangent"), ids=lambda c: c["family"])
def test_schur(dtype, case):
    q, expected = case["inputs"], case["expected"]
    A, B, J, D = [field(dtype, q[name]) for name in ("A", "B", "J", "D")]
    v = field(dtype, q["v"], vector=True)
    m = len(q["A"])
    tangent = ti.Matrix.field(m, m, dtype, shape=())
    action = ti.Vector.field(m, dtype, shape=())
    statuses = ti.Vector.field(2, ti.i32, shape=())

    @ti.kernel
    def run():
        factor = ti.nw.solvers.lu_factor(J[None])
        C, s = ti.nw.solvers.condense_tangent(A[None], B[None], factor, D[None])
        y, t = ti.nw.solvers.condense_tangent_apply(A[None], B[None], factor, D[None], v[None])
        tangent[None], action[None], statuses[None] = C, y, ti.Vector([s, t])

    run()
    assert statuses.to_numpy().tolist() == [ti.nw.solvers.STATUS_OK] * 2
    check(dtype, tangent.to_numpy(), expected["C"], [q[k] for k in ("A", "B", "J", "D")])
    check(dtype, action.to_numpy(), np.ravel(expected["action"]), q.values())


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("polish", [False, True])
@pytest.mark.parametrize("case", cases("condense_tangent"), ids=lambda c: c["family"])
def test_newton_tangent_schur(dtype, polish, case):
    """R(x) = J x at its root, so the first pass is the converged one."""
    q, expected = case["inputs"], case["expected"]
    A, B, J, D = [field(dtype, q[name]) for name in ("A", "B", "J", "D")]
    m, n = len(q["A"]), len(q["J"])
    tangent = ti.Matrix.field(m, m, dtype, shape=())
    root = ti.Vector.field(n, dtype, shape=())
    codes = ti.Vector.field(3, ti.i32, shape=())

    @ti.func
    def residual(x, params: ti.template()):
        return J[None] @ x

    @ti.func
    def jacobian(x, params: ti.template()):
        return J[None]

    @ti.func
    def blocks(x, params: ti.template()):
        return A[None], B[None], D[None]

    @ti.kernel
    def run():
        x, _, s, k, C, t = ti.nw.solvers.local_newton_tangent(
            ti.Vector.zero(dtype, n), 0, residual, jacobian, blocks, tol=0.0, max_iter=1,
            polish=polish, tangent_shape=(m, m))
        root[None], tangent[None], codes[None] = x, C, ti.Vector([s, t, k])

    run()
    assert codes.to_numpy().tolist() == [ti.nw.solvers.STATUS_OK] * 2 + [0]
    assert not root.to_numpy().any()
    check(dtype, tangent.to_numpy(), expected["C"], [q[k] for k in ("A", "B", "J", "D")])


def polynomial_law(n, bounded, dtype):
    if n > 1:
        @ti.func
        def residual(x, root: ti.template()):
            z = x-root
            r = x-root
            for i in ti.static(range(1, n)):
                r[i] += z[i-1]*z[i-1]
            return r

        @ti.func
        def jacobian(x, root: ti.template()):
            J = ti.Matrix.identity(dtype, n)
            for i in ti.static(range(1, n)):
                J[i, i-1] = 2*(x[i-1]-root[i-1])
            return J
    elif bounded:
        @ti.func
        def residual(x, root: ti.template()):
            return (x-root)*(1+root*x*ti.cast(0.5, dtype))

        @ti.func
        def jacobian(x, root: ti.template()):
            return ti.cast(0.5, dtype)+root*x
    else:
        @ti.func
        def residual(x, root: ti.template()):
            return x*x*x-root

        @ti.func
        def jacobian(x, root: ti.template()):
            return 3*x*x
    return residual, jacobian


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("linear_solve", ["pivoted", "row_scaled"])
@pytest.mark.parametrize("case", cases("local_newton"), ids=lambda c: c["family"])
def test_newton(dtype, linear_solve, case):
    q, expected = case["inputs"], case["expected"]
    n = len(q["seed"])
    def point(value):
        return field(dtype, value[0][0] if n == 1 else value, vector=n > 1)

    seed, root = point(q["seed"]), point(case["root"])
    tol, lower, upper = float(q["tol"]), q["lower"], q["upper"]
    residual, jacobian = polynomial_law(n, lower is not None or upper is not None, dtype)
    x = ti.field(dtype, shape=()) if n == 1 else ti.Vector.field(n, dtype, shape=())
    rho = ti.field(dtype, shape=())
    iters = ti.field(ti.i32, shape=())

    @ti.kernel
    def run() -> ti.i32:
        value, norm, status, k = ti.nw.solvers.local_newton(
            seed[None], root[None], residual, jacobian, tol=tol, max_iter=12, lower=lower, upper=upper,
            linear_solve=linear_solve)
        x[None], rho[None], iters[None] = value, norm, k
        return status

    assert run() == expected["status"]
    assert iters[None] == expected["iters"]
    operands = [*q.values(), case["root"]]
    check(dtype, np.ravel(x.to_numpy()), np.ravel(expected["x"]), operands)
    check(dtype, rho[None], expected["rho"], operands)
