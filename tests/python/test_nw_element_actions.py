"""Volume and face actions against exact decimal fixtures."""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _native
from taichi.nw import elements as el
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check, field, refill


def _table(dtype, data):
    a = np.asarray(data, dtype=np.float64)
    if a.ndim == 3:
        t = ti.Matrix.field(*a.shape[1:], dtype, shape=len(a))
    else:
        t = ti.field(dtype, shape=a.shape)
    t.from_numpy(a.astype({ti.f32: np.float32, ti.f64: np.float64, ti.i32: np.int32}[dtype]))
    return t


def _volume(dt, group, native):
    c = group[0]
    fp = np.float32 if dt == ti.f32 else np.float64
    X, U = [field(dt, c[k]) for k in ("X", "U")]
    quadratic = c["kind"] in ("tet10", "hex20")
    count = len(c["quadrature"][0])
    corners = field(dt, c["corners"][:count])
    quad = _table(dt, c["quadrature"])
    matrix = ti.types.matrix(len(c["X"]), 3, dt)
    g = ti.Matrix.field(len(c["X"]), 3, dt, shape=())
    mean, length = [ti.field(dt, shape=()) for _ in range(2)]

    @ti.kernel
    def run(D: ti.types.ndarray(dtype=matrix, ndim=1), w: ti.types.ndarray(dtype=dt, ndim=1)) -> ti.i32:
        j, grad, code = el.fbar_dilatation(X[None], U[None], D, w, native=native)
        h, status = el.corner_dilatational_length(corners[None], quad, quadratic)
        mean[None], g[None], length[None] = j, grad, h
        return code | status

    # Array extents are runtime values, so one and two points share a specialization.
    for c in group:
        positions = c["corners"][:count]
        X[None], U[None], corners[None] = [np.asarray(v, dtype=fp).tolist() for v in (c["X"], c["U"], positions)]
        quad.from_numpy(np.asarray(c["quadrature"], dtype=fp))
        D, w = [np.asarray(c[k], dtype=fp) for k in ("D", "w")]
        assert run(D, w) == el.STATUS_OK
        operands = [c[k] for k in ("X", "U", "D", "w")]
        check(dt, mean[None], c["mean"], operands)
        check(dt, g.to_numpy(), c["G"], operands)
        check(dt, length[None], c["corner_dilatational_length"], [positions, c["quadrature"]])
        if c["kind"].startswith("tet") and c["family"] == "distorted":
            # Also constrain the error at the much smaller altitude scale.
            check(dt, length[None], c["corner_dilatational_length"], [c["corner_dilatational_length"]])
        if c["kind"].startswith("hex"):
            flat = np.asarray(positions, dtype=float)
            flat[:, 2] = 0
            corners[None] = flat.tolist()
            assert run(D, w) == el.STATUS_SINGULAR
            assert length[None] == 0
        corners.fill(0)
        assert run(D, w) == el.STATUS_SINGULAR
        assert length[None] == 0


def _actions(dtype, group):
    if "U" in group[0]:
        for native in (False, True):
            _volume(dtype, group, native)
    else:
        _face(dtype, group)


def _face(dt, group):
    c = group[0]
    fp = np.float32 if dt == ti.f32 else np.float64
    n = len(c["X"])
    X, D, N, B, C = [field(dt, c[k]) for k in ("X", "D", "N", "B", "C")]
    R = ti.Matrix.field(3, 3, dt, shape=())
    area = ti.field(dt, shape=())
    jump, direction = [ti.Vector.field(k, dt, shape=()) for k in (3, 2)]
    action = ti.Matrix.field(n, 3, dt, shape=())
    ptr, face, slot, conn = [_table(ti.i32, v) for v in
                             (range(n+1), np.zeros(n), range(n), [range(n)])]
    x, A, w = [_table(dt, v) for v in (c["x"], c["A"], [[1, 2]])]
    mass = ti.field(dt, shape=n)

    @ti.kernel
    def run() -> ti.i32:
        frame, jac, code = el.surface_frame(X[None], D[None])
        j, s, status = el.face_local_jump(X[None], X[None]+B[None], N[None], frame)
        f = el.face_tangent_action(X[None], X[None]+B[None], N[None], C[None])
        R[None], area[None] = frame, jac
        jump[None], direction[None], action[None] = j, s, f
        for i in range(n):
            mass[i] = el.face_mass_apply(i, x, ptr, face, slot, conn, A, w)
        return code*100 + status

    for c in group:
        for operand, key in zip((X, D, N, B, C), ("X", "D", "N", "B", "C")):
            operand[None] = np.asarray(c[key], dtype=fp).tolist()
        x.from_numpy(np.asarray(c["x"], dtype=fp))
        A.from_numpy(np.asarray(c["A"], dtype=fp))
        assert run() == (el.STATUS_SINGULAR if c["family"] == "normal" else el.STATUS_OK)
        check(dt, R.to_numpy(), c["R"], [c["X"], c["D"]])
        check(dt, area[None], c["area"], [c["X"], c["D"]])
        for out, name in ((jump, "face_local_jump"), (direction, "direction"), (action, "face_tangent_action")):
            check(dt, out.to_numpy(), c[name], [c[k] for k in ("X", "B", "N", "C", "R")])
        check(dt, mass.to_numpy(), c["mass"], [c["A"], c["x"], [1, 2]])
        X.fill(0)
        assert run() // 100 == el.STATUS_SINGULAR
        assert not R.to_numpy().any()


def _fixtures(fn):
    fn = pytest.mark.parametrize("dtype", [ti.f32, ti.f64])(fn)
    groups = {}
    for case in cases("element_actions"):
        groups.setdefault(case["kind"], []).append(case)
    return pytest.mark.parametrize("group", list(groups.values()), ids=list(groups))(fn)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@_fixtures
def test_actions(dtype, group):
    _actions(dtype, group)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@_fixtures
def test_actions_fast(dtype, group):
    _actions(dtype, group)


@test_utils.test(arch=ti.cpu)
@pytest.mark.parametrize("op, fault", [
    (op, fault) for op, faults in {
        "cornerlen": "nodes matrix count flag",
        "fbar": "nodes displacement matrix weight count",
        "frame": "nodes derivative dtype",
        "local": "nodes N operator integer mixed",
        "tangent": "nodes N operator integer mixed",
        "mass": "integer rank N weight ptr face slot conn offsets incidence width count",
    }.items() for fault in faults.split()
])
def test_invalid_table(op, fault):
    n = 5 if fault == "nodes" else 4
    dt = ti.i32 if fault == "integer" else ti.f32
    other = ti.f64 if fault in ("displacement", "dtype", "mixed") else dt
    width = 3 if fault == "matrix" else 4
    nq = 2 if fault == "count" else 1
    d = ti.Matrix.field(width, 3, dt, shape=nq)
    w = ti.field(ti.f64 if fault == "weight" else dt, shape=1)
    x = ti.field(dt, shape=(4, 1) if fault == "rank" else 4)
    ptr = ti.field(dt if fault == "ptr" else ti.i32, shape=4 if fault == "offsets" else 5)
    face = ti.field(dt if fault == "face" else ti.i32, shape=4)
    slot = ti.field(dt if fault == "slot" else ti.i32, shape=3 if fault == "incidence" else 4)
    conn = ti.field(dt if fault == "conn" else ti.i32, shape=(1, 4))
    table = ti.field(ti.f64 if fault == "N" else dt, shape=(1, 3 if fault == "width" else 4))
    weights = ti.field(ti.f64 if fault == "weight" else dt, shape=(1, nq))
    quadratic = 1 if fault == 'flag' else False
    size = 3 if fault == "N" else n
    dim = 2 if fault == "operator" else 3
    cols = 3 if fault == "derivative" else 2

    @ti.kernel
    def bad():
        X = ti.Matrix.zero(dt, n, 3)
        if ti.static(op == "frame"):
            el.surface_frame(X, ti.Matrix.zero(other, n, cols))
        elif ti.static(op in ("local", "tangent")):
            R = ti.Matrix.identity(other, dim)
            N = ti.Vector.zero(dt, size)
            if ti.static(op == "local"):
                el.face_local_jump(X, X, N, R)
            else:
                el.face_tangent_action(X, X, N, R)
        elif ti.static(op == "mass"):
            el.face_mass_apply(0, x, ptr, face, slot, conn, table, weights)
        elif ti.static(op == "cornerlen"):
            el.corner_dilatational_length(X, d, quadratic)
        else:
            el.fbar_dilatation(X, ti.Matrix.zero(other, n, 3), d, w)

    with pytest.raises(ti.TaichiTypeError, match="incompatible shape or dtype"):
        bad()


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_matrix_arrays_and_status(dtype, native):
    fp = np.float32 if dtype == ti.f32 else np.float64
    nodes = np.vstack((np.zeros(3), np.eye(3))).astype(fp)
    D = np.vstack((-np.ones(3), np.eye(3))).astype(fp)
    X, U = field(dtype, nodes), field(dtype, nodes*0)
    matrix = ti.types.matrix(4, 3, dtype)

    @ti.kernel
    def run(d: ti.types.ndarray(dtype=matrix, ndim=1), w: ti.types.ndarray(dtype=dtype, ndim=1)) -> ti.i32:
        j, g, code = el.fbar_dilatation(X[None], U[None], d, w, native=native)
        return code

    @ti.kernel
    def cornerlen(d: ti.types.ndarray(dtype=matrix, ndim=1)) -> dtype:
        h, code = el.corner_dilatational_length(X[None], d)
        return h

    tables = D[None].copy()
    one = np.ones(1, dtype=fp)
    check(dtype, cornerlen(tables), 1/np.sqrt(3), [nodes, D])
    assert run(tables, one) == el.STATUS_OK
    assert run(tables, one*0) == el.STATUS_SINGULAR
    for scale, expected in ((-2, el.STATUS_INVERTED), (-1, el.STATUS_SINGULAR)):
        u = np.zeros_like(nodes)
        u[1, 0] = scale
        U[None] = u.tolist()
        assert run(tables, one) == expected
    U[None] = (nodes*(1e16 if dtype == ti.f32 else 1e110)).tolist()
    assert run(tables, one) == el.STATUS_NONFINITE
    U.fill(0)
    X[None] = nodes[[0, 2, 1, 3]].tolist()
    assert run(tables, one) == el.STATUS_INVERTED
    zero = np.zeros_like(D)
    assert run(np.stack([D, zero]), np.ones(2, dtype=fp)) == el.STATUS_INVERTED
    assert run(np.stack([zero, D]), np.ones(2, dtype=fp)) == el.STATUS_SINGULAR


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
def test_norm_overflow():
    X = field(ti.f32, [[0, 0, 0], [1e12, 0, 0], [0, 1e12, 0]])
    D = field(ti.f32, [[-1, -1], [1, 0], [0, 1]])
    B = field(ti.f32, [[0, 1e24, 0]]*3)

    @ti.kernel
    def run() -> ti.i32:
        frame, area, code = el.surface_frame(X[None], D[None])
        j, d, status = el.face_local_jump(X[None], B[None], ti.Vector([1, 0, 0], dt=ti.f32),
                                          ti.Matrix.identity(ti.f32, 3))
        return 100*code + status

    assert run() == 101*el.STATUS_NONFINITE


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_ndarray_incidence(dtype):
    fp = np.float32 if dtype == ti.f32 else np.float64
    x = np.arange(5, dtype=fp)
    out = np.zeros_like(x)
    ptr = np.array([0, 1, 3, 5, 6, 6], dtype=np.int32)
    face = np.array([0, 0, 1, 0, 1, 1], dtype=np.int32)
    slot = np.array([0, 1, 0, 2, 1, 2], dtype=np.int32)
    conn = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32)
    N = np.array([[0.25, 0.25, 0.5]], dtype=fp)
    weights = np.array([[1], [2]], dtype=fp)

    @ti.kernel
    def apply(a: ti.types.ndarray(), p: ti.types.ndarray(), f: ti.types.ndarray(), b: ti.types.ndarray(),
              ids: ti.types.ndarray(), shapes: ti.types.ndarray(), w: ti.types.ndarray(), y: ti.types.ndarray()):
        for i in range(a.shape[0]):
            y[i] = el.face_mass_apply(i, a, p, f, b, ids, shapes, w)

    apply(x, ptr, face, slot, conn, N, weights, out)
    expected = np.zeros_like(x)
    for nodes, w in zip(conn, weights):
        expected[nodes] += (N.T @ np.diag(w) @ N) @ x[nodes]
    check(dtype, out, expected, [x, N, weights])


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_fbar_field_tables():
    case = next(c for c in cases("element_actions") if c["kind"] == "hex8" and c["family"] == "distorted")
    X, U = [field(ti.f64, case[key]) for key in ("X", "U")]
    D, w = [_table(ti.f64, case[key]) for key in ("D", "w")]
    mean = ti.field(ti.f64, shape=())
    gradient = ti.Matrix.field(8, 3, ti.f64, shape=())

    @ti.kernel
    def run() -> ti.i32:
        j, g, code = el.fbar_dilatation(X[None], U[None], D, w)
        mean[None], gradient[None] = j, g
        return code

    assert run() == el.STATUS_OK
    operands = [case[key] for key in ("X", "U", "D", "w")]
    check(ti.f64, mean[None], case["mean"], operands)
    check(ti.f64, gradient.to_numpy(), case["G"], operands)


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("kind", ["tet4", "hex8", "tet10", "hex20"])
def test_fbar_native_statements(kind, monkeypatch):
    """native=True inserts the native statement of each of the three steps of a point, False none."""
    case = next(c for c in cases("element_actions") if c["kind"] == kind and c["family"] == "distorted")
    X, U = [field(ti.f64, case[key]) for key in ("X", "U")]
    D, w = [_table(ti.f64, case[key]) for key in ("D", "w")]
    n, inserted, insert = len(case["X"]), [], _native.insert

    def spy(op_name, inputs, public_name):
        inserted.append(op_name)
        return insert(op_name, inputs, public_name)

    monkeypatch.setattr(_native, "insert", spy)

    def kernel(native):
        @ti.kernel
        def run() -> ti.i32:
            j, g, code = el.fbar_dilatation(X[None], U[None], D, w, native=native)
            return code

        return run

    assert kernel(False)() == el.STATUS_OK
    assert inserted == []
    assert kernel(True)() == el.STATUS_OK
    assert inserted == [f"element_pullback_map_{n}", f"fbar_deformation_{n}", f"fbar_gradient_{n}"]


def _hexahedron_points(count):
    """A distorted hexahedron, small displacements and ``count`` points; the derivative columns sum to zero."""
    rng = np.random.default_rng(count)
    signs = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], dtype=float)
    factors = 1 + signs * rng.uniform(-0.9, 0.9, size=(count, 1, 3))
    D = np.stack([signs[:, k] * factors[..., (k + 1) % 3] * factors[..., (k + 2) % 3] / 8 for k in range(3)], axis=-1)
    X, U = signs + rng.uniform(-0.1, 0.1, size=(8, 3)), rng.uniform(-0.1, 0.1, size=(8, 3))
    return X, U, D, rng.uniform(0.5, 1.5, size=count)


def _fbar_reference(X, U, D, w):
    """Mean, gradient and, per unit of rounding, a bound on the error of both sums in any order."""
    jac = X.T @ D
    grad = D @ np.linalg.inv(jac)
    F = np.eye(3) + U.T @ grad
    J, W = np.linalg.det(F), w * np.linalg.det(jac)
    assert J.min() > 0 and W.min() > 0
    terms = (W * J)[:, None, None] * (grad @ np.linalg.inv(F))
    current = (W * J).sum()
    # A sum of n terms has a rounding error of at most n units of the sum of the magnitudes. The 100
    # covers the few products and sums of one term, whose operands are all near one.
    scale = max(np.abs(terms).sum(axis=0).max() / current, current / W.sum())
    return current / W.sum(), terms.sum(axis=0) / current, (len(w) + 100) * scale


def _fbar_kernels(X_, U_, dtype, native):
    """fbar_dilatation for the tables of the call at the top level of a kernel and in a loop over four elements."""
    X, U = field(dtype, X_), field(dtype, U_)
    elements = 4
    mean = ti.field(dtype, shape=elements)
    gradient = ti.Matrix.field(8, 3, dtype, shape=elements)
    status = ti.field(ti.i32, shape=elements)
    tables = ti.types.ndarray(dtype=ti.types.matrix(8, 3, dtype), ndim=1)
    scalars = ti.types.ndarray(dtype=dtype, ndim=1)

    @ti.kernel
    def top_level(D: tables, w: scalars):
        mean[0], gradient[0], status[0] = el.fbar_dilatation(X[None], U[None], D, w, native=native)

    @ti.kernel
    def nested(D: tables, w: scalars):
        for e in range(elements):
            mean[e], gradient[e], status[e] = el.fbar_dilatation(X[None], U[None], D, w, native=native)

    return (top_level, nested), (mean, gradient, status)


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("count", [64, 4096])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("native", [False, True])
def test_fbar_sums_many_points(native, dtype, count):
    """At the top level of a kernel the loop over the points is parallel, inside another loop it is serial."""
    fp = np.float32 if dtype == ti.f32 else np.float64
    X_, U_, D_, w_ = [np.asarray(v, dtype=fp) for v in _hexahedron_points(count)]
    expected_mean, expected_gradient, units = _fbar_reference(*[v.astype(np.float64) for v in (X_, U_, D_, w_)])
    bound = units * np.finfo(fp).eps
    (top_level, nested), (mean, gradient, status) = _fbar_kernels(X_, U_, dtype, native)
    elements = status.shape[0]

    # Repeated, because two threads of a CPU do not meet in every launch.
    for kernel, used in ((nested, elements), *[(top_level, 1)] * 10):
        mean.fill(0)
        gradient.fill(0)
        status.fill(-1)
        kernel(D_, w_)
        assert (status.to_numpy()[:used] == el.STATUS_OK).all()
        assert np.abs(mean.to_numpy()[:used] - expected_mean).max() <= bound
        assert np.abs(gradient.to_numpy()[:used] - expected_gradient).max() <= bound


def _failing_tables(X, U, D):
    """Tables of a point that fails, as (table, status): nonfinite, mirrored and singular map, inverted deformation."""
    # The derivative columns sum to zero, the map is I and det F = -1.
    conditions = np.vstack((X.T, U.T, np.ones(8)))
    inverted = np.linalg.lstsq(conditions, np.vstack((np.eye(3), np.diag([-2.0, 0, 0]), np.zeros(3))), rcond=None)[0]
    return [(np.full_like(D[0], np.nan), el.STATUS_NONFINITE), (D[0][:, [1, 0, 2]], el.STATUS_INVERTED),
            (np.zeros_like(D[0]), el.STATUS_SINGULAR), (inverted, el.STATUS_INVERTED)]


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("count", [64, 4096])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("native", [False, True])
def test_fbar_first_failing_point_decides(native, dtype, count):
    """The status is that of the failing point with the lowest index, in a parallel and in a serial loop."""
    fp = np.float32 if dtype == ti.f32 else np.float64
    X, U, D, w = _hexahedron_points(count)
    failing = _failing_tables(X, U, D)
    (top_level, nested), (mean, _, status) = _fbar_kernels(X, U, dtype, native)
    elements = status.shape[0]
    first = count // 3
    for shift in range(len(failing)):
        for places in ([0], [count - 1], [first, first + 1, count // 2, count - 1], range(first, count)):
            tables = D.copy()
            for k, q in enumerate(places):
                tables[q] = failing[(shift + k) % len(failing)][0]
            for kernel, used in ((nested, elements), *[(top_level, 1)] * 5):
                mean.fill(-1)
                status.fill(-1)
                kernel(tables.astype(fp), w.astype(fp))
                assert status.to_numpy()[:used].tolist() == [failing[shift][1]] * used, (shift, places)
                assert (mean.to_numpy()[:used] == 0).all()


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dt", [ti.f32, ti.f64])
@pytest.mark.parametrize("n", [4, 8, 10, 20])
@pytest.mark.parametrize("native", [False, True])
def test_velocity_increment(native, n, dt):
    """The midpoint rate and half rotation of a general nodal velocity and gradient."""
    fixtures = cases("element_points")
    v, grad = [field(dt, fixtures[0]["inputs"][f"{key}_{n}"]) for key in ("values", "dN_dX")]
    rate, half = [ti.Matrix.field(3, 3, dt, shape=()) for _ in range(2)]

    @ti.kernel
    def run(step: dt):
        rate[None], half[None] = ti.nw.kinematics.hw_increment_velocity(v[None], grad[None], step, native=native)

    for case in fixtures:
        x, expected = case["inputs"], case["expected"]
        operands = [x[f"values_{n}"], x[f"dN_dX_{n}"]]
        for target, value in zip((v, grad), operands):
            refill(target, value, dt)
        run(float(x["step"]))
        check(dt, rate.to_numpy(), expected[f"rate_{n}"], operands)
        check(dt, half.to_numpy(), expected[f"half_rotation_{n}"], operands)


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_velocity_increment_native_statements(monkeypatch):
    """native=True inserts one statement for 8 nodes, raises for 5 nodes and in a derivative; "auto" is inline."""
    inserted, insert = [], _native.insert

    def spy(op_name, inputs, public_name):
        inserted.append(op_name)
        return insert(op_name, inputs, public_name)

    monkeypatch.setattr(_native, "insert", spy)

    def kernel(n, native, needs_grad=False):
        v, grad = [ti.Matrix.field(n, 3, ti.f64, shape=(), needs_grad=needs_grad) for _ in range(2)]
        rate = ti.Matrix.field(3, 3, ti.f64, shape=(), needs_grad=needs_grad)
        v.fill(0.5)
        grad.fill(0.25)

        @ti.kernel
        def run():
            D, R = ti.nw.kinematics.hw_increment_velocity(v[None], grad[None], ti.cast(0.5, ti.f64), native=native)
            rate[None] = D

        return run, rate

    for n, native, names in ((8, False, []), (8, "auto", []), (5, "auto", []), (8, True, ["hw_increment_velocity_8"])):
        inserted.clear()
        run, rate = kernel(n, native)
        run()
        assert inserted == names
        np.testing.assert_allclose(rate.to_numpy(), n * 0.125, rtol=1e-14)
    with pytest.raises(ti.TaichiTypeError, match="native=True needs"):
        kernel(5, True)[0]()
    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        kernel(8, True, needs_grad=True)[0].grad()
