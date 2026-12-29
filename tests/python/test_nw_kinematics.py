"""Local mechanics against exact symmetric and Cartesian derivatives."""
import numpy as np
import pytest

import taichi as ti
from taichi.nw import kinematics as k
from taichi.nw._kin_common import inverse
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check, field, refill


def _velocity(dtype, fixtures, nodes):
    grad = np.zeros((nodes, 3))
    grad[:3] = np.eye(3)
    grad[3:] = -1 / (nodes - 3)
    gradients = field(dtype, grad)
    velocity = ti.Matrix.field(nodes, 3, dtype, shape=())
    rate, half = [ti.Matrix.field(3, 3, dtype, shape=()) for _ in range(2)]

    @ti.kernel
    def run():
        rate[None], half[None] = k.hw_increment_velocity(velocity[None], gradients[None], ti.cast(0.5, dtype))

    for case in fixtures:
        ref = case["expected"]
        H = np.array(ref["H"], float)
        # A uniform translation cancels only if every gradient row participates.
        v = np.full_like(grad, 0.125)
        v[:3] += 2*H.T
        refill(velocity, v, dtype)
        run()
        check(dtype, half.to_numpy(), ref["R"], [grad, v])
        check(dtype, rate.to_numpy(), H+H.T, [grad, v])


def _evaluate(dtype):
    fixtures = cases("kinematics")
    keys = "F G sigma C P A carried eigen end trial c Fn U current".split()
    fields = {key: field(dtype, fixtures[0]["inputs"][key]) for key in keys}
    F, G, sigma, C, P, A, carried, eigen, end, trial, c, Fn, U, current = fields.values()
    strain, h, inc, R, pk1, jvp, S, S2, S3 = [
        ti.Matrix.field(3, 3, dtype, shape=()) for _ in range(9)
    ]
    T, Ts, K = [ti.Matrix.field(n, n, dtype, shape=()) for n in (6, 6, 9)]
    jump = ti.Vector.field(3, dtype, shape=())
    bounds = ti.Vector.field(2, dtype, shape=())

    @ti.kernel
    def run() -> ti.i32:
        X = F[None]
        strain[None] = k.green_strain(X)
        L, D, Q, W, B, code = k.hw_increment(Fn[None], X)
        h[None], inc[None], R[None] = L, D, Q
        pk1[None], jvp[None] = k.hw_pk1_jvp(G[None], X.inverse(), X.determinant(), L, Q, W, B,
                                carried[None], eigen[None], end[None], U[None], C[None])
        S[None], s1 = k.spatial_to_pk2(sigma[None], X)
        S2[None], T[None], s2 = k.spatial_pullback_jvp(sigma[None], C[None], X, False)
        unused, Ts[None], s3 = k.spatial_pullback_jvp(sigma[None], C[None], X, True)
        S3[None], K[None], s4 = k.pk1_to_pk2_pullback(P[None], A[None], X)
        a, lo, hi, flag, s5 = k.admissible_rank1_jump(
            X, ti.Vector.unit(3, 0, dtype), c[None], current[None], trial[None])
        jump[None], bounds[None] = a, ti.Vector([lo, hi])
        return flag + 10 * (code + s1 + s2 + s3 + s4 + s5)

    for index, case in enumerate(fixtures):
        q, ref = case["inputs"], case["expected"]
        if index:
            for key, target in fields.items():
                refill(target, q[key], dtype)
        H = np.array(ref["H"], float)
        assert run() == ref["projected"]
        for output, key, inputs in (
            (strain, "strain", ["F"]), (h, "H", ["F"]), (R, "R", ["F"]),
            (pk1, "pk1", ["F", "end"]),
            (jvp, "jvp", ["Fn", "U", "G", "C", "carried", "eigen", "end", "F"]),
            (S, "S", ["F", "sigma"]), (S2, "S", ["F", "sigma", "C"]),
            (S3, "S", ["F", "P", "A"]), (T, "T", ["F", "sigma", "C"]),
            (K, "K", ["F", "P", "A"]), (jump, "a", ["F", "trial", "c"]),
        ):
            check(dtype, output.to_numpy(), ref[key], [q[i] for i in inputs])
        check(dtype, bounds.to_numpy(), [ref["lo"], ref["hi"]], [q["F"], q["trial"], 1])
        check(dtype, inc.to_numpy(), (H+H.T)/2, [q["F"], 1])
        tangent = np.array(ref["T"], float)
        check(dtype, Ts.to_numpy(), (tangent+tangent.T)/2, [q["F"], q["sigma"], q["C"]])
        np.testing.assert_array_equal(Ts.to_numpy(), Ts.to_numpy().T)
        # The skew part of a stress stays out of both tangents.
        skewed = np.array(q["sigma"], float) + [[0, 0.5, -0.25], [-0.5, 0, 0.125], [0.25, -0.125, 0]]
        refill(sigma, skewed, dtype)
        run()
        check(dtype, T.to_numpy(), ref["T"], [q["F"], skewed, q["C"]])
        check(dtype, Ts.to_numpy(), (tangent+tangent.T)/2, [q["F"], skewed, q["C"]])
        refill(sigma, q["sigma"], dtype)

    for nodes in (4, 8, 10, 20):
        _velocity(dtype, fixtures, nodes)


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_exact(dtype):
    _evaluate(dtype)


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
def test_fast(dtype):
    _evaluate(dtype)


def _tangent(dtype, native):
    """The whole PK1 tangent against exact derivatives and against nine directions."""
    fixtures = cases("kinematics_steps")
    keys = "Finv J H R Ainv B carried eigen end U C".split()
    operands = [field(dtype, fixtures[0]["inputs"][key]) for key in keys]
    flat, direction = ti.Vector.field(81, dtype, shape=()), ti.Vector.field(81, dtype, shape=())
    paired = ti.Matrix.field(9, 9, dtype, shape=())
    stress = ti.Matrix.field(3, 3, dtype, shape=3)

    @ti.kernel
    def run():
        q = [operands[i][None] for i in ti.static(range(11))]
        stress[0], flat[None] = k.hw_pk1_tangent(*q, native=native)
        stress[1], paired[None] = k.hw_pk1_tangent(*q, storage="t4", native=native)
        for b in range(9):
            dF = ti.Matrix.zero(dtype, 3, 3)
            dF[b // 3, b % 3] = 1
            P, dP = k.hw_pk1_jvp(dF, *q)
            for i, j in ti.static(ti.ndrange(3, 3)):
                direction[None][27*i + 9*j + b] = dP[i, j]
            if b == 0:
                stress[2] = P

    # The last case has stresses and an eigenstrain that are not symmetric.
    assert fixtures[-1]["family"] == "unsymmetric"
    for case in fixtures:
        q, ref = case["inputs"], case["expected"]
        for key, target in zip(keys, operands):
            refill(target, q[key], dtype)
        run()
        values = [q[key] for key in keys]
        for i in range(3):
            check(dtype, stress.to_numpy()[i], ref["pk1"], values)
        exact = np.array(ref["dPdF"])
        check(dtype, paired.to_numpy(), exact, values)
        check(dtype, flat.to_numpy(), exact.reshape(81), values)
        check(dtype, direction.to_numpy(), exact.reshape(81), values)
        np.testing.assert_array_equal(flat.to_numpy(), paired.to_numpy().reshape(81))


@pytest.mark.parametrize("native", [False, True, "auto"])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_pk1_tangent(dtype, native):
    _tangent(dtype, native)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
def test_pk1_tangent_fast(dtype, native):
    _tangent(dtype, native)


@pytest.mark.parametrize("wrong", ["storage", "shape", "dtype"])
@test_utils.test(arch=[ti.cpu])
def test_pk1_tangent_refuses(wrong):
    storage = "t4_9" if wrong == "storage" else "t4"
    size = 3 if wrong == "shape" else 6
    other = ti.f64 if wrong == "dtype" else ti.f32

    @ti.kernel
    def bad():
        I, U = ti.Matrix.identity(ti.f32, 3), ti.Matrix.identity(ti.f32, 6)
        end, V = ti.Matrix.identity(other, 3), ti.Matrix.identity(ti.f32, size)
        P, A = k.hw_pk1_tangent(I, ti.cast(1, ti.f32), I, I, I, I, I, I, end, U, V, storage=storage)

    with pytest.raises(ti.TaichiCompilationError, match="hw_pk1_tangent"):
        bad()


def _failures(dtype):
    fp = np.float32 if dtype == ti.f32 else np.float64
    X = ti.Matrix.field(3, 3, dtype, shape=())
    inv = ti.Matrix.field(3, 3, dtype, shape=())

    @ti.kernel
    def statuses() -> ti.types.vector(6, ti.i32):
        F = X[None]
        I = ti.Matrix.identity(dtype, 3)
        z = ti.Vector.zero(dtype, 3)
        B, J, code = inverse(F)
        inv[None] = B
        H, E, R, A, W, a = k.hw_increment(F, F)
        S, b = k.spatial_to_pk2(I, F)
        T, C, c = k.spatial_pullback_jvp(I, ti.Matrix.zero(dtype, 6, 6), F, False)
        U, K, d = k.pk1_to_pk2_pullback(I, ti.Matrix.zero(dtype, 9, 9), F)
        x, lo, hi, flag, e = k.admissible_rank1_jump(F, ti.Vector.unit(3, 0, dtype), ti.cast(0.5, dtype), z, z)
        return ti.Vector([code, a, b, c, d, e])

    for value, expected in ((0, k.STATUS_SINGULAR), (-1, k.STATUS_INVERTED),
                            (np.inf, k.STATUS_NONFINITE), (np.nan, k.STATUS_NONFINITE)):
        X.from_numpy(np.diag([value, 1, 1]).astype(fp))
        assert list(statuses()) == [expected]*6
        np.testing.assert_array_equal(inv.to_numpy(), np.zeros((3, 3)))

    @ti.kernel
    def jump(c: dtype, start: dtype, trial: dtype, scale: dtype) -> ti.types.vector(2, ti.i32):
        n = ti.Vector.unit(3, 0, dtype)
        a, lo, hi, flag, code = k.admissible_rank1_jump(
            ti.Matrix.identity(dtype, 3), scale*n, c, start*n, trial*n)
        return ti.Vector([flag, code])

    for fraction in (-0.25, 0, 1, 1.25):
        assert list(jump(fraction, 0, 0, 1)) == [0, k.STATUS_OUTSIDE_BOUNDS]
    assert list(jump(0.5, 0, 0, 0)) == [0, k.STATUS_OUTSIDE_BOUNDS]
    assert list(jump(0.5, 1, 0, 1)) == [0, k.STATUS_OUTSIDE_BOUNDS]
    assert list(jump(0.5, 0, np.nan, 1)) == [0, k.STATUS_NONFINITE]
    # The midpoint rounds to the even endpoint, making det(F_minus) exactly zero.
    inside = np.nextafter(fp(0.5), fp(0))
    assert list(jump(0.5, inside, 0.5, 1)) == [1, k.STATUS_OUTSIDE_BOUNDS]


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_failures(dtype):
    _failures(dtype)


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
def test_failures_fast(dtype):
    _failures(dtype)


@pytest.mark.parametrize("op", ["green", "velocity", "jvp"])
@test_utils.test(arch=[ti.cpu])
def test_wrong_shape(op):
    @ti.kernel
    def bad():
        X = ti.Matrix.identity(ti.f32, 2)
        if ti.static(op == "green"):
            k.green_strain(X)
        elif ti.static(op == "velocity"):
            k.hw_increment_velocity(X, X, ti.cast(1, ti.f32))
        else:
            k.hw_pk1_jvp(X, X, ti.cast(1, ti.f32), X, X, X, X, X, X, X, X, X)

    with pytest.raises(ti.TaichiCompilationError):
        bad()


def _public_results(dtype, native):
    """Every public operation with a native= keyword on regular and failing points."""
    fp = np.float32 if dtype == ti.f32 else np.float64
    rng = np.random.default_rng(1771)
    count = 24
    start = np.eye(3) + 0.1 * rng.uniform(-1, 1, (count, 3, 3))
    end = np.eye(3) + 0.1 * rng.uniform(-1, 1, (count, 3, 3))
    end[1] = np.diag([0, 1, 1])
    end[2] = np.diag([-3, 1, 1])
    end[3, 0, 0] = np.nan
    data = [start, end, rng.standard_normal((count, 3, 3)), rng.standard_normal((count, 6, 6)),
            rng.uniform(0.02, 0.1, (count, 3))]
    Fn, F, X, C, n = [
        ti.Vector.field(3, dtype, shape=count) if a.ndim == 2 else ti.Matrix.field(*a.shape[1:], dtype, shape=count)
        for a in data
    ]
    for target, a in zip((Fn, F, X, C, n), data):
        target.from_numpy(a.astype(fp))
    out = [ti.Matrix.field(3, 3, dtype, shape=count) for _ in range(10)]
    tangents = [ti.Matrix.field(6, 6, dtype, shape=count) for _ in range(2)]
    jump, bounds = ti.Vector.field(3, dtype, shape=count), ti.Vector.field(2, dtype, shape=count)
    codes = ti.Vector.field(6, ti.i32, shape=count)

    @ti.kernel
    def run():
        for p in range(count):
            Y, Z = F[p], X[p]
            out[0][p] = k.green_strain(Y, native=native)
            H, D, R, A, B, a = k.hw_increment(Fn[p], Y, native=native)
            out[1][p], out[2][p], out[3][p], out[4][p], out[5][p] = H, D, R, A, B
            out[6][p], out[7][p] = k.hw_pk1_jvp(
                Z, B, ti.cast(1.25, dtype), H, R, A, B, Z + Z.transpose(), Y, Z, C[p], C[p].transpose(), native=native)
            S, b = k.spatial_to_pk2(Z, Y, native=native)
            out[8][p] = S
            S1, T, c = k.spatial_pullback_jvp(Z, C[p], Y, native=native)
            out[9][p], tangents[0][p] = S1, T
            S2, Ts, d = k.spatial_pullback_jvp(Z, C[p], Y, True, native)
            tangents[1][p] = Ts
            x, lo, hi, moved, e = k.admissible_rank1_jump(Y, n[p], n[p][0], n[p], Z @ n[p] * 40, native=native)
            jump[p], bounds[p] = x, ti.Vector([lo, hi])
            codes[p] = ti.Vector([a, b, c, d, moved, e])

    run()
    return [f.to_numpy() for f in (*out, *tangents, jump, bounds)], codes.to_numpy()


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_native_forms_return_the_results_of_the_inline_forms(dtype):
    """Equal bits on the CPU. On CUDA the compiler may fuse a product and a sum in one form only."""
    inline, codes = _public_results(dtype, False)
    native, native_codes = _public_results(dtype, True)
    np.testing.assert_array_equal(native_codes, codes)
    for column in (1, 2, 3, 5):
        assert list(codes[:4, column]) == [k.STATUS_OK, k.STATUS_SINGULAR, k.STATUS_INVERTED, k.STATUS_NONFINITE]
    assert set(codes[:, 4]) == {0, 1}
    for a, b in zip(inline, native):
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        if ti.lang.impl.current_cfg().arch == ti.cuda:
            # Per point, against the largest entry of the result.
            scale = np.nanmax(np.abs(a), axis=tuple(range(1, a.ndim)), keepdims=True, initial=0)
            assert (np.isnan(a) | (a == b) | (np.abs(a - b) <= 32 * np.finfo(a.dtype).eps * scale)).all()
        else:
            # The sign of a zero counts.
            assert (np.isnan(a) | (a == b) & (np.signbit(a) == np.signbit(b))).all()
