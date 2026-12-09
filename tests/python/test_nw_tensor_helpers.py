# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.tensors inline helpers: index equations, layout conversions, identities and errors.

References are computed in float64 from the inputs as rounded to the tested
dtype, so a difference is the helper's own rounding. A tolerance is a small
multiple of the unit roundoff times the sum of the absolute values of the
products that make up an entry.
"""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import tensors as tt
from tests import test_utils

NATIVE_ARCHS = [ti.cpu, ti.cuda]
MANDEL_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_W = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_INDEX = {}
for _a, (_p, _q) in enumerate(MANDEL_PAIRS):
    _INDEX[(_p, _q)] = _INDEX[(_q, _p)] = _a
_SHEAR = np.array([False, False, False, True, True, True])

DTYPES = [ti.f64, ti.f32]


def _np(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _u(dtype):
    return np.finfo(_np(dtype)).eps / 2


def _cast(a, dtype):
    """``a`` rounded to ``dtype`` and held in float64."""
    return np.asarray(a).astype(_np(dtype)).astype(np.float64)


def _check(result, expected, bound, dtype, factor=32):
    assert result.shape == expected.shape
    err = np.abs(result.astype(np.float64) - expected)
    tol = factor * _u(dtype) * bound
    assert np.all(err <= tol), f"largest error over tolerance: {np.max(err - tol)}"


def _random_minor_symmetric(rng, n):
    C = rng.standard_normal((n, 3, 3, 3, 3))
    C = C + C.transpose(0, 2, 1, 3, 4)
    return C + C.transpose(0, 1, 2, 4, 3)


def _mandel_of(C4):
    M = np.empty(C4.shape[:-4] + (6, 6))
    for a, (p, q) in enumerate(MANDEL_PAIRS):
        for b, (r, s) in enumerate(MANDEL_PAIRS):
            M[..., a, b] = np.sqrt(_W[a] * _W[b]) * C4[..., p, q, r, s]
    return M


def _voigt_gamma_of(C4):
    V = np.empty(C4.shape[:-4] + (6, 6))
    for a, (p, q) in enumerate(MANDEL_PAIRS):
        for b, (r, s) in enumerate(MANDEL_PAIRS):
            V[..., a, b] = C4[..., p, q, r, s]
    return V


def _lift(C6):
    """Minor-symmetric tensor C[i,j,k,l] = C6[a,b] / (s_a s_b) of a Mandel matrix."""
    C4 = np.empty(C6.shape[:-2] + (3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    a, b = _INDEX[(i, j)], _INDEX[(k, l)]
                    C4[..., i, j, k, l] = C6[..., a, b] / np.sqrt(_W[a] * _W[b])
    return C4


def _sym_of_mandel(v):
    E = np.empty(v.shape[:-1] + (3, 3))
    for a, (p, q) in enumerate(MANDEL_PAIRS):
        E[..., p, q] = E[..., q, p] = v[..., a] / np.sqrt(_W[a])
    return E


def _mandel_of_sym(E):
    return np.stack([np.sqrt(_W[a]) * E[..., p, q] for a, (p, q) in enumerate(MANDEL_PAIRS)], axis=-1)


def _field(dtype, shape, n):
    if len(shape) == 1:
        return ti.Vector.field(shape[0], dtype, shape=n)
    return ti.Matrix.field(shape[0], shape[1], dtype, shape=n)


def _run(dtype, fn, inputs, out_shape):
    """``fn`` applied to row i of each input, in a parallel loop over the rows."""
    n = inputs[0].shape[0]
    fields = []
    for a in inputs:
        f = _field(dtype, a.shape[1:], n)
        f.from_numpy(np.ascontiguousarray(a.astype(_np(dtype))))
        fields.append(f)
    out = _field(dtype, out_shape, n)
    if len(fields) == 1:
        (f0,) = fields

        @ti.kernel
        def run1():
            for i in out:
                out[i] = fn(f0[i])

        run1()
    elif len(fields) == 2:
        f0, f1 = fields

        @ti.kernel
        def run2():
            for i in out:
                out[i] = fn(f0[i], f1[i])

        run2()
    else:
        f0, f1, f2 = fields

        @ti.kernel
        def run3():
            for i in out:
                out[i] = fn(f0[i], f1[i], f2[i])

        run3()
    result = out.to_numpy()
    assert result.dtype == _np(dtype)
    return result


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_t4_and_left_apply(dtype):
    rng = np.random.default_rng(301)
    n = 16
    C = _cast(rng.standard_normal((n, 9, 9)), dtype)
    X = _cast(rng.standard_normal((n, 3, 3)), dtype)
    # The 9x9 matrix times the row-major 9-vector of X: Y[i,j] = C[i,j,k,l] X[k,l].
    got = _run(dtype, tt.tensor4_apply, [C, X], (3, 3))
    expected = (C @ X.reshape(n, 9, 1)).reshape(n, 3, 3)
    _check(got, expected, (np.abs(C) @ np.abs(X).reshape(n, 9, 1)).reshape(n, 3, 3), dtype)
    C4 = C.reshape(n, 3, 3, 3, 3)
    np.testing.assert_allclose(expected, np.einsum("nijkl,nkl->nij", C4, X), rtol=1e-13, atol=1e-13)
    # Y[k,l] = X[i,j] C[i,j,k,l], the product with the 9x9 transpose.
    got = _run(dtype, tt.tensor4_apply_left, [X, C], (3, 3))
    expected = np.einsum("nij,nijkl->nkl", X, C4)
    _check(got, expected, np.einsum("nij,nijkl->nkl", np.abs(X), np.abs(C4)), dtype)
    transposed = _run(dtype, tt.tensor4_apply, [C.transpose(0, 2, 1), X], (3, 3))
    _check(got, transposed.astype(np.float64), 2 * np.einsum("nij,nijkl->nkl", np.abs(X), np.abs(C4)), dtype)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_mandel_equals_full_contraction_of_the_lift(dtype):
    rng = np.random.default_rng(302)
    n = 16
    C6 = _cast(_mandel_of(_random_minor_symmetric(rng, n)), dtype)
    x = _cast(rng.standard_normal((n, 6)), dtype)
    got = _run(dtype, tt.tensor4_apply, [C6, x], (6,))
    bound = np.einsum("nab,nb->na", np.abs(C6), np.abs(x))
    _check(got, np.einsum("nab,nb->na", C6, x), bound, dtype)
    # Same numbers as C[i,j,k,l] X[k,l] of the minor-symmetric lift, in Mandel form.
    full = _mandel_of_sym(np.einsum("nijkl,nkl->nij", _lift(C6), _sym_of_mandel(x)))
    _check(got, full, 4 * bound, dtype)
    # Work invariance: x . (C x) is the full double contraction X : C : X.
    work = np.einsum("na,na->n", x, got.astype(np.float64))
    work_full = np.einsum("nij,nijkl,nkl->n", _sym_of_mandel(x), _lift(C6), _sym_of_mandel(x))
    _check(work, work_full, 8 * np.einsum("na,na->n", np.abs(x), bound), dtype)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size", [6, 9])
def test_compose(dtype, size):
    rng = np.random.default_rng(303)
    n = 16
    C = _cast(rng.standard_normal((n, size, size)), dtype)
    D = _cast(rng.standard_normal((n, size, size)), dtype)
    got = _run(dtype, tt.tensor4_compose, [C, D], (size, size))
    _check(got, C @ D, np.abs(C) @ np.abs(D), dtype)
    identity = tt.identity_mandel if size == 6 else tt.identity_t4
    same = _run(dtype, lambda A: tt.tensor4_compose(A, identity(dtype)), [C], (size, size))
    assert np.array_equal(same, C.astype(_np(dtype)))
    same = _run(dtype, lambda A: tt.tensor4_compose(identity(dtype), A), [C], (size, size))
    assert np.array_equal(same, C.astype(_np(dtype)))


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_dyads(dtype):
    rng = np.random.default_rng(304)
    n = 16
    A = _cast(rng.standard_normal((n, 3, 3)), dtype)
    B = _cast(rng.standard_normal((n, 3, 3)), dtype)
    X = _cast(rng.standard_normal((n, 3, 3)), dtype)
    # One product per entry: C[i,j,k,l] = A[i,j] B[k,l], rounded once.
    got = _run(dtype, tt.dyad, [A, B], (9, 9))
    assert np.array_equal(got, np.einsum("nij,nkl->nijkl", A, B).reshape(n, 9, 9).astype(_np(dtype)))
    # dyad(A, B) : X = A (B : X).
    got = _run(dtype, lambda P, Q, Y: tt.tensor4_apply(tt.dyad(P, Q), Y), [A, B, X], (3, 3))
    expected = A * np.einsum("nkl,nkl->n", B, X)[:, None, None]
    _check(got, expected, np.abs(A) * np.einsum("nkl,nkl->n", np.abs(B), np.abs(X))[:, None, None], dtype)

    a = _cast(rng.standard_normal((n, 6)), dtype)
    b = _cast(rng.standard_normal((n, 6)), dtype)
    got = _run(dtype, tt.dyad_mandel, [a, b], (6, 6))
    assert np.array_equal(got, np.einsum("na,nb->nab", a, b).astype(_np(dtype)))
    # For symmetric A and B, the Mandel form of dyad(A, B).
    S = _cast(rng.standard_normal((n, 3, 3)), dtype)
    S = S + S.transpose(0, 2, 1)
    T = _cast(rng.standard_normal((n, 3, 3)), dtype)
    T = T + T.transpose(0, 2, 1)
    via_mandel = _run(
        dtype, lambda P, Q: tt.dyad_mandel(tt.matrix_to_mandel(P), tt.matrix_to_mandel(Q)), [S, T], (6, 6)
    )
    via_t4 = _run(dtype, lambda P, Q: tt.t4_to_mandel(tt.dyad(P, Q)), [S, T], (6, 6))
    bound = 2 * np.einsum("na,nb->nab", np.abs(_mandel_of_sym(S)), np.abs(_mandel_of_sym(T)))
    _check(via_mandel, via_t4.astype(np.float64), bound, dtype, factor=8)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_projectors(dtype):
    vol = _field(dtype, (6, 6), ())
    dev = _field(dtype, (6, 6), ())
    eye = _field(dtype, (6, 6), ())

    @ti.kernel
    def run():
        vol[None] = tt.vol_projector_mandel(dtype)
        dev[None] = tt.dev_projector_mandel(dtype)
        eye[None] = tt.identity_mandel(dtype)

    run()
    V, D, ident = vol.to_numpy(), dev.to_numpy(), eye.to_numpy()
    assert V.dtype == D.dtype == _np(dtype)
    expected = np.zeros((6, 6))
    expected[:3, :3] = 1.0 / 3.0
    assert np.array_equal(V, expected.astype(_np(dtype)))
    u = _u(dtype)
    # P_vol + P_dev = identity_mandel, to the rounding of 1/3 and 2/3.
    assert np.all(np.abs(V.astype(np.float64) + D.astype(np.float64) - ident) <= 2 * u)
    assert np.array_equal(D[3:, 3:], np.eye(3, dtype=_np(dtype)))
    assert np.all(D[:3, 3:] == 0) and np.all(D[3:, :3] == 0)
    # Projectors: idempotent and complementary; the Mandel identity 1 is volumetric.
    V, D = V.astype(np.float64), D.astype(np.float64)
    assert np.all(np.abs(V @ V - V) <= 8 * u)
    assert np.all(np.abs(D @ D - D) <= 8 * u)
    assert np.all(np.abs(V @ D) <= 8 * u)
    one = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    assert np.all(np.abs(V @ one - one) <= 8 * u)
    assert np.all(np.abs(D @ one) <= 8 * u)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_acoustic_of_the_lift(dtype):
    rng = np.random.default_rng(305)
    n = 16
    C6 = _cast(_mandel_of(_random_minor_symmetric(rng, n)), dtype)
    nv = _cast(rng.standard_normal((n, 3)), dtype)
    got = _run(dtype, tt.acoustic, [C6, nv], (3, 3))
    C4 = _lift(C6)
    expected = np.einsum("nj,nijkl,nl->nik", nv, C4, nv)
    bound = np.einsum("nj,nijkl,nl->nik", np.abs(nv), np.abs(C4), np.abs(nv))
    _check(got, expected, bound, dtype)


_MODE_EQUATIONS = ("nim,nmjkl->nijkl", "njm,nimkl->nijkl", "nkm,nijml->nijkl", "nlm,nijkm->nijkl")


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("leg", [0, 1, 2, 3])
def test_mode_product(dtype, leg):
    rng = np.random.default_rng(306 + leg)
    n = 16
    C = _cast(rng.standard_normal((n, 9, 9)), dtype)
    B = _cast(rng.standard_normal((n, 3, 3)), dtype)
    got = _run(dtype, lambda T, M: tt.tensor4_mode(T, M, leg), [C, B], (9, 9))
    C4 = C.reshape(n, 3, 3, 3, 3)
    expected = np.einsum(_MODE_EQUATIONS[leg], B, C4).reshape(n, 9, 9)
    bound = np.einsum(_MODE_EQUATIONS[leg], np.abs(B), np.abs(C4)).reshape(n, 9, 9)
    _check(got, expected, bound, dtype)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_four_mode_products_equal_the_full_transform(dtype):
    rng = np.random.default_rng(310)
    n = 16
    C = _cast(rng.standard_normal((n, 9, 9)), dtype)
    B = _cast(rng.standard_normal((n, 3, 3)), dtype)

    def modes(T, M):
        return tt.tensor4_mode(tt.tensor4_mode(tt.tensor4_mode(tt.tensor4_mode(T, M, 0), M, 1), M, 2), M, 3)

    got = _run(dtype, modes, [C, B], (9, 9))
    transform = _run(dtype, lambda T, M: tt.tensor4_transform(T, M, "full"), [C, B], (9, 9))
    Ba, C4a = np.abs(B), np.abs(C.reshape(n, 3, 3, 3, 3))
    bound = np.einsum("nia,njb,nkc,nld,nabcd->nijkl", Ba, Ba, Ba, Ba, C4a).reshape(n, 9, 9)
    _check(got, transform.astype(np.float64), 2 * bound, dtype)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mode2(dtype):
    rng = np.random.default_rng(311)
    n = 16
    C = _cast(rng.standard_normal((n, 9, 9)), dtype)
    A = _cast(rng.standard_normal((n, 3, 3)), dtype)
    B = _cast(rng.standard_normal((n, 3, 3)), dtype)
    got = _run(dtype, tt.tensor4_mode2, [C, A, B], (9, 9))
    C4 = C.reshape(n, 3, 3, 3, 3)
    equation = "nim,nkq,nmjql->nijkl"
    expected = np.einsum(equation, A, B, C4).reshape(n, 9, 9)
    bound = np.einsum(equation, np.abs(A), np.abs(B), np.abs(C4)).reshape(n, 9, 9)
    _check(got, expected, bound, dtype)
    # A = B = I returns C exactly.
    same = _run(
        dtype, lambda T: tt.tensor4_mode2(T, ti.Matrix.identity(dtype, 3), ti.Matrix.identity(dtype, 3)), [C], (9, 9)
    )
    assert np.array_equal(same, C.astype(_np(dtype)))
    # Push with F, then pull with F^-1 (as rounded to dtype).
    F = _cast(np.eye(3) + 0.2 * rng.standard_normal((n, 3, 3)), dtype)
    G = _cast(np.linalg.inv(F), dtype)
    got = _run(dtype, lambda T, P, Q: tt.tensor4_mode2(tt.tensor4_mode2(T, P, P), Q, Q), [C, F, G], (9, 9))
    pushed = np.einsum(equation, F, F, C4)
    expected = np.einsum(equation, G, G, pushed).reshape(n, 9, 9)
    pushed_bound = np.einsum(equation, np.abs(F), np.abs(F), np.abs(C4))
    bound = np.einsum(equation, np.abs(G), np.abs(G), pushed_bound).reshape(n, 9, 9)
    _check(got, expected, bound, dtype, factor=64)
    if dtype == ti.f64:
        np.testing.assert_allclose(got, C, rtol=0, atol=1e-12 * np.abs(C).max())


def _mode2_native(T, P, Q):
    return tt.tensor4_mode2(T, P, Q, native=True)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mode2_native_matches_inline(dtype, monkeypatch):
    """tensor4_mode2 is inline by default and inserts the native operation
    only with native=True; the two agree to rounding in a parallel loop, for
    a value made in the serial part and read in a parallel loop, inside a
    ti.func, and when the result is written to the field that holds C."""
    inserted = []
    insert = tt._native.insert

    def spy(op_name, inputs, public_name):
        inserted.append(op_name)
        return insert(op_name, inputs, public_name)

    monkeypatch.setattr(tt._native, "insert", spy)
    rng = np.random.default_rng(316)
    n = 16
    C = _cast(rng.standard_normal((n, 9, 9)), dtype)
    A = _cast(rng.standard_normal((n, 3, 3)), dtype)
    B = _cast(rng.standard_normal((n, 3, 3)), dtype)
    C4 = C.reshape(n, 3, 3, 3, 3)
    equation = "nim,nkq,nmjql->nijkl"
    expected = np.einsum(equation, A, B, C4).reshape(n, 9, 9)
    bound = np.einsum(equation, np.abs(A), np.abs(B), np.abs(C4)).reshape(n, 9, 9)

    inline = _run(dtype, tt.tensor4_mode2, [C, A, B], (9, 9))
    assert inserted == []
    native = _run(dtype, _mode2_native, [C, A, B], (9, 9))
    assert inserted == ["tensor4_mode2"]
    _check(native, expected, bound, dtype)
    _check(inline, expected, bound, dtype)
    _check(native, inline.astype(np.float64), 2 * bound, dtype)

    Cf, Af, Bf = _field(dtype, (9, 9), n), _field(dtype, (3, 3), n), _field(dtype, (3, 3), n)
    for f, a in ((Cf, C), (Af, A), (Bf, B)):
        f.from_numpy(a.astype(_np(dtype)))
    # Index 0: native form, index 1: inline form.
    serial = _field(dtype, (9, 9), (2, n))
    in_func = _field(dtype, (9, 9), (2, n))
    aliased = _field(dtype, (9, 9), (2, n))

    @ti.func
    def both(T, P, Q):
        return tt.tensor4_mode2(T, P, Q, native=True), tt.tensor4_mode2(T, P, Q)

    @ti.kernel
    def run():
        r = both(Cf[0], Af[0], Bf[0])
        for i in range(n):
            serial[0, i] = r[0]
            serial[1, i] = r[1]
        for i in range(n):
            s = both(Cf[i], Af[i], Bf[i])
            in_func[0, i] = s[0]
            in_func[1, i] = s[1]
        for i in range(n):
            aliased[0, i] = Cf[i]
            aliased[1, i] = Cf[i]
        for i in range(n):
            aliased[0, i] = tt.tensor4_mode2(aliased[0, i], Af[i], Bf[i], native=True)
            aliased[1, i] = tt.tensor4_mode2(aliased[1, i], Af[i], Bf[i])

    run()
    assert set(inserted) == {"tensor4_mode2"} and len(inserted) > 1
    got_serial = serial.to_numpy()
    for form in range(2):
        for i in range(1, n):
            assert np.array_equal(got_serial[form, i], got_serial[form, 0])
        _check(got_serial[form], np.broadcast_to(expected[0], (n, 9, 9)), np.broadcast_to(bound[0], (n, 9, 9)), dtype)
    _check(got_serial[0], got_serial[1].astype(np.float64), 2 * np.broadcast_to(bound[0], (n, 9, 9)), dtype)
    for field in (in_func, aliased):
        got = field.to_numpy()
        _check(got[0], expected, bound, dtype)
        _check(got[1], expected, bound, dtype)
        _check(got[0], got[1].astype(np.float64), 2 * bound, dtype)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
def test_mode2_native_keyword_must_be_a_python_bool():
    C9 = tt.T4(ti.f64).field(shape=())
    M = ti.Matrix.field(3, 3, ti.f64, shape=())
    for bad in (1, 0, None, "yes"):
        kernel = _error_kernel(lambda T, P, Q, v=bad: tt.tensor4_mode2(T, P, Q, native=v), (C9, M, M))
        with pytest.raises(ti.TaichiSyntaxError, match="tensor4_mode2: native must be a Python bool"):
            kernel()


@test_utils.test(exclude=NATIVE_ARCHS)
def test_mode2_native_needs_a_native_backend():
    """native=True raises on a backend without native bodies; the default form runs there."""
    C9 = tt.T4(ti.f32).field(shape=())
    M = ti.Matrix.field(3, 3, ti.f32, shape=())
    out = tt.T4(ti.f32).field(shape=())
    C9.from_numpy(np.arange(81, dtype=np.float32).reshape(9, 9))
    M.from_numpy(np.eye(3, dtype=np.float32))

    @ti.kernel
    def default():
        out[None] = tt.tensor4_mode2(C9[None], M[None], M[None])

    @ti.kernel
    def native():
        out[None] = tt.tensor4_mode2(C9[None], M[None], M[None], native=True)

    default()
    assert np.array_equal(out.to_numpy(), C9.to_numpy())
    with pytest.raises(ti.TaichiSyntaxError, match="tensor4_mode2 has a native implementation only on"):
        native()


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_six_by_six_conversions(dtype):
    rng = np.random.default_rng(312)
    n = 16
    C4 = _random_minor_symmetric(rng, n)
    VG = _cast(_voigt_gamma_of(C4), dtype)
    V = VG * _W[None, None, :]
    M = _cast(_mandel_of(C4), dtype)
    sa, sb = np.sqrt(_W)[:, None], np.sqrt(_W)[None, :]
    cases = [
        (tt.voigt_to_mandel, V, V * sa / sb),
        (tt.mandel_to_voigt, M, M * sb / sa),
        (tt.voigt_gamma_to_mandel, VG, VG * sa * sb),
        (tt.mandel_to_voigt_gamma, M, M / (sa * sb)),
    ]
    for fn, source, expected in cases:
        got = _run(dtype, fn, [source], (6, 6))
        _check(got, expected, np.abs(expected), dtype, factor=4)
    # The voigt and voigt_gamma layouts of one tensor both give its Mandel form.
    exact = _mandel_of(C4)
    _check(_run(dtype, tt.voigt_to_mandel, [V], (6, 6)), exact, np.abs(exact), dtype, factor=4)
    _check(_run(dtype, tt.voigt_gamma_to_mandel, [VG], (6, 6)), exact, np.abs(exact), dtype, factor=4)
    # Round trips: within rounding; the normal-normal block and the factors
    # 2 and 1/2 of the shear-shear block are exact.
    back = _run(dtype, lambda T: tt.mandel_to_voigt(tt.voigt_to_mandel(T)), [V], (6, 6))
    _check(back, V, np.abs(V), dtype, factor=4)
    assert np.array_equal(back[:, :3, :3], V[:, :3, :3].astype(_np(dtype)))
    assert np.array_equal(back[:, 3:, 3:], V[:, 3:, 3:].astype(_np(dtype)))
    back = _run(dtype, lambda T: tt.mandel_to_voigt_gamma(tt.voigt_gamma_to_mandel(T)), [VG], (6, 6))
    _check(back, VG, np.abs(VG), dtype, factor=4)
    assert np.array_equal(back[:, :3, :3], VG[:, :3, :3].astype(_np(dtype)))
    assert np.array_equal(back[:, 3:, 3:], VG[:, 3:, 3:].astype(_np(dtype)))
    # Both stiffness layouts give the tensorial stress obtained through Mandel.
    e = _cast(rng.standard_normal((n, 6)), dtype)
    got = _run(
        dtype, lambda T, v: tt.mandel_to_tensorial(tt.tensor4_apply(T, tt.tensorial_to_mandel(v))), [M, e], (6,)
    )
    scale = 4 * np.einsum("nab,nb->na", np.abs(M), np.abs(e))
    _check(got, np.einsum("nab,nb->na", V, e), scale, dtype)
    _check(got, np.einsum("nab,nb->na", VG, e * _W), scale, dtype)
    # (s_b / s_a) times the Mandel form is the voigt form w_b C[i,j,k,l].
    np.testing.assert_allclose(_mandel_of(C4) * sb / sa, _voigt_gamma_of(C4) * _W[None, None, :], rtol=1e-14)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_vector_conversions(dtype):
    rng = np.random.default_rng(313)
    n = 16
    E = rng.standard_normal((n, 3, 3))
    E = E + E.transpose(0, 2, 1)
    tensorial = _cast(np.stack([E[:, p, q] for p, q in MANDEL_PAIRS], axis=-1), dtype)
    engineering = tensorial * np.where(_SHEAR, 2.0, 1.0)
    mandel = _cast(_mandel_of_sym(E), dtype)
    r2 = np.where(_SHEAR, np.sqrt(2.0), 1.0)
    cases = [
        (tt.tensorial_to_mandel, tensorial, tensorial * r2),
        (tt.engineering_to_mandel, engineering, engineering / r2),
        (tt.mandel_to_tensorial, mandel, mandel / r2),
        (tt.mandel_to_engineering, mandel, mandel * r2),
    ]
    for fn, source, expected in cases:
        got = _run(dtype, fn, [source], (6,))
        _check(got, expected, np.abs(expected), dtype, factor=4)
        assert np.array_equal(got[:, :3], source[:, :3].astype(_np(dtype)))
    # Same Mandel vector as matrix_to_mandel of the symmetric tensor.
    got = _run(dtype, tt.tensorial_to_mandel, [tensorial], (6,))
    sym = _cast(E, dtype)
    _check(got, _run(dtype, tt.matrix_to_mandel, [sym], (6,)).astype(np.float64), 2 * np.abs(got), dtype, factor=4)
    for there, back, source in (
        (tt.tensorial_to_mandel, tt.mandel_to_tensorial, tensorial),
        (tt.engineering_to_mandel, tt.mandel_to_engineering, engineering),
    ):
        trip = _run(dtype, lambda v, f=there, g=back: g(f(v)), [source], (6,))
        _check(trip, source, np.abs(source), dtype, factor=4)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_flat81_round_trip_bit_for_bit(dtype):
    rng = np.random.default_rng(314)
    n = 8
    c = rng.standard_normal((n, 81)).astype(_np(dtype))
    c[0, :4] = [-0.0, np.inf, -np.inf, np.nan]
    c[1, 0] = np.finfo(_np(dtype)).tiny / 4  # subnormal
    bits = np.int64 if dtype == ti.f64 else np.int32
    C = _run(dtype, tt.flat81_to_t4, [c], (9, 9))
    # c[27i + 9j + 3k + l] = C[i,j,k,l] = M[3i + j, 3k + l]: a reshape.
    assert np.array_equal(C.view(bits), c.reshape(n, 9, 9).view(bits))
    flat = _run(dtype, tt.t4_to_flat81, [C], (81,))
    assert np.array_equal(flat.view(bits), c.view(bits))
    trip = _run(dtype, lambda v: tt.t4_to_flat81(tt.flat81_to_t4(v)), [c], (81,))
    assert np.array_equal(trip.view(bits), c.view(bits))
    assert C[2, tt.pair_index(2, 1), tt.pair_index(0, 2)] == c[2, 27 * 2 + 9 * 1 + 3 * 0 + 2]


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_helpers_in_func_and_from_serial_part_into_parallel_loop(dtype):
    """Every helper is called in a ti.func; its results are made once in the
    serial part of a kernel and read in a parallel loop (global temporaries,
    among them odd element counts 9 and 81), and agree with the same calls
    made inside the loop."""
    rng = np.random.default_rng(315)
    n = 8
    inputs = {
        "C9": ((9, 9), rng.standard_normal((9, 9))),
        "C6": ((6, 6), rng.standard_normal((6, 6))),
        "X": ((3, 3), rng.standard_normal((3, 3))),
        "x6": ((6,), rng.standard_normal(6)),
        "nv": ((3,), rng.standard_normal(3)),
        "c81": ((81,), rng.standard_normal(81)),
    }
    f = {}
    for name, (shape, value) in inputs.items():
        f[name] = _field(dtype, shape, ())
        f[name].from_numpy(value.astype(_np(dtype)))
    C9, C6, X, x6, nv, c81 = f["C9"], f["C6"], f["X"], f["x6"], f["nv"], f["c81"]
    groups = {"9x9": ((9, 9), 5), "3x3": ((3, 3), 3), "6x6": ((6, 6), 8), "6": ((6,), 5), "81": ((81,), 1)}
    serial = {key: _field(dtype, shape, (n, count)) for key, (shape, count) in groups.items()}
    looped = {key: _field(dtype, shape, (n, count)) for key, (shape, count) in groups.items()}
    s9, s3, s66, s6, s81 = (serial[k] for k in groups)
    l9, l3, l66, l6, l81 = (looped[k] for k in groups)

    @ti.func
    def evaluate(T9, T6, M, v, d, c):
        return (
            tt.tensor4_compose(T9, T9),
            tt.dyad(M, M),
            tt.tensor4_mode(T9, M, 1),
            tt.tensor4_mode2(T9, M, M),
            tt.flat81_to_t4(c),
            tt.tensor4_apply(T9, M),
            tt.tensor4_apply_left(M, T9),
            tt.acoustic(T6, d),
            tt.tensor4_compose(T6, T6),
            tt.dyad_mandel(v, v),
            tt.vol_projector_mandel(dtype),
            tt.dev_projector_mandel(dtype),
            tt.voigt_to_mandel(T6),
            tt.mandel_to_voigt(T6),
            tt.voigt_gamma_to_mandel(T6),
            tt.mandel_to_voigt_gamma(T6),
            tt.tensor4_apply(T6, v),
            tt.tensorial_to_mandel(v),
            tt.mandel_to_tensorial(v),
            tt.engineering_to_mandel(v),
            tt.mandel_to_engineering(v),
            tt.t4_to_flat81(T9),
        )

    @ti.kernel
    def run():
        r = evaluate(C9[None], C6[None], X[None], x6[None], nv[None], c81[None])
        for i in range(n):
            s = evaluate(C9[None], C6[None], X[None], x6[None], nv[None], c81[None])
            for k in ti.static(range(5)):
                s9[i, k] = r[k]
                l9[i, k] = s[k]
            for k in ti.static(range(3)):
                s3[i, k] = r[5 + k]
                l3[i, k] = s[5 + k]
            for k in ti.static(range(8)):
                s66[i, k] = r[8 + k]
                l66[i, k] = s[8 + k]
            for k in ti.static(range(5)):
                s6[i, k] = r[16 + k]
                l6[i, k] = s[16 + k]
            s81[i, 0] = r[21]
            l81[i, 0] = s[21]

    run()
    u = _u(dtype)
    for key in groups:
        got_serial, got_loop = serial[key].to_numpy(), looped[key].to_numpy()
        for i in range(1, n):
            assert np.array_equal(got_serial[i], got_serial[0])
        scale = np.abs(got_loop).max()
        np.testing.assert_allclose(got_serial, got_loop, rtol=0, atol=64 * u * scale)
    # Spot checks of the values: the reshapes are exact.
    c = inputs["c81"][1].astype(_np(dtype))
    assert np.array_equal(serial["9x9"].to_numpy()[0, 4], c.reshape(9, 9))
    assert np.array_equal(serial["81"].to_numpy()[0, 0], inputs["C9"][1].astype(_np(dtype)).reshape(81))


def _basis(dtype):
    """The 9x6 map from Mandel coordinates to the row-major 9-vector, with 1/sqrt(2) as rounded to ``dtype``."""
    E = np.zeros((9, 6))
    for a, (p, q) in enumerate(MANDEL_PAIRS):
        E[3 * p + q, a] = E[3 * q + p, a] = 1.0 if p == q else float(_np(dtype)(np.sqrt(0.5)))
    return E


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mixed_layouts(dtype):
    rng = np.random.default_rng(42)
    E = _basis(dtype)
    C = _cast(rng.standard_normal((9, 9)), dtype)
    M = _cast(rng.standard_normal((6, 6)), dtype)
    X = _cast(rng.standard_normal((3, 3)), dtype)
    v = _cast(rng.standard_normal(6), dtype)
    full, mandel = tt.T4(dtype).field(shape=()), tt.T4_6(dtype).field(shape=())
    x, vec = ti.Matrix.field(3, 3, dtype, shape=()), tt.SymT2(dtype).field(shape=())
    for field, value in ((full, C), (mandel, M), (x, X), (vec, v)):
        field.from_numpy(value.astype(_np(dtype)))
    m69, m96 = tt.T4_6x9(dtype).field(shape=(4,)), tt.T4_9x6(dtype).field(shape=(4,))
    t4 = tt.T4(dtype).field(shape=(6,))
    m6 = tt.T4_6(dtype).field(shape=(4,))
    y6, y3 = tt.SymT2(dtype).field(shape=(2,)), ti.Matrix.field(3, 3, dtype, shape=(2,))

    @ti.kernel
    def run():
        m69[0] = tt.full_to_mandel_map(dtype)
        m96[0] = tt.mandel_to_full_map(dtype)
        m69[1] = tt.t4_to_mandel_full(full[None])
        m96[1] = tt.t4_to_full_mandel(full[None])
        m69[2] = tt.mandel_to_mandel_full(mandel[None])
        m96[2] = tt.mandel_to_full_mandel(mandel[None])
        t4[0] = tt.mandel_full_to_t4(m69[1])
        t4[1] = tt.full_mandel_to_t4(m96[1])
        t4[2] = tt.mandel_full_to_t4(m69[2])
        t4[3] = tt.full_mandel_to_t4(m96[2])
        t4[4] = tt.mandel_to_t4(mandel[None])
        m6[0] = tt.mandel_full_to_mandel(m69[1])
        m6[1] = tt.full_mandel_to_mandel(m96[1])
        m6[2] = tt.mandel_full_to_mandel(m69[2])
        m6[3] = tt.full_mandel_to_mandel(m96[2])
        y6[0] = tt.tensor4_apply(m69[1], x[None])
        y6[1] = tt.tensor4_apply(m69[2], x[None])
        y3[0] = tt.tensor4_apply(m96[1], vec[None])
        y3[1] = tt.tensor4_apply(m96[2], vec[None])

    run()
    a69, a96, a4, a6 = m69.to_numpy(), m96.to_numpy(), t4.to_numpy(), m6.to_numpy()
    # One rounding of 1/sqrt(2); the zeros and ones are exact.
    _check(a69[0], E.T, 1.0, dtype, factor=2)
    _check(a96[0], E, 1.0, dtype, factor=2)
    assert np.array_equal(a96[0] == 0, E == 0) and np.array_equal(a96[0] == 1, E == 1)
    bound = np.abs(C).max()
    _check(a69[1], E.T @ C, 2 * bound, dtype)
    _check(a96[1], C @ E, 2 * bound, dtype)
    _check(a69[2], M @ E.T, np.abs(M).max(), dtype)
    _check(a96[2], E @ M, np.abs(M).max(), dtype)
    # Back in T4 storage: the symmetric projector on the reduced pair.
    P = E @ E.T
    _check(a4[0], P @ C, 2 * bound, dtype)
    _check(a4[1], C @ P, 2 * bound, dtype)
    _check(a4[2], a4[4].astype(np.float64), np.abs(M).max(), dtype)
    _check(a4[3], a4[4].astype(np.float64), np.abs(M).max(), dtype)
    _check(a6[0], E.T @ C @ E, 4 * bound, dtype)
    _check(a6[1], E.T @ C @ E, 4 * bound, dtype)
    _check(a6[2], M, np.abs(M).max(), dtype)
    _check(a6[3], M, np.abs(M).max(), dtype)
    # Applying: the symmetric part of the value, and the value on a symmetric argument.
    _check(y6.to_numpy()[0], E.T @ C @ X.reshape(9), 18 * bound * np.abs(X).max(), dtype)
    _check(y6.to_numpy()[1], M @ E.T @ X.reshape(9), 18 * np.abs(M).max() * np.abs(X).max(), dtype)
    _check(y3.to_numpy()[0], (C @ E @ v).reshape(3, 3), 18 * bound * np.abs(v).max(), dtype)
    _check(y3.to_numpy()[1], (E @ M @ v).reshape(3, 3), 18 * np.abs(M).max() * np.abs(v).max(), dtype)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_invariants_in_a_parallel_loop_and_across_magnitudes(dtype):
    rng = np.random.default_rng(7)
    n = 64
    S = rng.standard_normal((n, 3, 3))
    S = _cast(S + S.transpose(0, 2, 1), dtype)
    # Zero and isotropic tensors, the latter at magnitudes whose square overflows or underflows.
    big = 2.0**100 if dtype == ti.f64 else 2.0**60
    S[0] = 0.0
    S[1] = 1.7 * np.eye(3)
    S[2] = big * np.eye(3)
    S[3] = np.eye(3) / big
    S = _cast(S, dtype)
    A = ti.Matrix.field(3, 3, dtype, shape=(n,))
    A.from_numpy(S.astype(_np(dtype)))
    principal = ti.Vector.field(3, dtype, shape=(n,))
    deviatoric = ti.Vector.field(2, dtype, shape=(n,))
    theta = ti.field(dtype, shape=(n, 3))

    @ti.kernel
    def run(scale: dtype):
        for i in A:
            principal[i] = tt.principal_invariants(A[i])
            deviatoric[i] = tt.deviatoric_invariants(A[i])
            theta[i, 0] = tt.lode_angle(A[i])
            theta[i, 1] = tt.lode_angle(A[i] * scale)
            theta[i, 2] = tt.lode_angle(A[i] / scale)

    run(big)
    lam = np.linalg.eigvalsh(S[4:])[:, ::-1]
    scale = np.abs(S[4:]).max(axis=(1, 2))
    got = principal.to_numpy().astype(np.float64)[4:]
    i1 = lam.sum(axis=1)
    i2 = lam[:, 0] * lam[:, 1] + lam[:, 1] * lam[:, 2] + lam[:, 0] * lam[:, 2]
    for k, ref in enumerate((i1, i2, lam.prod(axis=1))):
        _check(got[:, k], ref, 6 * scale ** (k + 1), dtype)
    dev = lam - i1[:, None] / 3
    got = deviatoric.to_numpy().astype(np.float64)[4:]
    _check(got[:, 0], (dev**2).sum(axis=1) / 2, 6 * (2 * scale) ** 2, dtype)
    _check(got[:, 1], dev.prod(axis=1), 6 * (2 * scale) ** 3, dtype)
    angles = theta.to_numpy().astype(np.float64)
    # The angle of the ordered principal values; none of these random tensors is near a repeated value.
    ref = np.arctan2(np.sqrt(3.0) * (lam[:, 1] - lam[:, 2]), 2 * lam[:, 0] - lam[:, 1] - lam[:, 2])
    assert np.all(np.minimum(ref, np.pi / 3 - ref) > 1e-3)
    u = _u(dtype)
    for column in range(3):
        # A zero deviator at any magnitude: the stated value, exactly.
        assert np.all(angles[:4, column] == 0.0)
        # A power-of-two factor changes no rounding of the scaled deviator.
        assert np.all(np.abs(angles[4:, column] - ref) <= 4096 * u / np.minimum(ref, np.pi / 3 - ref))
    assert np.all(principal.to_numpy()[0] == 0.0) and np.all(deviatoric.to_numpy()[:2] == 0.0)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_lode_angle_of_non_finite_input_is_nan(dtype):
    nan, inf = np.nan, np.inf
    huge = float(np.finfo(_np(dtype)).max) * 0.9
    cases = np.array(
        [
            [[nan, 0, 0], [0, 1, 0], [0, 0, 2]],
            # The only nonzero entry of the deviator is the NaN.
            [[0, nan, 0], [nan, 0, 0], [0, 0, 0]],
            [[1, nan, 0], [nan, 2, 0], [0, 0, 3]],
            [[1, 0, 0], [0, 2, nan], [0, nan, 3]],
            [[nan] * 3] * 3,
            [[inf, 0, 0], [0, 1, 0], [0, 0, 2]],
            [[1, 0, -inf], [0, 2, 0], [-inf, 0, 3]],
            # Finite, but the differences of the diagonal overflow.
            [[huge, 0, 0], [0, -huge, 0], [0, 0, 0]],
            # A quarter of the largest finite value: still pure shear, pi/6.
            [[huge / 4, 0, 0], [0, -huge / 4, 0], [0, 0, 0]],
        ]
    )
    A = ti.Matrix.field(3, 3, dtype, shape=(len(cases),))
    A.from_numpy(cases.astype(_np(dtype)))
    theta = ti.field(dtype, shape=(len(cases),))

    @ti.kernel
    def run():
        for i in A:
            theta[i] = tt.lode_angle(A[i])

    run()
    got = theta.to_numpy().astype(np.float64)
    assert np.all(np.isnan(got[:-1])), got
    assert abs(got[-1] - np.pi / 6) <= 64 * _u(dtype)


def _error_kernel(fn, fields):
    """A kernel that reads each field of ``fields`` at ``[None]`` and passes
    the values to ``fn``. ``fn`` and the fields are parameters of this
    function, so the kernel captures no loop variable of the caller."""
    if len(fields) == 0:

        @ti.kernel
        def run0():
            fn()

        return run0
    if len(fields) == 1:
        (f0,) = fields

        @ti.kernel
        def run1():
            fn(f0[None])

        return run1
    if len(fields) == 2:
        f0, f1 = fields

        @ti.kernel
        def run2():
            fn(f0[None], f1[None])

        return run2
    f0, f1, f2 = fields

    @ti.kernel
    def run3():
        fn(f0[None], f1[None], f2[None])

    return run3


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
def test_shape_and_dtype_errors():
    C9 = tt.T4(ti.f64).field(shape=())
    C6 = tt.T4_6(ti.f64).field(shape=())
    C6_32 = tt.T4_6(ti.f32).field(shape=())
    M7 = ti.Matrix.field(7, 7, ti.f64, shape=())
    M = ti.Matrix.field(3, 3, ti.f64, shape=())
    M32 = ti.Matrix.field(3, 3, ti.f32, shape=())
    Mi = ti.Matrix.field(3, 3, ti.i32, shape=())
    v6 = tt.SymT2(ti.f64).field(shape=())
    v3 = ti.Vector.field(3, ti.f64, shape=())

    # Each case: the helper call as a function of the operand values, the
    # fields it reads, and the expected message. The fields are read inside
    # the kernel body; constants (dtype, leg) are part of the function.
    C69 = tt.T4_6x9(ti.f64).field(shape=())
    C96 = tt.T4_9x6(ti.f64).field(shape=())
    cases = [
        (tt.tensor4_apply, (M7, M), r"tensor4_apply: C must be a \(6, 6\) or \(9, 9\) or \(6, 9\) or \(9, 6\) tensor"),
        (tt.tensor4_apply, (C69, v6), r"tensor4_apply: X must be a \(3, 3\) tensor"),
        (tt.tensor4_apply, (C96, M), r"tensor4_apply: X must be a \(6,\) tensor"),
        (tt.tensor4_apply, (C69, M32), "tensor4_apply: operands mix element types"),
        (lambda: tt.mandel_to_full_map(ti.i32), (), "mandel_to_full_map supports f32 and f64"),
        (lambda: tt.full_to_mandel_map(ti.f16), (), "full_to_mandel_map supports f32 and f64"),
        (tt.t4_to_mandel_full, (C6,), r"t4_to_mandel_full: C must be a \(9, 9\) tensor"),
        (tt.mandel_full_to_t4, (C96,), r"mandel_full_to_t4: M must be a \(6, 9\) tensor"),
        (tt.t4_to_full_mandel, (C69,), r"t4_to_full_mandel: C must be a \(9, 9\) tensor"),
        (tt.full_mandel_to_t4, (C69,), r"full_mandel_to_t4: M must be a \(9, 6\) tensor"),
        (tt.mandel_to_mandel_full, (C9,), r"mandel_to_mandel_full: C6 must be a \(6, 6\) tensor"),
        (tt.mandel_full_to_mandel, (C6,), r"mandel_full_to_mandel: M must be a \(6, 9\) tensor"),
        (tt.mandel_to_full_mandel, (C96,), r"mandel_to_full_mandel: C6 must be a \(6, 6\) tensor"),
        (tt.full_mandel_to_mandel, (C6,), r"full_mandel_to_mandel: M must be a \(9, 6\) tensor"),
        (tt.principal_invariants, (v6,), r"principal_invariants: A must be a \(3, 3\) tensor"),
        (tt.deviatoric_invariants, (Mi,), "deviatoric_invariants supports f32 and f64"),
        (tt.lode_angle, (C6,), r"lode_angle: A must be a \(3, 3\) tensor"),
        (tt.tensor4_apply, (C6, M), r"tensor4_apply: X must be a \(6,\) tensor"),
        (tt.tensor4_apply, (C9, v6), r"tensor4_apply: X must be a \(3, 3\) tensor"),
        (tt.tensor4_apply, (C9, M32), "tensor4_apply: operands mix element types"),
        (tt.tensor4_apply_left, (C9, M), r"tensor4_apply_left: X must be a \(3, 3\) tensor"),
        (tt.tensor4_compose, (C6, C9), r"tensor4_compose: D must be a \(6, 6\) tensor"),
        (tt.tensor4_compose, (C6, C6_32), "tensor4_compose: operands mix element types"),
        (tt.dyad, (Mi, M), "dyad supports f32 and f64"),
        (tt.dyad_mandel, (v6, v3), r"dyad_mandel: b must be a \(6,\) tensor"),
        (lambda: tt.vol_projector_mandel(ti.i32), (), "vol_projector_mandel supports f32 and f64"),
        (lambda: tt.dev_projector_mandel(ti.f16), (), "dev_projector_mandel supports f32 and f64"),
        (tt.acoustic, (C9, v3), r"acoustic: C must be a \(6, 6\) tensor"),
        (tt.acoustic, (C6, v6), r"acoustic: n must be a \(3,\) tensor"),
        (lambda T, B: tt.tensor4_mode(T, B, 4), (C9, M), "leg must be a Python int 0 to 3"),
        (lambda T, B: tt.tensor4_mode(T, B, True), (C9, M), "leg must be a Python int 0 to 3"),
        (lambda T, B: tt.tensor4_mode(T, B, 0), (C6, M), r"tensor4_mode: C must be a \(9, 9\) tensor"),
        (tt.tensor4_mode2, (C9, M, M32), "tensor4_mode2: operands mix element types"),
        (tt.voigt_to_mandel, (C9,), r"voigt_to_mandel: C6 must be a \(6, 6\) tensor"),
        (tt.mandel_to_voigt_gamma, (v6,), r"mandel_to_voigt_gamma: C6 must be a \(6, 6\) tensor"),
        (tt.tensorial_to_mandel, (v3,), r"tensorial_to_mandel: v must be a \(6,\) tensor"),
        (tt.mandel_to_engineering, (C6,), r"mandel_to_engineering: v must be a \(6,\) tensor"),
        (tt.flat81_to_t4, (C9,), r"flat81_to_t4: c must be a \(81,\) tensor"),
        (tt.t4_to_flat81, (C6,), r"t4_to_flat81: C must be a \(9, 9\) tensor"),
    ]
    for fn, fields, message in cases:
        kernel = _error_kernel(fn, fields)
        with pytest.raises(ti.TaichiTypeError, match=message):
            kernel()

    @ti.kernel
    def runtime_leg(leg: ti.i32):
        C9[None] = tt.tensor4_mode(C9[None], M[None], leg)

    with pytest.raises(ti.TaichiTypeError, match="leg must be a Python int 0 to 3"):
        runtime_leg(1)
