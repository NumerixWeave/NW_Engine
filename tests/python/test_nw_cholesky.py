# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Native Cholesky factorization and solve of small local matrices."""

import os
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _cholesky as chol
from taichi.nw import _native
from taichi.nw import solvers
from taichi.nw import tensors as tt
from tests import test_utils

NATIVE_ARCHS = [ti.cpu, ti.cuda]
SIZES = [3, 6, 7, 9]
DTYPES = [ti.f64, ti.f32]


def _np_dtype(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _u(dtype):
    return np.finfo(_np_dtype(dtype)).eps / 2


def _spd(rng, count, n, cond):
    """count symmetric positive definite matrices with distinct eigenvalues
    from 1 to cond and random (non-diagonal) eigenvectors."""
    out = np.empty((count, n, n))
    eig = np.logspace(0.0, np.log10(cond), n)
    for p in range(count):
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        a = (q * rng.permutation(eig)) @ q.T
        out[p] = 0.5 * (a + a.T)
    return out


def _matrix_field(dtype, n, shape):
    if n == 6:
        # The Mandel operator type is an ordinary 6x6 matrix field.
        return tt.T4_6(dtype).field(shape=shape)
    return ti.Matrix.field(n, n, dtype, shape=shape)


def _run(dtype, A, b, diag_tol=0.0):
    """Factor every A[p] and solve with b[p] in one kernel; returns L, status, x."""
    count, n = A.shape[0], A.shape[1]
    Af = _matrix_field(dtype, n, count)
    bf = ti.Vector.field(n, dtype, shape=count)
    Lf = ti.Matrix.field(n, n, dtype, shape=count)
    sf = ti.field(ti.i32, shape=count)
    xf = ti.Vector.field(n, dtype, shape=count)
    Af.from_numpy(A.astype(_np_dtype(dtype)))
    bf.from_numpy(b.astype(_np_dtype(dtype)))

    @ti.kernel
    def run():
        for p in Af:
            fac = chol.cholesky_factor(Af[p], diag_tol=diag_tol)
            Lf[p] = fac.l
            sf[p] = fac.status
            xf[p] = chol.cholesky_solve(fac, bf[p])

    run()
    return Lf.to_numpy(), sf.to_numpy(), xf.to_numpy()


def _lower_from(A, upper):
    """A with its strict upper triangle replaced by the value upper."""
    out = A.copy()
    n = A.shape[-1]
    iu = np.triu_indices(n, 1)
    out[:, iu[0], iu[1]] = upper
    return out


def _assert_no_nonfinite(*arrays):
    for a in arrays:
        assert np.all(np.isfinite(a)), a


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("conditioning", ["well", "ill"])
def test_cholesky_well_and_ill_conditioned_spd_matches_numpy(n, dtype, conditioning):
    rng = np.random.default_rng(100 + n)
    count = 16
    if conditioning == "well":
        cond = 10.0
    else:
        cond = 1e8 if dtype == ti.f64 else 1e4
    A = _spd(rng, count, n, cond).astype(_np_dtype(dtype)).astype(np.float64)
    b = rng.standard_normal((count, n)).astype(_np_dtype(dtype)).astype(np.float64)
    L, status, x = _run(dtype, A, b)
    assert np.all(status == solvers.STATUS_OK), status
    iu = np.triu_indices(n, 1)
    assert np.all(L[:, iu[0], iu[1]] == 0.0)

    u = _u(dtype)
    L = L.astype(np.float64)
    x = x.astype(np.float64)
    for p in range(count):
        L_ref = np.linalg.cholesky(A[p])
        x_ref = np.linalg.solve(A[p], b[p])
        norm_a = np.abs(A[p]).max()
        # Backward errors, independent of the conditioning: |L L^T - A| is
        # below about (n + 1) u max |A| entrywise, and each row of A x - b
        # sums n terms of that size times |x|. A wrong index or a sign error
        # is off by O(|A|).
        residual = np.abs(L[p] @ L[p].T - A[p]).max() / norm_a
        assert residual <= 16 * n * u, (p, residual)
        backward = np.abs(A[p] @ x[p] - b[p]).max() / (norm_a * np.abs(x[p]).max() + np.abs(b[p]).max())
        assert backward <= 8 * n * n * u, (p, backward)
        if conditioning == "well":
            # Forward errors, bounded by the condition number 10.
            assert np.abs(L[p] - L_ref).max() <= 64 * n * u * np.abs(L_ref).max(), p
            assert np.abs(x[p] - x_ref).max() <= 64 * n * cond * u * np.abs(x_ref).max(), p


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_cholesky_reads_only_the_lower_triangle(n, dtype):
    """The strict upper triangle of A is never read: large finite garbage and
    NaN there give the same bits as the symmetric matrix, and the matrix is
    not symmetrised (that would change every result)."""
    rng = np.random.default_rng(200 + n)
    count = 16
    A = _spd(rng, count, n, 100.0)
    b = rng.standard_normal((count, n))
    reference = _run(dtype, A, b)
    assert np.all(reference[1] == solvers.STATUS_OK)
    for garbage in (-999.0, np.nan):
        result = _run(dtype, _lower_from(A, garbage), b)
        for got, want in zip(result, reference):
            assert got.tobytes() == want.tobytes(), garbage


def _indefinite_with_positive_diagonal(rng, n, last_pivot):
    """A = L L^T with the last pivot replaced by last_pivot (squared value of
    the last diagonal of L), so the trailing Schur complement of the leading
    (n - 1) block is exactly last_pivot up to rounding, while every diagonal
    entry of A stays positive."""
    L = np.tril(rng.uniform(0.5, 1.5, (n, n)))
    L[-1, :-1] = rng.uniform(1.0, 2.0, n - 1)
    A = L @ L.T
    A[-1, -1] = np.sum(L[-1, :-1] ** 2) + last_pivot
    return A


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_cholesky_non_spd_inputs_report_status_not_spd_no_nan(n, dtype):
    rng = np.random.default_rng(300 + n)
    spd = _spd(rng, 1, n, 10.0)[0]
    zero_diag = spd.copy()
    zero_diag[0, 0] = 0.0
    negative_diag = spd.copy()
    negative_diag[n - 1, n - 1] = -1.0
    indefinite = _indefinite_with_positive_diagonal(rng, n, -1.0)
    assert np.all(np.diag(indefinite) > 0) and np.linalg.eigvalsh(indefinite).min() < 0
    tol = 1e-2
    small_pivot = _indefinite_with_positive_diagonal(rng, n, 0.5 * tol)
    assert np.linalg.eigvalsh(small_pivot).min() > 0
    # Finite entries whose squares overflow: the diagonal value becomes -inf.
    big = 1e200 if dtype == ti.f64 else 1e30
    overflow = np.eye(n)
    overflow[n - 1, 0] = big
    overflow[0, n - 1] = big

    A = np.stack([zero_diag, negative_diag, indefinite, overflow])
    b = rng.standard_normal((A.shape[0], n))
    L, status, x = _run(dtype, A, b)
    assert np.all(status == solvers.STATUS_NOT_SPD), status
    assert np.all(L == 0.0) and np.all(x == 0.0)

    L, status, x = _run(dtype, small_pivot[None], b[:1], diag_tol=tol)
    assert status[0] == solvers.STATUS_NOT_SPD
    assert np.all(L == 0.0) and np.all(x == 0.0)
    # The same matrix factors without the tolerance: the tolerance is what fails.
    L, status, x = _run(dtype, small_pivot[None], b[:1], diag_tol=0.0)
    assert status[0] == solvers.STATUS_OK
    _assert_no_nonfinite(L, x)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_cholesky_relative_threshold_as_caller_policy(n, dtype):
    """A relative threshold c * max(1, max |H|) over the full matrix is the
    caller's: computed in the kernel and passed as a device diag_tol. A
    positive semi-definite matrix of rank n - 1 then fails, and a positive
    definite one passes, also when its entries are large."""
    rng = np.random.default_rng(400 + n)
    count = 2
    c = max(1e-12, 64 * n * 2 * _u(dtype))
    # Rank n - 1: pivots of at least 250 except the last, which is zero
    # before rounding.
    L0 = np.tril(rng.uniform(0.5, 1.5, (n, n)))
    L0[-1, -1] = 0.0
    semidefinite = 1e3 * (L0 @ L0.T)
    definite = 1e3 * _spd(rng, 1, n, 10.0)[0]
    A = np.stack([semidefinite, definite])
    Af = _matrix_field(dtype, n, count)
    Lf = ti.Matrix.field(n, n, dtype, shape=count)
    sf = ti.field(ti.i32, shape=count)
    Af.from_numpy(A.astype(_np_dtype(dtype)))

    @ti.kernel
    def run():
        for p in Af:
            H = Af[p]
            scale = ti.cast(1.0, dtype)
            for i in ti.static(range(n)):
                for j in ti.static(range(n)):
                    scale = ti.max(scale, ti.abs(H[i, j]))
            fac = chol.cholesky_factor(H, diag_tol=ti.cast(c, dtype) * scale)
            Lf[p] = fac.l
            sf[p] = fac.status

    run()
    status = sf.to_numpy()
    assert status[0] == solvers.STATUS_NOT_SPD
    assert np.all(Lf.to_numpy()[0] == 0.0)
    assert status[1] == solvers.STATUS_OK


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_cholesky_nonfinite_input_and_rhs_no_nan_leak(n, dtype):
    rng = np.random.default_rng(500 + n)
    spd = _spd(rng, 1, n, 10.0)[0]
    cases = []
    for value in (np.nan, np.inf, -np.inf):
        for i, j in ((0, 0), (n - 1, 0), (n - 1, n - 1)):
            a = spd.copy()
            a[i, j] = value
            cases.append(a)
    A = np.stack(cases)
    b = rng.standard_normal((A.shape[0], n))
    L, status, x = _run(dtype, A, b)
    assert np.all(status == solvers.STATUS_NONFINITE), status
    assert np.all(L == 0.0) and np.all(x == 0.0)

    # A non-finite tolerance is a non-finite input too.
    L, status, x = _run(dtype, spd[None], b[:1], diag_tol=float("nan"))
    assert status[0] == solvers.STATUS_NONFINITE
    assert np.all(L == 0.0) and np.all(x == 0.0)

    # A valid factor with a non-finite right-hand side passes it through to
    # the solution, as lu_solve does: the factor's status is OK and is not
    # changed, so a zero solution would look like the solution for b = 0.
    A = np.stack([spd] * 3)
    b = rng.standard_normal((3, n))
    b[0, 0] = np.nan
    b[1, n - 1] = np.inf
    b[2, n // 2] = -np.inf
    L, status, x = _run(dtype, A, b)
    assert np.all(status == solvers.STATUS_OK)
    _assert_no_nonfinite(L)
    for p in range(3):
        assert not np.all(np.isfinite(x[p])), (p, x[p])


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_cholesky_factor_fields_reuse_and_uninitialized_slot(n, dtype):
    rng = np.random.default_rng(600 + n)
    spd = _spd(rng, 1, n, 10.0)[0]
    bad = spd.copy()
    bad[n - 1, n - 1] = -1.0
    Af = _matrix_field(dtype, n, 2)
    Af.from_numpy(np.stack([spd, bad]).astype(_np_dtype(dtype)))
    rhs = rng.standard_normal((2, n))
    bf = ti.Vector.field(n, dtype, shape=2)
    bf.from_numpy(rhs.astype(_np_dtype(dtype)))
    store = solvers.CholeskyFactorFields(n, dtype, 3)
    xf = ti.Vector.field(n, dtype, shape=(3, 2))
    sf = ti.field(ti.i32, shape=3)

    @ti.kernel
    def factor():
        for p in range(2):
            store.store(chol.cholesky_factor(Af[p]), p)

    @ti.kernel
    def solve():
        for p in range(3):
            fac = store.load(p)
            sf[p] = fac.status
            for r in ti.static(range(2)):
                xf[p, r] = chol.cholesky_solve(fac, bf[r])

    factor()
    solve()
    status = sf.to_numpy()
    assert list(status) == [solvers.STATUS_OK, solvers.STATUS_NOT_SPD, solvers.STATUS_UNINITIALIZED]
    x = xf.to_numpy().astype(np.float64)
    A = spd.astype(_np_dtype(dtype)).astype(np.float64)
    b = rhs.astype(_np_dtype(dtype)).astype(np.float64)
    u = _u(dtype)
    for r in range(2):
        x_ref = np.linalg.solve(A, b[r])
        assert np.abs(x[0, r] - x_ref).max() <= 64 * n * 10 * u * np.abs(x_ref).max(), r
    assert not np.allclose(x[0, 0], x[0, 1])
    assert np.all(x[1:] == 0.0)


def _policy_outputs(dtype, n, policy):
    rng = np.random.default_rng(700 + n)
    count = 64
    A = _lower_from(_spd(rng, count, n, 1e3), np.nan)
    b = rng.standard_normal((count, n))
    previous = _native.set_inline_policy(policy)
    try:
        return _run(dtype, A, b)
    finally:
        _native.set_inline_policy(previous)


def _check_policies_give_identical_bits(dtype):
    for n in SIZES:
        outputs = {policy: _policy_outputs(dtype, n, policy) for policy in ("outline", "inline", "default")}
        assert np.all(outputs["outline"][1] == solvers.STATUS_OK)
        for policy in ("inline", "default"):
            for got, want in zip(outputs[policy], outputs["outline"]):
                assert got.tobytes() == want.tobytes(), (n, policy)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_cholesky_inline_policies_bitwise_without_fast_math(dtype):
    _check_policies_give_identical_bits(dtype)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_cholesky_inline_policies_bitwise_with_fast_math(dtype):
    _check_policies_give_identical_bits(dtype)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_cholesky_rejects_bad_operands():
    A34 = ti.Matrix.field(3, 4, ti.f64, shape=())
    A3 = ti.Matrix.field(3, 3, ti.f64, shape=())
    A3_32 = ti.Matrix.field(3, 3, ti.f32, shape=())
    Ai = ti.Matrix.field(3, 3, ti.i32, shape=())
    v4 = ti.Vector.field(4, ti.f64, shape=())
    v3_32 = ti.Vector.field(3, ti.f32, shape=())
    tol32 = ti.field(ti.f32, shape=())

    @ti.kernel
    def non_square():
        chol.cholesky_factor(A34[None])

    @ti.kernel
    def integer():
        chol.cholesky_factor(Ai[None])

    @ti.kernel
    def wrong_length():
        chol.cholesky_solve(chol.cholesky_factor(A3[None]), v4[None])

    @ti.kernel
    def wrong_dtype():
        chol.cholesky_solve(chol.cholesky_factor(A3[None]), v3_32[None])

    @ti.kernel
    def not_a_factor():
        chol.cholesky_solve(A3[None], v4[None])

    @ti.kernel
    def tol_dtype():
        chol.cholesky_factor(A3[None], diag_tol=tol32[None])

    @ti.kernel
    def negative_tol():
        chol.cholesky_factor(A3_32[None], diag_tol=-1.0)

    with pytest.raises(ti.TaichiTypeError, match="square matrix"):
        non_square()
    with pytest.raises(ti.TaichiTypeError, match="supports f32 and f64"):
        integer()
    with pytest.raises(ti.TaichiTypeError, match="rhs must be a 3-vector"):
        wrong_length()
    with pytest.raises(ti.TaichiTypeError, match="rhs must be a 3-vector"):
        wrong_dtype()
    with pytest.raises(ti.TaichiTypeError, match="must be a CholeskyFactor"):
        not_a_factor()
    with pytest.raises(ti.TaichiTypeError, match="diag_tol must be a scalar"):
        tol_dtype()
    with pytest.raises(ti.TaichiTypeError, match="diag_tol must be >= 0"):
        negative_tol()

    # An integer zero is a valid tolerance, like 0.0.
    s = ti.field(ti.i32, shape=())
    A3.from_numpy(np.eye(3))

    @ti.kernel
    def integer_zero_tol():
        s[None] = chol.cholesky_factor(A3[None], diag_tol=0).status

    integer_zero_tol()
    assert s[None] == solvers.STATUS_OK
    with pytest.raises(ti.TaichiSyntaxError, match="only inside kernels"):
        chol.cholesky_factor(A3[None])


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_cholesky_has_no_derivative():
    A = ti.Matrix.field(3, 3, ti.f64, shape=(), needs_grad=True)
    L = ti.Matrix.field(3, 3, ti.f64, shape=(), needs_grad=True)
    A.from_numpy(np.eye(3))

    @ti.kernel
    def run():
        L[None] = chol.cholesky_factor(A[None]).l

    run()
    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        run.grad()


@test_utils.test(exclude=[ti.cpu, ti.cuda, ti.amdgpu], default_fp=ti.f64)
def test_cholesky_on_other_backends_raises():
    A = ti.Matrix.field(3, 3, ti.f64, shape=())
    L = ti.Matrix.field(3, 3, ti.f64, shape=())

    @ti.kernel
    def run():
        L[None] = chol.cholesky_factor(A[None]).l

    with pytest.raises(ti.TaichiSyntaxError, match="native implementation only"):
        run()


# Compiles one serial CUDA kernel that factors one matrix and solves once, and
# writes the PTX of every module to the working directory. The kernel has no
# loop of its own, so a loop in its PTX is a loop of the inlined bodies.
_CHOLESKY_PTX_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import taichi as ti
    from taichi.nw import _cholesky as chol

    dtype = getattr(ti, sys.argv[1])
    n = int(sys.argv[2])
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False, print_kernel_asm=True)
    np_dtype = np.float64 if dtype == ti.f64 else np.float32
    A = ti.Matrix.field(n, n, dtype, shape=())
    b = ti.Vector.field(n, dtype, shape=())
    x = ti.Vector.field(n, dtype, shape=())
    s = ti.field(ti.i32, shape=())
    a = np.eye(n) * n + np.tril(np.full((n, n), 0.5), -1)
    a = np.tril(a) + np.tril(a, -1).T
    A.from_numpy(a.astype(np_dtype))
    b.from_numpy(np.arange(1, n + 1).astype(np_dtype))

    @ti.kernel
    def nw_cholesky_once():
        fac = chol.cholesky_factor(A[None])
        s[None] = fac.status
        x[None] = chol.cholesky_solve(fac, b[None])

    nw_cholesky_once()
    assert s[None] == 0
    np.testing.assert_allclose(a @ x.to_numpy(), np.arange(1, n + 1), rtol=1e-4)
    ti.reset()
    """
)


@pytest.mark.parametrize("dtype", ["f64", "f32"])
@pytest.mark.parametrize("n", [3, 6])
def test_cuda_cholesky_ptx_unrolled_and_linked(dtype, n, tmp_path):
    """On CUDA the default policy inlines both bodies. For n = 3 and 6 they
    must be fully unrolled (their loops are marked for it; a rolled body
    keeps L in local memory) and their square roots must resolve to
    libdevice, not to an external C library function."""
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("CUDA not available")
    script = tmp_path / "cholesky_ptx.py"
    script.write_text(_CHOLESKY_PTX_SCRIPT)
    env = dict(os.environ)
    for name in (
        "TI_NW_CUDA_TARGET",
        "TI_NW_CUDA_LOOP_UNROLL",
        "TI_NW_CUDA_SLP",
        "TI_OFFLINE_CACHE_FILE_PATH",
        "TI_ARCH",
    ):
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, str(script), dtype, str(n)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    texts = [path.read_bytes().rstrip(b"\0").decode() for path in sorted(tmp_path.glob("taichi_kernel_nvptx_*.ptx"))]
    kernel_texts = [text for text in texts if "nw_cholesky_once" in text]
    assert kernel_texts, "no PTX of the kernel was written"
    for text in kernel_texts:
        assert f"nw_cholesky_factor_{dtype}" not in text
        assert f"nw_cholesky_solve_vec_{dtype}" not in text
        assert not re.search(r"\.extern\s+\.func.*\b(sqrt|sqrtf|__nv_\w+)\b", text), text
        # Relies on the verbose assembly comments, as the Mandel check does.
        assert "Loop Header" not in text, text


@ti.func
def _local_matrix(entries: ti.template(), n: ti.template()):
    return ti.Matrix([[entries[i, j] for j in range(n)] for i in range(n)])


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 32])
def test_boundary_orders_and_pressure_scales(dtype, n):
    dt = _np_dtype(dtype)
    base = _spd(np.random.default_rng(43), 1, n, 4)[0]
    expected = np.arange(1, n + 1) / n
    entries = ti.field(dtype, shape=(n, n))
    lower = ti.field(dtype, shape=(n, n))
    rhs = ti.Vector.field(n, dtype, shape=())
    x = ti.Vector.field(n, dtype, shape=())

    @ti.kernel
    def solve(tol: dtype) -> ti.i32:
        fac = chol.cholesky_factor(_local_matrix(entries, n), diag_tol=tol)
        x[None] = chol.cholesky_solve(fac, rhs[None])
        ti.loop_config(serialize=True)
        for i, j in ti.ndrange(n, n):
            lower[i, j] = fac.l[i, j]
        return fac.status

    for scale in ((1e9, 1e11) if dtype == ti.f64 else (1e4, 1e6)):
        a = (base * scale).astype(dt)
        entries.from_numpy(a)
        rhs.from_numpy((a @ expected).astype(dt))
        assert solve(1e-12 * np.max(np.abs(a))) == solvers.STATUS_OK
        factor = lower.to_numpy()
        np.testing.assert_allclose(factor @ factor.T, a, atol=64 * _u(dtype) * abs(a).max(), rtol=0)
        np.testing.assert_allclose(x.to_numpy(), expected, atol=64 * _u(dtype), rtol=0)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_order_limit_and_boolean_tolerance(dtype):
    too_large = ti.field(dtype, shape=(33, 33))
    a = ti.Matrix.field(3, 3, dtype, shape=())

    @ti.kernel
    def oversize():
        chol.cholesky_factor(_local_matrix(too_large, 33))

    @ti.kernel
    def boolean():
        chol.cholesky_factor(a[None], diag_tol=True)

    with pytest.raises(ti.TaichiTypeError, match="size 1 to 32"):
        oversize()
    with pytest.raises(ti.TaichiTypeError, match="diag_tol must be a number"):
        boolean()


def _check_boundary_and_nonfinite(dtype):
    dt = _np_dtype(dtype)
    a = ti.Matrix.field(3, 3, dtype, shape=())
    tol = ti.field(dtype, shape=())
    lower = ti.Matrix.field(3, 3, dtype, shape=())

    @ti.kernel
    def run() -> ti.i32:
        fac = chol.cholesky_factor(a[None], diag_tol=tol[None])
        lower[None] = fac.l
        return fac.status

    @ti.kernel
    def literal(value: ti.template()) -> ti.i32:
        return chol.cholesky_factor(a[None], diag_tol=value).status

    def check(matrix, threshold, expected):
        a.from_numpy(matrix)
        tol[None] = threshold
        assert run() == expected
        if expected:
            np.testing.assert_array_equal(lower.to_numpy(), 0)
        else:
            np.testing.assert_allclose(lower.to_numpy(), np.linalg.cholesky(matrix), atol=8 * _u(dtype))

    # The second reduced diagonal is A[1,1] - 1 exactly.
    good = np.array([[4, 2, 1], [2, 3, 1], [1, 1, 4]], dt)
    check(good, 1, solvers.STATUS_OK)
    info = np.finfo(dt)
    large = np.eye(3, dtype=dt) * dt(2.0 ** (info.maxexp - 1))
    large[2, 0] = large[0, 2] = info.smallest_subnormal
    check(large, 0, solvers.STATUS_OK)
    for i, j in np.ndindex(good.shape):
        for value in (np.nan, np.inf, -np.inf):
            bad = good.copy()
            bad[i, j] = value
            check(bad, 0, solvers.STATUS_NONFINITE if i >= j else solvers.STATUS_OK)
    for value in (float("nan"), float("inf")):
        assert literal(value) == solvers.STATUS_NONFINITE
    check(good, 2, solvers.STATUS_NOT_SPD)
    check(good, -1, solvers.STATUS_NOT_SPD)
    check(np.zeros_like(good), 0, solvers.STATUS_NOT_SPD)
    for value in (np.nan, np.inf, -np.inf):
        check(good, value, solvers.STATUS_NONFINITE)
        bad = good.copy()
        bad[0, 0] = -1
        bad[2, 1] = value
        check(bad, 0, solvers.STATUS_NONFINITE)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_boundary_and_nonfinite_fast(dtype):
    _check_boundary_and_nonfinite(dtype)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_boundary_and_nonfinite_strict(dtype):
    _check_boundary_and_nonfinite(dtype)


@test_utils.test(arch=NATIVE_ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_solve_has_no_derivative(dtype):
    stored = solvers.CholeskyFactorFields(3, dtype, 1)
    b = ti.Vector.field(3, dtype, shape=(), needs_grad=True)
    x = ti.Vector.field(3, dtype, shape=(), needs_grad=True)

    @ti.kernel
    def run():
        x[None] = chol.cholesky_solve(stored.load(0), b[None])

    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        run.grad()
