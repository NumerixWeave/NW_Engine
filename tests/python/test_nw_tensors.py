# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.tensors: tensor types, conversions and the native four-leg transform."""

import os
import pathlib
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _native
from taichi.nw import tensors as tt
from tests import test_utils

NATIVE_ARCHS = [ti.cpu, ti.cuda]
MANDEL_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _random_t4(rng, n, minor_symmetric=False):
    C = rng.standard_normal((n, 3, 3, 3, 3))
    if minor_symmetric:
        # Copy entries so that both minor symmetries hold exactly.
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for l in range(3):
                        C[:, i, j, k, l] = C[:, min(i, j), max(i, j), min(k, l), max(k, l)]
    return C


def _transform_ref(C, A):
    return np.einsum("nia,njb,nkc,nld,nabcd->nijkl", A, A, A, A, C)


def _transform_abs_bound(C, A):
    # |A|^4 |C| bounds every product summed into an output entry.
    A = np.abs(A)
    return np.einsum("nia,njb,nkc,nld,nabcd->nijkl", A, A, A, A, np.abs(C))


def _tolerance(dtype, bound):
    # Four nested 3-term mode products: the rounding error of an entry is below
    # about 4 * gamma_3 * bound = 12 u * bound; 32 u keeps a margin without
    # admitting a wrong index (which changes entries by O(bound)).
    u = np.finfo(dtype).eps / 2
    return 32 * u * bound


def _to_mandel(C):
    """(n, 3, 3, 3, 3) minor-symmetric tensors -> (n, 6, 6) Mandel matrices."""
    n = C.shape[0]
    M = np.empty((n, 6, 6))
    for a, (p, q) in enumerate(MANDEL_PAIRS):
        for b, (r, s) in enumerate(MANDEL_PAIRS):
            w = (1.0 if p == q else np.sqrt(2.0)) * (1.0 if r == s else np.sqrt(2.0))
            M[:, a, b] = w * C[:, p, q, r, s]
    return M


def _run_transform(dtype, representation, C_storage, A):
    n = C_storage.shape[0]
    size = C_storage.shape[1]
    C = ti.Matrix.field(size, size, dtype, shape=n)
    Af = ti.Matrix.field(3, 3, dtype, shape=n)
    out = ti.Matrix.field(size, size, dtype, shape=n)
    C.from_numpy(C_storage.astype(np.float64 if dtype == ti.f64 else np.float32))
    Af.from_numpy(A.astype(np.float64 if dtype == ti.f64 else np.float32))

    @ti.kernel
    def run():
        for i in C:
            out[i] = tt.tensor4_transform(C[i], Af[i], representation=representation)

    run()
    return out.to_numpy()


def _np_dtype(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _run_transform_add(dtype, acc, C6, As):
    """acc + sum_s Q_s C Q_s^T through tensor4_transform_add, one static site per As[:, s]."""
    n, sites = As.shape[0], As.shape[1]
    accf = ti.Matrix.field(6, 6, dtype, shape=n)
    Cf = ti.Matrix.field(6, 6, dtype, shape=n)
    Af = ti.Matrix.field(3, 3, dtype, shape=(n, sites))
    out = ti.Matrix.field(6, 6, dtype, shape=n)
    accf.from_numpy(acc.astype(_np_dtype(dtype)))
    Cf.from_numpy(C6.astype(_np_dtype(dtype)))
    Af.from_numpy(As.astype(_np_dtype(dtype)))

    @ti.kernel
    def run():
        for i in Cf:
            a = accf[i]
            for s in ti.static(range(sites)):
                a = tt.tensor4_transform_add(a, Cf[i], Af[i, s])
            out[i] = a

    run()
    return out.to_numpy()


def _mandel_case(rng, n, sites=1):
    """Non-zero accumulators, Mandel operators without major symmetry and
    general (non-symmetric, non-orthogonal) matrices A, as float64 arrays."""
    acc = rng.standard_normal((n, 6, 6))
    C = _random_t4(rng, n, minor_symmetric=True)
    C6 = _to_mandel(C)
    assert not np.allclose(C6, np.transpose(C6, (0, 2, 1)))
    As = rng.standard_normal((n, sites, 3, 3))
    return acc, C, C6, As


def _add_expected_and_tolerance(dtype, acc, C, As):
    expected = acc.copy()
    bound = np.abs(acc).copy()
    for s in range(As.shape[1]):
        expected += _to_mandel(_transform_ref(C, As[:, s]))
        bound += _to_mandel(_transform_abs_bound(C, As[:, s]))
    # As for the Mandel transform (4 times the transform's tolerance), with
    # the incoming value and every site in the bound. Each site's products
    # join the running sum one by one, which adds at most 6 roundings at the
    # scale of the sum per site; 32 u per site covers them.
    u = np.finfo(_np_dtype(dtype)).eps / 2
    tol = 4 * _tolerance(_np_dtype(dtype), bound) + 32 * u * As.shape[1] * bound
    return expected, tol


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_transform_add_matches_einsum(dtype):
    rng = np.random.default_rng(21)
    n = 32
    acc, C, C6, As = _mandel_case(rng, n)
    # Field operands in, field out: no local is reassigned from the result,
    # unlike the other value tests.
    accf = ti.Matrix.field(6, 6, dtype, shape=n)
    Cf = ti.Matrix.field(6, 6, dtype, shape=n)
    Af = ti.Matrix.field(3, 3, dtype, shape=n)
    out = ti.Matrix.field(6, 6, dtype, shape=n)
    accf.from_numpy(acc.astype(_np_dtype(dtype)))
    Cf.from_numpy(C6.astype(_np_dtype(dtype)))
    Af.from_numpy(As[:, 0].astype(_np_dtype(dtype)))

    @ti.kernel
    def run():
        for i in Cf:
            out[i] = tt.tensor4_transform_add(accf[i], Cf[i], Af[i])

    run()
    result = out.to_numpy()
    expected, tol = _add_expected_and_tolerance(dtype, acc.astype(_np_dtype(dtype)).astype(np.float64), C, As)
    assert np.all(np.abs(result - expected) <= tol)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_transform_add_agrees_with_adding_the_transform(dtype):
    """Same value as acc + tensor4_transform(C, A) up to rounding: the sums run
    in another order, so the results are not compared bit for bit."""
    rng = np.random.default_rng(22)
    n = 32
    acc, C, C6, As = _mandel_case(rng, n)
    accf = ti.Matrix.field(6, 6, dtype, shape=n)
    Cf = ti.Matrix.field(6, 6, dtype, shape=n)
    Af = ti.Matrix.field(3, 3, dtype, shape=n)
    fused = ti.Matrix.field(6, 6, dtype, shape=n)
    separate = ti.Matrix.field(6, 6, dtype, shape=n)
    accf.from_numpy(acc.astype(_np_dtype(dtype)))
    Cf.from_numpy(C6.astype(_np_dtype(dtype)))
    Af.from_numpy(As[:, 0].astype(_np_dtype(dtype)))

    @ti.kernel
    def run():
        for i in Cf:
            fused[i] = tt.tensor4_transform_add(accf[i], Cf[i], Af[i], representation="mandel")
            separate[i] = accf[i] + tt.tensor4_transform(Cf[i], Af[i], representation="mandel")

    run()
    _, tol = _add_expected_and_tolerance(dtype, acc, C, As)
    assert np.all(np.abs(fused.to_numpy() - separate.to_numpy()) <= 2 * tol)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_transform_add_sixteen_terms(dtype):
    rng = np.random.default_rng(23)
    acc, C, C6, As = _mandel_case(rng, 16, sites=16)
    result = _run_transform_add(dtype, acc, C6, As)
    expected, tol = _add_expected_and_tolerance(dtype, acc.astype(_np_dtype(dtype)).astype(np.float64), C, As)
    assert np.all(np.abs(result - expected) <= tol)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_transform_add_with_identity_adds_c_exactly(dtype):
    """With A = I, Q is the identity exactly, every other product is a zero,
    and each output is acc + C rounded once."""
    rng = np.random.default_rng(24)
    n = 16
    acc = rng.standard_normal((n, 6, 6)).astype(_np_dtype(dtype))
    C6 = rng.standard_normal((n, 6, 6)).astype(_np_dtype(dtype))
    eye = np.broadcast_to(np.eye(3), (n, 1, 3, 3)).copy()
    result = _run_transform_add(dtype, acc, C6, eye)
    assert np.array_equal(result, acc + C6)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_transform_add_operand_aliasing_and_runtime_loop():
    """The accumulator may be C itself or the variable that receives the
    result: every operand is copied into a fresh local first. A runtime loop
    carries the accumulator through the operation across iterations."""
    rng = np.random.default_rng(25)
    n, sites = 8, 5
    _, C, C6, As = _mandel_case(rng, n, sites=sites)
    Cf = ti.Matrix.field(6, 6, ti.f64, shape=n)
    Af = ti.Matrix.field(3, 3, ti.f64, shape=(n, sites))
    self_sum = ti.Matrix.field(6, 6, ti.f64, shape=n)
    looped = ti.Matrix.field(6, 6, ti.f64, shape=n)
    Cf.from_numpy(C6)
    Af.from_numpy(As)

    @ti.kernel
    def run(count: ti.i32):
        for i in Cf:
            self_sum[i] = tt.tensor4_transform_add(Cf[i], Cf[i], Af[i, 0])
            a = Cf[i]
            for s in range(count):
                a = tt.tensor4_transform_add(a, Cf[i], Af[i, s])
            looped[i] = a

    run(sites)
    expected, tol = _add_expected_and_tolerance(ti.f64, C6, C, As[:, :1])
    assert np.all(np.abs(self_sum.to_numpy() - expected) <= tol)
    expected, tol = _add_expected_and_tolerance(ti.f64, C6, C, As)
    assert np.all(np.abs(looped.to_numpy() - expected) <= tol)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("policy", ["default", "inline", "outline"])
def test_transform_add_inline_policies_agree(policy):
    rng = np.random.default_rng(26)
    acc, C, C6, As = _mandel_case(rng, 8, sites=4)
    previous = _native.set_inline_policy("outline")
    try:
        reference = _run_transform_add(ti.f64, acc, C6, As)
        _native.set_inline_policy(policy)
        result = _run_transform_add(ti.f64, acc, C6, As)
    finally:
        _native.set_inline_policy(previous)
    _, tol = _add_expected_and_tolerance(ti.f64, acc, C, As)
    assert np.all(np.abs(result - reference) <= 2 * tol)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_transform_add_rejects_bad_operands():
    acc9 = tt.T4(ti.f64).field(shape=())
    C6 = tt.T4_6(ti.f64).field(shape=())
    acc32 = tt.T4_6(ti.f32).field(shape=())
    A = ti.Matrix.field(3, 3, ti.f64, shape=())
    v = ti.Vector.field(3, ti.f64, shape=())

    @ti.kernel
    def wrong_accumulator():
        C6[None] = tt.tensor4_transform_add(acc9[None], C6[None], A[None])

    @ti.kernel
    def mixed():
        C6[None] = tt.tensor4_transform_add(acc32[None], C6[None], A[None])

    @ti.kernel
    def wrong_matrix():
        C6[None] = tt.tensor4_transform_add(C6[None], C6[None], v[None])

    with pytest.raises(ti.TaichiTypeError, match=r"the accumulator \(operand 0\) must be a \(6, 6\) tensor"):
        wrong_accumulator()
    with pytest.raises(ti.TaichiTypeError, match="mix element types"):
        mixed()
    with pytest.raises(ti.TaichiTypeError, match=r"must be a \(3, 3\) tensor"):
        wrong_matrix()
    with pytest.raises(ti.TaichiSyntaxError, match="has no 'full' representation"):

        @ti.kernel
        def full():
            acc9[None] = tt.tensor4_transform_add(acc9[None], acc9[None], A[None], representation="full")

        full()
    with pytest.raises(ti.TaichiSyntaxError, match="representation must be 'mandel'"):

        @ti.kernel
        def unknown():
            C6[None] = tt.tensor4_transform_add(C6[None], C6[None], A[None], representation="voigt")

        unknown()


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_transform_add_has_no_derivative():
    C = tt.T4_6(ti.f64).field(shape=(), needs_grad=True)
    A = ti.Matrix.field(3, 3, ti.f64, shape=(), needs_grad=True)
    out = tt.T4_6(ti.f64).field(shape=(), needs_grad=True)

    @ti.kernel
    def run():
        out[None] = tt.tensor4_transform_add(out[None], C[None], A[None])

    run()
    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        run.grad()


@test_utils.test(exclude=[ti.cpu, ti.cuda, ti.amdgpu], default_fp=ti.f64)
def test_transform_add_on_other_backends_raises():
    C = tt.T4_6(ti.f64).field(shape=())
    A = ti.Matrix.field(3, 3, ti.f64, shape=())

    @ti.kernel
    def run():
        C[None] = tt.tensor4_transform_add(C[None], C[None], A[None])

    with pytest.raises(ti.TaichiSyntaxError, match="native implementation only"):
        run()


def test_storage_types():
    assert tt.T4(ti.f64).n == 9 and tt.T4(ti.f64).m == 9
    assert tt.T4_9(ti.f32).representation == "T4_9"
    assert (tt.T4_6(ti.f64).n, tt.T4_6(ti.f64).m) == (6, 6)
    assert tt.SymT2(ti.f64).n == 6 and tt.SymT2(ti.f64).ndim == 1
    assert tt.pair_index(2, 1) == 7
    for factory in (tt.T4, tt.T4_9, tt.T4_6, tt.SymT2):
        with pytest.raises(ti.TaichiTypeError, match="supports f32 and f64"):
            factory(ti.i32)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_transform_full_matches_einsum(dtype):
    rng = np.random.default_rng(11)
    n = 32
    C = _random_t4(rng, n)
    A = rng.standard_normal((n, 3, 3))
    result = _run_transform(dtype, "full", C.reshape(n, 9, 9), A).reshape(n, 3, 3, 3, 3)
    tol = _tolerance(np.float64 if dtype == ti.f64 else np.float32, _transform_abs_bound(C, A))
    assert np.all(np.abs(result - _transform_ref(C, A)) <= tol)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_transform_mandel_matches_full_transform(dtype):
    rng = np.random.default_rng(12)
    n = 32
    C = _random_t4(rng, n, minor_symmetric=True)
    A = rng.standard_normal((n, 3, 3))
    result = _run_transform(dtype, "mandel", _to_mandel(C), A)
    expected = _to_mandel(_transform_ref(C, A))
    # The Mandel weights are at most 2, the Q matrix entries at most sqrt(2) |A|^2.
    tol = 4 * _tolerance(np.float64 if dtype == ti.f64 else np.float32, _to_mandel(_transform_abs_bound(C, A)))
    assert np.all(np.abs(result - expected) <= tol)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_transform_identity_and_rotation_round_trip():
    rng = np.random.default_rng(13)
    n = 8
    C = _random_t4(rng, n)
    eye = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    same = _run_transform(ti.f64, "full", C.reshape(n, 9, 9), eye)
    assert np.array_equal(same, C.reshape(n, 9, 9))
    Q, _ = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    rotated = _run_transform(ti.f64, "full", C.reshape(n, 9, 9), Q)
    back = _run_transform(ti.f64, "full", rotated, np.transpose(Q, (0, 2, 1)))
    np.testing.assert_allclose(back, C.reshape(n, 9, 9), rtol=0, atol=1e-13 * np.abs(C).max())


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_transform_pullback_with_inverse_deformation_gradient():
    rng = np.random.default_rng(14)
    n = 8
    C = _random_t4(rng, n, minor_symmetric=True)
    F = np.eye(3) + 0.2 * rng.standard_normal((n, 3, 3))
    Finv = np.linalg.inv(F)
    result = _run_transform(ti.f64, "mandel", _to_mandel(C), Finv)
    expected = _to_mandel(_transform_ref(C, Finv))
    tol = 4 * _tolerance(np.float64, _to_mandel(_transform_abs_bound(C, Finv)))
    assert np.all(np.abs(result - expected) <= tol)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_transform_sites_functions_mutation_and_dynamic_index():
    rng = np.random.default_rng(15)
    C = _random_t4(rng, 1)
    A = rng.standard_normal((1, 3, 3))
    B = rng.standard_normal((1, 3, 3))
    Cf = tt.T4(ti.f64).field(shape=())
    Af = ti.Matrix.field(3, 3, ti.f64, shape=())
    Bf = ti.Matrix.field(3, 3, ti.f64, shape=())
    out = tt.T4(ti.f64).field(shape=4)
    diag = ti.field(ti.f64, shape=9)
    Cf.from_numpy(C.reshape(9, 9))
    Af.from_numpy(A[0])
    Bf.from_numpy(B[0])

    @ti.func
    def twice(X, M, N):
        return tt.tensor4_transform(tt.tensor4_transform(X, M), N)

    @ti.kernel
    def run():
        # One iteration, so every value below is a local of one task.
        for _ in range(1):
            out[0] = tt.tensor4_transform(Cf[None], Af[None])
            out[1] = twice(Cf[None], Af[None], Bf[None])
            r = tt.tensor4_transform(Cf[None], Bf[None])
            r[0, 0] += 1.0
            out[2] = r
            for k in range(9):
                diag[k] = r[k, k]
            out[3] = tt.tensor4_transform(Cf[None], Af[None])

    run()
    got = out.to_numpy()
    ra = _transform_ref(C, A).reshape(9, 9)
    rb = _transform_ref(C, B).reshape(9, 9)
    rab = _transform_ref(_transform_ref(C, A), B).reshape(9, 9)
    tol_a = _tolerance(np.float64, _transform_abs_bound(C, A)).reshape(9, 9)
    tol_b = _tolerance(np.float64, _transform_abs_bound(C, B)).reshape(9, 9)
    tol_ab = 2 * _tolerance(np.float64, _transform_abs_bound(_transform_abs_bound(C, A), B)).reshape(9, 9)
    assert np.all(np.abs(got[0] - ra) <= tol_a)
    assert np.all(np.abs(got[1] - rab) <= tol_ab)
    expected_r = rb.copy()
    expected_r[0, 0] += 1.0
    assert np.all(np.abs(got[2] - expected_r) <= tol_b + 1e-15)
    assert np.all(np.abs(diag.to_numpy() - np.diag(expected_r)) <= np.diag(tol_b) + 1e-15)
    assert np.array_equal(got[3], got[0])


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_transform_at_kernel_top_level_feeds_parallel_loop():
    rng = np.random.default_rng(16)
    C = _random_t4(rng, 1)
    A = rng.standard_normal((1, 3, 3))
    Cf = tt.T4(ti.f64).field(shape=())
    Af = ti.Matrix.field(3, 3, ti.f64, shape=())
    out = tt.T4(ti.f64).field(shape=16)
    Cf.from_numpy(C.reshape(9, 9))
    Af.from_numpy(A[0])

    @ti.kernel
    def run():
        r = tt.tensor4_transform(Cf[None], Af[None])
        for i in out:
            out[i] = r * (i + 1)

    run()
    ref = _transform_ref(C, A).reshape(9, 9)
    got = out.to_numpy()
    for i in range(16):
        np.testing.assert_allclose(got[i], ref * (i + 1), rtol=1e-13, atol=1e-13 * np.abs(ref).max() * (i + 1))


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("policy", ["default", "inline", "outline"])
def test_inline_policies_give_identical_results(policy):
    rng = np.random.default_rng(17)
    n = 8
    C = _random_t4(rng, n, minor_symmetric=True)
    A = rng.standard_normal((n, 3, 3))
    previous = _native.set_inline_policy("outline")
    try:
        reference = _run_transform(ti.f64, "mandel", _to_mandel(C), A)
        _native.set_inline_policy(policy)
        result = _run_transform(ti.f64, "mandel", _to_mandel(C), A)
    finally:
        _native.set_inline_policy(previous)
    tol = 4 * _tolerance(np.float64, _to_mandel(_transform_abs_bound(C, A)))
    assert np.all(np.abs(result - reference) <= 2 * tol)


def _check_policies_give_identical_bits(op, dtype):
    """Runs one native operation under the three inline policies on 256
    general points and requires the same bytes from all three. A body kept as
    a call and the same body inlined must be compiled for the same target:
    where one computes a multiply-add as one FMA and the other rounds the
    product first, about 60 % of the elements differ."""
    rng = np.random.default_rng(27)
    n = 256
    size = 9 if op == "full" else 6
    C = rng.standard_normal((n, size, size))
    acc = rng.standard_normal((n, 6, 6))
    A = rng.standard_normal((n, 3, 3))
    outputs = {}
    for policy in ("outline", "inline", "default"):
        previous = _native.set_inline_policy(policy)
        try:
            if op == "acc":
                result = _run_transform_add(dtype, acc, C, A[:, None])
            else:
                result = _run_transform(dtype, op, C, A)
        finally:
            _native.set_inline_policy(previous)
        assert result.dtype == _np_dtype(dtype)
        outputs[policy] = result
    reference = outputs["outline"]
    for policy in ("inline", "default"):
        same = outputs[policy].tobytes() == reference.tobytes()
        bits = np.int32 if reference.dtype == np.float32 else np.int64
        differ = int(np.count_nonzero(outputs[policy].view(bits) != reference.view(bits)))
        assert same, f"{policy} differs from outline in {differ} of {reference.size} elements"


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
@pytest.mark.parametrize("op", ["full", "mandel", "acc"])
def test_inline_policies_give_identical_bits_without_fast_math(op, dtype):
    _check_policies_give_identical_bits(op, dtype)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64, fast_math=True)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
@pytest.mark.parametrize("op", ["full", "mandel", "acc"])
def test_inline_policies_give_identical_bits_with_fast_math(op, dtype):
    _check_policies_give_identical_bits(op, dtype)


# Compiles one kernel with a single Mandel transform per point on CUDA and
# writes the PTX of every module to the working directory.
_MANDEL_PTX_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import taichi as ti
    from taichi.nw import _native
    from taichi.nw import tensors as tt

    dtype = getattr(ti, sys.argv[1])
    _native.set_inline_policy(sys.argv[2])
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False, print_kernel_asm=True)
    n = 256
    C = ti.Matrix.field(6, 6, dtype, shape=n)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    out = ti.Matrix.field(6, 6, dtype, shape=n)
    np_dtype = np.float64 if dtype == ti.f64 else np.float32
    A.from_numpy(np.broadcast_to(np.eye(3), (n, 3, 3)).astype(np_dtype))
    C.from_numpy(np.arange(n * 36).reshape(n, 6, 6).astype(np_dtype))

    @ti.kernel
    def nw_mandel_once():
        for i in C:
            out[i] = tt.tensor4_transform(C[i], A[i], representation="mandel")

    nw_mandel_once()
    # The identity leaves every Mandel operator unchanged, up to the rounding
    # of the sqrt(2) weights.
    np.testing.assert_allclose(out.to_numpy(), C.to_numpy(), rtol=1e-5, atol=1e-5)
    ti.reset()
    """
)


def _ptx_definitions(text):
    """Bodies of the .entry and .func definitions of a PTX module, by name.

    Forward declarations (a parameter list followed by ";") are skipped.
    """
    bodies = {}
    name = None
    lines = text.split("\n")
    k = 0
    while k < len(lines):
        line = lines[k]
        head = re.match(r"^(?:\.visible\s+|\.weak\s+)*\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)", line)
        if head:
            name = head.group(1)
        elif name and line.rstrip().endswith(";") and not line.startswith("\t"):
            name = None
        elif name and line == "{":
            end = lines.index("}", k)
            bodies[name] = "\n".join(lines[k + 1 : end])
            name = None
            k = end
        k += 1
    return bodies


@pytest.mark.parametrize("dtype", ["f64", "f32"])
@pytest.mark.parametrize("policy", ["default", "outline", "inline"])
def test_cuda_mandel_transform_keeps_temporaries_out_of_local_memory(dtype, policy, tmp_path):
    """The Mandel body's loops are marked for full unrolling, so they unroll
    whatever the pipeline's unrolling switch. If they stay rolled, its
    temporaries (qm and tmp, 72
    elements) live in per-thread local memory: the outlined body then has a
    __local_depot and loop headers, an inlined body enlarges the kernel's
    depot beyond its operands, and the transform runs several times slower
    than the same arithmetic written as Taichi code."""
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("CUDA not available")
    script = tmp_path / "mandel_ptx.py"
    script.write_text(_MANDEL_PTX_SCRIPT)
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
        [sys.executable, str(script), dtype, policy],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    definitions = {}
    for path in sorted(tmp_path.glob("taichi_kernel_nvptx_*.ptx")):
        # Taichi's PTX dumps end with a NUL byte.
        text = path.read_bytes().rstrip(b"\0").decode()
        definitions.update(_ptx_definitions(text))
    kernels = [body for name, body in definitions.items() if "nw_mandel_once" in name]
    assert len(kernels) == 1, sorted(definitions)
    body_name = f"nw_tensor4_transform_mandel_{dtype}"

    if policy == "outline":
        # Outlined, the Mandel body is a device function of its own, which
        # must have no stack frame and no local access.
        assert body_name in definitions, sorted(definitions)
        body = definitions[body_name]
        assert "__local_depot" not in body, body
        assert not re.search(r"\b(ld|st)\.local\b", body), body
        # Additional check; it relies on the verbose assembly comments.
        assert "Loop Header" not in body, body
    else:
        # On CUDA the default policy inlines the Mandel body, like "inline".
        # Inlined, the kernel may keep its operand variables (C, A and the
        # result: 81 elements) in local memory, but none of the body's. The
        # limit is the operands plus 9 elements, far less than the smallest
        # temporary (36 elements), which leaves room for alignment padding of
        # the frame.
        assert body_name not in definitions
        element = 8 if dtype == "f64" else 4
        depot = sum(int(size) for size in re.findall(r"__local_depot\d+\[(\d+)\]", kernels[0]))
        assert depot < 90 * element, kernels[0]


# Compiles one kernel with a single full (9x9) transform per point on CUDA
# under the default policy and pipeline, and writes the PTX of every module to
# the working directory.
_FULL_PTX_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import taichi as ti
    from taichi.nw import tensors as tt

    dtype = getattr(ti, sys.argv[1])
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False, print_kernel_asm=True)
    n = 256
    C = ti.Matrix.field(9, 9, dtype, shape=n)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    out = ti.Matrix.field(9, 9, dtype, shape=n)
    np_dtype = np.float64 if dtype == ti.f64 else np.float32
    A.from_numpy(np.broadcast_to(np.eye(3), (n, 3, 3)).astype(np_dtype))
    C.from_numpy(np.arange(n * 81).reshape(n, 9, 9).astype(np_dtype))

    @ti.kernel
    def nw_full_once():
        for i in C:
            out[i] = tt.tensor4_transform(C[i], A[i], representation="full")

    nw_full_once()
    # The identity leaves every operator unchanged.
    np.testing.assert_allclose(out.to_numpy(), C.to_numpy(), rtol=1e-6, atol=1e-6)
    ti.reset()
    """
)


@pytest.mark.parametrize("dtype", ["f64", "f32"])
def test_cuda_full_transform_stays_rolled(dtype, tmp_path):
    """The full body is designed to stay rolled: unrolled in f64 it would keep
    about 290 32-bit registers live, more than the 255 of a CUDA thread. Its
    loops are marked to stay rolled, so with the CUDA pipeline's unrolling on
    (the default) the outlined body still has its 14 loops (three or four
    nested per mode product, four products) and keeps its two 81-element
    temporaries in local memory."""
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("CUDA not available")
    script = tmp_path / "full_ptx.py"
    script.write_text(_FULL_PTX_SCRIPT)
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
        [sys.executable, str(script), dtype], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr

    definitions = {}
    for path in sorted(tmp_path.glob("taichi_kernel_nvptx_*.ptx")):
        definitions.update(_ptx_definitions(path.read_bytes().rstrip(b"\0").decode()))
    body_name = f"nw_tensor4_transform_full_{dtype}"
    # On CUDA the full body is outlined by default (a device function).
    assert body_name in definitions, sorted(definitions)
    body = definitions[body_name]
    # It relies on the verbose assembly comments, one per loop header.
    assert body.count("Loop Header") >= 14, body
    element = 8 if dtype == "f64" else 4
    depot = sum(int(size) for size in re.findall(r"__local_depot\d+\[(\d+)\]", body))
    assert depot >= 2 * 81 * element, body


# Compiles two CUDA kernels that sum four Mandel transforms per point, one
# with tensor4_transform_add and one with acc += tensor4_transform, under the
# default policy and fast math (Taichi's default), and writes the PTX of every
# module to the working directory.
_MANDEL_ADD_PTX_SCRIPT = textwrap.dedent(
    """
    import numpy as np
    import taichi as ti
    from taichi.nw import tensors as tt

    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, offline_cache=False, print_kernel_asm=True)
    n, sites = 256, 4
    C = tt.T4_6(ti.f64).field(shape=n)
    A = ti.Matrix.field(3, 3, ti.f64, shape=(n, sites))
    out = tt.T4_6(ti.f64).field(shape=(2, n))
    C.from_numpy(np.arange(n * 36, dtype=np.float64).reshape(n, 6, 6))
    A.from_numpy(np.broadcast_to(np.eye(3), (n, sites, 3, 3)).copy())

    @ti.kernel
    def nw_add_sites():
        for i in C:
            acc = C[i] * 0
            for s in ti.static(range(sites)):
                acc = tt.tensor4_transform_add(acc, C[i], A[i, s])
            out[0, i] = acc

    @ti.kernel
    def nw_plus_sites():
        for i in C:
            acc = C[i] * 0
            for s in ti.static(range(sites)):
                acc += tt.tensor4_transform(C[i], A[i, s], representation="mandel")
            out[1, i] = acc

    nw_add_sites()
    nw_plus_sites()
    # With A = I each site adds C exactly, so both kernels give 4 C.
    got = out.to_numpy()
    assert np.array_equal(got[0], 4 * C.to_numpy()), "tensor4_transform_add"
    assert np.array_equal(got[1], 4 * C.to_numpy()), "acc += tensor4_transform"
    ti.reset()
    """
)

_F64_ADD = re.compile(r"\badd(?:\.rn)?\.f64\b")


def test_cuda_transform_add_carries_the_sum_in_fma_chains(tmp_path):
    """On CUDA, under the default policy and fast math, a kernel that sums
    four transforms with tensor4_transform_add has the body inlined (no
    device function), no local memory beyond its operands, and no f64 add
    instruction: each output is one chain of FMAs through the four sites. The
    same kernel written as acc += tensor4_transform adds the sites with
    separate f64 adds after the transforms, 36 per site after the first.

    The module of each kernel is checked as a whole, because Taichi may move
    the loop body of a kernel into a device function of the same module
    (function_body)."""
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("CUDA not available")
    script = tmp_path / "mandel_add_ptx.py"
    script.write_text(_MANDEL_ADD_PTX_SCRIPT)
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
        [sys.executable, str(script)], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr

    modules = {}
    for path in sorted(tmp_path.glob("taichi_kernel_nvptx_*.ptx")):
        definitions = _ptx_definitions(path.read_bytes().rstrip(b"\0").decode())
        for kernel in ("nw_add_sites", "nw_plus_sites"):
            if any(kernel in name for name in definitions):
                assert kernel not in modules, sorted(definitions)
                modules[kernel] = definitions
    assert set(modules) == {"nw_add_sites", "nw_plus_sites"}, sorted(p.name for p in tmp_path.iterdir())

    def adds(definitions):
        return sum(len(_F64_ADD.findall(body)) for body in definitions.values())

    accumulating = modules["nw_add_sites"]
    assert not any(name.startswith("nw_tensor4_transform") for name in accumulating), sorted(accumulating)
    depot = sum(int(size) for body in accumulating.values() for size in re.findall(r"__local_depot\d+\[(\d+)\]", body))
    # The frame limit of the single-transform check is reused for this
    # 4-site kernel (117 operand elements per site): an inlined kernel is
    # expected to have no frame at all.
    assert depot < 90 * 8, depot
    assert adds(accumulating) == 0, {name: len(_F64_ADD.findall(body)) for name, body in accumulating.items()}
    assert adds(modules["nw_plus_sites"]) >= 3 * 36


# Compiles one CPU kernel with two Mandel transform sites per point and writes
# its optimized LLVM IR to the working directory.
_MANDEL_CPU_IR_SCRIPT = textwrap.dedent(
    """
    import sys
    import taichi as ti
    from taichi.nw import _native
    from taichi.nw import tensors as tt

    _native.set_inline_policy(sys.argv[1])
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, print_kernel_llvm_ir_optimized=True)
    C = tt.T4_6(ti.f64).field(shape=4)
    A = ti.Matrix.field(3, 3, ti.f64, shape=(4, 2))

    @ti.kernel
    def nw_mandel_twice():
        for i in C:
            C[i] = tt.tensor4_transform(C[i], A[i, 0], representation="mandel") + tt.tensor4_transform(
                C[i], A[i, 1], representation="mandel"
            )

    nw_mandel_twice()
    ti.reset()
    """
)

_MANDEL_CALL = re.compile(r"\bcall\b[^@\n]*@nw_tensor4_transform_mandel_f64\(")


@pytest.mark.parametrize("policy, calls", [("default", 2), ("outline", 2), ("inline", 0)])
def test_cpu_mandel_transform_default_is_a_call(policy, calls, tmp_path):
    """On the CPU the Mandel body stays a call under the default policy: the
    optimized IR of a kernel with two sites keeps one call per site; the
    inline policy removes them."""
    if ti.cpu not in test_utils.expected_archs():
        pytest.skip("CPU not wanted")
    script = tmp_path / "mandel_ir.py"
    script.write_text(_MANDEL_CPU_IR_SCRIPT)
    env = dict(os.environ)
    for name in ("TI_OFFLINE_CACHE_FILE_PATH", "TI_ARCH"):
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, str(script), policy],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    files = [
        p
        for p in sorted(tmp_path.glob("taichi_kernel_cpu_llvm_ir_optimized_*.ll"))
        if "nw_mandel_twice" in p.read_text()
    ]
    assert len(files) == 1, sorted(p.name for p in tmp_path.iterdir())
    assert len(_MANDEL_CALL.findall(files[0].read_text())) == calls


_MANDEL_ADD_CPU_IR_SCRIPT = textwrap.dedent(
    """
    import sys
    import taichi as ti
    from taichi.nw import _native
    from taichi.nw import tensors as tt

    _native.set_inline_policy(sys.argv[1])
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, print_kernel_llvm_ir_optimized=True)
    C = tt.T4_6(ti.f64).field(shape=4)
    A = ti.Matrix.field(3, 3, ti.f64, shape=(4, 2))

    @ti.kernel
    def nw_mandel_add_twice():
        for i in C:
            acc = tt.tensor4_transform_add(C[i], C[i], A[i, 0])
            C[i] = tt.tensor4_transform_add(acc, C[i], A[i, 1])

    nw_mandel_add_twice()
    ti.reset()
    """
)

_MANDEL_ADD_CALL = re.compile(r"\bcall\b[^@\n]*@nw_tensor4_transform_mandel_acc_f64\(")


@pytest.mark.parametrize("policy, calls", [("default", 2), ("outline", 2), ("inline", 0)])
def test_cpu_transform_add_default_is_a_call(policy, calls, tmp_path):
    """On the CPU the accumulating body stays a call under the default
    policy, like the Mandel transform: one call per site."""
    if ti.cpu not in test_utils.expected_archs():
        pytest.skip("CPU not wanted")
    script = tmp_path / "mandel_add_ir.py"
    script.write_text(_MANDEL_ADD_CPU_IR_SCRIPT)
    env = dict(os.environ)
    for name in ("TI_OFFLINE_CACHE_FILE_PATH", "TI_ARCH"):
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, str(script), policy],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    files = [
        p
        for p in sorted(tmp_path.glob("taichi_kernel_cpu_llvm_ir_optimized_*.ll"))
        if "nw_mandel_add_twice" in p.read_text()
    ]
    assert len(files) == 1, sorted(p.name for p in tmp_path.iterdir())
    assert len(_MANDEL_ADD_CALL.findall(files[0].read_text())) == calls


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_transform_rejects_bad_operands():
    C = tt.T4(ti.f64).field(shape=())
    C6 = tt.T4_6(ti.f64).field(shape=())
    A32 = ti.Matrix.field(3, 3, ti.f32, shape=())
    A = ti.Matrix.field(3, 3, ti.f64, shape=())
    v = ti.Vector.field(3, ti.f64, shape=())

    @ti.kernel
    def mixed():
        C[None] = tt.tensor4_transform(C[None], A32[None])

    @ti.kernel
    def wrong_representation():
        C[None] = tt.tensor4_transform(C6[None], A[None])

    @ti.kernel
    def wrong_matrix():
        C[None] = tt.tensor4_transform(C[None], v[None])

    with pytest.raises(ti.TaichiTypeError, match="mix element types"):
        mixed()
    with pytest.raises(ti.TaichiTypeError, match=r"must be a \(9, 9\) tensor"):
        wrong_representation()
    with pytest.raises(ti.TaichiTypeError, match=r"must be a \(3, 3\) tensor"):
        wrong_matrix()
    with pytest.raises(ti.TaichiSyntaxError, match="representation must be"):

        @ti.kernel
        def unknown():
            C[None] = tt.tensor4_transform(C[None], A[None], representation="voigt")

        unknown()


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_transform_has_no_derivative():
    C = tt.T4(ti.f64).field(shape=(), needs_grad=True)
    A = ti.Matrix.field(3, 3, ti.f64, shape=(), needs_grad=True)
    out = tt.T4(ti.f64).field(shape=(), needs_grad=True)

    @ti.kernel
    def run():
        out[None] = tt.tensor4_transform(C[None], A[None])

    run()
    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        run.grad()


@test_utils.test(exclude=[ti.cpu, ti.cuda, ti.amdgpu], default_fp=ti.f64)
def test_transform_on_other_backends_raises():
    C = tt.T4(ti.f64).field(shape=())
    A = ti.Matrix.field(3, 3, ti.f64, shape=())

    @ti.kernel
    def run():
        C[None] = tt.tensor4_transform(C[None], A[None])

    with pytest.raises(ti.TaichiSyntaxError, match="native implementation only"):
        run()


@test_utils.test(default_fp=ti.f64)
def test_field_storage_round_trip_and_shared_t4_t4_9_storage():
    rng = np.random.default_rng(18)
    data = rng.standard_normal((5, 9, 9))
    t4 = tt.T4(ti.f64).field(shape=5)
    t49 = tt.T4_9(ti.f64).field(shape=5)
    t4.from_numpy(data)

    @ti.kernel
    def copy():
        for i in t4:
            t49[i] = t4[i]

    copy()
    assert np.array_equal(t49.to_numpy(), data)

    @ti.kernel
    def entry(i: ti.i32, a: ti.i32, b: ti.i32, c: ti.i32, d: ti.i32) -> ti.f64:
        return tt.t4_get(t4[i], a, b, c, d)

    assert entry(3, 2, 1, 0, 2) == data[3, tt.pair_index(2, 1), tt.pair_index(0, 2)]


@test_utils.test(default_fp=ti.f64, debug=True)
def test_mandel_conversions_and_identities():
    rng = np.random.default_rng(19)
    S = rng.standard_normal((3, 3))
    S = S + S.T
    W = rng.standard_normal((3, 3))
    C = _random_t4(rng, 1, minor_symmetric=True)[0]
    Cf = tt.T4(ti.f64).field(shape=())
    Cf.from_numpy(C.reshape(9, 9))
    out6 = tt.T4_6(ti.f64).field(shape=2)
    out9 = tt.T4(ti.f64).field(shape=2)
    sym = ti.Matrix.field(3, 3, ti.f64, shape=())
    v = tt.SymT2(ti.f64).field(shape=2)

    @ti.kernel
    def run(S: ti.types.matrix(3, 3, ti.f64), W: ti.types.matrix(3, 3, ti.f64)):
        v[0] = tt.matrix_to_mandel(S)
        v[1] = tt.sym_part_to_mandel(W)
        sym[None] = tt.mandel_to_matrix(v[0])
        out6[0] = tt.t4_to_mandel(Cf[None])
        out6[1] = tt.t4_to_mandel(tt.sym_projector_t4(ti.f64))
        out9[0] = tt.mandel_to_t4(out6[0])
        out9[1] = tt.mandel_to_t4(tt.identity_mandel(ti.f64))

    run(ti.Matrix(S), ti.Matrix(W))
    r2 = np.sqrt(2.0)
    expected_v = np.array([S[0, 0], S[1, 1], S[2, 2], r2 * S[0, 1], r2 * S[0, 2], r2 * S[1, 2]])
    np.testing.assert_allclose(v.to_numpy()[0], expected_v, rtol=1e-15, atol=0)
    Wsym = 0.5 * (W + W.T)
    expected_w = np.array([Wsym[0, 0], Wsym[1, 1], Wsym[2, 2], r2 * Wsym[0, 1], r2 * Wsym[0, 2], r2 * Wsym[1, 2]])
    np.testing.assert_allclose(v.to_numpy()[1], expected_w, rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(sym.to_numpy(), S, rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(out6.to_numpy()[0], _to_mandel(C[None])[0], rtol=1e-15, atol=1e-15)
    assert np.array_equal(out6.to_numpy()[1], np.eye(6))
    np.testing.assert_allclose(out9.to_numpy()[0], C.reshape(9, 9), rtol=1e-15, atol=1e-15)
    P = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    P[i, j, k, l] = 0.5 * ((i == k) * (j == l) + (i == l) * (j == k))
    assert np.array_equal(out9.to_numpy()[1], P.reshape(9, 9))


@test_utils.test(default_fp=ti.f64, debug=True)
def test_checked_conversions_reject_asymmetric_input():
    M = ti.Matrix.field(3, 3, ti.f64, shape=())
    C = tt.T4(ti.f64).field(shape=())
    v = tt.SymT2(ti.f64).field(shape=())
    out = tt.T4_6(ti.f64).field(shape=())
    M.from_numpy(np.arange(9.0).reshape(3, 3))
    C.from_numpy(np.arange(81.0).reshape(9, 9))

    @ti.kernel
    def vector():
        v[None] = tt.matrix_to_mandel(M[None])

    @ti.kernel
    def operator():
        out[None] = tt.t4_to_mandel(C[None])

    with pytest.raises(AssertionError, match="symmetric"):
        vector()
    with pytest.raises(AssertionError, match="minor symmetries"):
        operator()
