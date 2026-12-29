# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Operations with a native and an inline form: which one a kernel gets, and that the two agree.

``_native.available()`` says, without raising, whether the code being traced
can hold a native statement. A route that asks it takes the inline form in
forward- and reverse-mode kernels and on backends without native bodies; the
``native=True`` keywords that insert a native statement directly stay strict.
The native body of ``tensors.inverse3_det`` is compared with its inline form
on the oracle fixtures, under every inline policy, with and without fast math.
"""

import os
import re
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi as ti
from taichi.lang import impl
from taichi.lang.enums import AutodiffMode
from taichi.nw import _kin_pullback, _native
from taichi.nw import kinematics as k
from taichi.nw import tensors as t
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases
from tests.python.test_nw_ir import _last_ir_block
from tests.python.test_nw_tensors import _ptx_definitions

NATIVE_ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f32, ti.f64]
POLICIES = ["default", "inline", "outline"]
NATIVE_STATEMENT = re.compile(r"\bnw\.\w+<f(?:32|64)>")


def _np(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


def _spy(monkeypatch):
    """Record ``(operation, autodiff mode of the kernel)`` of every native statement inserted."""
    inserted = []
    insert = _native.insert

    def spy(op_name, inputs, public_name):
        inserted.append((op_name, impl.get_runtime().current_kernel.autodiff_mode))
        return insert(op_name, inputs, public_name)

    monkeypatch.setattr(_native, "insert", spy)
    return inserted


# ---- _native.available() ----


# Weights of the loss, one per entry of the 9x9 result, all different.
_WEIGHTS = (np.arange(81).reshape(9, 9) % 7 + 1.0) / 4.0
_W = [[float(_WEIGHTS[i, j]) for j in range(9)] for i in range(9)]


def _mode2_fields(dtype=ti.f64, mode="reverse"):
    """Scalar fields holding the 81 entries of C and the 9 of B, and the loss. Forward mode
    takes one scalar field as its parameter, so the operands are assembled in the kernel."""
    options = {"needs_dual": True} if mode == "forward" else {"needs_grad": True}
    C = ti.field(dtype, shape=81, **options)
    B = ti.field(dtype, shape=9, **options)
    loss = ti.field(dtype, shape=(), **options)
    rng = np.random.default_rng(63)
    c = rng.standard_normal((9, 9))
    b = rng.standard_normal((3, 3))
    C.from_numpy(c.ravel().astype(_np(dtype)))
    B.from_numpy(b.ravel().astype(_np(dtype)))
    return C, B, loss, C.to_numpy().astype(np.float64).reshape(9, 9), B.to_numpy().astype(np.float64).reshape(3, 3)


def _mode2_kernel(C, B, loss, native, seen=None):
    """``loss = sum_ij w_ij E_ij`` with ``E`` the mode products of ``C`` with ``B`` on legs 0 and 2,
    taken through the route of ``pk1_to_pk2_pullback``."""

    def probe():
        if seen is not None:
            seen.append((impl.get_runtime().current_kernel.autodiff_mode, _native.available()))

    @ti.kernel
    def run():
        probe()
        Cm = ti.Matrix([[C[9 * i + j] for j in range(9)] for i in range(9)])
        Bm = ti.Matrix([[B[3 * i + j] for j in range(3)] for i in range(3)])
        E = _kin_pullback._mode2(Cm, Bm, native)
        for i, j in ti.static(ti.ndrange(9, 9)):
            loss[None] += E[i, j] * _W[i][j]

    return run


def _mode2_loss(c, b):
    E = np.einsum("im,kn,mjnl->ijkl", b, b, c.reshape(3, 3, 3, 3)).reshape(9, 9)
    return float(np.sum(_WEIGHTS * E))


def _mode2_grad_c(b):
    return np.einsum("ijkl,im,kn->mjnl", _WEIGHTS.reshape(3, 3, 3, 3), b, b).reshape(9, 9)


# A direction whose entries are exact in f32, as the forward-mode seed is stored in f32.
_DIRECTION = np.random.default_rng(64).integers(-8, 9, (9, 9)) / 4.0


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_available_follows_the_mode_of_the_kernel(monkeypatch):
    """True in a primal kernel, False in its reverse- and forward-mode kernels. The route of
    pk1_to_pk2_pullback inserts the native statement in the primal kernel only, and the
    derivative kernels give the value and the derivatives of the inline form."""
    inserted = _spy(monkeypatch)
    seen = []
    C, B, loss, c, b = _mode2_fields()
    run = _mode2_kernel(C, B, loss, True, seen)
    run()
    assert seen == [(AutodiffMode.NONE, True)]
    assert inserted == [("tensor4_mode2", AutodiffMode.NONE)]
    np.testing.assert_allclose(loss[None], _mode2_loss(c, b), rtol=1e-12)

    loss[None] = 0
    loss.grad[None] = 1
    run.grad()
    assert seen[-1] == (AutodiffMode.REVERSE, False)
    np.testing.assert_allclose(C.grad.to_numpy().reshape(9, 9), _mode2_grad_c(b), rtol=1e-12)

    seen_forward = []
    C, B, loss, c, b = _mode2_fields(mode="forward")
    run = _mode2_kernel(C, B, loss, True, seen_forward)
    with ti.ad.FwdMode(loss=loss, param=C, seed=list(_DIRECTION.ravel())):
        run()
    assert seen_forward == [(AutodiffMode.FORWARD, False)]
    np.testing.assert_allclose(loss[None], _mode2_loss(c, b), rtol=1e-12)
    np.testing.assert_allclose(loss.dual[None], np.sum(_mode2_grad_c(b) * _DIRECTION), rtol=1e-11)
    # No native statement was inserted for either derivative kernel.
    assert inserted == [("tensor4_mode2", AutodiffMode.NONE)]


@test_utils.test(exclude=[ti.cpu, ti.cuda, ti.amdgpu], default_fp=ti.f32)
def test_available_is_false_without_native_bodies(monkeypatch):
    """On a backend without native bodies the route takes the inline form, with no error."""
    inserted = _spy(monkeypatch)
    seen = []
    C, B, loss, c, b = _mode2_fields(ti.f32)
    _mode2_kernel(C, B, loss, True, seen)()
    assert seen == [(AutodiffMode.NONE, False)] and inserted == []
    np.testing.assert_allclose(loss[None], _mode2_loss(c, b), rtol=0, atol=2e-3)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64, print_ir=True)
@pytest.mark.parametrize("mode", ["primal", "reverse", "forward"])
def test_no_native_statement_in_the_ir_of_a_derivative_kernel(capfd, mode):
    """The printed IR of the primal kernel holds the native statement, that of its reverse- and
    forward-mode kernels none."""
    C, B, loss, c, b = _mode2_fields(mode=mode)
    run = _mode2_kernel(C, B, loss, True)
    capfd.readouterr()
    if mode == "forward":
        # Inside the context the kernel is compiled in forward mode only.
        with ti.ad.FwdMode(loss=loss, param=C, seed=list(_DIRECTION.ravel())):
            run()
    else:
        run()
        if mode == "reverse":
            primal = capfd.readouterr().out
            assert NATIVE_STATEMENT.search(primal)
            loss.grad[None] = 1
            run.grad()
    out = capfd.readouterr().out
    assert "kernel {" in out, "no IR was printed"
    if mode == "primal":
        assert ": nw.tensor4_mode2<f64>" in _last_ir_block(out)
    else:
        assert not NATIVE_STATEMENT.search(out), out[-4000:]


# ---- the inline form of inverse3_det in derivative kernels ----

# The status of inverse3_det tests exponent bits, a bit cast, for which autodiff has no rule.
# A kernel that keeps only the determinant never reaches the casts: they are removed as dead
# code before the derivative is built. A kernel that keeps the status, or the inverse, whose
# entries are selected by the status, keeps them.
_DERIVATIVE_OUTCOME = {"det": "compiled", "status": "refused", "inverse": "refused"}
_DET_MATRIX = np.array([[2.0, 0.5, -0.25], [0.125, 4.0, 0.75], [-0.5, 0.25, 8.0]])
_DET_DIRECTION = np.array([[1.0, -2.0, 0.5], [0.25, 1.5, -1.0], [2.0, -0.5, 0.75]])


def _cofactor(a):
    return np.linalg.det(a) * np.linalg.inv(a).T


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
@pytest.mark.parametrize("kept", sorted(_DERIVATIVE_OUTCOME))
@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_inline_inverse_in_a_derivative_kernel(mode, kept):
    """Which uses of the inline inverse3_det a reverse- or forward-mode kernel accepts: the
    determinant alone compiles and has the cofactor as its derivative; a kept status or a
    kept inverse is refused by the compiler."""
    options = {"needs_dual": True} if mode == "forward" else {"needs_grad": True}
    A = ti.field(ti.f64, shape=9, **options)
    loss = ti.field(ti.f64, shape=(), **options)
    code = ti.field(ti.i32, shape=())
    A.from_numpy(_DET_MATRIX.ravel())

    @ti.kernel
    def run():
        M = ti.Matrix([[A[3 * i + j] for j in range(3)] for i in range(3)])
        B, d, s = t.inverse3_det(M)
        if ti.static(kept == "inverse"):
            loss[None] += B[0, 1]
        else:
            loss[None] += d
        if ti.static(kept == "status"):
            code[None] = s

    def derivative():
        if mode == "forward":
            with ti.ad.FwdMode(loss=loss, param=A, seed=list(_DET_DIRECTION.ravel())):
                run()
        else:
            run()
            loss.grad[None] = 1
            run.grad()

    try:
        derivative()
        outcome = "compiled"
    except RuntimeError:
        outcome = "refused"
    assert outcome == _DERIVATIVE_OUTCOME[kept], (mode, kept)
    if outcome == "compiled":
        np.testing.assert_allclose(loss[None], np.linalg.det(_DET_MATRIX), rtol=1e-14)
        if mode == "forward":
            np.testing.assert_allclose(loss.dual[None], np.sum(_cofactor(_DET_MATRIX) * _DET_DIRECTION), rtol=1e-13)
        else:
            np.testing.assert_allclose(A.grad.to_numpy().reshape(3, 3), _cofactor(_DET_MATRIX), rtol=1e-13)


# ---- kinematics.pk1_to_pk2_pullback(native=True) ----


def _pullback_inputs(dtype, count=32):
    rng = np.random.default_rng(1463)
    F = np.eye(3) + 0.2 * rng.uniform(-1, 1, (count, 3, 3))
    P = rng.standard_normal((count, 3, 3))
    A = rng.standard_normal((count, 9, 9))
    # One singular, one inverted and one non-finite deformation gradient.
    F[1] = np.diag([0.0, 1.0, 1.0])
    F[2] = np.diag([-1.0, 1.0, 1.0])
    F[3, 0, 0] = np.inf
    return [x.astype(_np(dtype)) for x in (P, A, F)]


def _pullback(dtype, native):
    P, A, F = _pullback_inputs(dtype)
    n = len(F)
    Pf = ti.Matrix.field(3, 3, dtype, shape=n)
    Af = ti.Matrix.field(9, 9, dtype, shape=n)
    Ff = ti.Matrix.field(3, 3, dtype, shape=n)
    S = ti.Matrix.field(3, 3, dtype, shape=n)
    K = ti.Matrix.field(9, 9, dtype, shape=n)
    status = ti.field(ti.i32, shape=n)
    for f, a in ((Pf, P), (Af, A), (Ff, F)):
        f.from_numpy(a)

    @ti.kernel
    def run():
        for i in range(n):
            S[i], K[i], status[i] = k.pk1_to_pk2_pullback(Pf[i], Af[i], Ff[i], native)

    run()
    return S.to_numpy(), K.to_numpy(), status.to_numpy()


def _check_pullback_routes(dtype, monkeypatch):
    inserted = _spy(monkeypatch)
    S0, K0, s0 = _pullback(dtype, False)
    assert inserted == []
    S1, K1, s1 = _pullback(dtype, True)
    assert inserted == [("pk1_to_pk2_pullback", AutodiffMode.NONE)]
    # The stress, the corrections and the status are the same code in both routes.
    np.testing.assert_array_equal(s1, s0)
    assert list(s0[:4]) == [k.STATUS_OK, k.STATUS_SINGULAR, k.STATUS_INVERTED, k.STATUS_NONFINITE]
    ok = s0 == k.STATUS_OK
    assert ok.sum() == len(s0) - 3
    eps = np.finfo(_np(dtype)).eps
    np.testing.assert_allclose(S1[ok], S0[ok], rtol=0, atol=64 * eps * np.abs(S0[ok]).max())
    np.testing.assert_allclose(K1[ok], K0[ok], rtol=0, atol=256 * eps * np.abs(K0[ok]).max())


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_pullback_native_route_matches_inline_precise(dtype, monkeypatch):
    _check_pullback_routes(dtype, monkeypatch)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_pullback_native_route_matches_inline_fast(dtype, monkeypatch):
    _check_pullback_routes(dtype, monkeypatch)


@test_utils.test(arch=ti.cpu)
def test_pullback_native_flag_must_be_a_bool():
    F = ti.Matrix.field(3, 3, ti.f64, shape=())

    @ti.kernel
    def run():
        k.pk1_to_pk2_pullback(F[None], ti.Matrix.zero(ti.f64, 9, 9), F[None], 1)

    with pytest.raises(ti.TaichiTypeError, match="native must be"):
        run()


# ---- tensors.inverse3_det(native=True) ----

_FLAGS = [(False, "zero"), (True, "zero"), (False, "nan"), (True, "nan")]
_POSITIVE = [positive for positive, _ in _FLAGS]
_FILL = [fill for _, fill in _FLAGS]
_QUIET_NAN = {ti.f32: (np.uint32, 0x7FC00000), ti.f64: (np.uint64, 0x7FF8000000000000)}


def _fixture_cases(dtype):
    """The oracle cases of this dtype, as ``(family, A, det, inverse)``."""
    out = []
    for case in cases("inverse3_det"):
        family = case["family"]
        if dtype == ti.f32 and family in ("small", "large", "overflow"):
            continue
        if family.endswith("64") and dtype != ti.f64 or family.endswith("32") and dtype != ti.f32:
            continue
        out.append((family, np.asarray(case["A"], dtype=_np(dtype)), case.get("det"), case.get("inverse")))
    return out


def _inverse_inputs(dtype, exact):
    """``(matrices, number of oracle fixtures)``: the fixtures, then one non-finite entry at
    every position, then well-conditioned random matrices. With ``exact`` (no fast math) also
    matrices that are singular although their products are not representable: there the
    determinant is zero only if no product is fused into a subtraction."""
    fp = _np(dtype)
    fixtures = [a for _, a, _, _ in _fixture_cases(dtype)]
    data = list(fixtures)
    for value in (np.nan, np.inf, -np.inf):
        for i, j in np.ndindex(3, 3):
            a = np.eye(3, dtype=fp)
            a[i, j] = value
            data.append(a)
    rng = np.random.default_rng(363)
    for _ in range(64):
        data.append((np.eye(3) + rng.uniform(-0.25, 0.25, (3, 3))).astype(fp))
    if exact:
        for _ in range(16):
            row = rng.uniform(0.1, 1.0, 3).astype(fp)
            other = rng.uniform(0.1, 1.0, 3).astype(fp)
            for position in range(3):
                rows = [row, row, row]
                rows[position] = other
                data.append(np.array(rows, dtype=fp))
    return np.array(data, dtype=fp), len(fixtures)


def _inverse_both(dtype, data, policy):
    """Outputs of both forms for the four flag combinations: ``[form][flags]`` arrays."""
    n = len(data)
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    inv = ti.Matrix.field(3, 3, dtype, shape=(2, 4, n))
    det = ti.field(dtype, shape=(2, 4, n))
    status = ti.field(ti.i32, shape=(2, 4, n))
    A.from_numpy(data)

    def kernel(form):
        native = form == 1

        # One kernel per form, so neither result is computed from the other.
        @ti.kernel
        def run():
            for i in range(n):
                for f in ti.static(range(4)):
                    inv[form, f, i], det[form, f, i], status[form, f, i] = t.inverse3_det(
                        A[i], require_positive=_POSITIVE[f], on_failure=_FILL[f], native=native
                    )

        return run

    previous = _native.set_inline_policy(policy)
    try:
        kernel(0)()
        kernel(1)()
    finally:
        _native.set_inline_policy(previous)
    return inv.to_numpy(), det.to_numpy(), status.to_numpy()


def _check_inverse_forms(dtype, policy, exact):
    fp = _np(dtype)
    bits, nan = _QUIET_NAN[dtype]
    eps = np.finfo(fp).eps
    data, n_fixtures = _inverse_inputs(dtype, exact)
    inv, det, status = _inverse_both(dtype, data, policy)
    # Statuses: the same in both forms, for every flag combination. Under fast math this is a
    # property of these inputs, none of which has a determinant within rounding of a test of
    # the status; the exactly singular matrices with inexact products are in the exact set only.
    np.testing.assert_array_equal(status[1], status[0])
    seen = set(status[1].ravel().tolist())
    assert seen == {t.STATUS_OK, t.STATUS_NONFINITE, t.STATUS_SINGULAR}, seen
    for f, (positive, fill) in enumerate(_FLAGS):
        code = status[1, f]
        failed = code != t.STATUS_OK
        assert failed.any() and (~failed).any()
        # Failure fills: the same bits in both forms, and the documented ones.
        native_bits = inv[1, f].view(bits)
        np.testing.assert_array_equal(native_bits[failed], inv[0, f].view(bits)[failed])
        assert np.all(native_bits[failed] == (nan if fill == "nan" else 0))
        # The determinant and the status do not depend on the fill, in either form.
        if fill == "nan":
            np.testing.assert_array_equal(code, status[1, f - 2])
            np.testing.assert_array_equal(det[1, f].view(bits), det[1, f - 2].view(bits))
        if exact:
            # Without fast math the two forms are the same arithmetic in the same order: the
            # determinant has the same bits wherever it is a number, infinities and signed
            # zeros included, also when the status is a failure. Only the payload of a NaN
            # determinant is left to the processor; it is a NaN in both forms or in neither.
            number = ~np.isnan(det[1, f])
            np.testing.assert_array_equal(number, ~np.isnan(det[0, f]))
            np.testing.assert_array_equal(det[1, f].view(bits)[number], det[0, f].view(bits)[number])
            np.testing.assert_array_equal(native_bits, inv[0, f].view(bits))
        else:
            ok = ~failed
            scale = np.abs(inv[0, f][ok]).max(axis=(1, 2), keepdims=True)
            assert np.all(np.abs(inv[1, f][ok] - inv[0, f][ok]) <= 256 * eps * scale)
            np.testing.assert_allclose(det[1, f][ok], det[0, f][ok], rtol=256 * eps, atol=0)
    if exact:
        # The singular matrices with inexact products are rejected by both forms.
        assert np.all(status[:, :, -48:] == t.STATUS_SINGULAR)
    # The native form against the oracle, as the inline form is tested in test_nw_inverse3_det.py.
    for index, (family, a, expected_det, expected_inverse) in enumerate(_fixture_cases(dtype)):
        assert index < n_fixtures
        if family.startswith(("underflow", "tiny")) or float(expected_det) > float(np.finfo(fp).max):
            assert status[1, 0, index] != t.STATUS_OK, family
            continue
        expected = float(expected_det)
        for f, (positive, _) in enumerate(_FLAGS):
            rejected = expected == 0 or (positive and expected < 0)
            assert status[1, f, index] == (t.STATUS_SINGULAR if rejected else t.STATUS_OK), (family, f)
            np.testing.assert_allclose(det[1, f, index], expected, rtol=32 * eps, atol=0)
            if not rejected:
                np.testing.assert_allclose(inv[1, f, index], np.asarray(expected_inverse, float), rtol=32 * eps, atol=0)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_inverse_native_equals_inline_precise(dtype, policy):
    _check_inverse_forms(dtype, policy, exact=True)


@test_utils.test(arch=NATIVE_ARCHS, fast_math=True)
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_inverse_native_matches_inline_fast(dtype, policy):
    _check_inverse_forms(dtype, policy, exact=False)


def _special_determinants(dtype):
    """Matrices whose determinant is -0, -inf, +inf, the smallest positive subnormal and its
    negative, in this order. The subnormal entries are written as bits: once a Taichi program
    exists, the host flushes subnormals in its own arithmetic and comparisons (see below)."""
    fp = _np(dtype)
    bits = _QUIET_NAN[dtype][0]
    big = fp(1e200 if dtype == ti.f64 else 1e30)
    data = np.zeros((5, 3, 3), dtype=fp)
    # Each of the three terms of the expansion is -1 * (+0).
    data[0, :, 0] = -1
    data[1] = np.diag([-big, big, big])
    data[2] = np.diag([big, big, big])
    data[3] = np.eye(3)
    data[4] = np.eye(3)
    data.view(bits)[3, 2, 2] = 1
    data.view(bits)[4, 2, 2] = (bits(1) << bits(8 * fp().itemsize - 1)) | bits(1)
    return data


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_inverse_native_keeps_the_determinant_of_a_failure(dtype, policy):
    """The determinant comes back as computed when the inverse is rejected: a negative zero,
    an infinity of either sign, and a subnormal whose reciprocal overflows. The native form
    gives the bits and the statuses of the inline form.

    Subnormals are read as bits, never compared as numbers. Creating a Taichi program turns
    on flush-to-zero in the host thread; on arm64 that also makes the host treat a subnormal
    operand as zero, so ``x != 0`` is False for a subnormal ``x`` that the device returned."""
    fp = _np(dtype)
    bits, nan = _QUIET_NAN[dtype]
    sign = bits(1) << bits(8 * fp().itemsize - 1)
    data = _special_determinants(dtype)
    assert data.view(bits)[3, 2, 2] == 1 and data.view(bits)[4, 2, 2] == sign | bits(1)
    inv, det, status = _inverse_both(dtype, data, policy)
    np.testing.assert_array_equal(status[1], status[0])
    np.testing.assert_array_equal(det[1].view(bits), det[0].view(bits))
    np.testing.assert_array_equal(inv[1].view(bits), inv[0].view(bits))
    assert np.all(status[1] != t.STATUS_OK)
    # Where the processor keeps subnormals the determinant is the subnormal itself; where it
    # flushes them the determinant is a zero. The inline form says which, and CUDA keeps
    # them in f64.
    kept = bool(det[0].view(bits)[0, 3] != 0)
    if dtype == ti.f64 and impl.current_cfg().arch == ti.cuda:
        assert kept
    for f, (positive, fill) in enumerate(_FLAGS):
        d = det[1, f].view(bits)
        code = status[1, f]
        assert d[0] == sign and code[0] == t.STATUS_SINGULAR
        assert d[1] == np.array(-np.inf, fp).view(bits) and code[1] == t.STATUS_NONFINITE
        assert d[2] == np.array(np.inf, fp).view(bits) and code[2] == t.STATUS_NONFINITE
        if kept:
            # 1 / subnormal overflows: accepted as a determinant, rejected by its reciprocal.
            assert d[3] == 1 and code[3] == t.STATUS_NONFINITE
            assert d[4] == sign | bits(1)
            assert code[4] == (t.STATUS_SINGULAR if positive else t.STATUS_NONFINITE)
        else:
            # Flushed: a zero of either sign, which is singular.
            assert d[3] & ~sign == 0 and d[4] & ~sign == 0
            assert code[3] == code[4] == t.STATUS_SINGULAR
        assert np.all(inv[1, f].view(bits) == (nan if fill == "nan" else 0))


def _native_policy_bits(dtype):
    data = np.concatenate([_inverse_inputs(dtype, True)[0], _special_determinants(dtype)])
    outputs = {policy: _inverse_both(dtype, data, policy) for policy in POLICIES}
    for policy in ("inline", "default"):
        for got, want in zip(outputs[policy], outputs["outline"]):
            assert got[1].tobytes() == want[1].tobytes(), policy


@test_utils.test(arch=NATIVE_ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_inverse_native_policies_give_identical_bits(dtype):
    """A call and an inlined body are the same instructions, so without fast math they give
    the same bits."""
    _native_policy_bits(dtype)


@test_utils.test(arch=NATIVE_ARCHS, default_fp=ti.f64)
def test_inverse_native_is_strict(monkeypatch):
    """native=True inserts one statement and is refused in a derivative kernel; the default
    form inserts none."""
    inserted = _spy(monkeypatch)
    A = ti.Matrix.field(3, 3, ti.f64, shape=(), needs_grad=True)
    out = ti.field(ti.f64, shape=(), needs_grad=True)
    A.from_numpy(np.diag([2.0, 4.0, 8.0]))

    def kernel(native):
        @ti.kernel
        def run():
            B, d, s = t.inverse3_det(A[None], native=native)
            out[None] += B[0, 0] + d

        return run

    inline, native = kernel(False), kernel(True)
    inline()
    assert inserted == [] and out[None] == 64.5
    out[None] = 0
    native()
    assert inserted == [("inverse3_det", AutodiffMode.NONE)] and out[None] == 64.5
    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        native.grad()

    @ti.kernel
    def wrong():
        t.inverse3_det(A[None], native=1)

    with pytest.raises(ti.TaichiTypeError, match="native must be"):
        wrong()


@test_utils.test(exclude=[ti.cpu, ti.cuda, ti.amdgpu], default_fp=ti.f32)
def test_inverse_native_on_other_backends_raises():
    A = ti.Matrix.field(3, 3, ti.f32, shape=())

    @ti.kernel
    def run():
        t.inverse3_det(A[None], native=True)

    with pytest.raises(ti.TaichiSyntaxError, match="native implementation only"):
        run()


@test_utils.test(arch=[ti.cpu], default_fp=ti.f64, print_ir=True)
@pytest.mark.parametrize("sites", [1, 8])
def test_inverse_native_is_one_statement_per_site(capfd, sites):
    A = ti.Matrix.field(3, 3, ti.f64, shape=(4, sites))
    out = ti.Matrix.field(3, 3, ti.f64, shape=4)

    @ti.kernel
    def run():
        for i in range(4):
            acc = ti.Matrix.zero(ti.f64, 3, 3)
            for s in ti.static(range(sites)):
                B, d, code = t.inverse3_det(A[i, s], native=True)
                acc += B * d
            out[i] = acc

    capfd.readouterr()
    run()
    block = _last_ir_block(capfd.readouterr().out)
    assert block.count(": nw.inverse3_det<f64>") == sites


# Compiles one CUDA kernel with one native inverse per point and writes the
# PTX of every module to the working directory.
_INVERSE_PTX_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import taichi as ti
    from taichi.nw import _native
    from taichi.nw import tensors as t

    dtype = getattr(ti, sys.argv[1])
    _native.set_inline_policy(sys.argv[2])
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False, print_kernel_asm=True,
            default_fp=dtype)
    n = 256
    np_dtype = np.float64 if dtype == ti.f64 else np.float32
    A = ti.Matrix.field(3, 3, dtype, shape=n)
    inv = ti.Matrix.field(3, 3, dtype, shape=n)
    det = ti.field(dtype, shape=n)
    status = ti.field(ti.i32, shape=n)
    A.from_numpy(np.broadcast_to(np.diag([2.0, 4.0, 8.0]), (n, 3, 3)).astype(np_dtype))

    @ti.kernel
    def nw_inverse3_once():
        for i in A:
            inv[i], det[i], status[i] = t.inverse3_det(A[i], require_positive=True, native=True)

    nw_inverse3_once()
    assert np.all(status.to_numpy() == 0) and np.all(det.to_numpy() == 64)
    assert np.all(inv.to_numpy() == np.diag([0.5, 0.25, 0.125]))
    ti.reset()
    """
)


def _ptxas_report(path, tmp_path):
    """The register and spill lines of ``ptxas -v`` for one PTX file, or None when ptxas is
    missing or refuses the file."""
    ptxas = shutil.which("ptxas")
    if ptxas is None:
        return None
    result = subprocess.run(
        [ptxas, "-v", str(path), "-o", str(tmp_path / "out.o")], capture_output=True, text=True, timeout=600
    )
    lines = [line for line in (result.stdout + result.stderr).splitlines() if "registers" in line or "spill" in line]
    return lines or None


@pytest.mark.parametrize("dtype", ["f64", "f32"])
@pytest.mark.parametrize("policy", POLICIES)
def test_cuda_inverse_ptx(dtype, policy, tmp_path, record_property):
    """Local memory, loops and double precision in the PTX of the native inverse.

    Inlined (the default on CUDA) the body adds nothing to the kernel's local
    memory: at most its 20 operand values stay there. As a call its body has
    no frame of its own. It has no loop, and the f32 body no f64 instruction.
    The frame size, the declared registers and, where ptxas is installed, its
    register and spill report are recorded as test properties.
    """
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("CUDA not available")
    script = tmp_path / "inverse_ptx.py"
    script.write_text(_INVERSE_PTX_SCRIPT)
    env = dict(os.environ)
    for name in ("TI_NW_CUDA_TARGET", "TI_NW_CUDA_LOOP_UNROLL", "TI_NW_CUDA_SLP", "TI_OFFLINE_CACHE_FILE_PATH", "TI_ARCH"):
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, str(script), dtype, policy], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr

    definitions = {}
    kernel_file = None
    for path in sorted(tmp_path.glob("taichi_kernel_nvptx_*.ptx")):
        text = path.read_bytes().rstrip(b"\0").decode()
        found = _ptx_definitions(text)
        if any("nw_inverse3_once" in name for name in found):
            kernel_file = path
        definitions.update(found)
    kernels = [body for name, body in definitions.items() if "nw_inverse3_once" in name]
    assert len(kernels) == 1, sorted(definitions)
    kernel = kernels[0]
    body_name = f"nw_inverse3_det_{dtype}"
    element = 8 if dtype == "f64" else 4
    depot = sum(int(size) for size in re.findall(r"__local_depot\d+\[(\d+)\]", kernel))
    record_property("kernel_local_depot_bytes", depot)
    for kind in ("f32", "f64", "b32", "b64", "pred"):
        declared = sum(int(m) for m in re.findall(rf"\.reg \.{kind}\s+%\w+<(\d+)>", kernel))
        record_property(f"kernel_declared_{kind}", declared)
    report = _ptxas_report(kernel_file, tmp_path)
    record_property("ptxas", report if report is not None else "not available, or no report")

    if policy == "outline":
        assert body_name in definitions, sorted(definitions)
        body = definitions[body_name]
        assert "__local_depot" not in body, body
        assert not re.search(r"\b(ld|st)\.local\b", body), body
        checked = body
    else:
        # The default policy inlines the body on CUDA, like "inline".
        assert body_name not in definitions, sorted(definitions)
        # 9 inputs, the flags, 9 + 1 + 1 outputs, and room for alignment.
        assert depot <= 28 * element, kernel
        checked = kernel
    # Additional check; it relies on the verbose assembly comments. The kernel's own loop over
    # the points is a grid-stride loop, so the outlined body is the place to look for loops.
    if policy == "outline":
        assert "Loop Header" not in checked, checked
    if dtype == "f32":
        assert not re.search(r"\.reg \.f64|\b\w+\.f64\b|%fd\d", checked), checked
