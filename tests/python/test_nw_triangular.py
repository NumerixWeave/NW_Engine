# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Signed local and field-backed triangular solves."""

import itertools
import re

import numpy as np
import pytest

import taichi as ti
from taichi.lang.field import ScalarField
from taichi.nw import _native, _triangular as tri
from tests import test_utils
from tests.python.test_nw_ir import _last_ir_block
from tests.python.test_nw_tensors import _ptx_definitions

ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f32, ti.f64]


def _np(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


def _reference(a, b, lower, trans, unit):
    t = np.tril(a) if lower else np.triu(a)
    if unit:
        np.fill_diagonal(t, 1)
    return np.linalg.solve((t.T if trans else t).astype(np.float64), b.astype(np.float64))


def _local(dtype, matrices, rhs, tolerances, lower, trans, unit):
    count, n = rhs.shape
    a = ti.Matrix.field(n, n, dtype, shape=count)
    b = ti.Vector.field(n, dtype, shape=count)
    x = ti.Vector.field(n, dtype, shape=count)
    tol = ti.field(dtype, shape=count)
    status = ti.field(ti.i32, shape=count)
    a.from_numpy(matrices)
    b.from_numpy(rhs)
    tol.from_numpy(tolerances)

    @ti.kernel
    def solve():
        for i in a:
            v, s = tri.triangular_solve(a[i], b[i], lower=lower, trans=trans, unit_diagonal=unit, diag_tol=tol[i])
            x[i] = v
            status[i] = s

    solve()
    return x.to_numpy(), status.to_numpy()


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 3, 6, 7, 8, 9, 16])
@pytest.mark.parametrize("lower,trans,unit", list(itertools.product([False, True], repeat=3)))
def test_all_triangle_modes(dtype, n, lower, trans, unit):
    dt = _np(dtype)
    rng = np.random.default_rng(19)
    a = rng.uniform(-0.25, 0.25, (3, n, n)).astype(dt)
    b = rng.normal(size=(3, n)).astype(dt)
    diag = np.diag_indices(n)
    for i, matrix in enumerate(a):
        matrix[diag] = -np.arange(1, n + 1)
        if i == 2:
            scale = np.geomspace(1, 1e-4 if dtype == ti.f32 else 1e-8, n)
            matrix *= np.minimum.outer(scale, scale)
        ignored = np.triu_indices(n, 1) if lower else np.tril_indices(n, -1)
        matrix[ignored] = [1e5, np.nan, np.inf][i]
        if unit:
            matrix[diag] = [0, -7.5, np.nan][i]
    x, status = _local(dtype, a, b, np.zeros(3, dt), lower, trans, unit)
    assert np.all(status == 0)
    expected = [_reference(ai, bi, lower, trans, unit) for ai, bi in zip(a, b)]
    np.testing.assert_allclose(x, expected, rtol=32 * np.finfo(dt).eps, atol=32 * np.finfo(dt).eps)


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_local_failures(dtype):
    dt = _np(dtype)
    n = 3
    a = np.tile(np.eye(n, dtype=dt), (14, 1, 1))
    b = np.ones((14, n), dt)
    tol = np.full(14, 1e-5, dt)
    a[:3, 1, 1] = [0.0, -tol[1] / 2, -tol[2]]
    for j, v in enumerate([np.nan, np.inf, -np.inf]):
        a[3 + j, 0, 2] = v
        b[6 + j, 1] = v
        tol[9 + j] = v
    b[12, 1] = np.finfo(dt).max
    a[12, 1, 1] = 0.125
    a[13, 1, 1] = np.nan
    x, status = _local(dtype, a, b, tol, False, False, False)
    np.testing.assert_array_equal(status, [1] * 3 + [2] * 11)
    assert np.all(x == 0)


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_givens(dtype):
    dt = _np(dtype)
    big = 1e20 if dtype == ti.f32 else 1e150
    pairs = np.array([(0, 0), (-2, 0), (0, -3), (-3, 4), (4, -3), (-big, big / 2), (1 / big, -2 / big)], dt)
    ab = ti.Vector.field(2, dtype, shape=len(pairs))
    out = ti.Vector.field(3, dtype, shape=len(pairs))
    ab.from_numpy(pairs)

    @ti.kernel
    def run():
        for i in ab:
            c, s, r = tri.givens_rotation(ab[i][0], ab[i][1])
            out[i] = ti.Vector([c, s, r])

    run()
    for (a, b), (c, s, r) in zip(pairs.astype(float), out.to_numpy().astype(float)):
        scale = max(abs(a), abs(b)) or 1
        sign = np.sign(b if abs(b) > abs(a) else a)
        expected = sign * np.hypot(a / scale, b / scale)
        eps = 8 * np.finfo(dt).eps
        np.testing.assert_allclose(
            [c * c + s * s, (-s * a + c * b) / scale, (c * a + s * b) / scale, r / scale],
            [1, 0, expected, expected],
            atol=eps,
            rtol=eps,
        )
        if b == 0:
            assert (c, s) == (1, 0)


def _fields(dtype, m):
    return (
        ti.field(dtype, shape=(m + 1, m)),
        ti.field(dtype, shape=m),
        ti.field(dtype, shape=m),
        ti.field(ti.i32, shape=()),
    )


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_bounded_field_and_kernel_reuse(dtype, monkeypatch):
    dt = _np(dtype)
    k = ti.field(ti.i32, shape=())
    valid = ti.field(ti.i32, shape=())
    for m in (8, 30, 50):
        a, b, x, status = _fields(dtype, m)
        for active in (0, 1, 7, m):
            matrix = np.full((m + 1, m), np.nan, dt)
            rhs = np.full(m, np.inf, dt)
            rhs[:active] = np.arange(active) + 0.25
            block = matrix[:active, :active]
            row, col = np.triu_indices(active)
            block[row, col] = (1 + row - col) / (2 * m)
            np.fill_diagonal(block, -2)
            matrix[-1, ::2] = 1e5
            a.from_numpy(matrix)
            b.from_numpy(rhs)
            k[None] = active
            x.fill(29)
            for enabled in (0, 1):
                valid[None] = enabled
                status[None] = -7

                def forbidden(*args):
                    pytest.fail("host read or sync during triangular_solve_field")

                with monkeypatch.context() as patch:
                    patch.setattr(ScalarField, "__getitem__", forbidden)
                    patch.setattr(ScalarField, "to_numpy", forbidden)
                    patch.setattr(ti, "sync", forbidden)
                    tri._triangular_solve_field(a, b, x, status, active_n=k, lower=False, valid=valid)
                result = x.to_numpy()
                assert status[None] == (0 if enabled else -7)
                if enabled and active:
                    expected = _reference(block, rhs[:active], False, False, False)
                    eps = 32 * np.finfo(dt).eps
                    np.testing.assert_allclose(result[:active], expected, rtol=eps, atol=eps)
                assert np.all(result[(active if enabled else 0) :] == 29)
    assert len(tri._view_kernel._primal.compiled_kernels) == 1


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("views", [True, False])
def test_field_failure_and_guards(dtype, views, monkeypatch):
    monkeypatch.setattr(ti.nw.linalg, "_field_views_enabled", views)
    a, b, x, status = _fields(dtype, 3)
    b.fill(2)
    for pivot, expected in [(np.nan, 2), (0, 1), (-1e-6, 1)]:
        a.from_numpy(np.array([[pivot, 1, 2], [2, -1, 2], [3, 4, 5], [6, 7, 8]], _np(dtype)))
        x.fill(13)
        tri._triangular_solve_field(a, b, x, status, active_n=2, lower=True, trans=True, diag_tol=1e-5)
        assert status[None] == expected
        np.testing.assert_array_equal(x.to_numpy(), [0, 0, 13])
    for k in (-1, 4):
        x.fill(9)
        tri._triangular_solve_field(a, b, x, status, active_n=k)
        assert status[None] == 1
        assert np.all(x.to_numpy() == 9)
    for other in (a, b, ScalarField(b._get_field_members()[0])):
        with pytest.raises(ti.nw.linalg.FieldLayoutError, match="share storage"):
            tri._triangular_solve_field(a, b, other, status)
    for kw in ("active_n", "valid"):
        with pytest.raises(ti.nw.linalg.FieldLayoutError):
            tri._triangular_solve_field(a, b, x, status, **{kw: status})
    fb = ti.FieldsBuilder()
    dead = ti.field(dtype)
    fb.dense(ti.i, 3).place(dead)
    fb.finalize().destroy()
    with pytest.raises(ti.nw.linalg.FieldLayoutError, match="destroyed"):
        tri._triangular_solve_field(a, dead, x, status)


def _check_policies(dtype):
    dt = _np(dtype)
    rng = np.random.default_rng(17)
    a = rng.normal(size=(16, 6, 6)).astype(dt)
    b = rng.normal(size=(16, 6)).astype(dt)
    results = []
    for policy in ("outline", "inline", "default"):
        old = _native.set_inline_policy(policy)
        try:
            x, s = _local(dtype, a, b, np.zeros(16, dt), False, False, False)
            assert np.all(s == 0)
            results.append(x.tobytes())
        finally:
            _native.set_inline_policy(old)
    assert results[0] == results[1] == results[2]


@test_utils.test(arch=ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_policy_bits_strict(dtype):
    _check_policies(dtype)


@test_utils.test(arch=ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_policy_bits_fast(dtype):
    _check_policies(dtype)


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize(
    "rows,cols,length,dt,bdt,lower,error",
    [
        (2, 3, 2, ti.f64, ti.f64, True, "square matrix"),
        (17, 17, 17, ti.f32, ti.f32, True, "square matrix"),
        (3, 3, 2, ti.f64, ti.f64, True, "operand 1"),
        (2, 2, 2, ti.i32, ti.i32, True, "f32 or f64"),
        (2, 2, 2, ti.f32, ti.f64, True, "mix element types"),
        (2, 2, 2, ti.f32, ti.f32, 1, "Python bools"),
    ],
)
def test_invalid_local_operands(rows, cols, length, dt, bdt, lower, error):
    a = ti.Matrix.field(rows, cols, dt, shape=())
    b = ti.Vector.field(length, bdt, shape=())

    @ti.kernel
    def run():
        tri.triangular_solve(a[None], b[None], lower=lower)

    with pytest.raises(ti.TaichiSyntaxError if type(lower) is int else ti.TaichiTypeError, match=error):
        run()


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_negative_and_integer_tolerances(dtype):
    dt = _np(dtype)
    n = 3
    # A zero pivot fails whatever the tolerance; a negative kernel value of
    # diag_tol is status 1 even for a well-posed system.
    a = np.tile(np.eye(n, dtype=dt), (2, 1, 1))
    b = np.ones((2, n), dt)
    x, status = _local(dtype, a, b, np.array([-1.0, 0.0], dt), True, False, False)
    np.testing.assert_array_equal(status, [1, 0])
    assert np.all(x[0] == 0) and np.all(x[1] == 1)
    m = ti.Matrix.field(n, n, dtype, shape=())
    v = ti.Vector.field(n, dtype, shape=())
    out = ti.Vector.field(n, dtype, shape=())
    code = ti.field(ti.i32, shape=())
    m.from_numpy(np.eye(n, dtype=dt))
    v.from_numpy(np.ones(n, dt))

    @ti.kernel
    def integer_zero():
        s, c = tri.triangular_solve(m[None], v[None], diag_tol=0)
        out[None] = s
        code[None] = c

    @ti.kernel
    def negative_literal():
        tri.triangular_solve(m[None], v[None], diag_tol=-1.0)

    integer_zero()
    assert code[None] == 0 and np.all(out.to_numpy() == 1)
    with pytest.raises(ti.TaichiTypeError, match="diag_tol must be >= 0"):
        negative_literal()
    a2, b2, x2, status2 = _fields(dtype, 2)
    with pytest.raises(ti.TaichiTypeError, match="diag_tol must be >= 0"):
        tri._triangular_solve_field(a2, b2, x2, status2, diag_tol=-1.0)


def test_local_python_scope():
    with pytest.raises(ti.TaichiSyntaxError, match="only inside"):
        tri.triangular_solve(None, None)
    with pytest.raises(ti.TaichiSyntaxError, match="only inside"):
        tri.givens_rotation(1.0, 0.0)


@test_utils.test(arch=ARCHS)
def test_no_derivative():
    a = ti.Matrix.field(2, 2, ti.f32, shape=(), needs_grad=True)
    b = ti.Vector.field(2, ti.f32, shape=(), needs_grad=True)
    out = ti.Vector.field(2, ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def run():
        x, s = tri.triangular_solve(a[None], b[None])
        out[None] = x

    run()
    with pytest.raises(ti.TaichiSyntaxError, match="no derivative"):
        run.grad()


@test_utils.test(exclude=ARCHS)
def test_native_backend_required():
    a = ti.Matrix.field(2, 2, ti.f32, shape=())
    b = ti.Vector.field(2, ti.f32, shape=())

    @ti.kernel
    def run():
        tri.triangular_solve(a[None], b[None])

    with pytest.raises(ti.TaichiSyntaxError, match="native implementation only"):
        run()


@test_utils.test(arch=[ti.cpu], print_ir=True)
@pytest.mark.parametrize("sites", [1, 4, 16])
def test_native_statement_count(sites, capfd):
    a = ti.Matrix.field(3, 3, ti.f64, shape=(2, sites))
    rhs = ti.Vector.field(3, ti.f64, shape=2)

    @ti.kernel
    def run():
        for i in rhs:
            v = rhs[i]
            for j in ti.static(range(sites)):
                v, s = tri.triangular_solve(a[i, j], v)
            rhs[i] = v

    capfd.readouterr()
    run()
    block = _last_ir_block(capfd.readouterr().out)
    assert block.count(": nw.triangular_solve<f64>") == sites


@test_utils.test(arch=[ti.cuda], print_kernel_asm=True, offline_cache=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_small_solve_register_budget(dtype, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = ti.Matrix.field(6, 6, dtype, shape=())
    b = ti.Vector.field(6, dtype, shape=())
    out = ti.Vector.field(6, dtype, shape=())

    @ti.kernel
    def nw_triangular_once():
        v, s = tri.triangular_solve(a[None], b[None], lower=False)
        out[None] = v

    nw_triangular_once()
    bodies = {}
    for path in tmp_path.glob("taichi_kernel_nvptx_*.ptx"):
        bodies.update(_ptx_definitions(path.read_bytes().rstrip(b"\0").decode()))
    kernels = [body for name, body in bodies.items() if "nw_triangular_once" in name]
    assert len(kernels) == 1, sorted(bodies)
    assert not any("nw_triangular_solve_" in name or "triangular_row" in name for name in bodies)
    assert "Loop Header" not in kernels[0]
    depot = sum(map(int, re.findall(r"__local_depot\d+\[(\d+)\]", kernels[0])))
    # The matrix, two vectors, tolerance and integer operands fit in this frame with alignment.
    assert depot <= 56 * np.dtype(_np(dtype)).itemsize


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("views", [True, False])
def test_field_modes_and_nonfinite_inputs(dtype, views, monkeypatch):
    monkeypatch.setattr(ti.nw.linalg, "_field_views_enabled", views)
    a, b, x, status = _fields(dtype, 3)
    dt = _np(dtype)
    rhs = np.array([2, -3, 5], dt)
    b.from_numpy(rhs)
    for lower, trans, unit in itertools.product([False, True], repeat=3):
        matrix = np.array([[-3, 0.5, 1], [2, 1, 6], [0.25, -7, -4], [np.nan] * 3], dt)
        ignored = np.triu_indices(3, 1) if lower else np.tril_indices(3, -1)
        matrix[ignored] = np.inf
        if unit:
            np.fill_diagonal(matrix[:3], np.nan)
        a.from_numpy(matrix)
        tri._triangular_solve_field(a, b, x, status, lower=lower, trans=trans, unit_diagonal=unit)
        assert status[None] == 0
        expected = _reference(matrix[:3], rhs, lower, trans, unit)
        np.testing.assert_allclose(x.to_numpy(), expected, rtol=8 * np.finfo(dt).eps)
    for bad in ("rhs", "coefficient", "tolerance", "overflow"):
        matrix = np.eye(4, 3, dtype=dt)
        values = rhs.copy()
        tol = np.inf if bad == "tolerance" else 0.0
        if bad == "coefficient":
            matrix[2, 0] = np.nan
        elif bad == "rhs":
            values[1] = -np.inf
        elif bad == "overflow":
            matrix[2, 1] = np.finfo(dt).max
        a.from_numpy(matrix)
        b.from_numpy(values)
        x.fill(13)
        tri._triangular_solve_field(a, b, x, status, diag_tol=tol)
        assert status[None] == 2
        assert np.all(x.to_numpy() == 0)


def _check_pivot_boundaries(dtype):
    dt = _np(dtype)
    matrices = np.tile(np.array([[2, 3], [-3, 4]], dt), (5, 1, 1))
    matrices[:2, 0, 0] = [1, -1]
    matrices[3] = 0
    matrices[4, 0, 0] = 0
    matrices[4, 1, 0] = np.nan
    rhs = np.tile(np.array([4, 6], dt), (5, 1))
    codes = [1, 1, 0, 1, 2]
    solutions = np.array([[0, 0], [0, 0], [2, 3], [0, 0], [0, 0]], dt)
    values, statuses = _local(dtype, matrices, rhs, np.ones(5, dt), True, False, False)
    np.testing.assert_array_equal(statuses, codes)
    np.testing.assert_array_equal(values, solutions)

    m = ti.Matrix.field(2, 2, dtype, shape=())
    v = ti.Vector.field(2, dtype, shape=())
    m.from_numpy(matrices[2])
    v.from_numpy(rhs[2])

    @ti.kernel
    def literal(value: ti.template()) -> ti.i32:
        x, status = tri.triangular_solve(m[None], v[None], diag_tol=value)
        return status

    for value in (float("nan"), float("inf")):
        assert literal(value) == 2

    a, b, x, status = _fields(dtype, 2)
    b.from_numpy(rhs[0])
    for matrix, code, expected in zip(matrices, codes, solutions):
        a.from_numpy(np.vstack([matrix, [0, 0]]).astype(dt))
        x.fill(17)
        tri._triangular_solve_field(a, b, x, status, diag_tol=1.0)
        assert status[None] == code
        np.testing.assert_array_equal(x.to_numpy(), expected)


@test_utils.test(arch=ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_pivot_boundaries_strict_math(dtype):
    _check_pivot_boundaries(dtype)


@test_utils.test(arch=ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_pivot_boundaries_fast_math(dtype):
    _check_pivot_boundaries(dtype)


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_field_device_order_and_pressure_scales(dtype):
    dt = _np(dtype)
    a, b, x, status = _fields(dtype, 2)
    order = ti.field(ti.i32, shape=())
    for k in (-1, 3):
        order[None] = k
        x.fill(19)
        tri._triangular_solve_field(a, b, x, status, active_n=order)
        assert status[None] == 1
        np.testing.assert_array_equal(x.to_numpy(), [19, 19])
    order[None] = 2
    for scale in (1e-30, 1, 1e6, 1e11):
        a.from_numpy(np.array([[2, 5], [-3, 4], [9, 8]], dt) * dt(scale))
        b.from_numpy(np.array([4, 6], dt) * dt(scale))
        tri._triangular_solve_field(a, b, x, status, active_n=order)
        assert status[None] == 0
        np.testing.assert_allclose(x.to_numpy(), [2, 3], rtol=8 * np.finfo(dt).eps)
    for value in (float("inf"), float("nan")):
        x.fill(19)
        tri._triangular_solve_field(a, b, x, status, active_n=order, diag_tol=value)
        assert status[None] == 2
        np.testing.assert_array_equal(x.to_numpy(), [0, 0])


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_boolean_tolerance(dtype):
    m = ti.Matrix.field(2, 2, dtype, shape=())
    v = ti.Vector.field(2, dtype, shape=())
    fields = _fields(dtype, 2)

    @ti.kernel
    def local(value: ti.template()):
        tri.triangular_solve(m[None], v[None], diag_tol=value)

    for value in (True, False):
        with pytest.raises(ti.TaichiTypeError, match="diag_tol must be a number"):
            local(value)
        with pytest.raises(ti.TaichiTypeError, match="diag_tol must be a number"):
            tri._triangular_solve_field(*fields, diag_tol=value)


def _check_givens_nonfinite_inputs(dtype):
    dt = _np(dtype)
    pairs = [(v, 2) for v in (np.nan, np.inf, -np.inf)] + [(2, v) for v in (np.nan, np.inf, -np.inf)]
    pairs.extend([(np.nan, -0.0), (np.inf, np.inf), (-0.0, 0.0), (-0.0, -0.0)])
    pairs.append((0, 0))
    uint = np.uint32 if dtype == ti.f32 else np.uint64
    # 2**-149, encoded directly in each width so host arithmetic cannot flush it.
    b_bits = 1 if dtype == ti.f32 else (1023 - 149) << 52
    data = np.array(pairs, dt)
    data.view(uint)[-1, 1] = b_bits
    inputs = ti.Vector.field(2, dtype, shape=len(pairs))
    output = ti.Vector.field(3, dtype, shape=len(pairs))
    inputs.from_numpy(data)

    @ti.kernel
    def run():
        for i in inputs:
            c, s, r = tri.givens_rotation(inputs[i][0], inputs[i][1])
            output[i] = ti.Vector([c, s, r])

    run()
    values = output.to_numpy()
    magnitude = values.view(uint) & np.array(np.iinfo(uint).max >> 1, uint)
    inf_bits = np.array(np.inf, dt).view(uint)
    assert np.all(magnitude[[0, 3, 7]] > inf_bits)
    np.testing.assert_array_equal(values[6, :2], [1, 0])
    assert magnitude[6, 2] > inf_bits
    zero_branch = np.array([[1, 0, -0.0]] * 2, dt)
    np.testing.assert_array_equal(values[8:10].view(uint), zero_branch.view(uint))
    one_bits = np.array(1, dt).view(uint).item()
    allowed = [(one_bits, 0, 0), (0, one_bits, b_bits)]
    if ti.lang.impl.current_cfg().arch == ti.x64:
        # x86-64 flushes subnormal results but reads subnormal operands: b counts as nonzero
        # and r is lost.
        allowed.append((0, one_bits, 0))
    assert tuple(values[10].view(uint).tolist()) in allowed
    expected = [[1, 0, np.inf], [1, 0, -np.inf], [0, 1, np.inf], [0, 1, -np.inf]]
    np.testing.assert_array_equal(values[[1, 2, 4, 5]], expected)


@test_utils.test(arch=ARCHS, fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
def test_givens_nonfinite_inputs(dtype):
    _check_givens_nonfinite_inputs(dtype)


@test_utils.test(arch=ARCHS, fast_math=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_givens_nonfinite_inputs_fast_math(dtype):
    _check_givens_nonfinite_inputs(dtype)
