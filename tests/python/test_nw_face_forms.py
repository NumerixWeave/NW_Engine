# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The straight-line face operations against the same formulas written with matrix operators and branches.

Without fast math both return the same status and the same bits, also for
degenerate and non-finite operands; a computed NaN matches any NaN. With fast
math, and in f32 on CUDA where the compiler may pack pairs of operations
differently in the two forms (``nw_native_compare``), values agree to rounding of their terms.
Statuses agree except where rounding decides whether tangents are parallel. Each failed frame is
zero.
"""

import numpy as np
import pytest

import taichi as ti
from taichi.nw import _native_table
from taichi.nw import elements as el
from tests import test_utils
from tests.python.nw_native_compare import term_magnitudes
from tests.python.test_nw_native_generated import packs_f32

STATUS_OK, STATUS_NONFINITE, STATUS_SINGULAR = 0, 2, 19
FACES = {3: "tri3", 4: "quad4", 6: "tri6", 8: "quad8"}
REGULAR = 32


@ti.func
def _frame(X, dN):
    a = ti.Vector.zero(X.element_type(), 3)
    b = a
    for k in ti.static(range(X.n)):
        dx = X[k, :] - X[0, :]
        a += dN[k, 0] * dx
        b += dN[k, 1] * dx
    cross = a.cross(b)
    area = cross.norm()
    R = ti.Matrix.zero(X.element_type(), 3, 3)
    status = STATUS_SINGULAR
    if el._not_finite(area) or el._not_finite(a.norm()):
        status = STATUS_NONFINITE
    elif area > 0 and a.norm() > 0:
        normal = cross / area
        tangent = a / a.norm()
        R = ti.Matrix.rows([normal, tangent, normal.cross(tangent)])
        status = STATUS_OK
    return R, area, status


@ti.func
def _jump(bottom, top, N):
    return (top - bottom).transpose() @ N


@ti.func
def _tangent_action(bottom, top, N, C):
    return N.outer_product(C @ _jump(bottom, top, N))


@ti.func
def _local_jump(bottom, top, N, R):
    local = R @ _jump(bottom, top, N)
    direction = ti.Vector([local[1], local[2]])
    status = STATUS_SINGULAR
    length = direction.norm()
    if el._not_finite(length):
        status = STATUS_NONFINITE
    elif length > 0:
        direction = direction / length
        status = STATUS_OK
    return local, direction, status


def _operands(n, fp):
    """Regular points, then every operand zero, negated, collapsed, too large, too small and with
    one non-finite entry, and points of small integers whose sums cancel exactly. Also the
    points whose tangents are parallel up to rounding, so that rounding decides their status."""
    rng = np.random.default_rng(72 + n)
    shapes = {"bottom": (n, 3), "top": (n, 3), "N": (n,), "dN": (n, 2), "M": (3, 3)}
    points = [{key: rng.standard_normal(shape) for key, shape in shapes.items()} for _ in range(REGULAR)]
    large = 1e25 if fp == np.float32 else 1e200
    changes = [lambda x: x * 0, lambda x: x * -0.0, lambda x: -x, lambda x: x * 0 + x[:1], lambda x: x * large,
               lambda x: x / large]
    parallel = []
    for key in shapes:
        for change in changes:
            if key == "dN" and change is changes[3]:
                parallel.append(len(points))
            points.append({**points[0], key: change(points[0][key])})
        for value in (np.nan, np.inf, -np.inf):
            for entry in range(points[0][key].size):
                changed = points[1][key].copy()
                changed.flat[entry] = value
                points.append({**points[1], key: changed})
    points.append({**points[0], "top": points[0]["bottom"]})
    points += [{key: rng.integers(-1, 2, shape) * rng.choice([-1.0, 1.0]) for key, shape in shapes.items()}
               for _ in range(64)]
    return {key: np.array([point[key] for point in points]).astype(fp) for key in shapes}, parallel


def _both_forms(dtype, n, data):
    """``{result: (written with matrix operators, of ti.nw)}`` at every point."""
    count = len(data["N"])

    def field(*shape):
        return ti.Matrix.field(*shape, dtype, shape=count) if len(shape) == 2 else (
            ti.Vector.field(shape[0], dtype, shape=count) if shape else ti.field(dtype, shape=count))

    bottom, top, N, dN, M = operands = [field(n, 3), field(n, 3), field(n), field(n, 2), field(3, 3)]
    for key, operand in zip(("bottom", "top", "N", "dN", "M"), operands):
        operand.from_numpy(data[key])
    results = [[field(3, 3), field(), field(3), field(2), field(n, 3), ti.field(ti.i32, shape=count),
                ti.field(ti.i32, shape=count)] for _ in range(2)]

    def kernel(frame_of, jump_of, action_of, out):
        R, area, jump, direction, force, frame_status, status = out

        @ti.kernel
        def run():
            for p in range(count):
                R[p], area[p], frame_status[p] = frame_of(bottom[p], dN[p])
                jump[p], direction[p], status[p] = jump_of(bottom[p], top[p], N[p], M[p])
                force[p] = action_of(bottom[p], top[p], N[p], M[p])

        return run

    kernel(_frame, _local_jump, _tangent_action, results[0])()
    kernel(el.surface_frame, el.face_local_jump, el.face_tangent_action, results[1])()
    names = ("frame", "area", "jump", "direction", "force", "frame status", "jump status")
    return {name: (wanted.to_numpy(), got.to_numpy()) for name, wanted, got in zip(names, *results)}


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("n", FACES)
def test_face_operations_keep_their_bits(dtype, n):
    if dtype == ti.f32 and packs_f32():
        _check_agreement(dtype, n)
        return
    fp, bits = (np.float32, np.uint32) if dtype == ti.f32 else (np.float64, np.uint64)
    data, _ = _operands(n, fp)
    for name, (a, b) in _both_forms(dtype, n, data).items():
        if name.endswith("status"):
            np.testing.assert_array_equal(b, a, err_msg=name)
            assert set(a.tolist()) == {STATUS_OK, STATUS_NONFINITE, STATUS_SINGULAR} and not a[:REGULAR].any()
        else:
            same = (a.view(bits) == b.view(bits)) | (np.isnan(a) & np.isnan(b))
            assert same.all(), (name, np.argwhere(~same)[:4])


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=True)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("n", FACES)
def test_face_operations_agree_with_fast_math(dtype, n):
    _check_agreement(dtype, n)


def _check_agreement(dtype, n):
    fp = np.float32 if dtype == ti.f32 else np.float64
    data, parallel = _operands(n, fp)
    results = _both_forms(dtype, n, data)
    decided = np.ones(len(data["N"]), bool)
    decided[parallel] = False
    for name in ("frame status", "jump status"):
        a, b = (status[decided] for status in results[name])
        np.testing.assert_array_equal(b, a, err_msg=name)
        assert set(a.tolist()) == {STATUS_OK, STATUS_NONFINITE, STATUS_SINGULAR} and not a[:REGULAR].any()
    for frame, status in zip(results["frame"], results["frame status"]):
        assert not frame[status != STATUS_OK].any()
    # Values: within units of rounding of the sum of the magnitudes of the terms of each entry,
    # at unambiguous points with matching reference status and finite sums below a quarter of
    # the type maximum.
    operations = {
        "surface_frame": ({"X": "bottom", "dN": "dN"}, ("frame", "area"), "frame status"),
        "face_local_jump": ({"bottom": "bottom", "top": "top", "N": "N", "R": "M"}, ("jump", "direction"),
                            "jump status"),
        "face_tangent_action": ({"bottom": "bottom", "top": "top", "N": "N", "C": "M"}, ("force",), None),
    }
    limits = np.finfo(fp)
    for operation, (operands, names, status) in operations.items():
        entry = _native_table.row(f"{operation}_{FACES[n]}")
        terms = term_magnitudes([(entry, {operand: data[key] for operand, key in operands.items()})])[0]
        used = decided if status is None else decided & (terms["0/status/value"] == results[status][0])
        for name in names:
            a, b = (value.astype(np.float64) for value in results[name])
            size = terms[f"0/{name}/magnitude"]
            claimed = np.isfinite(size) & (size < float(limits.max) / 4)
            claimed[~used] = False
            assert claimed[:REGULAR].all() and np.isfinite(a[claimed]).all() and np.isfinite(b[claimed]).all(), name
            with np.errstate(invalid="ignore", over="ignore"):
                close = np.abs(b - a) <= entry["fast_bound"] * float(limits.eps) * size + float(limits.tiny)
            assert close[claimed].all(), (name, np.argwhere(claimed & ~close)[:4])


@test_utils.test(arch=ti.cpu)
def test_face_operations_outside_a_kernel():
    for operation, count in ((el.surface_frame, 2), (el.face_local_jump, 4), (el.face_tangent_action, 4)):
        with pytest.raises(ti.TaichiSyntaxError, match="cannot be called from Python-scope"):
            operation(*[ti.Matrix([[0.0] * 3] * 3)] * count)


@test_utils.test(arch=ti.cpu, default_ip=ti.i64)
def test_face_statuses_are_i32():
    seen = []

    def record(*statuses):
        seen.extend(status.element_type() for status in statuses)
        return 0

    @ti.kernel
    def run() -> ti.i32:
        X = ti.Matrix([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ti.f64)
        dN = ti.Matrix([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]], ti.f64)
        R, area, status = el.surface_frame(X, dN)
        jump, direction, code = el.face_local_jump(X, X, ti.Vector([1.0, 0.0, 0.0], ti.f64), R)
        return record(status, code)

    run()
    assert seen and all(dtype == ti.i32 for dtype in seen)


@test_utils.test(arch=ti.cpu)
def test_scalar_blocks_without_a_native_body():
    """native=True names the node counts that have a body; "auto" is the inline form."""
    for n, d in ((20, 2), (4, 2), (3, 3)):
        table = ti.Matrix.field(n, d, ti.f64, shape=())
        table.from_numpy(np.array([[1.0 + i + j for j in range(d)] for i in range(n)]))
        out = ti.Matrix.field(n, n, ti.f64, shape=())

        def diffusion(native):
            @ti.kernel
            def run():
                out[None] = el.scalar_diffusion_block(table[None], 2.0, native=native)

            return run

        with pytest.raises(ti.TaichiTypeError, match="scalar_diffusion_block: native=True needs one of"):
            diffusion(True)()
        diffusion("auto")()
        G = table.to_numpy()
        np.testing.assert_array_equal(out.to_numpy(), 2 * G @ G.T)

    @ti.kernel
    def mass():
        el.scalar_mass_block(ti.Vector([1.0, 2.0, 3.0], ti.f64), 1.0, native=True)

    with pytest.raises(ti.TaichiTypeError, match="scalar_mass_block: native=True needs one of"):
        mass()
