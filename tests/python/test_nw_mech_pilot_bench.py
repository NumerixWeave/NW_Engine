# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The output comparison of the mechanics pilot benchmark sees integer fields."""

import importlib.util
import inspect
import pathlib
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

BENCH = pathlib.Path(__file__).resolve().parents[2] / "misc/nw_tools/mech-pilot-bench/mpbench.py"


@pytest.fixture(scope="module")
def bench():
    if not BENCH.exists():
        pytest.skip("benchmark source not found next to the tests")
    spec = importlib.util.spec_from_file_location("nw_mpbench", BENCH)
    module = importlib.util.module_from_spec(spec)
    # The script imports its neighbours by name.
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(BENCH.parent))
        spec.loader.exec_module(module)
    return module


def _outputs(perm, status):
    return {
        "lu": np.ones((2, 3, 3), np.float32),
        "perm": np.array(perm, np.int32),
        "status": np.array(status, np.int32),
    }


IDENTITY = [0, 1, 2]


@pytest.mark.parametrize(
    "perm, status, field, different",
    [
        ([IDENTITY, [0, 2, 1]], [0, 1], None, 0),
        # One changed status.
        ([IDENTITY, [0, 2, 1]], [0, 0], "status", 1),
        # Two statuses exchanged between points: the same sum.
        ([IDENTITY, [0, 2, 1]], [1, 0], "status", 2),
        # sum_k (k + 1) perm[k] is 7 for both [0, 2, 1] and [1, 0, 2].
        ([IDENTITY, [1, 0, 2]], [0, 1], "perm", 3),
    ],
)
def test_integer_outputs_are_compared_elementwise(bench, perm, status, field, different):
    reference = _outputs([IDENTITY, [0, 2, 1]], [0, 1])
    op = _outputs(perm, status)
    comparison = bench.compare_outputs(reference, op)
    assert set(comparison) == {"lu", "perm", "status"}
    assert comparison["lu"]["max_abs_diff"] == 0.0
    for name in ("perm", "status"):
        expected = different if name == field else 0
        assert comparison[name]["different_values"] == expected
        assert (comparison[name]["max_abs_diff"] != 0) == (expected != 0)
        same_checksum = bench.field_checksum(reference[name]) == bench.field_checksum(op[name])
        assert same_checksum == (expected == 0)


@pytest.mark.parametrize("kind", ["hex8", "hex20", "tet4", "tet10"])
def test_cornerlen_kernel_capture(bench, monkeypatch, kind):
    # The front end reads every closure cell before resolving static branches.
    ti = MagicMock()
    ti.kernel = lambda fn: fn
    monkeypatch.setattr(bench, "ti", ti)
    monkeypatch.setattr(bench, "_element_paths", lambda kernel, outputs, traffic: kernel)
    kernel = bench.volume_action_case("cornerlen-" + kind, 8, ti.f64, np.float64, np.random.default_rng(2606))
    inspect.getclosurevars(kernel)


def test_cornerlen_worker_traceback(bench, monkeypatch, capsys, tmp_path):
    def fail(args, row):
        raise ValueError("Cell is empty")

    monkeypatch.setattr(bench, "benchmark", fail)
    monkeypatch.setattr(sys, "argv", ["mpbench", "--arch", "cuda", "--dtype", "f64", "--points", "4096",
                                      "--rows", "cornerlen-tet4", "--path", "reference", "--out", str(tmp_path/"out")])
    assert bench.main() == 1
    error = capsys.readouterr().err
    assert "failed cornerlen-tet4 reference cuda 4096 f64" in error
    assert "Traceback (most recent call last)" in error
    assert "in fail" in error and "ValueError: Cell is empty" in error


def test_kinematics_kernel_closures(bench, monkeypatch):
    """Taichi reads every captured cell before selecting static branches."""
    from unittest.mock import MagicMock

    frontend = MagicMock()
    frontend.func = frontend.kernel = lambda fn: fn
    monkeypatch.setattr(bench, "ti", frontend)
    rows = [row for row in bench.ROWS if row.startswith("K-")]
    assert len(rows) == 11
    for row in rows:
        run, _, outputs = bench.kinematics_case(row, 2, float, np.float32, np.random.default_rng(2606))
        assert outputs
        for cell in run.__closure__:
            _ = cell.cell_contents
    for row in bench.FUSED_ROWS:
        run, _, outputs = bench.fused_case(row, 2, float, np.float32, np.random.default_rng(2606))
        assert set(outputs) == {"value", "status"}
        for cell in run.__closure__:
            _ = cell.cell_contents


class _Value(np.ndarray):
    """A NumPy array where += makes a new value, as for two Taichi variables of one origin."""

    def __iadd__(self, other):
        return self + other

    def determinant(self):
        return np.linalg.det(self)


class _Field:
    def __init__(self, tail, dtype, shape):
        self.data = np.zeros((shape if isinstance(shape, tuple) else (shape,)) + tail, dtype)
        self.outer = self.data.shape[:self.data.ndim - len(tail)]

    def __getitem__(self, index):
        value = self.data[index]
        return value.copy().view(_Value) if isinstance(value, np.ndarray) else value

    def __setitem__(self, index, value):
        self.data[index] = value

    def __iter__(self):
        return iter(np.ndindex(self.outer))

    def from_numpy(self, values):
        assert values.shape == self.data.shape
        self.data[...] = values


class _ElementOperations:
    """The operations of an element pass from their definitions; ``native`` holds those asked for natively."""

    def __init__(self):
        self.native = set()

    def _note(self, name, keywords):
        if keywords:
            assert keywords == {"native": True}
            self.native.add(name)

    @staticmethod
    def element_gather(field, conn, e, n):
        return np.array([field[conn[e, a]] for a in range(n)]).view(_Value)

    def element_pullback_map(self, x, dn, **keywords):
        self._note("map", keywords)
        J = x.T @ dn
        return np.linalg.det(J), np.linalg.inv(J).view(_Value), 0

    def isoparametric_map(self, x, dn):
        det, inverse, status = self.element_pullback_map(x, dn)
        return det, dn @ inverse, status

    def element_pullback_grad(self, u, dn, inverse, **keywords):
        self._note("grad", keywords)
        return u.T @ dn @ inverse

    def element_gather_grad(self, u, g):
        return u.T @ g

    def element_pullback_force(self, f, P, dn, inverse, dv, **keywords):
        self._note("force", keywords)
        return f + dv * dn @ inverse @ P.T

    def element_force_accumulate(self, f, P, g, dv):
        return f + dv * g @ P.T

    @staticmethod
    def element_force_scatter(out, f, conn, e):
        for a, row in enumerate(f):
            out.data[conn[e, a]] += row


def _numpy_frontend():
    """The names of ``ti`` an element pass uses: its kernels run as plain Python."""
    from types import SimpleNamespace as Names

    def same(value):
        return value

    def zero(dtype, *shape):
        return np.zeros(shape, dtype).view(_Value)

    return Names(
        func=same, kernel=same, static=same, template=lambda: None, i32=np.int32,
        field=lambda dtype, shape: _Field((), dtype, shape),
        Vector=Names(field=lambda n, dtype, shape: _Field((n,), dtype, shape)),
        Matrix=Names(field=lambda n, m, dtype, shape: _Field((n, m), dtype, shape), zero=zero,
                     identity=lambda dtype, n: np.eye(n, dtype=dtype).view(_Value),
                     rows=lambda rows: np.array(rows).view(_Value)),
        nw=Names(elements=_ElementOperations()),
    )


@pytest.mark.parametrize("kind", ["tet4", "hex8", "hex20"])
def test_pullback_paths_give_one_force(bench, monkeypatch, kind):
    """Every path of an E3 row, on NumPy values, and which operations it asks for natively."""
    native = {"native": {"grad", "force"}, "native-reread": {"grad", "force"},
              "native-all": {"map", "grad", "force"}}
    row, points = "E3-" + kind, 2 * bench.ELEMENT_COUNTS[kind][1]
    assert {path for path in bench.paths(row) if path.startswith("native")} == set(native)
    forces = {}
    for path in bench.paths(row):
        if path == "copy":
            continue
        frontend = _numpy_frontend()
        monkeypatch.setattr(bench, "ti", frontend)
        run, _, outputs = bench.element_case(row, points, np.float64, np.float64, np.random.default_rng(2606))
        run(path)
        forces[path] = outputs["forces"].data
        assert frontend.nw.elements.native == native.get(path, set()), path
    scale = np.abs(forces["reference"]).max()
    assert scale > 0
    for path, force in forces.items():
        assert np.abs(force - forces["reference"]).max() <= 1e-12 * scale, path


class _MaterialTangent:
    """``pk2_to_pk1_tangent`` from its definition; ``calls`` holds the shape of C and ``native`` of each call."""

    def __init__(self):
        self.calls = set()

    def pk2_to_pk1_tangent(self, F, S, C, *, native):
        self.calls.add((C.shape, native))
        if C.shape == (6, 6):
            index = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])
            scale = np.where(np.eye(3) == 1, 1, np.sqrt(0.5))
            C = C[index][:, :, index] * scale[:, :, None, None] * scale
        C = C.reshape(3, 3, 3, 3)
        A = np.einsum("im,mjln,kn->ijkl", F, (C + C.transpose(0, 1, 3, 2)) / 2, F)
        return (A + np.einsum("ik,lj->ijkl", np.eye(3), S)).reshape(81).view(_Value)


def test_material_tangent_paths_give_one_tangent(bench, monkeypatch):
    """Every path of the row, on NumPy values, and the form of the operation each one asks for."""
    row = "P-pk2_to_pk1_tangent"
    calls = {"op": {((81,), False)}, "native": {((81,), True)},
             "mandel": {((6, 6), False)}, "mandel-native": {((6, 6), True)}}
    tangents = {}
    for path in bench.paths(row):
        frontend, operation = _numpy_frontend(), _MaterialTangent()
        frontend.nw.kinematics = operation
        frontend.ndrange = np.ndindex
        frontend.cast = lambda value, dtype: dtype(value)
        frontend.Vector.zero = frontend.Matrix.zero
        monkeypatch.setattr(bench, "ti", frontend)
        run, _, outputs = bench.material_tangent_case(row, 2, np.float64, np.float64, np.random.default_rng(2606))
        # Taichi reads every captured cell before selecting static branches.
        for cell in run.__closure__:
            _ = cell.cell_contents
        run(path)
        assert operation.calls == calls.get(path, set()), path
        tangents[path] = outputs["tangent"].data
    assert set(tangents) == {"reference", "reference9", "copy", *calls}
    reference = tangents["reference"]
    scale = np.abs(reference).max()
    assert scale > 0
    for path in ("reference9", *calls):
        assert np.abs(tangents[path] - reference).max() <= 1e-12 * scale, path


def test_timing_record_marks_a_pool_that_grows_and_a_wide_spread(bench):
    steady = [1.0] * 20
    record = bench.timing_record(steady, steady, 160.0, 160.0)
    assert not record["unstable"] and record["warm_p90_s"] == record["warm_max_s"] == 1.0
    assert bench.timing_record(steady, steady, 192.0, 160.0)["unstable"]
    assert not bench.timing_record(steady, steady, None, None)["unstable"]
    # One slow sample of twenty is an outlier, five are not.
    assert not bench.timing_record([1.0] * 19 + [9.0], steady, None, None)["unstable"]
    assert bench.timing_record([1.0] * 15 + [9.0] * 5, steady, None, None)["unstable"]


def test_unstable_placements_are_reported(bench):
    def record(path, median, unstable=False):
        return dict(row="T-full", path=path, dtype="f64", points=8, warm_min_s=median, warm_median_s=median,
                    unstable=unstable)

    records = [record("op", 1.0), record("op", 1.1), record("copy", 1.0), record("copy", 2.4),
               record("reference", 1.0, unstable=True), {"row": "N-iters"}]
    lines = bench.report_unstable(records)
    assert [line.split(":")[0] for line in lines] == ["unstable T-full copy f64 8", "unstable T-full reference f64 8"]


def test_placements_interleave_the_paths(bench, monkeypatch, tmp_path):
    commands = []

    def run(command, env, timeout):
        commands.append((command[command.index("--path") + 1], command[command.index("--placement") + 1]))
        return MagicMock(returncode=0)

    monkeypatch.setattr(bench.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["mpbench", "--arch", "cuda", "--dtype", "f64", "--points", "4096",
                                      "--rows", "T-full", "--placements", "2", "--out", str(tmp_path / "out")])
    assert bench.main() == 0
    assert commands == [(path, k) for k in "01" for path in ("reference", "op", "copy")]
