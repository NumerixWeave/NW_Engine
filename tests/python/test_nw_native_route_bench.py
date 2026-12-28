# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The paired comparison of the native route benchmark, its record keeping and its NumPy oracle."""

import argparse
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

BENCH = pathlib.Path(__file__).resolve().parents[2] / "misc/nw_tools/native-route-bench/nrbench.py"


@pytest.fixture(scope="module")
def bench():
    if not BENCH.exists():
        pytest.skip("benchmark source not found next to the tests")
    spec = importlib.util.spec_from_file_location("nw_nrbench", BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verdicts(bench):
    ones = [1.0] * 5
    assert bench.paired_ratio([1.0, 1.01, 0.99, 1.0, 1.0], ones, 0.03)["verdict"] == "neutral"
    assert bench.paired_ratio([1.2, 1.21, 1.19, 1.2, 1.2], ones, 0.03)["verdict"] == "slower"
    assert bench.paired_ratio([0.8, 0.81, 0.79, 0.8, 0.8], ones, 0.03)["verdict"] == "faster"
    # A wide interval that crosses a limit decides nothing, and neither do two rounds.
    assert bench.paired_ratio([1.0, 1.1, 0.9, 1.05, 1.0], ones, 0.03)["verdict"] == "undecided"
    assert bench.paired_ratio([1.5, 1.5], [1.0, 1.0], 0.03)["verdict"] == "undecided"
    # A common drift of both paths within a round cancels in the ratio.
    drift = [1.0, 2.0, 4.0, 8.0, 16.0]
    result = bench.paired_ratio([1.1 * d for d in drift], drift, 0.03)
    assert result["verdict"] == "slower" and abs(result["ratio"] - 1.1) < 1e-12


@pytest.mark.parametrize("bad", [-1.0, 0.0, float("nan"), float("inf"), None])
def test_a_sample_that_is_not_a_positive_time_decides_nothing(bench, bad):
    """Such a round is not dropped: three rounds at 0.94 and a negative one are not 'faster'."""
    result = bench.paired_ratio([0.94] * 3 + [bad], [1.0] * 4, 0.05)
    assert result["verdict"] == "undecided" and result["ratio"] is None and result["rounds"] == 4
    assert "positive finite" in result["reason"]
    assert bench.paired_ratio([1.0] * 4, [0.94] * 3 + [bad], 0.05)["verdict"] == "undecided"
    with pytest.raises(ValueError):
        bench.paired_ratio([1.0] * 4, [1.0] * 3, 0.05)


def test_a_compile_gain_needs_the_whole_interval_below_ten_percent(bench):
    ones = [1.0] * 5
    close = bench.paired_ratio([0.94, 0.941, 0.939, 0.94, 0.94], ones, 0.05, gain=bench.COMPILE_GAIN)
    assert close["verdict"] == "faster" and not close["gain_claimed"]
    clear = bench.paired_ratio([0.8, 0.81, 0.79, 0.8, 0.8], ones, 0.05, gain=bench.COMPILE_GAIN)
    assert clear["verdict"] == "faster" and clear["gain_claimed"]
    # An interval that reaches above 0.90 claims nothing.
    wide = bench.paired_ratio([0.85, 0.93, 0.86, 0.92, 0.88], ones, 0.05, gain=bench.COMPILE_GAIN)
    assert wide["verdict"] == "faster" and not wide["gain_claimed"]
    assert not bench.paired_ratio([0.8, 0.81, 0.79, 0.8, 0.8], ones, 0.05)["gain_claimed"]


def test_traffic_and_growth(bench):
    medians = {("op", 4096, 1): 2.0e-4, ("op", 4096, 16): 20.0e-4, ("copy", 4096, 1): 1.8e-4,
               ("copy", 4096, 16): 2.0e-4, ("native", 4096, 1): 2.1e-4, ("native", 4096, 16): 25.2e-4}
    traffic, growth = bench.traffic_and_growth(medians, "native", 4096, 16)
    assert abs(traffic - 0.1) < 1e-12 and abs(growth[0] - 12.0) < 1e-9 and growth[1:] == (1, 16)
    traffic, growth = bench.traffic_and_growth(medians, "op", 4096, 1)
    assert abs(traffic - 0.9) < 1e-12 and abs(growth[0] - 10.0) < 1e-9
    # Without a copy path, or with one reuse value, the figure is absent.
    assert bench.traffic_and_growth({("op", 4096, 1): 1.0}, "op", 4096, 1) == (None, None)


def test_memory_estimate(bench):
    # 189 values of 8 bytes and a status per point and site.
    device, host = bench.memory_estimate("pullback", 2**20, 8, "f64")
    assert device == 2**23 * (189 * 8 + 4) and host > device + 2**23 * 81 * 8
    assert bench.memory_estimate("inverse3", 4096, 1, "f32")[0] == 4096 * (19 * 4 + 4)


def test_a_size_that_does_not_fit_is_refused_before_any_process(bench, tmp_path, capsys):
    out = tmp_path / "run.jsonl"
    args = argparse.Namespace(
        arch="cpu", dtype="f64", rows=["pullback"], paths=None, sites=[8], points=[2**20], fast_math=[0, 1],
        reuse=[1], rounds=7, repeats=1, seed=1, python="python", base_python=None, worker_timeout=1.0, device_memory_gib=8.0,
        host_memory_gib=16.0, dry_run=False, out=str(out),
    )
    assert bench.run(args) == 2 and not out.exists()
    assert "refused" in capsys.readouterr().err
    args.points, args.dry_run = [4096], True
    assert bench.run(args) == 0 and not out.exists()
    assert "84 processes in 7 rounds" in capsys.readouterr().err
    # One run per file, and a number of rounds that can decide.
    args.dry_run = False
    out.write_text("{}\n")
    assert bench.run(args) == 2 and out.read_text() == "{}\n"
    args.rounds, args.out = 2, str(tmp_path / "other.jsonl")
    assert bench.run(args) == 2


# ---- validation ----


def _oracle_outputs(bench, row, path, n, reuse, dtype=np.float64):
    data = bench._inputs(row, n, 2, dtype, np)
    got = {key: np.array(value, dtype) for key, value in bench._expected(row, data, reuse, np, path).items()}
    failing = np.arange(n) % bench.FAILURE_PERIOD == bench.FAILURE_PERIOD - 1
    if row != "null":
        got["status"] = np.zeros((n, 2), np.int32)
    if path not in ("copy", "reference"):
        if row == "inverse3":
            got["status"][failing] = bench.STATUS_SINGULAR * reuse
        elif row == "inverse3-consumer":
            got["inverse"][failing] = np.nan
    return data, got, failing


@pytest.mark.parametrize("row", ["inverse3", "inverse3-consumer", "pullback", "null"])
@pytest.mark.parametrize("path", ["op", "reference", "copy"])
@pytest.mark.parametrize("reuse", [1, 3])
def test_validator_accepts_the_oracle_and_rejects_a_wrong_result(bench, row, path, reuse):
    if row == "null" and path != "op":
        return
    # More than one chunk, the last one short.
    n = bench.CHUNK + 2 * bench.FAILURE_PERIOD
    data, got, _ = _oracle_outputs(bench, row, path, n, reuse)
    bench._validate(row, path, data, got, reuse, 0, np)
    key = next(k for k in got if k != "status")
    # An error in the last chunk is found.
    got[key][n - 3, 0] += 1e-6
    with pytest.raises(bench.ValidationError):
        bench._validate(row, path, data, got, reuse, 0, np)


@pytest.mark.parametrize("fast_math", [0, 1])
@pytest.mark.parametrize("reuse", [1, 3])
def test_consumer_row_needs_nan_in_every_rejected_entry_in_every_mode(bench, fast_math, reuse):
    n = 2 * bench.FAILURE_PERIOD
    data, got, failing = _oracle_outputs(bench, "inverse3-consumer", "op", n, reuse, np.float32)
    bench._validate("inverse3-consumer", "op", data, got, reuse, fast_math, np)
    # An inverse of zeros, the fill of the other setting, is rejected whatever the mode.
    zeros = dict(got, inverse=np.where(failing[:, None, None, None], np.float32(0), got["inverse"]))
    with pytest.raises(bench.ValidationError, match="NaN"):
        bench._validate("inverse3-consumer", "op", data, zeros, reuse, fast_math, np)
    one = dict(got, inverse=got["inverse"].copy())
    one["inverse"][bench.FAILURE_PERIOD - 1, 1, 2, 0] = 0
    with pytest.raises(bench.ValidationError, match="NaN"):
        bench._validate("inverse3-consumer", "op", data, one, reuse, fast_math, np)
    # Another NaN than the canonical one passes only where its payload is not fixed.
    other = dict(got, inverse=got["inverse"].copy())
    other["inverse"].view(np.uint32)[failing] = 0x7FC00001
    if reuse == 1 and not fast_math:
        with pytest.raises(bench.ValidationError, match="canonical"):
            bench._validate("inverse3-consumer", "op", data, other, reuse, fast_math, np)
    else:
        bench._validate("inverse3-consumer", "op", data, other, reuse, fast_math, np)
    # The status of the operation is dropped by this row.
    status = dict(got, status=got["status"] + failing[:, None] * 19)
    with pytest.raises(bench.ValidationError, match="status"):
        bench._validate("inverse3-consumer", "op", data, status, reuse, fast_math, np)


def test_validation_does_not_depend_on_assert_statements(bench):
    """The checks are raised errors, so python -O does not remove them."""
    source = BENCH.read_text()
    assert "\n    assert " not in source and "except AssertionError" not in source


def test_copy_path_of_the_pullback_holds_every_input(bench):
    n = 2 * bench.FAILURE_PERIOD
    data, got, _ = _oracle_outputs(bench, "pullback", "copy", n, 1)
    np.testing.assert_array_equal(got["S"], data["P"] + data["F"])
    np.testing.assert_array_equal(got["K"], data["A"])
    # A copy that leaves the deformation gradient out is not the copy of this row.
    with pytest.raises(bench.ValidationError):
        bench._validate("pullback", "copy", data, dict(got, S=data["P"].copy()), 1, 0, np)


# ---- records of a run ----

_DEVICE = {"name": "GPU A", "uuid": "a"}
_WHEEL = {"version": "1", "commit": "c", "native_identity": "i", "capabilities": 63}


def _records(run_id, paths, rounds, fast_math=(0, 1), device=_DEVICE, times=None, planned=None, points=4096):
    times = times or {}
    lines = [dict(kind="run", run_id=run_id, seed=1, rounds=planned or rounds, arch="cuda", dtype="f32",
                  paths={"inverse3": list(paths)})]
    for fast in fast_math:
        for r in range(rounds):
            for position, path in enumerate(paths):
                t = times.get(path, 1.0) * (1 + 0.001 * r)
                lines.append(dict(
                    kind="result", run_id=run_id, row="inverse3", path=path, arch="cuda", dtype="f32", sites=1,
                    points=points, fast_math=fast, reuse=1, round=r, position=position, valid=True,
                    warm_median_s=t, compile_s=t, first_launch_s=2 * t, init_s=1.0, device=device, wheel=_WHEEL,
                ))
    return lines


def _table(bench, tmp_path, capsys, *runs, **options):
    files = []
    for index, lines in enumerate(runs):
        path = tmp_path / f"run{index}.jsonl"
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        files.append(str(path))
    args = argparse.Namespace(files=files, run=options.get("run"), path_filter=None, against="op",
                              margin_warm=0.03, margin_compile=0.05)
    status = bench.table(args)
    return status, capsys.readouterr().out


def test_table_gives_a_verdict_for_a_complete_run(bench, tmp_path, capsys):
    status, out = _table(bench, tmp_path, capsys, _records("r1", ("native", "op"), 5, times={"native": 1.2}))
    assert status == 0
    warm = [line for line in out.splitlines() if "| warm |" in line]
    assert len(warm) == 2 and all("slower" in line and "GPU A" in line and "r1" in line for line in warm)
    assert all(line.endswith("| copy/op n/a") for line in warm)


def test_table_never_pairs_records_of_two_runs(bench, tmp_path, capsys):
    """Native from one machine and the inline form from another are not a pair."""
    native = _records("r1", ("native",), 5, device={"name": "GPU A", "uuid": "a"})
    inline = _records("r2", ("op",), 5, device={"name": "GPU B", "uuid": "b"})
    status, out = _table(bench, tmp_path, capsys, native, inline)
    assert status == 1 and "nothing is compared" in out
    assert "| warm |" not in out and "slower" not in out and "faster" not in out and "neutral" not in out
    # The same records under one run id but two devices are refused too.
    mixed = _records("r1", ("native", "op"), 5)
    for line in mixed:
        if line.get("path") == "op":
            line["device"] = {"name": "GPU B", "uuid": "b"}
    status, out = _table(bench, tmp_path, capsys, mixed)
    assert status == 1 and "MIXED" in out and "| warm |" not in out


def test_table_rejects_a_retry_and_an_incomplete_round(bench, tmp_path, capsys):
    lines = _records("r1", ("native", "op"), 5)
    # A second record of one path and round, as a retry would write: it cannot replace the first.
    retry = dict(next(line for line in lines if line.get("path") == "native" and line["round"] == 2), valid=True)
    first = lines.index(next(line for line in lines if line.get("path") == "native" and line["round"] == 2))
    lines[first]["valid"] = False
    status, out = _table(bench, tmp_path, capsys, lines + [retry])
    assert status == 1 and "DUPLICATE: round 2 of native is recorded twice" in out
    # The other math setting of the cell is complete, and gives no verdict alone.
    warm = [line for line in out.splitlines() if "| warm |" in line]
    assert len(warm) == 1 and "WITHHELD: fast_math=0 is duplicate" in warm[0]
    # Fewer rounds than the run planned.
    status, out = _table(bench, tmp_path, capsys, _records("r1", ("native", "op"), 4, planned=5))
    assert status == 1 and "INCOMPLETE" in out and "| warm |" not in out
    # A second run of the same cells is not pooled with the first.
    status, out = _table(bench, tmp_path, capsys, _records("r1", ("native", "op"), 5),
                         _records("r2", ("native", "op"), 5))
    assert status == 1 and "not pooled" in out and "| warm |" not in out
    status, out = _table(bench, tmp_path, capsys, _records("r1", ("native", "op"), 5),
                         _records("r2", ("native", "op"), 5), run=["r2"])
    assert status == 0 and "r2 |" in out and "r1 |" not in out
    # Records without a run id or without the header of their run are not used.
    orphan = [line for line in _records("r3", ("native", "op"), 5) if line["kind"] != "run"]
    status, out = _table(bench, tmp_path, capsys, orphan)
    assert status == 1 and "no header line" in out and "| warm |" not in out


def test_table_withholds_the_verdict_without_both_math_settings(bench, tmp_path, capsys):
    status, out = _table(bench, tmp_path, capsys, _records("r1", ("native", "op"), 5, fast_math=(0,)))
    assert status == 1 and "WITHHELD: fast_math=1 is absent" in out
    lines = _records("r1", ("native", "op"), 5)
    bad = next(line for line in lines if line.get("fast_math") == 1 and line.get("path") == "op")
    bad.update(valid=False, invalid_reason="wrong result")
    status, out = _table(bench, tmp_path, capsys, lines)
    assert status == 1 and "INVALID: op round 0: wrong result" in out
    assert "WITHHELD: fast_math=1 is invalid" in out
    kept = [line for line in out.splitlines() if "| warm |" in line]
    assert len(kept) == 1 and "WITHHELD" in kept[0]


def test_table_marks_compile_gains_and_bad_samples(bench, tmp_path, capsys):
    status, out = _table(bench, tmp_path, capsys, _records("r1", ("native", "op"), 5, times={"native": 0.94}))
    line = next(line for line in out.splitlines() if "| compile |" in line)
    assert status == 0 and "faster, no gain claimed" in line
    status, out = _table(bench, tmp_path, capsys, _records("r1", ("native", "op"), 5, times={"native": 0.5}))
    assert "faster, gain claimed" in next(line for line in out.splitlines() if "| compile |" in line)
    lines = _records("r1", ("native", "op"), 5, times={"native": 0.94})
    next(line for line in lines if line.get("path") == "native" and line["round"] == 4)["compile_s"] = -0.01
    status, out = _table(bench, tmp_path, capsys, lines)
    assert "undecided (a sample is not a positive finite number)" in next(
        line for line in out.splitlines() if "| compile |" in line)


def test_driver_rejects_a_nonzero_exit_with_a_valid_line(bench, tmp_path, monkeypatch, capsys):
    """A process that printed a valid record and then failed is not a measurement."""
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        record = dict(kind="result", run_id="x", row="null", path="op", valid=True, warm_median_s=1.0)
        return argparse.Namespace(stdout=json.dumps(record) + "\n", stderr="crashed late", returncode=len(calls) % 2)

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    monkeypatch.setattr(bench, "_load", lambda arch: {"loadavg_1min": 0.5})
    out = tmp_path / "run.jsonl"
    args = argparse.Namespace(
        arch="cpu", dtype="f64", rows=["null"], paths=None, sites=[1], points=[4096], fast_math=[0], reuse=[1],
        rounds=4, repeats=1, seed=1, python="python", base_python=None, worker_timeout=1.0, device_memory_gib=8.0,
        host_memory_gib=16.0, dry_run=False, out=str(out),
    )
    assert bench.run(args) == 1
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines[0]["kind"] == "run" and lines[0]["rounds"] == 4 and lines[0]["seed"] == 1
    results = lines[1:]
    assert [r["valid"] for r in results] == [False, True, False, True]
    assert "exit status 1" in results[0]["invalid_reason"] and results[0]["returncode"] == 1
    assert all(r["load"] == {"loadavg_1min": 0.5} for r in results)
    assert all("--run-id" in command and "--rounds" in command for command in calls)



# ---- instruction counts of the CUDA code ----

_PTX = """.visible .entry run_c78_0_kernel_0_range_for(
\t.param .b64 a
)
{
\t.local .align 8 .b8 \t__local_depot0[72];
\t.reg .f64 \t%fd<12>;
\t.reg .pred \t%p<3>;
\tld.f64 \t%fd1, [%rd1+8];
\tst.f64 \t[%SP+0], %fd1; // kept in local memory
\tld.f64 \t%fd2, [%SP+0];
\tmul.rn.f64 \t%fd3, %fd1, %fd2;
\tmul.f64 \t%fd4, %fd1, %fd2;
\tsub.rn.f64 \t%fd5, %fd3, %fd4;
\tfma.rn.f64 \t%fd6, %fd1, %fd2, %fd5;
\trcp.rn.f64 \t%fd7, %fd6;
\tsetp.eq.f64 \t%p1, %fd7, 0d0000000000000000;
\tselp.f64 \t%fd9, %fd7, %fd6, %p1;
\tmul.rn.f32 \t%f1, %f1, %f1;
\tbra \t$L__BB0_2;
$L__BB0_2:
\tcall.uni \tnw_inverse3_det_f64, (%rd1);
\tret;
}
.func nw_inverse3_det_f64(
\t.param .b64 x
)
{
\tadd.f64 \t%fd1, %fd1, %fd1;
\tret;
}
"""


@pytest.fixture(name="ptx")
def _ptx():
    path = BENCH.with_name("ptxcount.py")
    if not path.exists():
        pytest.skip("benchmark source not found next to the tests")
    spec = importlib.util.spec_from_file_location("nw_ptxcount", path)
    ptx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ptx)
    return ptx


def test_ptx_instruction_counts(ptx):
    bodies = ptx.definitions(_PTX)
    assert sorted(bodies) == ["nw_inverse3_det_f64", "run_c78_0_kernel_0_range_for"]
    assert ptx.KERNEL.search("run_c78_0_kernel_0_range_for") and not ptx.KERNEL.search("ext_arr_to_matrix_c80_0")
    got = ptx.count(bodies["run_c78_0_kernel_0_range_for"], "f64")
    want = {"mul": 2, "add": 0, "sub": 1, "fma": 1, "div": 0, "rcp": 1, "unrounded": 1, "compare": 1, "select": 1,
            "branch": 1, "call": 1, "load": 2, "store": 1, "stack load": 1, "stack store": 1, "other-precision": 1,
            "local bytes": 72, "reg f64": 12, "reg pred": 3}
    assert {key: got[key] for key in want} == want
    assert ptx.count(bodies["nw_inverse3_det_f64"], "f64")["unrounded"] == 1


def test_f32_instructions_that_flush_are_counted(ptx):
    lines = ("mul.rn.ftz.f32", "mul.ftz.f32", "mul.rn.f32", "add.rn.ftz.f32", "sub.rn.ftz.f32", "fma.rn.ftz.f32",
             "neg.ftz.f32", "div.rn.ftz.f32", "div.full.ftz.f32", "rcp.rn.ftz.f32", "setp.ge.ftz.f32", "setp.ge.f32",
             "selp.f32", "mul.rn.f64")
    got = ptx.count("\n".join(f"\t{line} \t%f1, %f1, %f1;" for line in lines), "f32")
    want = {"mul": 3, "add": 1, "sub": 1, "fma": 1, "neg": 1, "div": 2, "rcp": 1, "unrounded": 1, "compare": 2,
            "select": 1, "other-precision": 1}
    assert {key: got[key] for key in want} == want


def test_registers_and_stack_are_those_of_the_compiled_kernel(ptx, tmp_path, monkeypatch):
    """Read from ``cuobjdump`` for the target the PTX names; without the tools nothing is said."""
    source = tmp_path / "taichi_kernel_nvptx_0001.ptx"
    source.write_bytes(b".version 7.0\n.target sm_80\n.address_size 64\n\0")
    tools = tmp_path / "bin"
    tools.mkdir()
    monkeypatch.setenv("PATH", str(tools))
    assert ptx.ptxas_report(source, tmp_path) == ""
    usage = ("Resource usage:\n Common:\n  GLOBAL:0 CONST[3]:24\n Function run_c78_0_kernel_0_range_for:\n"
             "  REG:254 TEXTURE:0 SURFACE:0 SAMPLER:0 CONST[0]:360 SHARED:0 STACK:1456\n Function helper:\n  REG:8 STACK:0\n")
    for name, text in (("ptxas", f"open({str(tmp_path / 'arguments')!r}, 'w').write(' '.join(sys.argv[1:]))\n"
                                 "assert not open(sys.argv[3], 'rb').read().endswith(b'\\0')"),
                       ("cuobjdump", f"print({usage!r})")):
        (tools / name).write_text(f"#!{sys.executable}\nimport sys\n{text}\n")
        (tools / name).chmod(0o755)
    assert ptx.ptxas_report(source, tmp_path) == "REG 254, STACK 1456"
    assert (tmp_path / "arguments").read_text().startswith("-arch sm_80 ")
    # The same numbers on the line of the name.
    one_line = ("Resource usage:\n Common: GLOBAL:0\n Function run_c4_0: REG:110 GLOBAL:0 STACK:1456\n"
                " Function helper: REG:8 STACK:0\n")
    assert ptx.resource_usage(one_line) == {"run_c4_0": "REG 110, STACK 1456", "helper": "REG 8, STACK 0"}
    assert ptx.resource_usage(usage) == {"run_c78_0_kernel_0_range_for": "REG 254, STACK 1456",
                                         "helper": "REG 8, STACK 0"}
    (tools / "cuobjdump").write_text(f"#!{sys.executable}\nimport sys\nsys.exit('no such section')\n")
    assert ptx.ptxas_report(source, tmp_path) == "cuobjdump failed: no such section"


# ---- rows made from the table of generated operations ----


def test_generated_rows_come_from_the_table(bench):
    names = [entry["name"] for entry in bench.TABLE.GENERATED]
    assert [row for row in bench.ROWS if row.startswith("gen:")] == ["gen:" + name for name in names]
    assert {"gen:inverse3_det", "gen:pk1_to_pk2_pullback"} <= set(bench.ROWS)
    for row in bench.GENERATED:
        assert bench.PATHS[row] == ("native", "native-inline", "native-outline", "op", "copy")
    assert bench.VALUES["gen:inverse3_det"] == (9, 10, 9)
    assert bench.VALUES["gen:pk1_to_pk2_pullback"] == (99, 90, 81)
    # A native path also holds the fields of the inline twin.
    device, _ = bench.memory_estimate("gen:inverse3_det", 1000, 2, "f64")
    assert device == 2 * 2000 * (19 * 8 + 4)


def _generated_case(bench, row, dtype=np.float64, n=5, sites=2):
    data = bench._inputs(row, n, sites, dtype, np)
    total = sum(value.astype(np.float64).reshape(n, sites, -1).sum(axis=-1) for value in data.values())
    got = {}
    for name, signature in bench.GENERATED[row]["outputs"]:
        shape = bench.TABLE.shape(signature)
        if signature == "i":
            got[name] = np.zeros((n, sites), np.int32)
        else:
            got[name] = np.broadcast_to(total.reshape((n, sites) + (1,) * len(shape)), (n, sites) + shape).astype(dtype)
    return data, got


@pytest.mark.parametrize("row", ["gen:inverse3_det", "gen:pk1_to_pk2_pullback"])
def test_generated_inputs_and_the_copy_path(bench, row):
    data, got = _generated_case(bench, row)
    entry = bench.GENERATED[row]
    assert list(data) == [name for name, _, _ in entry["inputs"]]
    for name, signature, kind in entry["inputs"]:
        assert data[name].shape == (5, 2) + bench.TABLE.shape(signature)
        if kind == "near_identity":
            assert np.abs(data[name] - np.eye(3)).max() <= 0.2
    bench._validate(row, "copy", data, got, 1, 0, np)
    wrong = {key: value.copy() for key, value in got.items()}
    wrong[entry["outputs"][0][0]][3, 1] += 1.0
    with pytest.raises(bench.ValidationError, match="differs by"):
        bench._validate(row, "copy", data, wrong, 1, 0, np)
    with pytest.raises(bench.ValidationError, match="one evaluation"):
        bench._validate(row, "copy", data, got, 2, 0, np)


def test_singular_vectors_are_held_to_what_defines_them(bench):
    """Where the forms may round differently, U and V are not those of the inline form."""
    row = "gen:svd3_newton"
    data = bench._inputs(row, 40, 2, np.float32, np)
    U, sizes, Vt = np.linalg.svd(data["F"].astype(np.float64))
    twin = {"U": U, "s": sizes, "V": np.swapaxes(Vt, -1, -2)}
    twin = {key: value.astype(np.float32) for key, value in twin.items()}
    twin["status"] = np.zeros((40, 2), np.int32)
    other = {key: value.copy() for key, value in twin.items()}
    other["U"][..., 1] *= -1
    other["V"][..., 1] *= -1
    bench._validate(row, "native", data, other, 1, 0, np, twin, packed=True)
    bench._validate(row, "native", data, other, 1, 1, np, twin)
    with pytest.raises(bench.ValidationError, match="bits of the inline form"):
        bench._validate(row, "native", data, other, 1, 0, np, twin)
    # A vector that is not one is refused in either form, and so is another singular value.
    wrong = {key: value.copy() for key, value in other.items()}
    wrong["V"][3, 1, :, 0] *= 1.001
    for path, got, inline in (("native", wrong, twin), ("native", other, wrong), ("op", wrong, None)):
        with pytest.raises(bench.ValidationError, match="U S V"):
            bench._validate(row, path, data, got, 1, 0, np, inline, packed=True)
    wrong = {key: value.copy() for key, value in other.items()}
    wrong["s"][3, 1, 0] *= 1.01
    with pytest.raises(bench.ValidationError, match="s differs from the inline form"):
        bench._validate(row, "native", data, wrong, 1, 0, np, twin, packed=True)


@pytest.mark.parametrize("row, vectors, values, message", [
    ("gen:sym_eig3_jacobi", ("evecs",), "evals", "the descent of the ascending L"),
    ("gen:svd3_newton", ("U", "V"), "s", "the ascent of the descending s"),
])
def test_pairs_in_another_order_are_refused_also_where_both_forms_return_them(bench, row, vectors, values, message):
    """Eigenpairs and singular triples in reverse satisfy every product, but not the order of the operation."""
    entry = bench.GENERATED[row]
    operand = entry["inputs"][0][0]
    data = bench._inputs(row, 40, 2, np.float64, np)
    if values == "evals":
        right = dict(zip(("evals", "evecs"), np.linalg.eigh(data[operand])))
    else:
        U, sizes, Vt = np.linalg.svd(data[operand])
        right = {"U": U, "s": sizes, "V": np.swapaxes(Vt, -1, -2)}
    right["status"] = np.zeros((40, 2), np.int32)
    bench._validate(row, "native", data, right, 1, 1, np, right)
    reverse = {key: value[..., ::-1].copy() if key in (*vectors, values) else value for key, value in right.items()}
    # One pair of neighbours exchanged at one point.
    exchanged = {key: value.copy() for key, value in right.items()}
    for key in (*vectors, values):
        exchanged[key][7, 1] = exchanged[key][7, 1][..., [0, 2, 1]]
    compare = bench._module_from_file("nw_native_compare", "tests", "python", "nw_native_compare.py")
    flat = lambda value: value.reshape((-1,) + value.shape[2:])
    operands = {operand: flat(data[operand])}
    ordered = lambda results: [flat(results[name]) for name, _ in entry["outputs"]]
    for what, error, bound, valid in compare.invariant_errors(entry, operands, ordered(right), np.float64):
        assert valid.all() and (error <= bound).all(), what
    for wrong in (reverse, exchanged):
        with pytest.raises(bench.ValidationError, match=message):
            bench._validate(row, "native", data, wrong, 1, 1, np, wrong)
        failed = [what for what, error, bound, _ in
                  compare.invariant_errors(entry, operands, ordered(wrong), np.float64) if (error > bound).any()]
        assert failed == [message]


def test_generated_native_path_is_held_to_the_inline_twin(bench):
    row = "gen:pk1_to_pk2_pullback"
    data, twin = _generated_case(bench, row, np.float32)
    same = {key: value.copy() for key, value in twin.items()}
    bench._validate(row, "native", data, same, 1, 0, np, twin)
    with pytest.raises(bench.ValidationError, match="no inline twin"):
        bench._validate(row, "native-inline", data, same, 1, 0, np)
    # One unit in the last place: refused without fast math, accepted within the bound with it.
    near = {key: value.copy() for key, value in twin.items()}
    near["dSdE"][2, 0, 4, 4] = np.nextafter(near["dSdE"][2, 0, 4, 4], np.float32(np.inf))
    with pytest.raises(bench.ValidationError, match="bits of the inline form"):
        bench._validate(row, "native", data, near, 1, 0, np, twin)
    bench._validate(row, "native", data, near, 1, 1, np, twin)
    # Also where the device compiler packs pairs of f32 operations.
    bench._validate(row, "native", data, near, 1, 0, np, twin, packed=True)
    far = {key: value.copy() for key, value in twin.items()}
    far["dSdE"][2, 0, 4, 4] *= 1.01
    with pytest.raises(bench.ValidationError, match="differs from the inline form"):
        bench._validate(row, "native", data, far, 1, 1, np, twin)
    with pytest.raises(bench.ValidationError, match="differs from the inline form"):
        bench._validate(row, "native", data, far, 1, 0, np, twin, packed=True)
    # A status, a non-finite value and a missing result are refused on every path.
    for path in ("native", "op"):
        bad = {key: value.copy() for key, value in twin.items()}
        bad["status"][1, 1] = 19
        with pytest.raises(bench.ValidationError, match="status is not zero"):
            bench._validate(row, path, data, bad, 1, 0, np, twin)
        bad = {key: value.copy() for key, value in twin.items()}
        bad["S"][0, 0, 1, 1] = np.nan
        with pytest.raises(bench.ValidationError, match="not finite"):
            bench._validate(row, path, data, bad, 1, 0, np, twin)
        with pytest.raises(bench.ValidationError, match="has no output"):
            bench._validate(row, path, data, {"S": twin["S"]}, 1, 0, np, twin)


# ---- element assembly loops ----


class _Array(np.ndarray):
    """A NumPy array with the methods of a Taichi matrix that the loops use."""


def _array(values, dtype=None):
    return np.array(values, dtype=dtype).view(_Array)


class _Field:
    def __init__(self, tail, dtype, shape):
        self.data = np.zeros((shape if isinstance(shape, tuple) else (shape,)) + tail, dtype)

    def from_numpy(self, values):
        assert values.shape == self.data.shape
        self.data[...] = values

    def __getitem__(self, index):
        value = self.data[index]
        return _array(value) if isinstance(value, np.ndarray) else value

    def __setitem__(self, index, value):
        self.data[index] = value


class _Elements:
    """The two stages from their definition, with the storage and native values they were given."""

    def __init__(self):
        self.calls = set()

    @staticmethod
    def _operator(g, F):
        pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
        return np.array([g[i] * F[:, i] if i == j else g[i] * F[:, j] + g[j] * F[:, i] for i, j in pairs])

    def stiffness_column(self, g, C, w, storage, *, F, native):
        self.calls.add(("column", storage, native))
        return _array(w * (C / [1, 1, 1, 2, 2, 2]) @ self._operator(g, F))

    def stiffness_block_accumulate_from_column(self, K, g, H, *, F, native):
        self.calls.add(("accumulate", None, native))
        return _array(K + self._operator(g, F).T @ H)

    def pk1_stiffness_column(self, g, A, w, storage, *, native):
        self.calls.add(("column", storage, native))
        return _array(w * A.reshape(9, 3, 3) @ g)

    def pk1_stiffness_block_accumulate_from_column(self, K, g, H, *, native):
        self.calls.add(("accumulate", None, native))
        return _array(K + np.einsum("j,ijk->ik", g, H.reshape(3, 3, 3)))


def _numpy_taichi():
    """The names of ``ti`` that the loops use, on NumPy values: the kernel runs as plain Python."""
    same = lambda value: value
    zeros = lambda dtype, *shape: _array(np.zeros(shape), dtype)

    class Matrix:
        zero = staticmethod(zeros)
        field = staticmethod(lambda n, m, dtype, shape: _Field((n, m), dtype, shape))

    class Vector:
        zero = staticmethod(zeros)
        field = staticmethod(lambda n, dtype, shape: _Field((n,), dtype, shape))

        def __new__(cls, values):
            return _array(values)

    return argparse.Namespace(
        func=same, kernel=same, static=same, template=lambda: None, Matrix=Matrix, Vector=Vector,
        i32=int, cast=lambda value, dtype: dtype(value), loop_config=lambda **settings: None,
        field=lambda dtype, shape: _Field((), dtype, shape), ndrange=lambda *n: np.ndindex(*n),
        nw=argparse.Namespace(elements=_Elements()),
    )


def test_assembly_rows(bench):
    assert set(bench.LOOPS) == set(_ASSEMBLY)
    assert set(bench.SPLITS) == set(_SPLIT)
    for row in bench.LOOPS:
        extra = () if row in bench.SPLITS else ("op-inplace",)
        if row.startswith("assembly-pk1"):
            extra += ("reference-copied",)
        paths = bench.PATHS[row]
        assert row in bench.ROWS and len(paths) == len(set(paths))
        assert set(paths) == {"native", "op", "reference", "copy", *extra}
    args = argparse.Namespace(rows=["assembly-pk1-hex20", "null"], sites=[1, 8], points=[4096], fast_math=[0, 1],
                              reuse=[1, 16])
    cells = bench._cells(args)
    assert [cell for cell in cells if cell[0] != "null"] == [("assembly-pk1-hex20", 1, 4096, f, 1) for f in (0, 1)]
    assert len(cells) == 2 + 8
    # 512 elements of 8 points: 60 gradient entries, a weight and 81 of the tangent per point.
    device, host = bench.memory_estimate("assembly-pk1-hex20", 4096, 1, "f64")
    assert device == 8 * (4096 * (60 + 1 + 81) + 512 * 3600) and host > device
    # A split row adds the workspace of one pass: 1,024 elements in f64, or all there are.
    passes = {4096: 512, 16384: 1024}
    for points, batch in passes.items():
        assert bench._split_elements("split-pk1-hex20", points // 8, 8) == batch
        extra = bench.memory_estimate("split-pk1-hex20", points, 1, "f64")[0] - bench.memory_estimate(
            "assembly-pk1-hex20", points, 1, "f64")[0]
        assert extra == 8 * batch * 8 * 20 * 30


_ASSEMBLY = [f"assembly-{t}-{e}" for t in ("pk1", "pk2") for e in ("tet4", "hex8", "tet10", "hex20")]
_SPLIT = [f"split-{t}-{e}" for t in ("pk1", "pk2") for e in ("hex8", "hex20")]
_ASSEMBLY += _SPLIT


@pytest.mark.parametrize("row", _ASSEMBLY)
def test_assembly_loops_give_the_dense_product(bench, row):
    """Each path, run as Python on NumPy values, assembles the matrix the validator expects."""
    tangent, nodes, per_element = bench.LOOPS[row]
    points = 2 * per_element if nodes < 20 else per_element
    data = bench._inputs(row, points, 1, np.float64, np)
    for path in bench.PATHS[row]:
        ti = _numpy_taichi()
        run, fields = bench._build(row, path, points, 1, 1, np.float64, ti, data)
        run()
        got = {key: field.data for key, field in fields.items() if key not in data}
        assert list(got) == ["K"] and got["K"].shape == (points // per_element, 3 * nodes, 3 * nodes)
        bench._validate(row, path, data, got, 1, 0, np)
        storage = "flat81" if tangent == "pk1" else "voigt"
        native = path == "native"
        assert ti.nw.elements.calls == (
            set() if path in ("reference", "reference-copied", "copy") else {("column", storage, native), ("accumulate", None, native)})
        # The tangents have no symmetry, so a transposed matrix is refused, and so is one wrong entry.
        # The copy of an element loop has one value in all entries.
        if path != "copy" or row in bench.SPLITS:
            with pytest.raises(bench.ValidationError):
                bench._validate(row, path, data, {"K": np.swapaxes(got["K"], 1, 2)}, 1, 0, np)
        got["K"][-1, 0, -1] += 1e-6
        with pytest.raises(bench.ValidationError):
            bench._validate(row, path, data, got, 1, 0, np)


@pytest.mark.parametrize("path, by_value", [("op", True), ("op-inplace", False), ("reference-copied", True),
                                            ("reference", False)])
def test_which_paths_pass_the_gradients_by_value(bench, path, by_value):
    """A ti.func copies a matrix argument unless its parameter is a template. The paths differ in
    that alone: one read per column node and one per node pair, through one function or the other."""
    row, nodes, per_element = "assembly-pk1-hex8", 8, 8
    calls = {}

    def func(f):
        def counted(*args):
            calls[f.__name__] = calls.get(f.__name__, 0) + 1
            return f(*args)
        return counted

    ti = _numpy_taichi()
    ti.func = func
    data = bench._inputs(row, per_element, 1, np.float64, np)
    run, _ = bench._build(row, path, per_element, 1, 1, np.float64, ti, data)
    run()
    reads = per_element * (nodes + nodes * nodes)
    assert calls.get("node", 0) == (reads if by_value else 0)
    assert calls.get("node_inplace", 0) == (reads if path == "op-inplace" else 0)


@pytest.mark.parametrize("row", _SPLIT)
def test_split_passes_cover_every_element(bench, row, monkeypatch):
    """Three elements in passes of two: the last pass is partial and reuses the workspace."""
    monkeypatch.setattr(bench, "SPLIT_WORKSPACE_BYTES", 2 * 8 * bench.SPLITS[row][1] * 30 * 8)
    data = bench._inputs(row, 24, 1, np.float64, np)
    assert bench._split_elements(row, 3, 8) == 2
    run, fields = bench._build(row, "op", 24, 1, 1, np.float64, _numpy_taichi(), data)
    run()
    bench._validate(row, "op", data, {"K": fields["K"].data}, 1, 0, np)


def test_points_that_are_no_whole_elements_are_refused(bench, tmp_path, capsys):
    args = argparse.Namespace(
        arch="cpu", dtype="f64", rows=["assembly-pk2-hex8"], paths=None, sites=[1], points=[4100], fast_math=[0],
        reuse=[1], rounds=7, repeats=1, seed=1, python="python", base_python=None, worker_timeout=1.0,
        device_memory_gib=8.0, host_memory_gib=16.0, dry_run=True, out=str(tmp_path / "run.jsonl"),
    )
    assert bench.run(args) == 2 and "8 quadrature points per element" in capsys.readouterr().err
    args.points = [4096]
    assert bench.run(args) == 0
