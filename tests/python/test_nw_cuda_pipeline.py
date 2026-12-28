# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Loop unrolling and SLP vectorisation in the CUDA optimisation pipeline.

Both are on by default. The diagnostic variables TI_NW_CUDA_LOOP_UNROLL and
TI_NW_CUDA_SLP ("0" or "1"; unset or empty for the default) override them;
they are read once, when the process creates its CUDA context, so every case
runs in a fresh Python process. ``_ti_core.nw_cuda_pipeline()`` reports the
settings the process used, such as "unroll=1,slp=1", or "" before any CUDA
context exists.
"""

import functools
import os
import pathlib
import re
import struct
import subprocess
import sys
import textwrap

import pytest

import taichi as ti
from tests import test_utils
from tests.python import test_nw_cuda_jit_stats as stats_probe

_SWITCHES = ("TI_NW_CUDA_LOOP_UNROLL", "TI_NW_CUDA_SLP")
_CLEARED = (
    "TI_NW_CUDA_TARGET",
    "TI_NW_CUDA_PTX_CACHE",
    "TI_NW_CUDA_JIT_STATS",
    "TI_OFFLINE_CACHE_FILE_PATH",
    "TI_ARCH",
) + _SWITCHES
_MAGIC = b"NWPTX\0"

# One CUDA kernel shaped like the multiphase loops of a KKS phase-field model:
# `phases` is a Python int, so `for a in range(phases)` has a trip count known
# at compile time, but it is not ti.static, so Taichi emits a loop that indexes
# local vectors with the loop variable. The loops sit inside a branch that
# depends on the data. Writes the PTX of every module to the working directory.
# The diagnostic query is made last and tolerates its absence, so that on a
# build without it the test still reaches its PTX check.
_PHASE_LOOP_SCRIPT = textwrap.dedent(
    """
    import numpy as np
    import taichi as ti
    from taichi._lib import core as _ti_core

    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, offline_cache=False, print_kernel_asm=True)
    phases = 4
    n = 1024
    phi = ti.Vector.field(phases, ti.f64, shape=n)
    out = ti.field(ti.f64, shape=n)
    rng = np.random.default_rng(7)
    values = rng.random((n, phases))
    phi.from_numpy(values)

    @ti.kernel
    def nw_phase_loops():
        for c in phi:
            p = phi[c]
            acc = 0.0
            if p.sum() > 2.0:
                g = ti.Vector([0.0, 0.0, 0.0, 0.0], dt=ti.f64)
                for a in range(phases):
                    g[a] = p[a] * (a + 1.0) - p[(a + 1) % phases]
                for a in range(phases):
                    acc += g[a] * p[a]
            out[c] = acc

    nw_phase_loops()
    g = values * np.arange(1.0, phases + 1.0) - np.roll(values, -1, axis=1)
    expected = np.where(values.sum(axis=1) > 2.0, (g * values).sum(axis=1), 0.0)
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-12, atol=1e-12)
    query = getattr(_ti_core, "nw_cuda_pipeline", None)
    print("PIPELINE", query() if query else "<absent>")
    ti.reset()
    """
)

# A small CUDA program for the switch and offline-cache cases.
_PROBE_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import taichi as ti
    from taichi._lib import core as _ti_core

    cache = sys.argv[1]
    if cache == "-":
        options = dict(offline_cache=False)
    else:
        options = dict(offline_cache=True, offline_cache_file_path=cache)
    ti.init(arch=ti.cuda, enable_fallback=False, **options)
    x = ti.field(ti.f32, shape=256)

    @ti.kernel
    def fill():
        for i in x:
            v = ti.Vector([0.0, 0.0, 0.0])
            for a in range(3):
                v[a] = i * (a + 1.0)
            x[i] = v.sum()

    fill()
    assert np.allclose(x.to_numpy(), 6.0 * np.arange(256))
    print("PIPELINE", _ti_core.nw_cuda_pipeline())
    # Destroying the program writes the offline cache.
    ti.reset()
    """
)

# Whether this machine can run a CUDA kernel at all.
_DEVICE_SCRIPT = textwrap.dedent(
    """
    import taichi as ti

    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    x = ti.field(ti.i32, shape=4)

    @ti.kernel
    def fill():
        for i in x:
            x[i] = i + 1

    fill()
    assert x[3] == 4
    print("CUDA_DEVICE_OK")
    """
)

_CPU_SCRIPT = textwrap.dedent(
    """
    import taichi as ti
    from taichi._lib import core as _ti_core

    ti.init(arch=ti.cpu, offline_cache=False)
    x = ti.field(ti.i32, shape=8)

    @ti.kernel
    def fill():
        for i in x:
            x[i] = i * i

    fill()
    assert x[7] == 49
    print("PIPELINE", repr(_ti_core.nw_cuda_pipeline()))
    """
)


def _env(switches=None, stats=False):
    env = dict(os.environ)
    # TI_ARCH would override the arch= argument of ti.init.
    for name in _CLEARED:
        env.pop(name, None)
    if stats:
        env["TI_NW_CUDA_JIT_STATS"] = "1"
    env.update(switches or {})
    return env


def _run(script, args, switches=None, cwd=None, stats=False):
    return subprocess.run(
        [sys.executable, str(script)] + args,
        capture_output=True,
        text=True,
        env=_env(switches, stats),
        cwd=cwd,
        timeout=600,
    )


@functools.lru_cache(maxsize=None)
def _cuda_device_problem():
    """None if a clean child process can run a CUDA kernel, else its output.

    The child gets none of the switches, so a failure here is about the
    device, not about the values the malformed-switch cases pass."""
    result = subprocess.run(
        [sys.executable, "-c", _DEVICE_SCRIPT], capture_output=True, text=True, env=_env(), timeout=300
    )
    if result.returncode == 0 and "CUDA_DEVICE_OK" in result.stdout:
        return None
    return (result.stdout + result.stderr).strip()[-400:]


def _require_cuda():
    # Selection (TI_WANTED_ARCHS or detection of the CUDA library) and a usable
    # device are separate conditions: the library may load with no device.
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("CUDA not selected")
    problem = _cuda_device_problem()
    if problem is not None:
        pytest.skip(f"no usable CUDA device: {problem}")


def _pipeline(result):
    assert result.returncode == 0, result.stdout + result.stderr
    for line in result.stdout.splitlines():
        name, _, value = line.partition(" ")
        if name == "PIPELINE":
            return value
    raise AssertionError(result.stdout + result.stderr)


def _ptx_definitions(text):
    """Bodies of the .entry and .func definitions of a PTX module, by name."""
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


def _kernel_module(directory, kernel):
    """Definitions of the one PTX module that holds `kernel`. The module is
    taken as a whole because Taichi may move a kernel's loop body into a
    device function of the same module."""
    found = []
    for path in sorted(pathlib.Path(directory).glob("taichi_kernel_nvptx_*.ptx")):
        # Taichi's PTX dumps end with a NUL byte.
        definitions = _ptx_definitions(path.read_bytes().rstrip(b"\0").decode())
        if any(kernel in name for name in definitions):
            found.append(definitions)
    assert len(found) == 1, sorted(p.name for p in pathlib.Path(directory).iterdir())
    return found[0]


def _depot_bytes(definitions):
    return sum(int(size) for body in definitions.values() for size in re.findall(r"__local_depot\d+\[(\d+)\]", body))


@pytest.mark.parametrize("unroll", [None, "", "1", "0"])
def test_cuda_phase_loops_keep_local_vectors_out_of_local_memory(unroll, tmp_path):
    """A non-static loop of four trips over local f64 vectors, inside a
    data-dependent branch: with loop unrolling on (the default) the loop is
    fully unrolled, every index becomes a constant and the vectors are
    registers, so the module has no __local_depot. With
    TI_NW_CUDA_LOOP_UNROLL=0 the loop stays rolled and the vectors, indexed by
    the loop variable, live in per-thread local memory; that case documents
    the mechanism and fails if the override stops having an effect.

    The PTX is checked before the reported setting, so that on a build with
    unrolling off by default the default case fails on its code."""
    _require_cuda()
    script = tmp_path / "phase_loops.py"
    script.write_text(_PHASE_LOOP_SCRIPT)
    switches = {} if unroll is None else {"TI_NW_CUDA_LOOP_UNROLL": unroll}
    result = _run(script, [], switches, cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    module = _kernel_module(tmp_path, "nw_phase_loops")
    expected_unroll = "0" if unroll == "0" else "1"
    if expected_unroll == "1":
        assert "__local_depot" not in "\n".join(module.values()), module
        assert not any(re.search(r"\b(ld|st)\.local\b", body) for body in module.values()), module
    else:
        assert _depot_bytes(module) > 0, module

    assert _pipeline(result) == f"unroll={expected_unroll},slp=1"


@pytest.mark.parametrize(
    "switches, expected",
    [
        ({}, "unroll=1,slp=1"),
        ({"TI_NW_CUDA_LOOP_UNROLL": "", "TI_NW_CUDA_SLP": ""}, "unroll=1,slp=1"),
        ({"TI_NW_CUDA_LOOP_UNROLL": "0"}, "unroll=0,slp=1"),
        ({"TI_NW_CUDA_SLP": "0"}, "unroll=1,slp=0"),
        ({"TI_NW_CUDA_LOOP_UNROLL": "1", "TI_NW_CUDA_SLP": "1"}, "unroll=1,slp=1"),
        ({"TI_NW_CUDA_LOOP_UNROLL": "0", "TI_NW_CUDA_SLP": "0"}, "unroll=0,slp=0"),
    ],
)
def test_switches_are_applied(switches, expected, tmp_path):
    """The reported setting follows the variables. For SLP this, and the PTX
    stamp below, is all that is checked: no difference in the PTX is known
    that SLP vectorisation reliably makes (NVPTX registers are 32 bits wide,
    and the code generator's own load/store vectoriser forms vector loads and
    stores either way), and on explicit KKS SLP on or off made no measured
    difference."""
    _require_cuda()
    script = tmp_path / "probe.py"
    script.write_text(_PROBE_SCRIPT)
    assert _pipeline(_run(script, ["-"], switches)) == expected


@pytest.mark.parametrize("name", _SWITCHES)
@pytest.mark.parametrize("value", ["2", "-1", "01", " 1", "on", "true", "yes"])
def test_malformed_switch_fails(name, value, tmp_path):
    _require_cuda()
    script = tmp_path / "probe.py"
    script.write_text(_PROBE_SCRIPT)
    result = _run(script, ["-"], {name: value})
    assert result.returncode != 0
    assert f"{name}='{value}' is not accepted: expected 0 or 1" in result.stdout + result.stderr


def _ptx_stamps(cache):
    """The PTX stamp of every .tic file of the cache that carries PTX."""
    stamps = []
    for path in sorted(pathlib.Path(cache).rglob("*.tic")):
        data = path.read_bytes()
        _, metadata_size, _ = struct.unpack_from("=IQQ", data, 4)
        start = 24 + metadata_size
        if data[start : start + 6] != _MAGIC:
            continue
        ir, stamp, _ = struct.unpack_from("<QQQ", data, start + 8)
        body = start + 32
        stamps.append(data[body + ir : body + ir + stamp].decode())
    return stamps


@pytest.mark.parametrize(
    "switches, unroll, slp",
    [({}, 1, 1), ({"TI_NW_CUDA_LOOP_UNROLL": "0"}, 0, 1), ({"TI_NW_CUDA_SLP": "0"}, 1, 0)],
)
def test_ptx_stamp_carries_both_switches(switches, unroll, slp, tmp_path):
    """The stamp stored with cached PTX names both settings, so a PTX image is
    rejected under another setting even if the kernel key let it be found."""
    _require_cuda()
    script = tmp_path / "probe.py"
    script.write_text(_PROBE_SCRIPT)
    cache = tmp_path / "cache"
    _pipeline(_run(script, [str(cache)], switches))
    stamps = _ptx_stamps(cache)
    assert stamps
    for stamp in stamps:
        assert f":unroll={unroll},slp={slp}:" in stamp, stamp


def _stats(result):
    assert result.returncode == 0, result.stdout + result.stderr
    lines = [line for line in result.stderr.splitlines() if line.startswith(stats_probe.PREFIX)]
    assert len(lines) == 1, result.stderr
    return stats_probe._parse(lines[0])


def _tic_files(cache):
    return {p.name: p.stat().st_mtime_ns for p in pathlib.Path(cache).rglob("*.tic")}


def test_offline_cache_keeps_pipeline_settings_apart(tmp_path):
    _require_cuda()
    script = tmp_path / "probe.py"
    script.write_text(_PROBE_SCRIPT)
    cache = str(tmp_path / "cache")

    # Kernels that bypass PTX reuse (see BUILD.md) are counted as bypassed;
    # every other kernel module saves or reuses its PTX.
    cold = _stats(_run(script, [cache], stats=True))
    assert cold["ptx_cache_saved"] > 0
    assert cold["ptx_cache_saved"] + cold["ptx_cache_bypassed"] == cold["kernel_modules"]
    first = _tic_files(cache)
    assert first

    # Each other setting finds nothing under its keys and compiles every
    # kernel again.
    seen = dict(first)
    for switches in ({"TI_NW_CUDA_LOOP_UNROLL": "0"}, {"TI_NW_CUDA_SLP": "0"}):
        other = _stats(_run(script, [cache], switches, stats=True))
        assert other["cache_disk_hits"] == other["ptx_cache_hits"] == 0, switches
        assert other["ptx_cache_saved"] == cold["ptx_cache_saved"], switches
        now = _tic_files(cache)
        assert len(set(now) - set(seen)) == len(first), switches
        seen = now

    # Back on the default, every kernel is a warm hit: loaded from disk, its
    # PTX reused, nothing compiled and no file written.
    before = _tic_files(cache)
    warm = _stats(_run(script, [cache], stats=True))
    assert warm["cache_misses"] == 0 and warm["cache_disk_hits"] > 0
    assert warm["ptx_cache_hits"] == cold["ptx_cache_saved"]
    assert warm["ptx_cache_hits"] + warm["ptx_cache_bypassed"] == warm["kernel_modules"]
    assert warm["ptx_cache_rejected"] == warm["ptx_cache_saved"] == warm["cache_files_written"] == 0
    assert _tic_files(cache) == before


def test_query_does_not_initialize_cuda(tmp_path):
    script = tmp_path / "cpu.py"
    script.write_text(_CPU_SCRIPT)
    # Invalid values would fail at CUDA context creation, so a clean run also
    # shows that the CPU program never created one.
    result = _run(script, [], {name: "not-a-switch" for name in _SWITCHES})
    assert _pipeline(result) == "''"
