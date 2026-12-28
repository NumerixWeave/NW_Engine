# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Diagnostic override of the emitted CUDA target (TI_NW_CUDA_TARGET).

The variable is read once, when the process creates its CUDA context, so every
case runs in a fresh Python process. ``_ti_core.nw_cuda_emitted_target()``
reports the target the process emitted code for, or "" before any CUDA
context exists.
"""

import os
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest

import taichi as ti
from tests import test_utils

_CUDA_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import taichi as ti
    from taichi._lib import core as _ti_core

    before = _ti_core.nw_cuda_emitted_target()
    cache = sys.argv[1]
    if cache == "-":
        options = dict(offline_cache=False)
    else:
        options = dict(offline_cache=True, offline_cache_file_path=cache)
    # "asm" writes the PTX of every module to the working directory.
    options["print_kernel_asm"] = sys.argv[2:] == ["asm"]
    ti.init(arch=ti.cuda, enable_fallback=False, **options)

    n = 4096
    x = ti.field(ti.f32, shape=n)
    total = ti.field(ti.f64, shape=())
    p = ti.field(ti.i32)
    ti.root.pointer(ti.i, 64).dense(ti.i, 32).place(p)

    @ti.kernel
    def compute():
        for i in x:
            x[i] = ti.sqrt(ti.cast(i, ti.f32)) + 0.5 * i
            total[None] += ti.cast(i, ti.f64)

    @ti.kernel
    def activate():
        for i in range(n // 2):
            p[i] = i % 7 + 1

    compute()
    activate()
    k = np.arange(n, dtype=np.float32)
    assert np.allclose(x.to_numpy(), np.sqrt(k) + 0.5 * k, rtol=1e-5)
    assert total[None] == n * (n - 1) / 2
    # The pointer field has 64 * 32 = n // 2 cells, all written by activate().
    assert p.shape == (n // 2,)
    assert np.array_equal(p.to_numpy(), np.arange(n // 2) % 7 + 1)
    print("BEFORE", repr(before))
    print("TARGET", _ti_core.nw_cuda_emitted_target())
    print("DEVICE", ti.lang.impl.get_cuda_compute_capability())
    # Destroying the program writes the offline cache.
    ti.reset()
    """
)

_CPU_SCRIPT = textwrap.dedent(
    """
    import taichi as ti
    from taichi._lib import core as _ti_core

    assert _ti_core.nw_cuda_emitted_target() == ""
    assert _ti_core.nw_cuda_emitted_target() == ""
    ti.init(arch=ti.cpu, offline_cache=False)
    x = ti.field(ti.i32, shape=8)

    @ti.kernel
    def fill():
        for i in x:
            x[i] = i * i

    fill()
    assert x[7] == 49
    print("TARGET", repr(_ti_core.nw_cuda_emitted_target()))
    """
)


def _require_cuda():
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("CUDA not available")


def _run(script, args, target=None, cwd=None):
    env = dict(os.environ)
    # TI_ARCH would override the arch= argument of ti.init.
    for name in (
        "TI_NW_CUDA_TARGET",
        "TI_NW_CUDA_LOOP_UNROLL",
        "TI_NW_CUDA_SLP",
        "TI_OFFLINE_CACHE_FILE_PATH",
        "TI_ARCH",
    ):
        env.pop(name, None)
    if target is not None:
        env["TI_NW_CUDA_TARGET"] = target
    return subprocess.run(
        [sys.executable, str(script)] + args, capture_output=True, text=True, env=env, cwd=cwd, timeout=300
    )


def _ptx_targets(directory):
    """The `.target` of every PTX module the child wrote with print_kernel_asm."""
    files = sorted(pathlib.Path(directory).glob("taichi_kernel_nvptx_*.ptx"))
    assert files, "no PTX file was written"
    targets = set()
    for path in files:
        targets.update(re.findall(rb"^\.target (sm_\d+)", path.read_bytes(), re.MULTILINE))
    return {t.decode() for t in targets}


def _report(result):
    assert result.returncode == 0, result.stdout + result.stderr
    fields = {}
    for line in result.stdout.splitlines():
        name, _, value = line.partition(" ")
        if name in ("BEFORE", "TARGET", "DEVICE"):
            fields[name] = value
    return fields


@pytest.fixture(scope="module")
def cuda_script(tmp_path_factory):
    _require_cuda()
    path = tmp_path_factory.mktemp("cuda_target") / "probe.py"
    path.write_text(_CUDA_SCRIPT)
    return path


@pytest.fixture(scope="module")
def device_cc(cuda_script):
    return int(_report(_run(cuda_script, ["-"]))["DEVICE"])


def _lower_target(device_cc):
    lower = [cc for cc in (70, 75, 80, 86) if cc < device_cc]
    if not lower:
        pytest.skip("no lower target to compare with")
    return f"sm_{max(lower)}"


@pytest.mark.parametrize("target", [None, ""])
def test_default_is_the_device_target(cuda_script, device_cc, target, tmp_path):
    fields = _report(_run(cuda_script, ["-", "asm"], target, cwd=tmp_path))
    assert fields["BEFORE"] == "''"
    assert fields["TARGET"] == f"sm_{device_cc}"
    assert fields["DEVICE"] == str(device_cc)
    assert _ptx_targets(tmp_path) == {f"sm_{device_cc}"}


@pytest.mark.parametrize("target", ["sm_80", "sm_86", "sm_120"])
def test_lower_target_is_used_and_computes(cuda_script, device_cc, target, tmp_path):
    if int(target[3:]) >= device_cc:
        pytest.skip(f"{target} is not below the device")
    fields = _report(_run(cuda_script, ["-", "asm"], target, cwd=tmp_path))
    assert fields["TARGET"] == target
    # The device's own capability is still what the driver reports.
    assert fields["DEVICE"] == str(device_cc)
    # The PTX itself was emitted for the requested target.
    assert _ptx_targets(tmp_path) == {target}


@pytest.mark.parametrize("target", ["sm86", "sm_86a", "sm_086", "compute_86", " sm_86", "sm_8", "sm_1210"])
def test_malformed_target_fails(cuda_script, target):
    result = _run(cuda_script, ["-"], target)
    assert result.returncode != 0
    assert f"TI_NW_CUDA_TARGET='{target}' is not a CUDA target name" in result.stdout + result.stderr


@pytest.mark.parametrize("target", ["sm_60", "sm_63", "sm_99"])
def test_target_below_sm_70_or_unknown_to_llvm_fails(cuda_script, device_cc, target):
    if int(target[3:]) > device_cc:
        pytest.skip(f"device below {target}")
    result = _run(cuda_script, ["-"], target)
    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert f"TI_NW_CUDA_TARGET='{target}' is not an accepted target" in output
    assert "Targets below sm_70 are not accepted" in output


@pytest.mark.parametrize("above", [1, 999])
def test_target_above_the_device_fails(cuda_script, device_cc, above):
    target = f"sm_{device_cc + 1}" if above == 1 else "sm_999"
    result = _run(cuda_script, ["-"], target)
    assert result.returncode != 0
    assert f"TI_NW_CUDA_TARGET='{target}' is above what this device can run" in result.stdout + result.stderr


def _tic_files(cache):
    return {p.name: p.stat().st_mtime_ns for p in pathlib.Path(cache).rglob("*.tic")}


def _age(cache):
    old = 1_000_000_000 * 10**9
    for path in pathlib.Path(cache).rglob("*.tic"):
        os.utime(path, ns=(old, old))


def test_offline_cache_keeps_targets_apart(cuda_script, device_cc, tmp_path):
    lower = _lower_target(device_cc)
    cache = str(tmp_path / "cache")

    assert _report(_run(cuda_script, [cache]))["TARGET"] == f"sm_{device_cc}"
    first = _tic_files(cache)
    assert first

    # Another target compiles every kernel again under new keys.
    assert _report(_run(cuda_script, [cache], lower))["TARGET"] == lower
    second = _tic_files(cache)
    new = set(second) - set(first)
    assert len(new) == len(first)

    # Back on the default target, every kernel is loaded from the cache: no
    # file is added and none is written again.
    _age(cache)
    aged = _tic_files(cache)
    assert _report(_run(cuda_script, [cache]))["TARGET"] == f"sm_{device_cc}"
    assert _tic_files(cache) == aged


def test_query_does_not_initialize_cuda(tmp_path):
    script = tmp_path / "cpu.py"
    script.write_text(_CPU_SCRIPT)
    # An invalid value would fail at CUDA context creation, so a clean run
    # also shows that the CPU program never created one.
    fields = _report(_run(script, [], "not-a-target"))
    assert fields["TARGET"] == "''"
