# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Diagnostic JIT and offline-cache counters (TI_NW_CUDA_JIT_STATS).

The variable is read once per process, so every case runs in a fresh Python
process. When it is set, every Program::finalize prints one line on stderr
with the process totals so far; when it is unset nothing is printed.
"""

import os
import re
import subprocess
import sys
import textwrap

import pytest

import taichi as ti
from tests import test_utils

PREFIX = "[TI_NW_CUDA_JIT_STATS]"
KEYS = [
    "programs",
    "runtime_modules",
    "kernel_modules",
    "ptx_bytes",
    "driver_loads",
    "cache_memory_hits",
    "cache_disk_hits",
    "cache_misses",
    "cache_disk_failures",
    "cache_files_read",
    "cache_read_bytes",
    "cache_files_written",
    "cache_write_bytes",
    "ptx_cache_hits",
    "ptx_cache_saved",
    "ptx_cache_rejected",
    "ptx_cache_bypassed",
]

_SCRIPT = textwrap.dedent(
    """
    import sys
    import taichi as ti

    ti.init(arch=getattr(ti, sys.argv[1]), enable_fallback=False,
            offline_cache=True, offline_cache_file_path=sys.argv[2])

    @ti.kernel
    def probe(a: ti.i32) -> ti.i32:
        return a * 3 + 1

    assert probe(4) == 13
    assert probe(5) == 16
    # Destroying the program writes the offline cache and prints the line.
    ti.reset()
    """
)


def _run(tmp_path, arch, cache, stats):
    script = tmp_path / "stats_probe.py"
    script.write_text(_SCRIPT)
    env = dict(os.environ)
    # TI_ARCH would override the arch= argument of ti.init.
    for name in ("TI_NW_CUDA_JIT_STATS", "TI_OFFLINE_CACHE_FILE_PATH", "TI_ARCH"):
        env.pop(name, None)
    if stats is not None:
        env["TI_NW_CUDA_JIT_STATS"] = stats
    result = subprocess.run(
        [sys.executable, str(script), arch, str(cache)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return [line for line in result.stderr.splitlines() if line.startswith(PREFIX)]


def _parse(line):
    fields = line[len(PREFIX) :].split()
    pairs = [field.split("=") for field in fields]
    assert all(len(pair) == 2 for pair in pairs), line
    assert [key for key, _ in pairs] == KEYS
    assert all(re.fullmatch(r"[0-9]+", value) for _, value in pairs), line
    return {key: int(value) for key, value in pairs}


def _arch_param(arch_name):
    arch = getattr(ti, arch_name)
    if arch not in test_utils.expected_archs():
        pytest.skip(f"{arch_name} not available")


@pytest.mark.parametrize("stats", [None, "", "0"])
def test_no_line_unless_set(tmp_path, stats):
    _arch_param("cpu")
    assert _run(tmp_path, "cpu", tmp_path / "cache", stats) == []


@pytest.mark.parametrize("arch_name", ["cpu", "cuda"])
def test_counts_cold_then_warm(tmp_path, arch_name):
    _arch_param(arch_name)
    cache = tmp_path / "cache"

    lines = _run(tmp_path, arch_name, cache, "1")
    assert len(lines) == 1
    cold = _parse(lines[0])
    assert cold["programs"] == 1
    assert cold["cache_misses"] >= 1
    # The second call of the kernel finds it in memory.
    assert cold["cache_memory_hits"] >= 1
    assert cold["cache_disk_hits"] == 0
    assert cold["cache_files_read"] == 0
    assert cold["cache_files_written"] >= 1
    assert cold["cache_write_bytes"] > 0

    lines = _run(tmp_path, arch_name, cache, "1")
    assert len(lines) == 1
    warm = _parse(lines[0])
    assert warm["cache_disk_hits"] >= 1
    assert warm["cache_disk_failures"] == 0
    assert warm["cache_files_read"] == warm["cache_disk_hits"]
    assert warm["cache_read_bytes"] > 0
    assert warm["cache_files_written"] == 0

    for counts in (cold, warm):
        if arch_name == "cuda":
            # Clean runs have no failed cached load or lookup to retry.
            assert counts["ptx_cache_rejected"] == 0
            assert counts["runtime_modules"] == 1
            assert counts["kernel_modules"] >= 1
            assert counts["driver_loads"] == counts["runtime_modules"] + counts["kernel_modules"]
            assert counts["ptx_bytes"] > 0
        else:
            assert counts["runtime_modules"] == 0
            assert counts["kernel_modules"] == 0
            assert counts["driver_loads"] == 0
            assert counts["ptx_bytes"] == 0
