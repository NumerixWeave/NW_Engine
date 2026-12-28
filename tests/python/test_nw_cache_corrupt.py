# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""A fresh process repairs a damaged entry and the next process hits disk."""

import multiprocessing
import os
import re
import struct

import pytest

import taichi as ti
from taichi._lib import core
from tests import test_utils
from tests.python.test_nw_cache_lock import OLD_MTIME_NS, _run, _run_processes


def _child(arch, cache, build):
    core.nw_set_offline_cache_build_id_override(build)
    _run(arch, cache, ["triple", "square"])


@pytest.mark.parametrize(
    "arch", ["cpu", pytest.param("cuda", marks=pytest.mark.run_in_serial)]
)
@pytest.mark.parametrize(
    "damage",
    [
        "delete", "empty", "truncate", "append", "flip", "swap", "build",
        pytest.param("arch", marks=pytest.mark.run_in_serial),
        "meta-delete", "meta-empty", "meta-truncate", "meta-body-flip",
        "meta-id-length", "meta-random",
    ],
)
def test_cache_repair(tmp_path, arch, damage, monkeypatch, capfd):
    available = test_utils.expected_archs()
    if getattr(ti, arch) not in available:
        pytest.skip("backend not available")
    other_arch = "cuda" if arch == "cpu" else "cpu"
    if damage == "arch" and getattr(ti, other_arch) not in available:
        pytest.skip("both architectures required")
    for name in (
        "TI_ARCH",
        "TI_OFFLINE_CACHE",
        "TI_OFFLINE_CACHE_FILE_PATH",
        "TI_OFFLINE_CACHE_LOCK_TIMEOUT_MS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TI_LOG_LEVEL", "debug")
    monkeypatch.setenv("TI_OFFLINE_CACHE_CLEANING_POLICY", "never")
    ctx = multiprocessing.get_context("spawn")

    def run(cache=tmp_path, build="build-a", backend=arch):
        child = ctx.Process(target=_child, args=(backend, cache, build))
        _run_processes([child])
        out, err = capfd.readouterr()
        return out + err

    log = run()
    keys = {}
    for name in ("triple", "square"):
        match = re.search(rf"Cache kernel '{name}[^']*' \(key='([^']+)'\)", log)
        assert match, log
        keys[name] = match[1]

    path = tmp_path / (keys["triple"] + ".tic")
    if damage.startswith("meta-"):
        path = tmp_path / "ticache.tcb"
    original = path.read_bytes()
    if damage in ("delete", "meta-delete"):
        path.unlink()
    elif damage in ("empty", "meta-empty"):
        path.write_bytes(b"")
    elif damage in ("truncate", "meta-truncate"):
        path.write_bytes(original[: len(original) // 2])
    elif damage == "append":
        path.write_bytes(original + b"extra")
    elif damage in ("flip", "meta-body-flip"):
        contents = bytearray(original)
        contents[len(contents) // 2] ^= 1
        path.write_bytes(contents)
    elif damage == "meta-id-length":
        contents = bytearray(original)
        offset = struct.calcsize("N") + struct.calcsize("=3H")
        struct.pack_into("N", contents, offset, len(original) * 2)
        path.write_bytes(contents)
    elif damage == "swap":
        path.write_bytes((tmp_path / (keys["square"] + ".tic")).read_bytes())
    elif damage == "arch":
        foreign = tmp_path / "foreign"
        log = run(foreign, backend=other_arch)
        match = re.search(r"Cache kernel 'triple[^']*' \(key='([^']+)'\)", log)
        assert match, log
        path.write_bytes((foreign / (match[1] + ".tic")).read_bytes())
    elif damage == "build":
        foreign = tmp_path / "foreign"
        run(foreign, "build-b")
        path.write_bytes((foreign / path.name).read_bytes())
    else:
        path.write_bytes(os.urandom(len(original)))

    log = run()
    diagnostic = rf"(?:metadata file|Load cache file) {re.escape(str(path))}"
    assert re.search(diagnostic + r" (?:has|not found|failed)", log), log
    for name, key in keys.items():
        if damage.startswith("meta-") or name == "triple":
            compiled = rf"Cache kernel '{name}[^']*' \(key='{key}'\)"
            assert re.search(compiled, log), log
        else:
            hit = rf"Create kernel '{name}[^']*' from cache"
            assert re.search(hit, log), log

    files = set(tmp_path.glob("*.tic"))
    assert path.exists()
    for f in files:
        os.utime(f, ns=(OLD_MTIME_NS, OLD_MTIME_NS))
    log = run()
    for name in keys:
        assert re.search(rf"Create kernel '{name}[^']*' from cache", log), log
    assert set(tmp_path.glob("*.tic")) == files
    assert "Cache kernel '" not in log
    assert all(f.stat().st_mtime_ns == OLD_MTIME_NS for f in files)


@pytest.fixture
def cpu_cache_run(monkeypatch, capfd):
    """Runs kernels in a fresh process and returns its log."""
    if ti.cpu not in test_utils.expected_archs():
        pytest.skip("CPU backend not selected")
    for name in (
        "TI_ARCH",
        "TI_OFFLINE_CACHE",
        "TI_OFFLINE_CACHE_FILE_PATH",
        "TI_OFFLINE_CACHE_LOCK_TIMEOUT_MS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TI_LOG_LEVEL", "debug")
    monkeypatch.setenv("TI_OFFLINE_CACHE_CLEANING_POLICY", "lru")
    ctx = multiprocessing.get_context("spawn")

    def run(cache, kernels):
        _run_processes([ctx.Process(target=_run, args=("cpu", cache, kernels))])
        out, err = capfd.readouterr()
        return out + err

    return run


@pytest.mark.skipif(os.name != "posix", reason="POSIX path errors")
@pytest.mark.parametrize("obstacle", ["file", "loop"])
def test_cache_directory_cannot_be_created(tmp_path, obstacle, cpu_cache_run):
    # Neither obstacle depends on permissions, which root ignores.
    blocked = tmp_path / "blocked"
    if obstacle == "file":
        blocked.write_bytes(b"not a directory")
    else:
        blocked.symlink_to(blocked)
    cache = blocked / "cache"
    # The child exits with an error if ti.reset() raises.
    log = cpu_cache_run(cache, ["triple"])
    assert re.search(rf"Could not create {re.escape(str(cache))}: .*were not written", log), log


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes and symlinks")
@pytest.mark.parametrize("obstacle", ["mode", "loop"])
def test_unreadable_index_is_kept(tmp_path, obstacle, cpu_cache_run):
    if obstacle == "mode" and os.geteuid() == 0:
        pytest.skip("root reads files of any mode")
    cpu_cache_run(tmp_path, ["triple"])
    index = tmp_path / "ticache.tcb"
    saved = tmp_path / "saved.tcb"
    contents = index.read_bytes()
    entries = {path: path.read_bytes() for path in tmp_path.glob("*.tic")}
    assert entries

    if obstacle == "mode":
        # Write-only: a writer could replace the index but cannot merge with it.
        index.chmod(0o200)
    else:
        index.rename(saved)
        index.symlink_to(index)
    log = cpu_cache_run(tmp_path, ["square"])
    assert re.search(rf"Could not read {re.escape(str(index))}\. .*were not written", log), log
    if obstacle == "mode":
        index.chmod(0o600)
    else:
        assert index.is_symlink()
        saved.replace(index)
    assert index.read_bytes() == contents
    assert {path: path.read_bytes() for path in tmp_path.glob("*.tic")} == entries

    # Once the index is readable again, its entries are hits and new ones join.
    log = cpu_cache_run(tmp_path, ["triple", "square"])
    assert re.search(r"Create kernel 'triple[^']*' from cache", log), log
    assert re.search(r"Cache kernel 'square[^']*'", log), log
    log = cpu_cache_run(tmp_path, ["triple", "square"])
    assert "Cache kernel '" not in log
