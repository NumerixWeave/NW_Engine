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
