# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Offline cache publication across processes."""

import multiprocessing
import os
import re

import pytest

import taichi as ti
from tests import test_utils

OLD_MTIME_NS = 1_000_000_000 * 10**9


@ti.kernel
def triple(a: ti.i32) -> ti.i32:
    return 3 * a


@ti.kernel
def square(a: ti.i32) -> ti.i32:
    return a * a


@ti.kernel
def add_offset(a: ti.i32, offset: ti.template()) -> ti.i32:
    return a + offset


def _init_cache(arch, cache):
    ti.init(
        arch=getattr(ti, arch),
        enable_fallback=False,
        offline_cache=True,
        offline_cache_file_path=str(cache),
        device_memory_GB=0.2,
        cpu_max_num_threads=2,
    )


def _run(arch, cache, kernels, barrier=None):
    _init_cache(arch, cache)
    if barrier:
        barrier.wait(timeout=120)
    if "triple" in kernels:
        assert triple(4) == 12
    if "square" in kernels:
        assert square(4) == 16
    if barrier:
        # Both writers finish compiling before either can dump its cache.
        barrier.wait(timeout=120)
    ti.reset()


def _run_processes(processes):
    started = []
    try:
        for proc in processes:
            proc.start()
            started.append(proc)
        for proc in started:
            proc.join(timeout=180)
            assert proc.exitcode == 0
    finally:
        for proc in started:
            if proc.is_alive():
                proc.kill()
            proc.join()


@pytest.fixture
def cache_env(monkeypatch):
    for name in ("TI_ARCH", "TI_OFFLINE_CACHE", "TI_OFFLINE_CACHE_FILE_PATH", "TI_OFFLINE_CACHE_LOCK_TIMEOUT_MS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TI_LOG_LEVEL", "debug")
    monkeypatch.setenv("TI_OFFLINE_CACHE_CLEANING_POLICY", "lru")


@pytest.mark.parametrize(
    "arch,stale",
    [
        pytest.param("cpu", False, id="cpu"),
        pytest.param("cpu", True, id="cpu-stale"),
        pytest.param("cuda", False, marks=pytest.mark.run_in_serial, id="cuda"),
    ],
)
def test_shared_cache(tmp_path, arch, stale, cache_env, capfd):
    if getattr(ti, arch) not in test_utils.expected_archs():
        pytest.skip("backend not available")
    if stale:
        (tmp_path / "ticache.lock").touch()

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    writers = [ctx.Process(target=_run, args=(arch, tmp_path, [name], barrier)) for name in ("triple", "square")]
    _run_processes(writers)
    files = sorted(tmp_path.glob("*.tic"))
    assert len(files) >= 2
    for path in files:
        os.utime(path, ns=(OLD_MTIME_NS, OLD_MTIME_NS))

    _cache_log(capfd)
    _run_processes([ctx.Process(target=_run, args=(arch, tmp_path, ["triple", "square"]))])
    log = _cache_log(capfd)
    for name in ("triple", "square"):
        assert re.search(rf"Create kernel '{name}[^']*' from cache", log), log
    assert sorted(tmp_path.glob("*.tic")) == files
    assert all(path.stat().st_mtime_ns == OLD_MTIME_NS for path in files)


def _dump_rounds(arch, cache, barrier, rounds):
    for offset in range(1, rounds + 1):
        _init_cache(arch, cache)
        assert add_offset(4, offset) == 4 + offset
        barrier.wait(timeout=120)
        ti.reset()
        barrier.wait(timeout=120)


def _read_round(arch, cache, barrier, previous):
    # Race the reader's metadata load against publication of the next index.
    barrier.wait(timeout=120)
    _init_cache(arch, cache)
    assert triple(4) == 12
    assert square(4) == 16
    if previous:
        assert add_offset(4, previous) == 4 + previous
    ti.reset()
    barrier.wait(timeout=120)


def _cache_log(capfd):
    out, err = capfd.readouterr()
    log = out + err
    assert not re.search(r"Load cache file .* failed|Check CompiledKernelData loaded from .* failed|corrupt", log, re.I)
    return log


@pytest.mark.parametrize(
    "arch",
    ["cpu", pytest.param("cuda", marks=pytest.mark.run_in_serial)],
)
def test_read_during_dump(tmp_path, arch, cache_env, capfd, monkeypatch):
    monkeypatch.setenv("TI_OFFLINE_CACHE_CLEANING_POLICY", "never")
    if getattr(ti, arch) not in test_utils.expected_archs():
        pytest.skip("backend not available")
    ctx = multiprocessing.get_context("spawn")
    _run_processes([ctx.Process(target=_run, args=(arch, tmp_path, ["triple", "square"]))])
    _cache_log(capfd)
    initial_entries = set(tmp_path.glob("*.tic"))
    rounds = 3
    barrier = ctx.Barrier(2)
    writer = ctx.Process(target=_dump_rounds, args=(arch, tmp_path, barrier, rounds))
    writer.start()
    try:
        for previous in range(rounds):
            _run_processes([ctx.Process(target=_read_round, args=(arch, tmp_path, barrier, previous))])
            log = _cache_log(capfd)
            for name in (["triple", "square", "add_offset"] if previous else ["triple", "square"]):
                assert re.search(rf"Create kernel '{name}[^']*' from cache", log), log
        writer.join(timeout=120)
        assert writer.exitcode == 0
    finally:
        if writer.is_alive():
            writer.kill()
        writer.join()
    assert len(set(tmp_path.glob("*.tic")) - initial_entries) == rounds


def test_memory_only_dump(tmp_path, cache_env):
    if ti.cpu not in test_utils.expected_archs():
        pytest.skip("CPU backend not selected")
    cache = tmp_path / "cache"
    ti.init(arch=ti.cpu, offline_cache=False, offline_cache_file_path=str(cache))
    try:
        assert square(4) == 16
    finally:
        ti.reset()
    assert not cache.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX metadata readers do not take the writer lock")
def test_disk_hit_while_writer_holds_lock(tmp_path, cache_env, capfd, monkeypatch):
    import fcntl

    if ti.cpu not in test_utils.expected_archs():
        pytest.skip("CPU backend not selected")
    monkeypatch.setenv("TI_OFFLINE_CACHE_CLEANING_POLICY", "never")
    monkeypatch.setenv("TI_OFFLINE_CACHE_LOCK_TIMEOUT_MS", "0")
    ctx = multiprocessing.get_context("spawn")
    _run_processes([ctx.Process(target=_run, args=("cpu", tmp_path, ["square"]))])
    _cache_log(capfd)
    # An exclusive flock on NFS needs a descriptor open for writing.
    with (tmp_path / "ticache.lock").open("r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _run_processes([ctx.Process(target=_run, args=("cpu", tmp_path, ["square"]))])
    assert re.search(r"Create kernel 'square[^']*' from cache", _cache_log(capfd))


def test_leftover_temps(tmp_path, cache_env, capfd):
    if ti.cpu not in test_utils.expected_archs():
        pytest.skip("CPU backend not selected")
    ctx = multiprocessing.get_context("spawn")
    _run_processes([ctx.Process(target=_run, args=("cpu", tmp_path, ["square"]))])
    _cache_log(capfd)
    stale = tmp_path / "ticache.lock.123.0.tmp"
    stale.write_bytes((tmp_path / "ticache.tcb").read_bytes())
    os.utime(stale, ns=(OLD_MTIME_NS, OLD_MTIME_NS))
    fresh = tmp_path / "ticache.lock.123.1.tmp"
    fresh.write_bytes(b"\x00")
    _run_processes([ctx.Process(target=_run, args=("cpu", tmp_path, ["square"]))])
    assert re.search(r"Create kernel 'square[^']*' from cache", _cache_log(capfd))
    assert not stale.exists()
    assert fresh.read_bytes() == b"\x00"
