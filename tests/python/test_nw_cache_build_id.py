# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Offline-cache metadata records the build that wrote it.

Every NW Engine build reports Taichi version 1.7.4, so the upstream version
check cannot tell two fork builds apart. The metadata file (``ticache.tcb``)
therefore carries a fork stamp and the build id (the source commit), and a
cache written by another build, or in the upstream layout without a build id,
is never loaded.

A kernel loaded from the cache leaves its ``.tic`` file untouched, while a
kernel compiled again has its file written anew when the program finishes.
The tests set the modification time of every ``.tic`` file to a fixed old
value and read it back after the next run, which tells a cache hit from a miss
for every cached kernel, whichever helper kernels Taichi compiled.
"""

import os
import pathlib
import struct
import time

import pytest

import taichi as ti
from taichi._lib import core as _ti_core
from tests import test_utils

OFFLINE_CACHE_ARCHS = [ti.cpu, ti.cuda, ti.amdgpu, ti.vulkan, ti.metal, ti.opengl, ti.dx11]
METADATA_FILE = "ticache.tcb"
# Fork stamp in the version field of the metadata (offline_cache.h).
FORK_METADATA_MARK = 0x4E57
FORK_METADATA_FORMAT = 2
OLD_MTIME_NS = 1_000_000_000 * 10**9


@ti.kernel
def probe(a: ti.i32) -> ti.i32:
    return a * 3 + 1


def _skip_unless_available(arch):
    if arch not in test_utils.expected_archs():
        pytest.skip("backend not available")


def _run(arch, cache, policy="lru"):
    ti.init(
        arch=arch,
        enable_fallback=False,
        offline_cache=True,
        offline_cache_file_path=cache,
        offline_cache_cleaning_policy=policy,
    )
    try:
        assert probe(4) == 13
    finally:
        ti.reset()


def _tic_files(cache):
    return sorted(pathlib.Path(cache).glob("*.tic"))


def _age_tic_files(cache):
    files = _tic_files(cache)
    assert files
    for path in files:
        os.utime(path, ns=(OLD_MTIME_NS, OLD_MTIME_NS))
    return [path.name for path in files]


def _untouched(cache):
    return [p.name for p in _tic_files(cache) if p.stat().st_mtime_ns == OLD_MTIME_NS]


def _metadata(cache):
    return (pathlib.Path(cache) / METADATA_FILE).read_bytes()


def _has_fork_stamp(metadata):
    # The file starts with its total length (size_t), then the version field.
    return struct.unpack_from("<3H", metadata, 8) == (FORK_METADATA_MARK, FORK_METADATA_FORMAT, 0)


def _upstream_layout_metadata(kernels):
    """Metadata as Taichi 1.7.4 writes it: version, size, kernels, no build id.

    ``kernels`` maps a kernel key to the size of its ``.tic`` file.
    """

    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    now = int(time.time())
    body = struct.pack("<3H", *ti.__version__)
    body += struct.pack("<Q", sum(kernels.values()))
    body += struct.pack("<Q", len(kernels))
    for key, size in kernels.items():
        body += string(key)  # map key
        body += string(key) + struct.pack("<Qqq", size, now, now)
    return struct.pack("<Q", 8 + len(body)) + body


def test_build_id_defaults_to_commit_hash():
    _ti_core.nw_set_offline_cache_build_id_override("")
    assert _ti_core.nw_offline_cache_build_id() == _ti_core.get_commit_hash()


@pytest.mark.parametrize("arch", OFFLINE_CACHE_ARCHS)
def test_same_build_id_hits_cache(tmp_path, arch):
    _skip_unless_available(arch)
    cache = str(tmp_path / "cache")
    try:
        _ti_core.nw_set_offline_cache_build_id_override("nw-test-build-a")
        _run(arch, cache)
        metadata = _metadata(cache)
        assert _has_fork_stamp(metadata)
        assert b"nw-test-build-a" in metadata
        files = _age_tic_files(cache)
        _run(arch, cache)
        # Every kernel was loaded from the cache: no file was written again.
        assert _untouched(cache) == files
    finally:
        _ti_core.nw_set_offline_cache_build_id_override("")
        ti.reset()


@pytest.mark.parametrize("arch", OFFLINE_CACHE_ARCHS)
@pytest.mark.parametrize("policy", ["lru", "never"])
def test_cache_from_another_build_is_not_used(tmp_path, arch, policy):
    _skip_unless_available(arch)
    cache = str(tmp_path / "cache")
    try:
        _ti_core.nw_set_offline_cache_build_id_override("nw-test-build-a")
        _run(arch, cache, policy)
        files = _age_tic_files(cache)
        _ti_core.nw_set_offline_cache_build_id_override("nw-test-build-b")
        _run(arch, cache, policy)
        # Every kernel was compiled again, and the metadata now belongs to the
        # second build only.
        assert _untouched(cache) == []
        assert [p.name for p in _tic_files(cache)] == files
        metadata = _metadata(cache)
        assert b"nw-test-build-b" in metadata
        assert b"nw-test-build-a" not in metadata
        # The second build hits its own cache.
        files = _age_tic_files(cache)
        _run(arch, cache, policy)
        assert _untouched(cache) == files
    finally:
        _ti_core.nw_set_offline_cache_build_id_override("")
        ti.reset()


@pytest.mark.parametrize("arch", OFFLINE_CACHE_ARCHS)
def test_metadata_without_build_id_is_not_used(tmp_path, arch):
    _skip_unless_available(arch)
    cache = str(tmp_path / "cache")
    try:
        _run(arch, cache)
        tic_files = _tic_files(cache)
        kernels = {p.name[: -len(".tic")]: p.stat().st_size for p in tic_files}
        # Replace the metadata by one in the upstream layout that lists the
        # same kernels; Taichi 1.7.4 and earlier fork builds accept it.
        (pathlib.Path(cache) / METADATA_FILE).write_bytes(_upstream_layout_metadata(kernels))
        files = _age_tic_files(cache)
        _run(arch, cache)
        assert _untouched(cache) == []
        assert [p.name for p in _tic_files(cache)] == files
        assert _has_fork_stamp(_metadata(cache))
    finally:
        ti.reset()
