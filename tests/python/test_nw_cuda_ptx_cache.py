# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Cross-process CUDA PTX reuse, opt-out, upgrades and IR recovery."""

import hashlib
import json
import os
import re
import struct

import pytest

from taichi._lib import core
from tests.python import test_nw_cuda_jit_stats as probe

MAGIC = b"NWPTX\0"


def run(tmp_path, arch="cuda"):
    probe._arch_param(arch)
    lines = probe._run(tmp_path, arch, tmp_path / "cache", "1")
    assert len(lines) == 1
    return probe._parse(lines[0])


def entries(tmp_path):
    files = sorted((tmp_path / "cache").rglob("*.tic"))
    assert files
    return files


def assert_warm(tmp_path):
    before = {p: p.stat().st_mtime_ns for p in entries(tmp_path)}
    stats = run(tmp_path)
    assert stats["ptx_cache_hits"] == stats["kernel_modules"] > 0
    assert stats["ptx_cache_rejected"] == stats["cache_files_written"] == 0
    assert {p: p.stat().st_mtime_ns for p in entries(tmp_path)} == before


@pytest.mark.parametrize("seed_ir", [False, True])
def test_warm_cache(tmp_path, monkeypatch, seed_ir):
    if seed_ir:
        monkeypatch.setenv("TI_NW_CUDA_PTX_CACHE", "0")
        cold = run(tmp_path)
        assert cold["ptx_cache_saved"] == cold["ptx_cache_hits"] == 0
        assert cold["ptx_cache_bypassed"] == cold["kernel_modules"] > 0
        assert all(MAGIC not in p.read_bytes() for p in entries(tmp_path))

    monkeypatch.delenv("TI_NW_CUDA_PTX_CACHE", raising=False)
    saved = run(tmp_path)
    assert saved["ptx_cache_saved"] == saved["kernel_modules"] > 0
    if seed_ir:
        assert saved["cache_disk_hits"] == saved["kernel_modules"]
    for path in entries(tmp_path):
        os.utime(path, ns=(10**18, 10**18))
    assert_warm(tmp_path)

    monkeypatch.setenv("TI_NW_CUDA_PTX_CACHE", "0")
    disabled = run(tmp_path)
    assert disabled["ptx_cache_bypassed"] == disabled["kernel_modules"] > 0
    assert disabled["ptx_cache_hits"] == disabled["cache_files_written"] == 0
    assert all(p.stat().st_mtime_ns == 10**18 for p in entries(tmp_path))


def test_two_pending_upgrades(tmp_path, monkeypatch):
    monkeypatch.setenv("TI_NW_CUDA_PTX_CACHE", "0")
    assert run(tmp_path)["ptx_cache_saved"] == 0
    monkeypatch.delenv("TI_NW_CUDA_PTX_CACHE")

    # Both programs load the IR-only file. The inner program finalizes first.
    before_reset = """
if len(sys.argv) == 3:
    import subprocess
    subprocess.run([sys.executable, *sys.argv, "inner"], check=True, timeout=240)
ti.reset()
"""
    with monkeypatch.context() as patch:
        patch.setattr(probe, "_SCRIPT", probe._SCRIPT.replace("ti.reset()", before_reset))
        lines = probe._run(tmp_path, "cuda", tmp_path / "cache", "1")
    inner, outer = map(probe._parse, lines)
    for stats in (inner, outer):
        assert stats["cache_disk_hits"] == stats["kernel_modules"] > 0
        assert stats["ptx_cache_hits"] == 0
    assert inner["ptx_cache_saved"] == inner["kernel_modules"]
    assert outer["ptx_cache_saved"] == outer["cache_files_written"] == 0
    assert_warm(tmp_path)


@pytest.mark.parametrize("damage", ["image", "symbol", "stamp", "version"])
def test_repair(tmp_path, monkeypatch, damage):
    monkeypatch.delenv("TI_NW_CUDA_PTX_CACHE", raising=False)
    assert run(tmp_path)["ptx_cache_saved"] > 0
    path = entries(tmp_path)[0]
    data = bytearray(path.read_bytes())
    arch, metadata_size, source_size = struct.unpack_from("=IQQ", data, 4)
    start = 24 + metadata_size
    assert data[start : start + 6] == MAGIC
    ir, stamp, ptx = struct.unpack_from("<QQQ", data, start + 8)
    assert source_size == 32 + ir + stamp + ptx
    identity = path.stem + core.nw_offline_cache_build_id()
    prefix = f"{len(identity)}:{identity}:{arch}:{metadata_size}:".encode()
    assert hashlib.sha256(prefix + data[24:-64]).hexdigest().encode() == data[-64:]
    image = start + 32 + ir + stamp
    if damage == "image":
        data[image : image + ptx] = b"?" * ptx
    elif damage == "symbol":
        tasks = json.loads(data[24:start])["compiled_data"]["tasks"]
        name = tasks[-1]["name"].encode()
        entry = re.search(rb"\.entry\s+(" + re.escape(name) + rb")\s*\(", data[image:-64])
        assert entry
        pos = image + entry.start(1)
        data[pos] = ord("x") if data[pos] != ord("x") else ord("y")
    elif damage == "stamp":
        data[image - 1] ^= 1
    else:
        data[start + 6] = 2
    data[-64:] = hashlib.sha256(prefix + data[24:-64]).hexdigest().encode()
    path.write_bytes(data)

    repaired = run(tmp_path)
    assert repaired["ptx_cache_rejected"] == repaired["ptx_cache_saved"] == 1
    extra_loads = int(damage in ("image", "symbol"))
    assert repaired["driver_loads"] == repaired["runtime_modules"] + repaired["kernel_modules"] + extra_loads
    assert repaired["cache_disk_failures"] == int(damage == "version")
    assert_warm(tmp_path)


def test_cpu_ir_only(tmp_path):
    for _ in range(2):
        stats = run(tmp_path, "cpu")
        assert all(value == 0 for key, value in stats.items() if key.startswith("ptx_cache_"))
    assert stats["cache_disk_hits"] > 0
    assert all(MAGIC not in p.read_bytes() for p in entries(tmp_path))


@pytest.mark.parametrize("option", ["print_kernel_llvm_ir", "print_kernel_llvm_ir_optimized",
                                     "quant_opt_atomic_demotion", "quant_opt_store_fusion"])
def test_bypass_option(tmp_path, monkeypatch, option):
    enabled = option.startswith("print")
    monkeypatch.delenv("TI_NW_CUDA_PTX_CACHE", raising=False)
    script = probe._SCRIPT.replace("offline_cache=True", f"{option}={enabled}, offline_cache=True")
    monkeypatch.setattr(probe, "_SCRIPT", script)
    for _ in range(2):
        stats = run(tmp_path)
        assert stats["ptx_cache_bypassed"] == stats["kernel_modules"] > 0
        assert stats["ptx_cache_saved"] == stats["ptx_cache_hits"] == 0


@pytest.mark.parametrize("kind", ["quant", "external", "real"])
def test_bypass_dependency(tmp_path, monkeypatch, kind):
    if kind == "quant":
        setup = """
field = ti.field(dtype=ti.types.quant.int(16, True))
bits = ti.BitpackedFields(max_num_bits=32)
bits.place(field)
ti.root.place(bits)
"""
        body = "field[None] = a * 3 + 1\n    return field[None]"
    elif kind == "real":
        setup = """@ti.real_func
def triple(x: ti.i32) -> ti.i32:
    return 3 * x + 1
"""
        body = "return triple(a)"
    else:
        from taichi.lang.util import has_clangpp

        if not has_clangpp():
            pytest.skip("external bitcode requires Clang")
        setup = """builder = ti.lang.source_builder.SourceBuilder.from_source(
    'extern "C" void triple(int *a, int *b) { *b = *a * 3 + 1; }')
"""
        body = "x = a\n    b = 0\n    builder.triple(x, b)\n    return b"
    monkeypatch.delenv("TI_NW_CUDA_PTX_CACHE", raising=False)
    decorator = "@ti.kernel"
    script = probe._SCRIPT.replace(decorator, setup + "\n" + decorator).replace("return a * 3 + 1", body)
    monkeypatch.setattr(probe, "_SCRIPT", script)
    stats = run(tmp_path)
    assert stats["ptx_cache_bypassed"] == stats["kernel_modules"] > 0
    assert stats["ptx_cache_saved"] == stats["ptx_cache_hits"] == 0


@pytest.mark.parametrize("fast_math,block", [(False, 64), (True, 128)])
def test_float_bytes(tmp_path, monkeypatch, fast_math, block):
    monkeypatch.delenv("TI_NW_CUDA_PTX_CACHE", raising=False)
    init = probe._SCRIPT.split("@ti.kernel")[0].replace(
        "offline_cache=True", f"fast_math={fast_math}, max_block_dim={block}, offline_cache=True"
    )
    monkeypatch.setattr(probe, "_SCRIPT", init + """
import numpy as np
values = np.arange(256, dtype=np.float32)

@ti.kernel
def transform(x: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for i in x:
        x[i] = ti.sqrt(x[i] + 1.0)
    for i in x:
        x[i] += 0.5

transform(values)
assert np.isfinite(values).all() and values[0] == 1.5
np.save("output.npy", values)
ti.reset()
""")
    assert run(tmp_path)["ptx_cache_saved"] > 0
    cold = (tmp_path / "output.npy").read_bytes()
    assert_warm(tmp_path)
    assert (tmp_path / "output.npy").read_bytes() == cold
