# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw.cuda_device: identity of the GPU the engine runs on, checked against libcuda."""

import ctypes as ct
import re
import sys

import pytest

import taichi as ti
from taichi._lib import core
from taichi.lang.exception import TaichiRuntimeError
from tests import test_utils

_I = ct.c_int
_UUID = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _libcuda():
    names = {"linux": ["libcuda.so.1", "libcuda.so"], "win32": ["nvcuda.dll"]}.get(sys.platform, [])
    for name in names:
        try:
            return ct.CDLL(name)
        except OSError:
            continue
    pytest.skip("libcuda cannot be loaded")


def _checked(lib, name, *argtypes):
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = _I

    def call(*args):
        status = fn(*args)
        assert status == 0, f"{name} returned {status}"

    return call


def _device0(driver):
    device = _I()
    _checked(driver, "cuDeviceGet", ct.POINTER(_I), _I)(ct.byref(device), 0)
    return device


def _format_uuid(raw):
    # nvidia-smi -L form: GPU- then the 16 bytes as 8-4-4-4-12 lowercase hex.
    h = raw.hex()
    return f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


# Off CUDA.


@test_utils.test(arch=ti.cpu)
def test_cpu_backend_raises():
    # Same refusal as cuda_stream(): the error names the current backend.
    with pytest.raises(TaichiRuntimeError, match=core.arch_name(ti.cpu)):
        ti.nw.cuda_device()


def test_no_backend_raises():
    ti.reset()
    with pytest.raises(TaichiRuntimeError):
        ti.nw.cuda_device()


# On CUDA.


@test_utils.test(arch=ti.cuda)
def test_ordinal_is_zero():
    assert ti.nw.cuda_device().ordinal == 0


@test_utils.test(arch=ti.cuda)
def test_uuid_matches_libcuda():
    uuid = ti.nw.cuda_device().uuid
    assert isinstance(uuid, str) and _UUID.fullmatch(uuid), uuid
    driver = _libcuda()
    raw = (ct.c_ubyte * 16)()
    name = "cuDeviceGetUuid_v2" if hasattr(driver, "cuDeviceGetUuid_v2") else "cuDeviceGetUuid"
    _checked(driver, name, ct.c_ubyte * 16, _I)(raw, _device0(driver))
    assert uuid == _format_uuid(bytes(raw))


@test_utils.test(arch=ti.cuda)
def test_pci_bus_id_matches_libcuda():
    # The contract is the driver's string up to hex digit case; no format is pinned beyond that.
    bus_id = ti.nw.cuda_device().pci_bus_id
    assert isinstance(bus_id, str) and bus_id, bus_id
    driver = _libcuda()
    text = ct.create_string_buffer(64)
    _checked(driver, "cuDeviceGetPCIBusId", ct.c_char_p, _I, _I)(text, 64, _device0(driver))
    assert bus_id.lower() == text.value.decode().lower()


@test_utils.test(arch=ti.cuda)
def test_name_matches_libcuda():
    name = ti.nw.cuda_device().name
    driver = _libcuda()
    text = ct.create_string_buffer(256)
    _checked(driver, "cuDeviceGetName", ct.c_char_p, _I, _I)(text, 256, _device0(driver))
    assert isinstance(name, str) and name and name == text.value.decode()


@test_utils.test(arch=ti.cuda)
def test_compute_capability_is_a_pair_of_ints():
    capability = ti.nw.cuda_device().compute_capability
    assert isinstance(capability, tuple) and len(capability) == 2
    assert all(type(part) is int for part in capability)
    driver = _libcuda()
    attribute = _checked(driver, "cuDeviceGetAttribute", ct.POINTER(_I), _I, _I)
    major, minor = _I(), _I()
    attribute(ct.byref(major), 75, _device0(driver))  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
    attribute(ct.byref(minor), 76, _device0(driver))  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
    assert capability == (major.value, minor.value)


@test_utils.test(arch=ti.cuda)
def test_driver_version_matches_libcuda():
    version = ti.nw.cuda_device().driver_version
    driver = _libcuda()
    expected = _I()
    _checked(driver, "cuDriverGetVersion", ct.POINTER(_I))(ct.byref(expected))
    assert type(version) is int and version == expected.value


@test_utils.test(arch=ti.cuda)
def test_description_is_frozen_and_stable():
    first = ti.nw.cuda_device()
    with pytest.raises(AttributeError):
        first.ordinal = 1
    second = ti.nw.cuda_device()
    for field in ("ordinal", "uuid", "pci_bus_id", "name", "compute_capability", "driver_version"):
        assert getattr(first, field) == getattr(second, field)


# Capability entry.


def test_supports_cuda_device():
    assert ti.nw.supports("runtime.cuda_device", arch=ti.cuda)
    assert ti.nw.supports("runtime.cuda_device", arch="cuda")
    # ti.cpu is the host arch; the entry is CUDA only, under either host arch name.
    assert not ti.nw.supports("runtime.cuda_device", arch=ti.cpu)
    assert not ti.nw.supports("runtime.cuda_device", arch="x64")
    assert not ti.nw.supports("runtime.cuda_device", arch="arm64")
    assert not ti.nw.supports("runtime.cuda_device", arch="cpu")
    assert "runtime.cuda_device" in ti.nw.capabilities()["operations"]
