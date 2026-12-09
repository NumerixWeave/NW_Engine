# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""CUDA launch stream identity and ordering with external submissions."""

import ctypes as ct
import os
import subprocess
import sys
import time
from contextlib import ExitStack

import pytest

import taichi as ti
from taichi._lib import core
from taichi.lang.exception import TaichiRuntimeError
from tests import test_utils

pytestmark = pytest.mark.skipif(not hasattr(core, "nw_cuda_stream"), reason="wheel lacks the CUDA stream binding")

_P = ct.c_void_p
_I = ct.c_int
_ROUNDS = 200


def _checked(lib, name, *argtypes):
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = _I

    def call(*args):
        status = fn(*args)
        assert status == 0, f"{name} returned {status}"

    return call


def _fresh(script):
    env = os.environ.copy()
    env.pop("TI_ARCH", None)
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=120)


def test_cpu_backend(monkeypatch):
    monkeypatch.delenv("TI_ARCH", raising=False)
    ti.init(arch=ti.cpu)
    try:
        with pytest.raises(TaichiRuntimeError, match=core.arch_name(ti.cpu)):
            ti.nw.cuda_stream()
    finally:
        ti.reset()


def test_query_does_not_create_context():
    _fresh(
        """import taichi as ti
from taichi._lib import core
ti.init(arch=ti.cpu)
assert core.nw_cuda_emitted_target() == ""
assert core.nw_cuda_stream() is None
assert core.nw_cuda_emitted_target() == ""
"""
    )


@pytest.fixture
def cuda_backend(monkeypatch):
    if ti.cuda not in test_utils.expected_archs():
        pytest.skip("CUDA backend unavailable or excluded")
    monkeypatch.delenv("TI_ARCH", raising=False)


@pytest.fixture
def cuda(cuda_backend):
    options = dict(arch=ti.cuda, enable_fallback=False, kernel_profiler=False, debug=False)
    ti.init(**options)
    try:
        yield options
    finally:
        ti.reset()


@pytest.fixture
def driver(cuda):
    if sys.platform != "linux":
        pytest.skip("Linux CUDA driver required")
    return ct.CDLL("libcuda.so.1")


def test_fresh_cuda_stream(cuda_backend):
    _fresh(
        """import taichi as ti
ti.init(arch=ti.cuda, enable_fallback=False)
handle = ti.nw.cuda_stream()
assert type(handle) is int and handle == 0
"""
    )


def test_cuda_stream_value_and_stability(cuda, driver):
    original = ti.nw.cuda_stream()
    assert original == 0
    ti.reset()
    ti.init(**cuda)
    field = ti.field(ti.i32, shape=())

    @ti.kernel
    def launch():
        field[None] = 1

    launch()
    current, primary = _P(), _P()
    _checked(driver, "cuCtxGetCurrent", ct.POINTER(_P))(ct.byref(current))
    _checked(driver, "cuDevicePrimaryCtxRetain", ct.POINTER(_P), _I)(ct.byref(primary), 0)
    try:
        assert current.value is not None and current.value == primary.value
        assert ti.nw.cuda_stream() == original
    finally:
        _checked(driver, "cuDevicePrimaryCtxRelease_v2", _I)(0)


def _address(field, count):
    runtime = ti.lang.impl.get_runtime()
    runtime.materialize()
    (member,) = field._get_field_members()
    address, stride, elements = runtime.prog.nw_field_view(member.ptr)
    assert address and stride == 8 and elements == count
    return address


@ti.func
def _delay(i, r, reps):
    state = ti.cast(i + r, ti.u32)
    for _ in range(reps):
        state ^= state << 13
        state ^= state >> 17
        state ^= state << 5
    return state


def _calibrate(write):
    reps = 1
    write(0, reps)
    ti.sync()
    while True:
        start = time.perf_counter()
        write(0, reps)
        ti.sync()
        if time.perf_counter() - start >= 0.020:
            return reps
        reps *= 2


def _check_order(driver, bad, run):
    shared = ti.nw.cuda_stream()
    assert shared == 0
    run(shared)
    ti.sync()
    assert bad[None] == 0

    control = _P()
    _checked(driver, "cuStreamCreate", ct.POINTER(_P), ct.c_uint)(ct.byref(control), 1)  # CU_STREAM_NON_BLOCKING
    try:
        run(control.value)
        ti.sync()
        _checked(driver, "cuStreamSynchronize", _P)(control)
        assert bad[None] > 0, "nonblocking-stream control detected no ordering mismatch"
    finally:
        _checked(driver, "cuStreamDestroy_v2", _P)(control)


def test_stream_order_driver_copy(driver):
    n = 2**22
    a, b, scratch = (ti.field(ti.f64, shape=n) for _ in range(3))
    bad = ti.field(ti.i32, shape=())

    @ti.kernel
    def write(r: ti.i32, reps: ti.i32):
        for i in range(n):
            scratch[i] = _delay(i, r, reps)
            a[i] = r * n + i

    @ti.kernel
    def check(r: ti.i32):
        for i in range(n):
            if b[i] != r * n + i:
                bad[None] += 1

    src, dst = _address(a, n), _address(b, n)
    reps = _calibrate(write)
    copy = _checked(driver, "cuMemcpyDtoDAsync_v2", ct.c_uint64, ct.c_uint64, ct.c_size_t, _P)

    def run(stream):
        for r in range(1, _ROUNDS + 1):
            write(r, reps)
            copy(dst, src, n * 8, stream)
            check(r)

    _check_order(driver, bad, run)


def _cufft():
    override = os.environ.get("TI_NW_TEST_CUFFT_LIB")
    for name in ([override] if override else ["libcufft.so.12", "libcufft.so.11", "libcufft.so"]):
        try:
            return ct.CDLL(name)
        except OSError:
            continue
    pytest.skip("cuFFT library not found")


def test_stream_order_cufft(driver):
    fft = _cufft()
    n = 2**20
    bins = n // 2 + 1
    x = ti.field(ti.f64, shape=n)
    spectrum = ti.field(ti.f64, shape=(bins, 2))
    scratch = ti.field(ti.f64, shape=n)
    bad = ti.field(ti.i32, shape=())

    @ti.func
    def sample(i, r):
        return ti.cast((7 * i + 13 * r) % 1024, ti.f64) / 1024

    @ti.kernel
    def write(r: ti.i32, reps: ti.i32):
        for i in range(n):
            scratch[i] = _delay(i, r, reps)
            x[i] = sample(i, r)

    @ti.kernel
    def scale(r: ti.i32):
        for i, j in spectrum:
            spectrum[i, j] *= 1 + r

    @ti.kernel
    def check(r: ti.i32):
        for i in range(n):
            factor = n * (1 + r)
            if not (ti.abs(x[i] - factor * sample(i, r)) <= 1e-9 * factor):
                bad[None] += 1

    real, packed = _address(x, n), _address(spectrum, bins * 2)
    reps = _calibrate(write)
    ip = ct.POINTER(_I)
    plan_many = _checked(fft, "cufftPlanMany", ip, _I, ip, ip, _I, _I, ip, _I, _I, _I, _I)
    set_stream = _checked(fft, "cufftSetStream", _I, _P)
    destroy = _checked(fft, "cufftDestroy", _I)
    d2z = _checked(fft, "cufftExecD2Z", _I, _P, _P)
    z2d = _checked(fft, "cufftExecZ2D", _I, _P, _P)
    forward, inverse = _I(), _I()
    with ExitStack() as plans:
        for plan, kind in ((forward, 0x6A), (inverse, 0x6C)):  # CUFFT_D2Z, CUFFT_Z2D
            plan_many(ct.byref(plan), 1, ct.byref(_I(n)), None, 1, 0, None, 1, 0, kind, 1)
            plans.callback(destroy, plan)

        def run(stream):
            set_stream(forward, stream)
            set_stream(inverse, stream)
            for r in range(1, _ROUNDS + 1):
                write(r, reps)
                d2z(forward, real, packed)
                scale(r)
                z2d(inverse, packed, real)
                check(r)

        _check_order(driver, bad, run)
