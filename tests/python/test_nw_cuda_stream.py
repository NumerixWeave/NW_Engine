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


def test_sparse_chain_returns_before_stream_completion(driver):
    from tests.python.test_nw_sparse_spgemm import _single

    if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
        pytest.skip("CUDA launches are synchronous")
    scratch = ti.field(ti.u32, shape=2**18)

    @ti.kernel
    def delay(r: ti.i32, reps: ti.i32):
        for i in scratch:
            scratch[i] = _delay(i, r, reps)

    reps = _calibrate(delay)
    block = ti.ndarray(ti.f32, shape=(1, 1, 1))
    src = ti.ndarray(ti.f32, shape=1)
    slot = ti.ndarray(ti.i32, shape=1)
    product = _single()
    status = product["status"]
    src[0] = 3
    slot[0] = 0

    def fill():
        ti.nw.sparse.csr_to_bsr_values_into(block, src, slot, status, local_shape=(1, 1))
        ti.nw.sparse.assemble_csr_values_into(
            block, src, slot, None, status, local_shape=(1, 1), add=True, chain=True
        )
        ti.nw.sparse.spgemm_values_into(**product, chain=True)

    fill()
    ti.sync()
    event = _P()
    stream = ti.nw.cuda_stream()
    record = _checked(driver, "cuEventRecord", _P, _P)
    _checked(driver, "cuEventCreate", ct.POINTER(_P), ct.c_uint)(ct.byref(event), 2)
    try:
        # A stream wait inside any launch completes the preceding event.
        for attempt in range(3):
            delay(attempt, reps)
            record(event, stream)
            fill()
            result = driver.cuEventQuery(event)
            ti.sync()
            assert result in (0, 600)
            if result == 600:  # CUDA_ERROR_NOT_READY
                break
        else:
            pytest.fail("no preceding CUDA event remained pending after the sparse calls")
        assert driver.cuEventQuery(event) == 0
        assert status[None] == 0 and block[0, 0, 0] == 6 and product["out"][0] == 6
    finally:
        _checked(driver, "cuEventDestroy_v2", _P)(event)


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


@pytest.mark.parametrize("name", ["float32", "float64", "int32", "int64"])
def test_torch_lane_order(cuda, name):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Torch CUDA unavailable")
    ti.nw.require_default_cuda_stream()
    n = 2**20
    scratch = ti.field(ti.u32, shape=n)

    @ti.kernel
    def delay(r: ti.i32, reps: ti.i32):
        for i in range(n):
            scratch[i] = _delay(i, r, reps)

    @ti.kernel
    def write(a: ti.types.ndarray(), r: ti.i32):
        for i in range(n):
            a[i] = r

    reps = _calibrate(delay)
    with torch.cuda.stream(torch.cuda.default_stream(0)):
        assert torch.cuda.current_stream().cuda_stream == ti.nw.cuda_stream()
        a = torch.empty(n, device="cuda:0", dtype=getattr(torch, name))
        out = a.new_empty(1)
        x = a.view(1, n)
        event = torch.cuda.Event()
        event.record()
        write(a, 0)
        ti.nw.linalg.reduce_lanes_into(out, x)
        ti.sync()
        for r in range(1, 4):
            delay(r, reps)
            event.record()
            write(a, r)
            ti.nw.linalg.reduce_lanes_into(out, x)
            pending = not event.query()
            observed = out[:1].clone()
            assert observed.item() == n * r
            if pending:
                break
        else:
            pytest.fail("Both launches returned only after the preceding event completed")

        owner = ti.ndarray(dtype=getattr(ti, {"float32": "f32", "float64": "f64",
                                            "int32": "i32", "int64": "i64"}[name]), shape=2)
        buf = ti.nw.device_buffer(owner)
        assert torch.as_tensor(buf, device="cuda:0").data_ptr() == buf.ptr


def test_default_stream_guard(monkeypatch):
    monkeypatch.setattr(ti.nw, "cuda_stream", lambda: 17)
    with pytest.raises(TaichiRuntimeError, match="legacy default"):
        ti.nw.require_default_cuda_stream()
