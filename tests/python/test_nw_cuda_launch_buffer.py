# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The device buffer that holds the arguments and results of CUDA kernel launches."""

import ctypes as ct

import numpy as np
import pytest

import taichi as ti
from tests import test_utils

_RESERVED, _USED_CURRENT, _USED_HIGH = 5, 7, 8
_BLOCK, _PAGE = 32 << 20, 4096


class _Pool:
    """Counters of the default memory pool, in which the engine places fields."""

    def __init__(self):
        self.cuda = ct.CDLL("libcuda.so.1")
        device, self.pool = ct.c_int(), ct.c_void_p()
        self._call("cuDeviceGet", ct.byref(device), ct.c_int(0))
        self._call("cuDeviceGetDefaultMemPool", ct.byref(self.pool), device)

    def _call(self, name, *args):
        status = getattr(self.cuda, name)(*args)
        assert status == 0, f"{name} returned {status}"

    def read(self, attribute):
        value = ct.c_uint64()
        self._call("cuMemPoolGetAttribute", self.pool, ct.c_int(attribute), ct.byref(value))
        return value.value

    def reset_high(self):
        value = ct.c_uint64(0)
        self._call("cuMemPoolSetAttribute", self.pool, ct.c_int(_USED_HIGH), ct.byref(value))


@test_utils.test(arch=ti.cuda, default_fp=ti.f64)
def test_launches_take_nothing_from_the_pool_of_the_fields():
    x = ti.field(ti.f64, shape=1024)

    @ti.kernel
    def store(value: ti.f64) -> ti.f64:
        for i in x:
            x[i] = value + i
        return value

    store(1.0)
    ti.sync()
    try:
        pool = _Pool()
        used = pool.read(_USED_CURRENT)
    except (AssertionError, OSError) as error:
        pytest.skip(f"the memory pool cannot be read: {error}")
    if used == 0:
        pytest.skip("fields are not in the memory pool")
    pool.reset_high()
    for k in range(5):
        assert store(float(k)) == k
    ti.sync()
    assert pool.read(_USED_HIGH) == used


@test_utils.test(arch=ti.cuda, default_fp=ti.f64)
def test_reserved_memory_does_not_change_when_the_fields_fill_the_pool():
    try:
        pool = _Pool()
    except (AssertionError, OSError) as error:
        pytest.skip(f"the memory pool cannot be read: {error}")
    # Above the release threshold of 128 MiB, in whole blocks.
    x = ti.field(ti.f64, shape=5 * _BLOCK // 8)

    # No return value: reading it would synchronize before the pool is read.
    @ti.kernel
    def store(value: ti.f64):
        for i in range(8):
            x[i] = value

    store(0.0)
    ti.sync()
    if pool.read(_RESERVED) == 0:
        pytest.skip("fields are not in the memory pool")

    def free():
        return pool.read(_RESERVED) - pool.read(_USED_CURRENT)

    # Take every free page. Then the smallest allocation needs a new block.
    fillers = []
    while free() and len(fillers) < 4 * _BLOCK // _PAGE:
        fillers.append(ti.ndarray(ti.u8, shape=_PAGE))
    ti.sync()
    if free():
        pytest.skip(f"{free()} bytes of the memory pool stay free")
    reserved = pool.read(_RESERVED)
    assert reserved >= 5 * _BLOCK
    for k in range(20):
        store(float(k))
        assert pool.read(_RESERVED) == reserved
        ti.sync()
        assert pool.read(_RESERVED) == reserved
    assert x[7] == 19.0


@test_utils.test(arch=ti.cuda, default_fp=ti.f64)
def test_launches_after_a_reset_and_in_a_new_program():
    for k in range(3):
        ti.reset()
        ti.init(arch=ti.cuda, default_fp=ti.f64)
        y = ti.field(ti.f64, shape=16)

        @ti.kernel
        def double(value: ti.f64) -> ti.f64:
            for i in y:
                y[i] = 2 * value
            return value

        for value in (1.5, 2.5 + k):
            assert double(value) == value
        np.testing.assert_array_equal(y.to_numpy(), [5.0 + 2 * k] * 16)


@test_utils.test(arch=ti.cuda, default_fp=ti.f64)
def test_queued_launches_keep_their_own_arguments():
    n, launches = 1 << 20, 400
    busy = ti.field(ti.f64, shape=n)
    seen = ti.field(ti.f64, shape=launches)

    @ti.kernel
    def work(steps: ti.i32):
        for i in busy:
            for _ in range(steps):
                busy[i] = ti.sin(busy[i] + 1.0)

    @ti.kernel
    def put(slot: ti.i32, value: ti.f64):
        # The parallel task reads its arguments after the serial one.
        seen[slot] = value
        for i in range(slot, slot + 1):
            seen[i] += 1000.0 * value

    work(1)
    put(0, 0.0)
    ti.sync()
    # The launches below are queued while this one runs.
    work(2000)
    for k in range(launches):
        put(k, k + 0.5)
    np.testing.assert_array_equal(seen.to_numpy(), 1001.0 * (np.arange(launches) + 0.5))


@test_utils.test(arch=ti.cuda, default_fp=ti.f64)
def test_the_buffer_grows_while_launches_are_queued():
    n = 1 << 20
    busy = ti.field(ti.f64, shape=n)
    total = ti.field(ti.f64, shape=3)
    block = ti.types.matrix(16, 16, ti.f64)

    @ti.kernel
    def work(steps: ti.i32, value: ti.f64):
        for i in busy:
            for _ in range(steps):
                busy[i] = ti.sin(busy[i] + 1.0)
        for _ in range(1):
            total[0] = value

    @ti.kernel
    def two(a: block, b: block) -> ti.f64:
        for _ in range(1):
            total[1] = a.sum() + b.sum()
        return a[15, 15] + b[15, 15]

    @ti.kernel
    def six(a: block, b: block, c: block, d: block, e: block, f: block) -> block:
        for _ in range(1):
            total[2] = a.sum() + b.sum() + c.sum() + d.sum() + e.sum() + f.sum()
        return a + f

    ones = np.arange(256.0).reshape(16, 16)
    m = [block((ones + k).tolist()) for k in range(6)]
    work(2000, 7.0)
    assert two(m[0], m[1]) == 255.0 + 256.0
    work(2000, 8.0)
    result = six(*m)
    np.testing.assert_array_equal(result.to_numpy(), 2 * ones + 5)
    sums = [ones.sum() + 256 * k for k in range(6)]
    np.testing.assert_array_equal(total.to_numpy(), [8.0, sums[0] + sums[1], sum(sums)])


@test_utils.test(arch=ti.cuda, default_fp=ti.f64)
def test_queued_repeated_updates_take_their_own_numbers():
    busy = ti.field(ti.f64, shape=1 << 20)
    total, x, y = (ti.field(ti.f64, shape=64) for _ in range(3))
    x.fill(1.0)
    y.fill(2.0)
    total.fill(0.0)

    @ti.kernel
    def work(steps: ti.i32):
        for i in busy:
            for _ in range(steps):
                busy[i] = ti.sin(busy[i] + 1.0)

    def update(k):
        ti.nw.linalg.lincomb(total, (1.0, float(k), 0.5 * k), (total, x, y))
        ti.nw.linalg.axpy(float(k), x, total)

    # Compile and keep the launches; zero adds nothing.
    for _ in range(2):
        update(0)
    work(1)
    ti.sync()
    # The updates below are queued while this runs.
    work(2000)
    launches = 300
    for k in range(1, launches + 1):
        update(k)
    np.testing.assert_array_equal(total.to_numpy(), [3.0 * launches * (launches + 1) / 2] * 64)
