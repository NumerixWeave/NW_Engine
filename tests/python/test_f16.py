# Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.
import math

import numpy as np
import pytest
from taichi.lang.util import has_paddle, has_pytorch

import taichi as ti
from tests import test_utils

archs_support_f16 = [ti.cpu, ti.cuda, ti.vulkan]


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16)
def test_snode_read_write():
    dtype = ti.f16
    x = ti.field(dtype, shape=())
    x[None] = 0.3
    print(x[None])
    assert x[None] == test_utils.approx(0.3, rel=1e-3)


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16)
def test_float16():
    dtype = ti.float16
    x = ti.field(dtype, shape=())
    x[None] = 0.3
    print(x[None])
    assert x[None] == test_utils.approx(0.3, rel=1e-3)


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16)
def test_to_numpy():
    n = 16
    x = ti.field(ti.f16, shape=n)

    @ti.kernel
    def init():
        for i in x:
            x[i] = i * 2

    init()
    y = x.to_numpy()
    for i in range(n):
        assert y[i] == 2 * i


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16)
def test_from_numpy():
    n = 16
    y = ti.field(dtype=ti.f16, shape=n)
    x = np.arange(n, dtype=np.half)
    y.from_numpy(x)

    @ti.kernel
    def init():
        for i in y:
            y[i] = 3 * i

    init()
    z = y.to_numpy()
    for i in range(n):
        assert z[i] == i * 3


@pytest.mark.sm70
@pytest.mark.skipif(not has_pytorch(), reason="Pytorch not installed.")
@test_utils.test(arch=archs_support_f16)
def test_to_torch():
    n = 16
    x = ti.field(ti.f16, shape=n)

    @ti.kernel
    def init():
        for i in x:
            x[i] = i * 2

    init()
    y = x.to_torch()
    print(y)
    for i in range(n):
        assert y[i] == 2 * i


@pytest.mark.sm70
@pytest.mark.skipif(not has_pytorch(), reason="Pytorch not installed.")
@test_utils.test(arch=archs_support_f16)
def test_from_torch():
    import torch

    n = 16
    y = ti.field(dtype=ti.f16, shape=n)
    # torch doesn't have rand implementation for float16 so we need to create float first and then convert
    x = torch.arange(0, n).to(torch.float16)
    y.from_torch(x)

    @ti.kernel
    def init():
        for i in y:
            y[i] = 3 * i

    init()
    z = y.to_torch()
    for i in range(n):
        assert z[i] == i * 3


@pytest.mark.sm70
@pytest.mark.skipif(not has_paddle(), reason="Paddle not installed.")
@test_utils.test(arch=archs_support_f16, exclude=[ti.vulkan, ti.dx11])
def test_to_paddle():
    import paddle

    n = 16
    x = ti.field(ti.f16, shape=n)

    @ti.kernel
    def init():
        for i in x:
            x[i] = i * 2

    init()
    y = x.to_paddle()
    # paddle's operator slice doesn't have kernel for f16, so cast to f32
    y = y.cast(paddle.float32)
    print(y)
    for i in range(n):
        assert y[i] == 2 * i


@pytest.mark.sm70
@pytest.mark.skipif(not has_paddle(), reason="Paddle not installed.")
@test_utils.test(arch=archs_support_f16, exclude=[ti.vulkan, ti.dx11])
def test_from_paddle():
    import paddle

    n = 16
    y = ti.field(dtype=ti.f16, shape=n)
    # paddle doesn't have arrange implementation for float16 so we need to create other type first and then convert
    x = paddle.arange(0, n).cast(paddle.float16)
    y.from_paddle(x)

    @ti.kernel
    def init():
        for i in y:
            y[i] = 3 * i

    init()
    z = y.to_paddle()
    # paddle's operator slice doesn't have kernel for f16, so cast to f32
    z = z.cast(paddle.float32)
    for i in range(n):
        assert z[i] == i * 3


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16)
def test_binary_op():
    dtype = ti.f16
    x = ti.field(dtype, shape=())
    y = ti.field(dtype, shape=())
    z = ti.field(dtype, shape=())

    @ti.kernel
    def add():
        x[None] = y[None] + z[None]
        x[None] = x[None] * z[None]

    y[None] = 0.2
    z[None] = 0.72
    add()
    u = x.to_numpy()
    assert u[None] == test_utils.approx(0.6624, rel=1e-3)


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16)
def test_rand_promote():
    dtype = ti.f16
    x = ti.field(dtype, shape=(4, 4))

    @ti.kernel
    def init():
        for i, j in x:
            x[i, j] = ti.random(dtype=dtype)
            print(x[i, j])

    init()


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16)
def test_unary_op():
    dtype = ti.f16
    x = ti.field(dtype, shape=())
    y = ti.field(dtype, shape=())

    @ti.kernel
    def foo():
        x[None] = -y[None]
        x[None] = ti.floor(x[None])
        y[None] = ti.ceil(y[None])

    y[None] = -1.4
    foo()
    assert x[None] == test_utils.approx(1, rel=1e-3)
    assert y[None] == test_utils.approx(-1, rel=1e-3)


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16)
def test_extra_unary_promote():
    dtype = ti.f16
    x = ti.field(dtype, shape=())
    y = ti.field(dtype, shape=())

    @ti.kernel
    def foo():
        x[None] = abs(y[None])

    y[None] = -0.3
    foo()
    assert x[None] == test_utils.approx(0.3, rel=1e-3)


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16, exclude=ti.vulkan)
def test_binary_extra_promote():
    x = ti.field(dtype=ti.f16, shape=())
    y = ti.field(dtype=ti.f16, shape=())
    z = ti.field(dtype=ti.f16, shape=())

    @ti.kernel
    def foo():
        y[None] = x[None] ** 2
        z[None] = ti.atan2(y[None], 0.3)

    x[None] = 0.1
    foo()
    assert z[None] == test_utils.approx(math.atan2(0.1**2, 0.3), rel=1e-3)


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16)
def test_arg_f16():
    dtype = ti.f16
    x = ti.field(dtype, shape=())
    y = ti.field(dtype, shape=())

    @ti.kernel
    def foo(a: ti.f16, b: ti.f32, c: ti.f16):
        x[None] = y[None] + a + b + c

    y[None] = -0.3
    foo(0.3, 0.4, 0.5)
    assert x[None] == test_utils.approx(0.9, rel=1e-3)


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16)
def test_fractal_f16():
    n = 320
    pixels = ti.field(dtype=ti.f16, shape=(n * 2, n))

    @ti.func
    def complex_sqr(z):
        return ti.Vector([z[0] ** 2 - z[1] ** 2, z[1] * z[0] * 2], dt=ti.f16)

    @ti.kernel
    def paint(t: float):
        for i, j in pixels:  # Parallelized over all pixels
            c = ti.Vector([-0.8, ti.cos(t) * 0.2], dt=ti.f16)
            z = ti.Vector([i / n - 1, j / n - 0.5], dt=ti.f16) * 2
            iterations = 0
            while z.norm() < 20 and iterations < 50:
                z = complex_sqr(z) + c
                iterations += 1
            pixels[i, j] = 1 - iterations * 0.02

    paint(0.03)


# TODO(): Vulkan support
@pytest.mark.sm70
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_atomic_add_f16():
    f = ti.field(dtype=ti.f16, shape=(2))

    @ti.kernel
    def foo():
        # Parallel sum
        for i in range(1000):
            f[0] += 1.12

        # Serial sum
        for _ in range(1):
            for i in range(1000):
                f[1] = f[1] + 1.12

    foo()
    assert f[0] == test_utils.approx(f[1], rel=1e-3)


# TODO(): Vulkan support
@pytest.mark.sm70
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_atomic_max_f16():
    f = ti.field(dtype=ti.f16, shape=(2))

    @ti.kernel
    def foo():
        # Parallel max
        for i in range(1000):
            ti.atomic_max(f[0], 1.12 * i)

        # Serial max
        for _ in range(1):
            for i in range(1000):
                f[1] = ti.max(1.12 * i, f[1])

    foo()
    assert f[0] == test_utils.approx(f[1], rel=1e-3)


# TODO(): Vulkan support
@pytest.mark.sm70
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_atomic_min_f16():
    f = ti.field(dtype=ti.f16, shape=(2))

    @ti.kernel
    def foo():
        # Parallel min
        for i in range(1000):
            ti.atomic_min(f[0], -3.13 * i)

        # Serial min
        for _ in range(1):
            for i in range(1000):
                f[1] = ti.min(-3.13 * i, f[1])

    foo()
    assert f[0] == test_utils.approx(f[1], rel=1e-3)


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16)
def test_cast_f32_to_f16():
    @ti.kernel
    def func() -> ti.f16:
        a = ti.cast(23.0, ti.f32)
        b = ti.cast(4.0, ti.f32)
        return ti.cast(a * b, ti.f16)

    assert func() == pytest.approx(23.0 * 4.0, 1e-4)


@pytest.mark.sm70
@test_utils.test(arch=archs_support_f16, require=ti.extension.data64)
def test_cast_f64_to_f16():
    @ti.kernel
    def func() -> ti.f16:
        a = ti.cast(23.0, ti.f64)
        b = ti.cast(4.0, ti.f64)
        return ti.cast(a * b, ti.f16)

    assert func() == pytest.approx(23.0 * 4.0, 1e-4)


@pytest.mark.sm70
@test_utils.test(arch=[ti.cuda], half2_vectorization=True)
def test_half2_vectorize():
    half2 = ti.types.vector(n=2, dtype=ti.f16)

    table = half2.field(shape=(40), needs_grad=True)
    embeddings = half2.field(shape=(40, 16), needs_grad=True)
    B = 1

    @ti.kernel
    def test(B: ti.i32):
        for i, level in ti.ndrange(B, 16):
            w = 4.0
            local_feature = ti.Vector([ti.f16(0.0), ti.f16(0.0)])
            for index in ti.static(range(64)):
                local_feature += w * table[index]

            embeddings[i, level] = local_feature

    test(B)

    for i in range(10):
        test.grad(B)

    ti.sync()

    for i in range(40):
        for j in range(16):
            embeddings.grad[i, j] = half2(1.0)

    for i in range(1000):
        test.grad(B)
    ti.sync()

    assert (table.grad.to_numpy() == 64).all()


@pytest.mark.sm70
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_bit_cast_f16():
    bits = ti.field(ti.i32, shape=2)
    values = ti.field(ti.f32, shape=2)

    @ti.kernel
    def foo(a: ti.f16, b: ti.u16):
        bits[0] = ti.bit_cast(ti.cast(1.5, ti.f16), ti.u16)
        bits[1] = ti.bit_cast(a, ti.u16)
        values[0] = ti.bit_cast(ti.cast(0x3E00, ti.u16), ti.f16)
        values[1] = ti.bit_cast(b, ti.f16)

    foo(1.5, 0x3E00)
    assert bits.to_numpy().tolist() == [0x3E00, 0x3E00]
    assert values.to_numpy().tolist() == [1.5, 1.5]


@pytest.mark.sm70
@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f16)
def test_isnan_isinf_f16():
    data = np.array([np.nan, -np.nan, np.inf, -np.inf, 1, -1, 0, 65504], dtype=np.float16)
    n = len(data)
    x = ti.field(ti.f16, shape=n)
    v = ti.Vector.field(n, ti.f16, shape=())
    scalar_nan, scalar_inf, vector_nan, vector_inf = [ti.field(ti.i32, shape=n) for _ in range(4)]

    @ti.kernel
    def foo():
        for i in x:
            scalar_nan[i] = ti.math.isnan(x[i])
            scalar_inf[i] = ti.math.isinf(x[i])
        nans, infs = ti.math.isnan(v[None]), ti.math.isinf(v[None])
        for k in ti.static(range(n)):
            vector_nan[k] = nans[k]
            vector_inf[k] = infs[k]

    x.from_numpy(data)
    v.from_numpy(data)
    foo()
    for nans, infs in ((scalar_nan, scalar_inf), (vector_nan, vector_inf)):
        assert nans.to_numpy().tolist() == np.isnan(data).astype(int).tolist()
        assert infs.to_numpy().tolist() == np.isinf(data).astype(int).tolist()
