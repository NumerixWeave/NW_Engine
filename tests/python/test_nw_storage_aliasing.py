# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Memory that is shared in ways the addresses of a kernel do not show.

Two ndarray arguments may be one ndarray. On the CPU they may also be one
NumPy array, or different C-contiguous NumPy views of one buffer.
A store through one argument is then seen by a load through the other. A
quantised field holds a stored value converted to its bits, and a
deactivated sparse cell reads as zero. Most kernels have an `if` between the
accesses, so that the compiler compares accesses of different parts of the
kernel as well.
"""

import numpy as np
import pytest

import taichi as ti
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda]
DTYPES = [ti.f32, ti.i32]


def _numpy_dtype(dtype):
    return np.float32 if dtype == ti.f32 else np.int32


def _store_then_load_through_another(dtype, branch):
    """a[0] = 3; b[0] = 4; o[0] = a[0], with an `if` before the load."""

    @ti.kernel
    def run(
        a: ti.types.ndarray(dtype=dtype, ndim=1),
        b: ti.types.ndarray(dtype=dtype, ndim=1),
        o: ti.types.ndarray(dtype=dtype, ndim=1),
        flag: ti.i32,
    ):
        for _ in range(1):
            a[0] = 3
            b[0] = 4
            if ti.static(branch):
                if flag:
                    o[1] = 1
            o[0] = a[0]

    return run


def _load_through_another_between_stores(dtype, branch):
    """a[0] = 3; o[0] = b[0]; a[0] = 5, with an `if` before the load."""

    @ti.kernel
    def run(
        a: ti.types.ndarray(dtype=dtype, ndim=1),
        b: ti.types.ndarray(dtype=dtype, ndim=1),
        o: ti.types.ndarray(dtype=dtype, ndim=1),
        flag: ti.i32,
    ):
        for _ in range(1):
            a[0] = 3
            if ti.static(branch):
                if flag:
                    o[1] = 1
            o[0] = b[0]
            a[0] = 5

    return run


@pytest.mark.parametrize("branch", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=ARCHS)
def test_same_ndarray_twice_store_then_load(dtype, branch):
    a = ti.ndarray(dtype, 2)
    o = ti.ndarray(dtype, 2)
    _store_then_load_through_another(dtype, branch)(a, a, o, 0)
    assert o.to_numpy()[0] == 4
    assert a.to_numpy()[0] == 4


@pytest.mark.parametrize("branch", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=ARCHS)
def test_same_ndarray_twice_store_read_before_overwritten(dtype, branch):
    a = ti.ndarray(dtype, 2)
    o = ti.ndarray(dtype, 2)
    _load_through_another_between_stores(dtype, branch)(a, a, o, 0)
    assert o.to_numpy()[0] == 3
    assert a.to_numpy()[0] == 5


# NumPy arrays are copied to the device for each argument on CUDA, so two
# arguments are not one array there.
@pytest.mark.parametrize("branch", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=ti.cpu)
def test_same_numpy_array_twice(dtype, branch):
    a = np.zeros(2, _numpy_dtype(dtype))
    o = np.zeros(2, _numpy_dtype(dtype))
    _store_then_load_through_another(dtype, branch)(a, a, o, 0)
    assert o[0] == 4
    a[:] = 0
    _load_through_another_between_stores(dtype, branch)(a, a, o, 0)
    assert o[0] == 3
    assert a[0] == 5


@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=ti.cpu)
def test_overlapping_numpy_views(dtype):
    """a[1] and b[0] are the same element of x."""
    x = np.zeros(4, _numpy_dtype(dtype))

    @ti.kernel
    def run(
        a: ti.types.ndarray(dtype=dtype, ndim=1),
        b: ti.types.ndarray(dtype=dtype, ndim=1),
        o: ti.types.ndarray(dtype=dtype, ndim=1),
        flag: ti.i32,
    ):
        for _ in range(1):
            a[1] = 3
            if flag:
                o[1] = 1
            b[0] = 4
            o[0] = a[1]

    o = np.zeros(2, _numpy_dtype(dtype))
    run(x[:3], x[1:], o, 0)
    assert o[0] == 4
    assert x.tolist() == [0, 4, 0, 0]


@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=ti.cpu)
def test_numpy_views_shifted_by_one_component(dtype):
    """a[0][1] and b[0][0] are the same scalar of x."""
    x = np.zeros(7, _numpy_dtype(dtype))
    vec2 = ti.types.vector(2, dtype)

    @ti.kernel
    def run(
        a: ti.types.ndarray(dtype=vec2, ndim=1),
        b: ti.types.ndarray(dtype=vec2, ndim=1),
        o: ti.types.ndarray(dtype=dtype, ndim=1),
    ):
        for _ in range(1):
            a[0][1] = 3
            b[0][0] = 4
            o[0] = a[0][1]

    o = np.zeros(1, _numpy_dtype(dtype))
    run(x[:6].reshape(3, 2), x[1:].reshape(3, 2), o)
    assert o[0] == 4


@pytest.mark.parametrize("dtype", DTYPES)
@test_utils.test(arch=ARCHS)
def test_inner_loop_reads_through_another_argument(dtype):
    """a[i] is written in an inner loop and read through b."""
    n = 4
    a = ti.ndarray(dtype, n)
    o = ti.field(dtype, shape=(n, 3))

    @ti.kernel
    def run(
        a: ti.types.ndarray(dtype=dtype, ndim=1),
        b: ti.types.ndarray(dtype=dtype, ndim=1),
    ):
        for i in range(n):
            for j in range(3):
                a[i] = a[i] + 1
                o[i, j] = b[i]

    run(a, a)
    np.testing.assert_array_equal(o.to_numpy(), np.tile([1, 2, 3], (n, 1)))
    np.testing.assert_array_equal(a.to_numpy(), np.full(n, 3))


@pytest.mark.parametrize("numpy", [False, True])
@test_utils.test(arch=ARCHS)
def test_updates_through_one_array_passed_twice(numpy):
    """v[i] += a[i]; x[i] += v[i] with v and x one array."""
    if numpy and ti.lang.impl.current_cfg().arch != ti.cpu:
        pytest.skip("NumPy arguments are copies of their own on CUDA")
    n = 1 << 16
    values = np.arange(n, dtype=np.float32)

    @ti.kernel
    def run(
        v: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        a: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for i in range(n):
            v[i] += a[i]
            x[i] += v[i]

    expected = 4 * values
    if numpy:
        x = values.copy()
        run(x, x, values)
        np.testing.assert_array_equal(x, expected)
    else:
        x = ti.ndarray(ti.f32, n)
        x.from_numpy(values)
        a = ti.ndarray(ti.f32, n)
        a.from_numpy(values)
        run(x, x, a)
        np.testing.assert_array_equal(x.to_numpy(), expected)


@test_utils.test(arch=ti.cpu)
def test_atomics_through_one_array_as_vectors_and_as_a_matrix():
    """One NumPy array of shape (n, 3) passed as n vectors and as an n by 3
    array: a[i][1] and b[0, i] are both x[0, 1] for i = 0 and i = 1. The two
    arguments have one scalar type and two dimensions each, so the additions
    stay atomic."""
    n = 3
    x = np.zeros((n, 3), np.float32)
    vec3 = ti.types.vector(3, ti.f32)

    @ti.kernel
    def run(
        a: ti.types.ndarray(dtype=vec3, ndim=1),
        b: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        for i in range(n):
            a[i][1] += 1
            b[0, i] += 1

    run(x, x)
    expected = np.zeros((n, 3), np.float32)
    expected[:, 1] += 1
    expected[0, :] += 1
    np.testing.assert_array_equal(x, expected)


def _signed_4_bit(value):
    return ((value + 8) % 16) - 8


@test_utils.test(arch=ARCHS, require=ti.extension.quant_basic)
def test_quantised_store_across_a_branch():
    x = ti.field(ti.types.quant.int(4, True))
    z = ti.field(ti.i32, shape=1)
    o = ti.field(ti.i32, shape=1)
    bitpack = ti.BitpackedFields(max_num_bits=32)
    bitpack.place(x)
    ti.root.dense(ti.i, 2).place(bitpack)

    @ti.kernel
    def run(flag: ti.i32):
        for _ in range(1):
            x[0] = 233333
            if flag:
                z[0] = 1
            o[0] = x[0]

    for flag in (0, 1):
        run(flag)
        assert o[0] == _signed_4_bit(233333)


@test_utils.test(arch=ARCHS, require=ti.extension.quant_basic)
def test_quantised_store_in_an_inner_serial_loop():
    n = 3
    x = ti.field(ti.types.quant.int(4, True))
    o = ti.field(ti.i32, shape=n)
    bitpack = ti.BitpackedFields(max_num_bits=32)
    bitpack.place(x)
    ti.root.dense(ti.i, 2).place(bitpack)

    @ti.kernel
    def run(m: ti.i32):
        ti.loop_config(serialize=True)
        for _ in range(1):
            for j in range(m):
                x[0] = 233333 + j
                o[j] = x[0]

    run(n)
    assert o.to_numpy().tolist() == [_signed_4_bit(233333 + j) for j in range(n)]


def _sparse_field():
    """x under ti.root.pointer(ti.i, 4).dense(ti.i, 2), and the pointer SNode."""
    x = ti.field(ti.i32)
    cells = ti.root.pointer(ti.i, 4)
    cells.dense(ti.i, 2).place(x)
    return x, cells


@pytest.mark.parametrize("branch", [False, True])
@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_load_after_a_deactivation(branch):
    x, cells = _sparse_field()
    z = ti.field(ti.i32, shape=1)
    o = ti.field(ti.i32, shape=2)

    @ti.kernel
    def run(k: ti.i32, flag: ti.i32):
        for _ in range(1):
            x[k] = 3
            ti.deactivate(cells, [k // 2])
            if ti.static(branch):
                if flag:
                    z[0] = 1
            o[0] = x[k]

    run(2, 1)
    assert o[0] == 0
    assert x[2] == 0


@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_store_after_a_deactivation():
    x, cells = _sparse_field()
    z = ti.field(ti.i32, shape=1)

    @ti.kernel
    def run(k: ti.i32, flag: ti.i32):
        for _ in range(1):
            x[k] = 3
            if flag:
                z[0] = 1
            ti.deactivate(cells, [k // 2])
            if flag:
                z[0] = 1
            x[k] = 3

    run(2, 1)
    assert x[2] == 3


@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_repeated_load_across_a_deactivation():
    x, cells = _sparse_field()
    o = ti.field(ti.i32, shape=2)
    x[2] = 3

    @ti.kernel
    def run(k: ti.i32):
        for _ in range(1):
            before = x[k]
            ti.deactivate(cells, [k // 2])
            o[0] = before
            o[1] = x[k]

    run(2)
    assert o.to_numpy().tolist() == [3, 0]


@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_deactivation_in_an_inner_serial_loop():
    x, cells = _sparse_field()
    o = ti.field(ti.i32, shape=2)
    x[2] = 3

    @ti.kernel
    def run(k: ti.i32):
        ti.loop_config(serialize=True)
        for _ in range(1):
            for j in range(2):
                o[j] = x[k]
                ti.deactivate(cells, [k // 2])

    run(2)
    assert o.to_numpy().tolist() == [3, 0]


@ti.func
def _entry(x: ti.template(), k, vector: ti.template()):
    """x[k], or its first component. A conditional expression would compile both."""
    entry = 0
    if ti.static(vector):
        entry = x[k][0]
    else:
        entry = x[k]
    return entry


def _sparse_vector_field():
    """x, a vector field of two i32 under ti.root.pointer(ti.i, 4).dense(ti.i,
    2), and the pointer SNode."""
    x = ti.Vector.field(2, ti.i32)
    cells = ti.root.pointer(ti.i, 4)
    cells.dense(ti.i, 2).place(x)
    return x, cells


@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_vector_component_after_a_deactivation():
    x, cells = _sparse_vector_field()
    o = ti.field(ti.i32, shape=1)

    @ti.kernel
    def run(k: ti.i32):
        for _ in range(1):
            x[k][0] = 3
            ti.deactivate(cells, [k // 2])
            o[0] = x[k][0]
            x[k][0] = 4

    run(2)
    assert o[0] == 0
    assert x[2][0] == 4
    assert x[3][0] == 0


def _load_activate_load(x, o, kind, vector):
    """y = x[k]; an access that activates the cell of x[k]; o = [y, x[k]]."""

    @ti.kernel
    def run(k: ti.i32, j: ti.i32):
        for _ in range(1):
            y = _entry(x, k, vector)
            if ti.static(kind == "if"):
                if j > 0:
                    if ti.static(vector):
                        x[k][0] = 3
                    else:
                        x[k] = 3
            elif ti.static(kind == "other index"):
                if ti.static(vector):
                    x[j][0] = 3
                else:
                    x[j] = 3
            else:
                if ti.static(vector):
                    x[k][0] += 3
                else:
                    x[k] += 3
            o[0] = y
            o[1] = _entry(x, k, vector)

    return run


@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("kind", ["if", "other index", "atomic"])
@pytest.mark.parametrize("container", ["pointer", "bitmasked"])
@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_load_after_an_activation(container, kind, vector):
    x = ti.Vector.field(2, ti.i32) if vector else ti.field(ti.i32)
    getattr(ti.root, container)(ti.i, 4).dense(ti.i, 2).place(x)
    o = ti.field(ti.i32, shape=2)
    _load_activate_load(x, o, kind, vector)(2, 2)
    assert o.to_numpy().tolist() == [0, 3]


@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_load_after_an_append():
    x = ti.field(ti.i32)
    ti.root.dynamic(ti.i, 8).place(x)
    o = ti.field(ti.i32, shape=2)

    @ti.kernel
    def run():
        for _ in range(1):
            y = x[0]
            x.append(5)
            o[0] = y
            o[1] = x[0]

    run()
    assert o.to_numpy().tolist() == [0, 5]


@pytest.mark.parametrize("vector", [False, True])
@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_deactivation_in_a_real_function(vector):
    x, cells = _sparse_vector_field() if vector else _sparse_field()
    o = ti.field(ti.i32, shape=2)

    @ti.real_func
    def deactivate(k: ti.i32):
        ti.deactivate(cells, [k // 2])

    @ti.kernel
    def run(k: ti.i32):
        for _ in range(1):
            if ti.static(vector):
                x[k][0] = 3
                deactivate(k)
                o[0] = x[k][0]
                x[k][0] += 1
            else:
                x[k] = 3
                deactivate(k)
                o[0] = x[k]
                x[k] += 1

    run(2)
    assert o[0] == 0
    assert (x[2][0] if vector else x[2]) == 1


@pytest.mark.parametrize("vector", [False, True])
@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_activation_in_a_real_function(vector):
    x, _ = _sparse_vector_field() if vector else _sparse_field()
    o = ti.field(ti.i32, shape=2)

    @ti.real_func
    def store(k: ti.i32):
        if ti.static(vector):
            x[k][0] = 3
        else:
            x[k] = 3

    @ti.kernel
    def run(k: ti.i32):
        for _ in range(1):
            y = _entry(x, k, vector)
            store(k)
            o[0] = y
            o[1] = _entry(x, k, vector)

    run(2)
    assert o.to_numpy().tolist() == [0, 3]


@pytest.mark.parametrize("in_function", [False, True])
@pytest.mark.parametrize("vector", [False, True])
@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_struct_for_store_after_a_deactivation(vector, in_function):
    """The store activates the cell again instead of writing the ambient
    element that every inactive cell reads."""
    x, cells = _sparse_vector_field() if vector else _sparse_field()
    if vector:
        x[2] = [1, 1]
    else:
        x[2] = 1

    @ti.real_func
    def deactivate(k: ti.i32):
        ti.deactivate(cells, [k // 2])

    @ti.kernel
    def run():
        for i in x:
            if ti.static(in_function):
                deactivate(i)
            else:
                ti.deactivate(cells, [i // 2])
            if ti.static(vector):
                x[i][0] = 5
            else:
                x[i] = 5

    run()
    assert (x[7][0] if vector else x[7]) == 0


@pytest.mark.parametrize("vector", [False, True])
@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_deactivation_in_a_function_called_by_a_real_function(vector):
    x, cells = _sparse_vector_field() if vector else _sparse_field()
    o = ti.field(ti.i32, shape=1)

    @ti.real_func
    def deactivate(k: ti.i32):
        ti.deactivate(cells, [k // 2])

    @ti.real_func
    def call_deactivate(k: ti.i32):
        deactivate(k)

    @ti.kernel
    def run(k: ti.i32):
        for _ in range(1):
            if ti.static(vector):
                x[k][0] = 3
                call_deactivate(k)
                o[0] = x[k][0]
                x[k][0] += 1
            else:
                x[k] = 3
                call_deactivate(k)
                o[0] = x[k]
                x[k] += 1

    run(2)
    assert o[0] == 0
    assert (x[2][0] if vector else x[2]) == 1


@pytest.mark.parametrize("vector", [False, True])
@test_utils.test(arch=ARCHS, require=ti.extension.sparse)
def test_activation_in_a_function_called_by_a_real_function(vector):
    x, _ = _sparse_vector_field() if vector else _sparse_field()
    o = ti.field(ti.i32, shape=2)

    @ti.real_func
    def store(k: ti.i32):
        if ti.static(vector):
            x[k][0] = 3
        else:
            x[k] = 3

    @ti.real_func
    def call_store(k: ti.i32):
        store(k)

    @ti.kernel
    def run(k: ti.i32):
        for _ in range(1):
            y = _entry(x, k, vector)
            call_store(k)
            o[0] = y
            o[1] = _entry(x, k, vector)

    run(2)
    assert o.to_numpy().tolist() == [0, 3]


@pytest.mark.run_in_serial
@pytest.mark.parametrize("activate", [False, True])
@test_utils.test(arch=ARCHS, require=ti.extension.sparse, cuda_stack_limit=8192)
def test_recursive_real_function(activate):
    """The cell is deactivated, or activated by a store, at the bottom of
    the recursion."""
    x, cells = _sparse_field()
    o = ti.field(ti.i32, shape=2)

    @ti.real_func
    def descend(k: ti.i32, depth: ti.i32) -> ti.i32:
        result = 0
        if depth == 0:
            if ti.static(activate):
                x[k] = 3
            else:
                ti.deactivate(cells, [k // 2])
        else:
            result = descend(k, depth - 1) + 1
        return result

    @ti.kernel
    def run(k: ti.i32, depth: ti.i32):
        for _ in range(1):
            if ti.static(not activate):
                x[k] = 3
            y = x[k]
            o[1] = descend(k, depth)
            o[0] = x[k] - y

    run(2, 4)
    assert o.to_numpy().tolist() == ([3, 4] if activate else [-3, 4])


@pytest.mark.run_in_serial
@test_utils.test(arch=ti.cpu, require=ti.extension.sparse)
def test_cells_deactivated_in_a_real_function_are_reused():
    """Each round activates 16 blocks of 16 KiB and deactivates them in a
    real function. Without reuse the process would grow by 100 MB over the
    rounds."""
    psutil = pytest.importorskip("psutil")
    blocks, block_size, rounds = 16, 4096, 400
    x = ti.field(ti.f32)
    cells = ti.root.pointer(ti.i, blocks)
    cells.dense(ti.i, block_size).place(x)

    @ti.real_func
    def deactivate(b: ti.i32):
        ti.deactivate(cells, [b])

    @ti.kernel
    def fill(value: ti.f32):
        for i in range(blocks * block_size):
            x[i] = value

    @ti.kernel
    def clear():
        for b in range(blocks):
            deactivate(b)

    @ti.kernel
    def count_active() -> ti.i32:
        n = 0
        for b in range(blocks):
            n += ti.is_active(cells, [b])
        return n

    def resident_mb():
        return psutil.Process().memory_info().rss / 1e6

    for _ in range(4):
        fill(1.0)
        clear()
    before = resident_mb()
    for r in range(rounds):
        fill(r + 1.0)
        assert x[block_size * (r % blocks)] == r + 1.0
        clear()
    assert count_active() == 0
    assert x[0] == 0.0
    assert resident_mb() - before < 32
