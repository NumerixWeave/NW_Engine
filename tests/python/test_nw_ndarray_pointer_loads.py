import re

import numpy as np

import taichi as ti
from tests import test_utils
from tests.python.test_nw_tensors import _ptx_definitions


@test_utils.test(arch=[ti.cuda], print_kernel_asm=True, offline_cache=False)
def test_ndarray_copy_pointer_loads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    @ti.kernel
    def nw_vec_copy(y: ti.types.ndarray(), x: ti.types.ndarray()):
        for i in range(y.shape[0]):
            y[i] = x[i]

    x = ti.Vector.ndarray(6, ti.f32, shape=1024)
    y = ti.Vector.ndarray(6, ti.f32, shape=1024)
    nw_vec_copy(y, x)
    ti.sync()
    bodies = {}
    for path in tmp_path.glob("taichi_kernel_nvptx_*.ptx"):
        bodies.update(_ptx_definitions(path.read_bytes().rstrip(b"\0").decode()))
    loops = [body for name, body in bodies.items() if "nw_vec_copy" in name and "range_for" in name]
    assert loops, sorted(bodies)
    # Unrolled iterations can reload pointers between complete vectors.
    longest = 0
    for body in loops:
        components = 0
        for op in re.findall(r"\b(?:ld|st)\.[\w.]+", body):
            if re.fullmatch(r"ld(?:\.\w+)*\.[bus]64", op):
                components = 0
            store = re.fullmatch(r"st(?:\.global)?(?:\.v([24]))?\.[buf]32", op)
            if store:
                components += int(store.group(1) or 1)
                longest = max(longest, components)
    assert longest >= 6, f"Only {longest} components stored without a 64-bit load"


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_vector_ndarray_relaunch():
    @ti.kernel
    def copy_vec(y: ti.types.ndarray(), x: ti.types.ndarray()):
        for i in range(x.shape[0]):
            y[i] = x[i]

    vec = ti.types.vector(6, ti.f32)
    a = ti.ndarray(vec, shape=3, needs_grad=True)
    b = ti.ndarray(vec, shape=5, needs_grad=True)
    y = ti.ndarray(vec, shape=5, needs_grad=True)
    for x, value in ((a, 1), (b, 2), (b, 3)):
        x.fill(value)
        y.fill(0)
        copy_vec(y, x)
        expected = np.zeros((5, 6), dtype=np.float32)
        expected[: x.shape[0]] = value
        np.testing.assert_array_equal(y.to_numpy(), expected)

        x.grad.fill(0)
        y.grad.fill(value)
        copy_vec.grad(y, x)
        np.testing.assert_array_equal(x.grad.to_numpy(), expected[: x.shape[0]])


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_numpy_ndarray_relaunch_two_loops():
    @ti.kernel
    def update(x: ti.types.ndarray(ti.i32, ndim=1)):
        for i in range(x.shape[0]):
            x[i] += 1
        for i in range(x.shape[0]):
            x[i] *= 2

    a = np.arange(3, dtype=np.int32)
    b = np.arange(5, 10, dtype=np.int32)
    update(a)
    update(b)
    np.testing.assert_array_equal(a, [2, 4, 6])
    np.testing.assert_array_equal(b, [12, 14, 16, 18, 20])


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_real_func_distinct_ndarray_arguments():
    @ti.real_func
    def last(x: ti.types.ndarray(ti.i32, ndim=1)) -> ti.i32:
        return x[x.shape[0] - 1]

    @ti.kernel
    def read_both(a: ti.types.ndarray(ti.i32, ndim=1), b: ti.types.ndarray(ti.i32, ndim=1)) -> ti.i32:
        return 10 * last(a) + last(b)

    a = ti.ndarray(ti.i32, shape=3)
    b = ti.ndarray(ti.i32, shape=5)
    a.from_numpy(np.arange(3, dtype=np.int32))
    b.from_numpy(np.arange(5, 10, dtype=np.int32))
    assert read_both(a, b) == 29
