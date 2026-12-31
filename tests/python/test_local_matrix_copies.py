# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""A copy of a local matrix has the values of the moment it was made.

The compiler reads the original where that gives the same values: for a matrix
argument of a ti.func and for a matrix assigned to a new name. Most kernels
here change the original or the copy in between, so that they give other values
if the copy is dropped where it is needed. Matrices are read with run-time
indices, which keeps later passes from replacing them by their entries.
"""

import re

import numpy as np
import pytest

import taichi as ti
from taichi.nw import tensors
from tests import test_utils

VALUES = np.arange(1, 10, dtype=np.float32).reshape(3, 3)


def _fields(n=4):
    """A 3x3 matrix field holding 1..9, a run-time index of 1 and a result."""
    M = ti.Matrix.field(3, 3, ti.f32, shape=1)
    M.from_numpy(VALUES[None])
    index = ti.field(ti.i32, shape=())
    index[None] = 1
    return M, index, ti.field(ti.f32, shape=n)


def _check(out, *expected):
    np.testing.assert_array_equal(out.to_numpy()[: len(expected)], np.array(expected, np.float32))


@test_utils.test()
def test_function_writes_its_argument():
    M, index, out = _fields(6)

    @ti.func
    def write_entry(m, i):
        m[i, 0] = 50.0
        return m[i, 0]

    @ti.func
    def write_name(m, i):
        m = m * 2.0
        return m[i, 0]

    @ti.func
    def augment(m, i):
        m += 1.0
        m[i, 0] *= 2.0
        return m[i, 0]

    @ti.func
    def atomic(m, i):
        old = ti.atomic_add(m[i, 0], 5.0)
        return 10.0 * m[i, 0] + old

    @ti.kernel
    def run():
        for k in range(1):
            A = M[k]
            i = index[None]
            out[0] = write_entry(A, i)
            out[1] = write_name(A, i)
            out[2] = augment(A, i)
            out[3] = atomic(A, i)
            out[4] = A[i, 0]

    run()
    _check(out, 50, 8, 10, 94, 4)


@test_utils.test()
def test_function_writes_a_swizzle_of_its_argument():
    M, index, out = _fields()

    @ti.func
    def write(v, i):
        v.xy = ti.Vector([50.0, 60.0])
        return v[i]

    @ti.func
    def read(v, i):
        w = v.zyx
        return w[i + 1] + 10.0 * v[i]

    @ti.kernel
    def run():
        for k in range(1):
            V = ti.Vector([M[k][0, 0], M[k][0, 1], M[k][0, 2]])
            out[0] = write(V, index[None])
            out[1] = V[index[None]]
            out[2] = read(V, index[None])
            W = V
            V.xy = ti.Vector([7.0, 8.0])
            out[3] = W[index[None]] + 10.0 * V[index[None]]

    run()
    _check(out, 60, 2, 21, 82)


@test_utils.test()
def test_original_changes_between_copy_and_read():
    M, index, out = _fields(8)

    @ti.kernel
    def run():
        for k in range(1):
            i = index[None]
            A = M[k]
            B = A
            A[i, 0] = 50.0
            out[0] = B[i, 0]
            out[1] = A[i, 0]
            C = A
            out[2] = C[i, 0]
            A = A * 2.0
            out[3] = C[i, 0]
            D = A
            ti.atomic_add(A[i, 0], 1.0)
            out[4] = D[i, 0]
            E = A
            out[5] = E[i, 0]
            # The copies are not read any more.
            A[i, 0] = 0.0
            out[6] = A[i, 0]

    run()
    _check(out, 4, 50, 50, 50, 100, 101, 0)


@test_utils.test()
def test_copy_of_a_copy():
    M, index, out = _fields(5)

    @ti.func
    def entry(m, i):
        return m[i, 0]

    @ti.func
    def outer(m, i):
        x = entry(m, i)
        n = m
        x += 10.0 * entry(n, i + 1)
        return x

    @ti.kernel
    def run():
        for k in range(1):
            i = index[None]
            A = M[k]
            out[0] = outer(A, i)
            B = A
            C = B
            A[i, 0] = 50.0
            out[1] = C[i, 0]
            out[2] = B[i, 0]
            C[i, 0] = 60.0
            out[3] = B[i, 0]
            out[4] = outer(C, i)

    run()
    _check(out, 74, 4, 4, 4, 130)


@test_utils.test()
def test_branches():
    M, index, out = _fields(4)

    @ti.kernel
    def run(taken: ti.i32):
        for k in range(1):
            i = index[None]
            A = M[k]
            B = A
            if taken == 1:
                A[i, 0] = 50.0
            else:
                A[i, 1] = 60.0
            out[0] = B[i, 0] + B[i, 1]
            C = A * 0.0
            if taken == 1:
                C = A
            A[i, 0] = 70.0
            out[1] = C[i, 0]
            if taken == 1:
                D = A
                out[2] = D[i, 0]
                A[i, 0] = 80.0
                out[3] = D[i, 0]

    run(1)
    _check(out, 9, 50, 70, 70)
    run(0)
    _check(out, 9, 0, 70, 70)


@test_utils.test()
def test_nested_loops():
    M, _, out = _fields(3)

    @ti.func
    def entry(m, i):
        return m[i, 0]

    @ti.kernel
    def run():
        for k in range(1):
            A = M[k]
            first = A
            s, t, u = 0.0, 0.0, 0.0
            for i in range(3):
                B = A
                for j in range(3):
                    # Read, then changed for the next iteration.
                    s += B[j, 0]
                    A[j, 0] += 1.0
                    t += entry(A, j)
                    u += first[(j + 1) % 3, 0]
            out[0], out[1], out[2] = s, t, u

    run()
    a, s, t, u = VALUES[:, 0].copy(), 0, 0, 0
    first = a.copy()
    for i in range(3):
        b = a.copy()
        for j in range(3):
            s += b[j]
            a[j] += 1
            t += a[j]
            u += first[(j + 1) % 3]
    _check(out, s, t, u)


@test_utils.test()
def test_loop_that_reads_the_value_of_the_iteration_before():
    M, _, out = _fields(2)

    @ti.kernel
    def run():
        for k in range(1):
            A = M[k]
            B = A
            s, n = 0.0, 0
            while n < 4:
                s = 10.0 * s + B[n % 3, 0]
                A[(n + 1) % 3, 0] += 1.0
                B = A
                if n == 2:
                    break
                n += 1
            out[0] = s
            C = A
            m = 0
            t = 0.0
            while m < 3:
                t = 10.0 * t + C[m, 0]
                # The next iterations read C again.
                A[(m + 1) % 3, 0] = 0.0
                m += 1
            out[1] = t

    run()
    a, s = VALUES[:, 0].copy(), 0
    b = a.copy()
    for n in range(3):
        s = 10 * s + b[n]
        a[(n + 1) % 3] += 1
        b = a.copy()
    _check(out, s, 100 * a[0] + 10 * a[1] + a[2])


@test_utils.test()
def test_template_arguments_that_are_the_same_variable():
    M, index, out = _fields(6)

    @ti.func
    def write_matrix(m, t: ti.template(), i):
        t[i, 0] = 50.0
        x = m[i, 0]
        return x

    @ti.func
    def write_scalar(m, t: ti.template(), i):
        t = 60.0
        x = m[i, 0]
        return x

    @ti.func
    def write_whole(t: ti.template()):
        t = t * 0.0 + 100.0
        return 0.0

    @ti.func
    def entry(m, i):
        return m[i, 0]

    @ti.kernel
    def run():
        for k in range(1):
            i = index[None]
            A = M[k]
            B = M[k]
            out[0] = write_matrix(A, B, i)
            out[1] = write_matrix(A, A, i)
            A = M[k]
            out[2] = write_scalar(A, A[1, 0], i)
            out[3] = A[i, 0] + B[i, 0]
            A = M[k]
            # The argument is read before or after the write, but as passed.
            out[4] = entry(A, i) + write_whole(A)
            out[5] = A[i, 0]

    run()
    _check(out, 4, 4, 4, 110, 4, 100)


@test_utils.test()
def test_struct_member_that_is_the_same_variable():
    M, index, out = _fields(2)
    Holder = ti.types.struct(m=ti.types.matrix(3, 3, ti.f32))

    @ti.func
    def write_member(m, s: ti.template(), i):
        s.m[i, 0] = 50.0
        x = m[i, 0]
        return x

    @ti.kernel
    def run():
        for k in range(1):
            s = Holder(m=M[k])
            out[0] = write_member(s.m, s, index[None])
            out[1] = s.m[index[None], 0]

    run()
    _check(out, 4, 50)


@test_utils.test()
def test_methods_of_a_data_oriented_class():
    M, index, out = _fields(4)

    @ti.data_oriented
    class Material:
        def __init__(self, scale):
            self.scale = scale
            self.store = ti.Matrix.field(3, 3, ti.f32, shape=1)

        @ti.func
        def scaled(self, m, i):
            return m[i, 0] * self.scale

        @ti.func
        def cleared(self, m, i):
            x = self.scaled(m, i)
            m[i, 0] = 0.0
            self.store[0] = m
            return x + self.scaled(m, i)

        @ti.kernel
        def run(self):
            for k in range(1):
                A = M[k]
                i = index[None]
                out[0] = self.scaled(A, i)
                out[1] = self.cleared(A, i)
                out[2] = A[i, 0]
                out[3] = self.store[0][i, 0] + self.store[0][i, 1]

    Material(3.0).run()
    _check(out, 12, 12, 4, 5)


@test_utils.test()
def test_variable_outside_a_parallel_loop():
    n = 3
    M, _, _ = _fields()
    out = ti.field(ti.f32, shape=(3, n))

    @ti.func
    def entry(m, i):
        return m[i, 0]

    @ti.kernel
    def run():
        A = M[0]
        # Only read by the threads.
        for i in range(n):
            out[0, i] = entry(A, i)
        before = A
        for i in range(n):
            B = A
            # Each thread writes the entry that it alone reads.
            A[i, 0] = 50.0 + i
            out[1, i] = B[i, 0]
        for i in range(n):
            out[2, i] = before[i, 0] + entry(A, i)

    run()
    first = VALUES[:, 0]
    changed = 50 + np.arange(n)
    np.testing.assert_array_equal(out.to_numpy(), np.stack([first, first, first + changed]).astype(np.float32))


@test_utils.test()
def test_serial_loop_at_the_top_level():
    M, _, out = _fields(3)

    @ti.kernel
    def run():
        A = M[0]
        ti.loop_config(serialize=True)
        for i in range(3):
            B = A
            A[(i + 1) % 3, 0] += 10.0
            out[i] = B[i, 0] + 100.0 * B[(i + 1) % 3, 0]

    run()
    a, expected = VALUES[:, 0].copy(), []
    for i in range(3):
        expected.append(a[i] + 100 * a[(i + 1) % 3])
        a[(i + 1) % 3] += 10
    _check(out, *expected)


@test_utils.test(require=ti.extension.sparse)
def test_loop_over_a_sparse_field():
    x = ti.field(ti.f32)
    out = ti.field(ti.f32)
    ti.root.pointer(ti.i, 8).dense(ti.i, 4).place(x, out)
    active = np.array([1, 2, 3, 13])

    @ti.func
    def entry(m, i):
        return m[i % 3]

    @ti.kernel
    def fill(ids: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for k in range(ids.shape[0]):
            x[ids[k]] = ids[k]

    @ti.kernel
    def run():
        for i in x:
            A = ti.Vector([x[i], 2.0 * x[i], 3.0 * x[i]])
            s = entry(A, i)
            B = A
            A[i % 3] = 100.0
            out[i] = s + 10.0 * B[i % 3] + A[i % 3]

    fill(active.astype(np.int32))
    run()
    index = np.arange(32)
    value = np.where(np.isin(index // 4, active // 4), 100, 0)
    value[active] += 11 * active * (active % 3 + 1)
    np.testing.assert_array_equal(out.to_numpy(), value.astype(np.float32))


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_real_function():
    M, index, out = _fields(5)

    @ti.func
    def entry(m, i):
        return m[i, 0]

    @ti.real_func
    def bump(a: ti.ref(ti.f32)) -> ti.f32:
        a = a + 10.0
        return a

    @ti.real_func
    def inner(m: ti.types.matrix(3, 3, ti.f32), i: ti.i32) -> ti.f32:
        A = m * 2.0
        s = 0.0
        # The loop of a real function runs in one thread.
        for j in range(3):
            s += entry(A, j)
        B = A
        A[i, 0] = 100.0
        return s + 1000.0 * B[i, 0] + A[i, 0]

    @ti.kernel
    def run():
        for k in range(1):
            i = index[None]
            A = M[k]
            B = A
            out[0] = bump(A[i, 0])
            out[1] = B[i, 0]
            out[2] = A[i, 0]
            C = A
            out[3] = bump(C[i, 0]) + 100.0 * A[i, 0]
            out[4] = inner(M[k], i)

    run()
    _check(out, 14, 4, 14, 1424, 2 * (1 + 4 + 7) + 8000 + 100)


# On CUDA the adjoint of a matrix that stays in memory does not start at zero.
@test_utils.test(arch=ti.cpu)
def test_reverse_gradient():
    x = ti.field(ti.f32, shape=4, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    x.from_numpy(np.array([1, 2, 3, 4], np.float32))

    @ti.func
    def product(m):
        return m[0, 0] * m[1, 0] + m[0, 1] * m[1, 1]

    @ti.kernel
    def run():
        for k in range(1):
            A = ti.Matrix([[x[0], x[1]], [x[2], x[3]]]) * 2.0
            y = product(A)
            B = A
            A[0, 0] = A[0, 1] * A[1, 0]
            C = A
            A = A * A
            loss[None] += y + B[0, 0] * C[0, 0] + A[1, 1]

    # 4 (x0 x2 + x1 x3) + 8 x0 x1 x2 + 4 x3^2
    run()
    assert loss[None] == test_utils.approx(156)
    loss[None] = 0
    with ti.ad.Tape(loss=loss):
        run()
    assert loss[None] == test_utils.approx(156)
    assert x.grad.to_numpy() == test_utils.approx(np.array([60, 40, 20, 40], np.float32))


@test_utils.test()
def test_forward_gradient():
    # Forward mode cannot build a matrix from differentiated scalars, and it
    # loses the derivative of an entry that is written. The matrix is loaded
    # from a field and overwritten as a whole.
    x = ti.field(ti.f32, shape=4, needs_dual=True)
    M = ti.Matrix.field(2, 2, ti.f32, shape=1, needs_dual=True)
    loss = ti.field(ti.f32, shape=(), needs_dual=True)
    x.from_numpy(np.array([1, 2, 3, 4], np.float32))

    @ti.func
    def product(m):
        return m[0, 0] * m[1, 0] + m[0, 1] * m[1, 1]

    @ti.kernel
    def fill():
        for k in range(1):
            M[k][0, 0] = x[0] * 2.0
            M[k][0, 1] = x[1] * 2.0
            M[k][1, 0] = x[2] * 2.0
            M[k][1, 1] = x[3] * 2.0

    @ti.kernel
    def run():
        for k in range(1):
            A = M[k]
            y = product(A)
            B = A
            A = A * A
            loss[None] += y + B[0, 0] * A[0, 1]

    # 4 (x0 x2 + x1 x3) + 8 x0 x1^2
    fill()
    run()
    assert loss[None] == test_utils.approx(76)
    gradient = [44, 48, 4, 8]
    for i in range(4):
        loss[None] = 0
        with ti.ad.FwdMode(loss=loss, param=x, seed=[float(i == j) for j in range(4)]):
            fill()
            run()
        assert loss[None] == test_utils.approx(76)
        assert loss.dual[None] == test_utils.approx(gradient[i])


@pytest.mark.parametrize("dtype", ["f16", "i8", "u1", "i64"])
@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_element_types(dtype):
    dt = getattr(ti, dtype)
    x = ti.field(ti.i32, shape=4)
    x.from_numpy(np.array([1, 0, 1, 1], np.int32))
    out = ti.field(ti.i32, shape=(3, 4))

    @ti.func
    def entry(m, i):
        return m[i // 2, i % 2]

    @ti.kernel
    def run():
        for i in range(4):
            A = ti.Matrix([[x[0], x[1]], [x[2], x[3]]], dt=dt)
            out[0, i] = ti.cast(entry(A, i), ti.i32)
            B = A
            A[i // 2, i % 2] = ti.cast(1 - x[i], dt)
            out[1, i] = ti.cast(B[i // 2, i % 2], ti.i32)
            out[2, i] = ti.cast(entry(A, i), ti.i32)

    run()
    np.testing.assert_array_equal(out.to_numpy(), [[1, 0, 1, 1], [1, 0, 1, 1], [0, 1, 0, 0]])


@test_utils.test(require=ti.extension.assertion, debug=True, check_out_of_bound=True, gdb_trigger=False)
def test_index_out_of_bounds():
    out = ti.field(ti.f32, shape=())

    @ti.func
    def entry(v, i):
        return v[i]

    @ti.kernel
    def run(i: ti.i32):
        A = ti.Vector([1.0, 2.0, 3.0])
        out[None] = entry(A, i)

    run(2)
    assert out[None] == 3
    with pytest.raises(AssertionError, match=r"Out of bound access to a \[3\] matrix with index \[3\]"):
        run(3)


def _element_matrices():
    """Element matrices from shape-function gradients read with run-time indices.

    The gradients are written with run-time indices at each integration point
    and read in two nested loops, so no other pass can replace a copy of them
    by the values that were stored.
    """
    G = ti.Matrix.field(8, 3, ti.f32, shape=2)
    values = np.arange(48, dtype=np.float32).reshape(2, 8, 3) % 7
    G.from_numpy(values)
    K = ti.field(ti.f32, shape=(2, 8, 8))

    @ti.func
    def node_grad(dN, a):
        return ti.Vector([dN[a, 0], dN[a, 1], dN[a, 2]])

    @ti.kernel
    def run():
        for e in range(2):
            for q in range(2):
                dN = ti.Matrix.zero(ti.f32, 8, 3)
                for a in range(8):
                    for j in range(3):
                        dN[a, j] = G[q][a, j] * (e + 1)
                for a in range(8):
                    ga = node_grad(dN, a)
                    for b in range(8):
                        gb = node_grad(dN, b)
                        K[e, a, b] += ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2]

    run()
    expected = np.einsum("qai,qbi->ab", values, values)
    np.testing.assert_array_equal(K.to_numpy(), np.stack([expected, 4 * expected]))


@test_utils.test(arch=[ti.cpu, ti.cuda], real_matrix_scalarize=False)
def test_element_matrices_without_scalarization():
    _element_matrices()


@test_utils.test(require=ti.extension.assertion, debug=True)
def test_element_matrices_debug():
    _element_matrices()


@pytest.mark.parametrize("scalarize", [True, False])
@pytest.mark.parametrize("dtype", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda], require=ti.extension.data64)
def test_native_result_read_by_a_later_loop(dtype, scalarize):
    """The native statement writes a variable that a parallel task reads."""
    ti.lang.impl.current_cfg().real_matrix_scalarize = scalarize
    dt = getattr(ti, dtype)
    a = np.array([[2.0, 1.0, 0.0], [0.0, 4.0, 1.0], [1.0, 0.0, 8.0]])
    A = ti.Matrix.field(3, 3, dt, shape=())
    A.from_numpy(a.astype(dtype.replace("f", "float")))
    dynamic = ti.field(dt, shape=9)
    constant = ti.field(dt, shape=9)
    det = ti.field(dt, shape=9)

    @ti.kernel
    def run():
        U, d, status = tensors.inverse3_det(A[None], native=True)
        for i in range(9):
            dynamic[i] = U[i // 3, i % 3]
            constant[i] = U[1, 2]
            det[i] = d

    run()
    inverse = np.linalg.inv(a)
    rtol = 1e-5 if dtype == "f32" else 1e-13
    np.testing.assert_allclose(dynamic.to_numpy(), inverse.ravel(), rtol=rtol, atol=rtol)
    np.testing.assert_allclose(constant.to_numpy(), np.full(9, inverse[1, 2]), rtol=rtol)
    np.testing.assert_allclose(det.to_numpy(), np.full(9, np.linalg.det(a)), rtol=rtol)


BLOCK_START = re.compile(r"^kernel \{\n", re.MULTILINE)
GRADIENT_VARIABLE = re.compile(r"Tensor \(8, 3\) f32\]> \$\d+ = alloca")


@test_utils.test(arch=[ti.cpu, ti.cuda], print_ir=True, offline_cache=False)
def test_final_ir_has_no_copy_of_the_gradients(capfd):
    capfd.readouterr()
    _element_matrices()
    # Every pass prints the IR of the kernel. The IR that has the variable is
    # that of the kernel above; those of field access have none.
    blocks = BLOCK_START.split(capfd.readouterr().out)[1:]
    counts = [len(GRADIENT_VARIABLE.findall(block)) for block in blocks]
    counts = [count for count in counts if count > 0]
    assert counts, "no IR with the variable was printed"
    # Some with the copies of the arguments, the last one without.
    assert max(counts) > 1 and counts[-1] == 1, counts


LOGARITHM = re.compile(r" = log \$\d+")


@test_utils.test(arch=[ti.cpu, ti.cuda], print_ir=True, offline_cache=False)
def test_final_ir_computes_the_logarithms_once(capfd):
    """A matrix filled in a loop that is not static, read by constant indices in two functions.

    The matrix stays in memory, but the arguments of the functions become
    scalars. The second function reads its argument in a loop: loads from memory
    are merged only within straight-line code, so without the copies the
    logarithms would be computed again there.
    """
    x = ti.field(ti.f32, shape=(2, 3))
    values = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    x.from_numpy(values)

    @ti.func
    def weighted(c):
        return ti.log(c[0]) + 2.0 * ti.log(c[1]) + 3.0 * ti.log(c[2])

    @ti.func
    def repeated(c, n):
        s = 0.0
        for j in range(n):
            s += (j + 1) * ti.log(c[0]) + ti.log(c[1]) - j * ti.log(c[2])
        return s

    logs = np.log(2.0 * values.astype(np.float64))
    expected = logs @ [1, 2, 3] + logs @ [10, 4, -6]

    def final_logarithms(scalars):
        out = ti.field(ti.f32, shape=2)

        @ti.kernel
        def run(n: ti.i32):
            for k in range(2):
                c = ti.Vector([0.0, 0.0, 0.0])
                if ti.static(scalars):
                    for i in ti.static(range(3)):
                        c[i] = 2.0 * x[k, i]
                else:
                    for i in range(3):
                        c[i] = 2.0 * x[k, i]
                a = weighted(c)
                b = repeated(c, n)
                out[k] = a + b

        capfd.readouterr()
        run(4)
        blocks = BLOCK_START.split(capfd.readouterr().out)[1:]
        np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-5)
        # Every pass prints the IR; the last one with logarithms is the final IR
        # of the loop.
        counts = [len(LOGARITHM.findall(block)) for block in blocks]
        counts = [count for count in counts if count > 0]
        assert counts, "no IR with a logarithm was printed"
        return counts[-1]

    with_scalars = final_logarithms(True)
    with_matrix = final_logarithms(False)
    assert with_matrix <= with_scalars, (with_matrix, with_scalars)
