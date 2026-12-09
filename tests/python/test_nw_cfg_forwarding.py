# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Store-to-load forwarding with stores through other indices.

Each kernel stores to one field through several runtime indices and then
loads through another. The indices are equal for some inputs, so a store
through one index may write the loaded element. Every kernel runs over all
equality patterns of its indices, with cfg_optimization on (the default), and
its results are compared with the same steps in plain Python.
"""

import itertools

import numpy as np

import taichi as ti
from tests import test_utils

N = 4
ARCHS = [ti.cpu, ti.cuda]
# Kernels are defined afresh for each repeat, so that each repeat compiles
# them again: the old analysis visited stores in an order that depended on
# their addresses, so one compilation could pass by chance.
REPEATS = 3


def _combos(n_indices):
    """Index tuples covering every pattern of equal and distinct indices."""
    return itertools.product(range(n_indices), repeat=n_indices)


def _fields():
    x = ti.field(ti.i32, N)
    y = ti.field(ti.i32, N)
    z = ti.field(ti.i32, N)
    return x, y, z


def _check(got_y, got_x, want_y, want_x, label):
    assert got_y == want_y, f"{label}: y[0] is {got_y}, expected {want_y}"
    assert got_x == want_x, f"{label}: x is {got_x}, expected {want_x}"


def _base(i, j2, k):
    # x[k] = 3; x[i] = 4; x[j2] = 3; y = x[k]; x[i] = 5
    m = [0] * N
    m[k] = 3
    m[i] = 4
    m[j2] = 3
    y = m[k]
    m[i] = 5
    return y, m


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_store_overwritten_after_the_load_args():
    # The store x[i] = 4 is overwritten after the load, and x[k] = 3 reaches
    # from before the if.
    for _ in range(REPEATS):
        x, y, z = _fields()

        @ti.kernel
        def k_a(i: ti.i32, j2: ti.i32, k: ti.i32, c: ti.i32):
            x[k] = 3
            if c > 0:
                z[0] = 1
            x[i] = 4
            x[j2] = 3
            y[0] = x[k]
            x[i] = 5

        for i, j2, k in _combos(3):
            for c in (0, 1):
                x.fill(0)
                k_a(i, j2, k, c)
                want_y, want_x = _base(i, j2, k)
                _check(y[0], list(x.to_numpy()), want_y, want_x, f"i={i} j2={j2} k={k} c={c}")


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_store_overwritten_after_the_load_indices_from_field():
    for _ in range(REPEATS):
        x, y, z = _fields()
        idx = ti.field(ti.i32, 4)

        @ti.kernel
        def k_a2():
            i = idx[0]
            j2 = idx[1]
            k = idx[2]
            x[k] = 3
            if idx[3] > 0:
                z[0] = 1
            x[i] = 4
            x[j2] = 3
            y[0] = x[k]
            x[i] = 5

        for i, j2, k in _combos(3):
            for c in (0, 1):
                x.fill(0)
                idx.from_numpy(np.array([i, j2, k, c], dtype=np.int32))
                k_a2()
                want_y, want_x = _base(i, j2, k)
                _check(y[0], list(x.to_numpy()), want_y, want_x, f"i={i} j2={j2} k={k} c={c}")


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_store_overwritten_after_the_load_in_parallel_loop():
    for _ in range(REPEATS):
        x, y, z = _fields()

        @ti.kernel
        def k_a3(i: ti.i32, j2: ti.i32, k: ti.i32, c: ti.i32):
            for t in range(1):
                x[k] = 3
                if c > 0:
                    z[t] = 1
                x[i] = 4
                x[j2] = 3
                y[t] = x[k]
                x[i] = 5

        for i, j2, k in _combos(3):
            for c in (0, 1):
                x.fill(0)
                k_a3(i, j2, k, c)
                want_y, want_x = _base(i, j2, k)
                _check(y[0], list(x.to_numpy()), want_y, want_x, f"i={i} j2={j2} k={k} c={c}")


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_several_stores_reach_the_end_of_the_node():
    # x[j1] = 3 and x[j2] = 3 both reach the end of the node; the old
    # analysis was wrong when it visited x[j2] = 3 last.
    for _ in range(REPEATS):
        x, y, z = _fields()

        @ti.kernel
        def k_b(i: ti.i32, j1: ti.i32, j2: ti.i32, k: ti.i32, c: ti.i32):
            x[k] = 3
            if c > 0:
                z[0] = 1
            x[j1] = 3
            x[i] = 4
            x[j2] = 3
            y[0] = x[k]
            x[i] = 5

        for i, j1, j2, k in _combos(4):
            x.fill(0)
            k_b(i, j1, j2, k, 1)
            m = [0] * N
            m[k] = 3
            m[j1] = 3
            m[i] = 4
            m[j2] = 3
            want_y = m[k]
            m[i] = 5
            _check(y[0], list(x.to_numpy()), want_y, m, f"i={i} j1={j1} j2={j2} k={k}")


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_store_overwritten_after_the_load_ndarray():
    for _ in range(REPEATS):
        y = ti.field(ti.i32, N)
        z = ti.field(ti.i32, N)

        @ti.kernel
        def k_e(a: ti.types.ndarray(dtype=ti.i32, ndim=1), i: ti.i32, j2: ti.i32, k: ti.i32, c: ti.i32):
            a[k] = 3
            if c > 0:
                z[0] = 1
            a[i] = 4
            a[j2] = 3
            y[0] = a[k]
            a[i] = 5

        for i, j2, k in _combos(3):
            for c in (0, 1):
                a = np.zeros(N, dtype=np.int32)
                k_e(a, i, j2, k, c)
                want_y, want_x = _base(i, j2, k)
                _check(y[0], list(a), want_y, want_x, f"i={i} j2={j2} k={k} c={c}")


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_store_overwritten_after_the_load_in_inner_loop():
    # The store that reaches the load through the back edge stores 3, the
    # same value as the one before the loop; x[i] = 4 is overwritten after
    # the load.
    for _ in range(REPEATS):
        x, y, z = _fields()

        @ti.kernel
        def k_loop(i: ti.i32, j2: ti.i32, k: ti.i32):
            for _ in range(1):
                x[k] = 3
                for t in range(2):
                    x[i] = 4
                    x[j2] = 3
                    y[t] = x[k]
                    x[i] = 3

        for i, j2, k in _combos(3):
            x.fill(0)
            y.fill(0)
            k_loop(i, j2, k)
            m = [0] * N
            out = [0] * N
            m[k] = 3
            for t in range(2):
                m[i] = 4
                m[j2] = 3
                out[t] = m[k]
                m[i] = 3
            got = list(y.to_numpy())
            assert got == out, f"i={i} j2={j2} k={k}: y is {got}, expected {out}"
            assert list(x.to_numpy()) == m, f"i={i} j2={j2} k={k}"


# The kernels below were already compiled correctly; they cover the paths
# next to the one that was wrong.


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_restoring_store_is_not_removed():
    # The second x[k] = 3 restores x[k] when i == k; identical store
    # elimination must keep it. The atomic reads memory, so it shows the
    # value actually stored; in a parallel loop it stays an atomic. (Through
    # the whole pipeline this kernel did not go wrong; the C++ test of the
    # pass shows the store removal.)
    for _ in range(REPEATS):
        x, y, z = _fields()

        @ti.kernel
        def k_h(i: ti.i32, j2: ti.i32, k: ti.i32, c: ti.i32):
            for t in range(1):
                x[k] = 3
                if c > 0:
                    z[t] = 1
                x[i] = 4
                x[j2] = 3
                x[k] = 3
                y[t] = ti.atomic_add(x[k], 1)
                x[i] = 5

        for i, j2, k in _combos(3):
            x.fill(0)
            k_h(i, j2, k, 1)
            m = [0] * N
            m[k] = 3
            m[i] = 4
            m[j2] = 3
            m[k] = 3
            want_y = m[k]
            m[k] += 1
            m[i] = 5
            _check(y[0], list(x.to_numpy()), want_y, m, f"i={i} j2={j2} k={k}")


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_store_in_predecessor_node():
    # x[i] = 4 is in the node before the load's node and survives to its end,
    # so it reaches the load through the reaching definitions.
    x, y, z = _fields()

    @ti.kernel
    def k_p(i: ti.i32, j2: ti.i32, k: ti.i32, c: ti.i32):
        x[k] = 3
        if c > 0:
            z[0] = 1
        x[i] = 4
        x[j2] = 3
        if c > 0:
            z[1] = 2
        y[0] = x[k]
        x[i] = 5

    for i, j2, k in _combos(3):
        for c in (0, 1):
            x.fill(0)
            k_p(i, j2, k, c)
            want_y, want_x = _base(i, j2, k)
            _check(y[0], list(x.to_numpy()), want_y, want_x, f"i={i} j2={j2} k={k} c={c}")


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_same_node_definition():
    # x[k] = 3 is in the load's node (no if), so the definition is found in
    # the node and every later store is checked.
    x, y, z = _fields()

    @ti.kernel
    def k_a4(i: ti.i32, j2: ti.i32, k: ti.i32):
        x[k] = 3
        x[i] = 4
        x[j2] = 3
        y[0] = x[k]
        x[i] = 5

    for i, j2, k in _combos(3):
        x.fill(0)
        k_a4(i, j2, k)
        want_y, want_x = _base(i, j2, k)
        _check(y[0], list(x.to_numpy()), want_y, want_x, f"i={i} j2={j2} k={k}")


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_store_before_aliasing_load_is_not_dead():
    # Dead store elimination: x[i] = 4 is overwritten by x[i] = 5, but the
    # load of x[k] between them may read it; once in one node, once with the
    # load in the next node.
    x, y, z = _fields()

    @ti.kernel
    def k_d1(i: ti.i32, k: ti.i32):
        x[i] = 4
        y[0] = x[k]
        x[i] = 5

    @ti.kernel
    def k_d2(i: ti.i32, k: ti.i32, c: ti.i32):
        x[i] = 4
        if c > 0:
            z[0] = 1
        y[0] = x[k]
        x[i] = 5

    for i, k in _combos(2):
        for kernel, args in ((k_d1, (i, k)), (k_d2, (i, k, 1)), (k_d2, (i, k, 0))):
            x.fill(1)
            kernel(*args)
            m = [1] * N
            m[i] = 4
            want_y = m[k]
            m[i] = 5
            _check(y[0], list(x.to_numpy()), want_y, m, f"{kernel.__name__} i={i} k={k}")


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_load_inside_loop_with_store_after_it():
    # The value stored after the load in the loop body reaches the load in
    # the next iteration through the back edge.
    x, y, z = _fields()

    @ti.kernel
    def k_g(k: ti.i32, c: ti.i32):
        for _ in range(1):
            x[k] = 3
            for t in range(2):
                if c > 0:
                    y[t] = x[k]
                x[k] = 4 + t

    for k in range(2):
        x.fill(0)
        y.fill(0)
        k_g(k, 1)
        assert list(y.to_numpy())[:2] == [3, 4], f"k={k}"


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_local_vector_with_runtime_indices():
    # The same steps on a local vector: the whole-vector initial store always
    # reaches the load, so nothing is forwarded.
    y = ti.field(ti.i32, N)
    z = ti.field(ti.i32, N)

    @ti.kernel
    def k_v(i: ti.i32, j2: ti.i32, k: ti.i32, c: ti.i32):
        v = ti.Vector([0, 0, 0, 0])
        v[k] = 3
        if c > 0:
            z[0] = 1
        v[i] = 4
        v[j2] = 3
        y[0] = v[k]
        v[i] = 5
        y[1] = v[0] + 10 * v[1] + 100 * v[2] + 1000 * v[3]

    for i, j2, k in _combos(3):
        k_v(i, j2, k, 1)
        want_y, m = _base(i, j2, k)
        assert y[0] == want_y, f"i={i} j2={j2} k={k}"
        assert y[1] == m[0] + 10 * m[1] + 100 * m[2] + 1000 * m[3], f"i={i} j2={j2} k={k}"
