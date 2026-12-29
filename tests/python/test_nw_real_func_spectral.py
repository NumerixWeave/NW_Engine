# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""``ti.nw.spectral`` eigenvalue functions and single constructs inside a ``ti.real_func``.

A ``ti.func`` called in a real function is compiled into that real function,
with its branches, loops and local arrays. So ``sym_eig3``, ``sym_eigvals3``,
``principal_values`` and ``sym_expm`` work there with every method, and
``sym_eig3`` also as a native statement (``native=True``). So do the
constructs they are made of: an ``if`` over matrix values, a local array
indexed at run time, selects, native tensor operations, runtime calls
(``acos``, ``cos``) and nested ``ti.func`` calls that return matrices. The
other cases are properties of the real function itself: an early return from a
branch, a callee shared by two real functions, and recursion with a local that
is read after the recursive call.

Every case evaluates one body twice, inlined in a kernel and through a
``ti.real_func``, and compares the results. A case runs in a fresh Python
process, so a case that ends its process fails one test with the exit status
(negative: the signal number) and the suite goes on.

This file is also the program of those processes. One case alone, for a
debugger (the last pass printed with TI_PRINT_IR=1 is the last one completed):

    python tests/python/test_nw_real_func_spectral.py CASE f32|f64 cpu|cuda
"""

import faulthandler
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import taichi as ti

_METHODS = ("closed_form_tight", "closed_form", "hybrid", "jacobi")


def _eig_case(method, native=False):
    def case(dt):
        @ti.func
        def body(A):
            r = ti.nw.spectral.sym_eig3(A, method=method, native=native)
            e = r.evals
            v = r.evecs
            return ti.Vector(
                [
                    e[0],
                    e[1],
                    e[2],
                    ti.cast(r.status, dt),
                    v[0, 0],
                    v[0, 1],
                    v[0, 2],
                    v[1, 0],
                    v[1, 1],
                    v[1, 2],
                    v[2, 0],
                    v[2, 1],
                    v[2, 2],
                ],
                dt=dt,
            )

        return body, 13

    return case


def _eigvals_case(method):
    def case(dt):
        @ti.func
        def body(A):
            evals, status = ti.nw.spectral.sym_eigvals3(A, method=method)
            return ti.Vector([evals[0], evals[1], evals[2], ti.cast(status, dt)], dt=dt)

        return body, 4

    return case


def _principal_values_case(method):
    def case(dt):
        @ti.func
        def body(A):
            return ti.nw.spectral.principal_values(A, method=method)

        return body, 3

    return case


def _expm_case(method):
    def case(dt):
        @ti.func
        def body(A):
            E = ti.nw.spectral.sym_expm(A, method=method)
            return ti.Vector([E[0, 0], E[0, 1], E[0, 2], E[1, 1], E[1, 2], E[2, 2]], dt=dt)

        return body, 6

    return case


def _branch_scalar(dt):
    """An ``if`` without ``else`` that reassigns an outer scalar."""

    @ti.func
    def body(A):
        c = A[0, 0]
        if A[0, 1] > A[0, 2]:
            c = A[1, 1] * A[0, 1]
        return ti.Vector([c, A[1, 1], A[2, 2]], dt=dt)

    return body, 3


def _branch_local(dt):
    """Scalars declared inside both branches, read by an assignment to an outer scalar."""

    @ti.func
    def body(A):
        c = A[0, 0]
        if A[0, 1] > A[0, 2]:
            t = A[1, 1] + A[0, 1]
            s = t * t + A[2, 2]
            c = s * t
        else:
            t = A[2, 2] - A[0, 2]
            s = t * t + A[1, 1]
            c = s - t
        return ti.Vector([c, A[1, 1], A[2, 2]], dt=dt)

    return body, 3


def _branch_matrix(dt):
    """Both branches assign a whole outer vector."""

    @ti.func
    def body(A):
        u = ti.Vector([0.0, 0.0, 0.0], dt=dt)
        if A[0, 1] > A[0, 2]:
            u = ti.Vector([-A[0, 2], 0.0, A[0, 0]], dt=dt)
        else:
            u = ti.Vector([0.0, A[0, 2], -A[0, 1]], dt=dt)
        return u * A[2, 2]

    return body, 3


def _branch_nested(dt):
    """Nested ``if``s with branch locals that assign an outer vector, the shape of the 2x2 eigenvector choice."""

    @ti.func
    def body(A):
        u = ti.Vector([A[0, 0], A[0, 1], A[0, 2]], dt=dt)
        v = ti.Vector([A[1, 0], A[1, 1], A[1, 2]], dt=dt)
        low = u
        if A[0, 0] >= A[1, 1]:
            if ti.max(A[0, 0], A[0, 1]) > 0.0:
                if A[0, 1] >= A[0, 2]:
                    t = A[0, 1] / A[0, 0]
                    s = 1.0 / ti.sqrt(1.0 + t * t)
                    low = (t * s) * u - s * v
                else:
                    t = A[0, 2] / A[0, 0]
                    s = 1.0 / ti.sqrt(1.0 + t * t)
                    low = s * u - (t * s) * v
        else:
            if ti.max(A[1, 1], A[0, 1]) > 0.0:
                t = A[0, 1] / A[1, 1]
                s = 1.0 / ti.sqrt(1.0 + t * t)
                low = s * v - (t * s) * u
        return low

    return body, 3


def _branch_unused(dt):
    """Both branches compute only values that nothing reads."""

    @ti.func
    def body(A):
        unused = A[0, 0]
        if A[0, 1] > A[0, 2]:
            t = A[1, 1] * 2.0
            unused = t + A[2, 2]
        else:
            t = A[2, 2] * 3.0
            unused = t - A[1, 1]
        return ti.Vector([A[0, 0], A[1, 1], A[2, 2]], dt=dt)

    return body, 3


def _nested_func_matrix(dt):
    """A ``ti.func`` that returns a vector and a matrix, called in the body. No branch."""

    @ti.func
    def inner(A):
        return ti.Vector([A[0, 0], A[1, 1], A[2, 2]], dt=dt), A @ A

    @ti.func
    def body(A):
        d, B = inner(A)
        return d + ti.Vector([B[0, 1], B[1, 2], B[0, 2]], dt=dt)

    return body, 3


def _select_chain(dt):
    """Nested selects. No branch."""

    @ti.func
    def body(A):
        a = ti.select(A[0, 1] > A[0, 2], A[0, 0], ti.select(A[1, 2] > 0.0, A[1, 1], A[2, 2]))
        b = ti.select(a > A[1, 1], a, A[1, 1])
        return ti.Vector([a, b, a - b], dt=dt)

    return body, 3


def _runtime_calls(dt):
    """``acos`` and ``cos``. No branch."""

    @ti.func
    def body(A):
        h = ti.max(-1.0, ti.min(1.0, 0.3 * A[0, 1]))
        angle = ti.acos(h) / 3.0
        return ti.Vector([angle, ti.cos(angle), ti.cos(angle + 2.0)], dt=dt)

    return body, 3


def _local_array(dt):
    """A local vector written and read at indices known only at run time."""

    @ti.func
    def body(A):
        a = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dt=dt)
        for k in range(6):
            a[k] = A[k // 2, k % 3] * (k + 1)
        total = a[0]
        for k in range(6):
            total = total * 0.5 + a[(k * 5) % 6]
        return ti.Vector([total, a[2], a[5]], dt=dt)

    return body, 3


def _native_tensor_op(dt):
    """Native tensor operations: one with several results, and one that takes them."""

    @ti.func
    def body(A):
        factor = ti.nw.solvers.lu_factor(A)
        return ti.nw.solvers.lu_solve(factor, ti.Vector([1.0, 2.0, 3.0], dt=dt))

    return body, 3


def _early_return(dt):
    """A scalar real function that returns from inside a branch."""

    @ti.real_func
    def pick(x: dt, y: dt) -> dt:
        if x > y:
            t = x - y
            return t * t
        return x + y

    @ti.func
    def outlined(A):
        return ti.Vector([pick(A[0, 1], A[0, 2]), A[1, 1], A[2, 2]], dt=dt)

    @ti.func
    def inlined(A):
        x = A[0, 1]
        y = A[0, 2]
        return ti.Vector([ti.select(x > y, (x - y) * (x - y), x + y), A[1, 1], A[2, 2]], dt=dt)

    return outlined, inlined, 3


def _shared_callee(dt):
    """Two real functions that call a third one, whose branches compute only unused values."""

    def build(decorate):
        def leaf(x: dt, y: dt) -> dt:
            unused = x
            if x > y:
                t = x * 2.0
                unused = t + y
            else:
                t = y * 3.0
                unused = t - x
            return x + y

        leaf = decorate(leaf)

        def middle(x: dt, y: dt) -> dt:
            c = x
            if y > 0.0:
                c = leaf(x, y) * 0.5
            return c + leaf(y, x)

        middle = decorate(middle)

        def top(x: dt, y: dt) -> dt:
            return leaf(x, y) - middle(y, x)

        top = decorate(top)

        @ti.func
        def body(A):
            return ti.Vector([top(A[0, 1], A[0, 2]), A[1, 1], A[2, 2]], dt=dt)

        return body

    return build(ti.real_func), build(ti.func), 3


def _recursion(dt):
    """A recursive real function with a local that is set before and read after the recursive call."""

    @ti.real_func
    def chain(n: ti.i32, x: dt) -> dt:
        if n <= 0:
            return x
        kept = x * n
        if x > 0.0:
            kept = kept + 1.0
        rest = chain(n - 1, x)
        return rest + kept

    @ti.func
    def outlined(A):
        return ti.Vector([chain(5, A[0, 1]), A[1, 1], A[2, 2]], dt=dt)

    @ti.func
    def inlined(A):
        x = A[0, 1]
        total = x
        for n in ti.static(range(1, 6)):
            total += x * n + ti.select(x > 0.0, 1.0, 0.0)
        return ti.Vector([total, A[1, 1], A[2, 2]], dt=dt)

    return outlined, inlined, 3


# A case is a function of the dtype. It returns either (body, size), where the
# body is then wrapped in a real function, or (outlined, inlined, size), where
# the first body calls real functions of its own.
_FUNCTIONS = {
    "sym_eig3": _eig_case,
    "sym_eigvals3": _eigvals_case,
    "principal_values": _principal_values_case,
    "sym_expm": _expm_case,
}
_INLINE = {f"{name}_{method}": build(method) for name, build in _FUNCTIONS.items() for method in _METHODS}
_NATIVE = {f"sym_eig3_{method}_native": _eig_case(method, native=True) for method in _METHODS}
_CONSTRUCTS = {
    "branch_scalar": _branch_scalar,
    "branch_local": _branch_local,
    "branch_matrix": _branch_matrix,
    "branch_nested": _branch_nested,
    "branch_unused": _branch_unused,
    "nested_func_matrix": _nested_func_matrix,
    "select_chain": _select_chain,
    "runtime_calls": _runtime_calls,
    "local_array": _local_array,
    "native_tensor_op": _native_tensor_op,
    "early_return": _early_return,
    "shared_callee": _shared_callee,
    "recursion": _recursion,
}
_CASES = {**_INLINE, **_NATIVE, **_CONSTRUCTS}


def _matrices():
    """Symmetric 3x3 matrices: eight with separated eigenvalues, 2 I and zero."""
    rng = np.random.default_rng(217)
    out = []
    for _ in range(8):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        a = q @ np.diag([1.0, 2.0, 3.5]) @ q.T
        out.append(0.5 * (a + a.T))
    return np.stack(out + [2.0 * np.eye(3), np.zeros((3, 3))])


def _comparable(values):
    """Eigenvectors as ``v v^T`` per column, which does not depend on their sign; other results unchanged."""
    if values.shape[1] != 13:
        return values
    v = values[:, 4:].reshape(-1, 3, 3)
    outer = np.einsum("nik,njk->nkij", v, v).reshape(len(values), -1)
    return np.concatenate([values[:, :4], outer], axis=1)


def _run_case(name, dtype, arch):
    dt = {"f32": ti.f32, "f64": ti.f64}[dtype]
    ti.init(
        arch={"cpu": ti.cpu, "cuda": ti.cuda}[arch],
        default_fp=dt,
        enable_fallback=False,
        offline_cache=False,
    )
    # After ti.init, which installs signal handlers of its own.
    faulthandler.enable()

    bodies = _CASES[name](dt)
    size = bodies[-1]
    inlined = bodies[-2]
    if len(bodies) == 3:
        outlined = bodies[0]
    else:
        mat3 = ti.types.matrix(3, 3, dt)
        result = ti.types.vector(size, dt)

        @ti.real_func
        def outlined(A: mat3) -> result:
            return inlined(A)

    matrices = _matrices()
    a = ti.Matrix.field(3, 3, dt, shape=len(matrices))
    expected = ti.Vector.field(size, dt, shape=len(matrices))
    actual = ti.Vector.field(size, dt, shape=len(matrices))
    a.from_numpy(matrices.astype(np.float32 if dtype == "f32" else np.float64))

    @ti.kernel
    def run_inlined():
        for i in a:
            expected[i] = inlined(a[i])

    @ti.kernel
    def run_outlined():
        for i in a:
            actual[i] = outlined(a[i])

    run_inlined()
    want = _comparable(expected.to_numpy())
    assert np.isfinite(want).all() and np.abs(want).max() > 0.0
    print("inlined done", flush=True)
    run_outlined()
    got = _comparable(actual.to_numpy())
    print("real function done", flush=True)
    tolerance = 2e-4 if dtype == "f32" else 1e-11
    np.testing.assert_allclose(got, want, rtol=tolerance, atol=tolerance)
    ti.reset()


def _check(name, dtype, arch):
    from tests import test_utils  # not importable when this file is the program

    if {"cpu": ti.cpu, "cuda": ti.cuda}[arch] not in test_utils.expected_archs():
        pytest.skip(f"{arch} not available")
    env = dict(os.environ)
    for variable in ("TI_ARCH", "TI_DEFAULT_FP", "TI_OFFLINE_CACHE", "TI_ENABLE_FALLBACK"):
        env.pop(variable, None)
    # Freed memory is overwritten (glibc, macOS), so that reading a freed
    # statement ends the process instead of depending on what reuses it.
    env["MALLOC_PERTURB_"] = "165"
    env["MallocScribble"] = "1"
    result = subprocess.run(
        [sys.executable, str(pathlib.Path(__file__).resolve()), name, dtype, arch],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert result.returncode == 0, f"{name} exit status {result.returncode}\n{result.stdout}{result.stderr}"


@pytest.mark.parametrize("arch", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", ["f32", "f64"])
@pytest.mark.parametrize("case", sorted(_INLINE))
def test_eigen_methods_in_real_func(case, dtype, arch):
    _check(case, dtype, arch)


@pytest.mark.parametrize("arch", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", ["f32", "f64"])
@pytest.mark.parametrize("case", sorted(_NATIVE))
def test_sym_eig3_native_in_real_func(case, dtype, arch):
    """Every method, the closed forms included, as a native statement inside a real function:
    the results of the same statement inlined in a kernel."""
    _check(case, dtype, arch)


@pytest.mark.parametrize("arch", ["cpu", "cuda"])
@pytest.mark.parametrize("construct", sorted(_CONSTRUCTS))
def test_construct_in_real_func(construct, arch):
    _check(construct, "f64", arch)


if __name__ == "__main__":
    _run_case(*sys.argv[1:])
