# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Synthetic tensor caller: a chain of N call sites per point, in several kernel layouts.

One site takes a state (A, C) to the next state. A is a symmetric positive
definite 3x3 matrix and C a fourth-order tensor in 9x9 storage. The site uses
only ti.nw operations: a symmetric eigen-decomposition, the matrix logarithm
and its full derivative (a 9x9 tensor), a fourth-order composition, a push on
two legs (tensor4_mode2) and a fourth-order apply. The result is rescaled so
that A stays positive definite and both stay of order one at any chain length.

Site k uses the weight W[k], so the sites of one chain are different code,
as the stages of a real caller are.
"""
import numpy as np

FLOOR = 1e-12
VARIANTS = ("single", "staged", "staged2", "loop", "func-real")


def weights(n):
    return [0.10 + 0.01 * k for k in range(n)]


def inputs(points, np_dtype):
    """Deterministic input state: A = I + a small symmetric part, C = I + a small full part."""
    rng = np.random.default_rng(190)
    g = rng.normal(size=(points, 3, 3))
    a = np.eye(3) + 0.05 * (g + g.transpose(0, 2, 1))
    c = np.eye(9) + 0.05 * rng.normal(size=(points, 9, 9))
    return a.astype(np_dtype), c.astype(np_dtype)


def build(ti, variant, n, points, dt, method):
    """Fields and kernels of one variant.

    Returns (stages, out_a, out_c, n_kernels): `stages` is the list of
    (name, callable) launched in order by one run of the caller; the output
    state is read from the fields out_a and out_c.
    """
    sp, tn = ti.nw.spectral, ti.nw.tensors
    M3 = ti.types.matrix(3, 3, dt)
    T4 = ti.types.matrix(9, 9, dt)
    W = weights(n)

    def pair():
        return ti.Matrix.field(3, 3, dt, shape=points), ti.Matrix.field(9, 9, dt, shape=points)

    @ti.func
    def site(A, C, w):
        r = sp.sym_eig3(A, method=method)
        L = sp.spd_log(r, FLOOR)
        D = sp.dlog_full(r, FLOOR)
        E = tn.tensor4_compose(C, D)
        P = tn.tensor4_mode2(E, A, A)
        S = tn.tensor4_apply(P, L)
        Y = 0.5 * (S + S.transpose())
        A1 = ti.Matrix.identity(dt, 3) + (w / (1.0 + Y.norm())) * Y
        C1 = ti.Matrix.identity(dt, 9) + (w / (1.0 + P.norm())) * P
        return A1, C1

    def chain_kernel(src, dst, lo, hi):
        """One kernel that runs sites lo..hi-1 inline, reading src and writing dst."""
        a0, c0 = src
        a1, c1 = dst

        def k():
            for i in a0:
                A = a0[i]
                C = c0[i]
                for s in ti.static(range(lo, hi)):
                    A, C = site(A, C, W[s])
                a1[i] = A
                c1[i] = C

        k.__name__ = f"chain_{lo}_{hi}"
        return ti.kernel(k)

    x0 = pair()
    a_np, c_np = inputs(points, np.float64 if dt == ti.f64 else np.float32)
    x0[0].from_numpy(a_np)
    x0[1].from_numpy(c_np)

    if variant == "single":
        out = pair()
        k = chain_kernel(x0, out, 0, n)
        return [(k.__name__, k)], out[0], out[1], 1

    if variant in ("staged", "staged2"):
        # Stage j reads the output fields of stage j-1. Two buffers alternate, so
        # the memory does not grow with the number of stages.
        group = 1 if variant == "staged" else 2
        if n % group:
            raise ValueError(f"{variant} needs a multiple of {group} sites")
        bufs = (pair(), pair())
        stages = []
        src = x0
        for j, lo in enumerate(range(0, n, group)):
            dst = bufs[j % 2]
            k = chain_kernel(src, dst, lo, lo + group)
            stages.append((k.__name__, k))
            src = dst
        return stages, src[0], src[1], len(stages)

    if variant == "loop":
        # One compiled stage kernel, launched N times in place with the site's
        # weight as a run-time argument, after a copy of the input.
        b_a, b_c = pair()
        a0, c0 = x0

        @ti.kernel
        def copy_in():
            for i in a0:
                b_a[i] = a0[i]
                b_c[i] = c0[i]

        @ti.kernel
        def step(w: dt):
            for i in b_a:
                A, C = site(b_a[i], b_c[i], w)
                b_a[i] = A
                b_c[i] = C

        stages = [("copy_in", copy_in)] + [(f"step_{s}", (lambda w=w: step(w))) for s, w in enumerate(W)]
        return stages, b_a, b_c, 2

    if variant == "func-real":
        # One kernel with N calls of one non-inlined function.
        St = ti.types.struct(a=M3, c=T4)
        out = pair()
        a0, c0 = x0
        a1, c1 = out

        @ti.real_func
        def site_rf(A: M3, C: T4, w: dt) -> St:
            A1, C1 = site(A, C, w)
            return St(a=A1, c=C1)

        @ti.kernel
        def chain_real():
            for i in a0:
                A = a0[i]
                C = c0[i]
                for s in ti.static(range(n)):
                    r = site_rf(A, C, W[s])
                    A = r.a
                    C = r.c
                a1[i] = A
                c1[i] = C

        return [("chain_real", chain_real)], a1, c1, 1

    raise ValueError(f"unknown variant {variant}")
