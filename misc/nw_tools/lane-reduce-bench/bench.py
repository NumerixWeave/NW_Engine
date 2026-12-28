# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Warm packed lane reductions, separate dots and equal-payload copies."""

import argparse
import itertools
import math
import time

import numpy as np
import taichi as ti


def timed(fn, repeats):
    fn()
    ti.sync()
    start = time.perf_counter_ns()
    for _ in range(repeats):
        fn()
    ti.sync()
    return (time.perf_counter_ns() - start) / (1000 * repeats)


def case(arch, k, n, dt, components, repeats, consumer):
    dtype = ti.f32 if dt == np.float32 else ti.f64
    rng = np.random.default_rng(123)

    def field(shape):
        if components == 1:
            return ti.field(dtype, shape=shape)
        return ti.Vector.field(components, dtype, shape=shape)

    packed = field((101, n))
    result_type = ti.f64 if consumer else dtype
    out = ti.ndarray(result_type, shape=k + int(consumer))
    mask = ti.field(ti.i32, shape=n) if consumer else None
    owned = rng.integers(0, 2, size=n, dtype=np.int32) if consumer else None
    rows = [field(n) for _ in range(k)]
    scalars = [ti.field(result_type, shape=()) for _ in range(k + int(consumer))]
    y = field(n)
    src = ti.ndarray(dtype, shape=(k + 1, n * components))
    dst = ti.ndarray(dtype, shape=(k + 1, n * components))
    if consumer:
        mask.from_numpy(owned)
    src.fill(1)
    shape = (n,) if components == 1 else (n, components)
    host = rng.random((101,) + shape, dtype=dt)
    host *= 2
    np.floor(host, out=host)
    host -= 0.5
    shared = np.floor(rng.random(shape, dtype=dt) * 2) - dt(0.5)
    packed.from_numpy(host)
    y.from_numpy(shared)
    for row, data in zip(rows, host):
        row.from_numpy(data)

    @ti.kernel
    def copy_bytes(a: ti.types.ndarray(), b: ti.types.ndarray()):
        for i, j in a:
            b[i, j] = a[i, j]

    def lanes():
        ti.nw.linalg.reduce_lanes_into(out, packed, y, lanes=k, mask=mask, y_norm=consumer)

    def dots():
        for scalar, row in zip(scalars, rows):
            ti.nw.linalg.dot_into(scalar, row, y, mask=mask)
        if consumer:
            ti.nw.linalg.dot_into(scalars[-1], y, y, mask=mask)

    times = [timed(fn, repeats) for fn in (lanes, dots, lambda: copy_bytes(src, dst))]
    lanes()
    first = out.to_numpy()
    for _ in range(100):
        lanes()
        if out.to_numpy().tobytes() != first.tobytes():
            raise AssertionError("lane bits changed")
    shared64 = shared.astype(np.float64)
    if consumer:
        shared64 *= owned[:, None]
    for i in range(k + int(consumer)):
        row = shared if i == k else host[i]
        ref = math.fsum((row.astype(np.float64) * shared64).ravel())
        if float(first[i]) != ref:
            raise AssertionError((i, first[i], ref))
    if not consumer and components == 1:
        for op in ("min", "max"):
            def extrema(op=op):
                ti.nw.linalg.reduce_lanes_into(out, packed, op=op, lanes=k)

            elapsed = timed(extrema, repeats)
            expected = getattr(np, op)(host[:k], axis=1)
            np.testing.assert_array_equal(out.to_numpy(), expected)
            print(arch, dt.__name__, components, op, n, k, elapsed, "-", "-", "PASS", flush=True)
    return times


def rank_case(arch, dtype, ranks, lanes, repeats):
    rows = ti.ndarray(dtype, shape=ranks * lanes)
    out = ti.ndarray(dtype, shape=lanes)
    local = ti.ndarray(dtype, shape=(lanes, 128))
    rows.fill(1)
    local.fill(1)

    def fold():
        ti.nw.linalg.fold_ranks_into(out, rows, ranks=ranks, lanes=lanes)

    def combined():
        ti.nw.linalg.reduce_lanes_into(rows, local, lanes=lanes)
        fold()

    for label, fn, expected in (("fold", fold, ranks), ("reduce+fold", combined, ranks + 127)):
        elapsed = timed(fn, repeats)
        np.testing.assert_array_equal(out.to_numpy(), expected)
        print(arch, dtype, 1, f"{label}-R{ranks}", 128, lanes, elapsed, "-", "-", "PASS", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["cpu", "cuda", "both"], default="both")
    parser.add_argument("--gib", type=float, default=4)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    arches = ["cpu", "cuda"] if args.arch == "both" else [args.arch]
    print("arch dtype components mode N lanes lanes_us dots_us copy_us checks")
    for arch in arches:
        ti.init(arch=getattr(ti, arch), enable_fallback=False)
        try:
            for dtype, ranks, lanes in itertools.product((ti.f32, ti.f64), (2, 8), (1, 32, 128)):
                rank_case(arch, dtype, ranks, lanes, args.repeats)
        finally:
            ti.reset()
    for arch, dt, components, consumer, n, k in itertools.product(
        arches, [np.float32, np.float64], [1, 3], [False, True], [1000, 100000, 1000000, 10000000], [2, 8, 32, 101]
    ):
        if consumer and (dt != np.float32 or components != 3):
            continue
        label = (arch, dt.__name__, components, "masked-f64-norm" if consumer else "plain", n, k)
        if 101 * n * components > 2**31 - 2**24:
            print(*label, "SKIP index limit")
            continue
        if ((206 + 3 * k) * np.dtype(dt).itemsize + 32) * n * components > args.gib * 2**30:
            print(*label, "SKIP memory")
            continue
        ti.init(arch=getattr(ti, arch), enable_fallback=False)
        try:
            print(*label, *case(arch, k, n, dt, components, args.repeats, consumer), "PASS", flush=True)
        finally:
            ti.reset()


if __name__ == "__main__":
    main()
