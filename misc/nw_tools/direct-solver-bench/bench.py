# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Synchronous fixed-pattern solver timings in milliseconds."""

import argparse
import csv
import os
import sys
from contextlib import ExitStack
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import taichi as ti
from taichi.nw import _direct


def matrix(grid):
    """Three displacements per node with axial and transverse spring stiffness."""
    n = 3 * int(np.prod(grid))
    stiffness = sp.eye(n, format="csr") * 0.1
    for axis, length in enumerate(grid):
        diff = sp.diags([-1., 1.], [0, 1], shape=(length - 1, length))
        laplacian = diff.T @ diff
        operator = sp.eye(1)
        for i, size in enumerate(grid):
            operator = sp.kron(operator, laplacian if i == axis else sp.eye(size), format="csr")
        direction = np.eye(3)[axis] + 0.1
        block = np.outer(direction, direction) + 0.2 * np.eye(3)
        stiffness += sp.kron(operator, block, format="csr")
    # Shift six coordinates beyond the spectral radius. The remaining
    # principal submatrix stays positive definite.
    shift = np.zeros(n)
    shift[n // 2:n // 2 + 6] = 2 * abs(stiffness).sum(axis=1).max()
    a = (stiffness - sp.diags(shift)).tocsr()
    a.sort_indices()
    return a


def array(data, dtype=ti.f64):
    result = ti.ndarray(dtype, data.shape)
    result.from_numpy(data)
    return result


def checked(call, *args):
    status = call(*args)
    if status:
        raise RuntimeError(f"{call.__name__} returned {status}: {call.__self__.diagnostics()}")


def timed(count, call, *args):
    samples = []
    for _ in range(count):
        ti.sync()
        start = perf_counter()
        checked(call, *args)
        ti.sync()
        samples.append(perf_counter() - start)
    return median(samples)


def breakdown(solver, b, x, count):
    """Instrument a separate pass so internal waits do not inflate solve totals."""
    backend = solver._backend
    samples = []

    def hook(owner, name, label):
        original = getattr(owner, name)

        def measured(*args):
            nonlocal start
            ti.sync()
            now = perf_counter()
            parts[label] = now - start
            start = now
            return original(*args)

        stack.enter_context(patch.object(owner, name, measured))

    with ExitStack() as stack:
        hook(backend, "solve", "validate")
        if solver._cuda:
            hook(backend, "_execute", "descriptors")
        hook(_direct, "_residual", "library")
        hook(_direct, "_read_norms", "residual")
        for _ in range(count):
            parts = {}
            ti.sync()
            start = perf_counter()
            checked(solver.solve, b, x)
            ti.sync()
            parts["read_finish"] = perf_counter() - start
            samples.append(parts)
    return {name: median(row[name] for row in samples) for name in samples[0]}


def run(a, kind, check, count):
    n = a.shape[0]
    ptr = array(a.indptr.astype(np.int32), ti.i32)
    cols = array(a.indices.astype(np.int32), ti.i32)
    values = array(a.data)
    b = array(np.random.default_rng(2026).standard_normal(n))
    x = array(np.zeros(n))
    with ti.nw.sparse.DirectSolver(ptr, cols, n=n, matrix_type=kind, check=check) as solver:
        phases = (solver.analyse, solver.factorise, solver.refactorise)
        for phase in phases:
            checked(phase, values)
        checked(solver.solve, b, x)
        times = {phase.__name__: timed(count, phase, values) for phase in phases}
        times["solve"] = timed(count, solver.solve, b, x)
        first = x.to_numpy().tobytes()
        checked(solver.solve, b, x)
        equal = first == x.to_numpy().tobytes()
        diag = solver.diagnostics()
        times.update(breakdown(solver, b, x, count))
        # Isolate the cost of staging the norms through an external array.
        with patch.object(_direct, "_read_norms", lambda norms: tuple(map(float, norms.to_numpy()))):
            checked(solver.solve, b, x)
            times["solve_numpy"] = timed(count, solver.solve, b, x)
        return dict(n=n, nnz=a.nnz, backend=diag["backend"], kind=kind, check=check,
                    repeats=count, bitwise_equal=equal, eta=diag["eta"],
                    **{name: f"{seconds * 1000:.6f}" for name, seconds in times.items()})


def grid_shape(value):
    grid = tuple(map(int, value.lower().split("x")))
    if len(grid) != 3 or min(grid) < 2:
        raise argparse.ArgumentTypeError("Use NxMxK with each dimension at least 2")
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", type=grid_shape, nargs="+", default=[(11, 11, 12), (24, 24, 24)])
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    writer = csv.DictWriter(sys.stdout, fieldnames=[
        "n", "nnz", "backend", "kind", "check", "repeats", "bitwise_equal", "eta",
        "analyse", "factorise", "refactorise", "solve", "validate", "descriptors",
        "library", "residual", "read_finish", "solve_numpy",
    ])
    writer.writeheader()
    for arch in (ti.cpu, ti.cuda):
        if arch == ti.cuda and not os.getenv("TI_CUDSS_LIBRARY"):
            print("Skipping CUDA rows because TI_CUDSS_LIBRARY is unset", file=sys.stderr)
            continue
        ti.init(arch=arch, enable_fallback=False, fast_math=False)
        try:
            for grid in args.grids:
                a = matrix(grid)
                for kind in ("symmetric", "general"):
                    for check in (True, False):
                        writer.writerow(run(a, kind, check, args.repeats))
                        sys.stdout.flush()
        finally:
            ti.reset()


if __name__ == "__main__":
    main()
