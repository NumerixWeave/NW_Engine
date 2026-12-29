# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Whole-field kernels of a phase-field solver against the operations that replace them."""

import itertools

import numpy as np
import taichi as ti

# diff-REFERENCE-PERCENT-STORAGE: percent of active cells, fields stored alone or fourteen in one cell.
DIFFUSION_ROWS = tuple("-".join(parts) for parts in
                       itertools.product(("diff",), ("fused", "pair"), ("100", "10"), ("alone", "shared")))
# The natural map with a number or a field as upper bound, also without the proximal term, and the kernels of two
# solvers that count invalid entries, one reducing into the field dtype and one into f64.
MAP_ROWS = ("map-number", "map-field", "map-both", "map-count-bulk", "map-count-fibre")
ROWS = DIFFUSION_ROWS + MAP_ROWS


def _active(n, percent):
    """All cells, or the given part of them nearest to a sphere, in row-major order."""
    if percent == 100:
        return np.arange(n**3)
    axis = (np.arange(n) + 0.5) / n - 0.5
    radius = np.sqrt(axis[:, None, None] ** 2 + axis[None, :, None] ** 2 + axis[None, None, :] ** 2)
    distance = np.abs(radius - 0.3).ravel()
    return np.sort(np.argpartition(distance, n**3 * percent // 100)[: n**3 * percent // 100])


def diffusion_case(row, path, n, fp):
    _, kind, percent, storage = row.split("-")
    shape, h, periodic = (n,) * 3, (1.0 / n,) * 3, (True, True, False)
    cells = _active(n, int(percent))
    count = len(cells)
    names = ("y", "x", "q", "mass")
    if storage == "alone":
        y, x, q, mass = (ti.field(fp, shape=count) for _ in names)
        dof_to_cell = ti.field(ti.i32, shape=count)
    else:
        y, x, q, mass, *others = (ti.field(fp) for _ in range(14))
        dof_to_cell = ti.field(ti.i32)
        ti.root.dense(ti.i, count).place(x, *others[:4], mass, *others[4:8], y, *others[8:], q)
        ti.root.dense(ti.i, count).place(dof_to_cell)
    cell_to_dof = ti.field(ti.i32, shape=shape)
    dof_to_cell.from_numpy(cells.astype(np.int32))
    numbers = np.full(n**3, -1, np.int32)
    numbers[cells] = np.arange(count)
    cell_to_dof.from_numpy(numbers.reshape(shape))
    inv_h2 = tuple(1.0 / (s * s) for s in h)

    @ti.kernel
    def reset():
        for d in range(count):
            # From the coordinates, so that neighbours differ along every axis at every grid size.
            f = dof_to_cell[d]
            i, j, k = f // (n * n), (f // n) % n, f % n
            x[d] = ti.cast((i * 37 + j * 73 + k * 151) % 1024 - 512, fp) / 512.0
            q[d] = ti.cast((i * 151 + j * 37 + k * 73) % 1024, fp) / 512.0
            mass[d] = ti.cast((i * 73 + j * 151 + k * 37) % 1024, fp) / 512.0
            y[d] = 0.0

    @ti.func
    def neighbour(i, j, k, a: ti.template(), step: ti.template()):
        c = ti.Vector([i, j, k])
        v = c[a] + step
        out = -1
        if v < 0 or v >= n:
            if ti.static(periodic[a]):
                c[a] = (v + n) % n
                out = cell_to_dof[c]
        else:
            c[a] = v
            out = cell_to_dof[c]
        return out

    @ti.func
    def links(d):
        f = dof_to_cell[d]
        i, j, k = f // (n * n), (f // n) % n, f % n
        total = ti.cast(0.0, fp)
        for a in ti.static(range(3)):
            for step in ti.static((-1, 1)):
                other = neighbour(i, j, k, a, step)
                if other >= 0:
                    total += 0.5 * (q[d] + q[other]) * (x[d] - x[other]) * ti.static(inv_h2[a])
        return total

    @ti.kernel
    def fused():
        for d in range(count):
            y[d] = mass[d] * x[d]
        for d in range(count):
            y[d] += links(d)

    @ti.kernel
    def multiply():
        for d in range(count):
            y[d] = mass[d] * x[d]

    @ti.kernel
    def add_links():
        for d in range(count):
            y[d] += links(d)

    @ti.kernel
    def copy():
        for d in range(count):
            y[d] = x[d] + q[d] + mass[d] + ti.cast(dof_to_cell[d], fp)

    def run():
        if path == "op":
            ti.nw.grid.compact_diffusion_into(y, x, q, cell_to_dof, dof_to_cell, h, periodic=periodic, mass=mass)
        elif path == "copy":
            copy()
        elif kind == "fused":
            fused()
        else:
            multiply()
            add_links()

    volume = {"op": (22, 1), "reference": (24, 2), "copy": (4, 1)}[path]
    return run, reset, lambda: {"y": y.to_numpy()}, count, volume


def natural_map_case(row, path, n, fp):
    kind = row[len("map-"):]
    counted = kind.startswith("count")
    # The number types of the solvers: the scale of the counting kernels, and the scratch of the reductions.
    number = ti.f64 if counted else float
    scratch = fp if kind == "count-bulk" else ti.f64
    count, scale, c, upper = n**3, 0.75, 0.5, 1.0
    x, g, lo = (ti.field(fp, shape=count) for _ in range(3))
    hi = ti.field(fp, shape=count) if kind == "field" or counted else None
    rhs = None if counted else ti.field(fp, shape=count)
    anchor = ti.field(fp, shape=count) if kind == "both" else None
    out = ti.field(scratch, shape=6)
    operands = [f for f in (x, g, lo, hi, rhs, anchor) if f is not None]
    has_hi, has_rhs, has_anchor = hi is not None, rhs is not None, anchor is not None

    @ti.kernel
    def reset():
        for i in range(count):
            for k, f in ti.static(enumerate(operands)):
                f[i] = ti.cast((i % 1024 * 389 + k * 73) % 1024, fp) / 1024.0
            lo[i] = 0.5 * lo[i]
            if ti.static(has_hi):
                hi[i] = 0.5 + 0.5 * hi[i]

    @ti.kernel
    def reference(scale: number, c: float, upper: float):
        for k in ti.static(range(6)):
            out[k] = 0.0
        for i in x:
            r = g[i]
            if ti.static(has_rhs):
                r -= rhs[i]
            top = ti.cast(upper, fp)
            if ti.static(has_hi):
                top = hi[i]
            n = x[i] - ti.min(ti.max(x[i] - r * scale, lo[i]), top)
            ti.atomic_max(out[0], ti.abs(n))
            ti.atomic_add(out[1], n * n)
            if ti.static(counted):
                if not ti.abs(n) < 1e300:
                    ti.atomic_add(out[2], 1.0)
            else:
                ti.atomic_add(out[2], n)
        if ti.static(has_anchor):
            for i in x:
                r = g[i] - rhs[i] - c * (x[i] - anchor[i])
                n = x[i] - ti.min(ti.max(x[i] - r * scale, lo[i]), upper)
                ti.atomic_max(out[3], ti.abs(n))
                ti.atomic_add(out[4], n)

    @ti.kernel
    def copy():
        # The volume of a reduction: every operand is read, nothing is written per entry.
        total = ti.cast(0.0, fp)
        for i in range(count):
            for f in ti.static(operands):
                total += f[i]
        out[0] = total

    def run():
        if path == "op":
            ti.nw.linalg.box_natural_map_into(out, x, g, scale, lo, upper if hi is None else hi, rhs=rhs,
                                              proximal=None if anchor is None else (c, anchor))
        elif path == "copy":
            copy()
        else:
            reference(scale, c, upper)

    # Slot 2 is the sum or a count in the references, slot 4 a plain sum: only the maxima are comparable
    # everywhere, the first sum of squares too.
    def outputs():
        values = out.to_numpy()
        return {"max": values[:1], "sum": values[1:2], "second max": values[3:4] if kind == "both" else values[:1]}

    reads = len(operands) + (4 if kind == "both" and path == "reference" else 0)
    return run, reset, outputs, count, (reads, 0)


def make_case(row, path, n, fp):
    if row in MAP_ROWS:
        return natural_map_case(row, path, n, fp)
    return diffusion_case(row, path, n, fp)
