# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Fourier-bin kernels: hand-written solver formulas, the ti.nw operations and copies of equal volume."""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback
import types

import numpy as np
import taichi as ti

import field_bench
import green_bench

ROWS = ("fill-fourier", "fill-forward", "fill-rotated", "lap", "grad", "div", "grad-full", "div-full",
        "green", "green-full", "sym") + green_bench.ROWS + field_bench.ROWS
PATHS = ("reference", "op", "copy")
# Outputs are compared up to this grid size; larger ones are timed only.
COMPARED_GRID = 96
# These rows must agree to this many eps of the largest output. The references of the others lose more digits
# next to a zero of their symbol, and sums over a grid add rounding in no fixed order.
CHECKED_ROWS = green_bench.ROWS + field_bench.ROWS
TOLERANCE = 2.0**10


def paths(row):
    return PATHS + ("op-symbol",) if row in ("green", "green-full", "sym") else PATHS


def zero_floor(fp, h):
    """The floor on |d|^2 below which the reference drops a mode."""
    eps = float(np.finfo(np.float32 if fp == ti.f32 else np.float64).eps)
    return max(1e-14, (64 * eps * 2 / min(h)) ** 2)


def direct_symbol(fp, shape, h, scheme, nyquist="component"):
    """The symbol through the wavenumber q = 2 pi w / (N h) and the library sine. Needs default_fp = fp."""
    two_pi = 2.0 * math.pi
    pinned = nyquist != "native"
    plane = nyquist == "plane"
    hx, hy, hz = h
    vec3 = ti.types.vector(3, fp)

    @ti.func
    def wavenumber(k, n: ti.template()):
        half = ti.static(n // 2)
        q = ti.cast(k, fp)
        if k > half:
            q = ti.cast(k - n, fp)
        if ti.static(n % 2 == 0 and pinned):
            if k == half:
                q = ti.cast(0.0, fp)
        return q

    @ti.func
    def symbol(k):
        nx, ny, nz = ti.static(shape[0], shape[1], shape[2])
        q = vec3(two_pi * wavenumber(k[0], nx) / (nx * hx), two_pi * wavenumber(k[1], ny) / (ny * hy),
                 two_pi * wavenumber(k[2], nz) / (nz * hz))
        if ti.static(plane):
            on_plane = 0
            for a in ti.static(range(3)):
                if ti.static(shape[a] % 2 == 0):
                    if k[a] == shape[a] // 2:
                        on_plane = 1
            q = q * (1.0 - ti.cast(on_plane, fp))
        re = vec3(0.0)
        im = q
        if ti.static(scheme == "central" or scheme == "forward"):
            im = vec3(ti.sin(q[0] * hx) / hx, ti.sin(q[1] * hy) / hy, ti.sin(q[2] * hz) / hz)
        if ti.static(scheme == "forward"):
            re = vec3((ti.cos(q[0] * hx) - 1.0) / hx, (ti.cos(q[1] * hy) - 1.0) / hy, (ti.cos(q[2] * hz) - 1.0) / hz)
        if ti.static(scheme == "rotated"):
            p1, p2, p3 = q[0] * hx, q[1] * hy, q[2] * hz
            half_sum = (p1 + p2 + p3) / 2.0
            amplitude = vec3(
                2.0 * ti.sin(p1 / 2.0) * ti.cos(p2 / 2.0) * ti.cos(p3 / 2.0) / hx,
                2.0 * ti.cos(p1 / 2.0) * ti.sin(p2 / 2.0) * ti.cos(p3 / 2.0) / hy,
                2.0 * ti.cos(p1 / 2.0) * ti.cos(p2 / 2.0) * ti.sin(p3 / 2.0) / hz,
            )
            re = -amplitude * ti.sin(half_sum)
            im = amplitude * ti.cos(half_sum)
        return re, im

    return symbol


def mode_references(fp):
    """Gradient, adjoint and the two projectors as loops over components. Needs default_fp = fp."""
    vec3 = ti.types.vector(3, fp)

    @ti.func
    def gradient(x_re, x_im, d_re, d_im):
        return x_re * d_re - x_im * d_im, x_re * d_im + x_im * d_re

    @ti.func
    def adjoint(f_re, f_im, d_re, d_im):
        c_im = -d_im
        re, im = ti.cast(0.0, fp), ti.cast(0.0, fp)
        for a in ti.static(range(3)):
            re += f_re[a] * d_re[a] - f_im[a] * c_im[a]
            im += f_re[a] * c_im[a] + f_im[a] * d_re[a]
        return re, im

    @ti.func
    def project(B_re, B_im, d_re, d_im, r):
        T_re, T_im = ti.Matrix.zero(fp, 3, 3), ti.Matrix.zero(fp, 3, 3)
        v_re, v_im = vec3(0.0), vec3(0.0)
        for i in ti.static(range(3)):
            sum_re, sum_im = ti.cast(0.0, fp), ti.cast(0.0, fp)
            for l in ti.static(range(3)):
                sum_re += d_re[l] * B_re[i, l] + d_im[l] * B_im[i, l]
                sum_im += d_re[l] * B_im[i, l] - d_im[l] * B_re[i, l]
            v_re[i], v_im[i] = sum_re, sum_im
        for i, j in ti.static(ti.ndrange(3, 3)):
            T_re[i, j] = d_re[j] * r * v_re[i] - d_im[j] * r * v_im[i]
            T_im[i, j] = d_re[j] * r * v_im[i] + d_im[j] * r * v_re[i]
        return T_re, T_im

    @ti.func
    def project_sym(B_re, B_im, d_re, d_im, r):
        T_re, T_im = ti.Matrix.zero(fp, 3, 3), ti.Matrix.zero(fp, 3, 3)
        if r > 0.0:
            S_re, S_im = 0.5 * (B_re + B_re.transpose()), 0.5 * (B_im + B_im.transpose())
            v_re, v_im = vec3(0.0), vec3(0.0)
            for i, j in ti.static(ti.ndrange(3, 3)):
                v_re[i] += S_re[i, j] * d_re[j] + S_im[i, j] * d_im[j]
                v_im[i] += S_im[i, j] * d_re[j] - S_re[i, j] * d_im[j]
            q_re, q_im = ti.cast(0.0, fp), ti.cast(0.0, fp)
            for i in ti.static(range(3)):
                q_re += d_re[i] * v_re[i] + d_im[i] * v_im[i]
                q_im += d_re[i] * v_im[i] - d_im[i] * v_re[i]
            u_re, u_im = vec3(0.0), vec3(0.0)
            r2 = r * r
            for i in ti.static(range(3)):
                u_re[i] = 2.0 * r * v_re[i] - r2 * (d_re[i] * q_re - d_im[i] * q_im)
                u_im[i] = 2.0 * r * v_im[i] - r2 * (d_re[i] * q_im + d_im[i] * q_re)
            for i, j in ti.static(ti.ndrange(3, 3)):
                left_re = u_re[i] * d_re[j] - u_im[i] * d_im[j]
                left_im = u_re[i] * d_im[j] + u_im[i] * d_re[j]
                right_re = d_re[i] * u_re[j] - d_im[i] * u_im[j]
                right_im = d_re[i] * u_im[j] + d_im[i] * u_re[j]
                T_re[i, j] = 0.5 * (left_re + right_re)
                T_im[i, j] = 0.5 * (left_im + right_im)
        return T_re, T_im

    return types.SimpleNamespace(gradient_mode=gradient, gradient_adjoint_mode=adjoint,
                                 project_gradient_mode=project, project_sym_gradient_mode=project_sym)


def fill_case(row, path, n, fp):
    shape, h = (n,) * 3, (1.0 / n,) * 3
    scheme = row.split("-")[1]
    nyquist = "component" if scheme == "fourier" else "native"
    floor = zero_floor(fp, h)
    direct = direct_symbol(fp, shape, h, scheme, nyquist)
    out_re, out_im = (ti.Vector.field(4, fp, shape=shape) for _ in range(2))

    @ti.kernel
    def run():
        for I in ti.grouped(out_re):
            if ti.static(path == "copy"):
                v = ti.cast(I[2], fp)
                out_re[I] = ti.Vector([v, v, v, v], fp)
                out_im[I] = ti.Vector([v, v, v, v], fp)
            else:
                re, im = ti.Vector.zero(fp, 3), ti.Vector.zero(fp, 3)
                if ti.static(path == "reference"):
                    re, im = direct(I)
                else:
                    re, im = ti.nw.grid.derivative_symbol(I, shape, h, scheme=scheme, nyquist=nyquist, dtype=fp)
                s = re.norm_sqr() + im.norm_sqr()
                live = s >= floor
                keep = ti.select(live, ti.cast(1.0, fp), ti.cast(0.0, fp))
                for a in ti.static(range(3)):
                    out_re[I][a] = re[a] * keep
                    out_im[I][a] = im[a] * keep
                out_re[I][3] = ti.select(live, 1.0 / s, ti.cast(0.0, fp))
                out_im[I][3] = ti.select(live, s, ti.cast(0.0, fp))

    def reset():
        pass

    # Null modes hold rounding residue in the reference before the floor removes it, zero in the op.
    return run, reset, lambda: {"re": out_re.to_numpy(), "im": out_im.to_numpy()}, n**3, (0, 8)


def _pattern(fp):
    @ti.func
    def value(c, x, y, z, p):
        return ti.cast((c * 389 + x * 73 + y * 151 + z * 37 + p * 211) % 1024 - 512, fp) / 512.0

    return value


def phase_case(row, path, n, fp):
    """Laplacian, gradient and divergence of the packed half spectrum, scalar storage."""
    shape, h, half = (n,) * 3, (1.0 / n,) * 3, n // 2 + 1
    direct, refs, pattern = direct_symbol(fp, shape, h, "fourier"), mode_references(fp), _pattern(fp)
    spec = ti.field(fp, shape=(3, n, n, half, 2))
    volume = {"lap": (2, 2), "grad": (2, 6), "div": (6, 2)}[row]
    outputs = volume[1] // 2

    @ti.func
    def symbol(I):
        re, im = ti.Vector.zero(fp, 3), ti.Vector.zero(fp, 3)
        if ti.static(path == "reference"):
            re, im = direct(I)
        else:
            re, im = ti.nw.grid.derivative_symbol(I, shape, h, scheme="fourier", dtype=fp)
        return re, im

    @ti.func
    def divergence(f_re, f_im, d_re, d_im):
        # The packed kernel of the solver sums in f64 over operands of the field dtype.
        re, im = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
        for a in ti.static(range(3)):
            re += f_re[a] * d_re[a] + f_im[a] * d_im[a]
            im += f_im[a] * d_re[a] - f_re[a] * d_im[a]
        return ti.cast(re, fp), ti.cast(im, fp)

    @ti.kernel
    def reset():
        for c, x, y, z, p in spec:
            spec[c, x, y, z, p] = pattern(c, x, y, z, p)

    @ti.kernel
    def run():
        for x, y, z in ti.ndrange(n, n, half):
            I = ti.Vector([x, y, z])
            if ti.static(path == "copy"):
                a, b = spec[0, x, y, z, 0], spec[0, x, y, z, 1]
                if ti.static(row == "div"):
                    for c in ti.static(range(1, 3)):
                        a += spec[c, x, y, z, 0]
                        b += spec[c, x, y, z, 1]
                for c in ti.static(range(outputs)):
                    spec[c, x, y, z, 0] = a + 1.0
                    spec[c, x, y, z, 1] = b + 1.0
            else:
                d_re, d_im = symbol(I)
                if ti.static(row == "lap"):
                    factor = d_re.norm_sqr() + d_im.norm_sqr()
                    spec[0, x, y, z, 0] *= factor
                    spec[0, x, y, z, 1] *= factor
                elif ti.static(row == "grad"):
                    a, b = spec[0, x, y, z, 0], spec[0, x, y, z, 1]
                    g_re, g_im = ti.Vector.zero(fp, 3), ti.Vector.zero(fp, 3)
                    if ti.static(path == "reference"):
                        g_re, g_im = refs.gradient_mode(a, b, d_re, d_im)
                    else:
                        g_re, g_im = ti.nw.grid.gradient_mode(a, b, d_re, d_im)
                    for c in ti.static(range(3)):
                        spec[c, x, y, z, 0] = g_re[c]
                        spec[c, x, y, z, 1] = g_im[c]
                else:
                    f_re, f_im = ti.Vector.zero(fp, 3), ti.Vector.zero(fp, 3)
                    for c in ti.static(range(3)):
                        f_re[c], f_im[c] = spec[c, x, y, z, 0], spec[c, x, y, z, 1]
                    a, b = ti.cast(0.0, fp), ti.cast(0.0, fp)
                    if ti.static(path == "reference"):
                        a, b = divergence(f_re, f_im, d_re, d_im)
                    else:
                        a, b = ti.nw.grid.gradient_adjoint_mode(f_re, f_im, d_re, d_im)
                    spec[0, x, y, z, 0] = a
                    spec[0, x, y, z, 1] = b

    return run, reset, lambda: {"spec": spec.to_numpy()}, n * n * half, volume


def tensor_case(row, path, n, fp):
    """Projections and phase actions on 3x3 bins: packed scalar storage, or two matrix arrays ("-full")."""
    shape, h = (n,) * 3, (1.0 / n,) * 3
    kind, full = row.split("-")[0], row.endswith("-full")
    phase = kind in ("grad", "div")
    scheme, nyquist = ("fourier", "component") if phase else ("rotated", "native")
    depth = n if full else n // 2 + 1
    direct, refs, pattern = direct_symbol(fp, shape, h, scheme, nyquist), mode_references(fp), _pattern(fp)
    floor = zero_floor(fp, h)
    name = "project_sym_gradient_mode" if kind == "sym" else "project_gradient_mode"
    operation = getattr(refs if path == "reference" else ti.nw.grid, name)
    stored = not phase and path != "op-symbol"
    xi_re = xi_im = None
    entries_in, entries_out = (1, 3) if kind == "grad" else (3, 1)
    if stored:
        xi_re, xi_im = (ti.Vector.field(4, fp, shape=shape) for _ in range(2))
    if full:
        res_re, res_im = (ti.Matrix.ndarray(3, 3, fp, shape=shape) for _ in range(2))
    else:
        spec = ti.field(fp, shape=(9, n, n, depth, 2))
    matrices = ti.types.ndarray(dtype=ti.types.matrix(3, 3, fp), ndim=3)

    @ti.func
    def recomputed(I):
        d_re, d_im = ti.nw.grid.derivative_symbol(I, shape, h, scheme=scheme, nyquist=nyquist, dtype=fp)
        s = d_re.norm_sqr() + d_im.norm_sqr()
        return d_re, d_im, ti.select(s >= floor, 1.0 / s, ti.cast(0.0, fp))

    if stored:

        @ti.kernel
        def fill():
            for I in ti.grouped(xi_re):
                d_re, d_im, r = recomputed(I)
                for a in ti.static(range(3)):
                    xi_re[I][a], xi_im[I][a] = d_re[a], d_im[a]
                xi_re[I][3] = r
                xi_im[I][3] = d_re.norm_sqr() + d_im.norm_sqr()

        fill()

    @ti.func
    def act(I, B_re, B_im):
        T_re, T_im = B_re, B_im
        if ti.static(phase):
            d_re, d_im = ti.Vector.zero(fp, 3), ti.Vector.zero(fp, 3)
            if ti.static(path == "reference"):
                d_re, d_im = direct(I)
            elif ti.static(path == "op"):
                d_re, d_im = ti.nw.grid.derivative_symbol(I, shape, h, scheme=scheme, dtype=fp)
            if ti.static(path == "copy"):
                pass
            elif ti.static(kind == "grad"):
                g_re, g_im = ti.Vector.zero(fp, 3), ti.Vector.zero(fp, 3)
                if ti.static(path == "reference"):
                    g_re, g_im = refs.gradient_mode(B_re[0, 0], B_im[0, 0], d_re, d_im)
                else:
                    g_re, g_im = ti.nw.grid.gradient_mode(B_re[0, 0], B_im[0, 0], d_re, d_im)
                for a in ti.static(range(3)):
                    T_re[0, a], T_im[0, a] = g_re[a], g_im[a]
            else:
                f_re = ti.Vector([B_re[0, 0], B_re[0, 1], B_re[0, 2]])
                f_im = ti.Vector([B_im[0, 0], B_im[0, 1], B_im[0, 2]])
                a, b = ti.cast(0.0, fp), ti.cast(0.0, fp)
                if ti.static(path == "reference"):
                    a, b = refs.gradient_adjoint_mode(f_re, f_im, d_re, d_im)
                else:
                    a, b = ti.nw.grid.gradient_adjoint_mode(f_re, f_im, d_re, d_im)
                T_re[0, 0], T_im[0, 0] = a, b
        elif ti.static(path == "copy"):
            a, b = xi_re[I], xi_im[I]
            for i, j in ti.static(ti.ndrange(3, 3)):
                T_re[i, j] += a[(i + j) % 4]
                T_im[i, j] += b[(i + j) % 4]
        elif ti.static(path == "op-symbol"):
            d_re, d_im, r = recomputed(I)
            T_re, T_im = operation(B_re, B_im, d_re, d_im, r)
        else:
            a, b = xi_re[I], xi_im[I]
            T_re, T_im = operation(B_re, B_im, ti.Vector([a[0], a[1], a[2]]), ti.Vector([b[0], b[1], b[2]]), a[3])
        return T_re, T_im

    if full:

        @ti.kernel
        def reset_full(re: matrices, im: matrices):
            for x, y, z in ti.ndrange(n, n, n):
                for i, j in ti.static(ti.ndrange(3, 3)):
                    re[x, y, z][i, j] = pattern(3 * i + j, x, y, z, 0)
                    im[x, y, z][i, j] = pattern(3 * i + j, x, y, z, 1)

        @ti.kernel
        def run_projection(re: matrices, im: matrices):
            for x, y, z in ti.ndrange(n, n, n):
                re[x, y, z], im[x, y, z] = act(ti.Vector([x, y, z]), re[x, y, z], im[x, y, z])

        @ti.kernel
        def run_phase(re: matrices, im: matrices):
            # Only the entries the action needs are read and written.
            for x, y, z in ti.ndrange(n, n, n):
                B_re, B_im = ti.Matrix.zero(fp, 3, 3), ti.Matrix.zero(fp, 3, 3)
                for a in ti.static(range(entries_in)):
                    B_re[0, a], B_im[0, a] = re[x, y, z][0, a], im[x, y, z][0, a]
                T_re, T_im = act(ti.Vector([x, y, z]), B_re, B_im)
                if ti.static(path == "copy"):
                    a, b = ti.cast(1.0, fp), ti.cast(1.0, fp)
                    for c in ti.static(range(3)):
                        a += B_re[0, c]
                        b += B_im[0, c]
                    for c in ti.static(range(3)):
                        T_re[0, c], T_im[0, c] = a, b
                for a in ti.static(range(entries_out)):
                    re[x, y, z][0, a], im[x, y, z][0, a] = T_re[0, a], T_im[0, a]

        launch = run_phase if phase else run_projection
        run, reset = (lambda: launch(res_re, res_im)), (lambda: reset_full(res_re, res_im))
        outputs = lambda: {"re": res_re.to_numpy(), "im": res_im.to_numpy()}
    else:

        @ti.kernel
        def reset():
            for c, x, y, z, p in spec:
                spec[c, x, y, z, p] = pattern(c, x, y, z, p)

        @ti.kernel
        def run():
            for x, y, z in ti.ndrange(n, n, depth):
                B_re, B_im = ti.Matrix.zero(fp, 3, 3), ti.Matrix.zero(fp, 3, 3)
                for i, j in ti.static(ti.ndrange(3, 3)):
                    B_re[i, j] = spec[3 * i + j, x, y, z, 0]
                    B_im[i, j] = spec[3 * i + j, x, y, z, 1]
                T_re, T_im = act(ti.Vector([x, y, z]), B_re, B_im)
                for i, j in ti.static(ti.ndrange(3, 3)):
                    spec[3 * i + j, x, y, z, 0] = T_re[i, j]
                    spec[3 * i + j, x, y, z, 1] = T_im[i, j]

        outputs = lambda: {"spec": spec.to_numpy()}
    if phase:
        volume = (2, 6) if kind == "grad" else (6, 2)
    else:
        volume = (18 if path == "op-symbol" else 26, 18)
    return run, reset, outputs, n * n * depth, volume


def make_case(row, path, n, fp):
    if row in field_bench.ROWS:
        return field_bench.make_case(row, path, n, fp)
    if row in green_bench.ROWS:
        return green_bench.make_case(row, path, n, fp, _pattern(fp))
    if row.startswith("fill"):
        return fill_case(row, path, n, fp)
    if row in ("lap", "grad", "div"):
        return phase_case(row, path, n, fp)
    return tensor_case(row, path, n, fp)


def compare(reference, op):
    """Largest difference and largest output of each field, reference against op."""
    return {name: dict(largest_output=float(np.abs(value).max()),
                       max_abs_diff=float(np.abs(value.astype(np.float64) - op[name]).max()))
            for name, value in reference.items()}


def agrees(row, dtype, comparison):
    """Whether op and reference match, or None where they are not compared."""
    if comparison is None or row not in CHECKED_ROWS:
        return None
    eps = float(np.finfo(np.float32 if dtype == "f32" else np.float64).eps)
    return all(c["max_abs_diff"] <= TOLERANCE * eps * c["largest_output"]
               for name, c in comparison.items() if name != "sum")


def benchmark(args, row):
    fp = getattr(ti, args.dtype)
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=fp, offline_cache=False,
            fast_math=args.fast_math, device_memory_GB=max(1.0, 3e-7 * args.grid**3))
    run, reset, outputs, bins, (read, written) = make_case(row, args.path, args.grid, fp)

    def measure():
        reset()
        ti.sync()
        start = time.perf_counter()
        run()
        ti.sync()
        return time.perf_counter() - start

    first = measure()
    repeats = green_bench.repeats(row, args.path, args.repeats)
    samples = [measure() for _ in range(repeats)]
    comparison = None
    if args.path in ("op", "op-symbol") and args.grid <= COMPARED_GRID:
        other_run, other_reset, other_outputs, _, _ = make_case(row, "reference", args.grid, fp)
        other_reset()
        other_run()
        comparison = compare(other_outputs(), outputs())
    median = statistics.median(samples)
    return dict(row=row, path=args.path, grid=args.grid, bins=bins, arch=args.arch, dtype=args.dtype,
                fast_math=args.fast_math, repeats=repeats, first_launch_s=first, warm_median_s=median,
                warm_min_s=min(samples), warm_median_ns_per_bin=median * 1e9 / bins,
                scalars_read_per_bin=read, scalars_written_per_bin=written, comparison=comparison,
                agrees=agrees(row, args.dtype, comparison),
                taichi_commit=ti._lib.core.get_commit_hash(), capabilities_version=ti.nw.CAPABILITIES_VERSION)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", required=True, choices=("cpu", "cuda"))
    p.add_argument("--dtype", required=True, choices=("f32", "f64"))
    p.add_argument("--grid", type=int, required=True, help="cells per axis")
    p.add_argument("--rows", nargs="+", choices=ROWS, default=ROWS)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--fast-math", action="store_true", help="Taichi's default, off here unless given")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--path", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.grid < 2 or args.repeats < 20:
        p.error("the grid needs at least 2 cells per axis and repeats must be at least 20")
    if args.path:
        try:
            record = benchmark(args, args.rows[0])
            line = json.dumps(record, allow_nan=False)
        except Exception:
            traceback.print_exc()
            return 1
        with args.out.open("a") as out:
            print(line, file=out)
        if record["agrees"] is False:
            print(f"{args.rows[0]} {args.path}: the outputs differ, {record['comparison']}", file=sys.stderr)
            return 1
        return 0
    failed = False
    env = os.environ.copy()
    env.pop("TI_ARCH", None)
    for row in args.rows:
        for path in paths(row):
            command = [sys.executable, __file__, "--arch", args.arch, "--dtype", args.dtype, "--grid", str(args.grid),
                       "--rows", row, "--repeats", str(args.repeats), "--out", str(args.out), "--path", path]
            if args.fast_math:
                command.append("--fast-math")
            if subprocess.run(command, env=env).returncode:
                print(f"failed {row} {path} {args.arch} {args.grid} {args.dtype}", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
