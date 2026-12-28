# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""One isolated local-solve case per process; appends one JSON line to --out.

`--compare FILE FILE` instead prints reference/native ratios from such lines.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import taichi as ti

NAMES = dict(A="solve7 + solve7_multi6", B="_gauss_solve6 (1 and 6 RHS)",
             C="_invert_blocks + _block_solve", C_apply="_block_solve", D="_cholesky + _solve_cholesky",
             E="spr_zz_build_element_fits (copied body)", F="lu9_factor + lu9_solve")


@ti.func
def spr_solve(G, r):
    L = ti.Matrix.zero(ti.f32, 4, 4)
    good = ti.cast(1, ti.i32)
    for j in ti.static(range(4)):
        ssum = G[j, j]
        for k2 in ti.static(range(j)):
            ssum -= L[j, k2] * L[j, k2]
        good &= ti.cast(
            not (ssum <= 1e-30 or ti.math.isinf(ssum) or ti.math.isnan(ssum)), ti.i32
        )
        Ljj = ti.sqrt(ti.max(ssum, 1e-30))
        L[j, j] = Ljj
        invL = 1.0 / Ljj
        for i2 in ti.static(range(j + 1, 4)):
            t = G[i2, j]
            for k2 in ti.static(range(j)):
                t -= L[i2, k2] * L[j, k2]
            L[i2, j] = t * invL
    yv = ti.Vector.zero(ti.f32, 4)
    for j in ti.static(range(4)):
        ssum = r[j]
        for k2 in ti.static(range(j)):
            ssum -= L[j, k2] * yv[k2]
        yv[j] = ssum / (L[j, j] + 1e-30)
    beta_s = ti.Vector.zero(ti.f32, 4)
    for jrev in ti.static(range(4)):
        j = 4 - 1 - jrev
        ssum = yv[j]
        for k2 in range(j + 1, 4):
            ssum -= L[k2, j] * beta_s[k2]
        beta_s[j] = ssum / (L[j, j] + 1e-30)
    return beta_s, good


def upload(field, values, permute):
    field.from_numpy(np.roll(values, 1, axis=1) if permute else values)


def matrix_inputs(field, row, rng, size, n, dtype, permute):
    a = rng.uniform(-0.125, 0.125, size=(size, n, n)).astype(dtype, copy=False)
    if row in ("C", "C_apply", "D", "E"):
        for j in range(n):
            a[:, j, :j] = a[:, :j, j]
    for j in range(n):
        a[:, j, j] += 2
    upload(field, a, permute)


def block_case(a, rng, size, fp, dtype, path, apply_only):
    rhs = ti.Matrix.field(3, 3, fp, shape=size)
    rhs.from_numpy(rng.uniform(0.25, 1, (size, 3, 3)).astype(dtype))
    if path == "reference":
        from tisolvers.linear.projected_block_diagonal import ProjectedBlockDiagonalPreconditioner
        block = ProjectedBlockDiagonalPreconditioner(a, rhs, None, None)

        def factor():
            block._invert_blocks(block.relative_floor)

        apply = block._block_solve
        scratch = block.scratch

        def statuses():
            failed = int(block.fallbacks[None])
            return {"0": size - failed, "1": failed}

    elif path == "copy":
        stored = ti.Matrix.field(6, 6, fp, shape=size)
        status = ti.field(ti.i32, shape=size)
        scratch = ti.Matrix.field(3, 3, fp, shape=size)

        @ti.kernel
        def factor():
            for i in a:
                stored[i] = a[i]
                status[i] = 0

        @ti.kernel
        def apply():
            for i in scratch:
                scratch[i] = scratch[i] + stored[i].sum() + status[i]

        def statuses():
            return counts(status)
    else:
        sol = ti.nw.solvers
        factors = sol.CholeskyFactorFields(6, fp, size)
        scratch = ti.Matrix.field(3, 3, fp, shape=size)
        sqrt2 = 2**0.5

        @ti.kernel
        def factor():
            for i in a:
                m = 0.5 * (a[i] + a[i].transpose())
                factors.store(sol.cholesky_factor(m, diag_tol=1e-12 * abs(m).max()), i)

        @ti.kernel
        def apply():
            for i in scratch:
                t = scratch[i]
                v = ti.Vector([t[0, 0], t[1, 1], t[2, 2],
                               sqrt2 * 0.5 * (t[0, 1] + t[1, 0]),
                               sqrt2 * 0.5 * (t[0, 2] + t[2, 0]),
                               sqrt2 * 0.5 * (t[1, 2] + t[2, 1])])
                x = sol.cholesky_solve(factors.load(i), v)
                xy, xz, yz = x[3] / sqrt2, x[4] / sqrt2, x[5] / sqrt2
                scratch[i] = ti.Matrix([[x[0], xy, xz], [xy, x[1], yz], [xz, yz, x[2]]])

        def statuses():
            return counts(factors.status)

    def run():
        factor()
        apply()

    if apply_only:
        factor()
        ti.sync()
    return apply if apply_only else run, lambda: scratch.copy_from(rhs), [scratch], statuses


def counts(field):
    values, freq = np.unique(field.to_numpy(), return_counts=True)
    return {str(v): int(c) for v, c in zip(values, freq)}


def make_case(args, fp, dtype):
    row, size = args.row, args.points
    copy = args.path == "copy"
    native = args.path == "native"
    unscaled = args.unscaled_solve
    n = dict(A=7, B=6, C=6, C_apply=6, D=6, E=4, F=9)[row]
    rng = np.random.default_rng(2606)
    a = ti.Matrix.field(n, n, fp, shape=size)
    matrix_inputs(a, row, rng, size, n, dtype, args.permute)
    if row in ("C", "C_apply"):
        return block_case(a, rng, size, fp, dtype, args.path, row == "C_apply")
    rhs_field = ti.Matrix.field(n, 1, fp, shape=size) if row == "B" else ti.Vector.field(n, fp, shape=size)
    rhs_values = rng.uniform(0.25, 1, (size, n)).astype(dtype)
    upload(rhs_field, rhs_values[..., None] if row == "B" else rhs_values, args.permute)
    result = ti.Matrix.field(n, 1, fp, shape=size) if row == "B" else ti.Vector.field(n, fp, shape=size)
    outputs = [result]
    a2 = many = multi_result = None
    if row in "AB":
        a2 = ti.Matrix.field(n, n, fp, shape=size)
        matrix_inputs(a2, row, rng, size, n, dtype, args.permute)
        many = ti.Matrix.field(n, 6, fp, shape=size)
        upload(many, rng.uniform(0.25, 1, (size, n, 6)).astype(dtype), args.permute)
        multi_result = ti.Matrix.field(n, 6, fp, shape=size)
        outputs.append(multi_result)
    status = ti.field(ti.i32, shape=size)
    tol = float(16 * np.finfo(dtype).eps)

    # Taichi inspects closure cells even for branches removed by ti.static.
    solve7 = solve7_multi6 = _gauss_solve6 = energy = lu9_factor = lu9_solve = sol = None
    if native:
        sol = ti.nw.solvers
    elif row == "A":
        from ticonstit.bricks.dense7 import solve7, solve7_multi6
    elif row == "B":
        from ticonstit.CompositeLocalCZM_ti import _gauss_solve6
    elif row == "D":
        from ticonstit.CompositeLocalEnergyDevice import DeviceLocalLaminateEnergy
        energy = object.__new__(DeviceLocalLaminateEnergy)
    elif row == "F":
        from ticonstit.GTN.generalized_stress_return import lu9_factor, lu9_solve

    @ti.kernel
    def run():
        for i in a:
            m, rhs = a[i], rhs_field[i]
            if ti.static(copy):
                result[i] = rhs + m.sum()
                status[i] = 0
                if ti.static(row in "AB"):
                    multi_result[i] = many[i] + a2[i].sum()
            elif ti.static(native):
                if ti.static(row in "ABF"):
                    fac = sol.lu_factor(m, equilibrate=ti.static(row != "B"),
                                        pivot_tol=ti.static(0.0 if row == "B" else tol))
                    if ti.static(row == "B"):
                        vector_rhs = ti.Vector([rhs[r, 0] for r in range(n)])
                        x = vector_rhs
                        if ti.static(unscaled):
                            x = sol.lu_solve(fac, vector_rhs, scaled=False)
                        else:
                            x = sol.lu_solve(fac, vector_rhs)
                        for r in ti.static(range(n)):
                            result[i][r, 0] = x[r]
                    else:
                        result[i] = sol.lu_solve(fac, rhs)
                    if ti.static(row in "AB"):
                        fac2 = sol.lu_factor(a2[i], equilibrate=ti.static(row != "B"),
                                             pivot_tol=ti.static(0.0 if row == "B" else tol))
                        if ti.static(unscaled):
                            multi_result[i] = sol.lu_solve(fac2, many[i], scaled=False)
                        else:
                            multi_result[i] = sol.lu_solve(fac2, many[i])
                        status[i] = ti.max(fac.status, fac2.status)
                    else:
                        status[i] = fac.status
                else:
                    threshold = 1e-30
                    if ti.static(row == "D"):
                        threshold = 1e-12 * ti.max(1.0, abs(m).max())
                    fac = sol.cholesky_factor(m, diag_tol=threshold)
                    result[i] = sol.cholesky_solve(fac, rhs)
                    status[i] = fac.status
            elif ti.static(row == "A"):
                x, ok, _ = solve7(m, rhs)
                y, ok2, _ = solve7_multi6(a2[i], many[i])
                result[i], multi_result[i], status[i] = x, y, 1 - (ok & ok2)
            elif ti.static(row == "B"):
                x, failed = _gauss_solve6(m, rhs)
                y, failed2 = _gauss_solve6(a2[i], many[i])
                result[i], multi_result[i], status[i] = x, y, failed | failed2
            elif ti.static(row == "D"):
                lower, ok, _ = energy._cholesky(m)
                result[i], status[i] = energy._solve_cholesky(lower, rhs), 1 - ok
            elif ti.static(row == "E"):
                x, ok = spr_solve(m, rhs)
                result[i], status[i] = x, 1 - ok
            else:
                lu, perm, rs, cs, ok, _ = lu9_factor(m, tol)
                result[i], status[i] = lu9_solve(lu, perm, rs, cs, rhs), 1 - ok

    return run, lambda: None, outputs, lambda: counts(status)


def benchmark(args):
    if args.unscaled_solve:
        if args.row != "B" or args.path != "native":
            raise ValueError("--unscaled-solve requires --row B --path native")
        if getattr(getattr(ti, "nw", None), "CAPABILITIES_VERSION", 0) < 9:
            raise ValueError("--unscaled-solve requires engine CAPABILITIES_VERSION >= 9")
    if (args.row in "BD" and args.dtype != "f64") or (args.row == "E" and args.dtype != "f32"):
        raise ValueError(f"row {args.row} has no {args.dtype} reference implementation")
    fp, arch = getattr(ti, args.dtype), getattr(ti, args.arch)
    if args.inline_policy is not None:
        ti.nw._native.set_inline_policy(args.inline_policy)
    ti.init(arch=arch, enable_fallback=False, default_fp=fp, fast_math=False,
            offline_cache=False, kernel_profiler=False, debug=False)
    nw = getattr(ti, "nw", None)
    if args.path == "native":
        family = "lu" if args.row in "ABF" else "cholesky"
        for op in ("factor", "solve"):
            name = f"solvers.{family}_{op}"
            if nw is None or not nw.supports(name, arch=arch, dtype=fp):
                raise RuntimeError(f"{name} unsupported on {args.arch}/{args.dtype}")
    dtype = np.float64 if args.dtype == "f64" else np.float32
    run, reset, outputs, statuses = make_case(args, fp, dtype)

    def measure():
        reset()
        ti.sync()
        start = time.perf_counter()
        run()
        ti.sync()
        return time.perf_counter() - start

    first = measure()
    for _ in range(args.repeats):
        reset()
        run()
    ti.sync()
    samples = [measure() for _ in range(args.repeats)]
    median, fastest = statistics.median(samples), min(samples)
    total = peak = 0.0
    for field in outputs:
        x = field.to_numpy()
        total += float(x.sum(dtype=np.float64))
        peak = max(peak, float(np.abs(x).max()))
    return dict(row=args.row, function="traffic copy" if args.path == "copy" else NAMES[args.row], path=args.path, arch=args.arch,
                process=args.process, inline_policy=args.inline_policy, permute=args.permute,
                unscaled_solve=args.unscaled_solve,
                dtype=args.dtype, points=args.points, repeats=args.repeats, first_launch_s=first,
                warm_median_s=median, warm_min_s=fastest,
                warm_median_ns_per_point=1e9 * median / args.points,
                warm_min_ns_per_point=1e9 * fastest / args.points,
                checksum=dict(sum=total, max_abs=peak), status_counts=statuses(),
                taichi_commit=ti._lib.core.get_commit_hash(),
                capabilities_version=getattr(nw, "CAPABILITIES_VERSION", None),
                native_identity=nw.native_identity() if hasattr(nw, "native_identity") else None,
                fast_math=False, offline_cache=False)


def compare(files):
    cases = {}
    for path in files:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["row"], r["points"], r["arch"], r["dtype"],
                   r.get("permute", False), r.get("process", 0))
            variant = (r["path"], r.get("inline_policy"), r.get("unscaled_solve", False))
            cases.setdefault(key, {})[variant] = r

    for case, records in sorted(cases.items()):
        for (path, policy, unscaled), native in records.items():
            if path != "native":
                continue
            ref = records.get(("reference", policy, False)) or records.get(("reference", None, False))
            copy = records.get(("copy", policy, False)) or records.get(("copy", None, False))
            label = (*case[:4], f"permute={case[4]}", f"process={case[5]}", f"policy={policy}",
                     f"unscaled_solve={unscaled}")
            if ref is None:
                print(*label, "missing reference")
                continue
            report_pair(label, ref, native, copy)
        if not any(variant[0] == "native" for variant in records):
            print(*case, "missing native")


def report_pair(label, a, b, copy):
    diffs = []
    for key, x in a["checksum"].items():
        y = b["checksum"][key]
        diffs.append(abs(x-y) / abs(x) if x else (float("inf") if y else 0))
    baseline = []
    if copy is not None:
        for r in (a, b):
            delta = r["warm_median_s"] - copy["warm_median_s"]
            baseline.append(f"{r['path']}_minus_copy_s={delta:.9g}")
    print(*label, f"reference/native={a['warm_median_s']/b['warm_median_s']:.6g}",
          f"max_relative_checksum_difference={max(diffs):.9g}", *baseline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", nargs=2)
    parser.add_argument("--row", choices=list(NAMES))
    parser.add_argument("--arch", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", choices=["f64", "f32"])
    parser.add_argument("--points", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--path", choices=["copy", "reference", "native"], default="reference")
    parser.add_argument("--process", type=int, choices=range(3), default=0)
    parser.add_argument("--permute", action="store_true")
    parser.add_argument("--unscaled-solve", action="store_true")
    parser.add_argument("--inline-policy", choices=["default", "inline", "outline"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        if args.repeats is None:
            args.repeats = 200 if args.arch == "cpu" else 20
        if args.permute and args.row not in ("A", "B", "F"):
            parser.error("--permute requires an LU row (A, B or F)")
        if not all([args.row, args.arch, args.dtype, args.out, args.points]) or min(args.points, args.repeats) < 1:
            parser.error("supply row, arch, dtype, out, and positive points and repeats")
        line = json.dumps(benchmark(args), allow_nan=False)
        with args.out.open("a") as out:
            print(line, file=out)
