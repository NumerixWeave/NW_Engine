# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""NumerixWeave spectral caller measurements. All worker stages run in fresh interpreters."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
from callers import build, setup

ROWS = ("damage-split", "damage-principal", "tisolvers-invsqrt", "tisolvers-vcycle",
        "yld-value", "yld-gradient", "yld-hessian", "symeig-principal", "symeig-values")
# TI_* settings the workers choose themselves. They are removed from the worker
# environment because Taichi lets TI_* variables override ti.init arguments;
# every other TI_* variable is passed through.
CONTROLLED_TI = ("TI_ARCH", "TI_OFFLINE_CACHE", "TI_OFFLINE_CACHE_FILE_PATH",
                 "TI_FAST_MATH", "TI_DEFAULT_FP")


def worker(a, public):
    import taichi as ti
    cache = a.stage != "cold"
    ti.init(arch=getattr(ti, a.arch), default_fp=ti.f64, fast_math=False,
            enable_fallback=False, offline_cache=cache,
            offline_cache_file_path=str(Path.cwd() / "cache"))
    try:
        cfg = ti.lang.impl.current_cfg()
        if cfg.arch != getattr(ti, a.arch) or bool(cfg.offline_cache) != cache:
            raise RuntimeError("unexpected backend or cache setting")
        mod, observed, version = setup(public, a.row.split("-")[0], a.path, a.dtype)
        run, outputs, stats = build(ti, mod, a, public)

        def timed():
            ti.sync()
            start = time.perf_counter()
            solve = run()
            ti.sync()
            return solve if solve is not None else (time.perf_counter() - start, None)

        elapsed, per_it = timed()
        result = dict(first_launch_s=elapsed, capabilities_version=version, **stats)
        if per_it is not None:
            result["first_s_per_iteration"] = per_it
        if (a.stage != "cached" or observed) and observed != {a.path}:
            raise RuntimeError(f"unexpected compiled selector decisions {observed}")
        result["path_taken"] = a.path if observed else None
        if a.stage == "cold":
            times = [timed() for _ in range(a.repeats)]
            result["warm_median_s"] = statistics.median(v[0] for v in times)
            if per_it is not None:
                result["warm_median_s_per_iteration"] = statistics.median(v[1] for v in times)
        if a.stage != "seed":
            arrays = {key: val.to_numpy() for key, val in outputs.items()}
            counts = {key: int(np.sum(~np.isfinite(val))) for key, val in arrays.items()}
            result["nonfinite"] = counts
            if a.row == "symeig-principal":
                vals, vec = arrays.pop("values"), arrays.pop("vectors")
                order = np.argsort(vals, axis=1)
                arrays["values"] = np.take_along_axis(vals, order, axis=1)
                vec = np.take_along_axis(vec, order[:, None, :], axis=2)
                if a.inputs == "regular":
                    arrays["projectors"] = vec[:, :, None, :] * vec[:, None, :, :]
                else:
                    arrays["reconstruction"] = (vec * arrays["values"][:, None, :]) @ vec.transpose(0,2,1)
            elif a.row == "symeig-values":
                arrays["values"].sort(axis=1)
            elif any(counts.values()):
                raise ValueError(f"nonfinite outputs {counts}")
            for name, values in arrays.items():
                np.save(f"{a.stage}-{name}.npy", values)
        return result
    finally:
        ti.reset()


def compare(left, right):
    u, v = (np.load(p, mmap_mode="r") for p in (left, right))
    if u.shape != v.shape:
        raise ValueError("output shapes differ")
    scale = error = 0.
    count = 0
    for i in range(0, len(u), 4096):
        x, y = u[i:i+4096], v[i:i+4096]
        mask = np.isfinite(x) & np.isfinite(y)
        if not mask.any():
            continue
        x, y = x[mask], y[mask]
        count += x.size
        scale = max(scale, float(np.abs(x).max()))
        error = max(error, float(np.abs(x-y).max()))
    return error / max(scale, np.finfo(float).tiny) if count else None


def case(a, public):
    result = dict(row=a.row, arch=a.arch, dtype=a.dtype, model=a.model if a.row.startswith("yld") else None, inputs=a.inputs, points=a.points,
                  process=a.process, warm_repeats=a.repeats, errors=[])
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        for path in ("reference", "native"):
            work = root / path
            work.mkdir()
            stages = result[path] = {}
            env = dict(os.environ, TMPDIR=str(work), XDG_CACHE_HOME=str(work),
                       TI_CACHE_HOME=str(work), MPLCONFIGDIR=str(work), HOME=str(work),
                       PYTHONDONTWRITEBYTECODE="1")
            env["NW_PUBLIC_" + a.row.split("-")[0].upper()] = str(public)
            for key in CONTROLLED_TI:
                env.pop(key, None)
            for stage in (("cold",) if a.probe else ("cold", "seed", "cached")):
                # Without site-packages here, the measured process has none either.
                cmd = [sys.executable, "-B", *(["-S"] if sys.flags.no_site else []), __file__, a.arch, "--row", a.row,
                       "--points", str(a.points), "--inputs", a.inputs, "--repeats",
                       str(a.repeats), "--dtype", a.dtype, "--model", a.model, "--path", path, "--stage", stage]
                proc = subprocess.run(cmd, cwd=work, env=env, text=True, stdout=subprocess.PIPE)
                try:
                    data = json.loads(proc.stdout.splitlines()[-1])
                    if proc.returncode:
                        raise RuntimeError(data["error"])
                    stages[stage] = data
                    if stage == "seed" and not any(p.stat().st_size for p in
                                                     (work / "cache").rglob("*.tic")):
                        raise RuntimeError("finalized seed produced no compiled cache")
                except (ValueError, IndexError, KeyError, RuntimeError) as exc:
                    result["errors"].append(f"{path}/{stage} (exit {proc.returncode}): {exc}")
                    break
        bound = 1e-10
        if a.row in ("symeig-principal", "symeig-values"):
            bound = 1e-4 if a.dtype == "f32" else 1e-10
        if a.row == "yld-hessian":
            bound = 1e-7
        result["relative_tolerance"] = bound
        comparisons = result["max_rel_diff"] = {}
        for label, path, stage in (("cold", "native", "cold"),
                                   ("cached", "native", "cached"),
                                   ("reference_cached", "reference", "cached")):
            if "cold" not in result["reference"] or stage not in result[path]:
                continue
            errors = comparisons[label] = {}
            for ref in sorted((root / "reference").glob("cold-*.npy")):
                name = ref.stem.split("-", 1)[1]
                errors[name] = compare(ref, root / path / f"{stage}-{name}.npy")
                if name == "solution":
                    delta = np.load(ref) - np.load(root / path / f"{stage}-{name}.npy")
                    diff = float(np.linalg.norm(delta))
                    stages_data = result[path][stage]
                    stages_data["solution_l2_diff"] = diff
                    if diff > stages_data["solution_l2_limit"]:
                        result["errors"].append(f"{label}/solution exceeds solver tolerance")
                elif errors[name] is not None and errors[name] > bound:
                    result["errors"].append(f"{label}/{name} exceeds tolerance")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cuda", "cpu"))
    parser.add_argument("--row", choices=ROWS, required=True)
    parser.add_argument("--inputs", choices=("regular", "mixed", "near-double", "near-isotropic"), default="regular")
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--process", type=int, default=0)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--stage", choices=("cold", "seed", "cached"))
    parser.add_argument("--path", choices=("reference", "native"))
    parser.add_argument("--dtype", choices=("f64", "f32"), default="f64")
    parser.add_argument("--model", choices=("2004", "2011"), default="2004")
    args = parser.parse_args()
    if args.probe:
        args.points, args.repeats = 20, 2
    try:
        public = Path(os.environ["NW_PUBLIC_" + args.row.split("-")[0].upper()]).resolve(strict=True)
        if args.row == "tisolvers-vcycle":
            args.points = 64
        data = worker(args, public) if args.stage else case(args, public)
    except Exception as exc:
        data = dict(row=args.row, arch=args.arch, dtype=args.dtype, model=args.model,
                    inputs=args.inputs, points=args.points,
                    process=args.process, error=f"{type(exc).__name__}: {exc}")
    print(json.dumps(data, allow_nan=False), flush=True)
    sys.exit(bool(data.get("errors") or data.get("error")))
