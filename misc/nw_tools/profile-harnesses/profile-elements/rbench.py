# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Run one paired element case. Workers use separate processes and cache directories.

Needs NW_PUBLIC: the root of a NumerixWeave source tree (apps/*/src,
libs/*/src and apps/tifem/tests).
"""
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
if "NW_PUBLIC" not in os.environ:
    sys.exit("set NW_PUBLIC to the root of a NumerixWeave source tree")
PUBLIC = Path(os.environ["NW_PUBLIC"]).resolve()
# TI_* settings the workers choose themselves. They are removed from the worker
# environment because Taichi lets TI_* variables override ti.init arguments;
# every other TI_* variable is passed through.
CONTROLLED_TI = ("TI_ARCH", "TI_DEFAULT_FP", "TI_FAST_MATH", "TI_ENABLE_FALLBACK",
                 "TI_OFFLINE_CACHE", "TI_OFFLINE_CACHE_FILE_PATH")


def worker(a):
    import taichi as ti

    tests = PUBLIC / "apps/tifem/tests"
    sys.path[:0] = [str(p) for p in [*PUBLIC.glob("apps/*/src"), *PUBLIC.glob("libs/*/src"),
                                      tests, tests / "integration/cohesive"]]
    arch = getattr(ti, a.arch)
    ti.init(arch=arch, default_fp=ti.f64, fast_math=False, enable_fallback=False,
            offline_cache=True, offline_cache_file_path=str(Path.cwd() / "cache"))
    from callers import cohesive, hourglass
    if a.site == "hourglass":
        prepare, apply, outputs = hourglass(a.elements, a.path)
    else:
        prepare, apply, outputs = cohesive(a.elements, int(a.site[-1]), a.path)
    if ti.lang.impl.current_cfg().arch != arch:
        raise RuntimeError("backend changed")

    def step():
        ti.sync()
        start = time.perf_counter()
        prepare()
        for _ in range(a.k):
            apply()
        ti.sync()
        return time.perf_counter() - start

    def timed(operation):
        ti.sync()
        start = time.perf_counter()
        operation()
        ti.sync()
        return time.perf_counter() - start

    cold_setup = timed(prepare)
    cold_apply = timed(apply)
    cold = cold_setup + cold_apply
    if a.k > 1:
        start = time.perf_counter()
        for _ in range(a.k - 1):
            apply()
        ti.sync()
        cold += time.perf_counter() - start
    warm = statistics.median(step() for _ in range(a.repeats))
    if a.path != "base":
        for name, field in zip(("action", "diagonal"), outputs):
            np.save(name, field.to_numpy())
    assembly = statistics.median(timed(prepare) for _ in range(a.repeats))
    return dict(first_step_s=cold, first_assembly_s=cold_setup, first_apply_s=cold_apply,
                warm_median_step_s=warm, warm_assembly_s=assembly)


def case(a):
    result = dict(site=a.site, arch=a.arch, dtype="f64", elements=a.elements, K=a.k,
                  process=a.process, warm_repeats=a.repeats, caller_share=None)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        paths = ["reference", "candidate"]
        if a.site == "hourglass":
            paths.append("base")
        for path in paths:
            work = root / path
            work.mkdir()
            env = {k: v for k, v in os.environ.items() if k not in CONTROLLED_TI}
            env.update(dict.fromkeys(("HOME","TMPDIR","XDG_CACHE_HOME","MPLCONFIGDIR"), str(work)))
            env.update(NW_PUBLIC=str(PUBLIC), PYTHONDONTWRITEBYTECODE="1")
            cmd = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:], "--path", path]
            proc = subprocess.run(cmd, cwd=work, env=env, stdout=subprocess.PIPE, text=True)
            if proc.returncode:
                result["error"] = f"{path} worker exit {proc.returncode}"
                return result
            result[path] = json.loads(proc.stdout.splitlines()[-1])
        differences = {}
        for name in ("action", "diagonal"):
            x, y = (np.load(root/p/(name+".npy"), mmap_mode="r") for p in paths[:2])
            if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.any(x):
                result["error"] = f"nonfinite or trivial {name}"
                return result
            differences[name] = float(np.abs(x-y).max()/np.abs(x).max())
        result["relative_difference"] = differences
        result["max_relative_difference"] = max(differences.values())
        result["agreement"] = result["max_relative_difference"] <= 1e-10
        if "base" in result:
            result["caller_share"] = 1 - result["base"]["warm_median_step_s"]/result["reference"]["warm_median_step_s"]
            result["assembly_caller_share"] = 1 - result["base"]["warm_assembly_s"]/result["reference"]["warm_assembly_s"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arch", choices=("cpu","cuda"))
    p.add_argument("site", choices=("hourglass","quad4","quad8"))
    p.add_argument("--elements", type=int, default=4096)
    p.add_argument("--k", type=int, default=2000, help="applications per frozen tangent")
    p.add_argument("--process", type=int, default=1)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--path", choices=("reference","candidate","base"), help=argparse.SUPPRESS)
    a = p.parse_args()
    if min(a.elements, a.k, a.repeats) < 1:
        p.error("counts must be positive")
    row = worker(a) if a.path else case(a)
    print(json.dumps(row, allow_nan=False))
    sys.exit(int("error" in row or row.get("agreement") is False))
