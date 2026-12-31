# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Compare actual centre and Hessian-column decisions across the f64 gap threshold."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from callers import setup, yld_fixture

HERE = Path(__file__).resolve().parent
# Clear these settings because TI_ARCH can override the requested backend. Set TI_CACHE_HOME per
# worker.
# Other TI_* variables, such as compiler switches, are passed through.
CONTROLLED_TI = ("TI_ARCH", "TI_DEFAULT_FP", "TI_FAST_MATH", "TI_OFFLINE_CACHE", "TI_OFFLINE_CACHE_FILE_PATH")


def measure(arch, model, path):
    import taichi as ti
    public = Path(os.environ["NW_PUBLIC_YLD"]).resolve(strict=True)
    ti.init(arch=getattr(ti, arch), default_fp=ti.f64, enable_fallback=False,
            fast_math=False, offline_cache=False)
    try:
        _, observed, _ = setup(public, "yld", path, "f64")
        t = yld_fixture(public)
        make, groups = t._CRITERIA["yld" + model]
        criterion = make()
        coeffs = groups[1][1]  # Each isotropic transformation preserves traceless stress.
        params = (t._EXPONENT, *sum(coeffs, ()))
        gaps = criterion.eigenvalue_gap_tolerance + np.linspace(-256, 256, 400) * np.finfo(float).eps
        q = t._rotation(np.random.default_rng(27))
        stress = []
        for gap in gaps:
            m = (q * t._gap_values(gap)) @ q.T
            stress.append(t._voigt((m + m.T) / 2))
        n = len(gaps)
        results = np.zeros((n, 44))
        evaluation = np.zeros((n, 13, 4))
        fallback = np.zeros(n)
        kernel = t._criterion_kernel(len(coeffs), len(params))
        kernel(criterion, np.array(stress), np.tile(params, (n, 1)), results, evaluation, fallback)
        ti.sync()
        if observed != {path} or not all(np.isfinite(x).all() for x in (results, evaluation, fallback)):
            raise RuntimeError(f"incomplete probe or wrong selector decisions {observed}")
        analytic = fallback == 0
        simple = evaluation[:, 1:, 0].astype(bool).reshape(n, 6, 2)
        decisions = np.column_stack((analytic, analytic[:, None] & simple.all(axis=2)))
        np.savez(path, gaps=gaps, measured=evaluation[:, 0, 1], decisions=decisions, results=results)
    finally:
        ti.reset()


def summarize(ref, nat):
    gaps = ref["gaps"]
    if not np.array_equal(gaps, nat["gaps"]):
        raise ValueError("input gap sequences differ")
    flip = np.any(ref["decisions"] != nat["decisions"], axis=1)
    delta = np.abs(ref["results"] - nat["results"])
    errors = dict(value=delta[:, 0], gradient=delta[:, 2:8].max(axis=1), hessian=delta[:, 8:].max(axis=1))
    rows = [dict(gap=g, same_branch=not flip[i],
                 reference_gap=ref["measured"][i], native_gap=nat["measured"][i],
                 reference_analytic=ref["decisions"][i].tolist(), native_analytic=nat["decisions"][i].tolist(),
                 max_abs_diff={k: v[i] for k, v in errors.items()}) for i, g in enumerate(gaps)]
    return dict(flips=int(flip.sum()), flip_gap_range=[gaps[flip].min(), gaps[flip].max()] if flip.any() else None,
                max_abs_diff={label: {k: v[mask].max() if mask.any() else None for k, v in errors.items()}
                              for label, mask in (("flip", flip), ("same", ~flip))}, rows=rows)


def case(arch, model):
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        env = dict(os.environ, HOME=tmp, TMPDIR=tmp, MPLCONFIGDIR=tmp, TI_CACHE_HOME=tmp, XDG_CACHE_HOME=tmp)
        env["NW_PUBLIC_YLD"] = str(Path(os.environ["NW_PUBLIC_YLD"]).resolve(strict=True))
        for key in CONTROLLED_TI:
            env.pop(key, None)
        for path in ("native", "reference"):
            cmd = [sys.executable, "-B", __file__, arch, "--model", model, "--worker", path]
            proc = subprocess.run(cmd, cwd=tmp, env=env, stdout=subprocess.PIPE, text=True)
            if proc.returncode:
                detail = proc.stdout.splitlines()
                raise RuntimeError(f"{path} exited {proc.returncode}: {detail[-1] if detail else 'no output'}")
        with np.load(Path(tmp)/"reference.npz") as ref, np.load(Path(tmp)/"native.npz") as nat:
            return summarize(ref, nat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", nargs="?", choices=("cpu", "cuda"))
    parser.add_argument("--model", choices=("2004", "2011"))
    parser.add_argument("--worker", choices=("native", "reference"))
    a = parser.parse_args()
    if a.worker:
        try:
            measure(a.arch, a.model, a.worker)
        except Exception as exc:
            print(str(exc), flush=True)
            sys.exit(1)
    else:
        failed = False
        for arch in ([a.arch] if a.arch else ["cpu", "cuda"]):
            for model in ([a.model] if a.model else ["2004", "2011"]):
                result = dict(arch=arch, model=model)
                try:
                    result.update(case(arch, model))
                except Exception as exc:
                    result["error"] = str(exc)
                    failed = True
                print(json.dumps(result, allow_nan=False), flush=True)
        sys.exit(failed)
