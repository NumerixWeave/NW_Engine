# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Hencky spectral caller measurements. All worker stages run in fresh interpreters."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = ("fn-log-dlog", "fn-exp", "brick")
# TI_* settings the workers choose themselves. They are removed from the worker
# environment because Taichi lets TI_* variables override ti.init arguments;
# every other TI_* variable (a compiler switch, for example) is passed through.
CONTROLLED_TI = ("TI_ARCH", "TI_OFFLINE_CACHE", "TI_OFFLINE_CACHE_FILE_PATH",
                 "TI_FAST_MATH", "TI_DEFAULT_FP")


def build(ti, sp, a):
    n = a.points
    # Smooth loading from just above identity to the plastic F of the unit test.
    phase = (np.arange(n) + 0.5) * (2 * np.pi / n)
    amplitude = 0.02 + 0.98 * (1 - np.cos(phase)) / 2
    if a.inputs == "mixed":
        amplitude[::10] = 0
    delta = np.array([[.012, .004, 0], [0, -.006, .002], [.001, 0, -.004]])
    F = np.eye(3) + amplitude[:, None, None] * delta
    field = ti.Matrix.field(3, 3, ti.f64, shape=n)
    matrix = ti.Matrix.field(3, 3, ti.f64, shape=n)
    if a.row == "brick":
        from ticonstit.bricks.hencky_anisotropic import HenckyAssociativePlasticityBlock
        from ticonstit.criteria import J2Criterion
        from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel

        block = HenckyAssociativePlasticityBlock(
            model_config=dict(K=160e3, mu=80e3, rel_tol=1e-14, abs_tol=1e-14),
            criterion=J2Criterion(),
            hardening=VoceHardeningModel(dict(sigma0=300., Q_inf=150., b=12.,
                                               edot0=1., m=0., alpha=0., T_ref=293.)),
            context=SimpleNamespace(ti_type=ti.f64),
        )
        field.from_numpy(F)
        tensor = ti.Vector.field(81, ti.f64, shape=n)
        plastic_strain = ti.field(ti.f64, shape=n)

        @ti.kernel
        def run():
            for i in range(n):
                identity = ti.Matrix.identity(ti.f64, 3)
                P, A, _, ep = block.eval_pk1(field[i], identity, identity, 0.)
                matrix[i], tensor[i], plastic_strain[i] = P, A, ep

        return run, dict(stress=matrix, tangent=tensor), plastic_strain

    B = F @ F.transpose(0, 2, 1)
    if a.row == "fn-exp":
        field.from_numpy(B - np.eye(3))

        @ti.kernel
        def run():
            for i in range(n):
                if ti.static(sp.use_native_spectral()):
                    matrix[i] = sp.spd_exp_nw(field[i])
                else:
                    matrix[i] = sp.spd_exp(field[i])

        return run, dict(exp=matrix), None

    field.from_numpy(B)
    tensor = ti.Vector.field(81, ti.f64, shape=n)

    @ti.kernel
    def run():
        for i in range(n):
            if ti.static(sp.use_native_spectral()):
                L, D = sp.spd_log_dlog_nw(field[i])
                matrix[i], tensor[i] = L, D
            else:
                matrix[i] = sp.spd_log(field[i])
                tensor[i] = sp.dlog_spd(field[i])

    return run, dict(log=matrix, dlog=tensor), None


def worker(a, public):
    sys.path[:0] = [str(p) for p in sorted((public / "libs").glob("*/src"))]
    from ticonstit import _nw_engine
    from ticonstit.utils import tensor_spectral as sp
    import taichi as ti

    if not Path(sp.__file__).resolve().is_relative_to(public):
        raise ValueError("spectral module outside NW_PUBLIC")
    version = getattr(_nw_engine.engine(), "CAPABILITIES_VERSION", 0)
    if a.path == "native" and version < sp.SPECTRAL_MIN_CAPABILITIES_VERSION:
        raise RuntimeError(f"engine capabilities {version}, need 18")
    cache = a.stage != "cold"
    ti.init(arch=getattr(ti, a.arch), default_fp=ti.f64, fast_math=False,
            enable_fallback=False, offline_cache=cache,
            offline_cache_file_path=str(Path.cwd() / "cache"))
    try:
        cfg = ti.lang.impl.current_cfg()
        if cfg.arch != getattr(ti, a.arch) or bool(cfg.offline_cache) != cache:
            raise RuntimeError("unexpected backend or cache setting")
        # Each path has its own set, whatever the library's default is.
        sp.SPECTRAL_QUALIFIED = frozenset(
            (op, "f64", _nw_engine.current_arch_name()) for op in sp.SPECTRAL_OPERATIONS
        ) if a.path == "native" else frozenset()
        selector = sp.spectral_selected_path
        observed = set()

        def observe(dtype):
            choice = selector(dtype)
            if ti.lang.impl.get_runtime().current_kernel.func.__name__ == "run":
                observed.add(choice)
            return choice

        sp.spectral_selected_path = observe
        run, outputs, plastic = build(ti, sp, a)

        def timed():
            ti.sync()
            start = time.perf_counter()
            run()
            ti.sync()
            return time.perf_counter() - start

        result = dict(first_launch_s=timed(), capabilities_version=version)
        if (a.stage != "cached" or observed) and observed != {a.path}:
            raise RuntimeError(f"unexpected compiled selector decisions {observed}")
        result["path_taken"] = a.path if observed else None
        if a.stage == "cold":
            result["warm_median_s"] = statistics.median(timed() for _ in range(a.repeats))
        if plastic is not None:
            ep = plastic.to_numpy()
            count = int(np.count_nonzero(ep > 0))
            if not (np.isfinite(ep).all() and ep.min() == 0 and 0 < count < a.points):
                raise ValueError("expected finite elastic and plastic updates")
            result["plastic_points"] = count
        if a.stage != "seed":
            for name, field in outputs.items():
                values = field.to_numpy()
                if not np.isfinite(values).all():
                    raise ValueError(f"nonfinite {name}")
                np.save(f"{a.stage}-{name}.npy", values)
        return result
    finally:
        ti.reset()


def compare(left, right):
    u, v = (np.load(p, mmap_mode="r") for p in (left, right))
    if u.shape != v.shape:
        raise ValueError("output shapes differ")
    scale = error = 0.
    for i in range(0, len(u), 4096):
        x, y = u[i:i+4096], v[i:i+4096]
        scale = max(scale, float(np.abs(x).max()))
        error = max(error, float(np.abs(x-y).max()))
    return error / max(scale, np.finfo(float).tiny)


def case(a, public):
    result = dict(row=a.row, arch=a.arch, dtype="f64", inputs=a.inputs, points=a.points,
                  process=a.process, warm_repeats=a.repeats, errors=[])
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        for path in ("reference", "native"):
            work = root / path
            work.mkdir()
            stages = result[path] = {}
            env = dict(os.environ, TMPDIR=str(work), XDG_CACHE_HOME=str(work),
                       TI_CACHE_HOME=str(work), MPLCONFIGDIR=str(work), HOME=str(work),
                       NW_PUBLIC=str(public), PYTHONDONTWRITEBYTECODE="1")
            for key in CONTROLLED_TI:
                env.pop(key, None)
            for stage in (("cold",) if a.probe else ("cold", "seed", "cached")):
                # Without site-packages here, the measured process has none either.
                cmd = [sys.executable, "-B", *(["-S"] if sys.flags.no_site else []), __file__, a.arch, "--row", a.row,
                       "--points", str(a.points), "--inputs", a.inputs, "--repeats",
                       str(a.repeats), "--path", path, "--stage", stage]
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
        bound = 1e-9 if a.row == "brick" else 1e-10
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
                if errors[name] > bound:
                    result["errors"].append(f"{label}/{name} exceeds tolerance")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cuda", "cpu"))
    parser.add_argument("--row", choices=ROWS, required=True)
    parser.add_argument("--inputs", choices=("regular", "mixed"), default="regular")
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--process", type=int, default=0)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--stage", choices=("cold", "seed", "cached"))
    parser.add_argument("--path", choices=("reference", "native"))
    args = parser.parse_args()
    if args.probe:
        args.points, args.repeats = 20, 2
    try:
        public = Path(os.environ["NW_PUBLIC"]).resolve(strict=True)
        data = worker(args, public) if args.stage else case(args, public)
    except Exception as exc:
        data = dict(row=args.row, arch=args.arch, inputs=args.inputs, points=args.points,
                    process=args.process, error=f"{type(exc).__name__}: {exc}")
    print(json.dumps(data, allow_nan=False), flush=True)
    sys.exit(bool(data.get("errors") or data.get("error")))
