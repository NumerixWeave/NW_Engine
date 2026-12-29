# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""One independent process per switch state, one JSON record per comparison."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROWS = (
    "czm",
    "czm-newton",
    "single-plane",
    "two-plane",
    "quad4",
    "quad8",
    "plastic",
    "hourglass",
)
# TI_* settings the worker chooses itself. They are removed from the worker
# environment because Taichi lets TI_* variables override ti.init arguments;
# every other TI_* variable (a compiler switch, for example) is passed through.
CONTROLLED_TI = (
    "TI_ARCH",
    "TI_DEFAULT_FP",
    "TI_FAST_MATH",
    "TI_ENABLE_FALLBACK",
    "TI_OFFLINE_CACHE",
    "TI_OFFLINE_CACHE_FILE_PATH",
)
# The plastic row also fixes the optimization lane of its fixture.
CONTROLLED_TI_PLASTIC = ("TI_ADVANCED_OPTIMIZATION", "TI_CFG_OPTIMIZATION")


def worker(a, work, on):
    import numpy as np
    import taichi as ti

    public = Path(os.environ["NW_PUBLIC"]).resolve(strict=True)
    sys.path[:0] = [
        str(p) for group in ("libs", "apps") for p in (public / group).glob("*/src")
    ]
    tests = public / "apps/tifem/tests"
    sys.path[:0] = [str(tests), str(tests / "integration/cohesive")]
    lane = (
        dict(advanced_optimization=False, cfg_optimization=False)
        if a.row == "plastic"
        else {}
    )
    ti.init(
        **lane,
        arch=getattr(ti, a.arch),
        default_fp=ti.f64,
        fast_math=False,
        enable_fallback=False,
        offline_cache=True,
        offline_cache_file_path=str(work / "cache"),
    )
    config = ti.lang.impl.current_cfg()
    if config.arch != getattr(ti, a.arch) or not config.offline_cache:
        raise RuntimeError(
            "Taichi initialized with an unexpected backend or cache setting"
        )
    import callers

    if a.row.startswith("czm"):
        run, outputs, state = callers.czm(public, a.points, on, a.row == "czm")
    elif a.row == "plastic":
        run, outputs, state = callers.plastic(public, a.points, on)
    elif a.row == "hourglass":
        run, outputs, state = callers.hourglass(a.points, on, a.k)
    elif a.row.startswith("quad"):
        run, outputs, state = callers.interface(a.points, int(a.row[-1]), on, a.k)
    else:
        run, outputs, state = callers.cohesive(
            public, a.points, on, a.row == "two-plane", a.k
        )

    for package in ("ticonstit", "tifft", "tifem"):
        module = sys.modules.get(package)
        if module and not Path(module.__file__).resolve().is_relative_to(public):
            raise RuntimeError(f"{package} loaded outside NW_PUBLIC")

    def elapsed(fn):
        ti.sync()
        start = time.perf_counter()
        fn()
        ti.sync()
        return time.perf_counter() - start

    cold = elapsed(run)
    count = 2 if a.probe else 20
    warm = statistics.median(elapsed(run) for _ in range(count))
    result = dict(first_s=cold, warm_s=warm, repeats=count)
    result["compiled_switch"] = bool(state())
    if result["compiled_switch"] != on:
        raise ValueError("switch readback differs from requested state")
    for name, values in outputs():
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite {name}")
        np.save(work / (name + ".npy"), values)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cpu", "cuda"))
    parser.add_argument("--row", choices=ROWS, required=True)
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--process", type=int, default=0)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--worker", choices=("off", "on"), help=argparse.SUPPRESS)
    a = parser.parse_args()
    if min(a.k, a.points) < 1:
        parser.error("points and K must be positive")
    if a.worker:
        worker(a, Path(os.environ["TMPDIR"]), a.worker == "on")
        return
    import numpy as np

    report = dict(
        row=a.row,
        arch=a.arch,
        dtype="f64",
        points=a.points,
        process=a.process,
        k=None if a.row.startswith("czm") or a.row == "plastic" else a.k,
        probe=a.probe,
    )
    controlled = CONTROLLED_TI + (CONTROLLED_TI_PLASTIC if a.row == "plastic" else ())
    try:
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            for path in ("off", "on"):
                work = Path(temp) / path
                work.mkdir()
                env = dict(
                    {k: v for k, v in os.environ.items() if k not in controlled},
                    HOME=str(work),
                    NW_PUBLIC=str(Path(os.environ["NW_PUBLIC"]).resolve(strict=True)),
                    TMPDIR=str(work),
                    XDG_CACHE_HOME=str(work),
                    MPLCONFIGDIR=str(work),
                    PYTHONDONTWRITEBYTECODE="1",
                )
                result = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(HERE / "rbench.py"),
                        *sys.argv[1:],
                        "--worker",
                        path,
                    ],
                    env=env,
                    cwd=work,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if result.returncode:
                    if (
                        "not in this tree"
                        in (result.stderr.strip().splitlines() or [""])[-1]
                    ):
                        raise ValueError(result.stderr.strip().splitlines()[-1])
                    print(result.stderr, file=sys.stderr)
                    raise RuntimeError(
                        f"{path} exit {result.returncode}: {result.stderr.strip()[-1200:]}"
                    )
                report[path] = json.loads(result.stdout.strip().splitlines()[-1])
            off, on = (Path(temp) / p for p in ("off", "on"))
            names = {p.name for p in off.glob("*.npy")}
            if not names or names != {p.name for p in on.glob("*.npy")}:
                raise ValueError("output field sets differ or are empty")
            worst = 0.0
            for name in sorted(names):
                x, y = (np.load(p / name, mmap_mode="r") for p in (off, on))
                if x.shape != y.shape:
                    raise ValueError(f"shape mismatch for {name}")
                peak = np.max(np.abs(x))
                error = float(np.max(np.abs(y - x)))
                worst = max(worst, error / max(peak, 1e-12))
                limit = (
                    1e-10 * peak
                    if a.row in ("quad4", "quad8", "hourglass")
                    else 1e-12 + 1e-9 * peak
                )
                if error > limit:
                    report["disagreement"] = name
            report["max_relative_difference"] = float(worst)
            report["agreement"] = "disagreement" not in report
    except Exception as exc:
        report["error"] = str(exc)
    print(json.dumps(report, allow_nan=False), flush=True)
    sys.exit(0 if report.get("agreement") else 1)


if __name__ == "__main__":
    main()
