# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""First-launch time against the number of tensor call sites, for several kernel layouts.

Driver mode (no --stage): for one site count, runs each requested variant in
fresh interpreters and prints one JSON line per variant. Worker mode
(--stage): one process, one variant, one cache state; writes its result as
JSON into the working directory.

Stages of a case, all in the same private cache directory:
  nocache  offline cache off (only with --nocache)
  cold     offline cache on, empty directory
  cached   offline cache on, the directory left by `cold`
"""
import argparse
import ctypes
import inspect
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sites import VARIANTS, build  # noqa: E402

UNIT = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0}
ANSI = re.compile(r"\x1b\[[0-9;]*m")
LINE = re.compile(r"^( *)(\d+\.\d+) *(ns|us|ms|s|m|h) +(?:\d+\.\d+% +)?(.*?) *\[(\d+) x .*\]$")
# Scopes reported separately when present; the rest go into the top-by-name list.
WRAPPERS = {"compile_kernel", "kcm_compile_and_cache_kernel", "compile_to_offloads",
            "compile_kernel_to_module", "full_simplify", "offload_to_executable",
            "codegen_compile_task", "codegen_run_and_wait_for_tasks"}
# TI_* settings the workers choose themselves. They are removed from the worker
# environment because Taichi lets TI_* variables override ti.init arguments;
# every other TI_* variable is passed through.
CONTROLLED_TI = ("TI_ARCH", "TI_OFFLINE_CACHE", "TI_OFFLINE_CACHE_FILE_PATH", "TI_FAST_MATH",
                 "TI_DEFAULT_FP")


def dump_profile(ti, path):
    """Write the engine's scoped profiler tree (every thread) to `path`.

    ti.profiler.print_scoped_profiler_info() prints from C++ to the process's
    stdout, so file descriptor 1 is pointed at the file for the call.
    """
    sys.stdout.flush()
    libc = ctypes.CDLL(None)
    libc.fflush(None)
    saved = os.dup(1)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.dup2(fd, 1)
        ti.profiler.print_scoped_profiler_info()
        libc.fflush(None)
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        os.close(fd)


def parse_profile(text):
    """Seconds per scope name, summed over all threads and all places in the tree.

    A scope nested inside a scope of the same name is not counted twice. Times
    are inclusive, so a parent and its children both appear. The printed tree
    rounds each line to four significant digits or so.
    """
    by_name, threads, stack = {}, 0, []
    for raw in text.splitlines():
        line = ANSI.sub("", raw).rstrip()
        if line.startswith("[Profiler thread"):
            threads += 1
            stack = []
            continue
        m = LINE.match(line)
        if not m:
            continue
        depth = len(m.group(1)) // 4
        name = m.group(4)
        seconds = float(m.group(2)) * UNIT[m.group(3)]
        del stack[depth - 1:]
        if name not in stack:
            entry = by_name.setdefault(name, [0.0, 0])
            entry[0] += seconds
            entry[1] += int(m.group(5))
        stack.append(name)
    return by_name, threads


def summarize_profile(path):
    by_name, threads = parse_profile(Path(path).read_text(errors="replace"))
    if not by_name:
        return None
    passes = sorted(((k, v) for k, v in by_name.items() if k not in WRAPPERS and k != "replace_all_usages_with"),
                    key=lambda kv: -kv[1][0])[:14]
    return dict(threads=threads,
                wrappers_s={k: round(by_name[k][0], 6) for k in sorted(WRAPPERS) if k in by_name},
                top_scopes_s={k: round(v[0], 6) for k, v in passes},
                replace_all_usages_with=dict(seconds=round(by_name.get("replace_all_usages_with", [0, 0])[0], 6),
                                             calls=by_name.get("replace_all_usages_with", [0, 0])[1]))


def worker(a):
    import taichi as ti
    cache = a.stage != "nocache"
    dt = getattr(ti, a.dtype)
    ti.init(arch=getattr(ti, a.arch), default_fp=dt, fast_math=False, enable_fallback=False,
            offline_cache=cache, offline_cache_file_path=str(Path.cwd() / "cache"))
    try:
        cfg = ti.lang.impl.current_cfg()
        if cfg.arch != getattr(ti, a.arch) or bool(cfg.offline_cache) != cache:
            raise RuntimeError("unexpected backend or cache setting")
        method = a.method
        if method == "default":
            method = inspect.signature(ti.nw.spectral.sym_eig3).parameters["method"].default
        stages, out_a, out_c, n_kernels = build(ti, a.variant, a.sites, a.points, dt, method)
        ti.sync()
        # The profile then covers the caller's kernels only, not the input copies.
        ti.profiler.clear_scoped_profiler_info()

        def run():
            per_stage = []
            ti.sync()
            start = time.perf_counter()
            for _, launch in stages:
                t0 = time.perf_counter()
                launch()
                ti.sync()
                per_stage.append(time.perf_counter() - t0)
            return time.perf_counter() - start, per_stage

        first, first_stages = run()
        dump_profile(ti, f"profile-{a.stage}.txt")
        warm = [run()[0] for _ in range(a.repeats)]
        arrays = dict(a=out_a.to_numpy(), c=out_c.to_numpy())
        nonfinite = {k: int(np.sum(~np.isfinite(v))) for k, v in arrays.items()}
        for k, v in arrays.items():
            np.save(f"{a.stage}-{k}.npy", v)
        return dict(first_launch_s=first, first_launch_by_stage_s=first_stages,
                    stage_names=[name for name, _ in stages], kernels=n_kernels,
                    warm_median_s=statistics.median(warm), warm_min_s=min(warm),
                    nonfinite=nonfinite, spectral_method=method,
                    capabilities_version=getattr(ti.nw, "CAPABILITIES_VERSION", None),
                    taichi_version=".".join(map(str, ti.__version__)),
                    taichi_commit=getattr(ti._lib.core, "get_commit_hash", lambda: None)(),
                    taichi_package=str(Path(ti.__file__).parent))
    finally:
        ti.reset()


def rel_diff(left, right):
    u, v = np.load(left), np.load(right)
    if u.shape != v.shape:
        raise ValueError("output shapes differ")
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError("nonfinite output")
    return float(np.abs(u - v).max() / max(np.abs(u).max(), np.finfo(float).tiny))


def case(a, variant, root, reference):
    """Run the stages of one variant; returns (record, work directory)."""
    result = dict(variant=variant, sites=a.sites, arch=a.arch, dtype=a.dtype, method=a.method,
                  points=a.points, process=a.process, warm_repeats=a.repeats, errors=[])
    work = root / variant
    work.mkdir()
    env = dict(os.environ, TMPDIR=str(work), XDG_CACHE_HOME=str(work), TI_CACHE_HOME=str(work),
               MPLCONFIGDIR=str(work), HOME=str(work), PYTHONDONTWRITEBYTECODE="1",
               TI_NW_CUDA_JIT_STATS="1")
    for key in CONTROLLED_TI:
        env.pop(key, None)
    for stage in (("nocache",) if a.nocache else ()) + ("cold", "cached"):
        cmd = [sys.executable, "-B", "-W", "ignore", __file__, a.arch, "--sites", str(a.sites),
               "--points", str(a.points), "--repeats", str(a.repeats), "--dtype", a.dtype,
               "--method", a.method, "--variants", variant, "--stage", stage]
        out = work / f"result-{stage}.json"
        try:
            with open(work / f"stderr-{stage}.txt", "w") as err:
                proc = subprocess.run(cmd, cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=err,
                                      timeout=a.timeout)
            if not out.exists():
                tail = (work / f"stderr-{stage}.txt").read_text(errors="replace").strip().splitlines()[-3:]
                how = f"signal {-proc.returncode}" if proc.returncode < 0 else f"exit {proc.returncode}"
                raise RuntimeError(f"worker ended with {how} and no result; stderr tail: {' | '.join(tail)[-600:]}")
            data = json.loads(out.read_text())
            if "error" in data:
                raise RuntimeError(data["error"])
            if any(data["nonfinite"].values()):
                raise RuntimeError(f"nonfinite outputs {data['nonfinite']}")
        except subprocess.TimeoutExpired:
            result["errors"].append(f"{stage}: timed out after {a.timeout} s")
            break
        except (ValueError, KeyError, RuntimeError) as exc:
            result["errors"].append(f"{stage}: {exc}")
            break
        profile = work / f"profile-{stage}.txt"
        if profile.exists():
            data["profile"] = summarize_profile(profile)
            if a.profile_dir:
                keep = Path(a.profile_dir)
                keep.mkdir(parents=True, exist_ok=True)
                name = f"{a.arch}-{a.method}-{variant}-n{a.sites}-p{a.points}-r{a.process}-{stage}.txt"
                (keep / name).write_text(ANSI.sub("", profile.read_text(errors="replace")))
        jit = [line for line in (work / f"stderr-{stage}.txt").read_text(errors="replace").splitlines()
               if "TI_NW_CUDA_JIT_STATS" in line]
        if jit:
            data["cuda_jit_stats"] = jit[-1].strip()
        if stage == "cold" and not any(p.stat().st_size for p in (work / "cache").rglob("*.tic")):
            result["errors"].append("cold: left no compiled cache file")
        result[stage] = data
    bound = 1e-10 if a.dtype == "f64" else 1e-4
    result["relative_tolerance"] = bound
    diffs = result["max_rel_diff"] = {}
    try:
        first = "nocache" if a.nocache else "cold"
        for stage in ("cold", "cached"):
            # Each later stage against the variant's own first stage.
            if stage != first and stage in result and first in result:
                diffs[f"{stage}_vs_{first}"] = max(
                    rel_diff(work / f"{first}-{k}.npy", work / f"{stage}-{k}.npy") for k in "ac")
        if reference is not None and reference != work and "cold" in result:
            diffs["vs_single"] = max(
                rel_diff(reference / f"cold-{k}.npy", work / f"cold-{k}.npy") for k in "ac")
        for name, value in diffs.items():
            if value > bound:
                result["errors"].append(f"{name} exceeds tolerance")
    except (OSError, ValueError) as exc:
        result["errors"].append(f"comparison: {exc}")
    return result, work


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cuda", "cpu"))
    parser.add_argument("--sites", type=int, default=1)
    parser.add_argument("--variants", default="single,staged",
                        help="comma-separated, from: " + ", ".join(VARIANTS))
    parser.add_argument("--method", default="default",
                        help="method of sym_eig3: default (the engine's), closed_form_tight, closed_form, jacobi, hybrid")
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--process", type=int, default=0)
    parser.add_argument("--dtype", choices=("f64", "f32"), default="f64")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--nocache", action="store_true", help="add a first stage with the offline cache off")
    parser.add_argument("--timeout", type=int, default=7200, help="seconds allowed to one worker process")
    parser.add_argument("--profile-dir", default=None, help="keep the raw scoped-profiler trees here")
    parser.add_argument("--stage", choices=("nocache", "cold", "cached"))
    a = parser.parse_args()
    variants = a.variants.split(",")
    for v in variants:
        if v not in VARIANTS:
            parser.error(f"unknown variant {v}")
    if a.probe:
        a.points, a.repeats = 20, 2
    if a.stage:
        a.variant = variants[0]
        try:
            data = worker(a)
        except Exception as exc:  # reported to the driver as the stage's error
            data = dict(error=f"{type(exc).__name__}: {str(exc)[:600]}")
        Path(f"result-{a.stage}.json").write_text(json.dumps(data, allow_nan=False))
        sys.exit("error" in data)
    failed = False
    with tempfile.TemporaryDirectory(dir=os.environ.get("CALLSITE_WORK", HERE)) as tmp:
        root, reference = Path(tmp), None
        for variant in variants:
            data, work = case(a, variant, root, reference)
            if variant == "single" and "cold" in data:
                reference = work
            failed |= bool(data["errors"])
            print(json.dumps(data, allow_nan=False), flush=True)
    sys.exit(failed)


if __name__ == "__main__":
    main()
