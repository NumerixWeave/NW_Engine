# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Time one symmetric spectral case per JSON line."""
import argparse
from itertools import combinations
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
ROWS = ("eig", "eigvals", "log", "log+exp", "polar")
SPECTRAL_INPUTS = ("regular", "near", "mixed50", "mixed01")
POLAR_CONDITION = {"regular": 4, "stiff": 1e6, "singular": None}
ENGINE = ("jacobi", "closed_form", "hybrid")


def paths(row, dtype, inputs, outputs):
    if row == "polar":
        if inputs == "singular":
            return ("qdwh",)
        return ("newton", "qdwh", "numerix") if outputs == "R" else ("newton", "qdwh")
    refs = []
    if dtype == "f64":
        refs.append("numerix")
    if row == "eig":
        refs.append("upstream")
    if row == "eigvals":
        refs.append("yld")
    return (*ENGINE, *refs)


def fixtures(row, inputs, n, dtype):
    rng = np.random.default_rng(2606)
    count = min(257, n)
    q, _ = np.linalg.qr(rng.normal(size=(count, 3, 3)))
    if row == "polar":
        # Positive orientation and orthogonal columns keep the prescribed
        # conditioning even after casting. A zero column stays exactly zero.
        q[:, :, 0] *= np.sign(np.linalg.det(q))[:, None]
        smallest = {"regular": 0.25, "stiff": 1e-6, "singular": 0}[inputs]
        return np.resize(q * [1, 0.5, smallest], (n, 3, 3)).astype(dtype)
    if inputs in ("mixed50", "mixed01"):
        step = 2 if inputs == "mixed50" else 100
        field = fixtures(row, "regular", n, dtype)
        near = fixtures(row, "near", count, dtype)
        field[::step] = near[np.arange(0, n, step) % count]
        return field
    lam = rng.uniform(1.5, 3, size=(count, 3))
    if inputs == "near":
        center = lam.mean(axis=1, keepdims=True)
        dev = lam - center
        lam = center * (1 + 1e-10 * dev / np.max(abs(dev), axis=1, keepdims=True))
    elif row in ("eig", "eigvals"):
        lam[:, 0] *= -1
    matrices = (q * lam[:, None, :]) @ q.transpose(0, 2, 1)
    return np.resize((matrices + matrices.transpose(0, 2, 1)) * 0.5,
                     (n, 3, 3)).astype(dtype)


def worker(a):
    public = Path(os.environ["NW_PUBLIC"]).resolve(strict=True)
    sys.path[:0] = [str(p) for p in sorted(public.glob("libs/*/src"))]
    import ticonstit
    import taichi as ti
    if not Path(ticonstit.__file__).resolve().is_relative_to(public):
        raise RuntimeError("ticonstit must come from NW_PUBLIC")
    version = getattr(getattr(ti, "nw", None), "CAPABILITIES_VERSION", 0)
    row, path = a.row, a.worker
    # Taichi reads every kernel closure cell before selecting static branches.
    spectral = nw = yld = hg = None
    if path in (*ENGINE, "newton", "qdwh"):
        if version < 17:
            raise RuntimeError(f"engine capabilities 17 required, found {version}")
        spectral = ti.nw.spectral
    if path == "numerix" and row == "polar":
        sys.path.insert(0, str(public / "apps/tifem/src/tifem/FE_integrators"))
        from _hourglass_assembly import HourglassAssemblerMixin

        @ti.data_oriented
        class Rotation(HourglassAssemblerMixin):
            pass

        hg = Rotation()
    elif path == "numerix":
        from ticonstit.utils import tensor_spectral as nw
    if path == "yld":
        from ticonstit.criteria.yld_common import _stable_symmetric_eigvalsh_3x3 as yld

    fp = getattr(ti, a.dtype)
    ti.init(arch=getattr(ti, a.arch), default_fp=fp, offline_cache=False,
            fast_math=False, enable_fallback=False)
    n = a.points
    matrix = ti.types.matrix(3, 3, fp)
    vector = ti.types.vector(3, fp)
    data = fixtures(row, a.inputs, n, np.float64 if a.dtype == "f64" else np.float32)
    A = matrix.field(shape=n)
    A.from_numpy(data)
    types = {"eig": (vector, matrix), "eigvals": (vector,), "log": (matrix,),
             "log+exp": (matrix, matrix),
             "polar": (matrix, matrix) if a.outputs == "RU" else (matrix,)}[row]
    first = tuple(types[0].field(shape=n) for _ in range(a.sites))
    second = tuple(types[1].field(shape=n) for _ in range(a.sites)) if len(types) == 2 else ()
    sources = ()
    if path == "copy":
        sources = tuple(t.field(shape=n) for t in types)
        for t, src in zip(types, sources):
            src.from_numpy(data[:, 0].copy() if t is vector else data)

    @ti.kernel
    def run():
        for i in range(n):
            for s in ti.static(range(a.sites)):
                p = (i + s) % n
                if ti.static(path == "copy"):
                    first[s][i] = sources[0][p]
                    if ti.static(len(types) == 2):
                        second[s][i] = sources[1][p]
                elif ti.static(row == "polar"):
                    if ti.static(path == "numerix"):
                        first[s][i] = hg._hg_polar_rotation(A[p])
                    else:
                        R, U, _ = spectral.polar3(A[p], method=path)
                        first[s][i] = R
                        if ti.static(a.outputs == "RU"):
                            second[s][i] = U
                elif ti.static(row == "eig"):
                    if ti.static(path in ENGINE):
                        r = spectral.sym_eig3(A[p], method=path)
                        first[s][i], second[s][i] = r.evals, r.evecs
                    elif ti.static(path == "numerix"):
                        first[s][i], second[s][i] = nw.sym_eig3(A[p])
                    else:
                        first[s][i], second[s][i] = ti.sym_eig(A[p], fp)
                elif ti.static(row == "eigvals"):
                    if ti.static(path in ENGINE):
                        vals, _ = spectral.sym_eigvals3(A[p], method=path)
                        first[s][i] = vals
                    elif ti.static(path == "yld"):
                        first[s][i] = yld(A[p], fp)
                    else:
                        vals, _ = nw.sym_eig3(A[p])
                        first[s][i] = vals
                elif ti.static(path in ENGINE):
                    r = spectral.sym_eig3(A[p], method=path)
                    first[s][i] = spectral.spd_log(r, 1e-300)
                    if ti.static(row == "log+exp"):
                        second[s][i] = spectral.sym_exp(r)
                else:
                    first[s][i] = nw.spd_log(A[p])
                    if ti.static(row == "log+exp"):
                        second[s][i] = nw.spd_exp(A[p])

    def measure():
        ti.sync()
        start = time.perf_counter()
        run()
        ti.sync()
        return time.perf_counter() - start

    cold = measure()
    for _ in range(a.repeats):
        run()
    warm = statistics.median(measure() for _ in range(a.repeats))
    finite_rotation = True
    if path != "copy":
        for s, field in enumerate(first):
            x = field.to_numpy()
            if row == "eig":
                v = second[s].to_numpy().astype(np.float64)
                reconstruction = (v * x[:, None, :]) @ v.transpose(0, 2, 1)
                np.save(Path(a.directory) / f"{path}-{s}-reconstruction", reconstruction)
            if row in ("eig", "eigvals"):
                x.sort(axis=1)
            if row == "log+exp":
                np.save(Path(a.directory) / f"{path}-{s}-exp", second[s].to_numpy())
            name = "eigenvalues" if row in ("eig", "eigvals") else "log"
            if row == "polar":
                name = "R"
                finite_rotation = finite_rotation and bool(np.isfinite(x).all())
            np.save(Path(a.directory) / f"{path}-{s}-{name}", x)
    result = dict(first_launch_s=cold, warm_median_s=warm, capabilities_version=version,
                engine_commit=ti._lib.core.get_commit_hash())
    if row == "polar" and path != "copy":
        result["finite_rotation"] = finite_rotation
    return result


def difference(left, right):
    maximum = 0.0
    for i in range(0, len(left), 8192):
        x, y = (np.asarray(z[i:i+8192], dtype=np.float64).reshape(len(z[i:i+8192]), -1)
                for z in (left, right))
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            return None
        scale = np.maximum(np.abs(x).max(axis=1), np.abs(y).max(axis=1))
        error = np.abs(x-y).max(axis=1) / np.maximum(scale, np.finfo(float).tiny)
        maximum = max(maximum, float(error.max()))
    return maximum


def case(a):
    record = {k: getattr(a, k) for k in ("row", "arch", "dtype", "inputs", "points",
                                          "sites", "process", "repeats")}
    eps = float(np.finfo(np.float64 if a.dtype == "f64" else np.float32).eps)
    record.update(dtype_epsilon=eps, tolerance=128 * eps)
    times, errors = {}, {}
    selected = paths(a.row, a.dtype, a.inputs, a.outputs)
    if a.row == "polar":
        condition = POLAR_CONDITION[a.inputs]
        record.update(outputs=a.outputs, condition=condition,
                      tolerance=eps * max(128, condition) if condition else None)
        if condition is None:
            record["skipped_outside_domain"] = ["newton", "numerix"]
    with tempfile.TemporaryDirectory(dir=HERE) as directory:
        for path in (*selected, "copy"):
            cmd = [sys.executable, "-B", __file__, a.arch, "--row", a.row, "--dtype", a.dtype,
                   "--inputs", a.inputs, "--points", str(a.points), "--sites", str(a.sites),
                   "--outputs", a.outputs, "--process", str(a.process), "--repeats", str(a.repeats), "--worker", path,
                   "--directory", directory]
            output = subprocess.check_output(cmd, text=True)
            times[path] = json.loads(output.splitlines()[-1])
        quantities = {"eig": ("eigenvalues", "reconstruction"), "eigvals": ("eigenvalues",),
                      "log": ("log",), "log+exp": ("log", "exp"), "polar": ("R",)}[a.row]
        for left, right in combinations(selected, 2):
            pair = errors[f"{left}/{right}"] = {}
            for q in quantities:
                values = []
                for s in range(a.sites):
                    files = (Path(directory) / f"{p}-{s}-{q}.npy" for p in (left, right))
                    values.append(difference(*(np.load(f, mmap_mode="r") for f in files)))
                pair[q] = None if None in values else max(values)
    record["max_rel_diff"] = errors
    agrees = {pair: all(e is not None and e <= record["tolerance"] for e in delta.values())
              for pair, delta in errors.items()}
    record["pair_agreement"] = agrees
    record["agreement"] = (all(ok for pair, ok in agrees.items() if "upstream" not in pair.split("/"))
                           if agrees else None)
    if a.row == "polar":
        record["finite_rotation"] = all(times[p]["finite_rotation"] for p in selected)
    if record["agreement"] is not False and record.get("finite_rotation", True):
        record["timings"] = times
    print(json.dumps(record, allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arch", choices=("cpu", "cuda"))
    p.add_argument("--probe", action="store_true")
    p.add_argument("--row", choices=ROWS, default="eig")
    p.add_argument("--dtype", choices=("f64", "f32"), default="f64")
    p.add_argument("--inputs", choices=(*SPECTRAL_INPUTS, "stiff", "singular"), default="regular")
    p.add_argument("--outputs", choices=("R", "RU"), default="R")
    p.add_argument("--points", type=int, default=65536)
    p.add_argument("--sites", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--process", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--repeats", type=int)
    p.add_argument("--worker", choices=(*ENGINE, "newton", "qdwh", "upstream", "numerix", "yld", "copy"),
                   help=argparse.SUPPRESS)
    p.add_argument("--directory", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.repeats is None:
        a.repeats = 200 if a.arch == "cpu" else 20
    if min(a.points, a.repeats) < 1:
        p.error("positive points and repeats required")
    if a.probe:
        a.points, a.repeats, a.sites = 8, 1, 1
    if a.inputs not in (POLAR_CONDITION if a.row == "polar" else SPECTRAL_INPUTS):
        p.error("unsupported input for this row")
    if a.outputs == "RU" and a.row != "polar":
        p.error("RU outputs require the polar row")
    elif a.dtype == "f32" and a.row in ("log", "log+exp"):
        p.error("NumerixWeave log and exp require f64")
    elif a.worker:
        print(json.dumps(worker(a), allow_nan=False))
    else:
        case(a)


if __name__ == "__main__":
    main()
