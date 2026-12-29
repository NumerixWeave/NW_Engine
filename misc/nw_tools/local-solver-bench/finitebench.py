"""Time native factors. Run separately on each wheel, labeling it --form old or new."""
import argparse
import json
import statistics
import time

import numpy as np
import taichi as ti
from taichi.nw import solvers

COUNT = 262144


def measure(args, n, precision, out):
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False, fast_math=True)
    dtype = getattr(ti, precision)
    a = ti.Matrix.field(n, n, dtype, shape=COUNT)
    result = ti.Matrix.field(n, n, dtype, shape=COUNT)
    status = ti.field(ti.i32, shape=COUNT)
    rng = np.random.default_rng(42)
    data = rng.random((COUNT, n, n), dtype=np.float32 if precision == "f32" else np.float64)
    data += data.transpose(0, 2, 1)
    data[:, np.arange(n), np.arange(n)] += 2 * n
    a.from_numpy(data)

    @ti.kernel
    def factor(chol: ti.template(), scaled: ti.template()):
        for i in range(COUNT):
            if ti.static(chol):
                ch = solvers.cholesky_factor(a[i])
                result[i] = ch.l
                status[i] = ch.status
            else:
                lu = solvers.lu_factor(a[i], equilibrate=scaled)
                result[i] = lu.lu
                status[i] = lu.status

    for kind in ("scaled", "unscaled", "cholesky"):
        flags = (kind == "cholesky", kind == "scaled")
        factor(*flags)
        ti.sync()
        if np.any(status.to_numpy() != solvers.STATUS_OK):
            raise RuntimeError(f"failed factorization for {kind}, {precision}, order {n}")
        times = []
        ti.sync()
        for _ in range(7):
            start = time.perf_counter()
            factor(*flags)
            ti.sync()
            times.append(1000 * (time.perf_counter() - start))
        row = dict(form=args.form, arch=args.arch, dtype=precision, order=n, count=COUNT,
                   factor=kind, repeats=len(times), median_ms=statistics.median(times))
        print(json.dumps(row), file=out, flush=True)
    ti.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--form", choices=("old", "new"), required=True)
    parser.add_argument("--arch", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.out, "a", encoding="utf-8") as out:
        for precision in ("f32", "f64"):
            for n in (2, 3, 4, 5, 6, 9):
                measure(args, n, precision, out)
