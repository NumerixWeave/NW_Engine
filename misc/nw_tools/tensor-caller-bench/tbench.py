# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""One synchronized tensor benchmark, one JSON record (see README.md)."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROWS = ("elastic", "full", "split", "store", "acoustic", "push")


def worker(a):
    public = Path(os.environ["NW_PUBLIC"]).resolve(strict=True)
    sys.path[:0] = [str(p) for p in sorted(public.glob("libs/*/src"))]
    import ticonstit
    if not Path(ticonstit.__file__).resolve().is_relative_to(public):
        raise RuntimeError("ticonstit did not load from NW_PUBLIC")
    import numpy as np
    import taichi as ti
    from ticonstit.CompositeBoxelMandel import acoustic_mandel_ti, mandel_to_pattern2_ti
    from ticonstit.GTN.generalized_phase_field import split_spatial_tangent
    from ticonstit.bricks.damage_coupling import tension_weight
    from ticonstit.HyperElastic import StVenantKirchhoff
    from ticonstit.Stress_models.ElasticField import ElasticField
    from ticonstit.utils.math_utils import R4_contract_R2, from_voigt, to_voigt

    T = ti.nw.tensors
    version = ti.nw.CAPABILITIES_VERSION
    if a.worker == "helper" and version < 10:
        raise RuntimeError(f"tensor helpers require capabilities 10, found {version}")
    fp = ti.f64
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, default_fp=fp,
            fast_math=False, offline_cache=False, kernel_profiler=False, debug=False)
    n, row = a.points, a.row
    rng = np.random.default_rng(2606)
    count = min(257, n)

    def noise(*shape):
        return rng.normal(size=(count, *shape))

    def field(values, gp=False):
        dims = values.shape[1:]
        typ = ti.types.vector(*dims, fp) if len(dims) == 1 else ti.types.matrix(*dims, fp)
        f = typ.field(shape=(n, 1) if gp else n)
        data = np.resize(values, (n, *dims))
        f.from_numpy(data[:, None] if gp else data)
        return f

    output_dims = {"elastic": (3, 3), "full": (3, 3), "split": (6, 6),
                   "store": (6, 6), "acoustic": (3, 3), "push": (81,)}[row]
    copy_src = field(noise(*output_dims))
    F = C = X = stress = weights = normal = law = None
    if row in ("elastic", "push"):
        F = field(np.eye(3) + 0.04 * noise(3, 3))
    if row == "elastic":
        law = ElasticField({"C_voigt": np.eye(6)}, ti_type=fp)
        z = noise(6, 6)
        stiffness = z @ z.transpose(0, 2, 1) + np.eye(6)
        stiffness[:, :, 3:] *= 2
        law.C_field = field(stiffness, gp=True)
    elif row == "full":
        C, X = field(noise(81)), field(noise(3, 3))
    elif row == "split":
        C, stress = field(noise(6, 6)), field(noise(6))
        weights = field(rng.uniform(0.1, 0.9, size=(count, 2)))
    elif row in ("store", "acoustic"):
        z = noise(6, 6)
        C = field(z @ z.transpose(0, 2, 1) + np.eye(6))
        if row == "acoustic":
            v = noise(3)
            normal = field(v / np.linalg.norm(v, axis=1)[:, None])
    else:
        law = StVenantKirchhoff(K=2.1, mu=0.8, ti_type=fp)

    @ti.func
    def evaluate(p, path: ti.template()):
        if ti.static(path == "copy"):
            return copy_src[p]
        elif ti.static(row == "elastic"):
            f = F[p]
            if ti.static(path == "reference"):
                s, _ = law.eval_pk2_gp(f, p, 0)
                return s
            else:
                e = 0.5 * (f.transpose() @ f - ti.Matrix.identity(fp, 3))
                cm = T.voigt_to_mandel(law.C_field[p, 0])
                s = T.tensor4_apply(cm, T.tensorial_to_mandel(to_voigt(e)))
                return from_voigt(T.mandel_to_tensorial(s))
        elif ti.static(row == "full"):
            if ti.static(path == "reference"):
                return R4_contract_R2(C[p], X[p])
            else:
                return T.tensor4_apply(T.flat81_to_t4(C[p]), X[p])
        elif ti.static(row == "split"):
            ws, wt = weights[p][0], weights[p][1]
            if ti.static(path == "reference"):
                return split_spatial_tangent(C[p], stress[p], ws, wt)
            else:
                s = stress[p]
                wh = tension_weight((s[0] + s[1] + s[2]) / 3.0, wt)
                L = ws * ti.Matrix.identity(fp, 6)
                for i, j in ti.static(ti.ndrange(3, 3)):
                    L[i, j] += (wh - ws) / 3.0
                # L's normal block and diagonal shear commute with Mandel scaling.
                return T.mandel_to_voigt(T.tensor4_compose(L, T.voigt_to_mandel(C[p])))
        elif ti.static(row == "store"):
            if ti.static(path == "reference"):
                return mandel_to_pattern2_ti(C[p])
            else:
                return T.mandel_to_voigt(C[p])
        elif ti.static(row == "acoustic"):
            if ti.static(path == "reference"):
                return acoustic_mandel_ti(C[p], normal[p])
            else:
                return T.acoustic(C[p], normal[p])
        else:
            f = F[p]
            if ti.static(path == "reference"):
                _, tangent = law.eval_pk1(f)
                return tangent
            else:
                s = law.stress_ti(f)
                c = T.flat81_to_t4(law._C4_ti())
                tangent = T.t4_to_flat81(T.tensor4_mode2(c, f, f))
                for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                    tangent[27*i + 9*j + 3*k + l] += ti.cast(i == k, fp) * s[l, j]
                return tangent

    def make_run(path):
        output_type = (ti.types.vector(*output_dims, fp) if len(output_dims) == 1
                       else ti.types.matrix(*output_dims, fp))
        outputs = tuple(output_type.field(shape=n) for _ in range(a.sites))

        @ti.kernel
        def run():
            for i in range(n):
                for site in ti.static(range(a.sites)):
                    p = (i + site) % n
                    outputs[site][i] = evaluate(p, path)
        return run, outputs

    run, outputs = make_run(a.worker)

    def measure():
        ti.sync()
        start = time.perf_counter()
        run()
        ti.sync()
        return time.perf_counter() - start

    first = measure()
    for _ in range(a.repeats):
        run()
    ti.sync()
    warm = statistics.median(measure() for _ in range(a.repeats))
    result = dict(first_launch_s=first, warm_median_s=warm, capabilities_version=version,
                  engine_commit=ti._lib.core.get_commit_hash())
    if a.worker == "helper":
        reference, refs = make_run("reference")
        reference()
        ti.sync()
        err = 0.0
        for ref, out in zip(refs, outputs):
            x, y = ref.to_numpy().reshape(n, -1), out.to_numpy().reshape(n, -1)
            for lo in range(0, n, 8192):
                u, v = x[lo:lo+8192], y[lo:lo+8192]
                if not (np.isfinite(u).all() and np.isfinite(v).all()):
                    raise ValueError("nonfinite result")
                scale = np.maximum(np.abs(u).max(axis=1), np.finfo(np.float64).tiny)
                err = max(err, float((np.abs(u-v).max(axis=1) / scale).max()))
        result["max_rel_diff"] = err
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("row", choices=ROWS)
    parser.add_argument("arch", choices=("cpu", "cuda"))
    parser.add_argument("points", type=int)
    parser.add_argument("sites", type=int, choices=(1, 2, 4))
    parser.add_argument("process", type=int, choices=(0, 1, 2))
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--worker", choices=("reference", "helper", "copy"), help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.repeats is None:
        a.repeats = 200 if a.arch == "cpu" else 20
    if min(a.repeats, a.points) < 1:
        parser.error("positive points and repeats required")
    if a.worker:
        print(json.dumps(worker(a), allow_nan=False))
        return
    record = {k: v for k, v in vars(a).items() if k != "worker"}
    record.update(dtype="f64", dtype_epsilon=sys.float_info.epsilon)
    for path in ("helper", "reference", "copy"):
        cmd = [sys.executable, "-B", __file__, *sys.argv[1:], "--worker", path]
        output = subprocess.check_output(cmd, text=True)
        result = json.loads(output.splitlines()[-1])
        if path == "helper":
            record["max_rel_diff"] = result.pop("max_rel_diff")
        record[path] = result
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
