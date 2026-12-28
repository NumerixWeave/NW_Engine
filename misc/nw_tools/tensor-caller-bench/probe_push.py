# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Measure first launches of the push caller and its isolated operations."""
import argparse
from functools import partial, update_wrapper
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

POINTS = 4096
FULL = ("helper_native", "helper_inline", "reference")
CASES = FULL + ("stress", "c4", "flat81_to_t4", "mode2_native", "mode2_inline",
                "t4_to_flat81", "geometric", "material")


def first_launch(case, arch, sites):
    import taichi as ti

    tensors = ti.nw.tensors
    version = ti.nw.CAPABILITIES_VERSION
    if version < 11:
        raise RuntimeError(f"probe requires capabilities 11 or later, found {version}")
    if case in FULL:
        import tbench

        args = SimpleNamespace(arch=arch, sites=sites, points=POINTS, repeats=1,
                               row="push", worker="reference" if case == "reference" else "helper")
        # Bind the Python-only selector while keeping tbench's kernel builder.
        mode2 = tensors.tensor4_mode2
        selected = update_wrapper(partial(mode2, inline=case == "helper_inline"), mode2)
        with patch.object(tensors, "tensor4_mode2", selected):
            result = tbench.worker(args)
        return result["first_launch_s"]

    import numpy as np
    public = Path(os.environ["NW_PUBLIC"]).resolve(strict=True)
    sys.path[:0] = [str(p) for p in sorted(public.glob("libs/*/src"))]
    import ticonstit
    if not Path(ticonstit.__file__).resolve().is_relative_to(public):
        raise RuntimeError("ticonstit did not load from NW_PUBLIC")
    from ticonstit.HyperElastic import StVenantKirchhoff
    from ticonstit.utils.math_utils import R4

    fp = ti.f64
    ti.init(arch=getattr(ti, arch), enable_fallback=False, default_fp=fp,
            fast_math=False, offline_cache=False, kernel_profiler=False, debug=False)
    law = StVenantKirchhoff(K=2.1, mu=0.8, ti_type=fp)
    rng = np.random.default_rng(2606)
    # Follow tbench's RNG order (copy field, then deformation gradients).
    flat_data = rng.normal(size=(257, 81))
    f_data = np.eye(3) + 0.04 * rng.normal(size=(257, 3, 3))
    mat = ti.types.matrix(3, 3, fp)
    t4 = tensors.T4(fp)

    def field(typ, data):
        out = typ.field(shape=POINTS)
        out.from_numpy(np.resize(data, (POINTS, *data.shape[1:])))
        return out

    F = flat = C = stress = None
    c4 = law._C4_numpy()
    if case in ("stress", "mode2_native", "mode2_inline", "material"):
        F = field(mat, f_data)
    if case in ("material", "flat81_to_t4"):
        flat = field(R4, c4.reshape(1, 81))
    if case in ("mode2_native", "mode2_inline", "t4_to_flat81"):
        C = field(t4, c4.reshape(1, 9, 9))
    if case == "geometric":
        flat = field(R4, flat_data)
        stress = field(mat, np.stack([law.stress(f) for f in f_data]))

    typ = {"stress": mat, "flat81_to_t4": t4, "mode2_native": t4,
           "mode2_inline": t4}.get(case, R4)
    outputs = tuple(typ.field(shape=POINTS) for _ in range(sites))
    inline = case == "mode2_inline"

    @ti.func
    def evaluate(p):
        if ti.static(case == "stress"):
            return law.stress_ti(F[p])
        elif ti.static(case == "c4"):
            return law._C4_ti()
        elif ti.static(case == "flat81_to_t4"):
            return tensors.flat81_to_t4(flat[p])
        elif ti.static(case in ("mode2_native", "mode2_inline")):
            f = F[p]
            return tensors.tensor4_mode2(C[p], f, f, inline=inline)
        elif ti.static(case == "t4_to_flat81"):
            return tensors.t4_to_flat81(C[p])
        elif ti.static(case == "geometric"):
            tangent, s = flat[p], stress[p]
            for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                tangent[27*i + 9*j + 3*k + l] += ti.cast(i == k, fp) * s[l, j]
            return tangent
        else:
            f, c = F[p], flat[p]
            tangent = R4(0.0)
            for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                val = 0.0
                for m, n in ti.ndrange(3, 3):
                    val += f[i, m] * c[27*m + 9*j + 3*l + n] * f[k, n]
                tangent[27*i + 9*j + 3*k + l] = val
            return tangent

    @ti.kernel
    def run():
        for i in range(POINTS):
            for site in ti.static(range(sites)):
                outputs[site][i] = evaluate((i + site) % POINTS)

    ti.sync()
    start = time.perf_counter()
    run()
    ti.sync()
    return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3, metavar=("CASE", "ARCH", "SITES"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        case, arch, sites = args.worker
        seconds = first_launch(case, arch, int(sites))
        print(json.dumps(dict(case=case, arch=arch, sites=int(sites), points=POINTS,
                              dtype="f64", offline_cache=False, first_launch_s=seconds),
                         allow_nan=False))
        return

    env = dict(os.environ, TI_OFFLINE_CACHE="0")
    env.pop("TI_ARCH", None)
    for arch in ("cpu", "cuda"):
        for sites in (1, 2, 4):
            for case in CASES:
                cmd = [sys.executable, "-B", __file__, "--worker", case, arch, str(sites)]
                output = subprocess.check_output(cmd, env=env, text=True)
                record = json.loads(output.splitlines()[-1])
                print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
