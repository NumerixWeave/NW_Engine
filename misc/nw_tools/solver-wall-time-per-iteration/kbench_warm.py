# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Wall time per CG and BiCGSTAB iteration, host and device recurrences, after a warm solve.

    python kbench_warm.py ARCH               table: kahan and pairwise, 4 sizes
    python kbench_warm.py ARCH N BACKEND     kernel-profiler trace of one CG solve
"""
import sys, time, numpy as np, taichi as ti
arch = getattr(ti, sys.argv[1]); prof = len(sys.argv) > 2
ti.init(arch=arch, default_fp=ti.f64, kernel_profiler=prof, offline_cache=False)
from tisolvers.linear import BiCGSTABSolver, CGPCGSolver, LayoutSpec
def run(cls, n, backend, iters=300, mode="kahan"):
    s = cls(LayoutSpec(1, (n,), "scalar", 2), reduction_mode=mode, recurrence_backend=backend)
    @ti.kernel
    def op(y: ti.template(), v: ti.template()):
        for i in v:
            y[i] = (1.0 + (i % 97) * 0.01) * v[i]
    s.set_operator(op); b, x = s.build_and_place("b", "x"); s.finalize(); b.fill(1)
    s.solve(b, x, rtol=0, atol=0, maxiter=iters); ti.sync(); x.fill(0)
    if prof: ti.profiler.clear_kernel_profiler_info()
    t = time.perf_counter(); r = s.solve(b, x, rtol=0, atol=0, maxiter=iters); ti.sync(); dt = time.perf_counter() - t
    return 1e6 * dt / max(r[1], 1), r[1], getattr(s, "_num_partials", None)
if prof:
    n = int(sys.argv[2]); print(run(CGPCGSolver, n, sys.argv[3])); ti.profiler.print_kernel_profiler_info("trace"); sys.exit()
for cls in (CGPCGSolver, BiCGSTABSolver):
    for mode in ("kahan", "pairwise"):
        for n in (32, 4096, 262144, 4194304):
            row = []
            for backend in ("host", "device"):
                us, it, p = run(cls, n, backend, mode=mode); row.append(f"{backend} {us:8.1f} us/it ({it} it, partials {p})")
            print(cls.__name__, mode, n, " | ".join(row), flush=True)
