# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Wall time per GMRES iteration, host and device small-solve backends.

    python gbench.py ARCH                    table: kahan and pairwise, 3 sizes, twice
    python gbench.py ARCH N BACKEND          kernel-profiler count table of one solve
"""
import sys, time, taichi as ti
prof = len(sys.argv) > 2
ti.init(arch=getattr(ti, sys.argv[1]), default_fp=ti.f64, kernel_profiler=prof, offline_cache=False)
from tisolvers.linear import GMRESSolver, LayoutSpec
def run(n, backend, mode="kahan", iters=200):
    s = GMRESSolver(LayoutSpec(1, (n,), "scalar", 2), restart=20, reduction_mode=mode, small_solve_backend=backend)
    @ti.kernel
    def op(y: ti.template(), v: ti.template()):
        for i in v:
            y[i] = (1.0 + (i % 97) * 0.01) * v[i] + 0.3 * v[(i + 1) % v.shape[0]]
    s.set_operator(op); b, x = s.build_and_place("b", "x"); s.finalize(); b.fill(1)
    s.solve(b, x, rtol=0, atol=0, maxiter=40); ti.sync(); x.fill(0)
    if prof: ti.profiler.clear_kernel_profiler_info()
    t = time.perf_counter(); r = s.solve(b, x, rtol=0, atol=0, maxiter=iters); ti.sync(); dt = time.perf_counter() - t
    return 1e6 * dt / max(r[1], 1), r[1]
if prof:
    print(run(int(sys.argv[2]), sys.argv[3], iters=40)); ti.profiler.print_kernel_profiler_info("count"); sys.exit()
for rep in range(2):
    for mode in ("kahan", "pairwise"):
        for n in (4096, 262144, 4194304):
            print("GMRES", mode, n, " | ".join(f"{bk} {run(n, bk, mode)[0]:8.1f} us/it" for bk in ("host", "device")), flush=True)
