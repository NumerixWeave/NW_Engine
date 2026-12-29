# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Time the parts of one CG iteration of tisolvers, sample by sample.

    python steptime.py ARCH [N ...]          default sizes 4096 262144 4194304

Per size, the device recurrence is timed in four ways (A: operator plus the
returning step kernel; B: the same with a void step kernel and a field read;
C and D: A and B with a synchronization between the operator and the step,
reported as two parts), the host recurrence as E, and a whole solve as F
(wall microseconds per iteration). Each tab-separated line has the median,
10th and 90th percentile in microseconds over up to 2,000 iterations.
"""
import sys
from time import perf_counter_ns

import numpy as np
import taichi as ti

from tisolvers.linear import CGPCGSolver, LayoutSpec
from tisolvers.linear.cg_pcg import _BREAK_PRE, _CONT, _CONV

N = 2000


@ti.data_oriented
class TimedCG(CGPCGSolver):
    @ti.kernel
    def void_step(self, x: ti.template()):
        self._rho_dev[None] = self._r2_dev[None]
        self._update_device_residual(x)
        self._advance_direction(self.r, self._r2_dev)


@ti.kernel
def diagonal(y: ti.template(), v: ti.template()):
    for i in v:
        y[i] = (1.0 + (i % 97) * 0.01) * v[i]


def setup(s, b, x):
    x.fill(0)
    s.recompute_residual(s.r, b, x)
    r2 = s.dot(s.r, s.r, _label="cg:r0_norm")
    r0 = r2**0.5
    bnorm = s.dot(b, b, _label="cg:b_norm")**0.5
    if s.stopping(r0, r0, bnorm, 0, 0):
        raise ValueError("initial residual already converged")
    s.copy(s.p, s.r)
    if s.recurrence_backend == "device":
        s._init_cg_device(s._device_threshold(r0, bnorm, 0, 0), r2, r2)
    return r2, r0, bnorm


def device_sample(s, x, split, field_read):
    ti.sync()
    start = perf_counter_ns()
    s.apply_A(s.Ap, s.p)
    if split:
        ti.sync()
        middle = perf_counter_ns()
    if field_read:
        s.void_step(x)
        status = s._step_status[None]
    else:
        status = s._cg_step_device(x)
    end = perf_counter_ns()
    times = (middle - start, end - middle) if split else (end - start,)
    return status, times


def host_sample(s, x, r2, r0, bnorm):
    ti.sync()
    start = perf_counter_ns()
    s.apply_A(s.Ap, s.p)
    curvature = s.dot(s.p, s.Ap, _label="cg:(p.Ap)")
    status = _BREAK_PRE
    if 0 < curvature < float("inf"):
        s._update_x_r_and_r2(x, s.r, r2 / curvature, s.p, s.Ap, s.dot_acc)
        new_r2 = float(s.dot_acc[None])
        if s.stopping(new_r2**0.5, r0, bnorm, 0, 0):
            status = _CONV
        else:
            s.xpay(s.p, new_r2 / max(r2, 1e-300), s.r)
            status = _CONT
        r2 = new_r2
    ti.sync()  # Include completion of the host branch's final xpay.
    elapsed = perf_counter_ns() - start
    return status, (elapsed,), r2


def measure(n, case, s, b, x):
    r2, r0, bnorm = setup(s, b, x)
    samples = []
    split = case in ("C", "D")
    field_read = case in ("B", "D")
    for i in range(1, N + 1):
        if case == "E":
            status, times, r2 = host_sample(s, x, r2, r0, bnorm)
        else:
            status, times = device_sample(s, x, split, field_read)
        samples.append(times)
        if status != _CONT:
            break
        if i % s.residual_replace_period == 0:
            s.recompute_residual(s.r, b, x)
            if case == "E":
                r2 = s.dot(s.r, s.r, _label="cg:residual_replace")
            else:
                s._cg_refresh_r2_device()

    result = "continue" if status == _CONT else f"stopped(status={status})"
    for part, values in enumerate(zip(*samples), 1):
        label = f"{case}{part}" if split else case
        median, low, high = np.percentile(np.asarray(values) / 1000, [50, 10, 90])
        print(n, label, i, result, f"median_us={median:.3f}", f"p10_us={low:.3f}",
              f"p90_us={high:.3f}", sep="\t", flush=True)


def run(n, backend):
    s = TimedCG(LayoutSpec(1, (n,), "scalar", 2), reduction_mode="kahan",
                recurrence_backend=backend)
    s.set_operator(diagonal)
    b, x = s.build_and_place("b", "x")
    s.finalize()
    b.fill(1)
    x.fill(0)
    s.solve(b, x, rtol=0, atol=0, maxiter=s.residual_replace_period)
    if backend == "host":
        measure(n, "E", s, b, x)
        return

    # The ordinary solve only warms the returning kernel.
    setup(s, b, x)
    s.apply_A(s.Ap, s.p)
    s.void_step(x)
    _ = s._step_status[None]
    for case in "ABCD":
        measure(n, case, s, b, x)

    x.fill(0)
    ti.sync()
    start = perf_counter_ns()
    info, iters, _ = s.solve(b, x, rtol=0, atol=0, maxiter=N)
    ti.sync()
    elapsed = perf_counter_ns() - start
    mean = elapsed / (1000 * iters) if iters else float("nan")
    print(n, "F", iters, f"solve_info={info}", f"wall_us_per_iter={mean:.3f}",
          "stopped early" if iters < N else "complete", sep="\t", flush=True)


if __name__ == "__main__":
    ti.init(arch=getattr(ti, sys.argv[1]), default_fp=ti.f64, kernel_profiler=False,
            debug=False, offline_cache=False)
    print("taichi", ti.__version__, sep="\t")
    capabilities = getattr(getattr(ti, "nw", None), "capabilities", lambda: {})()
    if "version" in capabilities:
        print("nw capabilities", capabilities["version"], sep="\t")
    for size in map(int, sys.argv[2:] or (4096, 262144, 4194304)):
        run(size, "device")
        run(size, "host")
    print("DONE")
