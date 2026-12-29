# Solver wall time per iteration

Wall-clock microseconds per Krylov iteration of the NumerixWeave `tisolvers`
solvers on a fixed diagonal (or near-diagonal) operator, comparing the host
and device recurrence or small-solve backends.

| Script | Measures |
|---|---|
| `kbench_warm.py ARCH` | CG and BiCGSTAB, `kahan` and `pairwise` reductions, 32 to 4,194,304 unknowns: time of a 300-iteration solve after a warm solve of the same length, divided by the iterations done. |
| `kbench_warm.py ARCH N BACKEND` | One CG solve of up to 300 iterations with the kernel profiler on, after an untimed warm solve of the same length; the profiler is cleared between the two. Prints the solve's time per iteration and its trace. |
| `gbench.py ARCH` | GMRES(20), both reductions, 4,096 to 4,194,304 unknowns, small solve on host and device, two passes. |
| `gbench.py ARCH N BACKEND` | One GMRES solve of 40 iterations with the kernel profiler on, after an untimed warm solve of 40 iterations; the profiler is cleared between the two. Prints its count table. |
| `steptime.py ARCH [N ...]` | The parts of one CG iteration sample by sample (device recurrence with and without a returned status, with and without a sync between operator and step; host recurrence; a whole solve). See the docstring for the columns. |

## Run

```sh
NW=/path/to/NumerixWeave/source/tree
for d in "$NW"/libs/*/src "$NW"/apps/*/src; do PYTHONPATH=$d${PYTHONPATH:+:$PYTHONPATH}; done
export PYTHONPATH
"$PYTHON" kbench_warm.py cuda
"$PYTHON" steptime.py cuda 262144
```

## Needs

NW Engine (f64), NumPy, and `tisolvers` importable from a NumerixWeave source
tree: every `libs/*/src` and `apps/*/src` folder of the tree on `PYTHONPATH`
(see [NumerixWeave source folders](../README.md#numerixweave-source-folders)). `steptime.py` uses internal members of `CGPCGSolver`
(`_cg_step_device`, `_update_device_residual`, `_advance_direction`,
`_step_status`, `_BREAK_PRE`/`_CONT`/`_CONV` of `tisolvers.linear.cg_pcg`) and
breaks when they change.

## Limits

One run per case, no replicates or spread (except `steptime.py`'s
percentiles). `rtol=atol=0`, so solves run to `maxiter` unless they break
down; a solve that stops early divides by the iterations done. The operators
are trivial, so the figures are launch and reduction cost, not operator cost.
With the kernel profiler on, every task is timed alone and synchronized.
