# Spectral consumer benches

Times NumerixWeave callers of symmetric 3x3 spectral routines on their
reference path and on the native `ti.nw.spectral` path, cold, cache-seeded
and cached, and compares the outputs. `yld_gap_probe.py` checks where the Yld
criterion's analytic and fallback branches switch on either path.

## Run

Set `PYTHON` to an NW Engine interpreter with NumPy, SciPy, pytest and the
caller dependencies. Each family reads its NumerixWeave source tree from its
own variable, so families can be measured on different trees (point them all
at the same tree when it has every adapter):

| Variable | Rows |
|---|---|
| `NW_PUBLIC_DAMAGE` | damage-split, damage-principal |
| `NW_PUBLIC_TISOLVERS` | tisolvers-invsqrt, tisolvers-vcycle |
| `NW_PUBLIC_YLD` | yld-value, yld-gradient, yld-hessian, and `yld_gap_probe.py` |
| `NW_PUBLIC_SYMEIG` | symeig-principal, symeig-values |

From this directory:

```sh
bash run_all.sh cpu --probe
bash run_all.sh cuda --probe
bash run_all.sh cpu > cpu.jsonl
bash run_all.sh cuda > cuda.jsonl
"$PYTHON" -B yld_gap_probe.py > gaps.jsonl
```

Append row names to select a subset. Each full sweep runs three independent
replicates at both sizes. The V-cycle row uses the unit test's fixed 64-node,
192-DOF HEX8 problem. Probe mode uses one replicate, 20 points for fields, two
warm launches and a cold process for each path. Each case writes one JSON
record; errors set the final exit status while later cases continue.

## What is measured

Damage, tisolvers and Yld fill only their own qualified-operation set for the
dtype and backend. For MechBase the reference forces its capability predicate
false; native uses the real predicate and the default method. Cold and seed
workers require an observed compile-time decision matching the requested path;
a cached worker can reuse compiled code, in which case a missing observation
is recorded as null. Each path has a private cache. Cold has the offline cache
off. Seed resets Taichi and must leave a compiled cache file for the next
fresh worker.

Times are synchronized seconds; warm timings are medians of 20 launches. The
V-cycle row times only the solve from a zero initial guess (no hierarchy setup
or residual check), reports iterations and seconds per iteration, checks the
reported and recomputed residuals against the fixture limit, and compares
solutions with its L2 error bound.

Field outputs use the maximum component error divided by the peak absolute
reference component. Tolerances: 1e-10; 1e-7 for Yld Hessians; 1e-4 for f32
principal strains. Damage includes diagonal uniaxial and zero states in the
mixed field. MechBase records non-finite component counts before comparing
mutually finite entries; it sorts eigenpairs and compares direction projectors
for separated roots and reconstructed matrices near isotropy, where single
directions can change. A null difference means no mutually finite entries.

The gap probe (untimed) uses the Yld tests' isotropic transforms, traceless
target spectra and a fixed rotation. Its 400 target gaps span the criterion's
threshold ±256 f64 epsilons. Per gap it records both measured centre gaps,
branch agreement and the largest absolute component differences. Each decision
vector is the centre's analytic-gradient flag followed by the six analytic
Hessian-column flags; a flip means at least one decision differs. Empty
groups have null maxima.

Worker environment: the harness sets its own cache and temporary directories
and removes `TI_ARCH`, `TI_OFFLINE_CACHE`, `TI_OFFLINE_CACHE_FILE_PATH`,
`TI_FAST_MATH` and `TI_DEFAULT_FP`. Every other `TI_*` variable is passed to
the workers.

## Needs

NW Engine with `ti.nw` capabilities 18 or later for the native path; NumPy,
SciPy, pytest; NumerixWeave trees with `ticonstit` and `tisolvers` and their
unit tests (the fixtures are loaded from `libs/*/tests`). The harness puts
each tree's `libs/*/src` on the path itself (see
[NumerixWeave source folders](../README.md#numerixweave-source-folders)).

## Limits

A populated cache does not prove a hit for every kernel. The rows time the
spectral call sites in isolation, not whole solves. Cross-path flip counts of
the gap probe need a native run.
