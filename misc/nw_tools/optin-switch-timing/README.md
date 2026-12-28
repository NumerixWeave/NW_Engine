# Opt-in switch timing

Times the same NumerixWeave production entry point with an opt-in switch off
and on, in two fresh processes, and checks that both give the same results.

## Run

Set `NW_PUBLIC` to a NumerixWeave source tree, including its tests, and
`PYTHON` to an NW Engine interpreter with the application and test
dependencies. Run from this directory.

```sh
bash run_all.sh cpu --probe
bash run_all.sh cuda czm czm-newton single-plane two-plane quad4 quad8 > cuda.jsonl
"$PYTHON" -B table.py cuda.jsonl
```

Omit the row list to select every switch. A switch missing from the tree gives
an error record ending in "not in this tree"; the sweep continues and exits
nonzero.

| Row | Timed work on both sides | Switch readback |
|---|---|---|
| czm | Composite local CZM: scalar-law Newton solve, drive derivative and tangent, on the axis-aligned and oblique loading fixture (switch: module flag `CompositeLocalCZM_ti.FACTOR_REUSE`) | Solver scratch blocks' factor-reuse flag |
| czm-newton | Same solve with tangent and drive derivative disabled | Same scratch flag |
| single-plane, two-plane | Invalidate, then call `SimData.Apply_C_deps` K times on alternating frozen directions, composite or yarn domain (switch: `SimData(cache_cohesive_jump_inverses=...)`) | SimData option, cache presence and one build per invalidation when enabled |
| quad4, quad8 | `MechanicalOperatorPartial.update_operator` then K `apply_A` calls on cohesive interface patches (switch: `CohesiveInterface(tangent="matrix_free")`) | Interface `matrix_free_tangent` |
| plastic | Nixon first plastic increment through the portability fixture's batched `update_with_tangent` (switch: module flag `anisotropic_plasticity.KNOT_TANGENT_FACTOR_REUSE`, read at compile time) | Module flag |
| hourglass | Warped small-strain HEX8 manager, `Calc_Element_Stiffness` then K `Mat_Vec_Ku` calls (switch: `enable_hourglass_factored_tangent()`) | Integrator's `_hg_factored_tangent` flag |

## What is measured

Each JSON line covers one process pair. Each side starts with its own empty
offline cache. First seconds cover the first synchronized execution of the
whole timed workload, compilation included. Setup, field export and comparison
are outside the timer. Warm seconds are the median of 20 synchronized whole
executions. The regular sweep uses three independent pairs per size (4,096 and
262,144) and K = 1, 10, 50 for the jump and element rows. Probe mode uses one
pair, size 8, K = 1 and two warm repeats.

`table.py` reports the median paired warm on/off ratio and each side's median
first seconds; a ratio below one means the enabled path was faster. Failed
comparisons have no ratio. Every compared field must be finite. The element
tolerance is 1e-10 times the peak absolute off value; the constitutive and
jump tolerance is 1e-12 plus 1e-9 times that peak. CZM and plastic also check
convergence.

Worker environment: the harness sets its own cache and temporary directories
and removes `TI_ARCH`, `TI_DEFAULT_FP`, `TI_FAST_MATH`, `TI_ENABLE_FALLBACK`,
`TI_OFFLINE_CACHE` and `TI_OFFLINE_CACHE_FILE_PATH`, and for the plastic row
also `TI_ADVANCED_OPTIMIZATION` and `TI_CFG_OPTIMIZATION` (the plastic fixture
runs with both off). Every other `TI_*` variable is passed to the workers.

## Needs

NW Engine (f64), NumPy, pytest, and a NumerixWeave tree with `ticonstit`,
`tifft` and `tifem` and their tests (the fixtures are imported from
`libs/ticonstit/tests` and `apps/tifem/tests`). The harness puts the tree's
`libs/*/src` and `apps/*/src` on the path itself (see
[NumerixWeave source folders](../README.md#numerixweave-source-folders)). A
custom hourglass size must be a perfect cube (the default sizes are).

## Limits

These measurements exclude a full mechanical solve. The interface rows use a
diagonal bulk stand-in on both sides. Probe timings have two warm repeats and
one process pair: they show execution and agreement only.
