# Hencky adapter bench

Times the Hencky spectral functions of NumerixWeave and the Hencky plasticity
brick on their reference path and on the native `ti.nw.spectral` path, and
checks that both give the same results.

## Run

From this directory, with `PYTHON` set to an NW Engine interpreter and
`NW_PUBLIC` to the absolute path of a NumerixWeave source tree:

```sh
bash run_all.sh cpu --probe
bash run_all.sh cuda --probe
bash run_all.sh cpu > cpu.jsonl
bash run_all.sh cuda > cuda.jsonl
```

A trailing row list (`fn-log-dlog`, `fn-exp`, `brick`) selects cases. A full
backend sweep writes 36 JSON lines: three rows, two input fields, 4,096 and
262,144 points, three independent replicates. A probe uses 20 points, two
warm launches, one replicate and cold workers only. One case:
`"$PYTHON" -B rbench.py cpu --row brick`.

## Needs

- NW Engine with `ti.nw` capabilities 18 or later for the native path, NumPy.
- A NumerixWeave source tree with `ticonstit` under `libs/*/src`, including
  `ticonstit.utils.tensor_spectral` with its spectral adapter
  (`SPECTRAL_QUALIFIED`, `spectral_selected_path`) and
  `ticonstit.bricks.hencky_anisotropic`. The harness puts the tree's
  `libs/*/src` on the path itself (see
  [NumerixWeave source folders](../README.md#numerixweave-source-folders)).

## What is measured

The regular deformation gradient interpolates smoothly between small strain
and the plastic deformation of the native-helper unit test; the mixed input
sets every tenth point to identity. The function rows take the logarithm and
its full derivative of B = F Fᵀ, or the exponential of B − I. The brick uses a
J2 criterion and Voce hardening; each timed update starts from identity
deformation and elastic history with zero plastic strain, and the readback
checks that both elastic and plastic points occurred.

Reference keeps the spectral qualified set empty. Native fills only that set
with the four f64 operations on the backend in use. Cold and cache-seed
workers require the requested selector decision inside the timed kernel. Each
path has its own cache. The seed worker finalizes Taichi and must leave a
nonempty `.tic` file before the fresh cached worker starts.

Times are synchronized seconds. The cold first launch has the offline cache
off; the warm median covers the next 20 launches. Input setup, finite checks
and output transfers are outside the timers. For each output the relative
difference is the largest absolute component difference over all points
divided by the peak absolute reference component (floored at the smallest
normal f64). Tolerances: 1e-10 for function outputs, 1e-9 for brick outputs.
All differences use the cold reference output as baseline, including the
reference cache check. A failed case records `errors` and the driver
continues, exiting nonzero after the sweep.

Worker environment: the harness sets its own cache and temporary directories
and removes `TI_ARCH`, `TI_OFFLINE_CACHE`, `TI_OFFLINE_CACHE_FILE_PATH`,
`TI_FAST_MATH` and `TI_DEFAULT_FP` (it sets those itself). Every other `TI_*`
variable is passed to the workers.

## Limits

- A populated cache does not prove a hit for every kernel. If a cached worker
  does not reach the selector, its `path_taken` is null and the seed records
  the observed decision.
- f64 only; one synthetic loading path; no full solve.
