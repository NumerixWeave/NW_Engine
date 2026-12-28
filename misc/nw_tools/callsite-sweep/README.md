# Call-site sweep: one kernel against staged kernels

Measures the first launch of a synthetic tensor caller as its number of call
sites N grows, in several kernel layouts, and records the engine's scoped
profiler for the compiling run. It is also the staging harness: the same
stages apply to a real caller once its body is put behind `sites.build`.

## The caller

`sites.py`. One site takes a per-point state (A, C) to the next: A is a
symmetric positive definite 3x3 matrix, C a fourth-order tensor in 9x9
storage. The site calls only `ti.nw` operations (`spectral.sym_eig3`,
`spectral.spd_log`, `spectral.dlog_full`, `tensors.tensor4_compose`,
`tensors.tensor4_mode2`, `tensors.tensor4_apply`), then rescales so the state
stays of order one. Site k uses its own weight (0.10 + 0.01 k), so the sites of
a chain are different code. The chain feeds each site's output to the next.

| Variant | Layout | Kernels compiled |
|---|---|---|
| `single` | all N sites inline in one kernel | 1 |
| `staged` | one kernel per site; the state passes through fields (two buffers alternate) | N |
| `staged2` | one kernel per pair of sites (N >= 4 in the sweep) | N/2 |
| `loop` | one stage kernel launched N times in place, the weight a run-time argument, after a copy kernel | 2 |
| `func-real` | one kernel with N calls of one `ti.real_func` (not inlined), the weight a run-time argument | 1 |

`--method` selects the eigen method of `sym_eig3`: `default` (the engine's
default) or a named one. The sweep runs every variant with the default method.

## What is recorded

`cbench.py`, one JSON line per variant. Each stage is a fresh interpreter with
a private cache directory per variant:

- `cold`: offline cache on, empty directory. Must leave a `.tic` file.
- `cached`: offline cache on, the directory left by `cold`.
- `nocache` (only with `--nocache` or `NOCACHE=1`): offline cache off.

Per stage: `first_launch_s` (all stages of the caller, synchronized, and
`first_launch_by_stage_s`), `warm_median_s` and `warm_min_s` of 20
synchronized repeats of the whole caller, non-finite counts, engine identity.
The input fields are filled before the clock starts. Each later stage's
outputs are compared with the variant's first stage (`cold`, or `nocache`
when that stage runs), and each variant's `cold` output with that of `single`
from the same invocation (`max_rel_diff`, bound 1e-10 in f64, 1e-4 in f32).

Compile profile: `ti.profiler.clear_scoped_profiler_info()` just before the
first launch and `ti.profiler.print_scoped_profiler_info()` just after it. The
scoped profiler prints from C++ to stdout, so the worker points file
descriptor 1 at a file for the call. The raw trees (all threads) are kept in
the directory given by `--profile-dir`; `run_all.sh` passes `PROFILE_DIR`
(default `profiles-<arch>/`) to every call, while a direct `cbench.py` call
without `--profile-dir` keeps none. The JSON carries `profile`: seconds per
scope name summed over all threads and all places in the tree (inclusive, so
parents and children both appear; a scope under a same-named scope is counted
once), as `wrappers_s` for the wrapper scopes, `top_scopes_s` for at most the
14 longest other scopes, and `replace_all_usages_with` (seconds and calls)
separately. The harness sets `TI_NW_CUDA_JIT_STATS=1` for every worker on
both backends and stores the line the engine prints on stderr
(`cuda_jit_stats`), if any.

Worker environment: the harness sets its own cache and temporary directories,
sets `TI_NW_CUDA_JIT_STATS=1` (replacing an inherited value) and removes
`TI_ARCH`, `TI_OFFLINE_CACHE`, `TI_OFFLINE_CACHE_FILE_PATH`, `TI_FAST_MATH`
and `TI_DEFAULT_FP`. Every other `TI_*` variable is passed to the workers.

## Run

```sh
export PYTHON=/path/to/engine/venv/bin/python
bash run_all.sh cpu --probe        # 20 points, 2 repeats, N = 1 2, one replicate
bash run_all.sh cuda --probe
bash run_all.sh cuda > cuda.jsonl  # N = 1 2 4 8, three replicates, 4,096 points
bash run_all.sh cpu  > cpu.jsonl
"$PYTHON" table.py cuda.jsonl
```

Environment: `SITES` ("1 2 4 8"), `REPS` (3), `POINTS` (4096), `NOCACHE=1`,
`PROFILE_DIR`, `CALLSITE_WORK` (scratch directory for the workers, default
this directory). One case:
`"$PYTHON" -B cbench.py cuda --sites 4 --variants single,staged --profile-dir profiles-cuda`.

## Needs

NW Engine with `ti.nw` capabilities 18 or later (`ti.nw.spectral` and
`ti.nw.tensors` as above), NumPy. Where the installed wheel has an older
`ti.nw`, copy the installed `taichi` package to a scratch folder, copy the
source tree's `python/taichi/nw/` over its `nw/` and put the folder on
`PYTHONPATH`; the native library must still provide the operations used.

## Limits

- One synthetic caller; it is not a production caller.
- The scoped profiler has no scope inside LLVM: `llvm_module_pass` is one
  figure. Each printed line is rounded to about four significant digits.
- A warm comparison needs a larger `POINTS` on a quiet machine; 4,096 points
  is a compile measurement.
