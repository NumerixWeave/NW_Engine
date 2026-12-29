# Tensor route bench

Times NumerixWeave callers whose tensor contractions can go through a `ti.nw`
adapter, once on the reference route and once on the native route (and a copy
kernel for the point rows), cold, cache-seeded and cached, and compares the
outputs.

## Run

From this directory, with absolute paths:

```sh
export PYTHON=/path/to/engine/venv/bin/python
export NW_PUBLIC=/path/to/NumerixWeave/source/tree
bash run_all.sh cuda --probe
bash run_all.sh cpu --probe
bash run_all.sh cuda > cuda.jsonl
bash run_all.sh cpu > cpu.jsonl
```

The driver writes one JSON object per row, size and replicate (three
replicates per backend). The probe uses four material points, the fixed fiber
fixture and a 3x3x3 two-phase sample of FFT demo 05, one replicate, the cold
stage only (no seed or cached worker) and one warm sample. A failed case gets
an `error` field; the driver continues and exits nonzero after the sweep. In a
probe an omitted deck also gets an `error`, since it has no numerical
comparison; in a full sweep an `omitted` deck record is not a failure.
Diagnostics go to stderr. To rerun selected rows:
`bash run_all.sh cuda fiber-store fiber-acoustic svk-deck` (also after `--probe`).

## Rows

- **svk**: 65,536 and 262,144 deformation gradients. Stores the SVK first
  Piola stress and applies its flat tangent to a perturbation. Only the inner
  stress contraction uses the selected adapter.
- **spectral**: same sizes, the spectral material with AT2 degradation at fixed
  damage 0.35, tangent applied to a perturbation at a symmetric strain. Point
  rows tile up to 257 deterministic inputs. The copy row reads and writes a 3x3
  field for each output.
- **fiber-store** and **fiber-acoustic**: the tifft bridge's stiffness refresh
  and history update, timed separately, on the fixed 3x3x2 coarse fixture of
  the fiber-rupture pair test (three single-voxel pair records). The builder
  has no size parameter; record sizes are in `pair_record_voxels`. The history
  call also refreshes stiffness at entry and exit.
- **svk-deck**: FFT demo 05 (31³ microstructure) with its unit-shear step, plus
  20 appended steps alternating shear 0.95 and 1.0. Times cover each strategy
  step through field output. The first full CUDA step has a ten-minute
  deadline from deck setup; a missing deck dependency or a missed deadline
  gives an `omitted` record. The probe uses one later step.

## Reading a record

Each path has a private cache directory. `cold` runs with the offline cache
off; a separate fresh worker seeds the cache; a third measures `cached` after
the seed worker has finalized Taichi and exited. If the assigned directory
holds no nonempty `.tic` file, the path records `cached.available=false`, the
reason and the observed cache configuration. All stages use f64 with fast math
and backend fallback off. Only one adapter's qualified set is filled, and the
selector's returns during cold compilation are checked for each path.

- `first_launch_s` includes the first synchronized call. Fiber attachment
  already calls refresh, so `attach_refresh_s` gives the first launch for each
  pair record; `pair_history_first_s` the first pair history kernels.
- `warm_median_s`, `warm_min_s`, `warm_max_s`: synchronized calls in seconds.
  Point rows: 200 warm-up calls and 200 samples; fiber rows: 20 of each; the
  deck: the 20 later steps, with the first later step also reported alone. Its
  iteration pairs are [linear Krylov, Newton].
- `capabilities_version`, `engine_commit` and `numerixweave_commit` identify the
  code. `native_taken` requires a native selector return during cold
  compilation; `compiled_selectors` names the observed kernels.
- `comparisons`: maximum component error divided by a reference magnitude for
  each field and stage; the top-level error and bound are those of the worst
  field; every field must pass its own bound and be finite. With ε the f64
  epsilon: point rows 18ε times a per-point input envelope; store 8ε times the
  peak scaled stiffness per voxel; acoustic 80ε times the largest entry of
  |N|ᵀ|C||N|; history 512ε times the larger of the reference history and the
  stiffness times the squared peak strain; the deck's PK1 checksum (nine
  component sums per step) 512ε times the largest absolute component sum.
- Require `numerical_pass` and, for the deck, `iterations_equal`.

Worker environment: the harness sets its own cache and temporary directories
and removes `TI_ARCH`, `TI_OFFLINE_CACHE`, `TI_OFFLINE_CACHE_FILE_PATH`,
`TI_FAST_MATH` and `TI_DEFAULT_FP`. Every other `TI_*` variable is passed to
the workers.

## Needs

NW Engine with `ti.nw` capabilities 10 or later for the native route; a
NumerixWeave tree with `ticonstit` and `tifft` (and its tests and
`examples/fft/demos/05_hyperelasticity_homogenization`). The tifft rows need
its normal runtime including PyTorch, PyVista/VTK, pydantic and SymPy; the
fiber test helper also imports pytest and PyYAML and reads HDF5 through h5py.
The CUDA deck needs CUDA-enabled PyTorch. The harness puts the tree's
`libs/*/src` and `apps/*/src` on the path itself (see
[NumerixWeave source folders](../README.md#numerixweave-source-folders)).

## Limits

A populated cache directory does not prove a cache hit for every kernel. The
point and fiber rows contain no iterative solver; the history and solver
bounds are fixture-level checks. Not covered: f32, oriented SVK, corotational,
GTN and Hencky routes, full fiber-channel solves, memory counters.
