# Tensor caller bench

Times `ti.nw.tensors` helpers in place of the tensor code at six NumerixWeave
call sites, against the NumerixWeave reference and a copy kernel, and checks
that helper and reference agree. `probe_push.py` measures the first launch of
the push caller and of each of its operations in isolation.

## Run

```sh
export PYTHON=/path/to/engine/venv/bin/python
export NW_PUBLIC=/path/to/NumerixWeave/source/tree
bash run_all.sh cuda > cuda.jsonl
bash run_all.sh cpu > cpu.jsonl
"$PYTHON" -B probe_push.py > push.jsonl      # from this directory
```

A single case: `"$PYTHON" -B tbench.py elastic cpu 4096 1 0 --repeats 2`
(row, arch, points, sites, process). Diagnostics go to stderr. The driver
stops at a failed worker; completed JSON lines remain usable.

## Rows

Paths are relative to `libs/ticonstit/src/ticonstit` of the NumerixWeave tree.
All rows are f64.

| Row | Reference | Helper replacement |
|---|---|---|
| elastic | `Stress_models/ElasticField.py`, `eval_pk2_gp`: Green strain and PK2 stress from a per-point minor-symmetric stiffness with doubled shear columns | `voigt_to_mandel` on the stiffness, `tensorial_to_mandel` on the strain, `tensor4_apply`, `mandel_to_tensorial` |
| full | `utils/math_utils.py`, `R4_contract_R2` (flat-81 contraction with a full 3x3) | `flat81_to_t4` then `tensor4_apply` |
| split | `GTN/generalized_phase_field.py`, `split_spatial_tangent` (mean-stress switch) | build L, `tensor4_compose(L, voigt_to_mandel(C))`, `mandel_to_voigt` |
| store | `CompositeBoxelMandel.py`, `mandel_to_pattern2_ti` | `mandel_to_voigt` |
| acoustic | `CompositeBoxelMandel.py`, `acoustic_mandel_ti` | `acoustic(C, n)` |
| push | `HyperElastic.py`, `StVenantKirchhoff.eval_pk1` tangent | `flat81_to_t4`, `tensor4_mode2(C, F, F)`, `t4_to_flat81`, plus the geometric term delta_ik S_lj in flat order |

## What is measured

Each backend produces 162 records (six rows x three sizes x three site counts
x three replicates). Within each replicate, helper, reference and copy each
start in a fresh interpreter with the offline cache and fast math off and
backend fallback forbidden. Initialization, field population and the accuracy
check are outside the timers; each timer ends after a device sync. Warm-up uses
as many untimed calls as measured calls.

| JSON field | Meaning |
|---|---|
| row, arch, dtype | Caller row, backend, scalar type (f64). |
| points, sites, process, repeats | Field length, statically expanded calls per point, replicate 0-2, warm samples (CPU 200, CUDA 20). |
| helper, reference, copy | Per path: `first_launch_s` (compilation and first execution), `warm_median_s` (median synchronized launch), `capabilities_version`, `engine_commit`. |
| max_rel_diff, dtype_epsilon | Maximum over points and sites of the max-component absolute error divided by the maximum absolute reference component at that point (floored at the smallest normal f64). Non-finite output fails the case. |

Seed 2606 generates 257 dense fixtures tiled into full-size fields. Each static
call uses a different cyclic offset and writes its own output field. Elastic
uses a coupled positive-definite stiffness and nonsymmetric deformation
gradients; full uses independent entries for the two index orders; split
exercises both signs of mean stress; acoustic uses unit oblique normals; push
uses the isotropic SVK stiffness. Copy reads and writes one tensor of the
output shape per point per site: a streaming baseline with the same stores. A
reference at or below copy time is inconclusive. The bench reports
`max_rel_diff` without a bound and exits 0 whatever its value; as a
fixture-level numerical check, require `max_rel_diff` at most
128 x `dtype_epsilon`.

Worker environment: workers inherit the caller's whole environment, including
temporary and cache directory variables and every `TI_*` variable; they run
with the offline cache off, and `probe_push.py` also sets `TI_OFFLINE_CACHE=0`.

`probe_push.py` writes 66 JSON lines (CPU and CUDA, one, two and four sites,
eleven cases), each from a fresh process with the offline cache off.
`first_launch_s` spans compilation and the first synchronized run on 4,096 f64
points. The full cases (`helper_native`, `helper_inline`, `reference`) use
tbench's worker. Each piece writes its own field per site; `c4` times the
stiffness construction alone. Compare each piece's seconds and its 2/1 and 4/2
site-time ratios with both full paths: ratios above two mean superlinear
growth. Field traffic and constant folding differ in isolation, so adding
piece times does not attribute compiler passes.

## Needs

NW Engine with `ti.nw` capabilities 10 or later (11 for `probe_push.py`),
NumPy, and a NumerixWeave source tree with `ticonstit`; the bench puts the
tree's `libs/*/src` on the path itself (see
[NumerixWeave source folders](../README.md#numerixweave-source-folders)).

## Limits

The bench isolates call boundaries. It omits full mesh solves, state
evolution, register or spill counts and f32. Timings cannot establish a route
change for other material laws. The 1,048,576-point four-site push row stores
four flat-81 outputs on each side of the accuracy comparison and needs several
GiB of free memory.
