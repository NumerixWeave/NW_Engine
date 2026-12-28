# Local solver bench

Times small dense per-point solves of NumerixWeave (LU and Cholesky of 4x4 to
9x9 matrices) against `ti.nw.solvers.lu_factor/lu_solve` and
`cholesky_factor/cholesky_solve`, with a memory-traffic copy kernel as
baseline, one case per process.

## Run

```sh
export PYTHON=/path/to/engine/venv/bin/python
export NW_PUBLIC=/path/to/NumerixWeave/source/tree
bash run_all.sh cpu        # every row, path and size -> out/cpu.jsonl
bash run_all.sh cuda
bash run_lu.sh cuda        # LU rows with inline policy and unscaled solve -> out/lu-cuda.jsonl
"$PYTHON" lsbench.py --compare out/cuda.jsonl out/cuda.jsonl
```

The scripts run from `NW_PUBLIC`, set `PYTHONPATH` to its `libs/*/src` and
`apps/*/src` (replacing any inherited value), unset `TI_ARCH` and launch three
processes (0-2) per variant. Results are appended to `out/` in this directory
(ignored by git); a failing case adds one line with its last error to
`out/<arch>.errors` (`out/lu-<arch>.errors` for `run_lu.sh`) and the sweep
continues. The scripts exit 0 even when cases failed: check the errors file.
One case (append-only `--out`; a direct call needs `NW_PUBLIC`'s folders on
`PYTHONPATH`, see
[NumerixWeave source folders](../README.md#numerixweave-source-folders)):
`"$PYTHON" lsbench.py --row A --arch cpu --dtype f64 --path native --points 4096 --out a.jsonl`.

`--compare A B` reads the records of both files together and pairs each
native record with the reference and copy records of its case, so it takes
one mixed-path JSONL twice or two files that hold the paths between them. It
prints warm median
ratios, reference and native times minus the copy time, and the largest
relative checksum difference (sum or max abs). It pairs by size, dtype, arch,
permutation and process. Inline-only runs share the default-policy reference
and copy of their case.

## Rows

NumPy seed 2606 generates strictly diagonally dominant LU matrices and
symmetric positive definite Cholesky matrices; all paths receive identical
inputs. For A, B and F, `--permute` shifts the rows of each matrix and RHS
cyclically by one, which keeps the solution and forces pivot swaps.

- A: `ticonstit.bricks.dense7.solve7` and `solve7_multi6` with distinct matrices.
- B: `CompositeLocalCZM_ti._gauss_solve6` with 1 and 6 RHS columns on distinct
  matrices. Native B uses a vector for the first solve and stores a one-column result.
- C: one assembly and one Mandel apply. Reference calls `_invert_blocks` and
  `_block_solve` of tisolvers' projected block-diagonal preconditioner; native
  stores `CholeskyFactorFields` for the apply kernel.
- C_apply: the same apply after one untimed assembly. Both C rows restore
  scratch before timing. The copy baseline stores the block and a zero status,
  then reads both and updates scratch; C_apply times only that second kernel.
- D: `DeviceLocalLaminateEnergy._cholesky` and `_solve_cholesky` on an empty
  instance (f64, no material fields needed).
- E: a copied body of `SPRRecovery.spr_zz_build_element_fits`, the
  four-coefficient f32 factor and substitutions (f32 only).
- F: `generalized_stress_return.lu9_factor` and `lu9_solve` with a vector RHS.

Native LU equilibrates A and F. Copy reads matrices and RHS, writes every
output and uses matrix sums to keep the reads live; its checksum has no
solution meaning. C copy models dense block traffic. Reference C uses global
fallback diagnostics, native stores a per-point status, so their status
traffic differs.

First launch and synchronized warm medians are separate. Defaults are 200
repeats on CPU and 20 on CUDA. The default leaves the engine's inline policy
alone (JSON null). CUDA additionally runs B and F with `inline` at 65,536 and
1,048,576 points. 65,536 points suits CUDA headline figures for B, C, D and E.

## Needs

NW Engine with `ti.nw.solvers` (capabilities 9 or later for
`--unscaled-solve`), NumPy, and a NumerixWeave source tree with `ticonstit`
and `tisolvers`.

## Limits

Checksums only summarize the output fields. Material kernels, route steps,
projections, SPR patch assembly and failure behaviour are outside these
timings. Row E times a copy of the production body, not the production
function. The process index is limited to 0-2.
