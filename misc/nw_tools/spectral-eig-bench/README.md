# Symmetric spectral bench

Times the `ti.nw.spectral` eigen-decomposition methods (`jacobi`,
`closed_form`, `hybrid`), the matrix log and exp built on them, and the polar
decomposition (`newton`, `qdwh`) against NumerixWeave's own routines, upstream
`ti.sym_eig` and a copy kernel, and compares their results pairwise.

## Run

From this directory, with `PYTHON` an absolute path to an NW Engine
interpreter (capabilities 17 or later) with the NumerixWeave dependencies and
`NW_PUBLIC` a NumerixWeave source tree:

```sh
bash run_all.sh cpu --probe
bash run_all.sh cuda --probe
bash run_all.sh cpu --probe eig polar
bash run_all.sh cpu > cpu.jsonl
bash run_all.sh cuda > cuda.jsonl
```

Each backend produces 432 cases by default (two sizes, one or four sites,
three process replicates). Each case runs every applicable path and a copy
kernel in separate interpreters, with the offline cache, fast math and backend
fallback off. The first synchronized launch includes compilation. After 200
CPU or 20 CUDA untimed launches, the median of equally many individually
synchronized launches is recorded. The probe uses eight points, one site and
one warm sample per row, path and supported dtype.

| Row | Timed outputs | References |
|---|---|---|
| eig | Three values and three eigenvector columns | NumerixWeave `sym_eig3`, upstream `ti.sym_eig` |
| eigvals | Three values | Yld eight-sweep Jacobi, NumerixWeave `sym_eig3` with vectors discarded |
| log | Matrix log | NumerixWeave `spd_log`, with the same 1e-300 floor |
| log+exp | Matrix log and matrix exponential of the same SPD input | NumerixWeave `spd_log` and `spd_exp`, each calling `sym_eig3` |
| polar | Rotation R, or R and right stretch U in a separate variant | NumerixWeave `_hg_polar_rotation` (R only) |

Newton and QDWH both return (R, U, status). Both write only R for comparison
with NumerixWeave, and both also run with R and U stores and a matching
two-matrix copy baseline. Singular inputs run QDWH alone, since Newton and the
NumerixWeave routine require a positive determinant. Polar fixtures are
rotations with column scales (1, 0.5, s), s = 0.25, 1e-6 or zero for regular,
stiff or singular inputs.

## Inputs and checks

Seed 2606 generates up to 257 orthogonally rotated fixtures tiled across the
field. Regular spectra have magnitudes between 1.5 and 3, with one negative
root for eig and eigvals. Near-isotropic spectra have a maximum relative
deviation from the mean of 1e-10 before casting (some perturbations round away
in f32). `mixed50` and `mixed01` put a near-isotropic matrix at every second or
hundredth index, starting at zero. The input label describes the input, not an
observed branch. Each static site uses a cyclic point offset and separate
output fields. Copy matches each output's shape, number of stores and indexing.

Workers save outputs temporarily under this directory. For every pair of
computational paths, every point and site is compared by the largest absolute
component difference divided by the larger operand's maximum absolute
component (floored at the smallest normal f64): sorted eigenvalues and, for
eig, reconstructions formed on the host in f64; log and exp separately. Each
pair gets an agreement flag. Spectral pairs use 128 epsilons. Upstream eig
differences are recorded but do not gate. Polar compares R at epsilon times
the larger of 128 and the input condition number. Singular cases report null
agreement (no reference pair). A failed gating pair or a non-finite polar R
suppresses the timings, but the exit status stays 0: read `agreement`,
`finite_rotation` (polar) and the presence of `timings` in each record. A
worker failure stops the driver.

## Needs

NW Engine with `ti.nw` capabilities 17 or later, NumPy, and a NumerixWeave
tree with `ticonstit` (`utils.tensor_spectral`, `criteria.yld_common`) and
`apps/tifem/src/tifem/FE_integrators/_hourglass_assembly.py`. The harness puts
the tree's `libs/*/src` and that `FE_integrators` folder on the path itself;
it does not import the `tifem` package (see
[NumerixWeave source folders](../README.md#numerixweave-source-folders)).

## Limits

NumerixWeave's `tensor_spectral` uses explicit f64 types, so f32 runs compare
only upstream and Yld in their rows, and log rows are f64 only. Yld computes
values alone. Large four-site cases need several GiB of free disk and memory.
