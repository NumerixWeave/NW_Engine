# Profile harnesses

A harness that times NumerixWeave production element callers (reference)
against a process-local variant of them (candidate) and checks that both give
the same outputs. It writes one JSON line per case and exits non-zero on a
backend error or a disagreement.

Needs: `PYTHON`, an NW Engine interpreter with `ti.nw.solvers`, NumPy, SciPy,
pytest and Torch; `NW_PUBLIC`, the root of a NumerixWeave source tree with
`libs/*/src`, `apps/*/src` and the `ticonstit` and `tifem` tests (the harness
loads fixtures from them and puts the `src` folders on the path itself; see
[NumerixWeave source folders](../README.md#numerixweave-source-folders)). The
source tree is only read.

## Landed factor-reuse candidates

The factor-reuse candidates once timed here are now opt-in switches of
NumerixWeave, and [optin-switch-timing](../optin-switch-timing/) times each
production switch off and on:

| Candidate | Switch | optin-switch-timing rows |
|---|---|---|
| Composite local CZM: one 6×6 LU from the final Newton state reused after Newton | `CompositeLocalCZM_ti.FACTOR_REUSE` | `czm`, `czm-newton` |
| Cohesive jump inverses built once per step, composite and yarn domains | `SimData(cache_cohesive_jump_inverses=...)` | `single-plane`, `two-plane` |
| Nixon knot tangent reusing the 7×7 LU of the fraction-slope solve | `anisotropic_plasticity.KNOT_TANGENT_FACTOR_REUSE` | `plastic` |

## profile-elements: element actions at a frozen tangent

```sh
cd profile-elements
bash run_all.sh cpu --probe
bash run_all.sh cuda > cuda.jsonl
```

`"$PYTHON" -B rbench.py cpu quad8 --elements 4096 --k 10` runs one case
(`--repeats` sets the warm repeats, default 20). Sites: `hourglass`, `quad4`,
`quad8`; the sweep runs all three and takes no site list. `hourglass` needs a
cubic element count (the sweep sizes are). The sweep uses 4,096 and 262,144 elements, K =
1, 10, 50 and three process pairs per case (probe: 8 elements, K = 1, two
warm repeats). First-step seconds include the first assembly, the first apply
(each synchronized) and the remaining K−1 applications. Warm step seconds are
the median of 20 whole steps (one assembly with diagonal, then K
applications); assembly alone is also timed. `--k` defaults to 2000, an upper
bound, not an achieved iteration count. Outputs (last action, diagonal) are
compared by max absolute error over the reference field's max absolute value,
threshold 1e-10; non-finite outputs fail.

- `hourglass`: the elastic HEX8 integrator's `Calc_Element_Stiffness` and
  `Mat_Vec_Ku` on a seeded warped box built with the tifem test helpers. The
  candidate suppresses only the dense hourglass entry, extracts its diagonal
  directly and applies the factored hourglass force on top of the bulk
  product. A third worker runs the bulk caller alone; the reported shares are
  1 − bulk-only/reference and can be negative from noise. The factored force
  is valid for small strain only.
- `quad4`, `quad8`: the production cohesive stiffness, diagonal and matvec
  kernels on disjoint patches from `test_cohesive_interface.py` (2×2 and 3×3
  Gauss). The candidate freezes the weighted 3×3 tangent per point. The
  element constructor still allocates its dense tangent on both paths (about
  4.5 GiB for the largest QUAD8 case); candidate timing excludes it.

Limits: one step is one tangent update with the same vector replayed; Krylov
reductions, residuals, constraints and line searches are excluded. The
cohesive rows cover the interface contribution only, so their caller share is
null; scatter contention on a connected surface is not measured.

Worker environment: profile-elements removes only the `TI_*` variables it sets
through `ti.init` (`TI_ARCH`, `TI_DEFAULT_FP`, `TI_FAST_MATH`,
`TI_ENABLE_FALLBACK`, `TI_OFFLINE_CACHE`, `TI_OFFLINE_CACHE_FILE_PATH`) and
passes every other `TI_*` variable through.
