# Mechanics pilot benchmarks

Run with an NW engine Python environment containing NumPy. Each path starts in a fresh process. CPU and CUDA are selected explicitly, with backend fallback, fast math and the offline cache disabled.

```sh
./run_all.sh cpu results
./run_all.sh cuda results
python mpbench.py --arch cpu --rows E1-hex8 S1-polish G-isotropic \
    --points 4096 --dtype f64 --repeats 20 --out selected.jsonl
```

`PYTHON` selects the sweep interpreter. The sweep appends to `OUTDIR/ARCH.jsonl` for 4,096, 65,536 and 1,000,000 points in f64 and f32, each path in three processes (`PLACEMENTS`). It continues after worker failures and exits nonzero if any failed. Large full-tangent cases need room for host arrays as well as device fields. Use the individual command for smaller machines.

## Rows and source locations

Paths below refer to the NumerixWeave public source tree. The harness contains the reference functions and needs no NumerixWeave installation.

| Rows | Timed computation | Reference |
|---|---|---|
| T-inverse3, T-inverse3-nan, T-inverse3-wrapped | One 3×3 inverse, determinant and status per point. The op is `ti.nw.tensors.inverse3_det` with the default zero fill, with `on_failure="nan"`, or with the zero fill followed by a runtime branch that overwrites the inverse with NaN when the status is not zero (a consumer wrapper before capability version 45). Compare the op paths of the last two rows for what the keyword saves. Inputs are the identity plus uniform entries in ±0.25, except that 1 point in 64 (p % 64 = 63), the same in all three rows, has a zero last row and is singular, so the failure path runs. | Stock `A.inverse()` and `A.determinant()` with status 0. After timing, the worker checks that the op returns STATUS_SINGULAR (19) exactly at the singular points, with a zero or canonical-NaN inverse there, then sets the inverse and status of those points to 0 in every path before the checksums and the comparison; `singular_points` records their number. |
| T-mandel, T-full | One tangent action per material point using a symmetric 6×6 Mandel tangent or its equivalent 9×9 expansion. | `apps/tifem/tests/integration/manager/test_grouped_oriented_elastic.py:233–237`, the directional derivative of first Piola stress. The NumPy oracle is translated to plain Taichi matrices for a single direction and either storage layout. |
| T-isotropic | The same product with constant Lamé coefficients λ=2, μ=3. | `apps/tifem/tests/integration/manager/test_grouped_stateless_hyperelastic.py:145–150`. These T references are mathematical oracles. No generated MechDSL production body was available. |
| E1-hex8, E1-tet4, E1-tet10, E1-hex20 | Gather coordinates, map at every quadrature point, and store the determinant and every mapped gradient. | `apps/tifem/src/tifem/Elements/Element_class_TL.py:127–147`, Jacobian, inverse and determinant. |
| E2-hex8, E2-tet4, E2-tet10, E2-hex20 | Total-Lagrangian SVK force on shared nodes. The reference gathers once, calls the map three times per point for strain, B and BNL, uses stored reference volumes and scatters once per node. The op gathers once, maps once per point and accumulates PK1 force before scatter. | `apps/tifem/src/tifem/FE_integrators/FE_integrator_Disp_Elastic.py:745–756,824–853,898–903`, `Elements/Element_class_TL.py:127–147,185–192,222–300` and `FE_integrators/_tl_assembly.py:54–60` under the same tifem package. The extraction observes the force only. The compiler can common-subexpression-eliminate repeated arithmetic. |
| E3-hex8, E3-tet4, E3-tet10, E3-hex20 | Same inputs, SVK law and scatter as E2. Time the pull-back map, gradient and force against the physical-gradient pass. | The reference is the E2 op path. Both compute strain from F and use signed quadrature volumes. |
| pk1-hex8, pk1-hex20, pk1-tet4, pk1-tet10 | One full flat81 dP/dF block per pair, accumulated over the element quadrature points. | Two-stage reference below. |
| pk1col-hex8, pk1col-hex20, pk1col-tet4, pk1col-tet10 | Reuse a weighted 9×3 column over all row nodes a. | Two-stage reference below. |
| stiffness-hex8, stiffness-hex20 | One 3×3 block per ordered node pair, summed over eight points. Physical gradients and quadrature weights are prepared outside the timer. The copy path counts distinct input and output bytes once. | Explicit engineering-strain B matrices and the same voigt_gamma tangent at each point. Dense Bᵀ C B costs 171 multiplications per weighted pair against 93 for direct contraction. The `stiffness-*` rows validate against `two_stage`, which reuses C B_b across row nodes. Older comparisons used the pairwise reference. |
| stiffcol-{hex8,hex20,tet4,tet10} | Small-strain voigt_gamma blocks. `pair` stores once after all points. `pair_stream` matches `column` block traffic by storing at each point and reloading after the first. | The two-stage `reference` forms dense C B_b once per point and column node (36 products per DOF column), then accumulates weighted B_aᵀ dots per pair. |
| stiffasm-{hex8,hex20,tet4,tet10} | Opt-in assembly and scatter with `column`, `pair_field`, `column_local` and `copy`. The local path stores each block once after summing points. | Same two-stage reference as stiffcol with the block scatter used by pk1asm. |
| matvec-{hex8,hex20,tet4,tet10} | One product of stored dense element matrices (three components per node) with a nodal vector on shared nodes. `op` gathers the element vector once, calls `ti.nw.elements.element_matrix_apply` and scatters once per node. `bsr` is `ti.nw.linalg.BSR3Matrix.matvec` on the same matrices assembled before the clock, one 3×3 block per distinct node pair; its record compares that product with the reference. Both element paths zero the result inside the clock. The record gives `nodes` and `assembled_blocks`. The op is straight-line code of (3n)² products, so read `first_launch_s` for hex20. | `apps/tifem/src/tifem/FE_integrators/FE_integrator_Disp_Elastic.py:944–958`, one thread per element row with a runtime column loop. |
| sblock-{hex8,hex20,tet4,tet10} | Mass plus diffusion block of a scalar unknown, summed over the points of an element and stored. `op` calls `ti.nw.elements.scalar_mass_block` and `scalar_diffusion_block`. | The reference forms every node pair at every point, as the thermal assembly does. `copy` stores one coefficient per entry. | `apps/tifem/src/tifem/FE_integrators/FE_integrator_Thermal.py` capacity and conductivity assembly. |
| sgeom-{hex8,hex20,tet4,tet10} | The blocks of sblock on a distorted mesh, so every element has gradients of its own. `row` computes the volume and `dV Jinv Jinv^T` of every point in a first loop and then takes one thread per element row; `rowmap` computes the geometry again in every row. `copy` reads the coordinates and writes the blocks; the ten values per point that `row` stores and reads again are not in it. | As for sblock, with physical gradients from `isoparametric_map`. |
| elastic-{hex8,hex20,tet4,tet10} | The matvec rows with the stiffness of isotropic linear elasticity (Lame constants 2 and 3) on the mesh. `matrixfree` computes the product from the coordinates with the pull-back operations. `copy` counts the stored matrix, which `matrixfree` does not read, so it is no lower bound for that path. | As for matvec. |
| mesh-{hex8,hex20,tet4,tet10}-{good,shuffled,structured,random,boundary,front,insertion}, meshlaw-… | Opt-in (named with `--rows`). A total-Lagrangian force pass that gathers coordinates and displacements, reads a stored volume and writes the stress at every point, and adds the force to shared nodes. The row fixes the numbering the mesh arrives in: `good` is the structured generator's, `shuffled` permutes nodes and elements at random, and the others have the elements in Z-order with the nodes as generated (`structured`), at random, boundary first, by fronts from the boundary inward or in a refinement order (imitations of meshers, see `meshpatch.py`). `op` puts elements in Z-order and numbers nodes by first touch; `rcm` and `morton` number them by reverse Cuthill-McKee or along the Z-order of their coordinates; `follow` keeps the nodes and sorts the elements by their lowest node; `aos` keeps the row's numbering and puts all point fields in one cell per point; `patch` takes one thread per patch of `MPBENCH_PATCH` (16) consecutive elements and sums forces in a scratch array before one atomic add per local node; `meshfor` (TET4 and HEX8) is the engine's mesh-for with scalar vertex attributes cached per patch of `MPBENCH_MESHFOR_PATCH` (256) cells (the cache takes scalar attributes only) and `meshfor-nocache` the same loop without cached attributes (the index map of the vertices stays cached); the patches come from `meshpatch.py`, not from an external patcher. `gather` is the nodal loads alone and `copy` all loads and stores without arithmetic. The `meshlaw` rows add eight local iterations and ten state values read and written per point. Mesh-for over hexahedra is experimental, and its rows have not been timed. Results are compared in the numbering of the row. Numbering matters on meshes whose nodal fields exceed the cache of the device: time 16,777,216 points. | The `reference` path: the plain loop in the numbering of the row with every point field stored on its own. `test_meshpatch.py` checks every numbering, the patches, the mesh metadata and the set-up of every path without Taichi. |
| trust-well | One `ti.nw.solvers.local_trust_minimize` per point on a convex quadratic plus a quartic in four unknowns, from a zero seed. | No reference: paths `op` and `copy` and a null comparison. After the first launch and before the timed samples the `op` worker fails unless every status is zero, every result finite and the gradient, recomputed in f64, within four times the tolerance. The record holds the mean iteration count and the largest gradient entry. | `packages/ticonstit/.../CompositeLocalEnergyDevice` local settle (structure only). |
| status-stats | Two counts of an i32 status field and the largest magnitudes of two residual fields. `op` is one `ti.nw.linalg.status_stats_into` call. | The reference is one hand-written kernel with the same four reductions. `copy` sums the three fields. | `packages/ticonstit/.../CompositeLocalCZM_ti.py:1195-1212`, without its running totals. |
| cfl-hex8, cfl-hex20, cfl-tet4, cfl-tet10 | `ti.nw.elements.element_cfl_length` with equal mass fractions. The `native` path takes the native bodies, one statement per point. The `corner` path times the corner estimate only and records a null comparison. | The plain Taichi `reference` forms physical gradients with the inverse Jacobian and integrates their squared norms. The `op` and `copy` records use the same reference/op check. |
| cornerlen-hex8, cornerlen-hex20, cornerlen-tet4, cornerlen-tet10 | `ti.nw.elements.corner_dilatational_length` estimates a stable-time-step length from corner positions only. HEX20 and TET10 halve the linear length under the straight-edge midpoint assumption. | `apps/tifem/src/tifem/Sim_managers/strategies/_cfl_kernels.py:68–116`, volume and largest face area. |
| K-hw_pk1_jvp | The PK1 stress and the 9×9 tangent of a Hughes-Winget step per point. `op` calls `ti.nw.kinematics.hw_pk1_jvp` for the nine unit directions; `tangent` and `tangent-native` call `hw_pk1_tangent` once. The two law matrices, the carried and the end stress differ, and the eigenstrain is full. | Nine directional derivatives with Taichi matrices, `apps/tifem/src/tifem/Elements/Kinematics.py` (`hw_pk1_direction`). |
| P-pk2_to_pk1_tangent | The 81 entries of dP/dF per point from F, the PK2 stress and the material tangent C, all loaded from fields. `op` and `native` call `ti.nw.kinematics.pk2_to_pk1_tangent` with an 81-vector C, `mandel` and `mandel-native` with the same C as a 6×6. `copy` moves the data of `op`; the Mandel paths read 45 values less. | The nested loops of the `eval_pk1` of a law, `libs/ticonstit/src/ticonstit/HyperElastic.py`: 81 passes over 27 terms with the symmetrised strain, and as path `reference9` 81 passes over 9 terms, which needs the minor symmetry of C. |
| F-hw_increment-1, F-hw_increment-8 | A Hughes-Winget stress update of 1 or 8 steps per point on data loaded once: increment, isotropic law, two rotations of the stress, PK1 stress at the end. `axial` takes the half rotation from the axial vector of the spin instead of an inverse. | The increment with `Matrix.inverse`. |
| F-rank1_jump-1, F-rank1_jump-8 | 1 or 8 bounded updates of a rank-one jump per point, each from the last accepted one. `lemma` takes both phase determinants as J(1 + s a·q), q = F⁻ᵀn. | The same operation with branches and two 3×3 determinants. |
| S3-simplex | Three phases with positive, saturated and one- or two-negative inputs. | Runtime-indexed partial pivoting and redistribution in `libs/ticonstit/src/ticonstit/Microstructure/multiphase/gibbs_simplex.py`. |
| S3-curvature | Minimum Rayleigh quotient and first column of the direction projector for six active coordinates. Path `op` uses `min_curvature_dir`. Path `jacobi` uses the trust solver’s Jacobi sweeps. | The 32 shifted power iterations of `libs/ticonstit/src/ticonstit/CompositeLocalEnergyDevice.py` in `_negative_mode`. They are accurate here because the smallest eigenvalue is about 5 below the next one. On random symmetric matrices they miss it by up to half of the largest entry and report no status (`check_min_eigpair.py`), so the row compares algorithms of different quality. |
| S1-polish, S1-unpolished | Three phase concentrations for one binary-dilute species. The reference clamps its seed, uses the explicit Jacobian inverse, halves out-of-bounds steps and tests the pre-update residual. Both op rows use the same bounded log law, with polish enabled or disabled. | `libs/ticonstit/src/ticonstit/Microstructure/multiphase/kks_coupling.py:104,126–132,163–271`. The point fields store one species column. The reference records failures per point and sets R, T and Vm to one. |
| S1-direct-polish, S1-direct-unpolished | The same problem, inputs and settings as S1-polish and S1-unpolished, with the op called with `linear_solve="direct"` (adjugate and one division by the determinant, no pivoting). | The same KKS reference. |
| S2-full, S2-apply | A 3×3 local Jacobian couples nine input and output components. Reference forms the 9×9 condensed tangent, then multiplies by the direction for apply. Op timing includes LU factorization. | `libs/ticonstit/src/ticonstit/CompositeBoxel.py:1589–1595` and `libs/ticonstit/src/ticonstit/bricks/implicit_local.py:236–243`. The input fields hold the assembled blocks. |
| S4-tangent, S4-update | One implicit step of a J2 law (Voce radius, two Armstrong-Frederick backstresses) with seven unknowns, stress and plastic increment, with and without the 6×6 consistent tangent. See "Local state with seven unknowns". | Written here: a Newton loop in plain Taichi code. |
| L-factor3, L-factor5, L-solve3, L-solve5 | `ti.nw.solvers.lu_factor` alone or `lu_solve` of one vector with a factor computed before the clock, for a matrix of order 3 or 5 with standard normal entries plus the order on the diagonal (well conditioned in practice, not necessarily diagonally dominant). The factor rows store every field: LU, both scale vectors, the minimum scaled pivot, the permutation vector and the status. They isolate the LU of the Newton and condensed-tangent rows. | Not application code: the general (rolled) LU body on every backend, reached through the private `taichi.nw._lu._lu_factor_rolled` and `_lu_solve_rolled`. The op is the body the engine dispatches: the unrolled register body for the solve everywhere and for the factor on CUDA except order 5 in f32; that case and the factor on CPU use the general body, so those rows time one body twice. Both bodies perform the same operations, so `max_abs_diff` is expected to be 0 for every field, integer fields included. |
| G-compact, G-isotropic | Scalar periodic 2-D diffusion with a field of neighbor indices. The reference reads fields directly. The op reads prepacked patches. A separate gather-op path constructs both patches from fields inside the timed kernel. Each input layout has its own copy baseline. | `apps/tipf/src/tipf/stencils/iso_divergence.py:14–36` (one coefficient and unknown component) and `:218–274` (scalar Karma body). |

## Reading a record

E3 results (ns per point) include the experimental once-per-element shift.

On GB10 CUDA at 1,048,576 quadrature points, the pull-back pass ranged
from 13% slower on HEX20 f32 to 13% faster on HEX20 f64. Both library
passes had the same maximum error against the benchmark reference near
the origin. The translated HEX8 and TET10 tests show the accuracy gain
far from the origin. Shifting once per element gave no measurable gain,
so the library omits that variant.

HEX20 in f32 is the one case where the pull-back pass is slower although
it multiplies less (about 580 products per point against 710). The likely
cause is the number of values alive at once. The gathered coordinates,
displacements, local force and reference table are 240 values for 20
nodes. The existing pass replaces the table by the physical gradients
row by row. The pull-back pass keeps the table until the force and adds
the node-zero differences, so it crosses the 255 registers of a CUDA
thread first and spills. In f64 both passes spill and the saved products
decide. HEX8 (96 values) and TET10 (120) stay below the limit. This is
read from the source, not measured. Extra paths of the E3 rows test
it:

| Path | Pass | Reading |
| --- | --- | --- |
| `reread` | Pull-back with the table loaded again for the gradient and for the force. | At or below `reference` when `op` is above it: the held table is the cause. |
| `grad` | Pull-back map and gradient, force through `dN_dX`. | With `force`, shows which op carries the loss. |
| `force` | Pull-back map and force, gradient through `dN_dX`. | Both near `reference`: only the two together cross the limit. |
| `native` | `op` with the native bodies of the gradient and the force. | At `op`: the native bodies leave the held table as it is. |
| `native-reread` | `reread` with the native bodies. | Against `reread`, as `native` against `op`. |
| `native-all` | `native` with the native body of the map too. | Against `native`: the cost of the native map in the pass. |

`grad` and `force` form `dN_dX` from the table and the inverse, so they
multiply as much as the existing pass. All these paths must be read on
HEX20 f32 against HEX20 f64 and HEX8 f32, where no effect is expected.

| Element | Precision | Existing | Pull-back | Once per element |
| --- | --- | ---: | ---: | ---: |
| HEX8 | f64 | 3.751 | 3.522 | 3.522 |
| TET4 | f64 | 2.328 | 2.431 | 2.432 |
| TET10 | f64 | 4.396 | 4.046 | 4.046 |
| HEX20 | f64 | 8.138 | 7.092 | 7.087 |
| HEX8 | f32 | 0.107 | 0.104 | 0.105 |
| TET4 | f32 | 0.414 | 0.417 | 0.411 |
| TET10 | f32 | 0.343 | 0.345 | 0.343 |
| HEX20 | f32 | 0.419 | 0.475 | 0.474 |

The fixed NumPy seed is 2606. Element rows count quadrature points. Tet4 uses one point and tet10 uses four equal-weight points. Hex8 and hex20 both use eight points. The benchmark assumes reduced integration for hex20 to match the hex8 point grid. Meshes use perturbed Cartesian cells and six positively oriented Kuhn tetrahedra per subdivided cell, truncated to the requested count. Quadratic elements share displaced mid-edge nodes. E2 and E3 clear nodal forces before every launch, outside the clock. Shared-node atomic sums can vary in their last bits.

`first_launch_s` includes compilation and the first execution of the measured kernel. Every clock read follows `ti.sync()`. The default is 100 subsequent launches, with a minimum of 20. `warm_median_ns_per_point` divides their median wall time by the requested point count. `points_per_second` divides the point count by the same warm median in seconds. Setup, field transfers and comparisons are outside the clock. Copy paths use additions to keep the loads observable and write the same output layout.

Each line contains the engine commit, capabilities version and one checksum per timed output field: a float64 sum for a floating field, the CRC-32 of the bytes for an integer field. E1 checksums are ordered determinant, gradient. S1 checksums are ordered concentration, status. After timing, the worker compares every output component of reference and op on the same inputs. An integer field (status, permutation) records `largest_output`, `max_abs_diff` and `different_values`, the number of elements that differ; in the S1 rows a nonzero count can also mean that both sides failed with their own codes. Each floating quantity in `comparison` records `largest_output` (the maximum magnitude across both outputs), `max_abs_diff` and `max_diff_ulp` (that difference divided by the spacing at `largest_output` in the row dtype). E1 reports `detJ` and `dN_dX` separately. Copy records carry the same reference/op check. S1 records its Newton `tolerance` (1e-6 for f32, 1e-12 for f64). Unpolished roots can differ on the scale of the stopping tolerance. S1 reports failure counts separately because the two algorithms use different status codes and stopping tests.

These are kernel measurements. They cover pointwise T, mapped and assembled E, local S and periodic 2-D G. Whole-solve timing, cached geometry and factor reuse, compiler specialization scaling, and hardware profiling require separate experiments.

## Paths with another loop or layout

- `row` of the sblock and sgeom rows: `ti.nw.elements.scalar_mass_row` and `scalar_diffusion_row` with one
  thread per element row, which stores its row as a column of the symmetric matrix.
- `soa` of the frame, localjump and tangent rows: the `op` path on fields with `layout=ti.Layout.SOA`.

## Local state with seven unknowns

Each point holds the trial stress and the history of the last of 20 random strain steps, so about 87 % of the
points solve, with 2 to 4 iterations in f64. All paths call the same residual, Jacobian and tangent blocks and
stop at the same tolerance (1e-12 in f64, 5e-6 in f32), without the polishing update. The record holds histograms
of the iterations and the statuses. The three solving paths must show the same iterations up to a few points.

| Path | Linear algebra |
|---|---|
| `reference` | One elimination of `[J, -r, dR/de]` per pass in plain Taichi code: rows scaled by a reciprocal, pivots exchanged by selects, all seven columns in every pass. |
| `op` | S4-tangent: `local_newton_tangent`. S4-update: `local_newton(linear_solve="row_scaled")`. A native body eliminates one column per pass; the Jacobian follows the residual at the same point; the columns of the tangent are solved once after the loop. |
| `pivoted` | S4-tangent: `local_newton(return_factor=True)` and `condense_tangent`. S4-update: `local_newton`. `lu_factor` and `lu_solve` in every pass. |

The other paths take the parts of `op` apart. A worker fails unless its statuses are
all 0 and its stress, tangent and iteration counts are those of `reference` within `LOCAL_STATE_LIMITS`.
Paths about the columns of the tangent exist for S4-tangent only.

| Path | What it does | Compare with |
|---|---|---|
| `two-pass` | The Jacobian is at the head of a pass, one pass after the residual at the same point, and the columns of the tangent are solved in the pass that finds the point converged. The form of the library before `op`, with the native body of `op`. | `op`: the price of both |
| `after` | `two-pass` with the tangent after the loop, for a Jacobian evaluated again. | `two-pass` |
| `allcolumns` | `two-pass` with all columns in every pass. | `two-pass` |
| `nobounds` | `two-pass` without bounds. | `two-pass`: the price of the box test, which `reference` does for one component only |
| `bits` | The elimination of the native body in Taichi code. | `two-pass`: the native statement |
| `inline` | `bits` that compares magnitudes as floating-point values. | `bits` |
| `noequal` | `inline` without the exact multiplier for equal rows. | `inline` |
| `refbody` | The elimination of `reference`. | `inline` |
| `shift` | No scaled rows: a power of two per row in the exponents of the magnitudes that choose the pivots. The pivots can differ from those of `op`. | `bits` |
| `call`, `op-floatcmp`, `op-shift` | `op` with the native body as a call, and with these two eliminations. | `op` |
| `flat`, `flat-after` | One loop with one trial residual per pass; the tangent in the converged pass, or after the loop. | `op`, whose trials have a loop of their own |
| `flat-bits`, `flat-shift`, `flat-after-bits`, `flat-after-shift` | The same with these two eliminations. | `flat`, `flat-after` |

`--paths` selects paths. `first_launch_s` holds the compile time of each path. For example

```sh
python mpbench.py --arch cuda --rows S4-tangent S4-update --points 100000 --dtype f64 --placements 3 --out s4.jsonl
```

## Unstable records

A time can depend on where the fields lie in device memory and not on the kernel. Engines before the
launch buffer was kept take the argument and result buffers of every launch from the CUDA memory pool that
also holds the fields. When the fields fill its 32 MiB blocks and it has more than 128 MiB, each launch adds a
block and each synchronization removes it, which costs 1.2 to 5 ms per launch on an A100. With 2^20 points the
field sizes are often whole blocks, so use another count for new measurements, such as 1,000,000. Every record holds

- `warm_min_s`, `warm_median_s`, `warm_p90_s` and `warm_max_s`;
- `call_median_s`, the time until the call returns, before the synchronization: the host cost of the launch,
  as long as the device does not make the host wait;
- `pool_reserved_mib_launched` and `pool_reserved_mib_synced`, the size of the pool after a launch and after
  the synchronization (null on the CPU or if the driver does not tell);
- `unstable`: the two pool sizes differ, or the 90th percentile is above 1.25 times the minimum.

`--placements K` runs each path in K processes with a spare field of 0, 11, 22... MiB before the fields of the
row; the paths of a row take turns. `placement` in the record is the number of the process. At the end the script prints the
paths with an unstable record or with medians that differ by more than 1.25 between placements. Do not form a ratio
from those. A `copy` path that is slower than `op`, or an f64 time far above twice the f32 time, has
the same meaning in older records.

## Newton diagnostics

Select `--rows newton` for all eight diagnostics, or select individual N rows. Use one invocation per dtype, for example:

```sh
for dtype in f32 f64; do
    python mpbench.py --arch cuda --rows newton --points 1048576 --dtype "$dtype" --out newton.jsonl
done
```

Each row gets a fresh process, the S1 inputs and one JSON line. Timed rows report cold and warm measurements for each path. All comparisons require successful solves and componentwise absolute root differences within the S1 tolerance. Iteration counts come from a separate kernel specialization after timing. The five single removals are ranked by warm ns/point saved against the unmodified harness copy. Their ratios can overlap and their savings can be negative. The production op is timed alongside the copy.

| Row | What changes |
|---|---|
| N-iters | Untimed iteration and status histograms and root differences for polished, unpolished and KKS solves. Checks the polished bounds-free counts point by point. |
| N-inverse | Replaces the complete scaled direction and fallback with the plain 3×3 inverse. |
| N-nofallback | Keeps the scaled direction and removes its general LU fallback. |
| N-nolinesearch | Accepts the first bounds-admissible step and removes the decrease test and backtracking loop. |
| N-nobounds | Removes seed, trial and polish admissibility checks and bound halving. |
| N-nofinite | Removes residual and solved-direction finiteness tests. Keeps Jacobian, reciprocal and box checks. |
| N-bare | Combines inverse, direct acceptance, no bounds and no residual or direction finiteness tests. Also times KKS and both production polish settings. |
| N-refstop | Compares KKS against KKS with the unpolished op stop, including the check at the seed. Uses the unpolished production op as the root oracle. |

The op stops before the next update when the Euclidean residual norm is at most the absolute tolerance (1e-6 for f32, 1e-12 for f64). Polish takes one further admissible update. KKS checks the pre-update residual after applying the update and stops if either its Euclidean or maximum-component norm is within the same tolerance. For finite residuals the maximum-component condition suffices. In the JSON, `iterations` preserves each solver's counter. `direction_solves` includes polish. `warm_ns_per_iteration` divides warm median kernel time by the total number of direction solves across points.


## PK1 paths

For all PK1 rows, `reference` computes T[3i+j,k] = Σ_l A[27i+9j+3k+l] g_b[l]
once per element, point and b, then reuses it for every a, weighting the
completed contraction. The column op weights g_b first. Both assign an
element and b to a thread. The single-pair op and the separate `naive`
path assign each ordered pair to a thread. The latter evaluates the direct
double sum and is compared with the same two-stage reference.

PK1 records include `elements`, `nodes_per_element`, `points_per_element`
and `warm_median_ns_per_element`. The last equals `warm_median_ns_per_point`
times the quadrature count. For 65,536 elements use `--points 65536` for TET4,
`262144` for TET10 and `524288` for either hex. The regular rows offer
`reference`, `op`, `naive` and `copy`. Copy counts distinct input and output
bytes once, excluding repeated reads and intermediate block writes.

Two opt-in diagnostics time the unchanged two-stage reference and a modified
`op` on either CPU or CUDA. Compare warm times at equal element counts and
precision, and check the output comparison before interpreting ratios.

- `pk1stream-hex8` and `pk1stream-hex20` retain the single-pair thread
  mapping and arithmetic but write the block at every point and reload it
  after the first point. Compare with `pk1-*` to probe intermediate output
  traffic. The compiler may eliminate redundant accesses.
- `pk1unroll-hex8` and `pk1unroll-hex20` statically expand the column
  operator's loop over a. Compare with `pk1col-*` to probe loop overhead
  and scheduling. Unrolling can also change register pressure and spills.

## Element-parallel PK1 assembly

Select `pk1asm-hex8`, `pk1asm-hex20`, `pk1asm-tet4` or `pk1asm-tet10`
explicitly. They are outside the default sweep because the full element
fields and global values can be large. For example, run the following
with either `--arch cpu` or `--arch cuda` and either `--dtype f32` or `--dtype f64`.

```sh
python mpbench.py --arch cpu --dtype f64 --points 4096 --repeats 20 \
    --rows pk1asm-hex8 pk1asm-hex20 pk1asm-tet4 pk1asm-tet10 --out assembly.jsonl
```

Only the element loop is parallel. Each timed kernel clears a scalar
(3n)×(3n) field slice per element, assembles it and scatters it once.
A shared slot for each ordered mesh node pair identifies nine contiguous
scalar values in block CSR order. Every scalar scatter uses atomic addition.
The global values reset and host preparation are outside the timer.

| Path | Assembly before scatter |
|---|---|
| `reference` | Points outermost. Form the unweighted tangent contraction once per b, then read, update and store each block for all a. |
| `column` | Same field updates using the weighted column and accumulation operations. |
| `pair_field` | Same field updates with the single-pair operation. |
| `pair_local` | For each ordered pair, accumulate in a local 3×3 across points, rereading point inputs. Store once. |
| `column_local` | For each b, retain one local 9×3 column per point, then accumulate locally for each a. Static point indices permit local access. Available for up to eight points, including reduced-integration HEX20. A 27-point rule would skip this path. |
| `copy` | Stream each gradient, tangent and weight once into a scratch field. Copy a precomputed reference block into the cleared slice before the same scatter. No stiffness arithmetic. |

`bytes_read_per_element` and `bytes_written_per_element` count logical field
accesses, including the zero stores, one i32 slot read per pair, and one
read and write for each atomic addition. They exclude the untimed reset,
cache effects and spills. The copy baseline includes the scratch writes
that keep input reads observable and the saved block reads, so it is an
indicative traffic floor, not a timing bound.

Each worker checks all scattered entries against the two-stage reference
(the reference worker checks the column path). The maximum absolute
difference must be at most 100 dtype epsilons times the largest absolute
reference entry. The absolute sum difference must be at most 100 epsilons
times the sum of absolute reference entries. JSON includes the sums and
seven sampled entries alongside the per-point and per-element timings.
