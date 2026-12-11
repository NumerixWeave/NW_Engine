# Changelog

## Unreleased

### Changed

- The wheels are on PyPI as `nw-engine` (`pip install nw-engine`), as well as
  on the GitHub release of their tag.
- The wheel metadata requires Python 3.12 or newer and lists CPython 3.12 as
  its only Python classifier. The metadata of 0.1.0 said Python 3.9 or newer,
  although only CPython 3.12 wheels exist.
- Release 0.1.0 is archived on Zenodo: version DOI 10.5281/zenodo.25100481,
  DOI for all versions 10.5281/zenodo.25100480.

## 0.1.0 (2026-12-09)

### Added

- `ti.nw.tensors` inline tensor helpers (capability kind `"local"`, f32 and f64, every backend;
  `ti.nw.CAPABILITIES_VERSION` 10): `tensor4_apply`, `tensor4_apply_left`, `tensor4_compose`,
  `tensor4_mode`, `tensor4_mode2`, `dyad`, `dyad_mandel`, `vol_projector_mandel`,
  `dev_projector_mandel`, `acoustic`, the 6x6 conversions between `voigt` (tensorial strain),
  `voigt_gamma` (engineering strain) and `mandel`, the 6-vector conversions between `tensorial`, `engineering` and Mandel, and
  `flat81_to_t4` / `t4_to_flat81`.

- `ti.nw.tensors.tensor4_mode2(C, A, B, native=True)` calls a native body with rolled loops on
  the x64, arm64 and CUDA backends (other backends and differentiated kernels raise an error).
  The default, `native=False`, is the inline form on every backend, unchanged. Measured on CUDA,
  the native form runs slower than the inline form and does not shorten the first launch; it is
  kept for callers that need a call boundary. The capability entry stays kind `"local"` and gains
  `"native": (False, True)` and `"native_archs"` (`ti.nw.CAPABILITIES_VERSION` 11).

- `ti.nw.spectral` (capability kind `"local"`, f32 and f64, every backend; `ti.nw.CAPABILITIES_VERSION` 12): `sym_eig3(A, method="jacobi" (default) | "closed_form")` returns the local value `SymEig3` (ascending `evals`, orthonormal `evecs` columns, i32 `status`, zeros unless status 0), `sym_eigvals3` its eigenvalues and status, `eig3_reconstruct` the matrix from a `SymEig3`. The closed form returns the mean of the diagonal when the scaled deviator is within `CLOSED_FORM_ISOTROPY_RTOL` (f64 `1e-12`), with errors up to that tolerance times the scale there.

- `ti.nw.spectral` spectral functions of a `SymEig3` (capability kind `"local"`, f32 and f64, every backend; `ti.nw.CAPABILITIES_VERSION` 13): `eig3_apply(r, f0, f1, f2)` (`sum_k f_k v_k v_k^T`), `spd_log(r, floor)` (`log(max(a, floor))`), `sym_exp(r)`, `sym_sqrt(r)` (`sqrt(max(a, 0))`), `sym_invsqrt(r, floor)` (`1 / sqrt(max(a, floor))`), each a symmetric 3x3 matrix, zero unless `r.status` is 0; `spectral_energies(r, lam, mu)`, the tension-compression split `(psi_pos, psi_neg)` of the isotropic energy by principal strains; `principal_values(A, method=)`, the ascending eigenvalues without status. One decomposition can serve several functions in a kernel.

- `ti.nw.spectral` derivatives of spectral functions of a `SymEig3` (capability kind `"local"`, f32 and f64, every backend, `derivative: False`; `ti.nw.CAPABILITIES_VERSION` 14): `eig3_divided_differences(r, f0, f1, f2, d0, d1, d2)` (the symmetric 3x3 divided differences `g`), `eig3_derivative_apply(r, g, H)` (`sum g_ij P_i H P_j`) and `eig3_derivative_full(r, g)` (the same operator as a 9x9 `T4`, unsymmetrised); `dlog_apply/dlog_full(r, [H,] floor)`, `dexp_apply/dexp_full`, `dsqrt_apply/dsqrt_full(r, [H,] floor)`; `positive_part(r)` (`max(a, 0)`) and `positive_part_tangent_apply/positive_part_tangent_full`. Near-equal roots take the limit form below `DIVIDED_DIFFERENCE_NEAR_RTOL` (f64 `1e-6`, f32 `2**-7`; for exp the scale is at least 1); the positive-part tangent treats roots as equal below `POSITIVE_PART_EQUAL_RTOL` (f64 `1e-8`, f32 `2**-20`). Inside a cluster of roots that are zero up to rounding the positive-part tangent coefficients are only guaranteed to lie in [0, 1] and may depend on the basis. Below the floor `dlog` and `dsqrt` continue `1/floor` and `0.5/sqrt(floor)`, a regularised tangent rather than the exact derivative.

- `ti.nw.spectral` decompositions and related operations (capability kind `"local"`, f32 and f64, every backend, `derivative: False`; `ti.nw.CAPABILITIES_VERSION` 15): `sym_eigvals3_scaled_jacobi(A)` (eigenvalues only, exactly eight cyclic Jacobi sweeps on the matrix scaled by its largest entry, for criteria whose branches depend on that algorithm's gaps; may differ from `sym_eigvals3` in the last bits) and `eig3_min_normalized_gap(evals)` (smallest gap over the largest magnitude, zero at or below 64 epsilons); `skew_exp(W)` (Rodrigues rotation of the skew part above the diagonal, series for small angles); `sym_expm(A, method=)` (`sym_exp(sym_eig3(A))`, zeros on non-finite input); `polar3(F)` returning `(R, U, status)` by a fixed ten-step scaled Newton iteration on `F` (`POLAR_NEWTON_ITERATIONS`, `POLAR_NEWTON_SCALED_ITERATIONS`), with the new `STATUS_OUTSIDE_DOMAIN` (3) for `det F <= 0` or a stretch below rounding level; `polar3_rotation_jvp(R, U, H)` (`dR = R Omega`, `U Omega + Omega U = R^T H - H^T R`, solved in closed form); `svd3(F)` returning `(U, s, V, status)` from the polar factors, with descending non-negative `s` and orthogonal `U` also at rank loss (column signs unspecified); `polar3` and `svd3` return zeros with every non-zero status; `dominant_projector(r, rtol)` (projector onto the eigenspace of the largest root, ties within `rtol` included).

- `ti.nw.spectral.polar3(F, method=)` and `svd3(F, method=)` (`ti.nw.CAPABILITIES_VERSION` 16; their capability entries gain `"methods": ("newton", "qdwh")` and `"default_method": "newton"`): `method="qdwh"` computes the polar factor by the dynamically weighted Halley iteration (Nakatsukasa, Bai and Gygi 2010; QR form of a step while its weight exceeds 100, Cholesky form after, Nakatsukasa and Higham 2013), a fixed `POLAR_QDWH_ITERATIONS` steps (6 in f64, 5 in f32) from `X0 = F / |F|_F` with the lower bound `l0 = |det X0| / |cof X0|_F` (at least eps), then an orthonormal completion. Its domain is every finite `F`, singular and `det F < 0` included (`det R = -1` there); status 0, or 2 with zeros for non-finite input. `svd3` uses the method for its polar route; its routing is unchanged. `"newton"` stays the default, with its domain and statuses unchanged.

- `ti.nw.spectral.sym_eig3(A, method="hybrid")`, also for `sym_eigvals3`, `principal_values` and `sym_expm` (`ti.nw.CAPABILITIES_VERSION` 17; their capability entries list `"methods": ("closed_form", "jacobi", "hybrid")`, `"default_method"` stays `"jacobi"`): per matrix, at run time, cyclic Jacobi when the root mean square `p` of the deviator of `A / max|A_ij|` is at or below the new read-only constant `HYBRID_JACOBI_RTOL` (f64 `2**-26`, f32 `2**-11`, about `sqrt(eps)`, far above `CLOSED_FORM_ISOTROPY_RTOL`), the closed form otherwise; the scale and the deviator are formed once for both branches. It meets the accuracy of Jacobi on every input, near-isotropic ones included; status as Jacobi (status 1 only from its Jacobi branch). Close pairs away from isotropy stay on the closed form, whose 2x2 step keeps them at the rounding level. The default method is unchanged.

- `ti.nw.spectral.sym_eig3(A, method="closed_form_tight")`, also for `sym_eigvals3`, `principal_values` and `sym_expm`, is the new default of all four, replacing `"jacobi"` (`ti.nw.CAPABILITIES_VERSION` 18; their capability entries list `"methods": ("closed_form", "jacobi", "hybrid", "closed_form_tight")` and `"default_method": "closed_form_tight"`). It is the closed form with its isotropy guard at 8 machine epsilons, the new read-only constant `CLOSED_FORM_TIGHT_ISOTROPY_RTOL` (f64 `2**-49`, f32 `2**-20`), instead of `CLOSED_FORM_ISOTROPY_RTOL`. It meets the tight bounds of Jacobi on every input, near-isotropic ones included, at the cost of the closed form. Why the default changed: Jacobi is 3.5 to 4.5 times slower on CUDA in f64; the hybrid's run-time branch slows a whole field when some of its points are near isotropy; and the ported closed form is inaccurate only inside its `1e-12` guard, which the lower guard removes. Code that needs the previous results passes `method="jacobi"`. `"closed_form"`, `"jacobi"` and `"hybrid"` are unchanged.

- `ti.nw.tensors` invariants and mixed 6x9/9x6 layouts (capability kind `"local"`, f32 and f64,
  every backend, `derivative: False`; `ti.nw.CAPABILITIES_VERSION` 19). Invariants of a symmetric
  3x3 matrix (upper triangle read): `principal_invariants(A)` (`I1, I2, I3`),
  `deviatoric_invariants(A)` (`J2, J3` of the deviator; exactly zero for a multiple of the
  identity) and `lode_angle(A)` (radians in `[0, pi/3]`, from `cos(3 theta) = (3 sqrt(3)/2) J3 /
  J2^(3/2)`; exactly 0 for a zero deviator, where the angle is undefined; NaN for NaN, infinite or
  overflowing input). Mixed layouts in Mandel coordinates: the types `T4_6x9` (`mandel_full`,
  `M[a, 3k+l]`) and `T4_9x6` (`full_mandel`, `M[3i+j, b]`); the constant maps
  `mandel_to_full_map(dtype)` (9x6) and `full_to_mandel_map(dtype)` (6x9); the conversions
  `t4_to_mandel_full`, `mandel_full_to_t4`, `t4_to_full_mandel`, `full_mandel_to_t4`,
  `mandel_to_mandel_full`, `mandel_full_to_mandel`, `mandel_to_full_mandel` and
  `full_mandel_to_mandel`. `tensor4_apply` also accepts the two mixed layouts: a `T4_6x9` with a
  3x3 matrix gives a `SymT2`, a `T4_9x6` with a `SymT2` gives a 3x3 matrix.

- `ti.nw.solvers.lu_solve(factor, rhs, scaled=False)` skips both scale divisions for unit-scale factors.

- CUDA offline-cache entries retain verified PTX beside LLVM IR. Eligible warm
  launches skip LLVM optimization and PTX emission. An incompatible image is
  regenerated from IR.

- Native CUDA `sm_121` code generation for NVIDIA GB10 on Linux ARM64.
- LLVM 22 build and runtime compatibility for the native target, including
  PTX 8.8 emission and an AArch64 runtime bitcode build that avoids outlined
  atomics.
- Recursive source-build and clean-install smoke-test instructions, plus
  citation metadata and source attribution.
- Source files modified by the fork carry a modification notice.
- CMake option `TI_WITH_X11` (default `ON`). With `OFF`, a Linux build does
  not compile the X11 window of `ti.GUI` and does not link libX11;
  `ti.GUI(...)` then raises an error that names the option, and
  `ti.GUI(..., show_gui=False)` keeps working. NW Engine wheels are built
  with it off.
- Repaired wheels carry the licence texts of their third-party components,
  with an index, under `dist-info/licenses/third_party/`.
- The `ti.nw` namespace for fork additions; upstream `ti.math` and
  `ti.linalg` are unchanged. `ti.nw.CAPABILITIES_VERSION`,
  `ti.nw.capabilities()` and `ti.nw.supports()` describe the available
  operations, dtypes, backends, representations, layouts and reduction modes;
  `ti.nw.native_identity()` names the native calling-convention version, the
  native body hash and the source commit. `ti.nw.CAPABILITIES_VERSION` is 20 (versions 10
  to 20 are named in the entries above and under Changed):
  version 2 added the compensated summation steps, the reduction modes of
  `dot_into` with the backends of each mode, and the `reduction_mode=`
  keyword of `ti.nw.supports()` (check for version 2 before passing that
  keyword); version 3 added `tensors.tensor4_transform_add`; version 4 the
  `ti.nw.linalg` operations after `axpy` and `dot_into` and the `mask=`
  keyword; version 5 `linalg.csr_matvec` and `linalg.bsr3_matvec`; version
  6 the local solvers under `solvers.` (kind `"native"`, and `"local"` for
  `solvers.givens_rotation`) and their field drivers under `linalg.`. Version 7 extends LU to orders
  1 through 9, unscaled partial pivoting and matrix right-hand sides.
  Version 8 adds the static capability `runtime.cuda_stream`. On CUDA,
  `ti.nw.cuda_stream()` reads the kernel launch handle. Check for zero before
  relying on same-thread stream ordering with external libraries. A C API
  caller can change the launch handle while copies and waits still use zero.
- `ti.nw.tensors`: fourth-order tensor types `T4` and `T4_9` (one 9x9
  paired-index storage, `M[3i+j, 3k+l] = C[i,j,k,l]`), `T4_6` (6x6 Mandel
  operator on Sym(3), order xx, yy, zz, xy, xz, yz, shear scaled by
  `sqrt(2)`) and `SymT2`; explicit checked or projecting conversions between
  them; identity and symmetric-projector constructors.
- `ti.nw.tensors.tensor4_transform(C, A, representation="full"|"mandel")`,
  the four-leg transform of a fourth-order tensor, compiled as one native
  operation on the x64, arm64 and CUDA backends. Inside the compiler it is a
  new typed statement whose native body lives in the LLVM runtime module, so
  the body is not expanded into the calling kernel's IR. It is f32/f64 only,
  has no derivative (differentiated kernels raise an error) and raises an
  error on other backends. The offline-cache key of a kernel that calls it
  includes the native identity, so a kernel compiled against other native
  bodies is never reused.
- `ti.nw.tensors.tensor4_transform_add(acc, C, A, representation="mandel")`,
  `acc + Q C Q^T` for a 6x6 accumulator, the Mandel operator `C` and the 3x3
  `A` of `tensor4_transform`, compiled as one native operation like it. Each
  output element starts its sum from the element of `acc`, so a kernel that
  sums several transforms (`acc = tensor4_transform_add(acc, C, A_k)`) needs
  no separate addition per transform. The result equals
  `acc + tensor4_transform(C, A, representation="mandel")` up to rounding,
  not bit for bit. Mandel representation only (`"full"` raises an error),
  f32/f64, x64, arm64 and CUDA, no derivative.
- Native compensated summation steps (Kahan and Neumaier) for use inside
  kernels, reached through the internal module `taichi.nw._compensated`
  (`kahan_step`, `neumaier_step`; the total is `s + c` for both). They run
  as native code compiled without fast-math flags, so that
  `fast_math=True`, Taichi's default, cannot reassociate their additions and
  drop the compensation, as it can when the same steps are written as Taichi
  code. f32/f64 scalars on x64, arm64 and CUDA, no derivative; other
  backends raise an error when the kernel is compiled. `ti.nw.capabilities()`
  lists them.
- `ti.nw.solvers.LUFactor` and `CholeskyFactor`: local factor values inside
  kernels and `ti.func`, each a fixed tuple of local variables (no struct
  type). `LUFactor`: `lu` (n x n, L unit-lower and U packed), `perm` (i32),
  `row_scale`, `col_scale`, `status` (i32), `min_scaled_pivot`;
  `CholeskyFactor`: `l` (lower), `status`. Built with
  `from_tuple(values, n, dtype)` (f32/f64, any `n >= 1`, member shapes and
  types checked) and taken apart with `as_tuple()`; `fac.ok` is
  `status == STATUS_OK`. Assignment copies, reassignment requires the same
  kind, `n` and dtype, and a `ti.func` receives a copy. Status codes
  `STATUS_OK` 0, `STATUS_ZERO_PIVOT` 1, `STATUS_NONFINITE` 2,
  `STATUS_NOT_SPD` 3, and `STATUS_UNINITIALIZED` -1 (a factor never
  written, for which `ok` is false); other negative codes are reserved.
- `ti.nw.solvers.LUFactorFields(n, dtype, shape, offset=None)` and
  `CholeskyFactorFields(...)`: one dense field per factor member (no struct
  field), all of one shape and offset, keeping a factor per element across
  kernels. `fields.load(*idx)` and `fields.store(factor, *idx)` work inside
  kernels and `ti.func`, with unpacked indices or one `ti.grouped` index.
  `status` starts at `STATUS_UNINITIALIZED`, so a slot never stored loads
  with `ok` false. Nothing tracks the matrix a stored factor came from.
- `ti.nw.linalg.describe`, `axpy` and `dot_into`: whole-field operations on
  existing dense scalar, vector and matrix fields (AoS or SoA, any offset),
  with coefficients and results in 0-D fields so that a reduction can feed a
  later update without a host read. Sparse SNodes, quantized types, struct
  fields and ndarrays raise `ti.nw.linalg.FieldLayoutError`.
- `ti.nw.linalg.dot_into(..., reduction_mode=...)`: `"atomic"` (default)
  is the plain atomic sum and runs on every backend; `"kahan"` and
  `"neumaier"` are compensated sums on the device. Products are added into
  up to 4096 partial sums, which one thread then adds with the native Kahan
  or Neumaier (improved Kahan-Babuska) steps above, so the error bound grows
  with the size of a partial (about 1024 elements) rather than with the
  field size. Neumaier also stays exact when large partials cancel. The
  compensated modes run on x64, arm64 and CUDA only; on other backends
  `dot_into` raises an error at the call. `ti.nw.capabilities()` lists the
  modes under `"reduction_modes"` and their backends under
  `"reduction_mode_archs"`, and `ti.nw.supports(..., reduction_mode=,
  arch=)` answers for one mode on one backend.
- `ti.nw.linalg.axpy` and `dot_into` share compiled kernels between fields.
  On x64, arm64 and CUDA, a field that is the only content of one `dense`
  SNode directly under the root (scalar, or vector/matrix in AoS layout, any
  shape and offset) or a 0-D field under the root is passed to the kernel as
  its own storage, a field view, so one kernel instance per operation,
  element type and reduction mode serves every such field, and its
  offline-cache key does not depend on the field or its SNode tree. Nothing
  is copied and no transfer or wait is added. SoA components, blocked
  layouts, a `dense` cell shared with other fields, components of different
  dtypes, other backends and calls
  made while a `ti.ad.Tape` is recording use the per-field kernels as
  before. Both routes evaluate the same expression for each element;
  `dot_into` adds the same products, in an order that neither route fixes.
- `ti.nw.linalg.copy`, `fill`, `scale` and `axpby` (`y <- (scale_y *
  beta) * y + (scale_x * alpha) * x`) update fields in place, with
  coefficients given as Python numbers or 0-D float fields read on the
  device, formed in f64 and rounded to the field dtype once.
  `norm_sq_into` and `norm_into` write the squared and the plain Frobenius
  norm into a 0-D field, with the reduction modes of `dot_into` and its
  partial-sum bank. In the compensated modes of all three, an infinite or
  NaN term or a sum that overflows gives the result of the plain sum (+inf,
  -inf or NaN); `dot_into` returned NaN there before. `max_abs_into` writes the largest magnitude (0 when no
  element is active, NaN when one is NaN) and `check_finite_into` writes 1
  into a 0-D i32 field when every element is finite, else 0; both compare
  bit patterns as integers, so the result is exact and holds under fast
  math; an f32 subnormal widened into an f64 result is kept exactly. All take the field-view route of `axpy`.
- Every `ti.nw.linalg` operation takes `mask=`, a dense i32, i8 or u1
  scalar field with the operands' shape and offset. Elements whose mask
  entry is 0 are never written and never contribute to a result, so NaNs
  there do not reach a reduction. An i32 or i8 mask stored like a viewable field is passed as a
  view; a u1 mask or one without such storage uses the per-field kernels.
  Updates take `valid=` as `axpy` does.
- `ti.nw.linalg.multi_dot_into(outs, x, ys)` writes `x . ys[k]` into
  element k of a 1-D float field, up to 8 products per pass over `x` (more
  take further passes), with the reduction modes of `dot_into`; each result
  equals `dot_into` up to the order of additions.
- `ti.nw.linalg.update_x_r_and_norm_sq_into(r2, x, r, alpha, p, Ap)` does
  `x += alpha p`, `r -= alpha Ap` and `r2 <- r . r` in one pass, and
  `mul_and_dot_into(out, z, diag, r)` does `z <- diag * r` and
  `out <- r . z` in one pass. The updated fields are bit-identical to the
  unfused `axpy` calls or product; the sums equal the unfused reductions up
  to the order of additions. With `valid` holding 0 nothing is written,
  the result included.
- `ti.nw.linalg.CSRMatrix(indptr, indices, values, shape)` and
  `BSR3Matrix(indptr, indices, values, block_shape)` describe a sparse
  matrix held in existing fields (i32 row pointers and column indices; f32
  or f64 values, for BSR3 as a `Matrix.field(3, 3)` or a
  `(nnz_blocks, 3, 3)` field of row-major blocks), and
  `ti.nw.linalg.matvec(op, x, y, alpha=, beta=, valid=)` computes
  `y <- beta y + alpha A x` on the device, one parallel iteration per row
  or block row with a plain serial row sum, without a host read. BSR3 takes
  `Vector.field(3)` or flat vectors. The structure is checked once at
  construction (one read of the index fields, `check_structure=False` to
  skip it), and the index fields must not be modified afterwards;
  `update_values` takes new numeric values. Indices are formed in i32, so
  `9 * nnz_blocks` and three times the block rows and columns (for CSR the
  rows, columns and entries) must fit in i32. A literal `beta=0.0`
  overwrites `y` without reading it; a 0-D field holding 0 multiplies the
  old `y`. Viewable fields share one compiled kernel per format and element
  type across matrices of any size, for each way of passing the
  coefficients (number or 0-D field, literal zero beta) and the `valid`
  flag. Taichi kernels only; upstream `ti.linalg` sparse matrices are not
  used.
- `ti.nw.linalg.describe` rejects a vector or matrix field whose components
  were placed separately with different shapes or offsets; the operations
  indexed every component with the first one's.
- Every `ti.nw.linalg` operation has an
  entry in `ti.nw.capabilities()`, the sums with their reduction modes and
  the backends of each mode, and `matvec` one entry per format
  (`linalg.csr_matvec`, `linalg.bsr3_matvec`).
- Local solvers in `ti.nw.solvers`, each one native operation (one IR
  statement per call site) on x64, arm64 and CUDA, f32/f64, no derivative;
  finiteness is tested on bit patterns, so results do not depend on
  `fast_math`:
  - `lu_factor(A, pivot_tol=None)` and `lu_solve(factor, b)`: LU of orders 1 through 9 with
    one pass of row-then-column equilibration and scaled partial pivoting
    (lowest row on ties); fails when a scaled pivot is not above `pivot_tol`
    (default 16 machine epsilons; a negative Python tolerance raises
    `TaichiTypeError`, a negative kernel value fails). `lu_solve` gives the
    zero vector or matrix when the factor's status is not `STATUS_OK` or its `perm`
    holds an out-of-range row index; an infinite or NaN right-hand side
    reaches its own result column. Matrix RHS supports 1 through 9 columns.
    With `equilibrate=False` partial pivoting uses absolute magnitudes and
    the default tolerance is zero.
  - `triangular_solve(A, b, lower=, trans=, unit_diagonal=, diag_tol=0.0)`
    for orders 1 to 16, returning `(x, status)`: status 1 for a pivot `p`
    with `p == 0` or `|p| <= diag_tol` or a negative kernel value of
    `diag_tol` (a negative Python number raises `TaichiTypeError`), 2 for an
    infinite or NaN value, and then `x` is zero.
  - `cholesky_factor(A, diag_tol=0.0)` and `cholesky_solve(factor, b)` for
    orders 1 to 32, reading only the lower triangle of `A`; status
    `STATUS_NOT_SPD` or `STATUS_NONFINITE` leaves `l` all zero, and the
    solve gives the zero vector for such a factor; with a valid factor an
    infinite or NaN right-hand side reaches the result, as in `lu_solve`.
  - `sym_eigvals(A, active_n=None)` and `sym_lstsq(A, b, active_n=None,
    rcond=None)`: eigenvalues (ascending) and the minimum-norm least-squares
    solution with its rank, on the leading `active_n x active_n` block of a
    symmetric matrix of order 1 to 9, `active_n` read at run time; cyclic
    Jacobi rotations, no `A^T A`. `rcond` defaults to `eps * active_n`, as
    `numpy.linalg.lstsq(rcond=None)`. On failure every output is zero.
  - `givens_rotation(a, b)`: `(c, s, r)` of a real plane rotation, Taichi
    code on every backend.
- Field drivers `ti.nw.linalg.triangular_solve_field`, `sym_eigvals_field`
  and `sym_lstsq_field`: one solve on dense scalar fields in a kernel of one
  thread, with `active_n=` and `valid=` read on the device and no host read.
  Viewable fields share one compiled kernel per dtype and triangle mode
  across sizes for the triangular driver, and per order and dtype for the
  symmetric ones. The symmetric
  drivers run on x64, arm64 and CUDA, the triangular one on every backend.
- Diagnostic environment variable `TI_NW_CUDA_TARGET` (for example
  `sm_86`) to emit CUDA code for a target below the device's own, for
  measurements; see BUILD.md. It is not a supported interface. The emitted
  CUDA target is now part of a kernel's offline-cache key, so a kernel
  compiled for one target is never reused for another, also when GPUs of
  different capability share a cache directory.
- Shared offline-cache writers and cleaners use an OS file lock. Writers
  wait up to 30 seconds. Cleaners and Windows metadata readers wait up to
  200 ms. Set `TI_OFFLINE_CACHE_LOCK_TIMEOUT_MS` to a nonnegative number
  of milliseconds to override both deadlines.
- Kernel files and cache metadata are published by atomic replacement.
  POSIX readers can load the previous complete file during a write.
  Writers and cleaners remove temporary files older than 24 hours for
  their cache lock.
- `misc/check_env.py --for build|test [--arch cpu,cuda] [--strict]` checks
  the environment against `requirements_dev.txt` (build) or
  `requirements_test.txt` (tests) and, with `--arch cuda`, looks for the
  CUDA driver, cuSPARSE, cuSOLVER and cuBLAS under the names the CUDA
  backend opens. `tests/run_tests.py` and the pytest configuration of
  `tests/python` print its table at the start of a session;
  `TI_TEST_ENV_STRICT=1` stops the session when something is missing (see
  BUILD.md).
- Scoped-profiler scopes (`ti.profiler.print_scoped_profiler_info()`) on
  the LLVM compile path, the offline cache and the CUDA first launch: cache
  key, cache lookup and `.tic` reading, parsing and verification, task
  linking and module clones, cache writing at finalize with its lock waits,
  runtime bitcode loading and patching, and, on CUDA, the stages of PTX
  generation, the driver's module load, the runtime and kernel modules
  separately, and the first launch of each kernel. Diagnostic environment
  variable `TI_NW_CUDA_JIT_STATS=1` prints one line of process counters
  (modules JIT-compiled, PTX bytes, driver loads, cache hits and misses,
  `.tic` files read and written) at the end of every program; see BUILD.md.
  It is not a supported interface.
- Local value protocol: a Python object that defines `_ti_expr_init()` (make
  a local copy) and `_assign(other)` (copy into an existing local) can be
  assigned to a local variable in a kernel or `ti.func`, reassigned, passed
  by value to a `ti.func` and returned from one. Objects matched by an
  earlier case of local initialization (scalars, vectors, matrices, structs,
  lists, tuples, dicts, `data_oriented` objects) are unchanged. Internal;
  not a supported interface.

### Compatibility

- The wheel is distributed as `nw-engine` `0.1.0` instead of `taichi`.
  Read the fork version with `importlib.metadata.version("nw-engine")`.
- The fork includes the upstream Taichi v1.7.4 changes and keeps
  `import taichi`. `taichi.__version__` still reports `1.7.4`, which
  identifies the upstream interface; it is not the fork's release version.
- `nw-engine` and upstream `taichi` both provide `import taichi` and must
  not be installed in the same environment.
- The upstream Taichi version check, which contacts the upstream version
  server, is off by default. Set `TI_ENABLE_VERSION_CHECK=ON` to enable it;
  `TI_SKIP_VERSION_CHECK=ON` still disables it and takes precedence.
- The wheel does not include the `.git` pointer file that upstream's wheel
  carries in `taichi/assets/`; the other bundled assets are unchanged.
- Direct field cuFFT and native NCCL halo exchange are NumerixWeave
  features. They are not additional FFT or collective APIs in this fork.
- `dir(taichi)` has the additional name `nw`.
- `taichi` and `taichi.math` also export `erf` and `erfc` (the error function
  and its complement, elementwise, on the LLVM CPU and CUDA backends), which
  Taichi 1.7.4 does not have. A kernel that uses them does not run on
  upstream Taichi 1.7.4.

### Changed

- First launch of kernels with many inlined call sites is shorter. In `cfg_optimization`, the
  value replacements made by store-to-load forwarding, redundant-load removal and dead-store
  elimination now find the statements to edit through an operand-use index kept for one
  optimisation run, where each replacement rescanned the enclosing block before. Which loads
  are forwarded and which stores are removed is unchanged, and so is the compiled code.
  Measured on a GB10, cold first launch of one kernel with eight `ti.nw` spectral and tensor
  call sites went from 32.5 s to 20.4 s on the CPU and from 31.3 s to 19.4 s on CUDA; kernels
  with few call sites change little, and the time still grows faster than the number of call
  sites. Two diagnostic environment variables, read once per process: `TI_NW_CFG_USE_INDEX=0`
  restores the rescanning form, and `TI_NW_CFG_VERIFY_USE_INDEX=1` compares both before every
  replacement, aborts on a difference and prints one counter line per optimisation run.

- `ti.nw.solvers.lu_factor` and `lu_solve` (orders 1 through 9, equilibrated and unscaled factors,
  vector and matrix right-hand sides, `scaled=True` and `scaled=False`) are inlined into the
  calling kernel by default on the x64, arm64 and CUDA backends, where they were calls before
  (`ti.nw.CAPABILITIES_VERSION` 20; capability entries unchanged). Measured on the GB10 on
  isolated factor and solve kernels of orders 6, 7 and 9, the inlined form was faster on CUDA and
  on the CPU, with the same first-launch time. Each call site now holds a copy of the body, so a
  kernel with many LU call sites compiles longer; that was not measured. Results agree with the
  previous form within rounding and can differ in the last bits; kernels cached by an earlier
  engine are compiled again. `ti.nw._native.set_inline_policy("outline")` keeps the previous
  called form, for every native operation.

- Declaration and warning tracebacks reuse cached source lines. Editing a
  file during the process can leave its previous line text in a traceback.
  Log messages read their caller location directly from the frame.
- Kernel and function decorators reuse cached source lines for class detection.

- LLVM kernel compilation reads required runtime function bodies from a
  shared bitcode buffer when linking each kernel.
  This replaces a full copy of the runtime module per kernel. The struct
  types of a kernel's linked module now carry a numeric suffix that depends
  on how many kernels were linked before it (`%struct.RuntimeContext.126`),
  so the bytes of an offline-cache file are no longer the same from run to
  run. Cache keys, cache hits and the generated code are unchanged.

- Whole-kernel common subexpression elimination finds the uses of an
  eliminated statement in an index of users built once per round, erases the
  eliminated statements of a round together, and looks up visible candidates
  by statement kind and operands. This draws on Quadrants pull requests 577
  by Alexis Duburcq and 1013 by Zhaofeng Luo and Hugh Perkins (see
  PROVENANCE.md). Equal candidates in one scope are chosen in a fixed order:
  a pointer that activates first, otherwise the earliest. Uses in sibling
  blocks of the same offload now receive the replacement when a statement
  directly in one block is erased; previously they were left pointing to the
  erased statement.
- Lowering of the frontend AST no longer searches the enclosing block for
  uses of each frontend statement it replaces. Frontend statements have no
  such uses, so the lowered IR is unchanged; the search made lowering time
  grow with the square of the number of statements in a block.
- Constant folding finds the uses of a folded statement in a list of users
  built once per round, instead of searching the statement's block and the
  enclosing blocks for each statement it folds. It rewrites the same uses as
  the search did, so the folded IR is unchanged; the search made the time of
  the pass grow with the square of the number of statements in a block.
- Each kernel and `ti.func` keeps the source text it was read from and the
  position-info strings built from it, instead of reading the source and
  building the strings again on every transform (after each `ti.init`, for
  each template instance and at each call site of an inlined function).
  The source is read again when the function object or the size or
  modification time of its file changes. Inlined calls share the file stamp
  during one kernel transform. Compile errors, debug messages and
  the frontend IR are unchanged; global and closure values are still read
  at every transform.
- `requirements_dev.txt` lists the packages the wheel build needs
  (setuptools 60 or later, wheel, scikit-build, pybind11, numpy, ninja) and
  no longer the lint and release tools. `requirements_test.txt` takes
  pytest-xdist 3.2 or later from PyPI instead of a git fork, adds
  setuptools, and no longer lists matplotlib, setproctitle, marko, pyevtk
  and wget, which no test imports. Without the fork of pytest-xdist, a
  worker is not restarted after a failing test.

### Fixed

- CUDA kernels could fail with `CUDA_ERROR_MISALIGNED_ADDRESS` when a tensor
  crossed offloaded tasks, for example an f64 LU factor used in a parallel loop.
  The inherited upstream allocator packed tensor temporaries without aligning
  their elements. Each tensor now starts at its element alignment.

- `ti.nw.linalg.describe`, `axpy` and `dot_into` raise `FieldLayoutError`
  for fields from a destroyed SNode tree, including after its id is reused.
  Field descriptors expose the tree generation as `snode_tree_generation`.

- Store-to-load forwarding in `cfg_optimization` could replace a load with
  a value that an intervening store through another index had overwritten.
  When a field (or ndarray) element was stored before a branch or loop, then
  stored again through other indices, the check for stores between the
  definition and the load could skip a store that a later store through the
  same index overwrites, for example `x[i] = 4` in `x[k] = 3; if c: ...;
  x[i] = 4; x[j] = 3; y = x[k]; x[i] = 5`. With `i == k` and `j != k`, `y`
  became 3 instead of 4. Identical store elimination used the same check and
  could remove a store such as a second `x[k] = 3` that restores the
  element. The defect is present in Taichi 1.7.4. Every store of the basic
  block that precedes the access and may write its address is now checked.
  Kernels compiled with `cfg_optimization` on, the default, are affected;
  the results of an affected kernel change where the indices coincide at run
  time, and loads that were removed before may now be kept. Setting
  `TI_NW_FWD_AUDIT` lists the affected loads and stores while kernels
  compile (see `BUILD.md`).

- Collecting a scalar ndarray or sparse matrix builder after a runtime reset
  no longer asks the new Program to delete the old allocation.

- `ti example` imports the `rich` submodules it uses (`rich.table`,
  `rich.box`, `rich.syntax`) instead of relying on other imports to load
  them; with rich 15 it stopped with an `AttributeError`.
- Looking for `clang++-10` (`taichi.lang.util.get_clangpp`, used by
  `ti.lang.source_builder` and `tests/python/test_external_func.py`) uses
  `shutil.which` instead of `distutils`, which Python 3.12 no longer has.

- The C++ test of the LLVM offline cache (`tests/cpp/llvm/llvm_offline_cache_test.cpp`)
  compiles with LLVM 22: it uses the headers and target-machine options of
  current LLVM and no longer switches off opaque pointers.
- On CPU backends, the native bodies of `ti.nw` operations are now compiled
  for the host, like the kernels that call them, instead of for the baseline
  CPU that the runtime bitcode names. Where that baseline lacks FMA
  instructions and the host has them (x86_64), the multiply-adds of the
  tensor transforms are now fused, so their results change in the last bits,
  and whether a body stays a call (the CPU default) or is inlined into the
  kernel no longer changes them. On arm64, whose baseline already fuses,
  results do not change.
- Store-to-load forwarding no longer assumes that every store to a local
  tensor has an IR value. A statement that writes a whole local tensor
  without one (a native tensor operation, a bitcode call) followed by a load
  of one element could make it dereference a null pointer.
- A missing or damaged JIT cache entry is recompiled and replaced atomically.
  Kernel cache metadata format 2 adds a SHA-256 checksum. The kernel file
  digest covers its build, kernel key, architecture and metadata boundary.
  Existing JIT caches are rebuilt on first use.
- The offline cache no longer reuses kernels compiled by another build.
  Every NW Engine build reports Taichi version 1.7.4, which was the only
  thing the cache metadata recorded. The kernel offline-cache metadata
  (`ticache.tcb`) now carries a fork stamp and the source commit of the
  build that wrote it, and a cache from another build is ignored and,
  under the default cleaning policy, deleted when the program ends. Caches
  written by upstream Taichi or by earlier fork builds are treated the same
  way, and upstream Taichi treats caches written by the fork as another
  version. Two builds from the same commit, including one with uncommitted
  changes, still share a cache. LLVM AOT modules are unchanged: their
  metadata keeps the Taichi 1.7.4 layout and version check.

The first release is tagged `v0.1.0`. No DOI has been assigned.
See [source provenance](PROVENANCE.md) for revision details.
