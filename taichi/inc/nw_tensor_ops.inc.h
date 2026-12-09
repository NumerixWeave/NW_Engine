// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

// Operations of the typed tensor-op statement (NwTensorOpStmt). The order
// defines the numeric operation ids; append new operations at the end. The
// native body of operation <name> for element type <dt> is the runtime
// function nw_<name>_<dt> in runtime_module/nw_tensor_ops.h.

// 4-leg transform of a full fourth-order tensor in 9x9 paired-index storage.
PER_NW_TENSOR_OP(tensor4_transform_full)
// The same transform of a 6x6 Mandel operator on Sym(3).
PER_NW_TENSOR_OP(tensor4_transform_mandel)
// Calling-convention probes: no numerical meaning, used by the ABI tests.
PER_NW_TENSOR_OP(abi_probe_affine)
PER_NW_TENSOR_OP(abi_probe_factor)
// One step of a compensated sum, (sum, compensation, term) -> (sum,
// compensation), in Kahan's and in Neumaier's form. The total of the terms
// folded so far is sum + compensation.
PER_NW_TENSOR_OP(compensated_kahan_step)
PER_NW_TENSOR_OP(compensated_neumaier_step)
// acc + Q C Q^T for a 6x6 accumulator acc, a 6x6 Mandel operator C and the
// 3x3 matrix A of the Mandel transform; acc starts each output's sum.
PER_NW_TENSOR_OP(tensor4_transform_mandel_acc)
// LU factorization of a square matrix with row-then-column equilibration and
// scaled partial pivoting, (A, pivot_tol) -> (lu, perm, row_scale,
// col_scale, status, min_scaled_pivot), and the solve of one right-hand side
// with that factor, (lu, perm, row_scale, col_scale, status, b) -> x.
PER_NW_TENSOR_OP(lu_factor_equilibrated)
PER_NW_TENSOR_OP(lu_solve_vec)
// Signed triangular solve with an absolute pivot tolerance and an i32 status.
PER_NW_TENSOR_OP(triangular_solve)
// Cholesky factorization (A, tol) -> (L, status) of the lower triangle of A,
// and the solve (L, status, b) -> x of one right-hand side with its factor.
PER_NW_TENSOR_OP(cholesky_factor)
PER_NW_TENSOR_OP(cholesky_solve_vec)
// Eigenvalues of the leading k x k block of a symmetric matrix of order 1 to
// 9, and the minimum-norm least-squares solution of a symmetric system on
// such a block; k is an operand read at run time.
PER_NW_TENSOR_OP(sym_eigvals_bounded)
PER_NW_TENSOR_OP(sym_lstsq_bounded)
// Partial pivoting without equilibration, and a solve with matrix right-hand side.
PER_NW_TENSOR_OP(lu_factor_unscaled)
PER_NW_TENSOR_OP(lu_solve_mat)
// Unit-scale solve, (lu, perm, status, vector or matrix rhs) -> x.
PER_NW_TENSOR_OP(lu_solve_unscaled)
// Mode products on the first and third legs of a full fourth-order tensor in
// 9x9 paired-index storage, (C, A, B) -> E with
// E[i][j][k][l] = A[i][m] B[k][n] C[m][j][n][l].
PER_NW_TENSOR_OP(tensor4_mode2)
