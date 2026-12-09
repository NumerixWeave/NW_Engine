# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The caller's IR holds one native tensor operation per call site.

The native body is not expanded into the kernel: the last printed IR of a kernel
with N call sites contains exactly N operation statements and its statement
count grows by a bounded packing cost per site.
"""

import re

import pytest

import taichi as ti
from taichi.nw import _compensated, solvers
from taichi.nw import tensors as tt
from tests import test_utils

OP_PATTERN = re.compile(r": nw\.tensor4_transform_full<f64>")
STMT_PATTERN = re.compile(r"\$\d+ ?[=:]")


BLOCK_START = re.compile(r"^kernel \{\n", re.MULTILINE)
BLOCK_END = re.compile(r"^\}\n", re.MULTILINE)


def _last_ir_block(stdout):
    """Return the last IR block printed to stdout.

    The printer writes each block to stdout as an unindented `kernel {` line,
    the indented statements and an unindented `}` line. The pass name that
    precedes a block goes through the logger to stderr, so it cannot be used to
    find blocks here.
    """
    starts = [m.end() for m in BLOCK_START.finditer(stdout)]
    assert starts, "no IR was printed"
    block = stdout[starts[-1] :]
    end = BLOCK_END.search(block)
    return block[: end.start()] if end else block


def _compile_with_sites(sites):
    C = tt.T4(ti.f64).field(shape=4)
    A = ti.Matrix.field(3, 3, ti.f64, shape=(4, 16))
    out = tt.T4(ti.f64).field(shape=4)

    @ti.kernel
    def run():
        for i in C:
            acc = C[i] * 0.0
            for s in ti.static(range(sites)):
                acc += tt.tensor4_transform(C[i], A[i, s])
            out[i] = acc

    run()


@pytest.mark.parametrize("sites", [1, 4, 16])
@test_utils.test(arch=[ti.cpu], default_fp=ti.f64, print_ir=True)
def test_one_statement_per_call_site(capfd, sites):
    capfd.readouterr()
    _compile_with_sites(sites)
    block = _last_ir_block(capfd.readouterr().out)
    assert len(OP_PATTERN.findall(block)) == sites


ADD_PATTERN = re.compile(r": nw\.tensor4_transform_mandel_acc<f64>")


@pytest.mark.parametrize("sites", [1, 4, 16])
@test_utils.test(arch=[ti.cpu], default_fp=ti.f64, print_ir=True)
def test_one_statement_per_accumulating_site(capfd, sites):
    C = tt.T4_6(ti.f64).field(shape=4)
    A = ti.Matrix.field(3, 3, ti.f64, shape=(4, 16))
    out = tt.T4_6(ti.f64).field(shape=4)

    @ti.kernel
    def run():
        for i in C:
            acc = C[i] * 0.0
            for s in ti.static(range(sites)):
                acc = tt.tensor4_transform_add(acc, C[i], A[i, s])
            out[i] = acc

    capfd.readouterr()
    run()
    block = _last_ir_block(capfd.readouterr().out)
    assert len(ADD_PATTERN.findall(block)) == sites


STEP_PATTERN = re.compile(r": nw\.compensated_neumaier_step<f64>")


@pytest.mark.parametrize("steps", [1, 4, 16])
@test_utils.test(arch=[ti.cpu], default_fp=ti.f64, print_ir=True)
def test_one_statement_per_compensated_step(capfd, steps):
    x = ti.field(ti.f64, shape=4)
    out = ti.field(ti.f64, shape=4)

    @ti.kernel
    def run():
        for i in x:
            s = ti.cast(0, ti.f64)
            c = ti.cast(0, ti.f64)
            for _ in ti.static(range(steps)):
                s, c = _compensated.neumaier_step(s, c, x[i])
            out[i] = s + c

    capfd.readouterr()
    run()
    block = _last_ir_block(capfd.readouterr().out)
    assert len(STEP_PATTERN.findall(block)) == steps


# One call of each local solver operation, written for the tests here and in
# test_nw_cache.py. A call takes a local matrix A and a vector b of order n
# and returns a local value ("matrix" or "vector" in `out`) and an i32 value;
# the call of a solve also factors A. `orders` lists the orders the operation
# accepts that the tests use, the first being the default.
class SolverCall:
    def __init__(self, orders, out, call):
        self.orders = orders
        self.out = out
        self.call = call


def _lu_factor(A, b):
    fac = solvers.lu_factor(A)
    return fac.lu, fac.status


def _lu_unscaled(A, b):
    fac = solvers.lu_factor(A, equilibrate=False)
    return fac.lu, fac.status


def _lu_solve(A, b):
    fac = solvers.lu_factor(A)
    return solvers.lu_solve(fac, b), fac.status


def _lu_solve_unscaled(A, b):
    fac = solvers.lu_factor(A, equilibrate=False)
    return solvers.lu_solve(fac, b, scaled=False), fac.status


def _triangular_solve(A, b):
    return solvers.triangular_solve(A, b)


def _cholesky_factor(A, b):
    fac = solvers.cholesky_factor(A)
    return fac.l, fac.status


def _cholesky_solve(A, b):
    fac = solvers.cholesky_factor(A)
    return solvers.cholesky_solve(fac, b), fac.status


def _sym_eigvals(A, b):
    return solvers.sym_eigvals(A)


def _sym_lstsq(A, b):
    x, rank, status = solvers.sym_lstsq(A, b)
    return x, rank + status


SOLVER_CALLS = {
    "lu_factor_equilibrated": SolverCall((9, 7, 6), "matrix", _lu_factor),
    "lu_solve_vec": SolverCall((9, 7, 6), "vector", _lu_solve),
    "lu_factor_unscaled": SolverCall((6, 7, 9), "matrix", _lu_unscaled),
    "lu_solve_unscaled": SolverCall((6, 7, 9), "rhs_matrix", _lu_solve_unscaled),
    "lu_solve_mat": SolverCall((7, 6, 9), "rhs_matrix", _lu_solve),
    "triangular_solve": SolverCall((3, 7), "vector", _triangular_solve),
    "cholesky_factor": SolverCall((3, 5), "matrix", _cholesky_factor),
    "cholesky_solve_vec": SolverCall((3, 5), "vector", _cholesky_solve),
    "sym_eigvals_bounded": SolverCall((4, 9), "vector", _sym_eigvals),
    "sym_lstsq_bounded": SolverCall((4, 9), "vector", _sym_lstsq),
}


def solver_kernel(op, dtype, n, sites=1, cols=6):
    """A kernel with `sites` calls of solver operation `op` per element, its fields unfilled."""
    spec = SOLVER_CALLS[op]
    A = ti.Matrix.field(n, n, dtype, shape=(2, sites))
    if spec.out == "rhs_matrix":
        b = ti.Matrix.field(n, cols, dtype, shape=2)
        out = ti.Matrix.field(n, cols, dtype, shape=2)
    else:
        b = ti.Vector.field(n, dtype, shape=2)
        if spec.out == "matrix":
            out = ti.Matrix.field(n, n, dtype, shape=2)
        else:
            out = ti.Vector.field(n, dtype, shape=2)
    code = ti.field(ti.i32, shape=2)

    @ti.kernel
    def run():
        for i in b:
            acc = out[i] * 0
            total = 0
            for s in ti.static(range(sites)):
                value, status = spec.call(A[i, s], b[i])
                acc += value
                total += status
            out[i] = acc
            code[i] = total

    return run


@pytest.mark.parametrize("sites", [1, 4, 16])
@pytest.mark.parametrize("op", sorted(SOLVER_CALLS))
@test_utils.test(arch=[ti.cpu], default_fp=ti.f64, print_ir=True)
def test_one_statement_per_solver_call_site(capfd, op, sites):
    run = solver_kernel(op, ti.f64, SOLVER_CALLS[op].orders[0], sites)
    capfd.readouterr()
    run()
    block = _last_ir_block(capfd.readouterr().out)
    assert len(re.findall(rf": nw\.{op}<f64>", block)) == sites
