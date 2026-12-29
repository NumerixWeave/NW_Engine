# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The spectral functions of a decomposition as functions of its members.

A native body takes the members of a ``SymEig3`` as three operands. Each
function here builds the ``SymEig3`` from them and calls the public function,
so the table of generated bodies names a function of plain operands while the
public functions keep their type.
"""

from taichi.lang.expr import Expr
from taichi.nw import spectral


def _decomposition(evals, evecs, status):
    return spectral.SymEig3.from_tuple((evals, evecs, status), Expr(evals).element_type())


def spd_log(evals, evecs, status, floor, native=False):
    return spectral.spd_log(_decomposition(evals, evecs, status), floor, native=native)


def sym_invsqrt(evals, evecs, status, floor, native=False):
    return spectral.sym_invsqrt(_decomposition(evals, evecs, status), floor, native=native)


def positive_part(evals, evecs, status, native=False):
    return spectral.positive_part(_decomposition(evals, evecs, status), native=native)


def dlog_full(evals, evecs, status, floor, native=False):
    return spectral.dlog_full(_decomposition(evals, evecs, status), floor, native=native)


def dsqrt_full(evals, evecs, status, floor, native=False):
    return spectral.dsqrt_full(_decomposition(evals, evecs, status), floor, native=native)


def dsqrt_apply(evals, evecs, status, H, floor, native=False):
    return spectral.dsqrt_apply(_decomposition(evals, evecs, status), H, floor, native=native)


def dlog_apply(evals, evecs, status, H, floor, native=False):
    return spectral.dlog_apply(_decomposition(evals, evecs, status), H, floor, native=native)


def positive_part_tangent_full(evals, evecs, status, native=False):
    return spectral.positive_part_tangent_full(_decomposition(evals, evecs, status), native=native)


def positive_part_tangent_apply(evals, evecs, status, H, native=False):
    return spectral.positive_part_tangent_apply(_decomposition(evals, evecs, status), H, native=native)


def eig3_derivative_full(evals, evecs, status, g, native=False):
    return spectral.eig3_derivative_full(_decomposition(evals, evecs, status), g, native=native)


def eig3_derivative_apply(evals, evecs, status, g, H, native=False):
    return spectral.eig3_derivative_apply(_decomposition(evals, evecs, status), g, H, native=native)


def sym_exp(evals, evecs, status, native=False):
    return spectral.sym_exp(_decomposition(evals, evecs, status), native=native)


def dexp_full(evals, evecs, status, native=False):
    return spectral.dexp_full(_decomposition(evals, evecs, status), native=native)


def dexp_apply(evals, evecs, status, H, native=False):
    return spectral.dexp_apply(_decomposition(evals, evecs, status), H, native=native)


def sym_eig3(A, method, native=False):
    r = spectral.sym_eig3(A, method=method, native=native)
    return r.evals, r.evecs, r.status
