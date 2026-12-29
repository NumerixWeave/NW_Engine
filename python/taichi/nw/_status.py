# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The status codes of ``ti.nw``, in one list.

An operation that can fail returns an i32 status. The modules export the codes
their operations return; every value is defined here.

Common to every module, with the same meaning whichever operation returned it:

* ``STATUS_UNINITIALIZED`` -1: a result slot that was never written. Negative
  codes are reserved for states that are not the result of an operation.
* ``STATUS_OK`` 0: success.
* ``STATUS_NONFINITE`` 2: an infinite or NaN value, in an input or, for an
  operation that tests its result (such as
  ``ti.nw.tensors.two_point_tangent_apply``), in the result, overflow
  included, or in a value computed from the input that the operation tests
  (such as the residual of ``ti.nw.solvers.local_newton``). Each operation
  states which values it tests.

Module-local, released in 0.1.0 (legacy): 1 and 3 have one meaning in
``ti.nw.solvers`` and another in ``ti.nw.spectral``, and are unambiguous only
together with the operation that returned them:

* ``ti.nw.solvers``: ``STATUS_ZERO_PIVOT`` 1, ``STATUS_NOT_SPD`` 3.
* ``ti.nw.spectral``: ``STATUS_NOT_CONVERGED`` 1, ``STATUS_OUTSIDE_DOMAIN`` 3.

No module defines a code from 4 to 15. Every other code is unique across all
modules and is allocated here, from 16 on:

* ``STATUS_ITERATION_LIMIT`` 16: an iteration stopped at its iteration limit
  without meeting its tolerance (``ti.nw.solvers``).
* ``STATUS_LINE_SEARCH_FAILED`` 17: a line search found no acceptable step
  (``ti.nw.solvers``).
* ``STATUS_OUTSIDE_BOUNDS`` 18: the seed of an iteration is outside the
  bounds given by the caller, or no step length the operation tries keeps the
  iterate inside them; no iterate is ever moved outside or clamped
  (``ti.nw.solvers``).
* ``STATUS_SINGULAR`` 19: a matrix singular to working accuracy under the
  operation's test. In ``ti.nw.tensors.inverse3_det``, the determinant is zero
  or negative with ``require_positive=True``. In ``ti.nw.elements``, an element map whose Jacobian has
  ``|det J| <= rtol * prod_k ||J[:, k]||`` (a zero determinant is always
  singular). In ``ti.nw.solvers``, a Jacobian or local block whose LU
  factorization met a zero or below-threshold pivot: ``local_newton``,
  ``local_newton_tangent`` (its status or its tangent status),
  ``condense_tangent`` and ``condense_tangent_apply`` return 19 where the
  factor's own status member holds ``STATUS_ZERO_PIVOT`` (1);
  ``local_newton`` with ``linear_solve="direct"`` returns it where
  ``|det R| <= 16 eps``, ``R`` the Jacobian with each row divided by its
  largest magnitude, and for a regular Jacobian of 2 or 3 unknowns with a
  row outside the range of magnitudes that mode solves.
  ``linear_solve="row_scaled"`` and ``local_newton_tangent`` return it also for
  a regular Jacobian with a row whose largest entry has no normal reciprocal, or
  with a scaled pivot below the smallest normal number.
  ``local_trust_minimize`` returns it for a Hessian that is not positive
  definite and has no curvature below its negative threshold. In a sparse direct
  solve, Eigen reported factorisation failure or a row or column was empty.
* ``STATUS_INVERTED`` 20: an inverted element, a negative Jacobian
  determinant of a map that is not singular (``ti.nw.elements``).
* ``STATUS_BAD_SPACING`` 21: a finite grid spacing at or below zero
  (``ti.nw.grid``; an infinite or NaN spacing is ``STATUS_NONFINITE``).

* ``STATUS_INVALID_SPARSE_PLAN`` 22: invalid sparse access or missing slot.

* ``STATUS_INACCURATE`` 23: the direct solve exceeded its backward-error tolerance.

:func:`status_name` turns a code into its name on the host.
"""

STATUS_UNINITIALIZED = -1
STATUS_OK = 0
STATUS_NONFINITE = 2

# Codes unique across modules.
STATUS_ITERATION_LIMIT = 16
STATUS_LINE_SEARCH_FAILED = 17
STATUS_OUTSIDE_BOUNDS = 18
STATUS_SINGULAR = 19
STATUS_INVERTED = 20
STATUS_BAD_SPACING = 21
STATUS_INVALID_SPARSE_PLAN = 22
STATUS_INACCURATE = 23

# Codes with one meaning in every module.
COMMON_CODES = (STATUS_UNINITIALIZED, STATUS_OK, STATUS_NONFINITE)

# Codes from 16 on, each unique across modules, in ascending order.
UNIQUE_CODES = (
    STATUS_ITERATION_LIMIT,
    STATUS_LINE_SEARCH_FAILED,
    STATUS_OUTSIDE_BOUNDS,
    STATUS_SINGULAR,
    STATUS_INVERTED,
    STATUS_BAD_SPACING,
    STATUS_INVALID_SPARSE_PLAN,
    STATUS_INACCURATE,
)

# Smallest value of a code unique across modules.
FIRST_UNIQUE_CODE = 16

# Released module-local codes: module name -> {code: name}.
LEGACY_CODES = {
    "solvers": {1: "STATUS_ZERO_PIVOT", 3: "STATUS_NOT_SPD"},
    "spectral": {1: "STATUS_NOT_CONVERGED", 3: "STATUS_OUTSIDE_DOMAIN"},
}

_NAMES = {
    STATUS_UNINITIALIZED: "STATUS_UNINITIALIZED",
    STATUS_OK: "STATUS_OK",
    STATUS_NONFINITE: "STATUS_NONFINITE",
    STATUS_ITERATION_LIMIT: "STATUS_ITERATION_LIMIT",
    STATUS_LINE_SEARCH_FAILED: "STATUS_LINE_SEARCH_FAILED",
    STATUS_OUTSIDE_BOUNDS: "STATUS_OUTSIDE_BOUNDS",
    STATUS_SINGULAR: "STATUS_SINGULAR",
    STATUS_INVERTED: "STATUS_INVERTED",
    STATUS_INACCURATE: "STATUS_INACCURATE",
    STATUS_INVALID_SPARSE_PLAN: "STATUS_INVALID_SPARSE_PLAN",
    STATUS_BAD_SPACING: "STATUS_BAD_SPACING",
}


def _module_name(module):
    """``"solvers"`` for ``"solvers"``, ``"taichi.nw.solvers"`` or the module object."""
    if module is None:
        return None
    name = module if isinstance(module, str) else getattr(module, "__name__", None)
    if not isinstance(name, str):
        return None
    return name.rsplit(".", 1)[-1]


def status_name(code, module=None):
    """Name of the status ``code`` (host side), e.g. ``"STATUS_OK"``.

    ``module`` (``"solvers"``, ``"spectral"``, a full module name or the module
    itself) selects the meaning of the module-local codes 1 and 3; without it
    their name lists both meanings. A code without a name, an unknown module
    or a value that is not an integer gives ``"unknown status <code>"``; the
    function never raises.
    """
    try:
        value = int(code)
        if value != code:
            return f"unknown status {code!r}"
    except Exception:  # pylint: disable=broad-except
        return f"unknown status {code!r}"
    name = _NAMES.get(value)
    if name is not None:
        return name
    owner = _module_name(module)
    if owner is not None:
        name = LEGACY_CODES.get(owner, {}).get(value)
        if name is not None:
            return name
        return f"unknown status {value}"
    meanings = [f"{names[value]} in {mod}" for mod, names in LEGACY_CODES.items() if value in names]
    if meanings:
        return f"{value} ({' or '.join(meanings)})"
    return f"unknown status {value}"


__all__ = [
    "COMMON_CODES",
    "FIRST_UNIQUE_CODE",
    "LEGACY_CODES",
    "STATUS_INACCURATE",
    "STATUS_INVALID_SPARSE_PLAN",
    "STATUS_BAD_SPACING",
    "STATUS_INVERTED",
    "STATUS_ITERATION_LIMIT",
    "STATUS_LINE_SEARCH_FAILED",
    "STATUS_NONFINITE",
    "STATUS_OK",
    "STATUS_OUTSIDE_BOUNDS",
    "STATUS_SINGULAR",
    "STATUS_UNINITIALIZED",
    "UNIQUE_CODES",
    "status_name",
]
