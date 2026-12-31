# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""NW Engine additions to Taichi.

* :mod:`taichi.nw.tensors`: fourth-order tensor types and local tensor
  operations called inside kernels; heavy operations run as native code.
* :mod:`taichi.nw.solvers`: small local linear solvers (LU, triangular,
  Cholesky, symmetric eigenvalues and least squares, Givens rotations);
  local factor values, their field storage and status codes.
* :mod:`taichi.nw.spectral`: symmetric 3x3 eigen-decomposition inside
  kernels (closed form or Jacobi), its local result value ``SymEig3``,
  principal values, spectral matrix functions (log, exp, square root,
  inverse square root, positive part), their derivatives and the
  tension-compression energy split; an eight-sweep eigenvalue-only solver
  and its gap rule, the skew exponential, the symmetric exponential of a
  matrix, polar decomposition with its rotation derivative, SVD and the
  dominant-eigenspace projector.
* :mod:`taichi.nw.sparse`: fixed-pattern sparse fills and direct solves.
* :mod:`taichi.nw.linalg`: whole-field operations on existing fields.
* :mod:`taichi.nw.kinematics`: kinematics and stress measures inside kernels.
* :mod:`taichi.nw.elements`: element operations inside kernels, with the
  element passed as data (counts, shape values and gradients, weights,
  connectivity).
* :mod:`taichi.nw.grid`: stencils and spectral-space operators on regular
  grids.
* :mod:`taichi.nw.external`: operations with bitcode bodies that a folder
  brings, called inside kernels (experimental).

Upstream ``ti.math`` and ``ti.linalg`` are unchanged. Code that may run on
upstream Taichi detects this module and its operations through
``CAPABILITIES_VERSION`` and :func:`capabilities` (or :func:`supports`), never
through version numbers::

    nw = getattr(ti, "nw", None)
    if nw is not None and nw.CAPABILITIES_VERSION >= 1 and nw.supports(
        "tensors.tensor4_transform", dtype=ti.f64, arch=ti.cpu, representation="full"
    ):
        ...

The ``reduction_mode`` query of :func:`supports` exists from version 2 on, so
check ``CAPABILITIES_VERSION >= 2`` before passing it. A lower version answers
False for an operation it does not have, such as
``"tensors.tensor4_transform_add"`` (version 3) or ``"linalg.multi_dot_into"``
(version 4) or ``"linalg.csr_matvec"`` (version 5) or
``"solvers.lu_factor"`` (version 6). The ``mask=`` keyword of the linalg
operations exists from version 4 on.

From version 21 on, every operation of :func:`capabilities` has a ``tier``.
``"stable"``: its signature, keywords, status codes and entry change only
compatibly, with a higher ``CAPABILITIES_VERSION``. ``"provisional"``: the
operation may change its signature or behaviour, or be removed, in any later
version; it becomes ``"stable"`` under the same name. :func:`supports` answers
for both tiers; a caller that needs a stable operation reads its tier::

    caps = nw.capabilities()
    entry = caps["operations"].get("elements.some_operation")
    stable = caps["version"] >= 21 and entry is not None and entry["tier"] == "stable"
"""

import copy as _copy
from dataclasses import dataclass as _dataclass
from math import prod as _prod
from typing import Optional as _Optional

from taichi._lib import core as _ti_core
from taichi.lang import impl as _impl
from taichi.lang._ndarray import Ndarray as _Ndarray
from taichi.lang.exception import TaichiRuntimeError as _TaichiRuntimeError
from taichi.lang.field import ScalarField as _ScalarField
from taichi.lang.matrix import MatrixField as _MatrixField
from taichi.lang.util import python_scope as _python_scope
from taichi.types.primitive_types import all_types as _primitive_types
from taichi.nw import (
    _compensated,
    _native,
    elements,
    external,
    grid,
    kinematics,
    linalg,
    solvers,
    sparse,
    spectral,
    tensors,
)

# Version of the capability description returned by capabilities(). It grows
# when an operation, dtype, backend, representation or reduction mode is
# added, supports() gains a query keyword, or a default changes in a way
# callers can observe; a description of a lower version stays valid. Version 2 added the compensated summation steps
# (_compensated.*), the reduction modes of linalg.dot_into with the backends
# of each mode, and the supports(..., reduction_mode=) keyword, which a
# version 1 engine rejects with TypeError. Version 3 added the operation
# tensors.tensor4_transform_add. Version 4 added the linalg operations copy,
# fill, scale, axpby, norm_sq_into, norm_into, max_abs_into,
# check_finite_into, multi_dot_into, update_x_r_and_norm_sq_into and
# mul_and_dot_into, and the mask= keyword of every linalg operation.
# Version 5 added linalg.csr_matvec and linalg.bsr3_matvec, the products of
# linalg.CSRMatrix and linalg.BSR3Matrix through linalg.matvec.
# Version 6 added the local solvers solvers.lu_factor, lu_solve,
# triangular_solve, cholesky_factor, cholesky_solve, sym_eigvals, sym_lstsq
# and givens_rotation, the kind "local", and the field drivers
# linalg.triangular_solve_field, sym_eigvals_field and sym_lstsq_field.
# Version 7 extends LU to orders 1 through 9, unscaled factors and matrix RHS.
# Version 8 adds the CUDA kernel stream query.
# Version 9 adds the scaled keyword to lu_solve.
# Version 10 adds the local tensor helpers:
# tensors.tensor4_apply, tensor4_apply_left, tensor4_compose, tensor4_mode,
# tensor4_mode2, dyad, dyad_mandel, vol_projector_mandel,
# dev_projector_mandel, acoustic, the 6x6 conversions between voigt,
# voigt_gamma and mandel, the 6-vector conversions between tensorial,
# engineering and mandel, and flat81_to_t4 and t4_to_flat81.
# Version 11 adds the native= keyword of tensors.tensor4_mode2, described by
# its keys "native" (the keyword's values) and "native_archs" (the backends of
# native=True); its kind stays "local".
# Version 12 adds the local symmetric 3x3 eigen-decomposition:
# spectral.sym_eig3 and spectral.sym_eigvals3, whose key "methods" lists the
# values of their method= keyword and "default_method" the default, and
# spectral.eig3_reconstruct.
# Version 13 adds the spectral functions of a SymEig3: spectral.eig3_apply,
# spd_log, sym_exp, sym_sqrt, sym_invsqrt and spectral_energies, and
# spectral.principal_values, whose keys "methods" and "default_method" are
# those of sym_eig3.
# Version 14 adds spectral.positive_part and the derivatives of spectral
# functions of a SymEig3: spectral.eig3_divided_differences,
# eig3_derivative_apply, eig3_derivative_full, dlog_apply, dlog_full,
# dexp_apply, dexp_full, dsqrt_apply, dsqrt_full, positive_part_tangent_apply
# and positive_part_tangent_full. They compute derivatives as values; their
# key "derivative" (automatic differentiation through them) stays False.
# Version 15 adds spectral.sym_eigvals3_scaled_jacobi,
# eig3_min_normalized_gap, skew_exp, polar3, polar3_rotation_jvp, svd3 and
# dominant_projector, and spectral.sym_expm, whose keys "methods" and
# "default_method" are those of sym_eig3.
# Version 16 adds method="qdwh" to spectral.polar3 and spectral.svd3: their
# entries gain "methods" ("newton", "qdwh") and "default_method" ("newton").
# Version 17 adds method="hybrid" to spectral.sym_eig3, sym_eigvals3,
# principal_values and sym_expm: their "methods" become ("closed_form",
# "jacobi", "hybrid"); "default_method" stays "jacobi".
# Version 18 adds method="closed_form_tight" to spectral.sym_eig3,
# sym_eigvals3, principal_values and sym_expm and makes it their default:
# "methods" become ("closed_form", "jacobi", "hybrid", "closed_form_tight"),
# "default_method" "closed_form_tight".
# Version 19 adds the invariants tensors.principal_invariants,
# deviatoric_invariants and lode_angle, the mixed 6x9 and 9x6 layouts of
# tensors.tensor4_apply with their constant maps mandel_to_full_map and
# full_to_mandel_map, and the conversions t4_to_mandel_full,
# mandel_full_to_t4, t4_to_full_mandel, full_mandel_to_t4,
# mandel_to_mandel_full, mandel_full_to_mandel, mandel_to_full_mandel and
# full_mandel_to_mandel.
# Version 20 inlines solvers.lu_factor and lu_solve (every order, scaled and
# unscaled) into the calling kernel by default on every backend, where they
# were calls before; their entries are unchanged. Kernels cached by an earlier
# engine are not reused, and results can differ from version 19 in the last
# bits. _native.set_inline_policy("outline") keeps them calls.
# Version 21 adds the key "tier" to every operation, "stable" for each
# operation of version 20, and the modules kinematics, elements and grid,
# which have no operations in this version.
# Version 22 adds the entries of the fourth-order constants and Mandel
# conversions of ti.nw.tensors: tensors.identity_t4, sym_projector_t4,
# t4_minor_projection_to_mandel, mandel_to_t4, sym_part_to_mandel,
# mandel_to_matrix and matrix_to_mandel (kind "local", tier "stable"); the
# functions themselves are unchanged.
# Version 23 adds the provisional operations
# tensors.two_point_tangent_apply and two_point_tangent_apply_isotropic
# (kind "local", tier "provisional").
# Version 24 adds the provisional element operations
# elements.isoparametric_map, element_gather, element_gather_grad,
# element_force_accumulate and element_force_scatter (kind "local").
# Version 25 adds the local algorithms solvers.local_newton, condense_tangent
# and condense_tangent_apply (kind "local", tier "provisional").
# Version 26 adds grid.diffusion_row (kind "local", tier "provisional").
# Version 27 adds the linear_solve= keyword of solvers.local_newton, described
# by its keys "linear_solves" (the keyword's values) and
# "default_linear_solve"; the default is the behaviour of version 26.
# Version 28 adds sparse.spgemm_values_into.
# Version 29 adds BSR packing, tangent assembly and chain on sparse fills.
# Version 30 adds sparse.symmetric_average_into.
# Version 31 adds the three element pull-back operations.
# Version 32 adds sparse.direct_solver.
# Version 33 adds local tensor operations.
# Version 34 adds weighted simplex projection and minimum curvature directions.
# Version 35 adds face actions, F-bar averaging and corner dilatational length.
# Version 36 adds the provisional linalg field updates.
# Version 37 adds local kinematics.
# Versions 38 and 39 expose device_buffer and cuda_device.
# Version 40 adds lane reductions, 41 the default stream check and 42 rank folds.
# Version 43 adds the provisional local tensors.inverse3_det.
# Version 44 adds node-pair stiffness blocks.
# Version 45 adds the on_failure keyword to tensors.inverse3_det.
# Version 46 adds full first Piola tangent blocks.
# Version 47 adds reusable small-strain and total Lagrangian material columns.
# Version 48 adds the stiffness-quadrature element CFL length.
# Version 49 adds dense field operands to sparse.direct_solver.
# Version 50 adds distributed CUDA direct solves.
# Version 51 adds scalar mass and diffusion element blocks.
# Version 52 adds the stored element matrix product.
# Version 53 adds local trust-region minimization.
# Version 54 adds status counts with residual maxima.
# Version 55 adds the Fourier symbol of a discrete gradient.
# Version 56 adds the gradient of one Fourier bin.
# Version 57 adds the adjoint of that gradient.
# Version 58 adds the projector on gradients at one Fourier bin.
# Version 59 adds the projector on symmetric gradients at one Fourier bin.
# Version 60 adds the Green operator of an isotropic medium at one Fourier bin.
# Version 61 adds the diffusion operator on compactly numbered active cells.
# Version 62 adds the natural map of a box-constrained problem.
# Version 63 adds the native= keyword of tensors.inverse3_det and of
# kinematics.pk1_to_pk2_pullback.
# Version 64 adds the value "auto" of both keywords, which takes the form the
# route table names for the backend, and makes the native form of the
# pull-back one body for the whole operation.
# Version 65 adds the native= keyword of five stiffness forms of elements,
# named by the key "native_operations" of the entries of their families.
# Version 66 adds the native= keyword, with the values False, True and
# "auto", of tensors.tensor4_apply, tensor4_compose, tensor4_mode, acoustic,
# voigt_to_mandel and mandel_to_voigt.
# Version 67 adds the native= keyword of version 65 to the other six stiffness
# forms of elements.
# Version 68 adds it to element_gather_grad, element_pullback_grad,
# element_force_accumulate and element_pullback_force; "native_nodes" lists
# the node counts that have native bodies.
# Version 69 adds it to isoparametric_map and element_pullback_map, whose
# native bodies take rtol as an operand.
# Version 70 adds the same keyword to spectral.sym_eigvals3_scaled_jacobi,
# spd_log, dlog_full, sym_invsqrt and positive_part.
# Version 71 adds the same keyword to grid.diffusion_row, gradient_mode,
# gradient_adjoint_mode, project_gradient_mode, project_sym_gradient_mode and
# isotropic_green_mode.
# Version 72 adds the same keyword to six kinematics operations and to six
# local operations of tensors (the names of _KINEMATICS_NATIVE and
# _PROVISIONAL_TENSORS_NATIVE).
# Version 73 adds it to elements.surface_frame, face_local_jump,
# face_tangent_action, scalar_mass_block and scalar_diffusion_block;
# "native_nodes" lists the node counts that have native bodies.
# Version 74 adds it to element_cfl_length and fbar_dilatation, whose native
# bodies do one point (one statement for the length, three for the dilatation).
# Version 75 adds it to spectral.dsqrt_full, dsqrt_apply, dlog_apply,
# positive_part_tangent_full, positive_part_tangent_apply,
# eig3_derivative_full, eig3_derivative_apply and polar3_rotation_jvp, and to
# tensors.tensor4_apply_left; and to spectral.sym_eig3, sym_eigvals3 and
# principal_values, for every method; and to spectral.polar3 and svd3, whose
# key "native_methods" lists the methods that have a native body ("newton");
# and to spectral.sym_exp, dexp_full, dexp_apply and skew_exp, and to
# spectral.sym_expm for every method.
# Version 76 adds it to kinematics.hw_increment_velocity; "native_nodes" lists
# the node counts that have native bodies.
# Version 77 adds the rows elements.scalar_mass_row and scalar_diffusion_row.
# Version 78 adds kinematics.hw_pk1_tangent, the whole tangent of
# hw_pk1_jvp in either storage of the PK1 stiffness forms.
# Version 79 adds the value "row_scaled" of local_newton's linear_solve= keyword
# and solvers.local_newton_tangent (kind "local", tier "provisional").
# Version 80 adds kinematics.pk2_to_pk1_tangent, dP/dF from the PK2 stress and
# dS/dE in either storage of the PK1 stiffness forms.
# Version 81 changes min_curvature_dir to use eigenvalue bounds and Laguerre steps.
# Version 82 adds the one-sided Jacobi method to svd3.
# Version 83 makes "jacobi" the default method of svd3.
# Version 84 adds Jacobi polar decomposition.
# Version 85 makes Jacobi the default method of spectral.polar3.
# Version 86 adds the host_threads= keyword of sparse.DirectSolver, described
# by the keys "host_threads_archs" and "host_threads_requires" of
# sparse.direct_solver; sparse.direct_solver_distributed has neither.
# Version 87 adds the namespace external with external.load_pack; its key
# "schemas" lists the schemas of the manifest that it reads, and "dtypes" the
# types of the inputs and outputs of a pack.
CAPABILITIES_VERSION = 87

_FLOAT_DTYPES = ("f32", "f64")
# Layouts a linalg operation accepts. Which of them reach the kernels as
# field views (and so share compiled kernels) is a matter of speed, not of
# support, and is not described here: SoA and blocked fields are supported
# through the per-field kernels.
_FIELD_LAYOUTS = ("scalar", "aos", "soa")


def _field_operation(reductions=False, layouts=_FIELD_LAYOUTS, archs=None):
    entry = {"kind": "field", "dtypes": _FLOAT_DTYPES, "archs": archs, "layouts": layouts}
    if reductions:
        entry["reduction_modes"] = linalg._REDUCTION_MODES
        # The compensated modes run native steps, so they have backends of
        # their own; None is every backend in "archs".
        entry["reduction_mode_archs"] = linalg._REDUCTION_MODE_ARCHS
    entry["derivative"] = False
    return entry


def _native_operation():
    return {"kind": "native", "dtypes": _FLOAT_DTYPES, "archs": _native.NATIVE_ARCHS, "derivative": False}


def _local_operation():
    return {"kind": "local", "dtypes": _FLOAT_DTYPES, "archs": None, "derivative": False}


# The helpers with a native= keyword: False (the default) is the inline form,
# True a native body with the same arithmetic on the backends of
# "native_archs", "auto" the form the route table names for the backend.
_TENSOR_NATIVE_HELPERS = (
    "tensor4_apply",
    "tensor4_compose",
    "tensor4_mode",
    "acoustic",
    "voigt_to_mandel",
    "mandel_to_voigt",
    "tensor4_apply_left",
)
# The spectral operations with the same keyword.
_SPECTRAL_NATIVE = (
    "sym_eigvals3_scaled_jacobi",
    "spd_log",
    "dlog_full",
    "sym_invsqrt",
    "positive_part",
    "dsqrt_full",
    "dsqrt_apply",
    "dlog_apply",
    "positive_part_tangent_full",
    "positive_part_tangent_apply",
    "eig3_derivative_full",
    "eig3_derivative_apply",
    "polar3_rotation_jvp",
    "sym_exp",
    "dexp_full",
    "dexp_apply",
    "skew_exp",
)
# The keys of an operation with the native= keyword.
_NATIVE_KEYWORD = {"native": (False, True, "auto"), "native_archs": _native.NATIVE_ARCHS}
# Inline tensor helpers written in Taichi (ti.nw.tensors), one entry each.
_TENSOR_HELPERS = (
    "tensor4_apply",
    "tensor4_apply_left",
    "tensor4_compose",
    "dyad",
    "dyad_mandel",
    "vol_projector_mandel",
    "dev_projector_mandel",
    "acoustic",
    "tensor4_mode",
    "voigt_to_mandel",
    "mandel_to_voigt",
    "voigt_gamma_to_mandel",
    "mandel_to_voigt_gamma",
    "tensorial_to_mandel",
    "mandel_to_tensorial",
    "engineering_to_mandel",
    "mandel_to_engineering",
    "flat81_to_t4",
    "t4_to_flat81",
    "principal_invariants",
    "deviatoric_invariants",
    "lode_angle",
    "mandel_to_full_map",
    "full_to_mandel_map",
    "t4_to_mandel_full",
    "mandel_full_to_t4",
    "t4_to_full_mandel",
    "full_mandel_to_t4",
    "mandel_to_mandel_full",
    "mandel_full_to_mandel",
    "mandel_to_full_mandel",
    "full_mandel_to_mandel",
)

# Fourth-order constants and Mandel conversions of ti.nw.tensors, written in
# Taichi (inline or ti.func), one entry each. They take their dtype from the
# operand or the dtype argument without rejecting a non-float one; f32 and f64
# are the dtypes they are written for.
_TENSOR_CONVERSIONS = (
    "identity_t4",
    "sym_projector_t4",
    "t4_minor_projection_to_mandel",
    "mandel_to_t4",
    "sym_part_to_mandel",
    "mandel_to_matrix",
    "matrix_to_mandel",
)


# "native": local operation with a native body (backends in "archs").
# "local": local operation written in Taichi (any backend).
# "field": whole-field operation compiled as Taichi kernels (backends in
# "archs", None for any).
# "runtime": Python-scope runtime query or kernel launcher.
#
# The description is assembled below from blocks without the "tier" key:
# _STABLE_OPERATIONS holds the operations of tier "stable", and each
# _PROVISIONAL_<NAMESPACE> block those of tier "provisional" whose keys start
# with "<namespace>.". An operation becomes stable by moving its entry,
# unchanged, from its provisional block into _STABLE_OPERATIONS. A key may
# appear in one block only.
_STABLE_OPERATIONS = {
    "runtime.cuda_stream": {
        "kind": "runtime",
        "dtypes": (),
        "archs": ("cuda",),
        "stream": "legacy_default",
        "deferred_launches": False,
        "derivative": False,
    },
    "tensors.tensor4_transform": {
        "kind": "native",
        "dtypes": _FLOAT_DTYPES,
        "archs": _native.NATIVE_ARCHS,
        "representations": ("full", "mandel"),
        "derivative": False,
    },
    "tensors.tensor4_transform_add": {
        "kind": "native",
        "dtypes": _FLOAT_DTYPES,
        "archs": _native.NATIVE_ARCHS,
        "representations": ("mandel",),
        "derivative": False,
    },
    # Inline by default on every backend, like the other helpers. "native"
    # lists the values of its native= keyword; "native_archs" the backends
    # where native=True runs.
    "tensors.tensor4_mode2": {**_local_operation(), "native": (False, True), "native_archs": _native.NATIVE_ARCHS},
    **{"tensors." + name: _local_operation() for name in _TENSOR_HELPERS},
    **{
        "tensors." + name: {**_local_operation(), "native": (False, True, "auto"), "native_archs": _native.NATIVE_ARCHS}
        for name in _TENSOR_NATIVE_HELPERS
    },
    **{"tensors." + name: _local_operation() for name in _TENSOR_CONVERSIONS},
    # Inline symmetric 3x3 eigen-decomposition; "methods" lists the values of
    # the method= keyword and "default_method" the one used without it.
    # Each method has a native body of its own.
    "spectral.sym_eig3": {
        **_local_operation(),
        "methods": spectral._METHODS,
        "default_method": spectral._DEFAULT_METHOD,
        **_NATIVE_KEYWORD,
    },
    "spectral.sym_eigvals3": {
        **_local_operation(),
        "methods": spectral._METHODS,
        "default_method": spectral._DEFAULT_METHOD,
        **_NATIVE_KEYWORD,
    },
    "spectral.principal_values": {
        **_local_operation(),
        "methods": spectral._METHODS,
        "default_method": spectral._DEFAULT_METHOD,
        **_NATIVE_KEYWORD,
    },
    "spectral.eig3_reconstruct": _local_operation(),
    # Spectral functions and energies of a SymEig3, inline.
    **{
        "spectral." + name: _local_operation()
        for name in ("eig3_apply", "spd_log", "sym_exp", "sym_sqrt", "sym_invsqrt", "spectral_energies")
    },
    # Positive part and derivatives of spectral functions of a SymEig3, inline.
    **{"spectral." + name: _local_operation() for name in spectral._DERIVATIVE_OPERATIONS},
    # Eigenvalue-only solver, gap rule, rotations and decompositions, inline.
    **{"spectral." + name: _local_operation() for name in spectral._DECOMPOSITION_OPERATIONS},
    # Polar decomposition and SVD; "methods" lists the choices of
    # their method= keyword and "default_method" the one used without it;
    # "native_methods" lists the methods that native=True accepts.
    **{
        "spectral." + name: {
            **_local_operation(),
            "methods": spectral._SVD_METHODS if name == "svd3" else spectral._POLAR_METHODS,
            "default_method": spectral._DEFAULT_SVD_METHOD if name == "svd3" else spectral._DEFAULT_POLAR_METHOD,
            **_NATIVE_KEYWORD,
            "native_methods": ("newton", "jacobi"),
        }
        for name in spectral._POLAR_METHOD_OPERATIONS
    },
    # The spectral operations with a native= keyword: False (the default) is the
    # inline form, True a native body with the same arithmetic on the backends
    # of "native_archs", "auto" the form the route table names for the backend.
    **{
        "spectral." + name: {**_local_operation(), "native": (False, True, "auto"), "native_archs": _native.NATIVE_ARCHS}
        for name in _SPECTRAL_NATIVE
    },
    "spectral.sym_expm": {
        **_local_operation(),
        "methods": spectral._METHODS,
        "default_method": spectral._DEFAULT_METHOD,
        **_NATIVE_KEYWORD,
    },
    # Internal entry points (module taichi.nw._compensated), exact under
    # fast math.
    "_compensated.kahan_step": {
        "kind": "native",
        "dtypes": _FLOAT_DTYPES,
        "archs": _native.NATIVE_ARCHS,
        "derivative": False,
    },
    "_compensated.neumaier_step": {
        "kind": "native",
        "dtypes": _FLOAT_DTYPES,
        "archs": _native.NATIVE_ARCHS,
        "derivative": False,
    },
    "linalg.copy": _field_operation(),
    "linalg.fill": _field_operation(),
    "linalg.scale": _field_operation(),
    "linalg.axpy": _field_operation(),
    "linalg.axpby": _field_operation(),
    "linalg.dot_into": _field_operation(reductions=True),
    "linalg.norm_sq_into": _field_operation(reductions=True),
    "linalg.norm_into": _field_operation(reductions=True),
    "linalg.max_abs_into": _field_operation(),
    "linalg.check_finite_into": _field_operation(),
    "linalg.multi_dot_into": _field_operation(reductions=True),
    "linalg.update_x_r_and_norm_sq_into": _field_operation(reductions=True),
    "linalg.mul_and_dot_into": _field_operation(reductions=True),
    # Layouts of the vectors and values: a CSR product takes scalar fields
    # only; a BSR3 product also takes Vector.field(3) vectors and
    # Matrix.field(3, 3) values in AoS or SoA layout.
    "linalg.csr_matvec": _field_operation(layouts=("scalar",)),
    "linalg.bsr3_matvec": _field_operation(),
    # Local solvers. Orders: LU 1 to 9; triangular 1 to 16; Cholesky 1 to 32;
    # symmetric eigenvalues and least squares 1 to 9.
    "solvers.lu_factor": _native_operation(),
    "solvers.lu_solve": {**_native_operation(), "scaled": (True, False)},
    "solvers.triangular_solve": _native_operation(),
    "solvers.cholesky_factor": _native_operation(),
    "solvers.cholesky_solve": _native_operation(),
    "solvers.sym_eigvals": _native_operation(),
    "solvers.sym_lstsq": _native_operation(),
    "solvers.givens_rotation": {"kind": "local", "dtypes": _FLOAT_DTYPES, "archs": None, "derivative": False},
    # Field drivers of the local solvers: dense scalar fields, one solve per
    # launch. The symmetric drivers call the native bodies.
    "linalg.triangular_solve_field": _field_operation(layouts=("scalar",)),
    "linalg.sym_eigvals_field": _field_operation(layouts=("scalar",), archs=_native.NATIVE_ARCHS),
    "linalg.sym_lstsq_field": _field_operation(layouts=("scalar",), archs=_native.NATIVE_ARCHS),
}


# Provisional operations of ti.nw.tensors ("tensors.<name>").
_PROVISIONAL_TENSORS = {
    "tensors.axial": _local_operation(),
    "tensors.cofactor": _local_operation(),
    "tensors.congruence": _local_operation(),
    "tensors.hat": _local_operation(),
    # native=True selects a native body on the backends of "native_archs";
    # "auto" takes it where the route table names it for the backend.
    "tensors.inverse3_det": {
        **_local_operation(),
        "on_failure": ("zero", "nan"),
        "native": (False, True, "auto"),
        "native_archs": _native.NATIVE_ARCHS,
    },
    "tensors.jump_basis": _local_operation(),
    "tensors.low_rank_update_apply": _local_operation(),
    "tensors.sym_outer": _local_operation(),
    "tensors.voigt_average_bulk_modulus": _local_operation(),
    # Two-point tangent action dP = grad_v S + F (C : sym(F^T grad_v)): C as
    # a 6x6 Mandel or 9x9 T4 matrix, or the isotropic (lam, mu) entry.
    "tensors.two_point_tangent_apply": _local_operation(),
    "tensors.two_point_tangent_apply_isotropic": _local_operation(),
}
# Those with a native= keyword: False (the default) is the inline form, True
# a native body on the backends of "native_archs" and an error elsewhere,
# "auto" the form the route table names. The bodies of low_rank_update_apply
# are for 1 to 6 columns.
_PROVISIONAL_TENSORS_NATIVE = (
    "cofactor",
    "congruence",
    "low_rank_update_apply",
    "sym_outer",
    "two_point_tangent_apply",
    "two_point_tangent_apply_isotropic",
)
for _name in _PROVISIONAL_TENSORS_NATIVE:
    _PROVISIONAL_TENSORS["tensors." + _name].update(native=(False, True, "auto"), native_archs=_native.NATIVE_ARCHS)


# Provisional operations of ti.nw.kinematics ("kinematics.<name>").
_PROVISIONAL_KINEMATICS = {
    "kinematics." + name: (
        {**_local_operation(), "archs": _native.NATIVE_ARCHS}
        if name == "spatial_pullback_jvp" else _local_operation()
    )
    for name in kinematics.__all__
    if not name.startswith("STATUS_")
}
# native=True asks for the native body on the backends of "native_archs";
# elsewhere and in differentiated kernels the inline form runs. "auto" takes
# the native body where the route table names it for the backend.
_PROVISIONAL_KINEMATICS["kinematics.pk1_to_pk2_pullback"] = {
    **_local_operation(),
    "native": (False, True, "auto"),
    "native_archs": _native.NATIVE_ARCHS,
}
# native=True raises an error where the native body cannot be used.
_KINEMATICS_NATIVE = (
    "admissible_rank1_jump",
    "green_strain",
    "hw_increment",
    "hw_increment_velocity",
    "hw_pk1_jvp",
    "hw_pk1_tangent",
    "pk2_to_pk1_tangent",
    "spatial_pullback_jvp",
    "spatial_to_pk2",
)
for _name in _KINEMATICS_NATIVE:
    _PROVISIONAL_KINEMATICS["kinematics." + _name].update(
        native=(False, True, "auto"), native_archs=_native.NATIVE_ARCHS
    )
_PROVISIONAL_KINEMATICS["kinematics.hw_increment_velocity"]["native_nodes"] = elements._NATIVE_NODES
_PROVISIONAL_KINEMATICS["kinematics.hw_pk1_tangent"]["storages"] = elements._PK1_STORAGE
_PROVISIONAL_KINEMATICS["kinematics.pk2_to_pk1_tangent"]["storages"] = elements._PK1_STORAGE
del _name


# Provisional operations of ti.nw.elements ("elements.<name>"): inline
# Taichi helpers, one entry each. The isoparametric map; the gather of nodal
# values and their gradient; the accumulation of nodal forces over the points
# of an element and their scatter to a nodal field.
_PROVISIONAL_ELEMENTS = {
    "elements." + name: _local_operation()
    for name in (
        "isoparametric_map",
        "element_gather",
        "element_gather_grad",
        "element_matrix_apply",
        "element_pullback_force",
        "element_pullback_grad",
        "element_pullback_map",
        "face_local_jump",
        "face_tangent_action",
        "corner_dilatational_length",
        "element_cfl_length",
        "face_mass_apply",
        "fbar_dilatation",
        "geometric_stiffness_block",
        "pk1_stiffness_block",
        "scalar_diffusion_block",
        "scalar_diffusion_row",
        "scalar_mass_block",
        "scalar_mass_row",
        "stiffness_block",
        "stiffness_block_accumulate",
        "stiffness_column",
        "surface_frame",
        "element_force_accumulate",
        "element_force_scatter",
    )
}
# An entry of a stiffness family can stand for several functions. The keyword
# native= (values under "native") exists for those of "native_operations":
# True takes the native body and raises on a backend outside "native_archs"
# and in a differentiated kernel, "auto" follows the route table.
for _family, _operations in (
    ("stiffness_block", ("stiffness_block",)),
    ("stiffness_block_accumulate", ("stiffness_block_accumulate",)),
    ("geometric_stiffness_block", ("geometric_stiffness_block",)),
    ("stiffness_column", ("stiffness_column", "stiffness_block_from_column",
                          "stiffness_block_accumulate_from_column")),
    ("pk1_stiffness_block", ("pk1_stiffness_block", "pk1_stiffness_block_accumulate", "pk1_stiffness_column",
                             "pk1_stiffness_block_from_column", "pk1_stiffness_block_accumulate_from_column")),
):
    _PROVISIONAL_ELEMENTS["elements." + _family].update(
        native=(False, True, "auto"), native_archs=_native.NATIVE_ARCHS, native_operations=_operations
    )
# These have native bodies for 3 components in 3 dimensions and the node
# counts of "native_nodes"; native=True raises for other sizes.
for _name in ("element_gather_grad", "element_pullback_grad", "element_force_accumulate", "element_pullback_force",
              "isoparametric_map", "element_pullback_map", "element_cfl_length", "fbar_dilatation"):
    _PROVISIONAL_ELEMENTS["elements." + _name].update(
        native=(False, True, "auto"), native_archs=_native.NATIVE_ARCHS, native_nodes=elements._NATIVE_NODES
    )
# Face operations and scalar blocks: native=True raises for a node count that
# "native_nodes" does not list, and for gradients of another dimension than
# "native_dim".
for _name, _nodes in {
    **{_name: (3, 4, 6, 8) for _name in ("surface_frame", "face_local_jump", "face_tangent_action")},
    **{_name: elements._SCALAR_NATIVE_NODES for _name in ("scalar_mass_block", "scalar_diffusion_block")},
}.items():
    _PROVISIONAL_ELEMENTS["elements." + _name].update(
        native=(False, True, "auto"), native_archs=_native.NATIVE_ARCHS, native_nodes=_nodes
    )
_PROVISIONAL_ELEMENTS["elements.scalar_diffusion_block"]["native_dim"] = 3


# Provisional operations of ti.nw.solvers ("solvers.<name>"). The local
# algorithms are inline Taichi code that calls lu_factor and lu_solve, so they
# run on the backends of the native LU bodies. "linear_solves" lists the values
# of local_newton's linear_solve= keyword ("direct" for 1 to 3 unknowns,
# "row_scaled" for 1 to 9; both without return_factor) and
# "default_linear_solve" the one used without it. local_newton_tangent always
# solves as "row_scaled" does.
_PROVISIONAL_SOLVERS = {
    "solvers.local_newton": {
        **_local_operation(),
        "archs": _native.NATIVE_ARCHS,
        "linear_solves": solvers._LINEAR_SOLVES,
        "default_linear_solve": solvers._DEFAULT_LINEAR_SOLVE,
    },
    "solvers.local_newton_tangent": {**_local_operation(), "archs": _native.NATIVE_ARCHS},
    "solvers.weighted_simplex_project": {**_local_operation(), "archs": _native.NATIVE_ARCHS},
    "solvers.min_curvature_dir": {**_local_operation(), "archs": _native.NATIVE_ARCHS},
    "solvers.local_trust_minimize": {**_local_operation(), "archs": _native.NATIVE_ARCHS},
    "solvers.condense_tangent": {**_local_operation(), "archs": _native.NATIVE_ARCHS},
    "solvers.condense_tangent_apply": {**_local_operation(), "archs": _native.NATIVE_ARCHS},
}


# The native= keyword of the grid operations: False (the default) is the inline
# form, True a native body with the same arithmetic, "auto" the route table's.
_GRID_NATIVE = {"native": (False, True, "auto"), "native_archs": _native.NATIVE_ARCHS}
# Provisional operations of ti.nw.grid ("grid.<name>").
_PROVISIONAL_GRID = {
    # Inline conservative variable-coefficient diffusion row on 3**d patches.
    "grid.diffusion_row": {**_local_operation(), **_GRID_NATIVE},
    # Fourier symbol of a discrete gradient at one bin.
    "grid.derivative_symbol": _local_operation(),
    # Gradient of a scalar or vector Fourier bin.
    "grid.gradient_mode": {**_local_operation(), **_GRID_NATIVE},
    # Adjoint of the gradient of a Fourier bin.
    "grid.gradient_adjoint_mode": {**_local_operation(), **_GRID_NATIVE},
    # Projector on gradients at one Fourier bin.
    "grid.project_gradient_mode": {**_local_operation(), **_GRID_NATIVE},
    # Projector on symmetric gradients at one Fourier bin.
    "grid.project_sym_gradient_mode": {**_local_operation(), **_GRID_NATIVE},
    # Green operator of an isotropic elastic medium at one Fourier bin.
    "grid.isotropic_green_mode": {**_local_operation(), **_GRID_NATIVE},
    # Diffusion on compactly numbered active cells, a field operation.
    "grid.compact_diffusion_into": _field_operation(layouts=("scalar",), archs=_native.NATIVE_ARCHS),
}


# Provisional operations of ti.nw.linalg ("linalg.<name>").
_PROVISIONAL_LINALG = {
    # Maximum, sum of squares and invalid count of a natural map.
    "linalg.box_natural_map_into": _field_operation(layouts=("scalar",), archs=_native.NATIVE_ARCHS),
    "linalg.add_abs": _field_operation(archs=_native.NATIVE_ARCHS),
    "linalg.clamp_upper": _field_operation(archs=_native.NATIVE_ARCHS),
    "linalg.elementwise_max": _field_operation(archs=_native.NATIVE_ARCHS),
    "linalg.lincomb": _field_operation(archs=_native.NATIVE_ARCHS),
    # Predicate counts of an i32 status field and maxima of float residual fields.
    "linalg.status_stats_into": _field_operation(layouts=("scalar",)),
    "linalg.fold_ranks_into": {
        "kind": "field",
        "dtypes": ("f32", "f64", "i32", "i64"),
        "archs": ("cpu", "cuda"),
        "derivative": False,
    },
    "linalg.reduce_lanes_into": {
        "kind": "field",
        "dtypes": ("f32", "f64", "i32", "i64"),
        "archs": ("cpu", "cuda"),
        "derivative": False,
    },
}

_PROVISIONAL_RUNTIME = {
    "runtime.device_buffer": {
        "kind": "runtime",
        "dtypes": (),
        "archs": ("cpu", "cuda"),
        "kinds": ("ndarray", "field"),
        "derivative": False,
    },
    "runtime.cuda_device": {
        "kind": "runtime",
        "dtypes": (),
        "archs": ("cuda",),
        "derivative": False,
    },
    "runtime.require_default_cuda_stream": {
        "kind": "runtime",
        "dtypes": (),
        "archs": ("cuda",),
        "derivative": False,
    },
}

_PROVISIONAL_SPARSE = {
    "sparse." + name: {
        "kind": "runtime",
        "dtypes": _FLOAT_DTYPES,
        "archs": _native.NATIVE_ARCHS,
        "derivative": False,
    }
    for name in ("spgemm_values_into", "csr_to_bsr_values_into", "assemble_csr_values_into", "symmetric_average_into")
}
_PROVISIONAL_SPARSE["sparse.direct_solver"] = {
    "kind": "runtime",
    "dtypes": ("f64",),
    "archs": ("x64", "arm64", "cuda"),
    "cuda_requires": ("cuDSS 1.0.x", "cuBLAS 13", "NVRTC 13"),
    "matrix_types": ("general", "symmetric"),
    "operands": ("scalar_ndarray", "scalar_field", "aos_vector_field", "aos_matrix_field"),
    "host_threads_archs": ("cuda",),
    "host_threads_requires": ("libcudss_mtlayer_gomp.so.1", "libgomp.so.1"),
    "derivative": False,
}


_PROVISIONAL_SPARSE["sparse.direct_solver_distributed"] = {
    **{key: value for key, value in _PROVISIONAL_SPARSE["sparse.direct_solver"].items()
       if not key.startswith("host_threads")},
    "archs": ("cuda",),
    "cuda_requires": ("cuDSS 1.0.x MGMN", "Open MPI libmpi.so.40", "NCCL 2.x for the nccl layer"),
    "comm_layers": ("nccl", "openmpi"),
    "phases": ("analyse", "factorise", "refactorise", "solve"),
}


_PROVISIONAL_EXTERNAL = {
    "external.load_pack": {
        "kind": "runtime",
        "dtypes": tuple(external._TYPES),
        "archs": _native.NATIVE_ARCHS,
        "schemas": (external._SCHEMA,),
        "derivative": False,
    }
}

# Provisional blocks and the namespace whose keys each one holds.
_PROVISIONAL_BLOCKS = (
    ("runtime", _PROVISIONAL_RUNTIME),
    ("tensors", _PROVISIONAL_TENSORS),
    ("kinematics", _PROVISIONAL_KINEMATICS),
    ("elements", _PROVISIONAL_ELEMENTS),
    ("solvers", _PROVISIONAL_SOLVERS),
    ("grid", _PROVISIONAL_GRID),
    ("linalg", _PROVISIONAL_LINALG),
    ("sparse", _PROVISIONAL_SPARSE),
    ("external", _PROVISIONAL_EXTERNAL),
)

# The description: every entry of the blocks above with its "tier" added as
# the last key. A key in two blocks, or a provisional key outside its block's
# namespace, is an error at import.
_OPERATIONS = {key: {**entry, "tier": "stable"} for key, entry in _STABLE_OPERATIONS.items()}
for _namespace, _block in _PROVISIONAL_BLOCKS:
    for _key, _entry in _block.items():
        if not _key.startswith(_namespace + "."):
            raise RuntimeError(f"ti.nw: provisional operation {_key!r} is outside namespace {_namespace!r}")
        if _key in _OPERATIONS:
            raise RuntimeError(f"ti.nw: operation {_key!r} is described twice")
        _OPERATIONS[_key] = {**_entry, "tier": "provisional"}


@_python_scope
def cuda_stream() -> int:
    """Return the current CUDA kernel launch stream handle without creating a context.

    Check that the handle is zero before relying on stream order. Zero names the
    legacy default stream and persists across kernels, ti.reset() and ti.init()
    in Python. The C API library has its own CUDAContext, so its
    ti_set_cuda_stream() does not affect Python launches.

    While the handle is zero, Python calls submit all kernel tasks, asynchronous
    argument and result copies, and pool allocations and frees to that stream
    before returning. Program.synchronize waits on it. After a launch, the
    device-0 primary context stays current on the launching thread. External
    work submitted to this stream on that thread between two launches runs
    between them without requiring a host wait. Cross-thread order is unspecified.
    Profiling, debugging, host-array arguments, returns and field reads may wait.

    Launches from one thread follow submission order on the selected stream.
    Host arrays trigger null-stream waits before and after execution. Without
    pool support the driver uses ordinary allocation/free, which can block.
    Cached allocations, zeroing and synchronous copies have no explicit stream.

    Raises TaichiRuntimeError if there is no active CUDA program or context.
    """
    if _impl.get_runtime().prog is None:
        raise _TaichiRuntimeError("cuda_stream requires CUDA; there is no active backend.")
    arch = _ti_core.arch_name(_impl.current_cfg().arch)
    if arch != "cuda":
        raise _TaichiRuntimeError(f"cuda_stream requires CUDA; the current backend is {arch}.")
    stream = _ti_core.nw_cuda_stream()
    if stream is None:
        raise _TaichiRuntimeError("The current backend is cuda, but no CUDA context exists.")
    return stream


@_dataclass(frozen=True)
class CudaDevice:
    """Identity of the first visible CUDA device."""

    ordinal: int
    uuid: str
    pci_bus_id: str
    name: str
    compute_capability: tuple
    driver_version: int


@_dataclass(frozen=True)
class DeviceBuffer:
    """Borrowed storage, with byte strides over shape followed by element_shape."""

    ptr: int
    nbytes: int
    dtype: _ti_core.DataType
    shape: tuple
    element_shape: tuple
    strides: tuple
    contiguous: bool
    arch: str
    context: _Optional[int]


    def _interface(self, arch):
        if self.arch != arch:
            raise AttributeError(f"Buffer is on {self.arch}")
        import numpy as np
        from taichi.lang.util import to_numpy_type

        return dict(version=3, shape=self.shape + self.element_shape, strides=self.strides,
                    typestr=np.dtype(to_numpy_type(self.dtype)).str, data=(self.ptr, False))

    @property
    def __array_interface__(self):
        return self._interface("cpu")

    @property
    def __cuda_array_interface__(self):
        return dict(self._interface("cuda"), stream=cuda_stream() or 1)


@_python_scope
def require_default_cuda_stream():
    """Require the legacy default stream for external CUDA work."""
    stream = cuda_stream()
    if stream:
        raise _TaichiRuntimeError(f"Expected legacy default CUDA stream 0, got {stream}")


def _cuda_device_info():
    info = _ti_core.nw_cuda_device()
    if info is None:
        raise _TaichiRuntimeError("The current backend is cuda, but no CUDA context exists.")
    return info


@_python_scope
def cuda_device() -> CudaDevice:
    """Return the active CUDA device's identity without creating a context."""
    if _impl.get_runtime().prog is None:
        raise _TaichiRuntimeError("cuda_device requires CUDA; there is no active backend.")
    arch = _ti_core.arch_name(_impl.current_cfg().arch)
    if arch != "cuda":
        raise _TaichiRuntimeError(f"cuda_device requires CUDA; the current backend is {arch}.")
    info = _cuda_device_info()
    del info["context"]
    return CudaDevice(**info)


def _c_strides(shape, size):
    strides = []
    for extent in reversed(shape):
        strides.append(size)
        size *= extent
    return tuple(reversed(strides))


@_python_scope
def device_buffer(x) -> DeviceBuffer:
    """Describe the storage of a primitive ndarray or a contiguous field on CPU or CUDA.

    The writable array interface borrows storage. Keep x and its tree or
    allocation alive through all external use and finish before ti.reset().
    """
    runtime = _impl.get_runtime()
    if runtime.prog is None:
        raise _TaichiRuntimeError("device_buffer requires CPU or CUDA; there is no active backend.")
    arch = _ti_core.arch_name(_impl.current_cfg().arch)
    if arch in ("x64", "arm64"):
        arch = "cpu"
    if arch not in ("cpu", "cuda"):
        raise _TaichiRuntimeError(f"device_buffer requires CPU or CUDA; the current backend is {arch}.")

    if not isinstance(x, (_Ndarray, _ScalarField, _MatrixField)):
        raise TypeError("device_buffer expects a Taichi ndarray, scalar field or matrix field")
    if runtime.materialized or not _impl.root.empty:
        runtime.materialize()
    else:
        # The first kernel needs an LLVM struct module even with an empty
        # root. A metadata query only needs pending field declarations checked.
        runtime.validate_fields_builder()
        runtime._check_field_not_placed()
        runtime._check_gradient_field_not_placed("grad")
        runtime._check_gradient_field_not_placed("dual")
        runtime._check_matrix_field_member_shape()

    if isinstance(x, _Ndarray):
        if hasattr(x, "_owner") and x._owner() is not runtime.prog:
            raise TypeError("ndarray belongs to a previous program")
        if x.arr is None or _ti_core.is_quant(x.dtype):
            raise TypeError("device_buffer requires primitive components")
        ptr = runtime.prog.get_ndarray_data_ptr_as_int(x.arr)
        element_shape = tuple(x.element_shape)
        nbytes = _prod(x.shape + element_shape) * _ti_core.data_type_size(x.dtype)
    else:
        # Fields use the contiguous view that ti.nw.linalg passes to its
        # kernels, so both agree on which fields have one flat array of
        # storage and where it starts.
        element_shape = linalg._element_shape(x)
        view = linalg._view(x, element_shape)
        if view is None:
            # Diagnose liveness before reading any dtype or layout from the tree.
            linalg._describe(
                x, _primitive_types, "device_buffer requires primitive components; quantized types are unsupported"
            )
            if x.dtype not in linalg._VIEW_TYPES:
                names = ", ".join(str(t) for t in linalg._VIEW_TYPES)
                raise TypeError(f"device_buffer supports fields of dtype {names}; this field is {x.dtype}")
            if any(member.ptr.snode().data_type() != x.dtype for member in x._get_field_members()):
                raise TypeError("device_buffer requires one primitive dtype for all components")
            raise TypeError("field is not contiguous: SOA, shared dense block or blocked dense")
        ptr, nbytes = view.ptr, view.nbytes

    shape = tuple(x.shape)
    strides = _c_strides(shape + element_shape, _ti_core.data_type_size(x.dtype))
    context = _cuda_device_info()["context"] if arch == "cuda" else None
    return DeviceBuffer(ptr, nbytes, x.dtype, shape, element_shape, strides, True, arch, context)


def native_identity():
    """Identity of the native bodies in this build: ABI version, body hash and source commit."""
    return _ti_core.nw_native_identity()


def capabilities():
    """Describe the operations of this build (a new dict on each call).

    Keys: ``version`` (``CAPABILITIES_VERSION``), ``abi`` (native calling
    convention version), ``native_identity`` and ``operations``, which maps
    ``"<module>.<name>"`` to its kind, dtypes, backends (``None`` for any),
    representations or layouts, reduction modes where the operation has a
    choice, whether derivatives are supported and, last, its ``tier``
    (``"stable"`` or ``"provisional"``, see the module documentation). An
    operation with reduction modes also has ``reduction_mode_archs``, mapping
    each mode to the backends where it runs (``None`` for every backend of the
    operation).
    """
    return {
        "version": CAPABILITIES_VERSION,
        "abi": _ti_core.nw_native_abi_version(),
        "native_identity": native_identity(),
        "operations": _copy.deepcopy(_OPERATIONS),
    }


def supports(operation, *, dtype=None, arch=None, representation=None, layout=None, reduction_mode=None):
    """Whether ``operation`` exists for every given dtype, backend, representation, layout and reduction mode.

    ``dtype`` is a Taichi type or its name, ``arch`` a Taichi arch (``ti.cpu`` is
    the host arch) or its name. ``reduction_mode`` is false for an operation
    without a choice of reduction; with ``arch`` as well, the mode must run on
    that backend.
    """
    entry = _OPERATIONS.get(operation)
    if entry is None:
        return False
    if dtype is not None and _name_of(dtype) not in entry["dtypes"]:
        return False
    name = None
    if arch is not None:
        name = arch if isinstance(arch, str) else _ti_core.arch_name(arch)
    if name in ("arm64", "x64") and "cpu" in (entry["archs"] or ()):
        name = "cpu"
    if name is not None and entry["archs"] is not None and name not in entry["archs"]:
        return False
    if representation is not None and representation not in entry.get("representations", ()):
        return False
    if layout is not None and layout not in entry.get("layouts", ()):
        return False
    if reduction_mode is not None:
        if reduction_mode not in entry.get("reduction_modes", ()):
            return False
        mode_archs = entry["reduction_mode_archs"][reduction_mode]
        if name is not None and mode_archs is not None and name not in mode_archs:
            return False
    return True


def _name_of(dtype):
    return dtype if isinstance(dtype, str) else str(dtype)


__all__ = [
    "CAPABILITIES_VERSION",
    "CudaDevice",
    "DeviceBuffer",
    "capabilities",
    "cuda_device",
    "cuda_stream",
    "device_buffer",
    "elements",
    "external",
    "grid",
    "kinematics",
    "linalg",
    "native_identity",
    "require_default_cuda_stream",
    "solvers",
    "sparse",
    "spectral",
    "supports",
    "tensors",
]
