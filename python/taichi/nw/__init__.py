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
* :mod:`taichi.nw.linalg`: whole-field operations on existing fields.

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
"""

import copy as _copy

from taichi._lib import core as _ti_core
from taichi.lang import impl as _impl
from taichi.lang.exception import TaichiRuntimeError as _TaichiRuntimeError
from taichi.lang.util import python_scope as _python_scope
from taichi.nw import _compensated, _native, linalg, solvers, spectral, tensors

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
CAPABILITIES_VERSION = 20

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


# "native": local operation with a native body (backends in "archs").
# "local": local operation written in Taichi (any backend).
# "field": whole-field operation compiled as Taichi kernels (backends in
# "archs", None for any).
# "runtime": Python-scope runtime query.
_OPERATIONS = {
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
    # Inline symmetric 3x3 eigen-decomposition; "methods" lists the values of
    # the method= keyword and "default_method" the one used without it.
    "spectral.sym_eig3": {
        **_local_operation(),
        "methods": spectral._METHODS,
        "default_method": spectral._DEFAULT_METHOD,
    },
    "spectral.sym_eigvals3": {
        **_local_operation(),
        "methods": spectral._METHODS,
        "default_method": spectral._DEFAULT_METHOD,
    },
    "spectral.principal_values": {
        **_local_operation(),
        "methods": spectral._METHODS,
        "default_method": spectral._DEFAULT_METHOD,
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
    # Polar decomposition and SVD; "methods" lists the polar iterations of
    # their method= keyword and "default_method" the one used without it.
    **{
        "spectral." + name: {
            **_local_operation(),
            "methods": spectral._POLAR_METHODS,
            "default_method": spectral._DEFAULT_POLAR_METHOD,
        }
        for name in spectral._POLAR_METHOD_OPERATIONS
    },
    "spectral.sym_expm": {
        **_local_operation(),
        "methods": spectral._METHODS,
        "default_method": spectral._DEFAULT_METHOD,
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


@_python_scope
def cuda_stream() -> int:
    """Return the current CUDA kernel launch stream handle without creating a context.

    Check that the handle is zero before relying on stream order. Zero names the
    legacy default stream and persists across kernels, ti.reset() and ti.init()
    unless a C API caller changes it with ti_set_cuda_stream().

    While the handle is zero, Python calls submit all kernel tasks, asynchronous
    argument and result copies, and pool allocations and frees to that stream
    before returning. Program.synchronize waits on it. After a launch, the
    device-0 primary context stays current on the launching thread. External
    work submitted to this stream on that thread between two launches runs
    between them without requiring a host wait. Cross-thread order is unspecified.
    Profiling, debugging, host-array arguments, returns and field reads may wait.

    With a nonzero handle, argument and result copies, pool calls and program
    synchronization still use the null stream. Ordering between engine work and
    external work on the reported stream is then unspecified.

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


def native_identity():
    """Identity of the native bodies in this build: ABI version, body hash and source commit."""
    return _ti_core.nw_native_identity()


def capabilities():
    """Describe the operations of this build (a new dict on each call).

    Keys: ``version`` (``CAPABILITIES_VERSION``), ``abi`` (native calling
    convention version), ``native_identity`` and ``operations``, which maps
    ``"<module>.<name>"`` to its kind, dtypes, backends (``None`` for any),
    representations or layouts, reduction modes where the operation has a
    choice, and whether derivatives are supported. An operation with
    reduction modes also has ``reduction_mode_archs``, mapping each mode to
    the backends where it runs (``None`` for every backend of the operation).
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
    "capabilities",
    "cuda_stream",
    "linalg",
    "native_identity",
    "solvers",
    "spectral",
    "supports",
    "tensors",
]
