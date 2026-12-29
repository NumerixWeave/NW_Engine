# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.

from taichi.lang.util import taichi_scope
from taichi.nw import tensors as t
from taichi.nw.tensors import _at as at
from taichi.nw.tensors import _make_matrix as matrix


@taichi_scope
def axial(M):
    """Return v such that hat(v) equals the skew part of M."""
    name = "axial"
    M, _, dt = t._operand(name, "M", M, ((3, 3),))
    return matrix([(at(M, j, i) - at(M, i, j))*t._const(dt, 0.5)
                   for i, j in ((1, 2), (2, 0), (0, 1))], dt)


@taichi_scope
def hat(v):
    """Return the 3x3 matrix for left cross product by v."""
    name = "hat"
    v, _, dt = t._operand(name, "v", v, ((3,),))
    x, y, z = [at(v, i) for i in range(3)]
    o = t._const(dt, 0.0)
    return matrix([[o, -z, y], [z, o, -x], [-y, x, o]], dt)


@taichi_scope
@t._with_native_note
def cofactor(F, *, native=False):
    """Return cof F = adj(F)^T, the determinant gradient for any 3x3 F.

    For invertible F this equals det(F) F^(-T).
    """
    name = "cofactor"
    F, _, dt = t._operand(name, "F", F, ((3, 3),))
    out = t._generated(name, name, dt, native, (F,))
    if out is not None:
        return out
    pairs = ((1, 2), (2, 0), (0, 1))
    return matrix([[at(F, i, k)*at(F, j, l) - at(F, i, l)*at(F, j, k)
                    for k, l in pairs] for i, j in pairs], dt)


_FAILURE_FILLS = ("zero", "nan")
# Bits of the canonical quiet NaN. A bit cast of an integer constant has no
# floating-point operation for fast math to rewrite.
_QUIET_NAN_BITS = {"f32": 0x7FC00000, "f64": 0x7FF8000000000000}


def _quiet_nan(dt):
    if dt == t._primitive_types.f32:
        itype, bits = t._primitive_types.i32, _QUIET_NAN_BITS["f32"]
    else:
        itype, bits = t._primitive_types.i64, _QUIET_NAN_BITS["f64"]
    return t._ops.bit_cast(t._Expr(bits, dtype=itype), dt)


@taichi_scope
def inverse3_det(A, *, require_positive=False, on_failure="zero", native=False):
    """Return (inverse, det, status) for a 3x3 f32 or f64 matrix.

    A nonfinite input or determinant gives STATUS_NONFINITE. An exactly
    zero determinant gives STATUS_SINGULAR, as does a negative determinant
    when the compile-time Python bool require_positive is True. A nonfinite
    reciprocal of an accepted determinant gives STATUS_NONFINITE. Otherwise
    the status is STATUS_OK. Failure returns the computed determinant and an
    inverse filled as the compile-time string on_failure selects: "zero"
    (default) or "nan", the canonical quiet NaN of the dtype in every entry.
    The status and determinant do not depend on on_failure.

    Like the original determinant expansion, triple products can overflow
    even for a well-conditioned scaled identity. Overflow gives STATUS_NONFINITE
    above entry magnitudes of about 7e12 (f32) or 5.6e102 (f64). Underflow to
    zero gives STATUS_SINGULAR below about 2.3e-13 (f32) or 2.8e-103 (f64)
    with flushing, or 8.9e-16 and 1.35e-108 respectively with gradual underflow.
    Scale the matrix first when its entries are extreme.

    The adjugate uses one reciprocal. Relative error can grow with the
    condition number. No accuracy bound or finite inverse is guaranteed.
    Use the determinant to apply a problem-specific near-singularity test.

    By default (``native=False``) the operation is straight-line Taichi code
    on every backend, also in differentiated kernels. ``native=True`` (a
    Python bool) calls a native body with the same arithmetic in the same
    order instead, on the x64, arm64 and CUDA backends only; other backends
    and differentiated kernels raise an error at compile time.
    ``native="auto"`` takes the native body where the route table of
    ``ti.nw`` names it for the backend and the inline form everywhere else,
    without an error. The native body is generated from the inline form. When the
    kernel is compiled without ``fast_math`` the two forms return the same
    status and the same bits of the determinant and of the inverse, failure
    fills included; in f32 on CUDA the values may differ in the last bits,
    since the compiler may pack pairs of operations differently in the two
    forms. With ``fast_math`` the compiler may rearrange or fuse the
    products of the inline form, so the determinants agree to rounding only;
    the status then agrees wherever both determinants fall on the same side
    of its tests. It can differ where they do not: a matrix whose determinant
    is exactly zero in one form can leave a rounding residue in the other,
    which is then STATUS_OK with a finite inverse instead of STATUS_SINGULAR
    with the failure fill. Each form applies the rules above to the
    determinant it returns.
    """
    if not isinstance(require_positive, bool):
        raise t._TaichiTypeError("inverse3_det: require_positive must be a compile-time Python bool")
    if not isinstance(on_failure, str) or on_failure not in _FAILURE_FILLS:
        raise t._TaichiTypeError(f"inverse3_det: on_failure must be \"zero\" or \"nan\", got {on_failure!r}")
    A, _, dt = t._operand("inverse3_det", "A", A, ((3, 3),))
    if t._native.use_native("inverse3_det", dt, native, "ti.nw.tensors.inverse3_det"):
        static = {"require_positive": require_positive, "on_failure": on_failure}
        flags = t._native_table.flags(t._native_table.row("inverse3_det"), static)
        inv, det, status = t._native.insert(
            "inverse3_det", (A, t._Expr(flags, dtype=t._primitive_types.i32)), "ti.nw.tensors.inverse3_det"
        )
        return inv, det, status
    cof = t._local(cofactor(A))
    det = t._local(t._sum([at(A, i, 0) * at(cof, i, 0) for i in range(3)]))
    zero, one = t._const(dt, 0.0), t._const(dt, 1.0)
    singular = det <= zero if require_positive else det == zero
    finite_status = t._nonfinite_status(A, dt, det)
    select = t._ops.select
    rejected = t._Expr(t.STATUS_SINGULAR, dtype=t._primitive_types.i32)
    status = t._local(select((finite_status == t.STATUS_OK) & singular, rejected, finite_status))
    valid = t._local(status == t.STATUS_OK)
    reciprocal = t._local(one / select(valid, det, one))
    nonfinite = t._Expr(t.STATUS_NONFINITE, dtype=t._primitive_types.i32)
    status = t._local(select(t._nonfinite_scalar(reciprocal, dt), nonfinite, status))
    valid = t._local(status == t.STATUS_OK)
    fill = zero if on_failure == "zero" else _quiet_nan(dt)
    inv = matrix([[select(valid, at(cof, j, i) * reciprocal, fill)
                   for j in range(3)] for i in range(3)], dt)
    return inv, det, status
