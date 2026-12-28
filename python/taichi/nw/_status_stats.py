# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Counts of status predicates and maxima of residuals in one pass over the field."""

from taichi.lang import impl, ops
from taichi.lang.kernel_impl import func, kernel
from taichi.nw import linalg as la
from taichi.types import template
from taichi.types.primitive_types import f32, i32

_NAME = "status_stats_into"
_COMPARISONS = ("eq", "ne", "lt", "le", "gt", "ge")
# Each count and maximum is reduced in its own local variable.
_LIMIT = 4


@func
def _holds(value, predicate: template()):
    if impl.static(predicate[0] == "eq"):
        return value == predicate[1]
    if impl.static(predicate[0] == "ne"):
        return value != predicate[1]
    if impl.static(predicate[0] == "lt"):
        return value < predicate[1]
    if impl.static(predicate[0] == "le"):
        return value <= predicate[1]
    if impl.static(predicate[0] == "gt"):
        return value > predicate[1]
    return value >= predicate[1]


@kernel
def _stats_kernel(counts: template(), maxima: template(), status: template(), residuals: template(),
                  mask: template(), predicates: template(), dtype: template()):
    c0 = 0
    c1 = 0
    c2 = 0
    c3 = 0
    m0 = ops.cast(0, la._bits_type(dtype))
    m1 = ops.cast(0, la._bits_type(dtype))
    m2 = ops.cast(0, la._bits_type(dtype))
    m3 = ops.cast(0, la._bits_type(dtype))
    for I in impl.grouped(status):
        if la._enabled(mask, I, impl.static(la._given(mask))) != 0:
            code = status[I]
            if impl.static(len(predicates) > 0):
                if _holds(code, predicates[0]):
                    c0 += 1
            if impl.static(len(predicates) > 1):
                if _holds(code, predicates[1]):
                    c1 += 1
            if impl.static(len(predicates) > 2):
                if _holds(code, predicates[2]):
                    c2 += 1
            if impl.static(len(predicates) > 3):
                if _holds(code, predicates[3]):
                    c3 += 1
            if impl.static(len(residuals) > 0):
                ops.atomic_max(m0, la._abs_bits(residuals[0][I], dtype))
            if impl.static(len(residuals) > 1):
                ops.atomic_max(m1, la._abs_bits(residuals[1][I], dtype))
            if impl.static(len(residuals) > 2):
                ops.atomic_max(m2, la._abs_bits(residuals[2][I], dtype))
            if impl.static(len(residuals) > 3):
                ops.atomic_max(m3, la._abs_bits(residuals[3][I], dtype))
    if impl.static(len(predicates) > 0):
        counts[0] = c0
    if impl.static(len(predicates) > 1):
        counts[1] = c1
    if impl.static(len(predicates) > 2):
        counts[2] = c2
    if impl.static(len(predicates) > 3):
        counts[3] = c3
    if impl.static(len(residuals) > 0):
        maxima[0] = ops.bit_cast(m0, dtype)
    if impl.static(len(residuals) > 1):
        maxima[1] = ops.bit_cast(m1, dtype)
    if impl.static(len(residuals) > 2):
        maxima[2] = ops.bit_cast(m2, dtype)
    if impl.static(len(residuals) > 3):
        maxima[3] = ops.bit_cast(m3, dtype)


def _vector_out(field, role, dtypes, length):
    desc = la._describe(field, dtypes, f"{_NAME} {role} has an unsupported dtype")
    if desc.kind != "scalar" or desc.shape != (length,) or desc.offset != (0,):
        raise la.FieldLayoutError(
            f"{_NAME} {role} must be a 1-D scalar field of {length} entries with offset 0, got {desc.shape}+{desc.offset}"
        )
    return desc


def status_stats_into(counts, maxima, status, residuals=(), *, predicates, mask=None):
    """Count the entries of ``status`` that satisfy each predicate and take the largest magnitude of each residual.

    ``status`` is a dense i32 scalar field. ``predicates`` is a sequence of
    one to four pairs ``(comparison, value)``, the comparison one of
    ``"eq"``, ``"ne"``, ``"lt"``, ``"le"``, ``"gt"``, ``"ge"`` and the value
    a Python int: ``counts[k]`` receives the number of entries with
    ``status <comparison> value``. The caller states what a code means, for
    example ``(("ne", 0), ("ge", 2))`` for every failure and the severe
    ones; nothing here orders or interprets codes. ``counts`` is a 1-D i32
    field with one entry per predicate.

    ``residuals`` is a sequence of at most four scalar fields of one float
    dtype on the domain of ``status``, and ``maxima`` a 1-D field of that
    dtype with one entry per residual field (None without residuals).
    ``maxima[j]`` receives the largest ``|residuals[j]|``, found on bit
    patterns as :func:`max_abs_into` does: zero when no entry is taken,
    +inf for an infinite entry and NaN when any taken entry is NaN, under
    ``fast_math`` too. A NaN is reported, never skipped: a caller that wants
    the largest finite value masks the non-finite entries out. The sign is
    dropped, so for residuals that can be negative this is not the largest
    signed value.

    With ``mask`` (an integer field on the domain of ``status``) only the
    entries where the mask is nonzero are counted and compared. A field
    that is longer than the data in use, for example storage sized for the
    largest case, needs a mask that is zero on the unused tail: there is no
    length argument, and unmasked the tail's codes are counted and its
    values, a NaN included, enter the maxima.

    One kernel call with one parallel loop over the field and no host read:
    every count and maximum comes from the same traversal. The kernel also
    has a serial start and serial stores of the results, which a backend
    may run as tasks of their own, so this is not a statement about the
    number of device launches. Totals over several calls are the caller's.
    Every output entry is overwritten. The outputs must not share storage
    with ``status``, the residuals or the mask. Changing the predicates
    compiles another kernel.
    """
    predicates = tuple(tuple(p) for p in predicates)
    residuals = tuple(residuals)
    if not 1 <= len(predicates) <= _LIMIT or len(residuals) > _LIMIT:
        raise ValueError(f"{_NAME} takes 1 to {_LIMIT} predicates and at most {_LIMIT} residual fields")
    for predicate in predicates:
        if (len(predicate) != 2 or predicate[0] not in _COMPARISONS or isinstance(predicate[1], bool)
                or not isinstance(predicate[1], int) or not -2**31 <= predicate[1] < 2**31):
            raise ValueError(f"{_NAME} predicates are (comparison, i32 value) pairs with a comparison of {_COMPARISONS}")
    ds = la._describe(status, (i32,), f"{_NAME} status must be an i32 field")
    if ds.kind != "scalar":
        raise la.FieldLayoutError(f"{_NAME} status must be a scalar field, got a {ds.kind} field")
    outputs = [_vector_out(counts, "counts", (i32,), len(predicates))]
    dtype = f32
    described = [ds]
    for r in residuals:
        dr = la.describe(r)
        if dr.kind != "scalar" or not dr.same_domain(ds):
            raise la.FieldLayoutError(f"{_NAME} residuals must be scalar fields on the domain of status")
        described.append(dr)
    if residuals:
        dtype = described[1].dtype
        if any(dr.dtype != dtype for dr in described[1:]):
            raise la.FieldLayoutError(f"{_NAME} residuals must share one dtype")
        outputs.append(_vector_out(maxima, "maxima", (dtype,), len(residuals)))
    elif maxima is not None:
        raise la.FieldLayoutError(f"{_NAME} maxima must be None without residuals")
    la._mask_check(mask, ds)
    if mask is not None:
        described.append(la._describe(mask, la._MASK_TYPES, "mask must be an i32, i8 or u1 field"))
    for out in outputs:
        if any(out.aliases(d) for d in described):
            raise la.FieldLayoutError(f"{_NAME} outputs must not share storage with an operand")
    _stats_kernel(counts, maxima, status, residuals, mask, predicates, dtype)
