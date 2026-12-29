# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Natural map of a box-constrained problem, reduced to a maximum and a sum of squares."""

from functools import lru_cache
import math

import numpy as np

from taichi.lang import impl, ops
from taichi.lang.kernel_impl import func
from taichi.nw import linalg as la
from taichi.types import template
from taichi.types.ndarray_type import NdarrayType
from taichi.types.primitive_types import f32, f64, i32


@func
def _finite(v, dtype: template()):
    """1 when ``v`` is finite, else 0, from its bits, which fast math leaves alone."""
    ok = 0
    if la._abs_bits(v, dtype) < la._infinity_bits(dtype):
        ok = 1
    return ok


@func
def _entry(i: template(), scale, c, lo_value, hi_value, x: template(), g: template(), rhs: template(),
           anchor: template(), lo: template(), hi: template(), shifted: template(), dtype: template()):
    """The map at entry ``i`` in f64, and 1 when it and all it depends on are finite, else 0."""
    ok = _finite(x[i], dtype) * _finite(g[i], dtype)
    if impl.static(la._given(rhs)):
        ok = ok * _finite(rhs[i], dtype)
    if impl.static(la._given(lo)):
        ok = ok * _finite(lo[i], dtype)
    if impl.static(la._given(hi)):
        ok = ok * _finite(hi[i], dtype)
    if impl.static(shifted):
        ok = ok * _finite(anchor[i], dtype)
    n = ops.cast(0.0, f64)
    # Fast math may assume that no operand is NaN, so arithmetic starts after the test.
    if ok != 0:
        v = ops.cast(x[i], f64)
        r = ops.cast(g[i], f64)
        if impl.static(la._given(rhs)):
            r = r - ops.cast(rhs[i], f64)
        if impl.static(shifted):
            r = r - c * (v - ops.cast(anchor[i], f64))
        lower = lo_value
        if impl.static(la._given(lo)):
            lower = ops.cast(lo[i], f64)
        upper = hi_value
        if impl.static(la._given(hi)):
            upper = ops.cast(hi[i], f64)
        # v - min(max(v - step, lower), upper) without the sum v - step, which would lose a small step.
        step = scale * r
        n = ops.max(ops.min(step, v - lower), v - upper)
        ok = _finite(step, f64) * _finite(n, f64)
    return n, ok


@func
def _stored(value, invalid, dtype: template()):
    """``value`` in ``dtype``, or a quiet NaN when ``invalid`` is not zero, chosen between integers."""
    bits = ops.bit_cast(ops.cast(value, dtype), la._bits_type(dtype))
    if invalid != 0:
        bits = la._infinity_bits(dtype)
        if impl.static(dtype == f32):
            bits = bits | (ops.cast(1, la._bits_type(dtype)) << 22)
        else:
            bits = bits | (ops.cast(1, la._bits_type(dtype)) << 51)
    return ops.bit_cast(bits, dtype)


@lru_cache(None)
def _kernel(route):
    buffer = template() if route == "field" else NdarrayType()

    @la._ViewKernel
    def reduce(scale: f64, c: f64, lo_value: f64, hi_value: f64, out: buffer, x: buffer, g: buffer, rhs: buffer,
               anchor: buffer, lo: buffer, hi: buffer, dtype: template(), out_dtype: template()):
        # Reductions into locals, which Taichi keeps per thread.
        top = ops.cast(0.0, f64)
        total = ops.cast(0.0, f64)
        invalid = ops.cast(0, i32)
        top2 = ops.cast(0.0, f64)
        total2 = ops.cast(0.0, f64)
        invalid2 = ops.cast(0, i32)
        if impl.static(route == "view"):
            for i in range(x.shape[0]):
                n, ok = _entry(i, scale, c, lo_value, hi_value, x, g, rhs, anchor, lo, hi, False, dtype)
                if ok != 0:
                    ops.atomic_max(top, ops.abs(n))
                    total += n * n
                else:
                    invalid += 1
                if impl.static(la._given(anchor)):
                    n2, ok2 = _entry(i, scale, c, lo_value, hi_value, x, g, rhs, anchor, lo, hi, True, dtype)
                    if ok2 != 0:
                        ops.atomic_max(top2, ops.abs(n2))
                        total2 += n2 * n2
                    else:
                        invalid2 += 1
        else:
            for i in impl.grouped(x):
                n, ok = _entry(i, scale, c, lo_value, hi_value, x, g, rhs, anchor, lo, hi, False, dtype)
                if ok != 0:
                    ops.atomic_max(top, ops.abs(n))
                    total += n * n
                else:
                    invalid += 1
                if impl.static(la._given(anchor)):
                    n2, ok2 = _entry(i, scale, c, lo_value, hi_value, x, g, rhs, anchor, lo, hi, True, dtype)
                    if ok2 != 0:
                        ops.atomic_max(top2, ops.abs(n2))
                        total2 += n2 * n2
                    else:
                        invalid2 += 1
        out[0] = _stored(top, invalid, out_dtype)
        out[1] = _stored(total, invalid, out_dtype)
        out[2] = ops.cast(invalid, out_dtype)
        if impl.static(la._given(anchor)):
            out[3] = _stored(top2, invalid2, out_dtype)
            out[4] = _stored(total2, invalid2, out_dtype)
            out[5] = ops.cast(invalid2, out_dtype)

    return reduce


def _bound_number(role, value, dtype):
    """A bound given as a number, rounded to the dtype of the fields; 0 stands in for a field."""
    if value is None:
        return 0.0
    rounded = float(np.float32(value)) if dtype == f32 and abs(value) < 2.0**128 else value
    if not math.isfinite(rounded) or dtype == f32 and abs(rounded) >= 2.0**128:
        raise ValueError(f"box_natural_map_into: {role} must be finite in the dtype of the fields, got {value}")
    return rounded


def box_natural_map_into(out, x, g, scale, lo, hi, *, rhs=None, proximal=None):
    """Reduce the natural map of a box-constrained problem to its maximum and its sum of squares.

    With the residual ``r = g - rhs`` (``rhs`` is zero when absent), every
    entry has

        n = x - min(max(x - scale r, lo), hi)

    which for ``lo <= hi`` is zero in all entries exactly when ``x`` solves the
    problem with residual ``r`` and bounds ``lo <= x <= hi``. It is evaluated as
    ``max(min(scale r, x - lo), x - hi)``, so a small step between the bounds is
    not lost against ``x``: with ``lo <= hi`` the computed ``n`` is zero only where
    the computed ``r`` is zero, where ``x`` is on the bound it is pushed against,
    or where ``scale r`` underflows in f64. A stored zero says less: an f32 ``out``
    also drops ``|n|`` below about 1e-45 (1e-38 where subnormal numbers are flushed),
    and its sum squares of ``n`` below 1e-22, in f64 below 1e-162. Use an f64
    ``out`` and the maximum where steps can be that small. One kernel launch writes

        out[0] = max |n|,  out[1] = sum n**2,  out[2] = number of invalid entries

    ``proximal=(c, anchor)`` also writes ``out[3:6]``, the same three numbers for
    the residual ``r - c (x - anchor)``, that is without a proximal term
    ``c (x - anchor)`` contained in ``g``. Other entries of ``out`` are not touched.

    An entry is invalid when a value it reads (``x``, ``g``, ``rhs``, ``lo``,
    ``hi``, and ``anchor`` for the second triple) is infinite or NaN, or when
    ``scale r`` or ``n`` overflows. A minimum or maximum drops a NaN, so
    without this test a NaN residual gives zero at a bound and a finite wrong
    value elsewhere. If any entry of a triple is invalid, its maximum and sum
    are NaN. The count itself is always finite: test it, or test the maximum
    for NaN, but a finite count alone does not mean valid entries. In an f32
    ``out`` a count above 2**24 is rounded, never to zero. Operands are
    tested by their bits, also under fast math; under fast math an overflow is
    computed as usual but the compiler gives no promise about it.

    * ``x``, ``g``, ``rhs``, ``anchor``: scalar fields of one shape, index offset
      and dtype, f32 or f64, with any number of axes and at most 2**31 - 1 entries.
    * ``lo``, ``hi``: such fields, or finite numbers, which are rounded to the
      dtype of the fields, so an entry equal to its bound is on it. Where
      ``lo > hi`` the clipped value is ``hi``, so ``x = hi`` gives zero for any ``r``.
    * ``scale``: a number above zero; ``c``: a number not below zero.
    * ``out``: a 1-D scalar field, f32 or f64 and not narrower than ``x``,
      without index offset, with at least 3 entries, or 6 with ``proximal``. It
      must not be an operand.

    All arithmetic and both reductions are in f64; results are rounded once
    when stored. Error of ``n``: at most ``4 eps (|n| + scale (|g| + |rhs| + c |x| +
    c |anchor|))``, ``eps`` that of f64, unless a term underflows. The
    sum adds the errors of a sum in no fixed order and may overflow to infinity.
    To combine parts of a divided domain add the counts first, then take the
    maximum and the sum of the parts.

    Raises :class:`FieldLayoutError` for operands that do not fit and
    ``ValueError`` for bad numbers.
    """
    name = "box_natural_map_into"
    scale, lo, hi = float(scale), la._plain_number(lo), la._plain_number(hi)
    c, anchor = (0.0, None) if proximal is None else proximal
    c = float(c)
    if proximal is not None and anchor is None:
        raise ValueError(f"{name}: proximal needs a pair (c, anchor)")
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"{name}: scale must be finite and positive, got {scale}")
    if not (math.isfinite(c) and c >= 0):
        raise ValueError(f"{name}: c must be finite and not negative, got {c}")
    lo_field, lo_number = (lo, None) if isinstance(lo, la._Field) else (None, lo)
    hi_field, hi_number = (hi, None) if isinstance(hi, la._Field) else (None, hi)
    fields = (out, x, g, rhs, anchor, lo_field, hi_field)

    launch = la._kept_launch(name, None, fields)
    if launch is not None:
        dtype = launch.args[-2]
        numbers = (scale, c, _bound_number("lo", lo_number, dtype), _bound_number("hi", hi_number, dtype))
        launch.run((*numbers, *launch.args[4:]))
        return

    dx, do = la.describe(x), la.describe(out)
    if dx.kind != "scalar":
        raise la.FieldLayoutError(f"{name} takes scalar fields")
    if math.prod(dx.shape) > 2**31 - 1:
        raise la.FieldLayoutError(f"{name}: x has more entries than an i32 can count")
    for role, field in zip(("x", "g", "rhs", "anchor", "lo", "hi"), fields[1:]):
        if field is None and role != "g":
            continue
        desc = la.describe(field)
        if desc.kind != "scalar" or not desc.same_domain(dx) or desc.dtype != dx.dtype:
            raise la.FieldLayoutError(f"{name}: {role} must be a scalar field with the domain and dtype of x")
        if desc.aliases(do):
            raise la.FieldLayoutError(f"{name}: out is also the operand {role}")
    slots = 3 if anchor is None else 6
    if do.kind != "scalar" or len(do.shape) != 1 or any(do.offset) or do.shape[0] < slots:
        raise la.FieldLayoutError(f"{name}: out must be a 1-D scalar field without offset and at least {slots} entries")
    if do.dtype == f32 and dx.dtype == f64:
        raise la.FieldLayoutError(f"{name}: out is f32 and the operands are f64")

    numbers = (scale, c, _bound_number("lo", lo_number, dx.dtype), _bound_number("hi", hi_number, dx.dtype))
    views = la._optional_views(*((field, ()) for field in fields))
    route, buffers = ("field", fields) if views is None else ("view", views)
    reduce = _kernel(route)
    args = (*numbers, *buffers, dx.dtype, do.dtype)
    reduce(*args)
    if route == "view":
        la._keep_launch(name, None, fields, reduce, args)
