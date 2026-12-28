# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Green operator of an isotropic elastic medium on one Fourier bin."""

import math as _math
import numbers as _numbers

from taichi.lang import ops as _ops
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.lang.matrix import make_matrix as _make_matrix
from taichi.lang.util import taichi_scope as _taichi_scope
from taichi.nw._grid_spectral import _const, _contract_rows, _int, _native_form, _outer, _scalar, _with_symbol
from taichi.nw._status import STATUS_NONFINITE, STATUS_OK, STATUS_SINGULAR
from taichi.nw.tensors import _at, _local, _sum, _with_native_note
from taichi.types import primitive_types as _primitive_types

# Integer type, exponent mask and lowest exponent bit of each float type. Magnitudes are read from
# these bits, so fast math cannot fold the tests and no scaling overflows.
_EXPONENT = {_primitive_types.f32: (_primitive_types.i32, 0x7F800000, 1 << 23),
             _primitive_types.f64: (_primitive_types.i64, 0x7FF0000000000000, 1 << 52)}


def _not_finite(values, dt):
    itype, bits, _ = _EXPONENT[dt]
    mask = _Expr(bits, dtype=itype)
    bad = None
    for v in values:
        hit = _ops.bit_and(_ops.bit_cast(v, itype), mask) == mask
        bad = hit if bad is None else bad | hit
    return _local(bad)


def _exponent(values, dt):
    """The largest exponent bits of finite ``values``; 0 when all are zero or subnormal."""
    itype, bits, _ = _EXPONENT[dt]
    mask = _Expr(bits, dtype=itype)
    top = None
    for v in values:
        e = _ops.bit_and(_ops.bit_cast(v, itype), mask)
        top = e if top is None else _ops.max(top, e)
    return _local(top)


def _power(exponent, dt):
    """Bits of the power of two that brings values with these exponent bits to a largest one in [2, 8).

    Biased exponents of the result are 2 to 2 bias, so the ratio of two of
    them is the product of two powers in the normal range (:func:`_halves`).
    """
    itype, bits, unit = _EXPONENT[dt]
    return _local(_Expr(bits - unit, dtype=itype) - _ops.max(exponent - _Expr(2 * unit, dtype=itype),
                                                             _Expr(0, dtype=itype)))


def _halves(numerator, denominator, dt):
    """Two powers of two whose product is the ratio of two powers given by their bits."""
    itype, bits, unit = _EXPONENT[dt]
    ratio = _local(numerator - denominator)
    half = _local(_ops.bit_and(ratio >> _Expr(1, dtype=itype), _Expr(-unit, dtype=itype)))
    one = _Expr((bits - unit) // 2, dtype=itype)
    return _local(_ops.bit_cast(one + half, dt)), _local(_ops.bit_cast(one + (ratio - half), dt))


def _times(a, b):
    """Product of two complex pairs."""
    return _local(a[0] * b[0] - a[1] * b[1]), _local(a[0] * b[1] + a[1] * b[0])


@_taichi_scope
@_with_native_note
def isotropic_green_mode(B_re, B_im, d_re, d_im, lam, mu, *, floor=0.0, native=False):
    """Green operator of an isotropic elastic medium on one Fourier bin; returns ``(T_re, T_im, status)``.

    ``T_ij = u_i d_j``, where ``u`` solves the equilibrium equation ``K u = v``
    with ``v_i = sum_l B_il conj(d_l)`` and the acoustic tensor of the Lamé
    constants ``lam`` and ``mu``,

        K = mu |d|**2 I + lam conj(d) d^T + mu d d^H.

    ``B`` is an ``n x n`` matrix, ``n`` = 2 or 3, ``d`` the symbol of
    :func:`derivative_symbol`; its entries may have different phases, as in
    the difference schemes. For the stress ``B`` of a displacement gradient
    ``u_i d_j`` the result is that gradient. ``n = 2`` is plane strain. ``K``
    is inverted in closed form, so nothing is stored per bin and ``lam`` and
    ``mu`` may change at every launch. They are scalars of the dtype of ``d``
    or numbers.

    ``T`` does not depend on the length of ``d``. The solve scales ``d``,
    ``B`` and the constants by powers of two, so operands of any size are
    accepted and only the result can overflow. A ``d`` whose components are all
    zero or below the smallest normal number counts as zero. ``floor`` drops
    small modes: with ``floor > 0``, a bin with ``|d|**2 < floor`` gives zero,
    ``|d|**2`` formed in the dtype. It is a finite number or a scalar of the
    dtype of ``d``.

    Status (i32), in this order; every status but 0 comes with a zero result:

    * ``STATUS_NONFINITE`` (2): an infinite or NaN entry of ``B``, ``d``,
      ``lam`` or ``mu``;
    * ``STATUS_SINGULAR`` (19): ``mu <= 0`` or ``lam <= -mu``, also in a bin
      that is dropped, so invalid constants show in every bin. Every medium
      with positive shear and bulk modulus passes;
    * ``STATUS_OK`` (0) with a zero result: ``d = 0`` or a mode below ``floor``;
    * ``STATUS_NONFINITE``: the result overflows. Under fast math an overflow
      is not guaranteed to be reported; the tests of the operands are.

    Error, tested and not derived: at most ``16 eps c**2 |B| / mu`` in the
    Frobenius norm, ``c = max(1, mu / (lam + mu))``, for Poisson ratios from
    -1 to 0.499999, unless a value underflows. ``c`` is 1 for ``lam >= 0`` and at most 3 for a positive
    bulk modulus. Near incompressibility the volumetric part of ``T`` is small
    against ``|B| / mu`` and has fewer correct digits.

    Operands of other shapes or of mixed or other dtypes than f32 and f64
    raise ``TaichiTypeError`` when the kernel is compiled. Inside kernels and
    ``ti.func`` only.
    """
    name = "isotropic_green_mode"
    if isinstance(floor, bool) or (isinstance(floor, _numbers.Real) and not (0 <= floor and _math.isfinite(floor))):
        raise _TaichiTypeError(f"ti.nw.grid.{name}: floor must be finite and >= 0, got {floor!r}")
    B_re, B_im, d_re, d_im, _, dim, dt = _with_symbol(name, "B", B_re, B_im, d_re, d_im, (2,))
    lam, mu = _scalar(name, "lam", lam, dt), _scalar(name, "mu", mu, dt)
    floor = None if isinstance(floor, _numbers.Real) and floor == 0 else _scalar(name, "floor", floor, dt)
    operands = (B_re, B_im, d_re, d_im, lam, mu) + ((floor,) if floor is not None else ())
    out = _native_form(name, f"{name}_{dim}d" + "_floor" * (floor is not None), dt, native, operands)
    if out is not None:
        return out
    zero, one, two = _const(dt, 0.0), _const(dt, 1.0), _const(dt, 2.0)

    components = [_at(d, i) for d in (d_re, d_im) for i in range(dim)]
    entries = [_at(B, i, j) for B in (B_re, B_im) for i in range(dim) for j in range(dim)]
    unread = _not_finite(entries + components + [lam, mu], dt)
    # Fast math may assume that no operand of a comparison is NaN, so none is compared.
    components = [_local(_ops.select(unread, zero, c)) for c in components]
    lam, mu = _local(_ops.select(unread, zero, lam)), _local(_ops.select(unread, one, mu))
    valid = _local((mu > zero) & (lam > -mu))
    exponent = _exponent(components, dt)
    live = exponent > _Expr(0, dtype=_EXPONENT[dt][0])
    if floor is not None:
        live = live & (_sum([c * c for c in components]) >= floor)
    live = _local(live)

    # Harmless values where the result is discarded, so nothing divides by zero.
    lam, mu = _local(_ops.select(valid, lam, zero)), _local(_ops.select(valid, mu, one))
    scale = _local(_ops.bit_cast(_power(exponent, dt), dt))
    scaled = [_local(_ops.select(live, c * scale, one)) for c in components]
    d_re, d_im = _local(_make_matrix(scaled[:dim], dt)), _local(_make_matrix(scaled[dim:], dt))
    # The 2 x 2 system below keeps its solution when both constants are scaled alike.
    scale = _local(_ops.bit_cast(_power(_exponent([lam, mu], dt), dt), dt))
    first_modulus = _local(lam * scale)
    both = _local(first_modulus + mu * scale)
    # B / mu, each scaled to a moderate size; the ratio of the two scales goes into the result.
    B_power, mu_power = _power(_exponent(entries, dt), dt), _power(_exponent([mu], dt), dt)
    scale = _local(_ops.bit_cast(B_power, dt))
    entries = [_local(x * scale) for x in entries]
    rows = [entries[i:i + dim] for i in range(0, 2 * dim * dim, dim)]
    mu = _local(mu * _local(_ops.bit_cast(mu_power, dt)))

    v_re, v_im = _contract_rows(rows[:dim], rows[dim:], d_re, d_im, dim)
    d = [(_at(d_re, i), _at(d_im, i)) for i in range(dim)]
    s = _local(_sum([c * c for c in scaled]))
    p = (
        _local(_sum([a * a for a, _ in d]) - _sum([b * b for _, b in d])),
        _local(two * _sum([a * b for a, b in d])),
    )
    # t = d^T v and g = d^H v.
    t = (
        _local(_sum([x for (a, b), r, i in zip(d, v_re, v_im) for x in (a * r, -(b * i))])),
        _local(_sum([x for (a, b), r, i in zip(d, v_re, v_im) for x in (a * i, b * r)])),
    )
    g = (
        _local(_sum([x for (a, b), r, i in zip(d, v_re, v_im) for x in (a * r, b * i)])),
        _local(_sum([x for (a, b), r, i in zip(d, v_re, v_im) for x in (a * i, -(b * r))])),
    )
    # The unknowns lam d^T u and mu d^H u, each over the largest constant, solve a 2 x 2 system.
    det = _local(two * both * s * s - first_modulus * (p[0] * p[0] + p[1] * p[1]))
    pg, pt = _times(p, g), _times((p[0], -p[1]), t)
    first = [_local(first_modulus * (two * s * t[c] - pg[c]) / det) for c in range(2)]
    second = [_local((both * s * g[c] - first_modulus * pt[c]) / det) for c in range(2)]
    u_re, u_im = [], []
    for (a, b), r, i in zip(d, v_re, v_im):
        left, right = _times((a, -b), first), _times((a, b), second)
        u_re.append((r - left[0] - right[0]) / s / mu)
        u_im.append((i - left[1] - right[1]) / s / mu)
    u_re, u_im = _local(_make_matrix(u_re, dt)), _local(_make_matrix(u_im, dt))
    parts = [[[_local(x) for x in row] for row in part] for part in _outer(u_re, u_im, d_re, d_im, dim)]
    # Last, on each entry: an earlier scaling could overflow in a factor of a zero or moderate product. Zeros
    # stay out, since fast math may merge the two powers into an infinite one.
    left, right = _halves(mu_power, B_power, dt)
    itype = _EXPONENT[dt][0]
    parts = [[[_local(_ops.select(_exponent([x], dt) > _Expr(0, dtype=itype), x * left * right, zero)) for x in row]
              for row in part] for part in parts]

    overflow = _not_finite([x for part in parts for row in part for x in row], dt)
    status = _ops.select(live & overflow, _int(STATUS_NONFINITE), _int(STATUS_OK))
    status = _ops.select(valid, status, _int(STATUS_SINGULAR))
    status = _local(_ops.select(unread, _int(STATUS_NONFINITE), status))
    keep = _local(live & (status == _int(STATUS_OK)))
    re, im = [[[_ops.select(keep, x, zero) for x in row] for row in part] for part in parts]
    return _local(_make_matrix(re, dt)), _local(_make_matrix(im, dt)), status
