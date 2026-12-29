# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Operations of :mod:`taichi.nw.grid` on one Fourier bin."""

import math as _math
import numbers as _numbers

from taichi.lang import ops as _ops
from taichi.lang.exception import TaichiSyntaxError as _TaichiSyntaxError
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.lang.matrix import make_matrix as _make_matrix
from taichi.lang.util import taichi_scope as _taichi_scope
from taichi.nw import _native
from taichi.nw.tensors import _at, _local, _sum, _with_native_note
from taichi.types import primitive_types as _primitive_types

_SCHEMES = ("fourier", "central", "forward", "rotated")
_NYQUIST = ("component", "plane", "native")

# Every reduced angle numerator is at most twice the axis length, so up to this
# length it is an exact f32 and does not overflow an i32.
_MAX_CELLS = 2**23

# Largest |log2 h|. In this range no component of a symbol overflows, and what
# underflow removes is below eps |d|.
_MAX_SPACING_EXPONENT = {_primitive_types.f32: 48, _primitive_types.f64: 900}

# Terms of the sine and cosine series on [0, pi/4]: the remainder is below a
# tenth of the unit roundoff.
_SINE_TERMS = {_primitive_types.f32: 5, _primitive_types.f64: 9}


def _const(dt, value):
    return _Expr(value, dtype=dt)


def _int(value):
    return _Expr(value, dtype=_primitive_types.i32)


def _grid_shape(name, shape):
    if not isinstance(shape, (list, tuple)) or len(shape) not in (2, 3):
        raise _TaichiTypeError(f"ti.nw.grid.{name}: shape must hold 2 or 3 Python integers, got {shape!r}")
    for n in shape:
        if isinstance(n, bool) or not isinstance(n, _numbers.Integral) or not 1 <= n <= _MAX_CELLS:
            raise _TaichiTypeError(
                f"ti.nw.grid.{name}: an axis length must be a Python integer from 1 to {_MAX_CELLS}, got {n!r}"
            )
    return [int(n) for n in shape]


def _grid_spacing(name, h, dim, dt):
    if not isinstance(h, (list, tuple)) or len(h) != dim:
        raise _TaichiTypeError(f"ti.nw.grid.{name}: h must hold {dim} Python numbers, one per axis, got {h!r}")
    limit = 2.0 ** _MAX_SPACING_EXPONENT[dt]
    for v in h:
        if isinstance(v, bool) or not isinstance(v, _numbers.Real) or not 1.0 / limit <= v <= limit:
            raise _TaichiTypeError(
                f"ti.nw.grid.{name}: a spacing must be a Python number from {1.0 / limit:.3g} to {limit:.3g}"
                f" for {dt}, got {v!r}"
            )
    return [float(v) for v in h]


def _signed_mode(k, n, native):
    """Signed mode number of bin ``k``; the Nyquist bin of an even axis gives ``n/2`` when ``native``, else 0."""
    half = n // 2
    w = _ops.select(k > _int(half), k - _int(n), k)
    if n % 2 == 0 and not native:
        w = _ops.select(k == _int(half), _int(0), w)
    return _local(w)


def _series(y, first, terms, dt):
    """``sum_j (-y)^j / (2j + first)!`` by Horner's rule."""
    coefficients = [(-1.0) ** j / _math.factorial(2 * j + first) for j in range(terms)]
    value = _const(dt, coefficients[-1])
    for c in reversed(coefficients[:-1]):
        value = value * y + _const(dt, c)
    return value


def _sin_cos(a, n, dt):
    """Sine and cosine of ``pi a / n`` for an integer ``0 <= 2 a <= n``.

    The angle is reduced to ``[0, pi/4]`` on the integers, so the sine at
    ``a = 0`` and the cosine at ``2 a = n`` are exactly zero and no digits are
    lost next to them. The library sine is not used: CUDA replaces it by a
    less accurate one for f32 under fast math.
    """
    direct = _local(_int(4) * a <= _int(n))
    q = _ops.select(direct, _int(2) * a, _int(n) - _int(2) * a)
    x = _local(_ops.cast(q, dt) * _const(dt, _math.pi / (2 * n)))
    y = _local(x * x)
    terms = _SINE_TERMS[dt]
    s = _local(x * _series(y, 1, terms, dt))
    c = _local(_series(y, 0, terms + 1, dt))
    return _local(_ops.select(direct, s, c)), _local(_ops.select(direct, c, s))


def _signed(w, value):
    return _local(_ops.select(w < _int(0), -value, value))


@_taichi_scope
def derivative_symbol(k, shape, h, *, scheme, nyquist="component", dtype):
    """Fourier symbol ``d`` of the gradient at one bin of a 2-D or 3-D periodic grid; returns ``(d_re, d_im)``.

    ``d_a`` is the factor by which the derivative along axis ``a`` multiplies
    the bin of a forward transform with ``exp(-i k x)``.

    * ``k``: i32 vector with the bin index per axis, in the natural order of
      the transform, ``0 <= k_a < N_a``. On several processes this is the
      index in the whole grid: the caller adds the offset of its part. An
      index outside the range is not detected.
    * ``shape``: the 2 or 3 axis lengths ``N_a`` of the real-space grid, Python
      integers, at most ``2**23``. A half spectrum passes the same lengths.
    * ``h``: one spacing per axis, Python numbers, from ``2**-48`` to ``2**48``
      for f32 and ``2**-900`` to ``2**900`` for f64.
    * ``dtype``: f32 or f64, the type of the result.

    With the signed mode number ``w_a = k_a`` for ``k_a <= N_a // 2`` and
    ``k_a - N_a`` above, and ``t_a = 2 pi w_a / N_a``:

    * ``scheme="fourier"``: ``d_a = i t_a / h_a``, the exact derivative;
    * ``scheme="central"``: ``d_a = i sin(t_a) / h_a``, the difference
      ``(u[+1] - u[-1]) / (2 h_a)``;
    * ``scheme="forward"``: ``d_a = (exp(i t_a) - 1) / h_a``, the difference
      ``(u[+1] - u[0]) / h_a``;
    * ``scheme="rotated"``: ``d_a = (2 i / h_a) sin(t_a / 2) prod_{b != a}
      cos(t_b / 2) exp(i sum_b t_b / 2)``, the difference along axis ``a``
      averaged over the corners of the cell in the other axes.

    An even axis has a Nyquist bin, ``k_a = N_a / 2``, which is its own mirror
    image. ``nyquist`` says what happens there: ``"component"`` sets
    ``w_a = 0`` on that axis, ``"plane"`` sets the whole symbol to zero,
    ``"native"`` keeps ``w_a = N_a / 2``. ``"native"`` is for ``"forward"`` and
    ``"rotated"``: the ``"fourier"`` value would break the symmetry below, the
    ``"central"`` one is zero. In every accepted combination
    ``d(-k) = conj(d(k))``, so a real field stays real.

    The result is exactly zero at the zero mode and where the formula is zero
    (rotated scheme, a Nyquist bin on two axes with ``"native"``), and only
    there. No small mode is dropped: a caller that drops modes below a floor
    tests ``|d|**2`` itself.

    Error, with ``eps`` that of ``dtype``: ``|d - exact| <= c eps |d|``, ``c``
    = 4 (fourier, central), 8 (forward) and 20 (rotated), derived to first
    order in ``eps`` for the operations as written, with or without fused
    multiply-add.

    Raises ``TaichiTypeError`` for operands outside these descriptions and
    ``TaichiSyntaxError`` for an unknown or refused ``scheme`` or ``nyquist``,
    when the kernel is compiled. Inside kernels and ``ti.func`` only.
    """
    name = "derivative_symbol"
    if not isinstance(scheme, str) or scheme not in _SCHEMES:
        raise _TaichiSyntaxError(f"ti.nw.grid.{name}: scheme must be one of {_SCHEMES}, got {scheme!r}")
    if not isinstance(nyquist, str) or nyquist not in _NYQUIST:
        raise _TaichiSyntaxError(f"ti.nw.grid.{name}: nyquist must be one of {_NYQUIST}, got {nyquist!r}")
    native = nyquist == "native"
    if native and scheme in ("fourier", "central"):
        raise _TaichiSyntaxError(f"ti.nw.grid.{name}: nyquist='native' needs scheme 'forward' or 'rotated', got {scheme!r}")
    dt = _primitive_types.f32 if dtype == _primitive_types.f32 else _primitive_types.f64
    if dtype != dt:
        raise _TaichiTypeError(f"ti.nw.grid.{name} supports f32 and f64, got {dtype}")
    lengths = _grid_shape(name, shape)
    dim = len(lengths)
    spacing = _grid_spacing(name, h, dim, dt)
    index = _Expr(k)
    index_shape = tuple(index.get_shape()) if index.is_tensor() else ()
    if index_shape != (dim,) or index.element_type() != _primitive_types.i32:
        raise _TaichiTypeError(
            f"ti.nw.grid.{name}: k must be an i32 vector of {dim} entries, got {index.element_type()} of shape {index_shape}"
        )
    index = _local(index)
    bins = [_local(_at(index, a)) for a in range(dim)]
    waves = [_signed_mode(b, n, native) for b, n in zip(bins, lengths)]
    zero = _const(dt, 0.0)

    if scheme == "fourier":
        re = [zero] * dim
        im = [
            _ops.cast(w, dt) * _const(dt, 2.0 * _math.pi / (n * v)) for w, n, v in zip(waves, lengths, spacing)
        ]
    elif scheme == "central":
        re = [zero] * dim
        im = []
        for w, n, v in zip(waves, lengths, spacing):
            # sin(pi m / n) with m = 2 |w| <= n equals sin(pi (n - m) / n).
            m = _local(_int(2) * _ops.abs(w))
            s, _ = _sin_cos(_local(_ops.min(m, _int(n) - m)), n, dt)
            im.append(_signed(w, s) * _const(dt, 1.0 / v))
    else:
        s, c = [], []
        for w, n in zip(waves, lengths):
            sine, cosine = _sin_cos(_local(_ops.abs(w)), n, dt)
            s.append(_signed(w, sine))
            c.append(cosine)
        doubled = [_const(dt, 2.0 / v) for v in spacing]
        if scheme == "forward":
            # exp(i t) - 1 = 2 i sin(t/2) exp(i t/2); the plain difference cancels at low modes.
            re = [-(s[a] * s[a]) * doubled[a] for a in range(dim)]
            im = [(s[a] * c[a]) * doubled[a] for a in range(dim)]
        else:
            phase_re, phase_im = c[0], s[0]
            for b in range(1, dim):
                phase_re, phase_im = (
                    _local(phase_re * c[b] - phase_im * s[b]),
                    _local(phase_re * s[b] + phase_im * c[b]),
                )
            re, im = [], []
            for a in range(dim):
                amplitude = s[a]
                for b in range(dim):
                    if b != a:
                        amplitude = amplitude * c[b]
                amplitude = _local(amplitude * doubled[a])
                re.append(-(amplitude * phase_im))
                im.append(amplitude * phase_re)

    if nyquist == "plane":
        on_plane = None
        for b, n in zip(bins, lengths):
            if n % 2 == 0:
                hit = b == _int(n // 2)
                on_plane = hit if on_plane is None else on_plane | hit
        if on_plane is not None:
            on_plane = _local(on_plane)
            re = [_ops.select(on_plane, zero, v) for v in re]
            im = [_ops.select(on_plane, zero, v) for v in im]
    return _local(_make_matrix(re, dt)), _local(_make_matrix(im, dt))


def _complex(name, what, re, im, shapes):
    """Local copies of a complex operand, its shape and its dtype."""
    parts = []
    for part, value in (("real", re), ("imaginary", im)):
        expr = _Expr(value)
        dt = expr.element_type()
        if dt != _primitive_types.f32 and dt != _primitive_types.f64:
            raise _TaichiTypeError(f"ti.nw.grid.{name} supports f32 and f64, got {dt} for the {part} part of {what}")
        parts.append((_local(expr), tuple(expr.get_shape()) if expr.is_tensor() else (), dt))
    (re, shape, dt), (im, other_shape, other) = parts
    if shape != other_shape or dt != other:
        raise _TaichiTypeError(
            f"ti.nw.grid.{name}: the parts of {what} differ: {dt} of shape {shape} and {other} of shape {other_shape}"
        )
    if shape not in shapes:
        allowed = " or ".join(str(s) for s in shapes)
        raise _TaichiTypeError(f"ti.nw.grid.{name}: {what} must have shape {allowed}, got {shape}")
    return re, im, shape, dt


def _with_symbol(name, what, re, im, d_re, d_im, ranks):
    """An operand of one of ``ranks`` and the symbol ``d``, of one dtype and one dimension."""
    d_re, d_im, (dim,), dt = _complex(name, "d", d_re, d_im, ((2,), (3,)))
    re, im, shape, other = _complex(name, what, re, im, tuple((dim,) * rank for rank in ranks))
    if other != dt:
        raise _TaichiTypeError(f"ti.nw.grid.{name}: {what} and d mix element types {other} and {dt}")
    return re, im, d_re, d_im, len(shape), dim, dt


def _native_form(name, op, dt, native, operands):
    """The results of the generated body ``op`` where ``native`` asks for it, else None."""
    public = "ti.nw.grid." + name
    if not _native.use_native(op, dt, native, public):
        return None
    return tuple(_native.insert(op, operands, public))


def _outer(x_re, x_im, d_re, d_im, dim):
    """Rows of ``x_i d_j``."""
    re = [[_at(x_re, i) * _at(d_re, j) - _at(x_im, i) * _at(d_im, j) for j in range(dim)] for i in range(dim)]
    im = [[_at(x_re, i) * _at(d_im, j) + _at(x_im, i) * _at(d_re, j) for j in range(dim)] for i in range(dim)]
    return re, im


@_taichi_scope
@_with_native_note
def gradient_mode(x_re, x_im, d_re, d_im, *, native=False):
    """Gradient of one Fourier bin: ``x d``; returns ``(g_re, g_im)``.

    ``d`` is the symbol of :func:`derivative_symbol`, a vector of ``n`` = 2 or
    3 entries. A scalar ``x`` gives the vector ``g_j = x d_j``; a vector ``x``
    of ``n`` entries gives the ``n x n`` matrix ``g_ij = x_i d_j`` with the
    derivative in the second index.

    Error: at most ``2 eps |x| |d|`` in the Frobenius norm. Operands of other
    shapes or of mixed or other dtypes than f32 and f64 raise
    ``TaichiTypeError`` when the kernel is compiled. Inside kernels and
    ``ti.func`` only.
    """
    x_re, x_im, d_re, d_im, rank, dim, dt = _with_symbol("gradient_mode", "x", x_re, x_im, d_re, d_im, (0, 1))
    op = f"gradient_mode_{'vector' if rank else 'scalar'}_{dim}d"
    out = _native_form("gradient_mode", op, dt, native, (x_re, x_im, d_re, d_im))
    if out is not None:
        return out
    if rank == 1:
        re, im = _outer(x_re, x_im, d_re, d_im, dim)
    else:
        re = [x_re * _at(d_re, j) - x_im * _at(d_im, j) for j in range(dim)]
        im = [x_re * _at(d_im, j) + x_im * _at(d_re, j) for j in range(dim)]
    return _local(_make_matrix(re, dt)), _local(_make_matrix(im, dt))


def _dot_conj(f_re, f_im, d_re, d_im, dim):
    """``sum_a f_a conj(d_a)`` for lists or tensors of ``dim`` entries, as two locals."""
    re = _sum([t for a in range(dim) for t in (f_re[a] * _at(d_re, a), f_im[a] * _at(d_im, a))])
    im = _sum([t for a in range(dim) for t in (f_im[a] * _at(d_re, a), -(f_re[a] * _at(d_im, a)))])
    return _local(re), _local(im)


def _contract_rows(B_re, B_im, d_re, d_im, dim):
    """``v_i = sum_l B_il conj(d_l)`` as two lists of locals; ``B`` as lists of rows."""
    rows = [_dot_conj(B_re[i], B_im[i], d_re, d_im, dim) for i in range(dim)]
    return [r[0] for r in rows], [r[1] for r in rows]


def _rows(M, dim):
    return [[_at(M, i, j) for j in range(dim)] for i in range(dim)]


@_taichi_scope
@_with_native_note
def gradient_adjoint_mode(f_re, f_im, d_re, d_im, *, native=False):
    """Adjoint of :func:`gradient_mode` on one Fourier bin; returns ``(y_re, y_im)``.

    A vector ``f`` of ``n`` = 2 or 3 entries gives the scalar ``y = sum_a f_a
    conj(d_a)``; an ``n x n`` matrix gives the vector ``y_i = sum_l f_il
    conj(d_l)``. The divergence is ``-y`` where the symbol is imaginary
    (``"fourier"``, ``"central"``) and, for the other schemes, ``-y`` is the
    divergence with the mirrored difference, so ``y`` applied after the
    gradient is positive semidefinite.

    Pass the symbol ``d`` of the gradient itself. The conjugate is taken here;
    a symbol that is already conjugated gives the wrong sign.

    Error: at most ``5 eps |f| |d|``. Operands of other shapes or of mixed or
    other dtypes than f32 and f64 raise ``TaichiTypeError`` when the kernel is
    compiled. Inside kernels and ``ti.func`` only.
    """
    f_re, f_im, d_re, d_im, rank, dim, dt = _with_symbol(
        "gradient_adjoint_mode", "f", f_re, f_im, d_re, d_im, (1, 2)
    )
    op = f"gradient_adjoint_mode_{'matrix' if rank == 2 else 'vector'}_{dim}d"
    out = _native_form("gradient_adjoint_mode", op, dt, native, (f_re, f_im, d_re, d_im))
    if out is not None:
        return out
    if rank == 2:
        re, im = _contract_rows(_rows(f_re, dim), _rows(f_im, dim), d_re, d_im, dim)
        return _local(_make_matrix(re, dt)), _local(_make_matrix(im, dt))
    return _dot_conj([_at(f_re, a) for a in range(dim)], [_at(f_im, a) for a in range(dim)], d_re, d_im, dim)


def _scalar(name, what, value, dt):
    """A number as a constant, or a scalar of dtype ``dt``."""
    if isinstance(value, _numbers.Real) and not isinstance(value, bool):
        return _const(dt, float(value))
    expr = _Expr(value)
    if expr.is_tensor() or expr.element_type() != dt:
        raise _TaichiTypeError(f"ti.nw.grid.{name}: {what} must be a number or a scalar of the dtype of d, {dt}")
    return _local(expr)


@_taichi_scope
@_with_native_note
def project_gradient_mode(B_re, B_im, d_re, d_im, r, *, native=False):
    """Projection of one Fourier bin of a tensor field on gradients; returns ``(T_re, T_im)``.

    ``T_ij = r (sum_l B_il conj(d_l)) d_j`` for ``n x n`` matrices, ``n`` = 2
    or 3, with ``d`` the symbol of :func:`derivative_symbol`. With ``r = 1 /
    |d|**2`` this is the orthogonal projector on the fields ``u_i d_j``: it is
    idempotent and self-adjoint and leaves gradients unchanged. ``T`` is not
    symmetric in general, also for a symmetric ``B``.

    ``r`` is a scalar of the dtype of ``d`` or a number. ``r = 0`` gives zero
    for a finite ``B`` and any finite ``d``: the caller drops a mode this way,
    always the zero mode, where ``1 / |d|**2`` has no value. ``|d|**2`` must
    be a normal number of the dtype; in f32 that means ``|d| > 2**-63``.

    Error: at most ``6 eps r |d|**2 |B|`` in the Frobenius norm, for ``r`` as
    given. Operands of other shapes or of mixed or other dtypes than f32 and
    f64 raise ``TaichiTypeError`` when the kernel is compiled. Inside kernels
    and ``ti.func`` only.
    """
    name = "project_gradient_mode"
    B_re, B_im, d_re, d_im, _, dim, dt = _with_symbol(name, "B", B_re, B_im, d_re, d_im, (2,))
    r = _scalar(name, "r", r, dt)
    out = _native_form(name, f"{name}_{dim}d", dt, native, (B_re, B_im, d_re, d_im, r))
    if out is not None:
        return out
    v_re, v_im = _contract_rows(_rows(B_re, dim), _rows(B_im, dim), d_re, d_im, dim)
    w_re = _local(_make_matrix([r * v for v in v_re], dt))
    w_im = _local(_make_matrix([r * v for v in v_im], dt))
    re, im = _outer(w_re, w_im, d_re, d_im, dim)
    return _local(_make_matrix(re, dt)), _local(_make_matrix(im, dt))


@_taichi_scope
@_with_native_note
def project_sym_gradient_mode(B_re, B_im, d_re, d_im, r, *, native=False):
    """Projection of one Fourier bin of a tensor field on symmetric gradients; returns ``(T_re, T_im)``.

    With ``v_i = sum_l sym(B)_il conj(d_l)`` and ``u = 2 r v - r**2 d (sum_i
    conj(d_i) v_i)``, ``T = sym(u_i d_j)``, for ``n x n`` matrices, ``n`` = 2
    or 3, and ``d`` the symbol of :func:`derivative_symbol`. With ``r = 1 /
    |d|**2`` this is the orthogonal projector on the fields ``(u_i d_j + u_j
    d_i) / 2``: it is idempotent and self-adjoint and leaves symmetric
    gradients unchanged. ``B`` need not be symmetric; its antisymmetric part
    gives nothing. ``T`` is exactly symmetric.

    ``r`` is as in :func:`project_gradient_mode`: ``r = 0`` drops the mode.
    In the order written no ``r**2`` is formed, so ``r`` may be as large as
    ``1 / |d|**2`` gets for a normal ``|d|**2``.

    Error: at most ``32 eps |B|`` in the Frobenius norm, for ``r |d|**2 = 1``
    up to rounding. Operands of other shapes or of mixed or other dtypes than
    f32 and f64 raise ``TaichiTypeError`` when the kernel is compiled. Inside
    kernels and ``ti.func`` only.
    """
    name = "project_sym_gradient_mode"
    B_re, B_im, d_re, d_im, _, dim, dt = _with_symbol(name, "B", B_re, B_im, d_re, d_im, (2,))
    r = _scalar(name, "r", r, dt)
    out = _native_form(name, f"{name}_{dim}d", dt, native, (B_re, B_im, d_re, d_im, r))
    if out is not None:
        return out
    half, two = _const(dt, 0.5), _const(dt, 2.0)

    def symmetric(rows):
        out = [[None] * dim for _ in range(dim)]
        for i in range(dim):
            for j in range(i, dim):
                out[i][j] = out[j][i] = _local(rows[i][j] if i == j else half * (rows[i][j] + rows[j][i]))
        return out

    v_re, v_im = _contract_rows(symmetric(_rows(B_re, dim)), symmetric(_rows(B_im, dim)), d_re, d_im, dim)
    w_re, w_im = [_local(r * v) for v in v_re], [_local(r * v) for v in v_im]
    q_re, q_im = _dot_conj(w_re, w_im, d_re, d_im, dim)
    q_re, q_im = _local(r * q_re), _local(r * q_im)
    u_re = [two * w_re[i] - (_at(d_re, i) * q_re - _at(d_im, i) * q_im) for i in range(dim)]
    u_im = [two * w_im[i] - (_at(d_re, i) * q_im + _at(d_im, i) * q_re) for i in range(dim)]
    u_re, u_im = _local(_make_matrix(u_re, dt)), _local(_make_matrix(u_im, dt))
    re, im = _outer(u_re, u_im, d_re, d_im, dim)
    return _local(_make_matrix(symmetric(re), dt)), _local(_make_matrix(symmetric(im), dt))
