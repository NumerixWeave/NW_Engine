# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Smallest eigenpair of a small symmetric matrix through its tridiagonal form.

Householder reflections reduce H to a tridiagonal T, Laguerre's iteration
finds the smallest eigenvalue of T, a twisted factorization gives its vector
and the reflections carry it back.
"""

from taichi.lang import ops
from taichi.lang.exception import TaichiTypeError
from taichi.lang.impl import static
from taichi.lang.kernel_impl import func
from taichi.lang.matrix import Matrix, Vector
from taichi.nw import _native, solvers as s
from taichi.nw._anderson_ls import _active, _matrix
from taichi.nw.tensors import _safe_ratio
from taichi.types.annotations import template
from taichi.types.primitive_types import f32, i32


def _epsilon(dt):
    return 2.0**-23 if dt == f32 else 2.0**-52


@func
def _smallest(H, size, tol, limit, n: template(), dt: template()):
    zero = ops.cast(0, dt)
    one = ops.cast(1, dt)
    order = ops.cast(n, dt)
    eps = ops.cast(static(_epsilon(dt)), dt)
    scale = zero
    status = s.STATUS_OK
    if size < 1 or size > n or tol < zero or limit < 0:
        status = s.STATUS_OUTSIDE_BOUNDS
    if not s._finite(tol, dt):
        status = s.STATUS_NONFINITE
    A = Matrix.zero(dt, n, n)
    for i in static(range(n)):
        for j in static(range(i + 1)):
            if i < size:
                a = H[i, j]
                if not s._finite(a, dt):
                    status = s.STATUS_NONFINITE
                scale = ops.max(scale, abs(a))
                A[i, j] = a
    if scale > zero:
        for i in static(range(n)):
            for j in static(range(i + 1)):
                A[i, j] = _safe_ratio(A[i, j], scale, dt)
    original = A
    v = Vector.zero(dt, n)
    value = zero
    if status == s.STATUS_OK:
        # An inactive row stays uncoupled, with an eigenvalue above the others.
        for i in static(range(n)):
            if i >= size:
                A[i, i] = 2 * order

        # T has the diagonal of A and off. Column k of A keeps the reflection
        # vector of step k below the diagonal, beta[k] its factor. Only the
        # lower triangle is read. A coupling of at most eps is dropped, an
        # error of that size. The squared length of a kept one is far from
        # underflow, and no reciprocal below overflows.
        off = Vector.zero(dt, n)
        beta = Vector.zero(dt, n)
        for k in static(range(n - 1)):
            off[k] = A[k + 1, k]
            if static(k < n - 2):
                tail = zero
                for i in static(range(k + 2, n)):
                    tail += A[i, k] * A[i, k]
                if tail > eps * eps:
                    head = A[k + 1, k]
                    length = ops.sqrt(head * head + tail)
                    b = one / (length * (length + abs(head)))
                    off[k] = ops.select(head > zero, -length, length)
                    beta[k] = b
                    A[k + 1, k] = head - off[k]
                    w = Vector.zero(dt, n)
                    dot = zero
                    for i in static(range(k + 1, n)):
                        row = zero
                        for j in static(range(k + 1, n)):
                            if static(j <= i):
                                row += A[i, j] * A[j, k]
                            else:
                                row += A[j, i] * A[j, k]
                        w[i] = b * row
                        dot += w[i] * A[i, k]
                    half = dot * b / ops.cast(2, dt)
                    for i in static(range(k + 1, n)):
                        w[i] -= half * A[i, k]
                    for i in static(range(k + 1, n)):
                        for j in static(range(k + 1, i + 1)):
                            A[i, j] -= A[i, k] * w[j] + w[i] * A[j, k]

        for i in static(range(n - 1)):
            if abs(off[i]) <= eps:
                off[i] = zero

        # Gershgorin bounds: x below the eigenvalues, top above the active ones.
        radius = abs(off[0])
        x = A[0, 0] - radius
        top = A[0, 0] + radius
        for i in static(range(1, n)):
            radius = abs(off[i - 1]) + abs(off[i])
            x = ops.min(x, A[i, i] - radius)
            if i < size:
                top = ops.max(top, A[i, i] + radius)
        shift = 4 * eps * ops.max(one, ops.max(top, -x))
        # With t1 and t2 the sums of 1/(e - x) and 1/(e - x)**2 over the
        # eigenvalues e, the smallest e lies in [x + step, x + t1/t2]. Laguerre's
        # step from below never passes it, so no safeguard is needed.
        width = ops.max(tol, 4 * eps)
        steps = 0
        running = 1
        while running:
            # q is pivot i of T - x, r and c are its first and second
            # derivative divided by it. No pivot is below the smallest e - x.
            q = A[0, 0] - x
            low = q
            inv = one / ops.select(q > eps, q, one)
            r = -inv
            c = zero
            t1 = inv
            t2 = inv * inv
            for i in static(range(1, n)):
                u = off[i - 1] * inv * off[i - 1]
                q = A[i, i] - x - u
                low = ops.min(low, q)
                inv = one / ops.select(q > eps, q, one)
                c = u * (c - 2 * r * r) * inv
                r = (u * r - one) * inv
                t1 -= r
                t2 += r * r - c
            if low <= eps:
                # The smallest eigenvalue is at most x + eps.
                running = 0
            else:
                step = order / (t1 + ops.sqrt((order - one) * ops.max(order * t2 - t1 * t1, zero)))
                if t1 - step * t2 <= width * t2 or x + step == x:
                    x += step
                    running = 0
                elif steps >= limit:
                    status = s.STATUS_ITERATION_LIMIT
                    running = 0
                else:
                    x += step
                    steps += 1

        # Factor T - x from both ends, with x below the eigenvalue by more than
        # the rounding of x and of the pivots, which grows with the norm of T.
        # T - x is then positive definite: all pivots are positive, the smallest
        # twisted pivot g is of the size of the shift, and no component of the
        # vector from its row exceeds the one in that row. down and up hold
        # reciprocal pivots; the floor is a safeguard.
        x -= shift
        down = Vector.zero(dt, n)
        up = Vector.zero(dt, n)
        front = Vector.zero(dt, n)
        q = A[0, 0] - x
        for i in static(range(n)):
            if static(i > 0):
                q = A[i, i] - x - off[i - 1] * down[i - 1] * off[i - 1]
            front[i] = q
            down[i] = one / ops.max(q, eps)
        # Every g of an active row is below 3 n.
        best = 3 * order
        twist = 0
        u = zero
        for m in static(range(n)):
            i = static(n - 1 - m)
            g = abs(front[i] - u)
            if i < size and g < best:
                best = g
                twist = i
            if static(i > 0):
                up[i] = one / ops.max(A[i, i] - x - u, eps)
                u = off[i - 1] * up[i] * off[i - 1]
        for i in static(range(n)):
            if i == twist:
                v[i] = one
        for i in static(range(1, n)):
            if i > twist:
                v[i] = -off[i - 1] * up[i] * v[i - 1]
        for m in static(range(n - 1)):
            if n - 2 - m < twist:
                v[n - 2 - m] = -off[n - 2 - m] * down[n - 2 - m] * v[n - 1 - m]
        # A step of inverse iteration with the factors from the top removes
        # what the shift left of the other vectors.
        for i in static(range(1, n)):
            v[i] -= off[i - 1] * down[i - 1] * v[i - 1]
        v[n - 1] *= down[n - 1]
        for m in static(range(n - 1)):
            v[n - 2 - m] = (v[n - 2 - m] - off[n - 2 - m] * v[n - 1 - m]) * down[n - 2 - m]

        for m in static(range(n - 2)):
            k = static(n - 3 - m)
            dot = zero
            for i in static(range(k + 1, n)):
                dot += A[i, k] * v[i]
            dot *= beta[k]
            for i in static(range(k + 1, n)):
                v[i] -= dot * A[i, k]
        length = v.norm(zero)
        v = v * (one / length)
        # The Rayleigh quotient with H itself removes the rounding of T.
        for i in static(range(n)):
            if i < size:
                row = zero
                for j in static(range(i)):
                    row += original[i, j] * v[j]
                value += v[i] * (2 * row + original[i, i] * v[i])
        value *= scale
        if not (s._finite(value, dt) and s._finite(length, dt)):
            status = s.STATUS_NONFINITE
            v = Vector.zero(dt, n)
            value = zero
    return v, value, status


def min_curvature_dir(H, active_n, tol, max_iter):
    """Return (unit direction, Rayleigh quotient, status) for symmetric H.

    Read the lower triangle of the leading active_n block (1..N, N <= 9,
    f32/f64). Ties admit any minimizing direction. The inactive tail is zero.
    NONFINITE (also for a quotient beyond the range of the type, or so close
    to its end that rounding passes it) and OUTSIDE_BOUNDS return zeros. STATUS_OK
    states that the smallest eigenvalue was enclosed in an interval of at most
    ``tol`` times the largest magnitude of the block, or of four machine
    epsilons if that is more. ``max_iter`` limits the
    Laguerre steps: two to nine for separated eigenvalues. The most measured
    on random and special matrices of order up to 9, for clusters of
    n - 1, are 50 in f64 and 21 in f32, so pass 64. On ITERATION_LIMIT the
    vector belongs to the lower end of the last interval.

    Errors are absolute. With ``tol`` of one epsilon those of the quotient
    and the residual of the vector are a few epsilons of the largest entry,
    at most 28 in the same measurement, most for matrices of order 9 with all
    entries of equal size. Couplings below one epsilon of
    that entry count as zero. An eigenvalue far below the largest entry has
    no relative accuracy, and its direction none if others are equally small.
    Entries and quotients below the smallest normal number have the precision
    of the type there: none where it is flushed to zero, as f32 on CUDA.
    """
    matrix, n, dt = _matrix("min_curvature_dir", H)
    _native.check_native_context("ti.nw.solvers.min_curvature_dir")
    size = _active("min_curvature_dir", active_n, n)
    if isinstance(active_n, bool) or size.is_tensor() or size.element_type() != i32:
        raise TaichiTypeError("min_curvature_dir: active_n must be an i32 scalar")
    threshold = s._real_operand("tol", tol, dt, 0, owner="min_curvature_dir")
    limit = s._count_operand("max_iter", max_iter, "min_curvature_dir")
    return _smallest(matrix, size, threshold, limit, n, dt)


@func
def _jacobi(H, size, tol, limit, n: template(), dt: template()):
    zero = ops.cast(0, dt)
    one = ops.cast(1, dt)
    scale = zero
    status = s.STATUS_OK
    if size < 1 or size > n or tol < zero or limit < 0:
        status = s.STATUS_OUTSIDE_BOUNDS
    if not s._finite(tol, dt):
        status = s.STATUS_NONFINITE
    A = Matrix.zero(dt, n, n)
    Q = Matrix.identity(dt, n)
    for i in static(range(n)):
        for j in static(range(i + 1)):
            if i < size:
                a = H[i, j]
                if not s._finite(a, dt):
                    status = s.STATUS_NONFINITE
                scale = ops.max(scale, abs(a))
                A[i, j] = a
    if scale > zero:
        for i in static(range(n)):
            for j in static(range(i + 1)):
                A[i, j] = _safe_ratio(A[i, j], scale, dt)
                if static(i != j):
                    A[j, i] = A[i, j]
    original = A
    sweeps = 0
    running = 1
    while running and status == s.STATUS_OK:
        peak = zero
        for p in static(range(n)):
            for q in static(range(p + 1, n)):
                peak = ops.max(peak, abs(A[p, q]))
        if peak <= tol:
            running = 0
        elif sweeps >= limit:
            status = s.STATUS_ITERATION_LIMIT
        else:
            for p in static(range(n)):
                for q in static(range(p + 1, n)):
                    b = A[p, q]
                    if abs(b) > tol:
                        d = (A[q, q] - A[p, p]) / ops.cast(2, dt)
                        # Block scaling bounds the pair above. Only tiny pairs
                        # risk underflow when squared, even in f32.
                        scaled = b
                        mag = ops.max(abs(d), abs(b))
                        if mag < ops.cast(2.0**-60, dt):
                            d = d / mag
                            scaled = b / mag
                        r = ops.sqrt(d*d + scaled*scaled)
                        t = scaled / (d + ops.select(d < zero, -r, r))
                        c = one / ops.sqrt(one + t*t)
                        sn = t*c
                        A[p, p] -= t*b
                        A[q, q] += t*b
                        A[p, q] = zero
                        A[q, p] = zero
                        for k in static(range(n)):
                            if static(k != p and k != q):
                                u, w = A[k, p], A[k, q]
                                A[k, p] = c*u - sn*w
                                A[k, q] = sn*u + c*w
                                A[p, k] = A[k, p]
                                A[q, k] = A[k, q]
                            u, w = Q[k, p], Q[k, q]
                            Q[k, p] = c*u - sn*w
                            Q[k, q] = sn*u + c*w
            sweeps += 1
    v = Vector.zero(dt, n)
    best = A[0, 0]
    for i in static(range(n)):
        if i < size and A[i, i] <= best:
            best = A[i, i]
            for j in static(range(n)):
                v[j] = Q[j, i]
    value = zero
    if status == s.STATUS_OK or status == s.STATUS_ITERATION_LIMIT:
        v = v * (one / v.norm(zero))
        value = v.dot(original @ v) * scale
        if not s._finite(value, dt):
            status = s.STATUS_NONFINITE
    if status != s.STATUS_OK and status != s.STATUS_ITERATION_LIMIT:
        v = Vector.zero(dt, n)
        value = zero
    return v, value, status


def _jacobi_dir(H, active_n, tol, max_iter):
    """Keep the trust-region solver's sweep budget and stopping rule."""
    matrix, n, dt = _matrix("min_curvature_dir", H)
    # Enforce the architecture and AD restrictions for the inline body.
    _native.check_native_context("ti.nw.solvers.min_curvature_dir")
    size = _active("min_curvature_dir", active_n, n)
    if isinstance(active_n, bool) or size.is_tensor() or size.element_type() != i32:
        raise TaichiTypeError("min_curvature_dir: active_n must be an i32 scalar")
    threshold = s._real_operand("tol", tol, dt, 0, owner="min_curvature_dir")
    limit = s._count_operand("max_iter", max_iter, "min_curvature_dir")
    return _jacobi(matrix, size, threshold, limit, n, dt)
