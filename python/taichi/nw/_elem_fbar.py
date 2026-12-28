"""Current-volume averaging of nodal gradients."""

import taichi as ti
from taichi.lang.util import taichi_scope
from taichi.nw import tensors


def _product(X, Y, dt):
    # X @ Y with the operations of Taichi in their order. Every sum starts from the product of the
    # two first entries times zero, which is NaN where that is not finite.
    from taichi.nw import elements as el

    (n, m), (_, d) = X.get_shape(), Y.get_shape()
    start = el._local(el._at(X, 0, 0) * el._at(Y, 0, 0) * 0)
    entry = lambda i, j: el._sum([start] + [el._at(X, i, k) * el._at(Y, k, j) for k in range(m)])
    rows = [[entry(i, j) for j in range(d)] for i in range(n)]
    return el._local(el._make_matrix(rows, dt))


@taichi_scope
def fbar_deformation(U, dN_dxi, Jinv, *, native=False):
    """``(adj F, det F)`` for ``F = I + (U - U[0])^T dN_dxi Jinv``, as one formula or its native body."""
    from taichi.nw import elements as el

    n, dt = U.get_shape()[0], U.element_type()
    results = el._nodal_results("fbar_dilatation", n, (3, 3), dt, native, (U, dN_dxi, Jinv), "fbar_deformation")
    if results is not None:
        return tuple(results)
    G = el._local(el.element_pullback_grad(U, dN_dxi, Jinv))
    one = el._c(dt, 1.0)
    # Taichi removes the addition of the zeros of the identity.
    rows = [[one + el._at(G, i, j) if i == j else el._at(G, i, j) for j in range(3)] for i in range(3)]
    F = el._local(el._make_matrix(rows, dt))
    # adj(F) = det(F) F^-1. Reuse its first row for the determinant.
    cof = el._local(tensors.cofactor(F))
    adj = el._local(el._make_matrix([[el._at(cof, j, i) for j in range(3)] for i in range(3)], dt))
    return adj, el._local(el._sum([el._at(adj, 0, k) * el._at(F, k, 0) for k in range(3)]))


@taichi_scope
def fbar_gradient(dN_dxi, Jinv, adj, weight, *, native=False):
    """The term ``weight dN_dxi (Jinv adj)`` of one point, as one formula or its native body.

    The caller adds it with ``+=``: the loop over the points can run in parallel, and only that is atomic.
    """
    from taichi.nw import elements as el

    n, dt = dN_dxi.get_shape()[0], dN_dxi.element_type()
    operands = (dN_dxi, Jinv, adj, weight)
    results = el._nodal_results("fbar_dilatation", n, (3, 3), dt, native, operands, "fbar_gradient")
    if results is not None:
        return results[0]
    # Combine the two 3x3 factors before applying them to dN_dxi.
    term = _product(dN_dxi, _product(Jinv, adj, dt), dt)
    return el._make_matrix([[weight * el._at(term, a, j) for j in range(3)] for a in range(n)], dt)


@ti.func
def fbar_dilatation(X, U, derivatives: ti.template(), weights: ti.template(), native: ti.template() = False):
    """Return Jbar, d(log Jbar)/dU and status for reference positions and displacements.

    Pass one n-by-3 derivative matrix and scalar weight per point.
    One centroid sample gives the centroid rule. The pull-back uses an
    implied first derivative row, while the gradient uses the stored row.
    Supply rows summing to zero. Discard values on failure. The status is
    that of the failing point with the lowest index, also where the loop over
    the points runs in parallel (a call at the top level of a kernel); a
    failing point adds nothing to the sums. At most 33,554,431 points.
    STATUS_INVERTED covers either orientation reversal. Nonfinite det F gives
    STATUS_NONFINITE.

    ``native`` is as in ``element_pullback_map``: True takes the native
    bodies of that map and of the two other steps of a point, for 4, 8, 10
    or 20 nodes. The loop over the points and its status tests stay in the
    kernel. With ``fast_math`` the two forms can differ in two cases. The
    map does not read row 0 of a derivative matrix, so a NaN or infinite
    entry [0, 0] can pass with STATUS_OK: the native form then returns NaN
    gradients for every node, the inline form for node 0 only. Where det F
    is zero to rounding, the status can differ.
    """
    ti.nw.elements._require_table(
        ti.static(X.get_shape() == U.get_shape() and X.m == 3 and X.n in (4, 8, 10, 20)), "fbar_dilatation"
    )
    ti.nw.elements._require_table(
        ti.static(X.element_type() in (ti.f32, ti.f64) and U.element_type() == X.element_type()), "fbar_dilatation"
    )
    ti.nw.elements._require_table(
        ti.static(ti.nw.elements._table_matches(derivatives, 1, X.element_type(), (X.n, 3))), "fbar_dilatation"
    )
    ti.nw.elements._require_table(
        ti.static(ti.nw.elements._table_matches(weights, 1, X.element_type())), "fbar_dilatation"
    )
    if ti.static(not ti.nw.elements._dynamic_tables(derivatives, weights)):
        ti.nw.elements._require_table(
            ti.static(weights.shape == derivatives.shape), "fbar_dilatation"
        )
    volume = ti.cast(0, X.element_type())
    current = volume
    gradient = ti.Matrix.zero(X.element_type(), X.n, 3)
    # At the top level of a kernel the loop is parallel, so the points write to these variables with
    # atomic operations only. ``failure`` is 0 or the largest (points - q) * 64 + code of the failing
    # points: the lowest q decides. Codes are below 64, so an i32 key allows 2^25 - 1 points.
    failure = 0
    points = weights.shape[0]
    for q in range(points):
        rank = (points - q) * 64
        d = derivatives[q]
        jac, inv, code = ti.nw.elements.element_pullback_map(X, d, native=native)
        # Skip only after a failure at a lower q: this point cannot replace it, whatever the timing.
        if failure < rank:
            if code == ti.nw.elements.STATUS_OK:
                adj, J = fbar_deformation(U, d, inv, native=native)
                if ti.nw.elements._not_finite(J):
                    code = ti.nw.elements.STATUS_NONFINITE
                elif J > 0:
                    w = weights[q] * jac
                    volume += w
                    current += w * J
                    gradient += fbar_gradient(d, inv, adj, w, native=native)
                elif J < 0:
                    code = ti.nw.elements.STATUS_INVERTED
                else:
                    code = ti.nw.elements.STATUS_SINGULAR
            if code != ti.nw.elements.STATUS_OK:
                ti.atomic_max(failure, rank + code)
    status = failure & 63
    mean = ti.cast(0, X.element_type())
    if status == ti.nw.elements.STATUS_OK:
        if volume > 0 and current > 0:
            mean = current / volume
            gradient = gradient / current
        else:
            status = ti.nw.elements.STATUS_SINGULAR
    return mean, gradient, status
