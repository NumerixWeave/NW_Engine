"""Corner-based dilatational length."""

import taichi as ti
from taichi.lang.util import taichi_scope as _taichi_scope
from taichi.nw._status import STATUS_OK, STATUS_SINGULAR

_HEX = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
_TET = ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))


@_taichi_scope
def _hex_volume(X):
    """Signed volume of the trilinear hexahedron on eight corners in VTK order.

    A sum of three triple products (J. Grandy, UCRL-ID-128886, 1997), equal to
    the integral of the Jacobian determinant for warped faces too, and so to
    its 2 x 2 x 2 Gauss sum. The twelfth goes into the first factors, so an
    element whose volume overflows here is of about the size at which the Gauss sum
    overflowed. The products cancel in thin elements as those of the
    determinants do.
    """
    from taichi.nw import elements as el

    dt = X.element_type()

    def edge(a, b):
        return [el._local(el._at(X, a, i) - el._at(X, b, i)) for i in range(3)]

    def plus(u, v):
        return [el._local(x + y) for x, y in zip(u, v)]

    def triple(u, v, w):
        return u[0]*(v[1]*w[2] - v[2]*w[1]) + u[1]*(v[2]*w[0] - v[0]*w[2]) + u[2]*(v[0]*w[1] - v[1]*w[0])

    first, second = ([el._local(x * el._c(dt, 1 / 12)) for x in edge(*pair)] for pair in ((6, 1), (7, 0)))
    d63, d20, d50, d64 = (edge(*pair) for pair in ((6, 3), (2, 0), (5, 0), (6, 4)))
    volume = el._local(triple(plus(first, second), d63, d20))
    volume = el._local(volume + triple(second, plus(d63, d50), d64))
    return el._local(volume + triple(first, d50, plus(d64, d20)))


@ti.func
def corner_dilatational_length(X, derivatives: ti.template(), quadratic: ti.template() = False):
    """Return a length for a stable-time-step estimate and a status.

    Only the VTK-ordered corner nodes are read. The length is |V|/A_max
    for hexahedra and 3|V|/A_max for tetrahedra, where A_max is the
    largest face area. Supply eight HEX8 Gauss derivative matrices or
    one TET4 derivative matrix. The volume of a hexahedron is the closed
    form of that Gauss sum: its matrices are checked for shape and dtype
    but not read. Zero volume or zero maximum face area gives zero and
    STATUS_SINGULAR, as does a nonfinite volume of a hexahedron. An element
    that is flat only up to rounding gives a length of rounding size or
    STATUS_SINGULAR.

    The static flag ``quadratic=True`` halves the length. This is exact
    only for straight edges with mid-side nodes at the edge midpoints.
    Curved edges or displaced mid-side nodes can make the true critical
    length smaller. The function cannot detect this from the corners.
    The returned length is not a bound.
    """
    ti.nw.elements._require_table(
        ti.static(X.n in (4, 8) and X.m == 3 and X.element_type() in (ti.f32, ti.f64)), "corner_dilatational_length"
    )
    ti.nw.elements._require_table(ti.static(isinstance(quadratic, bool)), "corner_dilatational_length")
    brick = ti.static(X.n == 8)
    count = ti.static(4 + 4 * brick)
    ti.nw.elements._require_table(
        ti.static(ti.nw.elements._table_matches(derivatives, 1, X.element_type(), (count, 3))), "corner_dilatational_length"
    )
    if ti.static(not ti.nw.elements._dynamic_tables(derivatives)):
        ti.nw.elements._require_table(
            ti.static(derivatives.shape == (1 + 7 * brick,)), "corner_dilatational_length"
        )
    vol = ti.cast(0, X.element_type())
    largest = vol
    if ti.static(brick):
        volume = _hex_volume(X)
        if not ti.nw.elements._not_finite(volume):
            vol = volume
    else:
        for q in range(derivatives.shape[0]):
            J = ti.Matrix.zero(X.element_type(), 3, 3)
            d = derivatives[q]
            for a in ti.static(range(1, count)):
                J += (X[a, :] - X[0, :]).outer_product(d[a, :])
            vol += J.determinant()
    for f in ti.static((_TET, _HEX)[brick]):
        u = X[f[2], :] - X[f[0], :]
        v = X[f[1], :] - X[f[0], :]
        if ti.static(brick):
            v = X[f[3], :] - X[f[1], :]
        largest = ti.max(largest, u.cross(v).norm_sqr())
    largest = ti.sqrt(largest)
    # Cross norms are twice the area. The tet determinant is six volumes.
    length = ti.cast(0, X.element_type())
    status = STATUS_SINGULAR
    if largest > 0 and ti.abs(vol) > 0:
        length = ti.abs(vol) / largest
        if ti.static(brick):
            length *= 2
        if ti.static(quadratic):
            length /= 2
        status = STATUS_OK
    return length, status
