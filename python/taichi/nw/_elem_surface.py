"""Face geometry, cohesive action and node-incidence mass products."""

import functools

import taichi as ti
from taichi.lang import impl
from taichi.lang.exception import TaichiSyntaxError
from taichi.nw import tensors as t
from taichi.nw._status import STATUS_NONFINITE, STATUS_OK, STATUS_SINGULAR
from taichi.nw.tensors import _at as at
from taichi.nw.tensors import _make_matrix as matrix


# Node counts of the faces, with the names of their native bodies.
_FACES = {3: "tri3", 4: "quad4", 6: "tri6", 8: "quad8"}


def _face_operation(function):
    """A builder with a ``native`` keyword that raises outside a kernel as a ``ti.func`` does."""
    function = t._with_native_note(function)

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        if not impl.inside_kernel():
            raise TaichiSyntaxError("Taichi functions cannot be called from Python-scope.")
        return function(*args, **kwargs)

    return wrapped


def _tensor(value):
    """``value`` in a fresh local, its shape and its element type."""
    expr = t._Expr(value)
    shape = tuple(expr.get_shape()) if expr.is_tensor() else ()
    return t._local(expr), shape, expr.element_type()


def _native_form(name, nodes, dt, native, operands):
    # The results of the native body for this face, or None where the inline form is asked for.
    op, public = f"{name}_{_FACES[nodes]}", f"ti.nw.elements.{name}"
    if t._native.use_native(op, dt, native, public):
        return tuple(t._native.insert(op, operands, public))
    return None


def _norm(entries):
    return t._local(t._ops.sqrt(t._sum([x * x for x in entries])))


def _cross(a, b):
    return [t._local(a[i] * b[j] - a[j] * b[i]) for i, j in ((1, 2), (2, 0), (0, 1))]


def _transform(M, v):
    # The matrix product M @ v of Taichi for lists of entries, with its starting value: under
    # precise math a nonfinite M[0][0] or v[0] reaches every entry through it.
    start = t._local(M[0][0] * v[0] * 0)
    return [t._local(t._sum([start] + [x * y for x, y in zip(row, v)])) for row in M]


@_face_operation
def surface_frame(X, dN, *, native=False):
    """Return normal-first row frame, area density and status at a face point.

    X holds face or midsurface positions. A collapsed tangent pair gives
    a zero frame and STATUS_SINGULAR. Nonfinite norms give STATUS_NONFINITE.
    The status is an i32. The positions are taken relative to node 0. With
    ``fast_math`` the inline form drops the zero term of node 0, so a
    nonfinite ``dN[0]`` does not reach its result, while a native body still
    reports STATUS_NONFINITE.
    """
    X, shape, dt = _tensor(X)
    dN, table, other = _tensor(dN)
    require = ti.nw.elements._require_table
    require(len(shape) == 2 and shape[0] in _FACES and shape[1] == 3 and table == (shape[0], 2), "surface_frame")
    require(dt in t._FLOAT_DTYPES and other == dt, "surface_frame")
    nodes = shape[0]
    out = _native_form("surface_frame", nodes, dt, native, (X, dN))
    if out is not None:
        return out
    dx = [[t._local(at(X, k, j) - at(X, 0, j)) for j in range(3)] for k in range(nodes)]
    a, b = [
        [t._local(t._sum([at(dN, k, d) * dx[k][j] for k in range(nodes)])) for j in range(3)] for d in range(2)
    ]
    cross = _cross(a, b)
    area, length = _norm(cross), _norm(a)
    zero, one = t._const(dt, 0.0), t._const(dt, 1.0)
    unread = t._nonfinite_scalar(area, dt) | t._nonfinite_scalar(length, dt)
    status = _status(unread, (area > zero) & (length > zero))
    valid = t._local(status == STATUS_OK)
    # A failure divides by one: no infinite or undefined quotient is formed.
    area_or_one, length_or_one = [t._local(t._ops.select(valid, x, one)) for x in (area, length)]
    normal = [t._local(x / area_or_one) for x in cross]
    tangent = [t._local(x / length_or_one) for x in a]
    rows = [normal, tangent, _cross(normal, tangent)]
    R = t._local(matrix([[t._ops.select(valid, x, zero) for x in row] for row in rows], dt))
    return R, area, status


def _status(nonfinite, regular):
    # STATUS_NONFINITE before STATUS_OK, and STATUS_SINGULAR for what is neither.
    code = [t._Expr(value, dtype=t._primitive_types.i32) for value in (STATUS_NONFINITE, STATUS_OK, STATUS_SINGULAR)]
    return t._local(t._ops.select(nonfinite, code[0], t._ops.select(regular, code[1], code[2])))


def _face_operands(bottom, top, N, operator):
    # The operands in fresh locals, the number of nodes and the element type.
    values = [_tensor(value) for value in (bottom, top, N, operator)]
    shapes, dtypes = [shape for _, shape, _ in values], [dtype for _, _, dtype in values]
    require = ti.nw.elements._require_table
    shape = shapes[0]
    require(len(shape) == 2 and shape[0] in _FACES and shape[1] == 3 and shapes[1] == shape, "face jump")
    require(shapes[2] == (shape[0],) and shapes[3] == (3, 3), "face jump")
    require(dtypes[2] in t._FLOAT_DTYPES and all(dtype == dtypes[2] for dtype in dtypes), "face jump")
    return tuple(value for value, _, _ in values), shape[0], dtypes[2]


def _transformed_jump(bottom, top, N, operator, nodes):
    # operator @ ((top - bottom)^T @ N) as three locals.
    difference = [[t._local(at(top, a, i) - at(bottom, a, i)) for a in range(nodes)] for i in range(3)]
    jump = _transform(difference, [at(N, a) for a in range(nodes)])
    return _transform([[at(operator, i, j) for j in range(3)] for i in range(3)], jump)


@_face_operation
def face_tangent_action(bottom, top, N, C, *, native=False):
    """Return top forces N outer (C @ jump) for a weighted global tangent.

    Bottom forces are their negatives. C need not be symmetric. A nonfinite
    ``C[0, 0]``, or an overflow of its product with the first component of
    the jump, makes every column of the result NaN. With ``fast_math`` the
    inline form drops the product with zero that carries it to the second and
    third column, and a native body keeps it.
    """
    operands, nodes, dt = _face_operands(bottom, top, N, C)
    out = _native_form("face_tangent_action", nodes, dt, native, operands)
    if out is not None:
        return out[0]
    traction = _transformed_jump(*operands, nodes)
    N = operands[2]
    return t._local(matrix([[at(N, a) * traction[i] for i in range(3)] for a in range(nodes)], dt))


@_face_operation
def face_local_jump(bottom, top, N, R, *, native=False):
    """Return local jump, unit sliding direction and direction status.

    R is a regular normal-first row frame. Zero sliding gives zero
    direction and STATUS_SINGULAR. The jump remains valid. A nonfinite
    sliding norm gives STATUS_NONFINITE. The status is an i32. A nonfinite
    ``R[0, 0]``, or an overflow of its product with the first component of
    the global jump, reaches the sliding components, and so the status, only
    through a product with zero that the inline form drops with ``fast_math``
    and a native body keeps.
    """
    operands, nodes, dt = _face_operands(bottom, top, N, R)
    out = _native_form("face_local_jump", nodes, dt, native, operands)
    if out is not None:
        return out
    local = _transformed_jump(*operands, nodes)
    sliding = local[1:]
    length = _norm(sliding)
    status = _status(t._nonfinite_scalar(length, dt), length > t._const(dt, 0.0))
    valid = t._local(status == STATUS_OK)
    length_or_one = t._local(t._ops.select(valid, length, t._const(dt, 1.0)))
    direction = [t._ops.select(valid, t._local(x / length_or_one), x) for x in sliding]
    return t._local(matrix(local, dt)), t._local(matrix(direction, dt)), status


@ti.func
def face_mass_apply(i, x: ti.template(), ptr: ti.template(), face: ti.template(), slot: ti.template(),
                    conn: ti.template(), N: ti.template(), weights: ti.template()):
    """Gather scalar row i from node-to-face CSR. Empty rows give zero.

    face and slot identify each incidence, conn[f,a] indexes x, N[q,a]
    interpolates it and weights[f,q] includes area. Output must not alias x.
    """
    ti.nw.elements._require_table(
        ti.static(ti.nw.elements._table_dtype(x) in (ti.f32, ti.f64)), "face_mass_apply"
    )
    ti.nw.elements._require_table(
        ti.static(ti.nw.elements._table_matches(x, 1, ti.nw.elements._table_dtype(x))), "face_mass_apply"
    )
    ti.nw.elements._require_table(
        ti.static(ti.nw.elements._table_matches(N, 2, ti.nw.elements._table_dtype(x))), "face_mass_apply"
    )
    ti.nw.elements._require_table(
        ti.static(ti.nw.elements._table_matches(weights, 2, ti.nw.elements._table_dtype(x))), "face_mass_apply"
    )
    ti.nw.elements._require_table(
        ti.static(ti.nw.elements._indices(ptr, face, 1)), "face_mass_apply"
    )
    ti.nw.elements._require_table(
        ti.static(ti.nw.elements._indices(slot, conn, 2)), "face_mass_apply"
    )
    if ti.static(not ti.nw.elements._dynamic_tables(x, ptr, face, slot, conn, N, weights)):
        ti.nw.elements._require_table(
            ti.static(slot.shape == face.shape and ptr.shape == (x.shape[0] + 1,)), "face_mass_apply"
        )
        ti.nw.elements._require_table(
            ti.static(conn.shape[1] == N.shape[1] and N.shape[1] in (3, 4, 6, 8)), "face_mass_apply"
        )
        ti.nw.elements._require_table(
            ti.static(weights.shape == (conn.shape[0], N.shape[0])), "face_mass_apply"
        )
    total = ti.cast(0, ti.nw.elements._table_dtype(x))
    for k in range(ptr[i], ptr[i + 1]):
        f = face[k]
        for q in range(N.shape[0]):
            value = ti.cast(0, ti.nw.elements._table_dtype(x))
            for a in range(N.shape[1]):
                value += N[q, a] * x[conn[f, a]]
            total += weights[f, q] * N[q, slot[k]] * value
    return total
