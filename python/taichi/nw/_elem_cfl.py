"""Element CFL bound from stiffness quadrature."""

import math
from numbers import Real

from taichi.lang import ops
from taichi.lang.exception import TaichiTypeError
from taichi.lang.util import taichi_scope as _taichi_scope
from taichi.nw._status import STATUS_INVERTED, STATUS_NONFINITE, STATUS_OK, STATUS_SINGULAR


@_taichi_scope
def cfl_point(X_el, dN_dxi, weight, rtol, volume, energy, reciprocal=None, *, native=False):
    """``(volume + W, energy + W sum_a |g_a|^2 / phi_a, map status)`` for one point, ``W = weight |det J|``.

    One step of the sums of :func:`element_cfl_length`, as one formula or its
    native body. ``reciprocal`` holds ``1 / phi_a``, a vector or a list of
    scalars. None is the equal fractions ``1 / n``, with bodies of their own.
    """
    from taichi.nw import elements as el

    name = "element_cfl_length"
    n, dt = X_el.get_shape()[0], X_el.element_type()
    part = "element_cfl_point" if reciprocal is None else "element_cfl_point_fractions"
    operands = (X_el, dN_dxi, weight, el._tolerance(name, rtol, dt) if native else rtol, volume, energy)
    if reciprocal is not None:
        scalars = isinstance(reciprocal, list)
        operands += (el._make_matrix(reciprocal, dt) if scalars else reciprocal,)
    results = el._nodal_results(name, n, (3, 3), dt, native, operands, part)
    if results is not None:
        return tuple(results)
    det, inverse, status = el._map(name, X_el, dN_dxi, rtol, True, False)
    weight = el._local(weight*ops.abs(det))
    volume = el._local(volume + weight)
    # Contract the two symmetric matrices D.T diag(1/phi) D and Jinv Jinv.T.
    terms = []
    for i in range(3):
        for j in range(i, 3):
            products = [el._at(dN_dxi, a, i)*el._at(dN_dxi, a, j) for a in range(n)]
            if reciprocal is None:
                gram = el._sum(products)*el._c(dt, float(n))
            else:
                gram = el._sum([products[a]*(reciprocal[a] if scalars else el._at(reciprocal, a)) for a in range(n)])
            metric = el._sum([el._at(inverse, i, k)*el._at(inverse, j, k) for k in range(3)])
            term = el._local(gram*metric)
            terms.append(term if i == j else term + term)
    return volume, el._local(energy + weight*el._sum(terms)), status


@_taichi_scope
def element_cfl_length(X_el, dN_dxi, w, n_qp, mass_fraction=None, rtol=None, *, native=False):
    """Return (h, status) for dt <= h/c_d in isotropic linear elasticity.

    Use the stiffness rule's quadrature points and positive weights. With
    W = w |det J|, V = sum W and physical gradients g, h = 2 sqrt(V/S)
    where S = sum_q W_q sum_a |g_aq|²/phi_a. For nonnegative Lamé constants
    and positive lumped masses with the supplied fractions phi (sum one),
    h/c_d is conservative against the exact element limit 2/omega_max.
    The default equal fractions are heuristic for quadratic elements.
    Row-sum lumping of TET10 and HEX20 gives negative corner masses and
    returns STATUS_SINGULAR for runtime fractions. Any nonzero status gives h = 0.
    Use the current c_d. The bound excludes hourglass-control stiffness,
    contact, penalty terms and nonlinear tangent effects beyond that speed.
    Map validity is checked only at the quadrature points.

    Supply n x 3 coordinates, n_qp derivative matrices of that shape and
    n_qp scalar weights, all f32 or all f64. n_qp is a positive Python int.
    rtol has the same meaning as in isoparametric_map.

    ``native`` is as in :func:`stiffness_block`. A native body does one point
    and the loop over the points stays in the kernel, with one native
    statement per point. The bodies are for 4, 8, 10 or 20 nodes. For other
    sizes ``native=True`` raises and ``"auto"`` is the inline form.
    """
    from taichi.nw import elements as el

    name = "element_cfl_length"
    X, shape, dt = el._operand(name, "X_el", X_el, (2,))
    n = shape[0]
    el._count(name, "n_qp", n_qp)
    el._require_table(n >= 4 and shape[1] == 3, name)
    for table, entry in ((dN_dxi, shape), (w, ())):
        el._require_table(hasattr(table, "shape") and el._table_matches(table, 1, dt, entry), name)
        if not el._dynamic_tables(table):
            el._require_table(table.shape == (n_qp,), name)

    zero, one = el._c(dt, 0.0), el._c(dt, 1.0)
    nonfinite = singular = inverted = zero != zero
    reciprocal = []
    if isinstance(mass_fraction, (list, tuple)):
        el._require_table(len(mass_fraction) == n, name)
        for value in mass_fraction:
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise TaichiTypeError("element_cfl_length requires finite positive constant mass fractions")
        if abs(math.fsum(mass_fraction) - 1.0) > 1e-6:
            raise TaichiTypeError("element_cfl_length constant mass fractions must sum to one within 1e-6")
        reciprocal = [el._c(dt, 1.0/float(value)) for value in mass_fraction]
    elif mass_fraction is not None:
        phi, size, fp = el._operand(name, "mass_fraction", mass_fraction, (1,))
        el._require_table(size == (n,) and fp == dt, name)
        for a in range(n):
            value = el._at(phi, a)
            nonfinite = nonfinite | el._not_finite(value)
            singular = singular | (value <= zero)
            reciprocal.append(el._local(one/el._sel(value > zero, value, one)))

    volume = energy = zero
    fractions = None if mass_fraction is None else reciprocal
    for q in range(n_qp):
        D = el._local(el._at(dN_dxi, q))
        volume, energy, status = cfl_point(X, D, el._at(w, q), rtol, volume, energy, fractions, native=native)
        nonfinite = nonfinite | (status == STATUS_NONFINITE)
        singular = singular | (status == STATUS_SINGULAR)
        inverted = inverted | (status == STATUS_INVERTED)

    nonfinite = nonfinite | el._not_finite(energy) | el._not_finite(volume)
    singular = singular | (energy <= zero)
    i32 = el._primitive_types.i32
    success = el._Expr(STATUS_OK, dtype=i32)
    status = el._sel(inverted, el._Expr(STATUS_INVERTED, dtype=i32), success)
    status = el._sel(singular, el._Expr(STATUS_SINGULAR, dtype=i32), status)
    status = el._local(el._sel(nonfinite, el._Expr(STATUS_NONFINITE, dtype=i32), status))
    ok = status == success
    h = el._c(dt, 2.0)*ops.sqrt(el._sel(ok, volume, zero)/el._sel(ok, energy, one))
    return h, status
