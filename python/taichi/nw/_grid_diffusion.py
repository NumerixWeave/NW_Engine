# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Diffusion operator on the active cells of a grid, unknowns numbered compactly."""

from functools import lru_cache
import math
import operator

import numpy as np

from taichi.lang import impl, ops
from taichi.lang.kernel_impl import func
from taichi.lang.matrix import Vector
from taichi.nw import linalg as la
from taichi.types import template
from taichi.types.ndarray_type import NdarrayType
from taichi.types.primitive_types import f32, f64, i32


def _stride(shape, axis):
    """Distance of two neighbours along ``axis`` in the row-major cell index."""
    return math.prod(shape[axis + 1:])


@func
def _links(d, w0, w1, w2, x: template(), q: template(), cell_to_dof: template(), dof_to_cell: template(),
           shape: template(), periodic: template(), flat: template(), dtype: template()):
    """Sum over the active neighbours of unknown ``d``. ``flat``: the cell map is an array, not a grid field."""
    weight = Vector([ops.cast(w0, dtype), ops.cast(w1, dtype), ops.cast(w2, dtype)])
    half = ops.cast(0.5, dtype)
    total = ops.cast(0, dtype)
    cell = dof_to_cell[d]
    at = Vector.zero(i32, impl.static(len(shape)))
    for a in impl.static(range(len(shape))):
        at[a] = ops.raw_mod(ops.raw_div(cell, impl.static(_stride(shape, a))), impl.static(shape[a]))
    for a in impl.static(range(len(shape))):
        # One cell along an axis has no neighbour but itself, whose link is zero.
        if impl.static(shape[a] > 1):
            for step in impl.static((-1, 1)):
                shift = ops.cast(step, i32)
                present = 1
                if at[a] == impl.static((shape[a] - 1) * (step > 0)):
                    # The last cell on this side: wrap or no neighbour.
                    shift = ops.cast(impl.static(step * (1 - shape[a])), i32)
                    if impl.static(not periodic[a]):
                        present = 0
                if present != 0:
                    other = ops.cast(-1, i32)
                    if impl.static(flat):
                        other = cell_to_dof[cell + shift * impl.static(_stride(shape, a))]
                    else:
                        near = at
                        near[a] = near[a] + shift
                        other = cell_to_dof[near]
                    if other >= 0:
                        # Halved before the sum, so the mean of two large q does not overflow.
                        total += (half * q[d] + half * q[other]) * (x[d] - x[other]) * weight[a]
    return total


@lru_cache(None)
def _kernel(route):
    buffer = template() if route == "field" else NdarrayType()
    flat = route == "view"

    @la._ViewKernel
    def diffuse(rows: i32, mass_scale: f64, w0: f64, w1: f64, w2: f64, y: buffer, x: buffer, q: buffer,
                cell_to_dof: buffer, dof_to_cell: buffer, mass: buffer, shape: template(), periodic: template(),
                add: template(), dtype: template()):
        for d in range(rows):
            total = _links(d, w0, w1, w2, x, q, cell_to_dof, dof_to_cell, shape, periodic, flat, dtype)
            if impl.static(la._given(mass)):
                total += ops.cast(mass_scale * ops.cast(mass[d], f64), dtype) * x[d]
            if impl.static(add):
                y[d] = y[d] + total
            else:
                y[d] = total

    return diffuse


def _weights(h, dtype):
    """``1 / h**2`` per axis in f64, padded to three."""
    limits = np.finfo(np.float32 if dtype == f32 else np.float64)
    weights = []
    for s in h:
        w = 1.0 / (s * s) if s * s > 0 else math.inf
        if not float(limits.tiny) <= w <= float(limits.max):
            raise ValueError(f"compact_diffusion_into: 1/h**2 leaves the range of the dtype for h = {s}")
        weights.append(w)
    return tuple(weights) + (0.0,) * (3 - len(weights))


def compact_diffusion_into(y, x, q, cell_to_dof, dof_to_cell, h, *, periodic, mass=None, mass_scale=1.0, add=False,
                           rows=None):
    """Apply a diffusion operator on the active cells of a uniform grid: ``y = M x + K x``.

        y_i = mass_scale mass_i x_i + sum_j (q_i + q_j) / 2 (x_i - x_j) / h_a**2

    The sum runs over the two neighbours ``j`` of cell ``i`` along every axis
    ``a``. A neighbour outside the grid or inactive adds nothing, so no flux
    crosses those faces. ``K`` is symmetric, its rows sum to zero, and for
    ``q >= 0`` it is positive semidefinite; it is minus the divergence of
    ``q grad x``. An axis with ``periodic`` set wraps around: with two cells
    both links lead to the same neighbour and both count, with one cell there
    is no link.

    Called from Python; one kernel launch, no memory allocated.

    * ``y``, ``x``, ``q``, ``mass``: 1-D scalar fields of one dtype, f32 or f64,
      over the unknowns. Without ``mass`` the first term is absent.
    * ``cell_to_dof``: i32 field on a 2-D or 3-D grid, the unknown of each cell,
      negative where the cell is inactive.
    * ``dof_to_cell``: 1-D i32 field, the row-major index of the cell of each
      unknown. The two maps are not checked against each other; an entry out of
      range reads outside the fields.
    * ``h``: one spacing per axis; ``periodic``: one flag per axis.
    * ``mass_scale``: a number. ``mass_scale mass_i`` is formed in f64 and
      rounded once; the rest is computed in the dtype of the fields.
    * ``add=True`` adds the result to ``y`` instead of replacing it.
    * ``rows``: the first ``rows`` unknowns are written, the length of
      ``dof_to_cell`` by default; entries of ``y`` beyond them are not touched.
      Unknowns beyond ``rows`` may be neighbours. For a part of a larger grid
      number the cells of other parts last, fill their ``x`` and ``q`` before the
      call, and do not set ``periodic`` on a divided axis.

    ``x``, ``q`` and ``mass`` must be as long as the unknowns they are read at:
    at least ``rows``, and for ``x`` and ``q`` the neighbours as well.

    Any dense field works, also several fields in one cell; fields that are
    each stored alone share compiled kernels, others compile per set of fields.
    Index offsets are refused, and so is ``y`` equal to an operand, both with
    ``ti.nw.linalg.FieldLayoutError``, as are other shapes and dtypes. Bad
    numbers raise ``ValueError``.

    Error of ``y_i``: at most ``6 eps`` times the sum of the magnitudes of the
    terms added, the old ``y_i`` included with ``add``, as long as nothing
    underflows and the differences ``x_i - x_j``, the terms, their factors and the
    partial sums are representable. The mean of ``q`` does not overflow; under
    fast math the compiler may sum before halving, which needs ``q_i + q_j``
    representable. Infinite and NaN values propagate.
    """
    name = "compact_diffusion_into"
    h = tuple(float(s) for s in h)
    periodic = tuple(bool(p) for p in periodic)
    mass_scale = float(mass_scale)
    add = bool(add)
    rows = None if rows is None else operator.index(rows)
    if len(h) not in (2, 3) or len(periodic) != len(h):
        raise ValueError(f"{name} needs one spacing and one periodic flag for each of 2 or 3 axes")
    if not all(math.isfinite(s) and s > 0 for s in h):
        raise ValueError(f"{name}: h must be finite and positive, got {h}")
    if not math.isfinite(mass_scale):
        raise ValueError(f"{name}: mass_scale must be finite, got {mass_scale}")
    if mass is None and mass_scale != 1:
        raise ValueError(f"{name}: mass_scale without mass")

    fields = (y, x, q, cell_to_dof, dof_to_cell, mass)
    mode = (periodic, add, rows)
    launch = la._kept_launch(name, mode, fields)
    if launch is not None:
        launch.run((launch.args[0], mass_scale, *_weights(h, launch.args[-1]), *launch.args[5:]))
        return

    dy = la.describe(y)
    described = {"y": dy, "x": la.describe(x), "q": la.describe(q)}
    if mass is not None:
        described["mass"] = la.describe(mass)
    for role, desc in described.items():
        if desc.dtype != dy.dtype:
            raise la.FieldLayoutError(f"{name} needs fields of one dtype; {role} is {desc.dtype}, y is {dy.dtype}")
    for role, field in (("cell_to_dof", cell_to_dof), ("dof_to_cell", dof_to_cell)):
        described[role] = la._describe(field, (i32,), f"{name} needs an i32 field {role}")
    for role, desc in described.items():
        ndim = len(h) if role == "cell_to_dof" else 1
        if desc.kind != "scalar" or len(desc.shape) != ndim:
            raise la.FieldLayoutError(f"{name}: {role} must be a scalar field with {ndim} axes")
        if any(desc.offset):
            raise la.FieldLayoutError(f"{name}: {role} has an index offset")
        if role != "y" and desc.aliases(dy):
            raise la.FieldLayoutError(f"{name}: y is also the operand {role}")
    shape = described["cell_to_dof"].shape
    if math.prod(shape) > 2**31 - 1:
        raise la.FieldLayoutError(f"{name}: the grid has more cells than an i32 index can count")
    count = described["dof_to_cell"].shape[0] if rows is None else rows
    if count < 0:
        raise ValueError(f"{name}: rows must not be negative, got {rows}")
    for role, desc in described.items():
        if role != "cell_to_dof" and desc.shape[0] < count:
            raise la.FieldLayoutError(f"{name}: {role} has {desc.shape[0]} entries for {count} rows")

    weights = _weights(h, dy.dtype)
    views = la._optional_views(*((field, ()) for field in fields))
    route, buffers = ("field", fields) if views is None else ("view", views)
    diffuse = _kernel(route)
    args = (count, mass_scale, *weights, *buffers, shape, periodic, add, dy.dtype)
    diffuse(*args)
    if route == "view":
        la._keep_launch(name, mode, fields, diffuse, args)
