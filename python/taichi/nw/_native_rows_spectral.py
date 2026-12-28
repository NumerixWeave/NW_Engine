# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Generated operations of ``ti.nw.spectral``: one row each (keys in ``_native_table``).

A function of a ``SymEig3`` has the members of the decomposition as its first
three operands; its row names the function of ``_spectral_native`` that
builds the ``SymEig3`` from them and calls the public function.
"""

# The members of a SymEig3 as operands, and where a fixture case holds them.
_DECOMPOSITION = (("evals", "f3", "normal"), ("evecs", "f3x3", "normal"), ("status", "i", "status"))
_MEMBERS = {"evals": "evals", "evecs": "evecs", "status": "status"}
# Roots above the floor with a pair at a relative distance of 2**-21, 2**-12 or 2**-6: below
# the distance at which a divided difference takes its midpoint form in both types, between
# the two (1e-6 in f64, 2**-7 in f32) and above both. The last has all three roots close.
_CLOSE = tuple(
    {"evals": evals, "floor": 0.25}
    for evals in (
        (1.5, 1.5 * (1 + 2.0**-21), 3.0),
        (1.5, 3.0, 3.0 * (1 + 2.0**-21)),
        (1.5, 1.5 * (1 + 2.0**-12), 3.0),
        (0.75, 2.0, 2.0 * (1 + 2.0**-12)),
        (1.5, 1.5 * (1 + 2.0**-6), 3.0),
        (0.75, 2.0, 2.0 * (1 + 2.0**-6)),
        (1.0, 1.0 + 2.0**-21, 1.0 + 2.0**-12),
    )
)

_FLOOR = ("floor", "f", "positive")
_DIRECTION = ("H", "f3x3", "normal")
_COEFFICIENTS = ("g", "f3x3", "normal")
_CLOSE_ROOTS = tuple({"evals": point["evals"]} for point in _CLOSE)
# Pairs on both sides of the distance below which the tangent of the positive part treats
# two roots as equal (1e-8 in f64, 2**-20 in f32), with both roots positive, both negative
# and of opposite sign. At 2**-30 the two roots are one number in f32.
_CLOSE_TO_EQUAL = tuple(
    {"evals": evals}
    for evals in (
        (1.5, 1.5 * (1 + 2.0**-30), 3.0),
        (1.5, 1.5 * (1 + 2.0**-23), 3.0),
        (0.75, 2.0, 2.0 * (1 + 2.0**-12)),
        (-2.0 * (1 + 2.0**-23), -2.0, 1.0),
        (-2.0 * (1 + 2.0**-12), -2.0, -0.5),
        (-2.0**-30, 2.0**-31, 1.0),
        (-1.0, 0.0, 0.0),
    )
)



def _rotated(roots, scale=1.0):
    """The nine entries of ``Q diag(roots) Q^T scale`` for the orthogonal ``Q`` with rows
    (1, 2, 2) / 3, (2, 1, -2) / 3, (2, -2, 1) / 3: a full symmetric matrix with these roots, up to
    rounding."""
    q = ((1.0, 2.0, 2.0), (2.0, 1.0, -2.0), (2.0, -2.0, 1.0))
    return tuple(
        scale * sum(q[i][k] * roots[k] * q[j][k] for k in range(3)) / 9.0 for i in range(3) for j in range(3)
    )


def _diagonal(roots):
    return tuple(roots[i] if i == j else 0.0 for i in range(3) for j in range(3))


# Symmetric matrices for the eigenvalue functions: two equal roots and three, exactly (diagonal)
# and up to rounding (rotated); two and three roots at relative distances between the
# thresholds at which a method changes its branch (the scaled deviator norm against 8 eps,
# 2**-28 or 1e-12, and 2**-11 or 2**-26) and well away from each; entries far from one.
_EIG_POINTS = tuple(
    {"A": A}
    for A in (
        _diagonal((2.0, 2.0, 4.5)),
        _diagonal((4.0, 4.0, 4.0)),
        _rotated((2.0, 2.0, 4.5)),
        _rotated((1.0, 3.0, 3.0)),
        _rotated((1.5, 1.5 * (1 + 2.0**-6), 3.0)),
        _rotated((1.5, 1.5 * (1 + 2.0**-21), 3.0)),
        _rotated((0.75, 2.0, 2.0 * (1 + 2.0**-36))),
        _rotated((1.0, 1.0 + 2.0**-6, 1.0 + 2.0**-5)),
        _rotated((1.0, 1.0 + 2.0**-16, 1.0 + 2.0**-15)),
        _rotated((1.0, 1.0 + 2.0**-36, 1.0 + 2.0**-35)),
        _rotated((-3.0, 0.5, 2.0), 2.0**100),
        _rotated((-3.0, 0.5, 2.0), 2.0**-100),
        _rotated((1.0, 1.0 + 2.0**-16, 1.0 + 2.0**-15), 2.0**-90),
    )
)
# Compared without fast math only: the zero matrix, entries below the smallest normal number
# of f64 (zero in f32) and of f32, a root of three equal roots up to rounding (the guard of
# closed_form_tight decides on rounding), and matrices with a NaN or an infinity off the
# diagonal, with nothing else, and beside a zero matrix.
_EIG_PRECISE_POINTS = tuple(
    {"A": A}
    for A in (
        _diagonal((0.0, 0.0, 0.0)),
        _rotated((1.0, 2.0, 3.0), 2.0**-1040),
        _rotated((1.0, 2.0, 3.0), 2.0**-140),
        _rotated((4.0, 4.0, 4.0)),
        _rotated((0.1, 0.1, 0.1)),
        (1.0, float("nan"), 0.0, float("nan"), 2.0, 0.0, 0.0, 0.0, 3.0),
        (1.0, 0.0, float("inf"), 0.0, 2.0, 0.0, float("inf"), 0.0, 3.0),
        (float("-inf"),) * 9,
        (float("nan"),) * 9,
        (0.0, 0.0, 0.0, 0.0, 0.0, float("inf"), 0.0, float("inf"), 0.0),
    )
)


# Under fast math the eigenvectors and the exponential of a matrix are held to what defines
# them, in units of rounding. The closed form without the tight guard treats a deviator
# below 1e-12 of the scale as zero in f64, which is far above the rounding of that type.
_INVARIANT_BOUND = {
    "closed_form_tight": {"f32": 64, "f64": 64},
    "closed_form": {"f32": 64, "f64": 2**15},
    "jacobi": {"f32": 64, "f64": 64},
    "hybrid": {"f32": 64, "f64": 64},
}


def _stretched(stretches, scale=1.0, mirror=1.0):
    """The nine entries of ``R Q diag(stretches) Q^T scale`` with the ``Q`` of ``_rotated`` and
    the rotation ``R`` with rows (2, 3, 6) / 7, (3, -6, 2) / 7, (6, 2, -3) / 7: a matrix with
    these singular values and a full rotation; ``mirror=-1`` reverses its first row, which
    makes the determinant negative."""
    r = ((2.0, 3.0, 6.0), (3.0, -6.0, 2.0), (6.0, 2.0, -3.0))
    u = _rotated(stretches, scale)
    return tuple(
        (mirror if i == 0 else 1.0) * sum(r[i][k] * u[3 * k + j] for k in range(3)) / 7.0
        for i in range(3) for j in range(3)
    )


# Matrices with a positive determinant for the polar decomposition and the singular values:
# equal and close stretches, a stretch far from the others, entries far from one.
_POLAR_POINTS = tuple(
    {"F": F}
    for F in (
        _stretched((2.0, 2.0, 4.5)),
        _stretched((1.5, 1.5, 1.5)),
        _stretched((1.5, 1.5 * (1 + 2.0**-6), 3.0)),
        _stretched((1.5, 1.5 * (1 + 2.0**-21), 3.0)),
        _stretched((1.0, 1.0 + 2.0**-16, 1.0 + 2.0**-15)),
        _stretched((0.75, 2.0, 2.0 * (1 + 2.0**-36))),
        _stretched((0.125, 1.0, 8.0)),
        _stretched((0.5, 2.0, 3.0), 2.0**100),
        _stretched((0.5, 2.0, 3.0), 2.0**-100),
    )
)
# Compared without fast math only, since a status there rests on a value at the rounding level:
# a negative determinant (outside the domain of the Newton method), rank two, one and zero,
# a stretch at the rounding of the largest, entries below the smallest normal number, and
# NaN and infinite entries.
_POLAR_PRECISE_POINTS = tuple(
    {"F": F}
    for F in (
        _stretched((0.5, 2.0, 3.0), mirror=-1.0),
        _stretched((2.0, 2.0, 2.0), mirror=-1.0),
        _stretched((0.0, 2.0, 3.0)),
        _stretched((0.0, 0.0, 3.0)),
        _diagonal((0.0, 0.0, 0.0)),
        _diagonal((1.0, 1.0, 1.0)),
        _stretched((2.0**-60, 1.0, 2.0)),
        _stretched((2.0**-20, 1.0, 2.0)),
        _stretched((1.0, 2.0, 3.0), 2.0**-1040),
        _stretched((1.0, 2.0, 3.0), 2.0**-140),
        (1.0, float("nan"), 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0),
        (1.0, 0.0, 0.0, 0.0, 2.0, 0.0, float("inf"), 0.0, 3.0),
        (float("-inf"),) * 9,
        (float("nan"),) * 9,
    )
)

# Roots for the exponential and its derivative. A pair counts as close below 1e-6 (f64) or
# 2**-7 (f32) times max(|a_i|, |a_j|, 1): pairs on both sides of that with roots below one
# (the distance is absolute there), above one and negative, and three close roots.
_EXP_ROOTS = tuple(
    {"evals": evals}
    for evals in (
        (0.25, 0.25 + 2.0**-21, 1.0),
        (0.25, 0.25 + 2.0**-12, 1.0),
        (-0.5, 0.25, 0.25 + 2.0**-6),
        (-0.5, -0.5 + 2.0**-25, 0.75),
        (1.5, 1.5 * (1 + 2.0**-21), 3.0),
        (1.5, 3.0, 3.0 * (1 + 2.0**-12)),
        (1.5, 1.5 * (1 + 2.0**-6), 3.0),
        (-6.0 * (1 + 2.0**-21), -6.0, 2.0),
        (-6.0 * (1 + 2.0**-9), -6.0, 2.0),
        (0.0, 2.0**-21, 2.0**-12),
        (20.0, 20.0 * (1 + 2.0**-21), 30.0),
    )
)
# Compared without fast math only: an exponential beyond the largest number of f32 and of
# f64, and below the smallest.
_EXP_PRECISE_ROOTS = tuple(
    {"evals": evals} for evals in ((1.0, 2.0, 100.0), (1.0, 2.0, 800.0), (-800.0, -120.0, 1.0), (700.0, 800.0, 900.0))
)


def _skew(w01, w02, w12):
    return (0.0, w01, w02, -w01, 0.0, w12, -w02, -w12, 0.0)


# Skew matrices on both sides of the squared angle below which the coefficients come from
# their series (2**-14 in f64, 2**-6 in f32), the zero matrix, and angles of several turns.
_SKEW_POINTS = tuple(
    {"W": W}
    for W in (
        _skew(0.0, 0.0, 0.0),
        _skew(2.0**-12, -2.0**-11, 2.0**-12),
        _skew(2.0**-8, 2.0**-8, -2.0**-9),
        _skew(2.0**-5, -2.0**-6, 2.0**-5),
        _skew(0.0625, 0.0625, 0.09375),
        _skew(0.25, -0.5, 0.125),
        _skew(3.0, -4.0, 12.0),
        _skew(100.0, 250.0, -75.0),
        _skew(2.0**-30, 0.0, 0.0),
    )
)
# Compared without fast math only: entries whose squares leave the range of f32 and of f64,
# or fall below it, and NaN and infinite entries.
_SKEW_PRECISE_POINTS = tuple(
    {"W": W}
    for W in (
        _skew(2.0**70, 1.0, 1.0),
        _skew(2.0**600, 2.0**600, 1.0),
        _skew(2.0**-80, 2.0**-90, 0.0),
        _skew(2.0**-600, 0.0, 2.0**-540),
        _skew(float("nan"), 1.0, 1.0),
        _skew(1.0, float("inf"), 1.0),
    )
)

ROWS = (
    {
        "name": "sym_eigvals3_scaled_jacobi",
        "function": "taichi.nw.spectral:sym_eigvals3_scaled_jacobi",
        "inputs": (("A", "f3x3", "normal"),),
        "static": (),
        "outputs": (("evals", "f3"), ("status", "i")),
        "fast_bound": 256,
        # Eight sweeps of rotations: the eigenvalues are held to the rounding of the matrix.
        "fast_reference": "operands",
        "filled": (),
        "fixture": ("native_spectral", {"A": "A"}, {"evals": "evals"}),
    },
    {
        "name": "spd_log",
        "function": "taichi.nw._spectral_native:spd_log",
        "inputs": (*_DECOMPOSITION, ("floor", "f", "positive")),
        "static": (),
        "outputs": (("out", "f3x3"),),
        "fast_bound": 256,
        "filled": (),
        "fixture": ("native_spectral", {**_MEMBERS, "floor": "floor"}, {"out": "spd_log"}),
        "points": _CLOSE,
    },
    {
        "name": "dlog_full",
        "function": "taichi.nw._spectral_native:dlog_full",
        "inputs": (*_DECOMPOSITION, ("floor", "f", "positive")),
        "static": (),
        "outputs": (("out", "f9x9"),),
        "fast_bound": 256,
        "filled": (),
        "fixture": ("native_spectral", {**_MEMBERS, "floor": "floor"}, {"out": "dlog_full"}),
        "points": _CLOSE,
    },
    {
        "name": "sym_invsqrt",
        "function": "taichi.nw._spectral_native:sym_invsqrt",
        "inputs": (*_DECOMPOSITION, ("floor", "f", "positive")),
        "static": (),
        "outputs": (("out", "f3x3"),),
        "fast_bound": 256,
        "filled": (),
        "fixture": ("native_spectral", {**_MEMBERS, "floor": "floor"}, {"out": "sym_invsqrt"}),
        "points": _CLOSE,
    },
    {
        "name": "positive_part",
        "function": "taichi.nw._spectral_native:positive_part",
        "inputs": _DECOMPOSITION,
        "static": (),
        "outputs": (("out", "f3x3"),),
        "fast_bound": 256,
        "filled": (),
        "fixture": ("native_spectral", _MEMBERS, {"out": "positive_part"}),
    },
    *(
        {
            "name": name,
            "function": "taichi.nw._spectral_native:" + name,
            "inputs": (*_DECOMPOSITION, *operands),
            "static": (),
            "outputs": (("out", shape),),
            "fast_bound": 256,
            "filled": (),
            "fixture": ("native_spectral", {**_MEMBERS, **{operand: key for operand, key in keys}}, {"out": name}),
            "points": points,
        }
        for name, operands, keys, shape, points in (
            ("dsqrt_full", (_FLOOR,), (("floor", "floor"),), "f9x9", _CLOSE),
            ("dsqrt_apply", (_DIRECTION, _FLOOR), (("H", "H"), ("floor", "floor")), "f3x3", _CLOSE),
            ("dlog_apply", (_DIRECTION, _FLOOR), (("H", "H"), ("floor", "floor")), "f3x3", _CLOSE),
            ("positive_part_tangent_full", (), (), "f9x9", _CLOSE_TO_EQUAL),
            ("positive_part_tangent_apply", (_DIRECTION,), (("H", "H"),), "f3x3", _CLOSE_TO_EQUAL),
            # The coefficients are an operand: the roots are not read, the points are those of
            # the functions that compute coefficients from them.
            ("eig3_derivative_full", (_COEFFICIENTS,), (("g", "G"),), "f9x9", _CLOSE_ROOTS),
            ("eig3_derivative_apply", (_COEFFICIENTS, _DIRECTION), (("g", "G"), ("H", "H")), "f3x3", _CLOSE_ROOTS),
        )
    ),
    {
        "name": "polar3_rotation_jvp",
        "function": "taichi.nw.spectral:polar3_rotation_jvp",
        "inputs": (("R", "f3x3", "near_identity"), ("U", "f3x3", "near_identity"), ("H", "f3x3", "normal")),
        "static": (),
        "outputs": (("out", "f3x3"),),
        "fast_bound": 256,
        "filled": (),
        "fixture": ("native_rotation_jvp", {"R": "R", "U": "U", "H": "H"}, {"out": "dR"}),
    },
    *(
        {
            "name": f"{function}_{method}",
            "function": module + function,
            "inputs": (("A", "f3x3", "symmetric"),),
            "static": (),
            "fixed": (("method", method),),
            "outputs": outputs,
            "fast_bound": 256,
            # Eigenvalues are held to the rounding of the matrix. Eigenvectors are compared
            # without fast math only: where two roots are close a reordered sum chooses another
            # basis of their plane, or the other sign of a vector.
            "fast_reference": "operands",
            "fast_free": free,
            **({"fast_invariant": ("eigen", _INVARIANT_BOUND[method])} if free else {}),
            "filled": (),
            "fixture": ("native_spectral", {"A": "A"}, {"evals": "evals"}),
            "points": _EIG_POINTS,
            "precise_points": _EIG_PRECISE_POINTS,
        }
        for function, module, outputs, free in (
            ("sym_eig3", "taichi.nw._spectral_native:", (("evals", "f3"), ("evecs", "f3x3"), ("status", "i")),
             ("evecs",)),
            ("sym_eigvals3", "taichi.nw.spectral:", (("evals", "f3"), ("status", "i")), ()),
        )
        for method in ("closed_form_tight", "closed_form", "jacobi", "hybrid")
    ),
    *(
        {
            "name": f"{function}_{method}",
            "function": "taichi.nw.spectral:" + function,
            "inputs": (("F", "f3x3", "near_identity"),),
            "static": (),
            "fixed": (("method", method),),
            "outputs": outputs,
            "fast_bound": 256,
            # Held to the rounding of the matrix. The singular vectors are compared without
            # fast math only, as eigenvectors are.
            # No route may name the body of svd3 in f64 on CUDA before the register use of
            # the device compiler is read for it (ptxas -v): in formula order it holds 130
            # values at once, 260 registers, above the 255 of a thread, so a spill is
            # likely and the PTX of the test would not show it. "auto" is the inline form.
            "fast_reference": "operands",
            "fast_free": free,
            # The rotation has entries of unit size whatever the size of the matrix is.
            "fast_unit": unit,
            **({"fast_invariant": ("singular", {"f32": 64, "f64": 64})} if free else {}),
            "filled": (),
            "fixture": ("native_polar", {"F": "F"}, answers),
            "points": _POLAR_POINTS,
            "precise_points": _POLAR_PRECISE_POINTS,
        }
        for function, outputs, free, unit, answers in (
            ("polar3", (("R", "f3x3"), ("U", "f3x3"), ("status", "i")), (), ("R",), {"R": "R", "U": "U"}),
            ("svd3", (("U", "f3x3"), ("s", "f3"), ("V", "f3x3"), ("status", "i")), ("U", "V"), (), {"s": "s"}),
        )
        for method in ("newton", "jacobi")
    ),
    *(
        {
            "name": name,
            "function": "taichi.nw._spectral_native:" + name,
            "inputs": (*_DECOMPOSITION, *operands),
            "static": (),
            "outputs": (("out", shape),),
            "fast_bound": 256,
            "filled": (),
            "fixture": ("native_spectral", {**_MEMBERS, **keys}, {"out": name}),
            "points": _EXP_ROOTS,
            "precise_points": _EXP_PRECISE_ROOTS,
        }
        for name, operands, keys, shape in (
            ("sym_exp", (), {}, "f3x3"),
            ("dexp_full", (), {}, "f9x9"),
            ("dexp_apply", (_DIRECTION,), {"H": "H"}, "f3x3"),
        )
    ),
    {
        "name": "skew_exp",
        "function": "taichi.nw.spectral:skew_exp",
        "inputs": (("W", "f3x3", "normal"),),
        "static": (),
        "outputs": (("out", "f3x3"),),
        "fast_bound": 256,
        "filled": (),
        "fixture": ("native_skew_exp", {"W": "W"}, {"out": "R"}),
        "points": _SKEW_POINTS,
        "precise_points": _SKEW_PRECISE_POINTS,
    },
    *(
        {
            "name": f"sym_expm_{method}",
            "function": "taichi.nw.spectral:sym_expm",
            "inputs": (("A", "f3x3", "symmetric"),),
            "static": (),
            "fixed": (("method", method),),
            "outputs": (("out", "f3x3"),),
            "fast_bound": 256,
            # The exponential of a decomposition that iterates: its error under fast math is
            # that of the eigenvalues times the exponential, which neither reference states,
            # so the two forms are compared without fast math only.
            "fast_reference": "operands",
            "fast_free": ("out",),
            "fast_invariant": ("exponential", _INVARIANT_BOUND[method]),
            "filled": (),
            "fixture": ("native_spectral", {"A": "A"}, {"out": "sym_exp"}),
            "points": _EIG_POINTS,
            "precise_points": _EIG_PRECISE_POINTS,
        }
        for method in ("closed_form_tight", "closed_form", "jacobi", "hybrid")
    ),
)
