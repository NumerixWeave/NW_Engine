# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Generated operations that belong to no module of ``ti.nw``: one row each (keys in ``_native_table``)."""

ROWS = (
    # Every function a generated body can call, so that the tests of the bodies compare each
    # with the inline form on every backend, type and math setting.
    {
        "name": "native_math_probe",
        "function": "taichi.nw._native_probe:math_functions",
        "inputs": (("a", "f3", "normal"), ("b", "f3", "normal"), ("c", "f3", "positive")),
        "static": (),
        "outputs": (
            ("root", "f3"), ("magnitude", "f3"), ("larger", "f3"), ("smaller", "f3"), ("logarithm", "f3"),
            ("direct_root", "f3"), ("direct_logarithm", "f3"),
            ("exponential", "f3"), ("sine", "f3"), ("cosine", "f3"), ("arc_cosine", "f3"),
            ("power", "f3"),
        ),
        "fast_bound": 256,
        "filled": (),
        "fixture": (
            "native_math_probe",
            {"a": "a", "b": "b", "c": "c"},
            {"root": "root", "magnitude": "magnitude", "larger": "larger", "smaller": "smaller",
             "logarithm": "logarithm", "direct_root": "direct_root", "direct_logarithm": "direct_logarithm",
             "exponential": "exponential", "sine": "sine", "cosine": "cosine", "arc_cosine": "arc_cosine", "power": "power"},
        ),
        # Arguments at which a function leaves the numbers: zeros of both signs, numbers that
        # are subnormal in f64 (1e-310, 5e-324) or in f32 (1e-40, 1e-45), negative numbers,
        # and zeros of opposite sign as the two operands of max and min, where the sums of
        # squares are zero as well (the argument of acos is then 0 / 0).
        "precise_points": (
            {"c": (0.0, -0.0, 1e-310)},
            {"c": (1e-40, -1.0, -1e-40)},
            {"c": (5e-324, -2.5, 1e-45)},
            {"a": (0.0, -0.0, 0.0), "b": (-0.0, 0.0, 0.0)},
            # An exponential that overflows in f32 only, in both types, and that is subnormal or
            # zero; a sine and a cosine of arguments far beyond the period.
            {"a": (100.0, 710.0, -104.0)},
            {"a": (-745.0, -800.0, 88.0)},
            {"a": (1e22, -1e22, 3e5)},
            # Powers of a zero, a negative and a subnormal base with exponents of both signs,
            # a zero exponent, and a power that overflows.
            {"c": (0.0, 0.0, -0.0), "b": (2.5, -2.5, -3.0)},
            {"c": (-2.0, -2.0, 1e-310), "b": (0.5, 3.0, -0.5)},
            {"c": (1e-40, 3.0, 1e30), "b": (0.5, 0.0, 400.0)},
        ),
        "zero_sign": ("larger", "smaller"),
    },
)
