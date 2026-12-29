# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Shared input matrices for the inline and recorded one-sided SVD."""

import numpy as np


def jacobi_cases(dtype):
    eps = np.finfo(dtype).eps
    d = np.sqrt(eps)
    matrices = [
        np.diag([1, 1e-4, 1e-5]),
        [[1590557.25, -1.17264311e-15, -2.2713955e-15],
         [-679353, -3.70922954e-16, 3.81467191e-16],
         [457301.125, 2.07244888e-16, -1.00546982e-15]],
        [[.348277986, -.231407866, .416443318],
         [-.231407866, .154059753, -.276630938],
         [.416443318, -.276630938, .497965366]],
        # The Gram matrix barely resolves the two small directions. The
        # recorded reconstruction fails without sweeps and passes with one or two.
        [[1, 1, 1], [0, d, 0], [0, 0, 2 * d]],
    ]
    if dtype == np.float64:
        # Completion threshold, subnormal squared norms and reordered columns at f64 precision.
        matrices.extend([
            np.diag([1, 800 * eps, 100 * eps]),
            [[4, 1e-160, 3e-160], [4, 2e-160, 3e-160], [0, -1e-160, 0]],
            [[-4, 2, 4], [4 * d, 3 * d, -4 * d], [-d, 3 * d, d]],
        ])
    return np.asarray(matrices, dtype=dtype)
