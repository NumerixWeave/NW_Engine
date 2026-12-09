# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
import numpy as np
import pytest

import taichi as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("n", [3, 9])
def test_lu_factor_crosses_parallel_loop(n):
    a = ti.Matrix.field(n, n, ti.f64, shape=())
    b = ti.Vector.field(n, ti.f64, shape=())
    out = ti.Vector.field(n, ti.f64, shape=4)
    matrix = 2 * np.eye(n)[::-1]
    rhs = np.arange(1, n + 1, dtype=np.float64)
    a.from_numpy(matrix)
    b.from_numpy(rhs)

    @ti.kernel
    def run():
        fac = ti.nw.solvers.lu_factor(a[None])
        for i in range(4):
            out[i] = ti.nw.solvers.lu_solve(fac, b[None])

    run()
    np.testing.assert_array_equal(out.to_numpy(), np.tile(np.linalg.solve(matrix, rhs), (4, 1)))
