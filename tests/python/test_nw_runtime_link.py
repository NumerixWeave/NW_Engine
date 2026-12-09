# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
import taichi as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.amdgpu, ti.dx12], demote_dense_struct_fors=False, offline_cache=False)
def test_link_runtime_across_kernels():
    n = 256
    values = ti.field(ti.i32, shape=n)
    total = ti.field(ti.i32, shape=())
    squares = ti.field(ti.i32, shape=())

    @ti.kernel
    def fill():
        for i in range(n):
            values[i] = i

    @ti.kernel
    def reduce_one():
        for i in values:
            total[None] += values[i]

    @ti.kernel
    def reduce_two():
        for i in values:
            total[None] += values[i]
            squares[None] += values[i] * values[i]

    fill()
    reduce_one()
    expected = n * (n - 1) // 2
    assert total[None] == expected
    reduce_two()
    assert total[None] == 2 * expected
    assert squares[None] == n * (n - 1) * (2 * n - 1) // 6
