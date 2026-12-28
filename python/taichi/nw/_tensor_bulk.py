# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.

from taichi.lang.util import taichi_scope
from taichi.nw import tensors as t
from taichi.nw.tensors import _at as at


@taichi_scope
def voigt_average_bulk_modulus(C):
    """Return I:C:I / 9 for a 6x6 Mandel stiffness, including anisotropic C."""
    name = "voigt_average_bulk_modulus"
    C, _, dt = t._operand(name, "C", C, ((6, 6),))
    return t._sum([at(C, i, j) for i in range(3) for j in range(3)]) / t._const(dt, 9.0)
