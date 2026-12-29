# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Kinematics and stress measures, called inside kernels and ``ti.func``.

Scope: strain measures, pull-backs of stresses and
tangents, Hughes-Winget increments and rank-one jumps. Material laws are
not part of the engine; an operation here computes kinematic or stress
quantities from the tensors it is given and nothing else.

Conventions shared by every operation of the module:

* Operands are plain tensors, fields and counts (Taichi matrices, vectors,
  scalars, fields and Python integers). No operation takes an application's
  objects, enums or configuration.
* Velocity gradients use node-by-three midpoint spatial shape gradients.
* Arithmetic is done in the dtype of the operands (f32 or f64); constants are
  formed in that dtype and nothing is promoted to a wider type.
* Symmetric second-order tensors as 6-vectors and fourth-order tensors as 6x6
  matrices use the pair order of :data:`taichi.nw.tensors.MANDEL_PAIRS`
  (``xx, yy, zz, xy, xz, yz``). An operation that takes or returns another
  layout (Voigt, engineering shear) says so in its name.
* An operation that can fail returns an i32 status as the operations of
  :mod:`taichi.nw.solvers` do: ``STATUS_OK`` (0) on success, a non-zero code
  documented with the operation otherwise. The codes are those of the
  shared list in ``taichi.nw._status``: -1, 0 and 2 as in every module, any
  other code unique across modules (16 and above), never 1 or 3. Operations
  do not raise inside kernels and do not clamp invalid input silently: the
  status reports it.

``ti.nw.capabilities()`` lists the operations of this module under keys
``"kinematics.<name>"``, each with its ``tier``.
"""

from taichi.nw._kin_hw import hw_increment, hw_increment_velocity, hw_pk1_jvp
from taichi.nw._kin_jump import admissible_rank1_jump
from taichi.nw._kin_material import pk2_to_pk1_tangent
from taichi.nw._kin_pullback import pk1_to_pk2_pullback, spatial_pullback_jvp, spatial_to_pk2
from taichi.nw._kin_strain import green_strain
from taichi.nw._kin_tangent import hw_pk1_tangent
from taichi.nw._status import STATUS_INVERTED, STATUS_NONFINITE, STATUS_OK, STATUS_OUTSIDE_BOUNDS, STATUS_SINGULAR

__all__ = [
    "STATUS_INVERTED",
    "STATUS_NONFINITE",
    "STATUS_OK",
    "STATUS_OUTSIDE_BOUNDS",
    "STATUS_SINGULAR",
    "admissible_rank1_jump",
    "green_strain",
    "hw_increment",
    "hw_increment_velocity",
    "hw_pk1_jvp",
    "hw_pk1_tangent",
    "pk1_to_pk2_pullback",
    "pk2_to_pk1_tangent",
    "spatial_pullback_jvp",
    "spatial_to_pk2",
]
