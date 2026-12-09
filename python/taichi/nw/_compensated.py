# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Compensated summation steps that keep their accuracy under fast math.

Kahan or Neumaier summation written as Taichi code depends on the exact order
of its additions. Taichi compiles with ``fast_math=True`` by default, which
lets LLVM reassociate those additions and cancel the compensation; the result
then equals a plain sum. These steps run as native bodies of the runtime
module instead, whose instructions carry no fast-math flags, so they compute
the written arithmetic whatever ``fast_math`` the kernel uses.

Use inside a kernel or ``ti.func``, typically in one thread folding a short
sequence (for example P partial sums)::

    s = ti.cast(0, dtype)
    c = ti.cast(0, dtype)
    for k in range(n):
        s, c = _compensated.neumaier_step(s, c, terms[k])
    out[None] = s + c

``s``, ``c`` and the term must all be f32 or all f64 scalars. The final
``s + c`` is one addition of two values that the compiler cannot see into
(the step stays a call by default), so fast math cannot rewrite it.
Arithmetic may flush subnormal inputs or results on arm64 (f32/f64)
and CUDA (f32), and subnormal results on x64 (f32/f64).

Native on x64, arm64 and CUDA; other backends and differentiated kernels raise
``TaichiSyntaxError`` when the kernel is compiled.
"""

from taichi.lang.util import taichi_scope as _taichi_scope
from taichi.nw import _native


@_taichi_scope
def kahan_step(running_sum, compensation, term):
    """One step of Kahan summation; returns the new ``(running_sum, compensation)``.

    ``y = term + compensation``, ``t = running_sum + y``,
    ``compensation = y - (t - running_sum)``, ``running_sum = t``. Accurate
    while no term is much larger than the running sum; use
    :func:`neumaier_step` otherwise.
    """
    new_sum, new_compensation = _native.insert(
        "compensated_kahan_step", (running_sum, compensation, term), "ti.nw._compensated.kahan_step"
    )
    return new_sum, new_compensation


@_taichi_scope
def neumaier_step(running_sum, compensation, term):
    """One step of Neumaier summation; returns the new ``(running_sum, compensation)``.

    ``t = running_sum + term``; the rounding error of that addition, computed
    from the operand of larger magnitude, is added to ``compensation``;
    ``running_sum = t``. Unlike Kahan's step it stays accurate when a term
    exceeds the running sum.
    """
    new_sum, new_compensation = _native.insert(
        "compensated_neumaier_step", (running_sum, compensation, term), "ti.nw._compensated.neumaier_step"
    )
    return new_sum, new_compensation


__all__ = ["kahan_step", "neumaier_step"]
