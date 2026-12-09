# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Insertion of native tensor operations (the typed NwTensorOpStmt) into a kernel.

Each operation runs a native body that is compiled into the runtime of the CPU
(x64, arm64) and CUDA backends; the calling kernel's IR holds one statement for
it. Other backends and differentiated kernels raise an error when the kernel is
compiled; nothing falls back silently.
"""

from taichi._lib import core as _ti_core
from taichi.lang import impl
from taichi.lang.enums import AutodiffMode
from taichi.lang.exception import TaichiSyntaxError
from taichi.lang.expr import Expr, make_expr_group

# Backends whose runtime carries the native bodies.
NATIVE_ARCHS = ("x64", "arm64", "cuda")

# Whether LLVM may inline a native body into the calling task. "default" takes
# the engine's choice per operation and backend: the Mandel transform and its
# accumulating form are inlined on CUDA and stay calls on the CPU; the LU
# factorizations and solves are inlined everywhere; the full transform and the
# compensated summation steps stay calls everywhere.
# "outline" keeps every operation a call and "inline" lets LLVM inline every
# one, on every backend.
_INLINE_POLICIES = {"default": 0, "inline": 1, "outline": 2}
_inline_policy = "default"


def set_inline_policy(policy):
    """Select the inlining of native bodies for kernels compiled from now on.

    For compile-cost measurements, and "outline" to keep the LU factorizations
    and solves calls, as they were by default before capabilities version 20
    (this also makes every other operation a call). The policy becomes part of
    each kernel's cache key. Returns the previous policy.
    """
    global _inline_policy
    if policy not in _INLINE_POLICIES:
        raise ValueError(f"inline policy must be one of {sorted(_INLINE_POLICIES)}, got {policy!r}")
    previous, _inline_policy = _inline_policy, policy
    return previous


def get_inline_policy():
    return _inline_policy


def arch_name(arch):
    return _ti_core.arch_name(arch)


def check_native_arch(public_name):
    """Raise unless the current program's backend carries the native bodies.

    Also called from Python scope, so that an operation built on native steps
    fails at its call rather than when its kernel is compiled.
    """
    arch = arch_name(impl.current_cfg().arch)
    if arch not in NATIVE_ARCHS:
        raise TaichiSyntaxError(
            f"{public_name} has a native implementation only on {', '.join(NATIVE_ARCHS)}; "
            f"the current backend is {arch}."
        )


def check_native_context(public_name):
    """Raise unless the kernel being compiled can call a native body."""
    runtime = impl.get_runtime()
    check_native_arch(public_name)
    kernel = runtime.current_kernel
    if kernel is not None and kernel.autodiff_mode in (AutodiffMode.FORWARD, AutodiffMode.REVERSE):
        raise TaichiSyntaxError(
            f"{public_name} has no derivative: it cannot be used in a kernel compiled for automatic "
            "differentiation. Use a differentiable implementation in such kernels."
        )


def insert(op_name, inputs, public_name):
    """Insert native operation ``op_name`` on ``inputs``; return its output variables."""
    check_native_context(public_name)
    runtime = impl.get_runtime()
    exprs = [Expr(value) for value in inputs]
    outputs = runtime.compiling_callable.ast_builder().insert_nw_tensor_op(
        op_name,
        make_expr_group(exprs),
        _INLINE_POLICIES[_inline_policy],
        _ti_core.DebugInfo(runtime.get_current_src_info()),
    )
    return [Expr(output) for output in outputs]
