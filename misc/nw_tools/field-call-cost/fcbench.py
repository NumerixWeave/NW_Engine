# Copyright 2026 Shmuel Osovski. Licensed under the Apache License, Version 2.0.
"""Time per call of the ti.nw.linalg field operations, split into preparation and launch."""
import argparse
from collections import Counter
import contextlib
import ctypes
import gc
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import taichi as ti
from taichi.nw import linalg as la


SHAPES = {"scalar": (), "vec3": (3,), "vec6": (6,), "mat3": (3, 3), "mat9": (9, 9)}
OPS = ("copy", "fill", "scale", "axpy", "axpby", "dot", "norm_sq", "norm", "max_abs")
REDUCTIONS = ("dot", "norm_sq", "norm", "max_abs")
# Not an operation: the plain copy kernel with one kind of argument added at a time.
LADDER = "launch_ladder"
# Not an operation: one dot product with another loop bound, argument kind or way to the result.
REDUCTION_LADDER = "reduction_ladder"
X0, Y0 = 1.5, 0.5
# --breakdown: the operations per dtype, the field, and the times the three forms of a call alternate.
BREAKDOWN = {"f64": ("copy", "fill", "axpy", "dot"), "f32": ("dot",)}
BREAKDOWN_SHAPE = (32, 32, 32)
ROUNDS = 5
clock = time.perf_counter_ns


def make_field(element_shape, fp, n):
    if not element_shape:
        return ti.field(fp, shape=n)
    if len(element_shape) == 1:
        return ti.Vector.field(element_shape[0], fp, shape=n)
    return ti.Matrix.field(*element_shape, fp, shape=n)


def engine_calls(x, y, out):
    return {
        "copy": lambda: la.copy(y, x),
        "fill": lambda: la.fill(y, 0.25),
        "scale": lambda: la.scale(0.999, y),
        "axpy": lambda: la.axpy(1e-3, x, y),
        "axpby": lambda: la.axpby(1e-3, x, 0.999, y),
        "dot": lambda: la.dot_into(out, x, y),
        "norm_sq": lambda: la.norm_sq_into(out, x),
        "norm": lambda: la.norm_into(out, x),
        "max_abs": lambda: la.max_abs_into(out, x),
    }


def plain_calls(x, y, out, fp, scalar):
    """The same operations as kernels that take the fields as template arguments."""

    @ti.kernel
    def copy(y: ti.template(), x: ti.template()):
        for i in y:
            y[i] = x[i]

    @ti.kernel
    def fill(y: ti.template(), a: ti.f64):
        for i in y:
            y[i] = ti.zero(y[i]) + ti.cast(a, fp)

    @ti.kernel
    def scale(a: ti.f64, y: ti.template()):
        for i in y:
            y[i] = ti.cast(a, fp) * y[i]

    @ti.kernel
    def axpy(a: ti.f64, x: ti.template(), y: ti.template()):
        for i in y:
            y[i] = y[i] + ti.cast(a, fp) * x[i]

    @ti.kernel
    def axpby(a: ti.f64, x: ti.template(), b: ti.f64, y: ti.template()):
        for i in y:
            y[i] = ti.cast(b, fp) * y[i] + ti.cast(a, fp) * x[i]

    @ti.kernel
    def dot(out: ti.template(), x: ti.template(), y: ti.template(), root: ti.template()):
        total = ti.cast(0, fp)
        for i in x:
            if ti.static(scalar):
                total += x[i] * y[i]
            else:
                total += (x[i] * y[i]).sum()
        if ti.static(root):
            total = ti.sqrt(total)
        out[None] = total

    @ti.kernel
    def max_abs(out: ti.template(), x: ti.template()):
        m = ti.cast(0, fp)
        for i in x:
            if ti.static(scalar):
                ti.atomic_max(m, ti.abs(x[i]))
            else:
                ti.atomic_max(m, ti.abs(x[i]).max())
        out[None] = m

    return {
        "copy": lambda: copy(y, x),
        "fill": lambda: fill(y, 0.25),
        "scale": lambda: scale(0.999, y),
        "axpy": lambda: axpy(1e-3, x, y),
        "axpby": lambda: axpby(1e-3, x, 0.999, y),
        "dot": lambda: dot(out, x, y, False),
        "norm_sq": lambda: dot(out, x, x, False),
        "norm": lambda: dot(out, x, x, True),
        "max_abs": lambda: max_abs(out, x),
    }


def ladder_calls(x, y, out, fp, element_shape, n):
    """``{name: (call, templates, arrays, scalars)}``: ``y <- x`` with other arguments or another loop bound.

    Most variants copy x to y. The runtime-bound variant reads its count, and views_coefficients
    computes a weighted sum.
    """

    @ti.kernel
    def base(y: ti.template(), x: ti.template()):
        for i in y:
            y[i] = x[i]

    @ti.kernel
    def template1(y: ti.template(), x: ti.template(), u: ti.template()):
        for i in y:
            y[i] = x[i]

    @ti.kernel
    def template3(y: ti.template(), x: ti.template(), u: ti.template(), v: ti.template(), w: ti.template()):
        for i in y:
            y[i] = x[i]

    @ti.kernel
    def scalar1(y: ti.template(), x: ti.template(), a: ti.f64):
        for i in y:
            y[i] = x[i]

    @ti.kernel
    def array1(y: ti.template(), x: ti.template(), a: ti.types.ndarray()):
        for i in y:
            y[i] = x[i]

    @ti.kernel
    def array4(y: ti.template(), x: ti.template(), a: ti.types.ndarray(), b: ti.types.ndarray(),
               c: ti.types.ndarray(), d: ti.types.ndarray()):
        for i in y:
            y[i] = x[i]

    @ti.kernel
    def runtime_bound(y: ti.template(), x: ti.template(), count: ti.i32):
        for i in range(count):
            y[i] = x[i]

    @ti.kernel
    def views(y: ti.types.ndarray(), x: ti.types.ndarray()):
        for i in range(y.shape[0]):
            y[i] = x[i]

    @ti.kernel
    def views_constant_bound(y: ti.types.ndarray(), x: ti.types.ndarray()):
        for i in range(n):
            y[i] = x[i]

    @ti.kernel
    def views_scalar2(y: ti.types.ndarray(), x: ti.types.ndarray(), a: ti.f64, b: ti.f64):
        for i in range(y.shape[0]):
            y[i] = x[i]

    @ti.kernel
    def views_template7(y: ti.types.ndarray(), x: ti.types.ndarray(), a: ti.template(), b: ti.template(),
                        c: ti.template(), d: ti.template(), e: ti.template(), f: ti.template(), g: ti.template()):
        for i in range(y.shape[0]):
            y[i] = x[i]

    @ti.kernel
    def views_coefficients(y: ti.types.ndarray(), x: ti.types.ndarray(), a: ti.f64, b: ti.f64):
        ca = ti.cast(a, fp)
        cb = ti.cast(b, fp)
        for i in range(y.shape[0]):
            y[i] = cb * y[i] + ca * x[i]

    # The fields are materialized and alive, so their views stay valid here.
    view_x, view_y, view_out = la._view(x, element_shape), la._view(y, element_shape), la._view(out, ())
    flags = (False, False, False, False)
    return {
        "base": (lambda: base(y, x), 2, 0, 0),
        "template_field": (lambda: template1(y, x, out), 3, 0, 0),
        "template_none": (lambda: template1(y, x, None), 3, 0, 0),
        "template_values": (lambda: template3(y, x, "copy", (False, False, False, False), fp), 5, 0, 0),
        "scalar": (lambda: scalar1(y, x, 1.0), 2, 0, 1),
        "array": (lambda: array1(y, x, view_out), 2, 1, 0),
        "array_x4": (lambda: array4(y, x, view_out, view_out, view_out, view_out), 2, 4, 0),
        "runtime_bound": (lambda: runtime_bound(y, x, n), 2, 0, 1),
        "views": (lambda: views(view_y, view_x), 0, 2, 0),
        "views_constant_bound": (lambda: views_constant_bound(view_y, view_x), 0, 2, 0),
        "views_scalar_x2": (lambda: views_scalar2(view_y, view_x, 1.0, 1.0), 0, 2, 2),
        "views_template_x7": (
            lambda: views_template7(view_y, view_x, None, None, None, None, "copy", flags, fp), 7, 2, 0),
        "views_coefficients": (lambda: views_coefficients(view_y, view_x, 1e-3, 0.999), 0, 2, 2),
    }


def reduction_calls(x, y, out, fp, element_shape, n):
    """``{name: call}``: the dot product of x and y, and its parts, each timed alone."""
    scalar = element_shape == ()

    @ti.func
    def term(x: ti.template(), y: ti.template(), i):
        if ti.static(scalar):
            return x[i] * y[i]
        return (x[i] * y[i]).sum()

    @ti.kernel
    def store(out: ti.template(), a: ti.f64):
        out[None] = ti.cast(a, fp)

    @ti.kernel
    def to_field(out: ti.template(), x: ti.template(), y: ti.template()):
        total = ti.cast(0, fp)
        for i in x:
            total += term(x, y, i)
        out[None] = total

    @ti.kernel
    def to_python(x: ti.template(), y: ti.template()) -> fp:
        total = ti.cast(0, fp)
        for i in x:
            total += term(x, y, i)
        return total

    @ti.kernel
    def runtime_bound(out: ti.template(), x: ti.template(), y: ti.template(), count: ti.i32):
        total = ti.cast(0, fp)
        for i in range(count):
            total += term(x, y, i)
        out[None] = total

    @ti.kernel
    def views(out: ti.types.ndarray(), x: ti.types.ndarray(), y: ti.types.ndarray()):
        total = ti.cast(0, fp)
        for i in range(x.shape[0]):
            total += term(x, y, i)
        out[0] = total

    @ti.kernel
    def views_constant_bound(out: ti.types.ndarray(), x: ti.types.ndarray(), y: ti.types.ndarray()):
        total = ti.cast(0, fp)
        for i in range(n):
            total += term(x, y, i)
        out[0] = total

    def to_field_and_read():
        to_field(out, x, y)
        return out[None]

    view_x, view_y, view_out = la._view(x, element_shape), la._view(y, element_shape), la._view(out, ())
    return {
        "store_only": lambda: store(out, 1.0),
        "host_read_only": lambda: out[None],
        "plain_to_field": lambda: to_field(out, x, y),
        "plain_to_python": lambda: to_python(x, y),
        "plain_to_field_and_read": to_field_and_read,
        "runtime_bound": lambda: runtime_bound(out, x, y, n),
        "views": lambda: views(view_out, view_x, view_y),
        "views_constant_bound": lambda: views_constant_bound(view_out, view_x, view_y),
        "engine_atomic": lambda: la.dot_into(out, x, y),
        "engine_kahan": lambda: la.dot_into(out, x, y, reduction_mode="kahan"),
        "engine_neumaier": lambda: la.dot_into(out, x, y, reduction_mode="neumaier"),
    }


class LaunchStub:
    """Replaces the ways into a Taichi kernel by a recorder while active.

    An operation called inside does its checks and forms its arguments, but launches nothing.
    The recorder intercepts positional kernel calls only. Calls with ``views=`` raise TypeError.
    ``name`` is the kernel function of the
    last launch it asked for, ``args`` are the arguments and ``launch()``
    makes that launch, through the way the operation took.
    """

    def __init__(self):
        self.name = self.args = self.launch = None

    def __enter__(self):
        ways = kernel_entries()
        self._replaced = replaced(ti.lang.kernel_impl.Kernel, {name: self._recorder(way) for name, way in ways.items()})
        self._replaced.__enter__()
        return self

    def __exit__(self, *exc):
        self._replaced.__exit__(*exc)

    def _recorder(self, way):
        def record(kernel, *args):
            self.name, self.args = kernel.func.__name__, args
            self.launch = lambda: way(kernel, *args)

        return record


def measure(call, calls, repeats):
    """Median microseconds per call: ``(until the calls returned, until the device was done)``."""
    issue, total = [], []
    for _ in range(repeats):
        ti.sync()
        start = time.perf_counter()
        for _ in range(calls):
            call()
        returned = time.perf_counter()
        ti.sync()
        done = time.perf_counter()
        issue.append((returned - start) * 1e6 / calls)
        total.append((done - start) * 1e6 / calls)
    return statistics.median(issue), statistics.median(total)


def observed(op, call, x, y, out):
    """One result of ``call`` from the fixed initial values: the reduction, or the first element of y."""
    x.fill(X0)
    y.fill(Y0)
    call()
    if op in REDUCTIONS:
        return float(out[None])
    first = y[0]
    return float(first if isinstance(first, (int, float)) else np.asarray(first.to_numpy()).flat[0])


def worker(args):
    fp = getattr(ti, args.dtype)
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=fp, offline_cache=False)
    element_shape = SHAPES[args.shape]
    x, y = make_field(element_shape, fp, args.elements), make_field(element_shape, fp, args.elements)
    out = ti.field(fp, shape=())
    engine = engine_calls(x, y, out)
    plain = plain_calls(x, y, out, fp, element_shape == ())
    counts = getattr(la, "_build_counts", None)
    stub = LaunchStub()
    case = dict(shape=args.shape, components=int(np.prod(element_shape, dtype=int)), elements=args.elements,
                dtype=args.dtype, arch=args.arch, calls=args.calls, repeats=args.repeats,
                taichi_commit=ti._lib.core.get_commit_hash())

    def write(**record):
        with args.out.open("a") as file:
            print(json.dumps({**record, **case}, allow_nan=False), file=file)

    for op in args.ops:
        if op == LADDER:
            x.fill(X0)
            y.fill(Y0)
            out.fill(0.0)
            ladder = ladder_calls(x, y, out, fp, element_shape, args.elements)
            for call, *_ in ladder.values():
                for _ in range(args.calls):
                    call()
            for variant, (call, templates, arrays, scalars) in ladder.items():
                launch, synced = measure(call, args.calls, args.repeats)
                write(op=op, variant=variant, templates=templates, arrays=arrays, scalars=scalars,
                      launch_us=launch, launch_synced_us=synced)
            continue
        if op == REDUCTION_LADDER:
            x.fill(X0)
            y.fill(Y0)
            out.fill(0.0)
            # The largest number of blocks of a CUDA launch of a range loop.
            grid = getattr(ti.lang.impl.current_cfg(), "saturating_grid_dim", None)
            for variant, call in reduction_calls(x, y, out, fp, element_shape, args.elements).items():
                for _ in range(args.calls):
                    call()
                launch, synced = measure(call, args.calls, args.repeats)
                write(op=op, variant=variant, launch_us=launch, launch_synced_us=synced, saturating_grid_dim=grid,
                      value=float(out[None]))
            continue
        # The observed calls compile both kernels and fill what the engine keeps.
        values = {"engine": observed(op, engine[op], x, y, out), "plain": observed(op, plain[op], x, y, out)}
        for call in (engine[op], plain[op]):
            for _ in range(args.calls):
                call()
        before = dict(counts) if counts is not None else None
        engine_issue, engine_total = measure(engine[op], args.calls, args.repeats)
        timed = args.calls * args.repeats
        built = None if before is None else {k: (counts[k] - before[k]) / timed for k in before}
        plain_issue, plain_total = measure(plain[op], args.calls, args.repeats)
        with stub:
            prepare, _ = measure(engine[op], args.calls, args.repeats)
        # The arguments of the last recorded launch; the fields are still alive.
        launch, launch_synced = measure(stub.launch, args.calls, args.repeats)
        write(op=op, engine_us=engine_issue, engine_synced_us=engine_total, plain_us=plain_issue,
              plain_synced_us=plain_total, prepare_us=prepare, launch_us=launch, launch_synced_us=launch_synced,
              kernel=stub.name, arrays=sum(type(a).__name__ == "_FieldView" for a in stub.args),
              built_per_call=built, values=values)


def plain_grid_calls(x, y, out, fp):
    """The operations of --breakdown as plain kernels over a field of any dimension."""

    @ti.kernel
    def copy(y: ti.template(), x: ti.template()):
        for I in ti.grouped(y):
            y[I] = x[I]

    @ti.kernel
    def fill(y: ti.template(), a: ti.f64):
        for I in ti.grouped(y):
            y[I] = ti.cast(a, fp)

    @ti.kernel
    def axpy(a: ti.f64, x: ti.template(), y: ti.template()):
        for I in ti.grouped(y):
            y[I] = y[I] + ti.cast(a, fp) * x[I]

    @ti.kernel
    def dot(out: ti.template(), x: ti.template(), y: ti.template()):
        total = ti.cast(0, fp)
        for I in ti.grouped(x):
            total += x[I] * y[I]
        out[None] = total

    return {
        "copy": lambda: copy(y, x),
        "fill": lambda: fill(y, 0.25),
        "axpy": lambda: axpy(1e-3, x, y),
        "dot": lambda: dot(out, x, y),
    }


@contextlib.contextmanager
def replaced(cls, attributes):
    """Other attributes on a class while active."""
    kept = {name: cls.__dict__[name] for name in attributes}
    for name, value in attributes.items():
        setattr(cls, name, value)
    try:
        yield
    finally:
        for name, value in kept.items():
            setattr(cls, name, value)


def kernel_entries():
    """``{name: function}``: the methods through which a call enters a Taichi kernel.

    ``_launch_instance`` selects the compiled instance by key instead of examining the
    arguments. Engines without it use ``__call__``.
    """
    methods = vars(ti.lang.kernel_impl.Kernel)
    return {name: methods[name] for name in ("__call__", "_launch_instance") if name in methods}


def make_replay(marks, spans):
    """The methods of :func:`kernel_entries` with ``Kernel.launch_kernel``, step by step with clock readings in between.

    A copy of these functions in taichi/lang/kernel_impl.py for kernels without
    a return value whose arguments are templates, field views and numbers;
    anything else raises. Keep it in step with them. Appends one tuple per call
    to each list, after the readings it holds; that in ``spans`` ends with the
    name of the method.
    """
    from taichi.lang import kernel_impl as ki  # pylint: disable=C0415
    from taichi.lang import shell  # pylint: disable=C0415

    AutodiffMode, ArgPackType, _FieldView, template = ki.AutodiffMode, ki.ArgPackType, ki._FieldView, ki.template
    _process_args, is_signed, cook_dtype = ki._process_args, ki.is_signed, ki.cook_dtype
    impl, ndarray_type, primitive_types = ki.impl, ki.ndarray_type, ki.primitive_types

    def launch_kernel(self, t_kernel, *args):
        assert len(args) == len(self.arguments), f"{len(self.arguments)} arguments needed but {len(args)} provided"
        tmps = []
        callbacks = []
        actual_argument_slot = 0
        setter_ns = setter_calls = 0
        t_context = clock()
        launch_ctx = t_kernel.make_launch_context()
        t_arguments = clock()
        max_arg_num = 64
        exceed_max_arg_num = False

        # launch_kernel forms these functions in every call. None of them is
        # used for the arguments accepted here, so only their creation is copied.
        def set_arg_ndarray():
            return launch_ctx

        def set_arg_texture():
            return launch_ctx

        def set_arg_rw_texture():
            return launch_ctx

        def set_arg_ext_array():
            return launch_ctx, tmps, callbacks, self

        def set_arg_matrix():
            return launch_ctx

        def set_arg_sparse_matrix_builder():
            return launch_ctx

        set_later_list = []

        def recursive_set_args(needed, provided, v, indices, recurse):
            in_argpack = len(indices) > 1
            nonlocal actual_argument_slot, exceed_max_arg_num, set_later_list, setter_ns, setter_calls
            if actual_argument_slot >= max_arg_num:
                exceed_max_arg_num = True
                return 0
            actual_argument_slot += 1
            if isinstance(needed, ArgPackType):
                # Names the functions that the original can call, so that
                # forming this function costs the same.
                raise NotImplementedError((recurse, set_arg_ndarray, set_arg_texture, set_arg_rw_texture,
                                           set_arg_ext_array, set_arg_matrix, set_arg_sparse_matrix_builder))
            if id(needed) in primitive_types.real_type_ids:
                if not isinstance(v, (float, int, np.floating, np.integer)):
                    raise TypeError(provided)
                if in_argpack:
                    return 1
                v = float(v)
                start = clock()
                launch_ctx.set_arg_float(indices, v)
                setter_ns += clock() - start
                setter_calls += 1
                return 1
            if id(needed) in primitive_types.integer_type_ids:
                if not isinstance(v, (int, np.integer)):
                    raise TypeError(provided)
                if in_argpack:
                    return 1
                setter = launch_ctx.set_arg_int if is_signed(cook_dtype(needed)) else launch_ctx.set_arg_uint
                v = int(v)
                start = clock()
                setter(indices, v)
                setter_ns += clock() - start
                setter_calls += 1
                return 1
            raise NotImplementedError(f"argument {needed}")

        template_num = 0
        for i, val in enumerate(args):
            needed_ = self.arguments[i].annotation
            if isinstance(needed_, template):
                template_num += 1
                continue
            if (
                type(val) is _FieldView
                and isinstance(needed_, ndarray_type.NdarrayType)
                and actual_argument_slot < max_arg_num
            ):
                actual_argument_slot += 1
                start = clock()
                launch_ctx.set_arg_external_array_with_shape((i - template_num,), val.ptr, val.nbytes, val.shape, 0)
                setter_ns += clock() - start
                setter_calls += 1
                continue
            recursive_set_args(needed_, type(val), val, (i - template_num,), recursive_set_args)

        for i, (set_arg_func, params) in enumerate(set_later_list):
            set_arg_func((len(args) - template_num + i,), *params)
        if exceed_max_arg_num:
            raise NotImplementedError("too many arguments")

        prog = impl.get_runtime().prog
        t_compile = clock()
        compiled_kernel_data = prog.compile_kernel(prog.config(), prog.get_device_caps(), t_kernel)
        t_launch = clock()
        prog.launch_kernel(compiled_kernel_data, launch_ctx)
        t_launched = clock()

        ret = None
        ret_dt = self.return_type
        has_ret = ret_dt is not None
        if has_ret or self.has_print or callbacks:
            raise NotImplementedError("a return value, print or callback")
        marks.append((t_context, t_arguments, t_compile, t_launch, t_launched, setter_ns, setter_calls))
        return ret

    def call(self, *args, **kwargs):
        t_start = clock()
        args = _process_args(self, args, kwargs)
        if self.runtime.fwd_mode_manager and not self.runtime.grad_replaced:
            raise NotImplementedError("forward mode")
        if (
            self.autodiff_mode in (AutodiffMode.NONE, AutodiffMode.VALIDATION)
            and self.runtime.target_tape
            and not self.runtime.grad_replaced
        ):
            raise NotImplementedError("tape")
        if self.autodiff_mode != AutodiffMode.NONE and impl.current_cfg().opt_level == 0:
            raise NotImplementedError("gradient kernel")
        key = self.ensure_compiled(*args)
        kernel_cpp = self.compiled_kernels[key]
        ret = launch_kernel(self, kernel_cpp, *args)
        t_end = clock()
        spans.append((t_start, t_end, "__call__"))
        return ret

    def launch_views(kernel, kernel_cpp, args, views):
        # A repeated launch through the contexts of ki._ViewLaunches, after
        # the first one has filled its state.
        if kernel.return_type is not None or kernel.has_print or len(args) != len(kernel.arguments):
            raise NotImplementedError("a return value or print")
        bound, numbers, places, free = views.state
        if bound is not kernel_cpp:
            raise NotImplementedError("the first launch through kept views")
        for position, _, kind, _ in numbers:
            if type(args[position]) is not kind:
                raise NotImplementedError("a number of another type")
        setter_ns = setter_calls = 0
        t_context = clock()
        try:
            launch_ctx, last = free.pop()
        except IndexError:
            raise NotImplementedError("a nested launch") from None
        t_arguments = clock()
        for position, index, _, setter in numbers:
            value = args[position]
            if last is None or value is not last[position]:
                start = clock()
                getattr(launch_ctx, setter)(index, value)
                setter_ns += clock() - start
                setter_calls += 1
        prog = impl.get_runtime().prog
        t_compile = clock()
        compiled_kernel_data = prog.compile_kernel(prog.config(), prog.get_device_caps(), kernel_cpp)
        t_launch = clock()
        prog.launch_kernel(compiled_kernel_data, launch_ctx)
        t_launched = clock()
        free.append((launch_ctx, args))
        marks.append((t_context, t_arguments, t_compile, t_launch, t_launched, setter_ns, setter_calls))

    def launch_instance(self, key, *args, views=None):
        t_start = clock()
        runtime = self.runtime
        if runtime.target_tape is None and runtime.fwd_mode_manager is None:
            if runtime._has_pending_fields():
                runtime.materialize()
            kernel_cpp = self.compiled_kernels.get(key)
            if kernel_cpp is not None:
                ret = None
                if views is None:
                    ret = launch_kernel(self, kernel_cpp, *args)
                else:
                    launch_views(self, kernel_cpp, args, views)
                if shell.pybuf_enabled:
                    raise NotImplementedError("the print buffer of a graphical shell")
                t_end = clock()
                spans.append((t_start, t_end, "_launch_instance"))
                return ret
        raise NotImplementedError("a call without a compiled instance, or while recording")

    copies = {"__call__": call, "_launch_instance": launch_instance}
    return {name: copies[name] for name in kernel_entries()}


def clock_cost():
    """Nanoseconds between two readings of the clock with nothing in between."""
    means = []
    for _ in range(21):
        total = 0
        for _ in range(1000):
            start = clock()
            total += clock() - start
        means.append(total / 1000)
    return statistics.median(means)


def replay_parts(marks, spans, cost):
    """Mean microseconds per call of each step, without the clock readings: one per interval, two per setter."""
    parts = Counter()
    for (context, arguments, compile_, launch, launched, setter_ns, setters), (start, end, _) in zip(marks, spans):
        parts["lookup"] += context - start - cost
        parts["make_launch_context"] += arguments - context - cost
        parts["setters"] += setter_ns - setters * cost
        parts["argument_python"] += compile_ - arguments - setter_ns - (setters + 1) * cost
        parts["compile_kernel"] += launch - compile_ - cost
        parts["launch"] += launched - launch - cost
        parts["after_launch"] += end - launched - cost
    return {name: ns / 1e3 / len(marks) for name, ns in parts.items()}


def timed_batch(call, calls):
    """Microseconds per call ``(calls, sync, garbage collection)`` of one batch; the collector must be off."""
    ti.sync()
    gc.collect(0)
    start = clock()
    for _ in range(calls):
        call()
    returned = clock()
    ti.sync()
    done = clock()
    gc.collect(0)
    collected = clock()
    return tuple(ns / 1e3 / calls for ns in (returned - start, done - returned, collected - done))


def binding_calls(call):
    """The calls into C++ that one ``call`` makes to check its fields and to prepare and launch its kernel.

    Each with what two calls can be compared by: the arguments of a setter,
    the kernel, the component whose tree is asked for, and for the launch
    whether it got the compiled kernel and the context that were made for it.
    """
    core = ti._lib.core
    log = []
    results = {}

    def recorder(name, function, keep):
        def record(obj, *args):
            log.append((name, keep(obj, args)))
            results[name] = function(obj, *args)
            return results[name]

        return record

    setters = {name: recorder(name, getattr(core.KernelLaunchContext, name), lambda obj, args: args)
               for name in vars(core.KernelLaunchContext) if name.startswith("set_")}
    keep = {
        "config": lambda obj, args: None,
        "get_device_caps": lambda obj, args: None,
        "compile_kernel": lambda obj, args: args[-1],  # the C++ kernel; compared by identity
        "launch_kernel": lambda obj, args: (args[0] is results["compile_kernel"],
                                            args[1] is results.get("make_launch_context")),
        # By id: the expression belongs to a live field, and == may not be a comparison.
        "field_tree_generation": lambda obj, args: id(args[0]),
    }
    program = {name: recorder(name, getattr(core.Program, name), k) for name, k in keep.items()
               if hasattr(core.Program, name)}
    context = {"make_launch_context": recorder(
        "make_launch_context", core.Kernel.make_launch_context, lambda obj, args: obj)}
    with replaced(core.KernelLaunchContext, setters), replaced(core.Program, program), replaced(core.Kernel, context):
        call()
    return log


SCOPE_LINE = re.compile(
    r"^( *)[\d.]+ +(?:ns|us|ms|s|m|h) +(?:[\d.]+% +)?(\S.*?) *\[(\d+) x +([\d.]+) +(ns|us|ms|s|m|h)\]$")
MICROSECONDS = {"ns": 1e-3, "us": 1.0, "ms": 1e3, "s": 1e6, "m": 6e7, "h": 3.6e9}


def scoped_profile(call, calls):
    """``{path: {per_call, us}}`` of the scopes of the C++ scoped profiler that ``calls`` calls pass.

    The profiler can only print, so its output is taken from file descriptor 1.
    None on Windows, where the C library is not reached this way.
    """
    if os.name == "nt":
        return None
    libc = ctypes.CDLL(None)
    ti.sync()
    ti.profiler.clear_scoped_profiler_info()
    for _ in range(calls):
        call()
    ti.sync()
    with tempfile.TemporaryFile() as file:
        sys.stdout.flush()
        libc.fflush(None)
        stdout = os.dup(1)
        try:
            os.dup2(file.fileno(), 1)
            ti.profiler.print_scoped_profiler_info()
            libc.fflush(None)
        finally:
            os.dup2(stdout, 1)
            os.close(stdout)
        file.seek(0)
        text = re.sub(r"\x1b\[[\d;]*m", "", file.read().decode(errors="replace"))
    scopes, path = {}, []
    for line in text.splitlines():
        match = SCOPE_LINE.match(line.rstrip())
        if match is None:
            continue
        indent, name, samples, mean, unit = match.groups()
        # Four spaces per level; the number adds at most two to its left.
        path[len(indent) // 4 - 1:] = [name]
        scope = scopes.setdefault("/".join(path), {"per_call": 0.0, "us": 0.0})
        scope["per_call"] += int(samples) / calls
        scope["us"] += int(samples) * float(mean) * MICROSECONDS[unit] / calls
    return scopes


def breakdown(call, reset, result, calls, repeats, cost):
    """``(check, layers)`` of one call; ``layers`` is None when the replay does not do what the call does."""
    from taichi.lang.kernel_impl import Kernel  # pylint: disable=C0415

    marks, spans = [], []
    replay = make_replay(marks, spans)
    nothing = {name: lambda self, *args, **kwargs: None for name in replay}

    # Compile and fill what the engine keeps before anything is compared.
    reset()
    call()
    reset()
    public_log = binding_calls(call)
    public_result = result()
    reset()
    with replaced(Kernel, replay):
        replay_log = binding_calls(call)
    replay_result = result()
    setters = Counter(name for name, _ in public_log if name.startswith("set_"))
    same = dict(same_binding_calls=public_log == replay_log,
                same_result=bool(np.array_equal(public_result, replay_result)))
    check = dict(same, entry=spans[-1][-1] if spans else None)
    if not all(same.values()):
        return check, None

    public, wrapper, parts, sync_each, idle = [], [], [], [], []
    batches = -(-repeats // ROUNDS)
    gc.collect()
    gc.disable()
    try:
        for _ in range(ROUNDS):
            # The interpreter adapts to a replaced method during the first calls.
            timed_batch(call, calls)
            public += [timed_batch(call, calls) for _ in range(batches)]
            with replaced(Kernel, nothing):
                timed_batch(call, calls)
                wrapper += [timed_batch(call, calls)[0] for _ in range(batches)]
            with replaced(Kernel, replay):
                timed_batch(call, calls)
                for _ in range(batches):
                    marks.clear()
                    spans.clear()
                    timed_batch(call, calls)
                    parts.append(replay_parts(marks, spans, cost))
            for _ in range(batches):
                waited = empty = 0
                ti.sync()
                for _ in range(calls):
                    call()
                    start = clock()
                    ti.sync()
                    middle = clock()
                    ti.sync()
                    empty += clock() - middle
                    waited += middle - start
                sync_each.append((waited / calls - cost) / 1e3)
                idle.append((empty / calls - cost) / 1e3)
                gc.collect(0)
    finally:
        gc.enable()
    scopes = scoped_profile(call, calls)

    median = statistics.median
    host = [issue for issue, _, _ in public]
    replayed = [w + sum(p.values()) for w, p in zip(wrapper, parts)]
    difference = median(h - r for h, r in zip(host, replayed))
    low, _, high = statistics.quantiles(host, n=4)
    tolerance = max(0.1 * median(host), 1.0, high - low)
    check.update(public_us=median(host), public_synced_us=median(issue + sync for issue, sync, _ in public),
                 replay_us=median(replayed), difference_us=difference, tolerance_us=tolerance,
                 equivalent=abs(difference) <= tolerance, clock_ns=cost)

    def scopes_of(compiling):
        if scopes is None:
            return None
        return {path: scope for path, scope in scopes.items() if path.startswith("compile_kernel") == compiling}

    python = {name: median(p[name] for p in parts) for name in parts[0] if name != "launch"}
    layers = [
        dict(layer=1, name="wrapper", us=median(wrapper)),
        dict(layer=2, name="kernel_call", us=median(sum(p.values()) - p["launch"] for p in parts), parts=python,
             setter_calls=sum(setters.values()), setters=dict(setters), cpp_scopes=scopes_of(True),
             garbage_us=median(collect for _, _, collect in public)),
        dict(layer=3, name="cpp_launch", us=median(p["launch"] for p in parts), cpp_scopes=scopes_of(False)),
        dict(layer=4, name="sync", us=median(sync for _, sync, _ in public), after_each_call_us=median(sync_each),
             idle_us=median(idle)),
    ]
    return check, layers


def breakdown_worker(args):
    fp = getattr(ti, args.dtype)
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=fp, offline_cache=False)
    x, y = ti.field(fp, shape=BREAKDOWN_SHAPE), ti.field(fp, shape=BREAKDOWN_SHAPE)
    out = ti.field(fp, shape=())
    kinds = {"engine": engine_calls(x, y, out), "plain": plain_grid_calls(x, y, out, fp)}
    case = dict(field_shape=BREAKDOWN_SHAPE, dtype=args.dtype, arch=args.arch, calls=args.calls,
                repeats=-(-args.repeats // ROUNDS) * ROUNDS, python=sys.version.split()[0],
                taichi_commit=ti._lib.core.get_commit_hash())

    def reset():
        x.fill(X0)
        y.fill(Y0)
        out.fill(0.0)

    def result():
        return np.append(y.to_numpy().ravel(), out[None])

    cost = clock_cost()
    failed = False
    for op in args.ops:
        for kind, calls in kinds.items():
            check, layers = breakdown(calls[op], reset, result, args.calls, args.repeats, cost)
            failed |= layers is None
            with args.out.open("a") as file:
                for record in (dict(layer=0, name="check", **check), *(layers or ())):
                    print(json.dumps({"op": op, "kind": kind, **record, **case}, allow_nan=False), file=file)
    return int(failed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", required=True, choices=("cpu", "cuda"))
    p.add_argument("--shapes", nargs="+", choices=tuple(SHAPES), help="default: all")
    p.add_argument("--elements", nargs="+", type=int, help="default: 1000 1000000")
    p.add_argument("--dtypes", nargs="+", choices=("f32", "f64"), default=("f64", "f32"))
    p.add_argument("--ops", nargs="+", choices=OPS + (LADDER, REDUCTION_LADDER), help="default: all")
    p.add_argument("--breakdown", action="store_true",
                   help="time per layer of one call on a 32^3 scalar field; "
                        "default: copy fill axpy dot in f64, dot in f32")
    p.add_argument("--calls", type=int, default=50, help="calls per timed batch")
    p.add_argument("--repeats", type=int, default=20, help="timed batches")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.elements or (1,)) < 1 or args.calls < 1 or args.repeats < 1:
        p.error("elements, calls and repeats must be positive")
    env = os.environ.copy()
    env.pop("TI_ARCH", None)
    failed = False
    if args.breakdown:
        if args.shapes or args.elements:
            p.error("--breakdown has a fixed field: no --shapes or --elements")
        if not set(args.ops or ()) <= set(BREAKDOWN["f64"]):
            p.error(f"--breakdown has the operations {' '.join(BREAKDOWN['f64'])}")
        if args.worker:
            (args.dtype,) = args.dtypes
            return breakdown_worker(args)
        for dtype in args.dtypes:
            cmd = [sys.executable, __file__, "--worker", "--breakdown", "--arch", args.arch, "--dtypes", dtype,
                   "--ops", *(args.ops or BREAKDOWN[dtype]), "--calls", str(args.calls),
                   "--repeats", str(args.repeats), "--out", str(args.out)]
            if subprocess.run(cmd, env=env).returncode:
                print(f"failed breakdown {dtype} {args.arch}", file=sys.stderr)
                failed = True
        return int(failed)
    args.shapes = args.shapes or tuple(SHAPES)
    args.elements = args.elements or (1000, 1000000)
    args.ops = args.ops or OPS + (LADDER, REDUCTION_LADDER)
    if args.worker:
        (args.shape,), (args.elements,), (args.dtype,) = args.shapes, args.elements, args.dtypes
        worker(args)
        return 0
    for dtype in args.dtypes:
        for shape in args.shapes:
            for elements in args.elements:
                cmd = [sys.executable, __file__, "--worker", "--arch", args.arch, "--shapes", shape,
                       "--elements", str(elements), "--dtypes", dtype, "--ops", *args.ops,
                       "--calls", str(args.calls), "--repeats", str(args.repeats), "--out", str(args.out)]
                if subprocess.run(cmd, env=env).returncode:
                    print(f"failed {shape} {elements} {dtype} {args.arch}", file=sys.stderr)
                    failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
