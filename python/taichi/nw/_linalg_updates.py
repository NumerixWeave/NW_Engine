# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Componentwise updates of dense fields and Taichi ndarrays."""

from functools import lru_cache
import linecache
import weakref

from taichi.lang import impl, ops
from taichi.lang._ndarray import Ndarray
from taichi.lang.kernel_impl import func
from taichi.nw import linalg as la
from taichi.types import template
from taichi.types.ndarray_type import NdarrayType
from taichi.types.primitive_types import f64


@func
def _cap(v, upper, dtype: template()):
    result = v
    if la._abs_bits(v, dtype) < la._infinity_bits(dtype):
        result = ops.min(v, upper)
    return result


@func
def _clamp(out: template(), i: template(), upper, dtype: template()):
    if impl.static(len(la._element_shape(out)) == 0):
        out[i] = _cap(out[i], upper, dtype)
    elif impl.static(len(la._element_shape(out)) == 1):
        for j in impl.static(range(la._element_shape(out)[0])):
            out[i][j] = _cap(out[i][j], upper, dtype)
    else:
        for j in impl.static(range(la._element_shape(out)[0])):
            for k in impl.static(range(la._element_shape(out)[1])):
                out[i][j, k] = _cap(out[i][j, k], upper, dtype)


@func
def _apply(out: template(), src: template(), i: template(), upper, op: template(), dtype: template()):
    if impl.static(op == "elementwise_max"):
        out[i] = ops.max(out[i], src[i])
    elif impl.static(op == "add_abs"):
        out[i] = out[i] + ops.abs(src[i])
    else:
        _clamp(out, i, upper, dtype)


@lru_cache(None)
def _simple_kernel(route):
    buffer = template() if route == "field" else NdarrayType()
    scalar = NdarrayType() if route == "view" else template()
    at = 0 if route == "view" else None

    @la._ViewKernel
    def update(value: f64, out: buffer, src: buffer, device: scalar, mask: buffer,
               valid: scalar, op: template(), dtype: template()):
        upper = ops.cast(0, dtype)
        if impl.static(op == "clamp_upper"):
            upper = ops.cast(la._coefficient(device, value, impl.static(la._given(device)), at), dtype)
        go = la._enabled(valid, at, impl.static(la._given(valid)))
        if impl.static(route == "view"):
            for i in range(out.shape[0]):
                if impl.static(not la._given(mask) and not la._given(valid)):
                    _apply(out, src, i, upper, op, dtype)
                else:
                    if go and la._enabled(mask, i, impl.static(la._given(mask))):
                        _apply(out, src, i, upper, op, dtype)
        else:
            for i in impl.grouped(out):
                if impl.static(not la._given(mask) and not la._given(valid)):
                    _apply(out, src, i, upper, op, dtype)
                else:
                    if go and la._enabled(mask, i, impl.static(la._given(mask))):
                        _apply(out, src, i, upper, op, dtype)

    return update


@lru_cache(None)
def _combination_kernel(route, mode, masked, guarded):
    """Build a flat signature for each arity so buffers use direct launch slots.

    Taichi inspects Python source. Keep the generated definition available
    alongside the cached function. Only internal indices and fixed tokens
    enter the source. All numeric data arrive as runtime scalar arguments.
    """
    n = len(mode)
    count = n + sum(index >= 0 for index in mode)
    params = [f"a{k}: f64" for k in range(n)] + ["scale: f64", "out: buffer"]
    params += [f"x{k}: buffer" for k in range(count)]
    params += [f"d{k}: scalar" for k in range(n)]
    params += ["mask: buffer", "valid: scalar", "dtype: template()"]
    lines = ["def combine(" + ", ".join(params) + "):"]
    at = "0" if route == "view" else "None"
    for k in range(n):
        lines.append(f"    c{k} = ops.cast(la._coefficient(d{k}, a{k}, impl.static(la._given(d{k})), {at}), dtype)")
    if guarded:
        lines.append(f"    go = valid[{at}] != 0")
    domain = "range(out.shape[0])" if route == "view" else "impl.grouped(out)"
    lines.append(f"    for i in {domain}:")
    indent = "        "
    tests = (["go"] if guarded else []) + (["mask[i] != 0"] if masked else [])
    if tests:
        lines.append(indent + "if " + " and ".join(tests) + ":")
        indent += "    "
    for k, diagonal in enumerate(mode):
        factor = f"c{k}" if diagonal < 0 else f"(c{k} * x{diagonal}[i])"
        prefix = "total + " if k else ""
        lines.append(f"{indent}total = {prefix}{factor} * x{k}[i]")
    lines.append(indent + "out[i] = ops.cast(scale, dtype) * total")
    source = "\n".join(lines) + "\n"
    filename = f"<taichi.nw.lincomb.{route}.{mode}.{masked}.{guarded}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(globals(), buffer=template() if route == "field" else NdarrayType(),
                     scalar=NdarrayType() if route == "view" else template())
    exec(compile(source, filename, "exec"), namespace)
    return la._ViewKernel(namespace["combine"])


class _ArrayLaunch:
    """The kernel instance that one update launched on one set of ndarrays.

    The shape, dtype and element shape of an ndarray never change, so the
    checks of the first call hold for the same objects. ``operands`` has a
    weak reference for each ndarray, the storage record for each 0-D field and
    None for each absent operand: a kept launch does not prolong the life of an
    operand. ``compiled`` is the instance found under ``key``. After
    ``ti.reset()`` the same key can name another one.
    """

    __slots__ = ("operands", "kernel", "key", "compiled")

    def __init__(self, fields, kernel, args):
        self.operands = tuple(
            weakref.ref(x) if isinstance(x, Ndarray) else None if x is None else x._nw_linalg_record for x in fields
        )
        self.kernel = kernel.variant(args)._primal
        self.key = self.kernel.ensure_compiled(*args)
        self.compiled = self.kernel.compiled_kernels[self.key]

    def fits(self, fields):
        if self.kernel.compiled_kernels.get(self.key) is not self.compiled:
            return False
        for x, known in zip(fields, self.operands):
            if type(known) is weakref.ref:
                # The instance is that of arrays without a gradient.
                if known() is not x or x.grad is not None:
                    return False
            elif known is not None and la._live_record(x) is not known:
                return False
        return True


def _array_launch(op, mode, fields):
    """The :class:`_ArrayLaunch` of an earlier call with these operands, or None."""
    launches = getattr(fields[0], "_nw_update_launches", None)
    launch = launches and launches.get((op, mode, *map(id, fields)))
    return launch if launch and launch.fits(fields) else None


def _keep_array_launch(op, mode, fields, kernel, args):
    if any(isinstance(x, Ndarray) and x.grad is not None for x in fields):
        return
    launches = fields[0].__dict__.setdefault("_nw_update_launches", {})
    if len(launches) >= la._MAX_KEPT_LAUNCHES:
        launches.clear()
    launches[(op, mode, *map(id, fields))] = _ArrayLaunch(fields, kernel, args)


def _run(op, out, coeffs, operands, mask, valid, scale=1.0):
    arrays = isinstance(out, Ndarray)
    if op != "lincomb":
        src = operands[0] if operands else None
        value = None
        device = None
        if op == "clamp_upper":
            upper = coeffs[0]
            if isinstance(upper, tuple):
                raise ValueError("expected a scalar coefficient")
            if isinstance(upper, Ndarray):
                raise la.FieldLayoutError("expected a scalar coefficient")
            upper = la._plain_number(upper)
            if isinstance(upper, la._Field):
                device, value = upper, 1.0
            else:
                value = upper
        fields = (out, src, device, mask, valid)
        if arrays:
            launch = _array_launch(op, None, fields)
            if launch is not None:
                launch.kernel._launch_instance(launch.key, value, *fields, op, out.dtype)
                return
        else:
            launch = la._kept_launch(op, None, fields)
            if launch is not None:
                launch.run(launch.args if value is None else (value, *launch.args[1:]))
                return
        devices = (device,)
        mode = None
        xs = operands
    else:
        scale = float(scale)
        if all(type(c) in (float, int) for c in coeffs):
            numbers = tuple(map(float, coeffs))
            devices = (None,) * len(coeffs)
            mode = (-1,) * len(coeffs)
            xs = operands
        else:
            devices, numbers, diagonals = [], [], []
            xs = list(operands)
            for c in coeffs:
                diagonal = -1
                if isinstance(c, tuple):
                    if len(c) != 2:
                        raise ValueError("expected a (scalar, diagonal) coefficient")
                    c, d = c
                    if not isinstance(d, (Ndarray, la._Field)):
                        raise la.FieldLayoutError("expected a field or ndarray diagonal")
                    diagonal = len(xs)
                    xs.append(d)
                elif isinstance(c, Ndarray) or isinstance(c, la._Field) and c.shape:
                    diagonal = len(xs)
                    xs.append(c)
                    c = 1.0
                if isinstance(c, Ndarray):
                    raise la.FieldLayoutError("scalar coefficients require numbers or 0-D fields")
                c = la._plain_number(c)
                devices.append(c if isinstance(c, la._Field) else None)
                numbers.append(1.0 if isinstance(c, la._Field) else c)
                diagonals.append(diagonal)

            mode = tuple(diagonals)
        fields = (out, *xs, *devices, mask, valid)
        if arrays:
            launch = _array_launch(op, mode, fields)
            if launch is not None:
                launch.kernel._launch_instance(launch.key, *numbers, scale, *fields, out.dtype)
                return
        else:
            launch = la._kept_launch(op, mode, fields)
            if launch is not None:
                launch.run((*numbers, scale, *launch.args[len(numbers) + 1:]))
                return
    desc = out if arrays else la.describe(out)
    if desc.dtype not in la._FLOAT_TYPES:
        raise la.FieldLayoutError(f"{op} requires f32 or f64")
    for x in operands:
        if arrays:
            if not isinstance(x, Ndarray) or (x.shape, x.element_shape, x.dtype) != (
                out.shape, out.element_shape, out.dtype
            ):
                raise la.FieldLayoutError(f"{op} requires matching Taichi ndarrays")
        else:
            la._update_operands(op, x, out)
    la._validity_flag(valid)
    if arrays and mask is not None:
        if (not isinstance(mask, Ndarray) or mask.shape != out.shape
                or mask.element_shape or mask.dtype not in la._MASK_TYPES):
            raise la.FieldLayoutError("mask must be a matching scalar integer ndarray")
    else:
        la._mask_check(mask, desc)
    for d in xs[len(operands):]:
        if arrays != isinstance(d, Ndarray):
            raise la.FieldLayoutError("diagonal must use the output container type")
        dc = d if arrays else la.describe(d)
        if dc.element_shape or dc.dtype != desc.dtype or dc.shape != desc.shape:
            raise la.FieldLayoutError("diagonal must match the output domain and dtype")
        if d is out or not arrays and (not dc.same_domain(desc) or dc.aliases(desc)):
            raise la.FieldLayoutError("diagonal needs the output domain and separate storage")
    for device in devices:
        if device is not None:
            dc = la._device_scalar(device, "coefficient")
            if not arrays and dc.aliases(desc):
                raise la.FieldLayoutError("coefficient aliases output")

    route = "array" if arrays else "field"
    buffers = fields
    if not arrays:
        shapes = [desc.element_shape] * (1 + len(operands))
        shapes.extend([()] * (len(fields) - len(shapes)))
        views = la._optional_views(*zip(fields, shapes))
        if views is not None:
            route, buffers = "view", views
    if mode is None:
        update = _simple_kernel(route)
        args = (value, *buffers, op, desc.dtype)
    else:
        update = _combination_kernel(route, mode, mask is not None, valid is not None)
        args = (*numbers, scale, *buffers, desc.dtype)
    update(*args)
    if route == "view":
        la._keep_launch(op, mode, fields, update, args)
    elif arrays:
        _keep_array_launch(op, mode, fields, update, args)


def elementwise_max(dst, src, *, mask=None, valid=None):
    """Replace dst by its componentwise maximum with src (NaNs follow ti.max). Selection is as in copy."""
    _run("elementwise_max", dst, (), (src,), mask, valid)


def clamp_upper(dst, upper, *, mask=None, valid=None):
    """Cap finite components at a number or 0-D float field, preserving NaNs and infinities.

    A NaN upper bound follows backend ti.min semantics.
    """
    _run("clamp_upper", dst, (upper,), (), mask, valid)


def add_abs(dst, src, *, mask=None, valid=None):
    """Add the componentwise absolute value of src to dst. Selection is as in copy."""
    _run("add_abs", dst, (), (src,), mask, valid)


def lincomb(out, coeffs, operands, *, scale=1.0, mask=None, valid=None):
    """Write a nonempty sum of coefficient times operand, in sequence order.

    Start with the first product and add each subsequent product left to
    right in the output dtype, then multiply by numeric scale. For a scaled
    difference use (1, -1) and scale to subtract before scaling. Fused arithmetic can change rounding.
    Any operand may be out. Use matching dense fields or Taichi ndarrays.
    Coefficients are numbers, 0-D float fields or separate scalar diagonals
    matching the output domain, container and dtype. A (scalar, diagonal)
    pair multiplies the diagonal by the scalar before the operand. Prefer
    copy, scale, axpy or axpby for simple field updates they express. A nonzero integer mask
    selects elements in the same container type. A zero 0-D integer field
    valid suppresses the entire update.
    """
    coeffs, operands = tuple(coeffs), tuple(operands)
    if not operands or len(coeffs) != len(operands):
        raise ValueError("lincomb needs equally many nonempty coefficients and operands")
    _run("lincomb", out, coeffs, operands, mask, valid, scale)
