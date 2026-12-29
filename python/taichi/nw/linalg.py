# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Whole-field operations on existing Taichi fields.

The updates add_abs, clamp_upper, elementwise_max and lincomb also accept Taichi ndarrays.
For the other operations the operands are ``ti.field``, ``ti.Vector.field`` and ``ti.Matrix.field`` objects
used in place: nothing is converted to an ndarray, NumPy or Torch, and operand
data is never copied. Scalar coefficients can be numbers or 0-D float fields. Linear combinations
can also use field or ndarray diagonals. Scalar reduction results live in 0-D fields
(``ti.field(dtype, shape=())``), so a reduction can feed a later update without
a device-to-host read. The only scratch memory is the partial sums of the
compensated modes (``"kahan"`` and ``"neumaier"``) of the sums: one bank
per program and result dtype for ``dot_into``, ``norm_sq_into``,
``norm_into`` and the fused operations, and one of 8 blocks per program and
result dtype for ``multi_dot_into``, each placed in its own SNode tree on
first use. Those modes call
native code and run on the x64, arm64 and CUDA backends only; every other
operation and mode is plain Taichi code. The updates take their
coefficients as f64 kernel arguments and form them in f64 for f32 fields
too, so they need a backend with f64 support; f64 fields need it anyway.

Operations: the updates :func:`copy`, :func:`fill`, :func:`scale`,
:func:`axpy` and :func:`axpby`, and the reductions into a 0-D field
:func:`dot_into`, :func:`norm_sq_into`, :func:`norm_into`,
:func:`max_abs_into` and :func:`check_finite_into`, the dot products of one
field with several into a 1-D field, :func:`multi_dot_into`, and the fused
updates with a sum :func:`update_x_r_and_norm_sq_into` and
:func:`mul_and_dot_into`. :func:`box_natural_map_into` reduces the natural map
of a box-constrained problem and counts invalid entries; it takes neither
``mask=`` nor ``valid=``. The sparse matrix-vector product :func:`matvec`
of a :class:`CSRMatrix` or :class:`BSR3Matrix` (fields of row pointers,
column indices and values) is described in ``taichi.nw._spmv``; of the
keywords below it takes ``valid=`` only. The other operations take
``mask=``, a dense integer scalar field (i32, i8 or u1) with the shape and
offset of the operands: an element whose mask entry is 0 is never written
and never contributes to a result, so values there (NaNs included) do not
reach a reduction and an update leaves them as they are. Updates also take
``valid=``, a 0-D integer field (as do the fused operations): when it
holds 0 on the device, the update writes nothing. The drivers of the local
solvers, :func:`triangular_solve_field` (in ``taichi.nw._triangular``) and
:func:`sym_eigvals_field` and :func:`sym_lstsq_field` (in
``taichi.nw._anderson_ls``), run one solve on dense scalar fields in a kernel
of one thread and take ``active_n=`` and ``valid=``; the last two call
native code and run on the x64, arm64 and CUDA backends only. Neither promises that an operand is not loaded: a 0-D
coefficient is read before the tests, and the compiler may load an element
ahead of its mask test.

Every operation is a kernel launch of the current program. Launches are ordered
with the program's other kernels and none waits for the device: a host wait
happens only where the caller reads a field value or calls ``ti.sync()``.

Supported layouts (checked by :func:`describe` before every launch): fields
whose SNode path holds only ``dense`` levels, scalar or with every component of
a vector/matrix field under one ``dense`` cell (AoS) or each under its own
``dense`` chain of the same shape (SoA), any number of dimensions and any index
offset, element type f32 or f64. Sparse levels (``pointer``, ``bitmasked``,
``dynamic``, ``hash``), quantized types, struct fields and (except for the four updates above) ndarrays raise
:class:`FieldLayoutError` instead of being handled approximately.

Compiled kernels are shared between fields where the storage allows it. On the
x64, arm64 and CUDA backends, a field whose components are the only content of
one ``dense`` SNode directly under the root (``ti.field(dtype, shape=...)``, a
vector or matrix field in AoS layout, any number of dimensions, any offset), or
a 0-D field placed directly under the root, is one contiguous row-major array
of its elements. Such a field is passed to the kernel as that array (a field
view: its address in the memory the kernel runs on and its element count), so
one kernel instance per operation, element type and reduction mode serves every
field of that kind, whatever its shape, and the kernel's offline-cache key does
not depend on the field or on the SNode tree it lives in. The array is the
field's own storage: nothing is copied, and no transfer or wait is added. An
operand the call does not have (no mask, flag or device coefficient) is not
passed; each set of absent operands has its own instance.

When any operand of a call has no such storage (SoA components, a blocked
layout with more than one ``dense`` level, a ``dense`` cell shared with other
fields, components declared with different dtypes, a ``u1`` validity flag or
mask, a reordered mesh attribute, whose elements are reached through an index
map, another backend) or a ``ti.ad.Tape`` or
forward-mode context is recording, the call uses a kernel taking the fields as
``ti.template()`` arguments instead. That kernel addresses each field's own
SNode, so it is compiled once per distinct set of field objects. Both routes
evaluate the same expressions per element. Coefficients passed as Python
numbers are kernel arguments and do not cause a recompile.

The descriptor and the view of a field are formed on its first use and kept on
the field object. Every later use first asks the current program for the
generation of each SNode tree that holds a component of the field, and takes
them only when every generation is the recorded one (see ``_FieldRecord``), so
a field of a destroyed tree or of an earlier program is refused as on a first
use. A call through views also keeps its launch (see ``_KeptLaunch``): the
same operation on the same field objects checks only that they still have
their components and live trees, and launches the same kernel instance. Field
operations are not safe against another thread destroying the SNode tree of an
operand during the call.
"""

import gc as _gc
import inspect as _inspect
import operator as _operator
import types as _types
import weakref as _weakref
from math import prod as _prod
from functools import lru_cache as _lru_cache

import numpy as _np
from dataclasses import dataclass as _dataclass
from functools import cached_property as _cached_property
from typing import Tuple as _Tuple

from taichi._lib import core as _ti_core
from taichi._snode.fields_builder import FieldsBuilder as _FieldsBuilder
from taichi.lang import impl as _impl
from taichi.lang._ndarray import ScalarNdarray as _ScalarNdarray
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.field import Field as _Field
from taichi.lang.field import ScalarField as _ScalarField
from taichi.lang.impl import grouped as _grouped
from taichi.lang.kernel_impl import _FieldView, _ViewLaunches
from taichi.lang.kernel_impl import func as _func
from taichi.lang.kernel_impl import kernel as _kernel
from taichi.lang.matrix import MatrixField as _MatrixField
from taichi.lang.matrix import Vector as _Vector
from taichi.lang.mesh import MeshReorderedMatrixFieldProxy as _MeshReorderedMatrixFieldProxy
from taichi.lang.mesh import MeshReorderedScalarFieldProxy as _MeshReorderedScalarFieldProxy
from taichi.lang.misc import i as _axis_i
from taichi.lang.ops import atomic_max as _atomic_max
from taichi.lang.ops import bit_cast as _bit_cast
from taichi.lang.ops import cast as _cast
from taichi.lang.ops import abs as _abs
from taichi.lang.ops import min as _min
from taichi.lang.util import to_numpy_type as _numpy_type, to_taichi_type as _ti_type
from taichi.lang.ops import max as _max
from taichi.lang.ops import sqrt as _sqrt
from taichi.nw import _compensated, _native
from taichi.types import primitive_types as _primitive_types
from taichi.types.annotations import template as _template
from taichi.types.ndarray_type import NdarrayType as _NdarrayType

_FLOAT_TYPES = (_primitive_types.f32, _primitive_types.f64)
_MASK_TYPES = (_primitive_types.i32, _primitive_types.i8, _primitive_types.u1)
# Element types a field view can have: the operand types and the types of a
# validity flag or mask whose storage is one integer of that width.
_VIEW_TYPES = _FLOAT_TYPES + (_primitive_types.i32, _primitive_types.i64, _primitive_types.i8)
# False sends every call through the ti.template() kernels. For measurements
# and tests that compare the two routes.
_field_views_enabled = True
_REDUCTION_MODES = ("atomic", "kahan", "neumaier")
# Backends of each reduction mode (None: every backend). The compensated
# modes call the native steps, which exist only where native bodies do.
_REDUCTION_MODE_ARCHS = {"atomic": None, "kahan": _native.NATIVE_ARCHS, "neumaier": _native.NATIVE_ARCHS}

# Partition of the compensated sums: about this many elements per
# partial sum, with the number of partials a power of two in [64, 4096]. On
# CPU each partial takes a contiguous chunk of the domain and sits on its own
# 128-byte line (16 f64 slots); on other backends element i goes to partial
# i mod P and the partials are unpadded.
_TARGET_CHUNK = 1024
_MIN_PARTIALS = 64
_MAX_PARTIALS = 4096
_CPU_STRIDE = 16
# Dot products that multi_dot_into forms in one pass over x; more are done
# in further passes of up to this many.
_MAX_MULTI = 8
_SNODE_TYPE_NAMES = {
    _ti_core.SNodeType.root: "root",
    _ti_core.SNodeType.dense: "dense",
    _ti_core.SNodeType.place: "place",
}


class FieldLayoutError(_TaichiTypeError):
    """A field operand whose layout or type a ti.nw.linalg operation does not support."""


@_dataclass(frozen=True)
class FieldDescriptor:
    """Layout of a field as a ti.nw.linalg operand.

    ``shape`` and ``offset`` give the logical index domain; ``element_shape`` is
    ``()``, ``(n,)`` or ``(n, m)``; ``layout`` is ``"scalar"``, ``"aos"`` or
    ``"soa"``; ``dense_levels`` counts the ``dense`` SNodes above each component
    (more than one means a blocked layout). ``leaf_snode_ids`` identify the
    storage, so two descriptors with a common id alias. The tree id and
    generation describe the tree of the first component.
    """

    kind: str
    shape: _Tuple[int, ...]
    offset: _Tuple[int, ...]
    element_shape: _Tuple[int, ...]
    dtype: object
    layout: str
    dense_levels: int
    snode_tree_id: int
    snode_tree_generation: int
    leaf_snode_ids: _Tuple[int, ...]

    @property
    def num_components(self):
        n = 1
        for extent in self.element_shape:
            n *= extent
        return n

    def same_domain(self, other):
        return self.shape == other.shape and self.offset == other.offset

    @_cached_property
    def _leaf_set(self):
        return frozenset(self.leaf_snode_ids)

    def aliases(self, other):
        return not self._leaf_set.isdisjoint(other._leaf_set)


# Descriptors and views formed since import. A repeated call on the same live
# fields forms none; tests and the field-call-cost benchmark read the counts.
_build_counts = {"descriptors": 0, "views": 0}


class _FieldRecord:
    """What ti.nw.linalg knows about the storage of one field object, kept on that object.

    The key has two parts. ``members`` are the component expressions the
    record was made from, and ``trees`` has one ``(component expression,
    generation)`` per SNode tree that holds one of them. The record is valid
    while the field still has these expression objects and the current program
    reports that generation for each expression in ``trees``. This is
    sufficient because

    * a generation is drawn from one counter for the whole process and never
      reused, so a match means the same tree of the same program: a destroyed
      tree, a tree that took over its id and a tree of a program made after
      ``ti.reset()`` all give another value;
    * a component is placed once, in one tree, so components of equal
      generation live and die together and one of them is asked for all;
    * the layout, dtypes and buffer address of a tree are fixed from its
      materialization to its destruction, and the backend is fixed for the
      program;
    * the record is an attribute of the field object, so another field, of
      whatever shape and dtype, has its own.

    ``descriptor`` is None until :func:`_describe` accepted the field,
    ``views`` maps an element shape or scalar rank to a view or None, and
    ``is_flag`` says that the field passed :func:`_validity_flag`. A rejected
    field has none of them and is examined again by every call. ``launches``
    has the :class:`_KeptLaunch` objects of the operations that write the field.
    """

    __slots__ = ("members", "trees", "descriptor", "views", "is_flag", "launches")

    def __init__(self, members, trees):
        self.members = members
        self.trees = trees
        self.descriptor = None
        self.views = {}
        self.is_flag = False
        self.launches = {}


def _live_record(field):
    """The :class:`_FieldRecord` of ``field`` when its components and live trees are the recorded ones, else None."""
    record = field.__dict__.get("_nw_linalg_record")
    if record is None:
        return None
    # By identity: == between expressions builds an expression.
    members = field._get_field_members()
    if len(members) != len(record.members) or not all(map(_operator.is_, members, record.members)):
        return None
    tree_generation = _impl.get_runtime().prog.field_tree_generation
    for expression, generation in record.trees:
        if tree_generation(expression) != generation:
            return None
    return record


def _new_record(field, generations):
    """Give ``field`` an empty record for the positive ``generations`` of its components."""
    members = tuple(field._get_field_members())
    trees = {}
    for member, generation in zip(members, generations):
        trees.setdefault(generation, member.ptr)
    record = _FieldRecord(members, tuple((expression, generation) for generation, expression in trees.items()))
    field._nw_linalg_record = record
    return record


def _live_tree_generation(member):
    runtime = _impl.get_runtime()
    generation = runtime.prog.field_tree_generation(member.ptr)
    if generation == 0:
        # The default fields builder assigns a tree id when it is materialized.
        runtime.materialize_root_fb(is_first_call=False)
        generation = runtime.prog.field_tree_generation(member.ptr)
    if generation < 0:
        raise FieldLayoutError("the field belongs to a destroyed SNode tree")
    if generation == 0:
        raise FieldLayoutError("the field is not placed in a materialized SNode tree")
    return generation


def _chain(member):
    """SNodes from the leaf of one field component up to the root."""
    node = member.ptr.snode()
    chain = []
    while node is not None:
        chain.append(node)
        node = node.parent
    return chain


def describe(field):
    """Return the :class:`FieldDescriptor` of ``field`` or raise :class:`FieldLayoutError`."""
    return _describe(field, _FLOAT_TYPES, "ti.nw.linalg supports f32 and f64 fields")


def _describe(field, dtypes, dtype_message):
    """:func:`describe` for a field whose dtype is one of ``dtypes``; other dtypes raise ``dtype_message``."""
    record = _live_record(field) if isinstance(field, (_MatrixField, _ScalarField)) else None
    if record is not None and record.descriptor is not None:
        desc = record.descriptor
        if desc.dtype not in dtypes:
            raise FieldLayoutError(f"{dtype_message}, got {desc.dtype}")
        return desc
    if isinstance(field, _MatrixField):
        kind = "vector" if field.ndim == 1 else "matrix"
        element_shape = (field.n,) if field.ndim == 1 else (field.n, field.m)
    elif isinstance(field, _ScalarField):
        kind, element_shape = "scalar", ()
    elif isinstance(field, _Field):
        raise FieldLayoutError(f"ti.nw.linalg takes scalar, vector and matrix fields, got {type(field).__name__}")
    else:
        raise FieldLayoutError(
            f"ti.nw.linalg takes Taichi fields, got {type(field).__name__}; ndarrays and arrays are not converted"
        )
    members = field._get_field_members()
    try:
        generations = [_live_tree_generation(member) for member in members]
        chains = [_chain(member) for member in members]
    except RuntimeError as error:
        raise FieldLayoutError(f"the field is not placed in a materialized SNode tree: {error}") from error
    dtype = field.dtype
    if dtype not in dtypes:
        raise FieldLayoutError(f"{dtype_message}, got {dtype}")
    for chain in chains:
        for node in chain[1:]:
            if node.type not in _SNODE_TYPE_NAMES:
                raise FieldLayoutError(
                    f"ti.nw.linalg supports dense fields only; the field has a {node.type.name} SNode "
                    "(sparse fields need an accessor that is not implemented)"
                )
        if chain[0].type != _ti_core.SNodeType.place:
            raise FieldLayoutError(f"unexpected leaf SNode type {chain[0].type.name}")
    parents = [chain[1].id for chain in chains]
    if len(members) == 1:
        layout = "scalar" if kind == "scalar" else "aos"
    elif len(set(parents)) == 1:
        layout = "aos"
    elif len(set(parents)) == len(parents):
        layout = "soa"
    else:
        raise FieldLayoutError("components of the field are partly grouped (neither AoS nor SoA)")
    dense_levels = {sum(node.type == _ti_core.SNodeType.dense for node in chain) for chain in chains}
    if len(dense_levels) != 1:
        raise FieldLayoutError("components of the field have different SNode depths")
    # Kernels index every component with the shape and offset of the first,
    # so components placed separately must agree on both.
    domains = set()
    for chain in chains:
        leaf = chain[0]
        leaf_shape = tuple(leaf.get_shape_along_axis(k) for k in range(leaf.num_active_indices()))
        domains.add((leaf_shape, tuple(leaf.offset) or (0,) * len(leaf_shape)))
    if len(domains) != 1:
        raise FieldLayoutError("components of the field have different shapes or offsets")
    shape = tuple(field.shape)
    offset = tuple(field.snode.ptr.offset) or (0,) * len(shape)
    desc = FieldDescriptor(
        kind=kind,
        shape=shape,
        offset=offset,
        element_shape=element_shape,
        dtype=dtype,
        layout=layout,
        dense_levels=dense_levels.pop(),
        snode_tree_id=chains[0][0].get_snode_tree_id(),
        snode_tree_generation=generations[0],
        leaf_snode_ids=tuple(chain[0].id for chain in chains),
    )
    _build_counts["descriptors"] += 1
    if record is None:
        record = _new_record(field, generations)
    record.descriptor = desc
    return desc


def _device_scalar(field, role):
    desc = describe(field)
    if desc.kind != "scalar" or desc.shape != ():
        raise FieldLayoutError(f"{role} must be a 0-D scalar field (ti.field(dtype, shape=())), got shape {desc.shape}")
    return desc


def _validity_flag(field):
    if field is None:
        return
    record = None
    generation = 0
    if isinstance(field, _ScalarField):
        record = _live_record(field)
        if record is not None and record.is_flag:
            return
        generation = _live_tree_generation(field._get_field_members()[0])
    if not isinstance(field, _ScalarField) or tuple(field.shape) != ():
        raise FieldLayoutError("valid must be a 0-D integer field (ti.field(ti.i32, shape=()))")
    if field.dtype not in (_primitive_types.i32, _primitive_types.i64, _primitive_types.u1, _primitive_types.i8):
        raise FieldLayoutError(f"valid must be an integer field, got {field.dtype}")
    if record is None:
        record = _new_record(field, (generation,))
    record.is_flag = True


def _mask_check(mask, operand):
    """Check ``mask`` (a field or None) against ``operand``, the descriptor of an operand of the call."""
    if mask is None:
        return
    dm = _describe(mask, _MASK_TYPES, "mask must be an i32, i8 or u1 field")
    if dm.kind != "scalar":
        raise FieldLayoutError(f"mask must be a scalar field, got a {dm.kind} field")
    if not dm.same_domain(operand):
        raise FieldLayoutError(
            f"mask needs the shape and offset of the operands, got {dm.shape}+{dm.offset} "
            f"for operands of {operand.shape}+{operand.offset}"
        )


def _given(value):
    return value is not None


def _element_shape(operand):
    """Element shape of a field or of a kernel's array argument: ``()``, ``(n,)`` or ``(n, m)``."""
    if isinstance(operand, _MatrixField):
        return (operand.n,) if operand.ndim == 1 else (operand.n, operand.m)
    if isinstance(operand, _Field):
        return ()
    return tuple(operand.element_shape())


def _bits_type(dtype):
    """The signed integer type of the width of the float type ``dtype``."""
    return _primitive_types.i32 if dtype == _primitive_types.f32 else _primitive_types.i64


def _view(field, element_shape, *, scalar_rank=None):
    """The storage of ``field`` as an array of elements or scalar components, or None.

    ``element_shape`` is ``()``, ``(n,)`` or ``(n, m)``. A view exists when
    every component has strided storage (``Program.nw_field_view``: a live
    tree, the x64, arm64 or CUDA backend, a place under the root or under one
    ``dense`` SNode below it), the components of one element follow each other
    in component order, and the cell holds nothing else, so that element i is
    at ``address + i * element size``. A single ``dense`` level stores its
    cells in row-major order of the field's shape, which makes the array index
    the row-major linear index of the field. Every component must have the
    dtype of the field: a vector or matrix field may be declared with a dtype
    per component, and an array has one element type. A reordered mesh
    attribute has no view: its index goes through a map, which an array of its
    storage would skip.

    With scalar_rank=1 the array indexes individual scalar components in
    storage order. Rank zero addresses a single scalar without an index.
    The answer, None included, is kept in the record of the field and
    returned again while that record is valid.
    """
    # Liveness comes first: the dtype and shape of a field are read from its
    # SNodes, which are freed with their tree.
    record = _live_record(field)
    if record is None:
        prog = _impl.get_runtime().prog
        generations = [prog.field_tree_generation(member.ptr) for member in field._get_field_members()]
        if any(generation <= 0 for generation in generations):
            return None
        record = _new_record(field, generations)
    key = element_shape if scalar_rank is None else scalar_rank
    if key not in record.views:
        record.views[key] = _form_view(field, element_shape, scalar_rank)
        _build_counts["views"] += 1
    return record.views[key]


def _form_view(field, element_shape, scalar_rank=None):
    """:func:`_view` of a field whose components are all in live trees, read from its SNodes."""
    if isinstance(field, (_MeshReorderedScalarFieldProxy, _MeshReorderedMatrixFieldProxy)):
        return None
    prog = _impl.get_runtime().prog
    members = field._get_field_members()
    dtype = field.dtype
    if dtype not in _VIEW_TYPES:
        return None
    for member in members:
        if member.ptr.snode().data_type() != dtype:
            return None
    size = _ti_core.data_type_size(dtype)
    num_elements = 1
    for extent in field.shape:
        num_elements *= extent
    first = 0
    for k, member in enumerate(members):
        storage = prog.nw_field_view(member.ptr)
        if not storage:
            return None
        address, stride, count = storage
        if count != num_elements:
            return None
        if (count > 1 or (scalar_rank is not None and stride)) and stride != len(members) * size:
            return None
        if k == 0:
            first = address
        elif address != first + k * size:
            return None
    if scalar_rank is not None:
        count = num_elements * len(members)
        if scalar_rank == 0 and count != 1:
            return None
        return _FieldView(first, count * size, () if scalar_rank == 0 else (count,), dtype)
    element_type = dtype
    if element_shape:
        element_type = _ti_core.get_type_factory_instance().get_tensor_type(list(element_shape), dtype)
    return _FieldView(first, num_elements * len(members) * size, (num_elements,), element_type)


def _views(*operands):
    """Views of all ``(field, element_shape)`` operands, or None when the call cannot use views.

    Call it after the operands passed :func:`describe` (or the validity-flag
    check), which reject fields of a destroyed SNode tree, and after every
    field the call needs was created. A recording ``ti.ad.Tape`` or
    forward-mode context needs the fields themselves, so no views are formed
    then.

    Storage shared between operands decides the route too. The compiler takes
    different array arguments to be different storage, so it may move a
    store through one ahead of a load through another; with fields as
    template arguments it sees the same SNode and keeps their order. A call
    therefore takes the view route only when no written operand shares
    storage with another operand, or when every iteration loads all the
    inputs it shares with its written element before the one store that
    depends on them: copy, axpy and axpby of a field into itself, and
    ``update_x_r_and_norm_sq_into`` with p stored in x or Ap in r, and
    ``mul_and_dot_into`` with z stored in diag. Other shared storage that an
    operation allows goes to the template route (``update_x_r_and_norm_sq_into``
    with p stored in r, whose x update loads r before r's own, independent
    store).
    """
    runtime = _impl.get_runtime()
    if not _field_views_enabled or runtime.target_tape is not None or runtime.fwd_mode_manager is not None:
        return None
    views = []
    for field, element_shape in operands:
        view = _view(field, element_shape)
        if view is None:
            return None
        views.append(view)
    return views


def _optional_views(*operands):
    """:func:`_views` of ``(field, element_shape)`` operands whose field may be None.

    Returns one entry per operand, None for an absent field, or None when a
    present field has no view.
    """
    views = _views(*[operand for operand in operands if operand[0] is not None])
    if views is None:
        return None
    present = iter(views)
    return [next(present) if field is not None else None for field, _ in operands]


class _Instances:
    """The compiled instances of all variants of a :class:`_ViewKernel`, counted when asked."""

    __slots__ = ("_variants",)

    def __init__(self, variants):
        self._variants = variants

    def __len__(self):
        return sum(len(kernel._primal.compiled_kernels) for kernel in self._variants.values())


class _ViewKernel:
    """Decorator: a kernel over field views in which an array or number argument may be None.

    Setting an argument costs host time at every launch, read or not.
    Each set of absent arguments therefore has its own Taichi kernel, made from
    the same function on first use, in which those parameters are
    ``ti.template()`` and receive None, as the kernels of the template route
    do. The body must reach an absent argument only under ``ti.static``.
    ``_primal.compiled_kernels`` has the length it has for a plain kernel: the
    number of compiled instances in this program.
    """

    def __init__(self, fn):
        self._fn = fn
        self._names = tuple(_inspect.signature(fn).parameters)
        # Positions of the launch arguments: everything but the template parameters.
        self._launched = tuple(
            i for i, name in enumerate(self._names) if not isinstance(fn.__annotations__[name], _template)
        )
        self._variants = {}
        self._primal = self
        self.compiled_kernels = _Instances(self._variants)

    def __call__(self, *args):
        self.variant(args)(*args)

    def variant(self, args):
        """The Taichi kernel for the arguments that are None in ``args``."""
        absent = tuple([i for i in self._launched if args[i] is None])
        kernel = self._variants.get(absent)
        if kernel is None:
            kernel = self._variants[absent] = self._make(absent)
        return kernel

    def _make(self, absent):
        fn = self._fn
        variant = _types.FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
        variant.__annotations__ = {**fn.__annotations__, **{self._names[i]: _template() for i in absent}}
        return _kernel(variant)


def _launch_array_kernel(body, args, collect):
    """Release array arguments held by cyclic AST closures after compilation."""
    kernel = body.variant(args)
    compiled = kernel._primal.compiled_kernels
    before = len(compiled)
    completed = False
    try:
        kernel(*args)
        completed = True
    finally:
        # A failed compilation can retain arguments without adding a cache entry.
        if not completed or len(compiled) != before:
            collect()


# Launches kept per written field; the next one beyond it empties the table.
_MAX_KEPT_LAUNCHES = 1024


class _KeptLaunch:
    """The launch that one operation made on one set of operands, through field views.

    Everything an operation checks about its operands (kind, shape, offset,
    dtype, layout, shared storage, the role of each) and everything that
    selects the kernel instance follows from which fields it was given, which
    of them are absent, and what their records hold. :func:`_kept_launch`
    therefore returns a kept launch only for the same operation and field
    objects with their recorded components in live trees. Coefficients given
    as numbers are not part of it: the caller puts the current ones into
    ``args``.

    ``records`` has one entry per operand: its :class:`_FieldRecord`, or None
    for an absent operand and for one that repeats an earlier operand.
    ``trees`` has one ``(component expression, generation)`` per SNode tree
    that holds any operand or the partial-sum bank. ``kernel`` and ``key`` are
    the Taichi kernel and its instance, ``args`` the arguments, ``views`` the
    launch contexts in which the arrays of ``args`` are set. No field is
    referenced, so a kept launch does not prolong the life of an operand.
    """

    __slots__ = ("records", "trees", "kernel", "key", "args", "views")

    def __init__(self, records, trees, kernel, key, args):
        self.records = records
        self.trees = trees
        self.kernel = kernel
        self.key = key
        self.args = args
        self.views = _ViewLaunches()

    def run(self, args):
        """Launch with ``args``: those kept here, in which the caller may have replaced numbers only."""
        self.kernel._launch_instance(self.key, *args, views=self.views)


def _kept_launch(name, mode, operands):
    """The :class:`_KeptLaunch` of operation ``name`` in ``mode`` on ``operands``, or None.

    ``operands`` are the fields of the call in a fixed order, None for an
    absent one, the written field first. None means that the call has to go
    through all its checks; nothing is raised here for an operand of any type.

    The caller converts its numbers (:func:`_plain_number`) and ``mode``
    (:func:`_check_reduction_mode`) before this call: a conversion can run code
    of the user, which may give an operand other components, and between the
    checks here and the launch nothing of the kind may run.
    """
    runtime = _impl.get_runtime()
    # The conditions of _views.
    if not _field_views_enabled or runtime.target_tape is not None or runtime.fwd_mode_manager is not None:
        return None
    try:
        launch = operands[0]._nw_linalg_record.launches[(name, mode, *map(id, operands))]
        for field, record in zip(operands, launch.records):
            if record is None:
                continue
            # An id can be that of a later object; a record belongs to one field.
            if field._nw_linalg_record is not record:
                return None
            # By identity, as in _live_record.
            members, kept = field._get_field_members(), record.members
            if len(members) != len(kept) or members[0] is not kept[0]:
                return None
            if len(kept) > 1 and not all(map(_operator.is_, members, kept)):
                return None
    except (AttributeError, KeyError):
        return None
    tree_generation = runtime.prog.field_tree_generation
    for expression, generation in launch.trees:
        if tree_generation(expression) != generation:
            return None
    return launch


def _keep_launch(name, mode, operands, kernel, args, bank=None):
    """Keep the launch of the :class:`_ViewKernel` ``kernel`` with ``args`` that a call has just made.

    ``name``, ``mode`` and ``operands`` are those the next call gives to
    :func:`_kept_launch`. ``bank`` is the partial-sum field of a compensated
    mode, which is no operand but has to be alive as well.
    """
    primal = kernel.variant(args)._primal
    # The full lookup, with its checks of the arguments; the instance exists.
    key = primal.ensure_compiled(*args)
    records = []
    for k, field in enumerate(operands):
        known = field is None or any(field is other for other in operands[:k])
        records.append(None if known else field._nw_linalg_record)
    trees = {}
    for record in records + [None if bank is None else bank._nw_linalg_record]:
        if record is not None:
            for expression, generation in record.trees:
                trees.setdefault(generation, expression)
    launches = records[0].launches
    if len(launches) >= _MAX_KEPT_LAUNCHES:
        launches.clear()
    launches[(name, mode, *map(id, operands))] = _KeptLaunch(
        tuple(records), tuple((expression, generation) for generation, expression in trees.items()), primal, key, args
    )


# Element bodies and launch-wide values shared by the kernels of both routes.
# A kernel of the view route indexes arrays with the linear index i and its 0-D
# arguments with 0; a kernel of the template route indexes fields with the
# grouped index I and 0-D fields with None. The functions below take the index
# as a template argument and are inlined, so both routes compile the same
# expressions. The loops themselves stay in the kernels: a loop is parallel
# only at the top level of a kernel, and the two routes loop over different
# ranges (an array's length, a field's index domain).


@_func
def _enabled(flags: _template(), at: _template(), given: _template()):
    """1 when ``flags[at]`` is nonzero or ``given`` is False (no flag), else 0.

    An absent ``flags`` is None and is not read.
    """
    on = 1
    if _impl.static(given):
        on = 0
        if flags[at] != 0:
            on = 1
    return on


@_func
def _coefficient(field: _template(), value, given: _template(), at: _template()):
    """``field[at] * value`` in f64 when ``given``, else ``value`` (an f64 argument)."""
    c = value
    if _impl.static(given):
        c = _cast(field[at], _primitive_types.f64) * value
    return c


@_func
def _store_all(y: _template(), i: _template(), value):
    """Set every component of ``y[i]`` to ``value``."""
    if _impl.static(len(_element_shape(y)) == 0):
        y[i] = value
    elif _impl.static(len(_element_shape(y)) == 1):
        for k in _impl.static(range(_element_shape(y)[0])):
            y[i][k] = value
    else:
        for r in _impl.static(range(_element_shape(y)[0])):
            for c in _impl.static(range(_element_shape(y)[1])):
                y[i][r, c] = value


@_func
def _update_element(x: _template(), y: _template(), i: _template(), ca, cb, op: _template()):
    """One element of an update; ``ca`` and ``cb`` are the coefficients in the dtype of y.

    Each iteration owns element i, so a plain load, compute and store is the
    update.
    """
    if _impl.static(op == "copy"):
        y[i] = x[i]
    elif _impl.static(op == "fill"):
        _store_all(y, i, ca)
    elif _impl.static(op == "scale"):
        y[i] = ca * y[i]
    elif _impl.static(op == "axpy"):
        y[i] = y[i] + ca * x[i]
    else:
        y[i] = cb * y[i] + ca * x[i]


@_ViewKernel
def _update_view_kernel(
    a: _NdarrayType(),
    a_value: _primitive_types.f64,
    b: _NdarrayType(),
    b_value: _primitive_types.f64,
    x: _NdarrayType(),
    y: _NdarrayType(),
    mask: _NdarrayType(),
    valid: _NdarrayType(),
    op: _template(),
    dtype: _template(),
):
    # An absent argument is None: a device coefficient, mask or flag the caller
    # did not pass, and x, a_value or b_value for an operation that does not
    # read it.
    ca = _cast(0, dtype)
    if _impl.static(_given(a_value)):
        ca = _cast(_coefficient(a, a_value, _impl.static(_given(a)), 0), dtype)
    cb = _cast(0, dtype)
    if _impl.static(_given(b_value)):
        cb = _cast(_coefficient(b, b_value, _impl.static(_given(b)), 0), dtype)
    go = _enabled(valid, 0, _impl.static(_given(valid)))
    for i in range(y.shape[0]):
        if go != 0:
            if _enabled(mask, i, _impl.static(_given(mask))) != 0:
                _update_element(x, y, i, ca, cb, op)


@_kernel
def _update_kernel(
    a: _template(),
    a_value: _primitive_types.f64,
    b: _template(),
    b_value: _primitive_types.f64,
    x: _template(),
    y: _template(),
    mask: _template(),
    valid: _template(),
    op: _template(),
):
    ca = _cast(_coefficient(a, a_value, _impl.static(_given(a)), None), y.dtype)
    cb = _cast(_coefficient(b, b_value, _impl.static(_given(b)), None), y.dtype)
    go = _enabled(valid, None, _impl.static(_given(valid)))
    for I in _grouped(y):
        if go != 0:
            if _enabled(mask, I, _impl.static(_given(mask))) != 0:
                _update_element(x, y, I, ca, cb, op)


@_func
def _product(x: _template(), y: _template(), i: _template(), dtype: _template()):
    """``x[i] . y[i]`` (sum of component products), formed in ``dtype``.

    ``dtype`` is that of the result, so f32 data summed into an f64 result
    has exact products. A squared norm passes x as y.
    """
    if _impl.static(len(_element_shape(x)) > 0):
        return (_cast(x[i], dtype) * _cast(y[i], dtype)).sum()
    return _cast(x[i], dtype) * _cast(y[i], dtype)


def _second(x, y):
    """The second factor of a sum of products: ``y``, or ``x`` when ``y`` is None (a squared norm)."""
    return x if y is None else y


@_func
def _finish(total, root: _template()):
    if _impl.static(root):
        return _sqrt(total)
    return total


@_ViewKernel
def _sum_view_kernel(
    out: _NdarrayType(),
    x: _NdarrayType(),
    y: _NdarrayType(),
    mask: _NdarrayType(),
    has_mask: _template(),
    root: _template(),
    dtype: _template(),
):
    # The sum goes through a local variable: Taichi gives each thread its own
    # partial sum for a reduction into a local or a 0-D field, but not for one
    # into an array element. On CUDA every launched thread adds its partial to
    # the total, so the loop end of the reductions is the array's length
    # itself, from which the launcher sizes the grid, and not an expression.
    total = _cast(0, dtype)
    for i in range(x.shape[0]):
        if _enabled(mask, i, _impl.static(has_mask)) != 0:
            total += _product(x, _second(x, y), i, dtype)
    out[0] = _finish(total, root)


@_kernel
def _sum_kernel(out: _template(), x: _template(), y: _template(), mask: _template(), root: _template()):
    out[None] = _cast(0, out.dtype)
    for I in _grouped(x):
        if _enabled(mask, I, _impl.static(_given(mask))) != 0:
            out[None] += _product(x, y, I, out.dtype)
    if _impl.static(root):
        out[None] = _sqrt(out[None])


@_func
def _abs_bits(v, dtype: _template()):
    """The bits of ``|v|`` (``v`` of float type ``dtype``) as a signed integer of that width.

    With the sign bit cleared, the integer order of the bit patterns is the
    order of the magnitudes: finite values below infinity, every NaN above
    it. Only integer operations are involved, so fast-math assumptions about
    NaNs and infinities do not apply.
    """
    one = _cast(1, _bits_type(dtype))
    sign = one << _impl.static(8 * _ti_core.data_type_size(dtype) - 1)
    return _bit_cast(v, _bits_type(dtype)) & ~sign


@_func
def _infinity_bits(dtype: _template()):
    """The bits of +infinity of float type ``dtype``, as from :func:`_abs_bits`."""
    if _impl.static(dtype == _primitive_types.f32):
        return _cast(0xFF, _primitive_types.i32) << 23
    return _cast(0x7FF, _primitive_types.i64) << 52


@_func
def _element_abs_bits(x: _template(), i: _template(), dtype: _template()):
    """The largest :func:`_abs_bits` among the components of ``x[i]``."""
    if _impl.static(len(_element_shape(x)) == 0):
        return _abs_bits(x[i], dtype)
    m = _cast(0, _bits_type(dtype))
    if _impl.static(len(_element_shape(x)) == 1):
        for k in _impl.static(range(_element_shape(x)[0])):
            m = _max(m, _abs_bits(x[i][k], dtype))
    else:
        for r in _impl.static(range(_element_shape(x)[0])):
            for c in _impl.static(range(_element_shape(x)[1])):
                m = _max(m, _abs_bits(x[i][r, c], dtype))
    return m


@_func
def _max_abs_result(m, finite: _template(), dtype: _template(), out_dtype: _template()):
    """The result of a magnitude reduction from ``m``, the largest :func:`_abs_bits` found (0 if none).

    ``finite``: 1 when ``m`` is below infinity (every element finite), else 0.
    Otherwise the value of ``m`` as an ``out_dtype`` number. An f32 value is
    widened to f64 through its bit pattern, with no f32 arithmetic, so a
    subnormal survives even where f32 arithmetic flushes subnormals to zero:
    a normal value moves its exponent and fraction into the f64 fields, a
    subnormal fraction f (value f * 2**-149) is converted from an integer to
    f64 and its exponent lowered by 149, which is exact. Infinity and NaN are
    written as the f64 bit patterns.
    """
    if _impl.static(finite):
        flag = 0
        if m < _infinity_bits(dtype):
            flag = 1
        return flag
    if _impl.static(out_dtype == dtype):
        return _bit_cast(m, dtype)
    wide = _cast(0, _primitive_types.i64)
    if m < _infinity_bits(dtype):
        exponent = m >> 23
        fraction = m & 0x7FFFFF
        if exponent != 0:
            # f64 exponent bias 1023 = f32 bias 127 + 896; 52 - 23 = 29 more fraction bits.
            wide = (_cast(exponent + 896, _primitive_types.i64) << 52) | (_cast(fraction, _primitive_types.i64) << 29)
        elif fraction != 0:
            wide = _bit_cast(_cast(fraction, out_dtype), _primitive_types.i64) - (_cast(149, _primitive_types.i64) << 52)
    else:
        wide = _infinity_bits(out_dtype)
        if m > _infinity_bits(dtype):
            # A quiet NaN.
            wide = wide | (_cast(1, _primitive_types.i64) << 51)
    return _bit_cast(wide, out_dtype)


@_ViewKernel
def _max_abs_view_kernel(
    out: _NdarrayType(),
    x: _NdarrayType(),
    mask: _NdarrayType(),
    has_mask: _template(),
    finite: _template(),
    dtype: _template(),
    out_dtype: _template(),
):
    # An integer maximum into a local, which Taichi reduces per thread as it
    # does a sum. _bits_type runs as Python while the kernel is compiled; a
    # type is not a value ti.static accepts.
    m = _cast(0, _bits_type(dtype))
    for i in range(x.shape[0]):
        if _enabled(mask, i, _impl.static(has_mask)) != 0:
            _atomic_max(m, _element_abs_bits(x, i, dtype))
    out[0] = _max_abs_result(m, finite, dtype, out_dtype)


@_kernel
def _max_abs_kernel(out: _template(), x: _template(), mask: _template(), finite: _template()):
    m = _cast(0, _bits_type(x.dtype))
    for I in _grouped(x):
        if _enabled(mask, I, _impl.static(_given(mask))) != 0:
            _atomic_max(m, _element_abs_bits(x, I, x.dtype))
    out[None] = _max_abs_result(m, finite, x.dtype, out.dtype)


def _row_major(field):
    """``(offset, stride)`` per axis for the row-major linear index of the field's domain."""
    shape = tuple(field.shape)
    offset = tuple(field.snode.ptr.offset) or (0,) * len(shape)
    strides = []
    step = 1
    for extent in reversed(shape):
        strides.append(step)
        step *= extent
    return tuple(zip(offset, reversed(strides)))


@_func
def _fold_partials(bank: _template(), first, num_partials, stride, mode: _template(), dtype: _template()):
    """Compensated sum of ``bank[first + k * stride]``, ``k < num_partials``, in one thread.

    ``bank`` is the partial-sum field or its view, taken by reference;
    ``first`` is 0 except for the later sums of :func:`multi_dot_into`.

    Every compensated step of ti.nw.linalg goes through here. Each step is a
    native step of :mod:`taichi.nw._compensated`, compiled without fast-math
    flags, so the kernel's ``fast_math`` setting cannot reassociate its
    additions and drop the compensation. For both methods the total is
    ``s + c``; the steps stay calls by default, so that last addition only
    adds two values the compiler cannot see into.

    When a partial is infinite or NaN, or the running sum overflows, the
    compensation becomes NaN (it subtracts infinity from infinity), so the
    plain sum of the partials is returned instead: +inf, -inf or NaN, as an
    uncompensated sum gives. The test reads the bits of ``s``, which come
    from the native steps, so fast-math assumptions about infinities in this
    kernel cannot remove it.
    """
    s = _cast(0, dtype)
    c = _cast(0, dtype)
    plain = _cast(0, dtype)
    for k in range(num_partials):
        term = bank[first + k * stride]
        plain += term
        if _impl.static(mode == "kahan"):
            s, c = _compensated.kahan_step(s, c, term)
        else:
            s, c = _compensated.neumaier_step(s, c, term)
    total = s + c
    if _abs_bits(s, dtype) >= _infinity_bits(dtype):
        total = plain
    return total


@_kernel
def _sum_compensated_kernel(
    out: _template(),
    x: _template(),
    y: _template(),
    mask: _template(),
    bank: _template(),
    num_partials: _primitive_types.i32,
    chunk: _primitive_types.i32,
    stride: _primitive_types.i32,
    mode: _template(),
    root: _template(),
):
    # The three top-level loops are three tasks that run in order: clear the
    # partials, add every element product into one partial (atomic adds, so
    # concurrent elements of one partial do not race), then one thread folds
    # the partials and writes out.
    for c in range(num_partials):
        bank[c * stride] = _cast(0, out.dtype)
    for I in _grouped(x):
        if _enabled(mask, I, _impl.static(_given(mask))) != 0:
            s = _product(x, y, I, out.dtype)
            lin = 0
            for d in _impl.static(range(len(x.shape))):
                lin += (I[d] - _impl.static(_row_major(x)[d][0])) * _impl.static(_row_major(x)[d][1])
            bank[((lin // chunk) % num_partials) * stride] += s
    for _ in range(1):
        out[None] = _finish(_fold_partials(bank, 0, num_partials, stride, mode, out.dtype), root)


@_ViewKernel
def _sum_compensated_view_kernel(
    out: _NdarrayType(),
    x: _NdarrayType(),
    y: _NdarrayType(),
    mask: _NdarrayType(),
    bank: _NdarrayType(),
    num_partials: _primitive_types.i32,
    chunk: _primitive_types.i32,
    stride: _primitive_types.i32,
    mode: _template(),
    has_mask: _template(),
    root: _template(),
    dtype: _template(),
):
    # The same three tasks as _sum_compensated_kernel. The array index i is
    # the row-major linear index of the field, so every element goes to the
    # partial it goes to there.
    for c in range(num_partials):
        bank[c * stride] = _cast(0, dtype)
    for i in range(x.shape[0]):
        if _enabled(mask, i, _impl.static(has_mask)) != 0:
            bank[((i // chunk) % num_partials) * stride] += _product(x, _second(x, y), i, dtype)
    for _ in range(1):
        out[0] = _finish(_fold_partials(bank, 0, num_partials, stride, mode, dtype), root)


# Several dot products of x in one pass. The m sums are the components of one
# local vector, so each thread keeps its own partial vector as it does a
# scalar sum; in the compensated modes sum k has its own block of partials in
# the bank (see _partial_bank). The view kernels have _MAX_MULTI parameters
# for the ys, of which the first m are arrays and the others None; m is a
# template argument, so there is one instance per m.


@_ViewKernel
def _multi_sum_view_kernel(
    outs: _NdarrayType(),
    x: _NdarrayType(),
    y0: _NdarrayType(),
    y1: _NdarrayType(),
    y2: _NdarrayType(),
    y3: _NdarrayType(),
    y4: _NdarrayType(),
    y5: _NdarrayType(),
    y6: _NdarrayType(),
    y7: _NdarrayType(),
    mask: _NdarrayType(),
    first: _primitive_types.i32,
    m: _template(),
    has_mask: _template(),
    dtype: _template(),
):
    ys = _impl.static((y0, y1, y2, y3, y4, y5, y6, y7))
    total = _Vector([_cast(0, dtype) for _ in range(m)])
    for i in range(x.shape[0]):
        if _enabled(mask, i, _impl.static(has_mask)) != 0:
            total += _Vector([_product(x, ys[k], i, dtype) for k in range(m)])
    for k in _impl.static(range(m)):
        outs[first + k] = total[k]


@_kernel
def _multi_sum_kernel(
    outs: _template(), x: _template(), ys: _template(), mask: _template(), first: _primitive_types.i32
):
    total = _Vector([_cast(0, outs.dtype) for _ in range(len(ys))])
    for I in _grouped(x):
        if _enabled(mask, I, _impl.static(_given(mask))) != 0:
            total += _Vector([_product(x, ys[k], I, outs.dtype) for k in range(len(ys))])
    for k in _impl.static(range(len(ys))):
        outs[first + k] = total[k]


@_ViewKernel
def _multi_sum_compensated_view_kernel(
    outs: _NdarrayType(),
    x: _NdarrayType(),
    y0: _NdarrayType(),
    y1: _NdarrayType(),
    y2: _NdarrayType(),
    y3: _NdarrayType(),
    y4: _NdarrayType(),
    y5: _NdarrayType(),
    y6: _NdarrayType(),
    y7: _NdarrayType(),
    mask: _NdarrayType(),
    bank: _NdarrayType(),
    first: _primitive_types.i32,
    num_partials: _primitive_types.i32,
    chunk: _primitive_types.i32,
    stride: _primitive_types.i32,
    mode: _template(),
    m: _template(),
    has_mask: _template(),
    dtype: _template(),
):
    # The three tasks of _sum_compensated_view_kernel, for m sums: element i
    # goes to the same partial in every sum, the one dot_into gives it.
    ys = _impl.static((y0, y1, y2, y3, y4, y5, y6, y7))
    for c in range(num_partials):
        for k in _impl.static(range(m)):
            bank[(k * _MAX_PARTIALS + c) * stride] = _cast(0, dtype)
    for i in range(x.shape[0]):
        if _enabled(mask, i, _impl.static(has_mask)) != 0:
            part = (i // chunk) % num_partials
            for k in _impl.static(range(m)):
                bank[(k * _MAX_PARTIALS + part) * stride] += _product(x, ys[k], i, dtype)
    for _ in range(1):
        for k in _impl.static(range(m)):
            base = k * _MAX_PARTIALS * stride
            outs[first + k] = _fold_partials(bank, base, num_partials, stride, mode, dtype)


@_kernel
def _multi_sum_compensated_kernel(
    outs: _template(),
    x: _template(),
    ys: _template(),
    mask: _template(),
    bank: _template(),
    first: _primitive_types.i32,
    num_partials: _primitive_types.i32,
    chunk: _primitive_types.i32,
    stride: _primitive_types.i32,
    mode: _template(),
):
    for c in range(num_partials):
        for k in _impl.static(range(len(ys))):
            bank[(k * _MAX_PARTIALS + c) * stride] = _cast(0, outs.dtype)
    for I in _grouped(x):
        if _enabled(mask, I, _impl.static(_given(mask))) != 0:
            lin = 0
            for d in _impl.static(range(len(x.shape))):
                lin += (I[d] - _impl.static(_row_major(x)[d][0])) * _impl.static(_row_major(x)[d][1])
            part = (lin // chunk) % num_partials
            for k in _impl.static(range(len(ys))):
                bank[(k * _MAX_PARTIALS + part) * stride] += _product(x, ys[k], I, outs.dtype)
    for _ in range(1):
        for k in _impl.static(range(len(ys))):
            base = k * _MAX_PARTIALS * stride
            outs[first + k] = _fold_partials(bank, base, num_partials, stride, mode, outs.dtype)


# Fused update and sum. Operands u, v, w, t are, for op "xr"
# (update_x_r_and_norm_sq_into), x, r, p and Ap; for op "zd"
# (mul_and_dot_into), z, r, diag and None. ca and cb are alpha and
# -alpha in the dtype of the fields.


@_func
def _fused_element(
    u: _template(),
    v: _template(),
    w: _template(),
    t: _template(),
    i: _template(),
    ca,
    cb,
    op: _template(),
    dtype: _template(),
):
    """Update element i and return its term of the sum, in ``dtype``."""
    if _impl.static(op == "xr"):
        # The element bodies of axpy(alpha, p, x) and axpy(alpha, Ap, r,
        # scale=-1), in that order, then r . r with the new r.
        _update_element(w, u, i, ca, cb, "axpy")
        _update_element(t, v, i, cb, ca, "axpy")
        return _product(v, v, i, dtype)
    u[i] = w[i] * v[i]
    return _product(v, u, i, dtype)


@_ViewKernel
def _fused_view_kernel(
    out: _NdarrayType(),
    u: _NdarrayType(),
    v: _NdarrayType(),
    w: _NdarrayType(),
    t: _NdarrayType(),
    a: _NdarrayType(),
    a_value: _primitive_types.f64,
    mask: _NdarrayType(),
    valid: _NdarrayType(),
    op: _template(),
    given: _template(),
    dtype: _template(),
    out_dtype: _template(),
):
    # given says which of a, mask and valid the caller passed.
    ca = _cast(_coefficient(a, a_value, _impl.static(given[0]), 0), dtype)
    cb = _cast(_coefficient(a, -a_value, _impl.static(given[0]), 0), dtype)
    go = _enabled(valid, 0, _impl.static(given[2]))
    total = _cast(0, out_dtype)
    for i in range(v.shape[0]):
        if go != 0:
            if _enabled(mask, i, _impl.static(given[1])) != 0:
                total += _fused_element(u, v, w, t, i, ca, cb, op, out_dtype)
    if go != 0:
        out[0] = total


@_kernel
def _fused_kernel(
    out: _template(),
    u: _template(),
    v: _template(),
    w: _template(),
    t: _template(),
    a: _template(),
    a_value: _primitive_types.f64,
    mask: _template(),
    valid: _template(),
    op: _template(),
):
    ca = _cast(_coefficient(a, a_value, _impl.static(_given(a)), None), v.dtype)
    cb = _cast(_coefficient(a, -a_value, _impl.static(_given(a)), None), v.dtype)
    go = _enabled(valid, None, _impl.static(_given(valid)))
    total = _cast(0, out.dtype)
    for I in _grouped(v):
        if go != 0:
            if _enabled(mask, I, _impl.static(_given(mask))) != 0:
                total += _fused_element(u, v, w, t, I, ca, cb, op, out.dtype)
    if go != 0:
        out[None] = total


@_ViewKernel
def _fused_compensated_view_kernel(
    out: _NdarrayType(),
    u: _NdarrayType(),
    v: _NdarrayType(),
    w: _NdarrayType(),
    t: _NdarrayType(),
    a: _NdarrayType(),
    a_value: _primitive_types.f64,
    mask: _NdarrayType(),
    valid: _NdarrayType(),
    bank: _NdarrayType(),
    num_partials: _primitive_types.i32,
    chunk: _primitive_types.i32,
    stride: _primitive_types.i32,
    mode: _template(),
    op: _template(),
    given: _template(),
    dtype: _template(),
    out_dtype: _template(),
):
    ca = _cast(_coefficient(a, a_value, _impl.static(given[0]), 0), dtype)
    cb = _cast(_coefficient(a, -a_value, _impl.static(given[0]), 0), dtype)
    go = _enabled(valid, 0, _impl.static(given[2]))
    for c in range(num_partials):
        bank[c * stride] = _cast(0, out_dtype)
    for i in range(v.shape[0]):
        if go != 0:
            if _enabled(mask, i, _impl.static(given[1])) != 0:
                term = _fused_element(u, v, w, t, i, ca, cb, op, out_dtype)
                bank[((i // chunk) % num_partials) * stride] += term
    for _ in range(1):
        if go != 0:
            out[0] = _fold_partials(bank, 0, num_partials, stride, mode, out_dtype)


@_kernel
def _fused_compensated_kernel(
    out: _template(),
    u: _template(),
    v: _template(),
    w: _template(),
    t: _template(),
    a: _template(),
    a_value: _primitive_types.f64,
    mask: _template(),
    valid: _template(),
    bank: _template(),
    num_partials: _primitive_types.i32,
    chunk: _primitive_types.i32,
    stride: _primitive_types.i32,
    mode: _template(),
    op: _template(),
):
    ca = _cast(_coefficient(a, a_value, _impl.static(_given(a)), None), v.dtype)
    cb = _cast(_coefficient(a, -a_value, _impl.static(_given(a)), None), v.dtype)
    go = _enabled(valid, None, _impl.static(_given(valid)))
    for c in range(num_partials):
        bank[c * stride] = _cast(0, out.dtype)
    for I in _grouped(v):
        if go != 0:
            if _enabled(mask, I, _impl.static(_given(mask))) != 0:
                lin = 0
                for d in _impl.static(range(len(v.shape))):
                    lin += (I[d] - _impl.static(_row_major(v)[d][0])) * _impl.static(_row_major(v)[d][1])
                term = _fused_element(u, v, w, t, I, ca, cb, op, out.dtype)
                bank[((lin // chunk) % num_partials) * stride] += term
    for _ in range(1):
        if go != 0:
            out[None] = _fold_partials(bank, 0, num_partials, stride, mode, out.dtype)


# Partial-sum banks keyed by the Taichi runtime, so ti.reset() or ti.init()
# never reuses a field of a destroyed program; inner key is the dtype name.
_PARTIAL_BANKS = _weakref.WeakKeyDictionary()


def _host_cpu():
    return _ti_core.arch_name(_impl.current_cfg().arch) in ("x64", "arm64")


def _partial_bank(dtype, sums=1):
    """The partial-sum field of this program and dtype for ``sums`` sums at once (1 or ``_MAX_MULTI``).

    Partial c of sum k is at slot ``(k * _MAX_PARTIALS + c) * stride``, so
    each sum has the layout of the single-sum bank. The single-sum bank and
    the bank of :func:`multi_dot_into` are separate fields, so a program that
    never calls ``multi_dot_into`` allocates only the small one.
    """
    runtime = _impl.get_runtime()
    banks = _PARTIAL_BANKS.setdefault(runtime, {})
    key = (str(dtype), sums)
    bank = banks.get(key)
    if bank is None:
        # Materialize pending fields first, as the next kernel launch would,
        # so the bank's tree does not take the place of the default tree.
        runtime.materialize()
        bank = _impl.field(dtype)
        builder = _FieldsBuilder()
        builder.dense(_axis_i, sums * _MAX_PARTIALS * (_CPU_STRIDE if _host_cpu() else 1)).place(bank)
        builder.finalize()
        banks[key] = bank
    return bank


def _partition(num_elements):
    """``(num_partials, chunk, stride)`` of a compensated sum of this many elements on this backend."""
    partials = _MIN_PARTIALS
    while partials < _MAX_PARTIALS and num_elements // partials > _TARGET_CHUNK:
        partials *= 2
    if _host_cpu():
        return partials, max(1, -(-num_elements // partials)), _CPU_STRIDE
    return partials, 1, 1


def _update_operands(name, x, y, roles=("x", "y")):
    """Descriptors of the operand fields ``x`` (read) and ``y`` (written) of an update."""
    dx, dy = describe(x), describe(y)
    rx, ry = roles
    if not dx.same_domain(dy) or dx.element_shape != dy.element_shape:
        raise FieldLayoutError(
            f"{name} needs {rx} and {ry} of one domain and element shape, got "
            f"{dx.shape}+{dx.offset}{dx.element_shape} and {dy.shape}+{dy.offset}{dy.element_shape}"
        )
    if dx.dtype != dy.dtype:
        raise FieldLayoutError(f"{name} needs {rx} and {ry} of one dtype, got {dx.dtype} and {dy.dtype}")
    if dx.aliases(dy) and dx.leaf_snode_ids != dy.leaf_snode_ids:
        raise FieldLayoutError(f"{name} operands {rx} and {ry} partly share storage")
    return dx, dy


def _plain_number(value):
    """A coefficient as the caller gave it when it is a field, else as a Python float.

    The conversion runs ``__float__`` of the caller's object, so it comes
    before anything is read from the operands.
    """
    return value if isinstance(value, _Field) else float(value)


def _coefficient_arg(name, role, value, factor, target, dt):
    """Kernel arguments ``(field, number)`` of a coefficient of an update writing ``target`` (descriptor ``dt``).

    ``value`` comes from :func:`_plain_number` and ``factor`` is a float. A
    0-D float field is read on the device and multiplied by ``factor``
    there; a Python number is multiplied by ``factor`` here. Both products
    are f64.
    """
    if isinstance(value, _Field):
        dv = _device_scalar(value, role)
        if dv.aliases(dt):
            raise FieldLayoutError(f"{name} coefficient {role} is stored in {target}")
        return value, _coefficient_number(value, factor)
    return None, _coefficient_number(value, factor)


def _coefficient_number(value, factor):
    """The number of :func:`_coefficient_arg`."""
    return factor if isinstance(value, _Field) else value * factor


def _run_update_again(launch, a_value, b_value):
    """Run the kept launch of an update with these numbers (None for one that the update does not read)."""
    args = launch.args
    launch.run((args[0], a_value, args[2], b_value, *args[4:]))


def _launch_update(op, x, y, dy, a=(None, None), b=(None, None), mask=None, valid=None):
    """Run update ``op`` writing ``y``; ``a`` and ``b`` are pairs from :func:`_coefficient_arg`.

    ``x``, ``a`` and ``b`` are left out by the operations that do not read them.
    """
    (a_field, a_value), (b_field, b_value) = a, b
    views = _optional_views(
        (x, dy.element_shape), (y, dy.element_shape), (a_field, ()), (b_field, ()), (mask, ()), (valid, ())
    )
    if views is None:
        # These kernels always take both numbers.
        a_value = 1.0 if a_value is None else a_value
        b_value = 1.0 if b_value is None else b_value
        _update_kernel(a_field, a_value, b_field, b_value, x, y, mask, valid, op)
        return
    view_x, view_y, view_a, view_b, view_mask, view_valid = views
    args = (view_a, a_value, view_b, b_value, view_x, view_y, view_mask, view_valid, op, dy.dtype)
    _update_view_kernel(*args)
    _keep_launch(op, None, (y, x, a_field, b_field, mask, valid), _update_view_kernel, args)


def copy(dst, src, *, mask=None, valid=None):
    """``dst <- src`` over the whole field ``dst``.

    ``src`` and ``dst`` have one domain, element shape and dtype; ``src`` may
    be ``dst`` (the same storage), but not share only part of it. With
    ``mask`` only the elements where the mask is nonzero are written; the
    values of the others take no part (they may still be loaded). With
    ``valid`` (a 0-D integer field) nothing is written when
    ``valid[None] == 0`` on the device.
    """
    launch = _kept_launch("copy", None, (dst, src, None, None, mask, valid))
    if launch is not None:
        launch.run(launch.args)
        return
    _, dd = _update_operands("copy", src, dst, ("src", "dst"))
    _validity_flag(valid)
    _mask_check(mask, dd)
    _launch_update("copy", src, dst, dd, mask=mask, valid=valid)


def fill(out, value, *, mask=None, valid=None):
    """``out <- value`` in every component of every element of ``out``.

    ``value`` is a 0-D float field (read on the device when the update runs)
    or a Python number; it is formed in f64 and rounded to the dtype of
    ``out`` once. A ``value`` field must not be stored in ``out``. ``mask``
    and ``valid`` act as in :func:`copy`.
    """
    value = _plain_number(value)
    value_field = value if isinstance(value, _Field) else None
    launch = _kept_launch("fill", None, (out, None, value_field, None, mask, valid))
    if launch is not None:
        _run_update_again(launch, _coefficient_number(value, 1.0), None)
        return
    do = describe(out)
    _validity_flag(valid)
    _mask_check(mask, do)
    a = _coefficient_arg("fill", "value", value, 1.0, "out", do)
    _launch_update("fill", None, out, do, a=a, mask=mask, valid=valid)


def scale(alpha, y, *, mask=None, valid=None):
    """``y <- alpha * y``.

    ``alpha`` is a 0-D float field (read on the device when the update runs)
    or a Python number, formed in f64 and rounded to the dtype of ``y`` once;
    an ``alpha`` field must not be stored in ``y``. ``mask`` and ``valid``
    act as in :func:`copy`.
    """
    alpha = _plain_number(alpha)
    alpha_field = alpha if isinstance(alpha, _Field) else None
    launch = _kept_launch("scale",None, (y, None, alpha_field, None, mask, valid))
    if launch is not None:
        _run_update_again(launch, _coefficient_number(alpha, 1.0), None)
        return
    dy = describe(y)
    _validity_flag(valid)
    _mask_check(mask, dy)
    a = _coefficient_arg("scale", "alpha", alpha, 1.0, "y", dy)
    _launch_update("scale", None, y, dy, a=a, mask=mask, valid=valid)


def axpy(alpha, x, y, *, scale=1.0, mask=None, valid=None):
    """``y <- y + scale * alpha * x`` over the whole field ``y``.

    ``alpha`` is a 0-D float field (read on the device when the update runs) or a
    Python number. ``scale`` is a Python number, typically ``1`` or ``-1``. With
    ``valid`` (a 0-D integer field) the update is skipped on the device when
    ``valid[None] == 0``; with ``mask`` only the elements where the mask is
    nonzero are written. ``x`` and ``y`` have the same domain, element
    shape and dtype; ``x`` may be ``y`` (the same storage), but not share only
    part of it. The coefficient is formed in f64 and rounded to the field dtype
    once.
    """
    alpha, scale = _plain_number(alpha), float(scale)
    alpha_field = alpha if isinstance(alpha, _Field) else None
    launch = _kept_launch("axpy",None, (y, x, alpha_field, None, mask, valid))
    if launch is not None:
        _run_update_again(launch, _coefficient_number(alpha, scale), None)
        return
    _, dy = _update_operands("axpy", x, y)
    _validity_flag(valid)
    _mask_check(mask, dy)
    a = _coefficient_arg("axpy", "alpha", alpha, scale, "y", dy)
    _launch_update("axpy", x, y, dy, a=a, mask=mask, valid=valid)


def axpby(alpha, x, beta, y, *, scale_x=1.0, scale_y=1.0, mask=None, valid=None):
    """``y <- (scale_y * beta) * y + (scale_x * alpha) * x``.

    ``alpha`` and ``beta`` are 0-D float fields (read on the device when the
    update runs) or Python numbers; ``scale_x`` and ``scale_y`` are Python
    numbers. Each coefficient is formed in f64 and rounded to the dtype of
    ``y`` once. A coefficient field must not be stored in ``y``. Operands,
    ``mask`` and ``valid`` are as in :func:`axpy`.
    """
    alpha, scale_x = _plain_number(alpha), float(scale_x)
    beta, scale_y = _plain_number(beta), float(scale_y)
    alpha_field = alpha if isinstance(alpha, _Field) else None
    beta_field =beta if isinstance(beta, _Field) else None
    launch = _kept_launch("axpby", None, (y, x, alpha_field, beta_field, mask, valid))
    if launch is not None:
        _run_update_again(launch, _coefficient_number(alpha, scale_x), _coefficient_number(beta, scale_y))
        return
    _, dy = _update_operands("axpby", x, y)
    _validity_flag(valid)
    _mask_check(mask, dy)
    a = _coefficient_arg("axpby", "alpha", alpha, scale_x, "y", dy)
    b = _coefficient_arg("axpby", "beta", beta, scale_y, "y", dy)
    _launch_update("axpby", x, y, dy, a=a, b=b, mask=mask, valid=valid)


def _check_reduction_mode(name, reduction_mode):
    """The entry of ``_REDUCTION_MODES`` equal to ``reduction_mode``; ValueError when there is none.

    The operations go on with the returned ``str``. The caller's object only
    has to compare equal to it; a ``str`` subclass need not be hashable.
    """
    for mode in _REDUCTION_MODES:
        if mode == reduction_mode:
            return mode
    raise ValueError(f"{name} reduction_mode must be one of {_REDUCTION_MODES}, got {reduction_mode!r}")


def _reduction_out(name, out, dx):
    """Descriptor of the 0-D float result ``out`` of a reduction over the single operand ``dx``."""
    do = _device_scalar(out, "out")
    if do.dtype == _primitive_types.f32 and dx.dtype == _primitive_types.f64:
        raise FieldLayoutError(f"{name} out must not be narrower than x (f32 out for f64 x)")
    if do.aliases(dx):
        raise FieldLayoutError(f"{name} out is stored in x")
    return do


def _launch_sum(name, out, do, x, y, dx, mask, reduction_mode, root):
    """``out <- sum of x . y`` (or its square root when ``root``) in ``reduction_mode``."""
    has_mask = mask is not None
    operands = [(out, ()), (x, dx.element_shape), (y, dx.element_shape), (mask, ())]
    if reduction_mode == "atomic":
        views = _optional_views(*operands)
        if views is None:
            _sum_kernel(out, x, y, mask, root)
            return
        view_out, view_x, view_y, view_mask = views
        # A squared norm passes its field once.
        view_y = None if y is x else view_y
        args = (view_out, view_x, view_y, view_mask, has_mask, root, do.dtype)
        _sum_view_kernel(*args)
        _keep_launch(name, reduction_mode, (out, x, y, mask), _sum_view_kernel, args)
        return
    _native.check_native_arch(f'ti.nw.linalg.{name}(reduction_mode="{reduction_mode}")')
    num_elements = 1
    for extent in dx.shape:
        num_elements *= extent
    num_partials, chunk, stride = _partition(num_elements)
    bank = _partial_bank(do.dtype)
    # The bank is created before any view is formed.
    views = _optional_views(*operands, (bank, ()))
    if views is None:
        _sum_compensated_kernel(out, x, y, mask, bank, num_partials, chunk, stride, reduction_mode, root)
        return
    view_out, view_x, view_y, view_mask, view_bank = views
    view_y = None if y is x else view_y
    args = (
        view_out,
        view_x,
        view_y,
        view_mask,
        view_bank,
        num_partials,
        chunk,
        stride,
        reduction_mode,
        has_mask,
        root,
        do.dtype,
    )
    _sum_compensated_view_kernel(*args)
    _keep_launch(name, reduction_mode, (out, x, y, mask), _sum_compensated_view_kernel, args, bank)


def dot_into(out, x, y, *, reduction_mode="atomic", mask=None):
    """``out[None] <- sum over the domain of x . y`` (component-wise products).

    ``out`` is a 0-D float field whose dtype is that of ``x`` or wider (an f64
    ``out`` accumulates f32 operands in f64). The value stays on the device; it
    is read on the host only when the caller reads ``out[None]``.

    ``reduction_mode`` selects how the products are added, in the dtype of
    ``out``:

    * ``"atomic"`` (default): every element product is added atomically to
      ``out``. The order of additions is not fixed; the error bound grows with
      the number of elements n, ``(n - 1) u sum|x_i y_i|`` (u the unit
      roundoff of ``out``).
    * ``"kahan"`` and ``"neumaier"``: a two-phase compensated sum. The
      products are added atomically into P partial sums (P a power of two in
      [64, 4096], about 1024 elements each), then one thread folds the P
      partials in a fixed order with Kahan or Neumaier (improved
      Kahan-Babuska) compensation, one native step of
      :mod:`taichi.nw._compensated` per partial. The steps are compiled
      without fast-math flags, so ``fast_math`` does not remove the
      compensation. With m elements per partial, the
      partials carry about ``m u sum|x_i y_i|``; the Kahan fold adds about
      ``2u`` times the sum of the partials' magnitudes, the Neumaier fold
      about ``u |sum|`` plus ``P^2 u^2`` times that sum. Neumaier is
      therefore much better when partials cancel, such as one large positive
      and one large negative partial among small ones. The order inside a
      partial is not fixed; the fold order is.

    Operands passed as field views (see the module description) share one
    kernel instance per mode, element type of ``x`` and dtype of ``out``;
    otherwise every mode compiles one instance per set of ``out``, ``x`` and
    ``y`` objects. With views the element products are summed per thread and
    the per-thread sums are added to give ``out``, as in the other route.
    The compensated modes also use a partial-sum bank allocated once per
    program and dtype of ``out``. Any other mode raises ``ValueError``.

    The native steps exist only on the x64, arm64 and CUDA backends. On any
    other backend a compensated mode raises ``TaichiSyntaxError`` when
    ``dot_into`` is called, after the operand checks and before anything is
    compiled or allocated; ``"atomic"`` works on every backend.

    With ``mask`` only the elements where the mask is nonzero are added; an
    empty or all-zero mask gives 0.

    An infinite or NaN product, or a sum that overflows, gives the result of
    the plain sum in every mode (+inf, -inf or NaN), not the NaN that the
    compensation would produce.
    """
    reduction_mode = _check_reduction_mode("dot_into", reduction_mode)
    launch = _kept_launch("dot_into", reduction_mode, (out, x, y, mask))
    if launch is not None:
        launch.run(launch.args)
        return
    dx, dy = describe(x), describe(y)
    do = _device_scalar(out, "out")
    if not dx.same_domain(dy) or dx.element_shape != dy.element_shape:
        raise FieldLayoutError("dot_into needs x and y of one domain and element shape")
    if dx.dtype != dy.dtype:
        raise FieldLayoutError(f"dot_into needs x and y of one dtype, got {dx.dtype} and {dy.dtype}")
    if do.dtype == _primitive_types.f32 and dx.dtype == _primitive_types.f64:
        raise FieldLayoutError("dot_into out must not be narrower than x and y (f32 out for f64 operands)")
    if do.aliases(dx) or do.aliases(dy):
        raise FieldLayoutError("dot_into out is stored in x or y")
    if dx.aliases(dy) and dx.leaf_snode_ids != dy.leaf_snode_ids:
        raise FieldLayoutError("dot_into operands x and y partly share storage")
    _mask_check(mask, dx)
    _launch_sum("dot_into", out, do, x, y, dx, mask, reduction_mode, False)


def norm_sq_into(out, x, *, reduction_mode="atomic", mask=None):
    """``out[None] <- sum over the domain of x . x`` (all components squared, the Frobenius norm squared).

    ``out``, ``reduction_mode``, its backends and error bounds, and ``mask``
    are as in :func:`dot_into` with ``y`` = ``x``: it is the same sum, with
    the same partial-sum bank.
    """
    reduction_mode = _check_reduction_mode("norm_sq_into", reduction_mode)
    launch = _kept_launch("norm_sq_into", reduction_mode, (out, x, x, mask))
    if launch is not None:
        launch.run(launch.args)
        return
    dx = describe(x)
    do = _reduction_out("norm_sq_into", out, dx)
    _mask_check(mask, dx)
    _launch_sum("norm_sq_into", out, do, x, x, dx, mask, reduction_mode, False)


def norm_into(out, x, *, reduction_mode="atomic", mask=None):
    """``out[None] <- sqrt(sum over the domain of x . x)``.

    The sum of :func:`norm_sq_into`, followed by a square root in the dtype of
    ``out`` in the same launch. The square root is compiled under the
    kernel's ``fast_math`` setting, which on CUDA allows an approximate f32
    square root.
    """
    reduction_mode = _check_reduction_mode("norm_into", reduction_mode)
    launch = _kept_launch("norm_into", reduction_mode, (out, x, x, mask))
    if launch is not None:
        launch.run(launch.args)
        return
    dx = describe(x)
    do = _reduction_out("norm_into", out, dx)
    _mask_check(mask, dx)
    _launch_sum("norm_into", out, do, x, x, dx, mask, reduction_mode, True)


def _launch_max_abs(name, out, x, dx, mask, finite, out_dtype):
    views = _optional_views((out, ()), (x, dx.element_shape), (mask, ()))
    if views is None:
        _max_abs_kernel(out, x, mask, finite)
        return
    view_out, view_x, view_mask = views
    args = (view_out, view_x, view_mask, mask is not None, finite, dx.dtype, out_dtype)
    _max_abs_view_kernel(*args)
    _keep_launch(name, None, (out, x, mask), _max_abs_view_kernel, args)


def max_abs_into(out, x, *, mask=None):
    """``out[None] <- max over the domain of |x_i|`` (every component of every element).

    ``out`` is a 0-D float field whose dtype is that of ``x`` or wider. The
    result is 0 when no element is active, +inf when the largest magnitude
    is infinite, and NaN when any active component is NaN. The maximum is
    taken over the bit patterns of the magnitudes as integers, which orders
    them as numbers with every NaN above infinity, so the result is exact
    and does not depend on ``fast_math`` or on the order of the elements.
    With ``mask`` only the elements where the mask is nonzero are taken.
    An f32 ``x`` into an f64 ``out`` is widened exactly, subnormals
    included.
    """
    launch = _kept_launch("max_abs_into", None, (out, x, mask))
    if launch is not None:
        launch.run(launch.args)
        return
    dx = describe(x)
    do = _reduction_out("max_abs_into", out, dx)
    _mask_check(mask, dx)
    _launch_max_abs("max_abs_into", out, x, dx, mask, False, do.dtype)


def check_finite_into(flag, x, *, mask=None):
    """``flag[None] <- 1`` when every component of every active element of ``x`` is finite, else 0.

    ``flag`` is a 0-D i32 field. NaN, +inf and -inf are not finite. The test
    looks at the bit patterns, as :func:`max_abs_into` does, so it holds
    under ``fast_math``. With ``mask`` only the elements where the mask is
    nonzero are tested; with no active element the flag is 1.
    """
    launch = _kept_launch("check_finite_into", None, (flag, x, mask))
    if launch is not None:
        launch.run(launch.args)
        return
    dx = describe(x)
    df = _describe(flag, (_primitive_types.i32,), "check_finite_into flag must be an i32 field")
    if df.kind != "scalar" or df.shape != ():
        raise FieldLayoutError("check_finite_into flag must be a 0-D i32 field (ti.field(ti.i32, shape=()))")
    _mask_check(mask, dx)
    _launch_max_abs("check_finite_into", flag, x, dx, mask, True, None)


def _num_elements(desc):
    n = 1
    for extent in desc.shape:
        n *= extent
    return n


def _launch_multi(outs, do, x, dx, group, first, mask, reduction_mode, bank, partition):
    """One pass over x forming the dot products of x with each field of ``group`` (at most ``_MAX_MULTI``)."""
    m = len(group)
    has_mask = mask is not None
    es = dx.element_shape
    operands = [(outs, ()), (x, es)] + [(y, es) for y in group] + [(mask, ()), (bank, ())]
    views = _optional_views(*operands)
    if views is None:
        # Template route: the index of element `first` of outs is its offset plus first.
        start = do.offset[0] + first
        if bank is None:
            _multi_sum_kernel(outs, x, tuple(group), mask, start)
        else:
            _multi_sum_compensated_kernel(outs, x, tuple(group), mask, bank, start, *partition, reduction_mode)
        return
    view_outs, view_x = views[0], views[1]
    view_ys = views[2 : 2 + m] + [None] * (_MAX_MULTI - m)
    view_mask = views[2 + m]
    if bank is None:
        kernel = _multi_sum_view_kernel
        args = (view_outs, view_x, *view_ys, view_mask, first, m, has_mask, do.dtype)
    else:
        kernel = _multi_sum_compensated_view_kernel
        args = (
            view_outs,
            view_x,
            *view_ys,
            view_mask,
            views[3 + m],
            first,
            *partition,
            reduction_mode,
            m,
            has_mask,
            do.dtype,
        )
    kernel(*args)
    if first == 0:
        # The whole of a later call with these fields as ys.
        _keep_launch("multi_dot_into", reduction_mode, (outs, x, *group, mask), kernel, args, bank)


def multi_dot_into(outs, x, ys, *, reduction_mode="atomic", mask=None):
    """``outs[k] <- x . ys[k]`` for ``k < len(ys)``, the products of one pass over ``x``.

    ``outs`` is a 1-D dense float field with at least ``len(ys)`` elements;
    ``outs[k]`` is its k-th element counted from the first (index
    ``offset + k``), and the other elements are not written. ``ys`` is a
    non-empty sequence of fields with the domain, element shape and dtype of
    ``x``; each may be ``x`` but not share only part of its storage, and
    none may share storage with ``outs``. The dtype of ``outs`` is that of
    ``x`` or wider.

    Up to 8 products are formed in one pass over ``x``: each element of ``x``
    is loaded once and multiplied with the element of every ``y``. Their m
    sums are the components of one vector that each thread accumulates, as
    :func:`dot_into` accumulates one sum. In the compensated modes every
    product has its own block of partials in a bank of 8 blocks (allocated
    once per program and dtype of ``outs``, separately from the bank of
    :func:`dot_into`), with the partition :func:`dot_into` uses for this
    field, and each block is folded as :func:`dot_into` folds its partials.
    More than 8 fields take one further pass per 8 (or fewer) of them.

    Each ``outs[k]`` equals ``dot_into(out, x, ys[k], ...)`` up to the order
    of the additions, which neither fixes; it is bit-identical where the
    sums do not depend on that order (for example integer-valued data). The
    reduction modes, their backends, the treatment of infinite terms and
    ``mask`` are those of :func:`dot_into`. On the field-view route one
    kernel is compiled per number of fields in a pass, m from 1 to 8, for
    each mode and element type, and serves every field of that kind.
    """
    name = "multi_dot_into"
    reduction_mode = _check_reduction_mode(name, reduction_mode)
    ys = tuple(ys)
    if not ys:
        raise ValueError("multi_dot_into needs at least one field in ys")
    if len(ys) <= _MAX_MULTI:
        launch = _kept_launch(name, reduction_mode, (outs, x, *ys, mask))
        if launch is not None:
            launch.run(launch.args)
            return
    dx = describe(x)
    dys = [describe(y) for y in ys]
    for k, dy in enumerate(dys):
        if not dx.same_domain(dy) or dx.element_shape != dy.element_shape:
            raise FieldLayoutError(f"multi_dot_into needs x and ys[{k}] of one domain and element shape")
        if dx.dtype != dy.dtype:
            raise FieldLayoutError(
                f"multi_dot_into needs x and ys[{k}] of one dtype, got {dx.dtype} and {dy.dtype}"
            )
        if dx.aliases(dy) and dx.leaf_snode_ids != dy.leaf_snode_ids:
            raise FieldLayoutError(f"multi_dot_into operands x and ys[{k}] partly share storage")
    do = describe(outs)
    if do.kind != "scalar" or len(do.shape) != 1:
        raise FieldLayoutError(f"multi_dot_into outs must be a 1-D scalar float field, got shape {do.shape}")
    if do.shape[0] < len(ys):
        raise FieldLayoutError(f"multi_dot_into outs has {do.shape[0]} elements for {len(ys)} fields")
    if do.dtype == _primitive_types.f32 and dx.dtype == _primitive_types.f64:
        raise FieldLayoutError("multi_dot_into outs must not be narrower than x (f32 outs for f64 operands)")
    if do.aliases(dx) or any(do.aliases(dy) for dy in dys):
        raise FieldLayoutError("multi_dot_into outs is stored in x or in one of ys")
    _mask_check(mask, dx)
    bank, partition = None, None
    if reduction_mode != "atomic":
        _native.check_native_arch(f'ti.nw.linalg.multi_dot_into(reduction_mode="{reduction_mode}")')
        partition = _partition(_num_elements(dx))
        bank = _partial_bank(do.dtype, _MAX_MULTI)
    for first in range(0, len(ys), _MAX_MULTI):
        group = list(ys[first : first + _MAX_MULTI])
        _launch_multi(outs, do, x, dx, group, first, mask, reduction_mode, bank, partition)


def _fused_operands(name, written, read, same_storage):
    """Descriptors of the fields of a fused operation, checked against each other.

    ``written`` and ``read`` are sequences of ``(role, field)``. Every field
    has the domain, element shape and dtype of the first. Written fields share
    no storage with each other. A read field may be a written one (the same
    storage) only for the pairs ``(written role, read role)`` in
    ``same_storage``: those where the fused element body reads the element
    before writing it and the unfused sequence also reads the old value. In
    any other pair the body would read the element after writing it through a
    different argument, and on the field-view route the compiler takes
    different ndarray arguments to be different storage, so it may reuse the
    value loaded before the write.
    """
    descs = {role: describe(field) for role, field in list(written) + list(read)}
    first_role = written[0][0]
    d0 = descs[first_role]
    for role, desc in descs.items():
        if not d0.same_domain(desc) or d0.element_shape != desc.element_shape:
            raise FieldLayoutError(f"{name} needs {first_role} and {role} of one domain and element shape")
        if d0.dtype != desc.dtype:
            raise FieldLayoutError(f"{name} needs {first_role} and {role} of one dtype, got {d0.dtype} and {desc.dtype}")
    for i, (a, _) in enumerate(written):
        for b, _ in written[i + 1 :]:
            if descs[a].aliases(descs[b]):
                raise FieldLayoutError(f"{name} writes {a} and {b}, which share storage")
    for a, _ in written:
        for b, _ in read:
            if not descs[a].aliases(descs[b]):
                continue
            if descs[a].leaf_snode_ids != descs[b].leaf_snode_ids:
                raise FieldLayoutError(f"{name} operands {a} and {b} partly share storage")
            if (a, b) not in same_storage:
                raise FieldLayoutError(f"{name} reads {b} after writing {a}, and they share storage")
    return descs


def _fused_out(name, out, descs, coefficients=()):
    """Descriptor of the 0-D result ``out``, stored in none of ``descs`` and none of ``coefficients``.

    ``coefficients`` is a sequence of ``(role, value)``; values that are
    not fields are numbers and are skipped.
    """
    do = _device_scalar(out, "out")
    dtype = next(iter(descs.values())).dtype
    if do.dtype == _primitive_types.f32 and dtype == _primitive_types.f64:
        raise FieldLayoutError(f"{name} out must not be narrower than the operands (f32 out for f64 operands)")
    for role, desc in descs.items():
        if do.aliases(desc):
            raise FieldLayoutError(f"{name} out is stored in {role}")
    for role, value in coefficients:
        if isinstance(value, _Field) and do.aliases(describe(value)):
            raise FieldLayoutError(f"{name} out is stored in {role}")
    return do


def _launch_fused(op, name, out, do, operands, dx, a, mask, valid, reduction_mode, template_only=False):
    """Run fused ``op``; ``template_only`` sends a call with shared storage that views would not keep ordered to the template route (see :func:`_views`)."""
    u, v, w, t = operands
    a_field, a_value = a
    given = (a_field is not None, mask is not None, valid is not None)
    es = dx.element_shape
    bank, partition = None, None
    if reduction_mode != "atomic":
        _native.check_native_arch(f'ti.nw.linalg.{name}(reduction_mode="{reduction_mode}")')
        partition = _partition(_num_elements(dx))
        bank = _partial_bank(do.dtype)
    views = None
    if not template_only:
        views = _optional_views(
            (out, ()), (u, es), (v, es), (w, es), (t, es), (a_field, ()), (mask, ()), (valid, ()), (bank, ())
        )
    if views is None:
        if bank is None:
            _fused_kernel(out, u, v, w, t, a_field, a_value, mask, valid, op)
        else:
            _fused_compensated_kernel(
                out, u, v, w, t, a_field, a_value, mask, valid, bank, *partition, reduction_mode, op
            )
        return
    view_out, view_u, view_v, view_w, view_t, view_a, view_mask, view_valid, view_bank = views
    args = (view_out, view_u, view_v, view_w, view_t, view_a, a_value, view_mask, view_valid)
    if bank is None:
        kernel = _fused_view_kernel
        args += (op, given, dx.dtype, do.dtype)
    else:
        kernel = _fused_compensated_view_kernel
        args += (view_bank, *partition, reduction_mode, op, given, dx.dtype, do.dtype)
    kernel(*args)
    _keep_launch(name, reduction_mode, (out, u, v, w, t, a_field, mask, valid), kernel, args, bank)


def update_x_r_and_norm_sq_into(r2_out, x, r, alpha, p, Ap, *, reduction_mode="atomic", mask=None, valid=None):
    """``x <- x + alpha p``, ``r <- r - alpha Ap`` and ``r2_out[None] <- r . r`` in one pass.

    The update of a conjugate-gradient step and the squared norm of the new
    residual, reading and writing each element of x, r, p and Ap once.
    ``alpha`` is a 0-D float field (read on the device) or a Python number;
    ``alpha`` and ``-alpha`` are formed in f64 and rounded to the field dtype
    once. All four fields have one domain, element shape and dtype; x and r
    share no storage; p may be x or r and Ap may be r (the same storage),
    with the same effect as in the unfused sequence, since each is read
    before the element it shares is written. Ap stored in x raises
    :class:`FieldLayoutError`: the unfused sequence reads the new x there,
    which the single pass does not guarantee. ``r2_out`` is a 0-D
    float field as the ``out`` of :func:`dot_into`, stored in none of the
    fields and not in ``alpha``; ``alpha`` must not be stored in x or r.

    x and r are bit-identical to ``axpy(alpha, p, x)`` followed by
    ``axpy(alpha, Ap, r, scale=-1)``: each element runs the same expressions
    in that order. ``r2_out`` equals ``norm_sq_into(r2_out, r)`` on the new r
    up to the order of the additions, which neither fixes (bit-identical
    where the sum does not depend on it); ``reduction_mode``, its backends
    and the treatment of infinite terms are those of :func:`dot_into`.

    With ``valid`` (a 0-D integer field) holding 0, nothing is written: x and
    r are unchanged and so is ``r2_out``. With ``mask``, only active elements
    are updated and summed.
    """
    name = "update_x_r_and_norm_sq_into"
    reduction_mode = _check_reduction_mode(name, reduction_mode)
    alpha = _plain_number(alpha)
    alpha_field =alpha if isinstance(alpha, _Field) else None
    launch = _kept_launch(name, reduction_mode, (r2_out, x, r, p, Ap, alpha_field, mask, valid))
    if launch is not None:
        args = launch.args
        # The number of the coefficient is argument 6 of both kernels.
        launch.run((*args[:6], _coefficient_number(alpha, 1.0), *args[7:]))
        return
    descs = _fused_operands(
        name, [("x", x), ("r", r)], [("p", p), ("Ap", Ap)], {("x", "p"), ("r", "p"), ("r", "Ap")}
    )
    do = _fused_out(name, r2_out, descs, [("alpha", alpha)])
    _validity_flag(valid)
    _mask_check(mask, descs["x"])
    a = _coefficient_arg(name, "alpha", alpha, 1.0, "x", descs["x"])
    _coefficient_arg(name, "alpha", alpha, 1.0, "r", descs["r"])
    p_in_r = descs["p"].aliases(descs["r"])
    _launch_fused("xr", name, r2_out, do, (x, r, p, Ap), descs["x"], a, mask, valid, reduction_mode, p_in_r)


def mul_and_dot_into(out, z, diag, r, *, reduction_mode="atomic", mask=None, valid=None):
    """``z <- diag * r`` (element-wise, every component) and ``out[None] <- r . z`` in one pass.

    A diagonal preconditioner applied to the residual and the product used
    by a preconditioned solver, reading r and diag and writing z once per
    element. The three fields have one domain, element shape and dtype; z
    may be diag (the same storage), which acts as the unfused sequence
    since diag is read before z is written and not read again. z stored in
    r raises :class:`FieldLayoutError`: the unfused sequence would sum
    ``r . z`` with the new r, which the single pass does not guarantee.
    Neither may share only part of z.
    ``out`` is a 0-D float field as in :func:`dot_into`, stored in none of
    the fields.

    z is bit-identical to the element-wise product ``diag * r`` in the field
    dtype. ``out`` equals ``dot_into(out, r, z)`` on that z up to the order
    of the additions (bit-identical where the sum does not depend on it);
    ``reduction_mode``, its backends and the treatment of infinite terms are
    those of :func:`dot_into`. With ``valid`` holding 0 nothing is written,
    ``out`` included; with ``mask`` only active elements are written and
    summed.
    """
    name = "mul_and_dot_into"
    reduction_mode = _check_reduction_mode(name, reduction_mode)
    launch = _kept_launch(name, reduction_mode, (out, z,r, diag, None, None, mask, valid))
    if launch is not None:
        launch.run(launch.args)
        return
    descs = _fused_operands(name, [("z", z)], [("diag", diag), ("r", r)], {("z", "diag")})
    do = _fused_out(name, out, descs)
    _validity_flag(valid)
    _mask_check(mask, descs["z"])
    _launch_fused("zd", name, out, do, (z, r, diag, None), descs["z"], (None, 0.0), mask, valid, reduction_mode)


# The sparse matrices and the field drivers of the local solvers use the
# helpers above, so they are imported last.
# pylint: disable=wrong-import-position
from taichi.nw._anderson_ls import sym_eigvals_field, sym_lstsq_field  # noqa: E402
from taichi.nw._linalg_updates import add_abs, clamp_upper, elementwise_max, lincomb  # noqa: E402
from taichi.nw._linalg_natural_map import box_natural_map_into  # noqa: E402
from taichi.nw._status_stats import status_stats_into  # noqa: E402
from taichi.nw._spmv import BSR3Matrix, CSRMatrix, matvec  # noqa: E402
from taichi.nw._triangular import _triangular_solve_field as triangular_solve_field  # noqa: E402

_LANE_TYPES = _FLOAT_TYPES + (_primitive_types.i32, _primitive_types.i64)


def lane_identity(op, dtype):
    """Return the empty or fully masked lane value in the accumulation dtype."""
    dtype = _ti_type(dtype)
    if dtype not in _LANE_TYPES or op not in ("sum", "min", "max", "or"):
        raise FieldLayoutError("Expected sum/min/max/or and f32/f64/i32/i64")
    if op == "or" and dtype in _FLOAT_TYPES:
        raise FieldLayoutError("or requires i32 or i64")
    if op in ("sum", "or"):
        return 0
    if dtype in _FLOAT_TYPES:
        return _np.inf if op == "min" else -_np.inf
    info = _np.iinfo(_numpy_type(dtype))
    return int(info.max if op == "min" else info.min)


_LANE_CHUNK = 128
_LANE_CUDA_TARGET = 32
_LANE_CUDA_LIMIT = 1 << 18
_LANE_BANKS = _weakref.WeakKeyDictionary()


@_lru_cache(256)
def _lane_plan(n, cuda):
    """Workers per lane and (parent count, child count, storage stride) per pass."""
    width = max(1, -(-n // _LANE_CHUNK))
    if cuda and width > 1:
        target = -(-n // _LANE_CUDA_TARGET)
        width = min(_LANE_CUDA_LIMIT, 1 << (target - 1).bit_length())
    levels = []
    children = width
    stride = 1
    while children > 1:
        parents = -(-children // _LANE_CHUNK)
        levels.append((parents, children, stride))
        children = parents
        if not cuda:
            stride *= _LANE_CHUNK
    return width, tuple(levels)


def _lane_limits(capacity, n, tasks):
    # Leave headroom for the final i32 grid-stride increment.
    limit = (1 << 31) - (1 << 24)
    if capacity * n > limit or tasks > limit:
        raise OverflowError("Lane storage and worker counts cannot exceed 2**31 - 2**24")


def _lane_storage(capacity, n, dtype, width):
    banks = _LANE_BANKS.setdefault(_impl.get_runtime(), {})
    key = (capacity, str(dtype))
    bank = banks.get(key)
    if bank is not None and bank[0] != n:
        del banks[key]
        bank = None
    if width == 1:
        return None
    shape = (capacity + 1, width)
    if bank is None:
        bank = banks[key] = (n, _impl.ndarray(dtype, shape=shape))
    return bank[1]


def _byte_span(a):
    """Half-open byte interval of validated contiguous scalar storage."""
    if isinstance(a, _FieldView):
        return a.ptr, a.ptr + a.nbytes
    if isinstance(a, _ScalarNdarray):
        start = _impl.get_runtime().prog.get_ndarray_data_ptr_as_int(a.arr)
        return start, start + _prod(a.shape) * _ti_core.data_type_size(a.dtype)
    if isinstance(a, _np.ndarray):
        return a.ctypes.data, a.ctypes.data + a.nbytes
    start = a.data_ptr()
    return start, start + a.numel() * a.element_size()


@_func
def _lane_order_bits(bits, dtype: _template()):
    # Reversing the magnitude bits of negatives gives signed integer order
    # from -inf through -0 and +0 to +inf. The mapping is its own inverse.
    sign = _cast(1, _bits_type(dtype)) << _impl.static(8 * _ti_core.data_type_size(dtype) - 1)
    return (bits ^ ~sign) if bits < 0 else bits


@_func
def _lane_combine(total, v, op: _template(), dtype: _template()):
    result = total
    if _impl.static(op == "sum"):
        result = total + v
    elif _impl.static(op == "or"):
        result = total | v
    elif _impl.static(dtype in _FLOAT_TYPES):
        # A quiet NaN sorts beyond the winning infinity. Every accumulator
        # starts at the identity and retains this encoding across passes.
        left = _lane_order_bits(_bit_cast(total, _bits_type(dtype)), dtype)
        right = _lane_order_bits(_bit_cast(v, _bits_type(dtype)), dtype)
        if _abs_bits(v, dtype) > _infinity_bits(dtype):
            shift = _impl.static(51 if dtype == _primitive_types.f64 else 22)
            quiet = _infinity_bits(dtype) | (_cast(1, _bits_type(dtype)) << shift)
            if _impl.static(op == "min"):
                right = ~quiet
            else:
                right = quiet
        if _impl.static(op == "min"):
            left = _min(left, right)
        else:
            left = _max(left, right)
        result = _bit_cast(_lane_order_bits(left, dtype), dtype)
    elif _impl.static(op == "min"):
        result = _min(total, v)
    else:
        result = _max(total, v)
    return result


@_lru_cache(None)
def _lane_kernel(dtype):
    @_ViewKernel
    def reduce_rows(
        out: _NdarrayType(), x: _NdarrayType(), y: _NdarrayType(),
        partial: _NdarrayType(), initial: dtype,
        op: _template(), transform: _template(), rank: _template(),
        mask: _NdarrayType(), field_mask: _template(), valid: _template(),
        levels: _template(), lanes: _primitive_types.i32,
        components: _template(), strided: _template(), y_norm: _template(), strides: _template(),
        cuda: _template(), width: _template(), tasks: _primitive_types.i32,
        pass0: _primitive_types.i32, pass1: _primitive_types.i32,
        pass2: _primitive_types.i32, pass3: _primitive_types.i32,
    ):
        # Bare i32 bounds let the CUDA launcher size each grid from the arguments.
        for task in range(tasks):
            k = task // width
            c = task % width
            if _impl.static(cuda and strided):
                # Component lanes are the contiguous axis for a scalar AoS basis.
                k = task % (lanes + y_norm)
                c = task // (lanes + y_norm)
            total = initial
            if _impl.static(_given(valid)):
                if valid[None] == 0:
                    continue
            n = x.shape[_impl.static(1 - strided)]
            start = c * _LANE_CHUNK
            count = _min(_LANE_CHUNK, n - start)
            if _impl.static(cuda):
                start = c
                count = n // width + _cast(c < n % width, _primitive_types.i32)
            for offset in range(count):
                i = start + offset * _impl.static(width if cuda else 1)
                if _impl.static(_given(field_mask)):
                    index = _Vector([i // strides[d] % field_mask.shape[d] for d in range(len(strides))])
                    if field_mask[index] == 0:
                        continue
                elif _impl.static(len(strides) > 0):
                    if mask[i // components] == 0:
                        continue
                v = initial
                if _impl.static(strided):
                    if k < lanes:
                        v = _cast(x[i, k], dtype)
                else:
                    if k < lanes:
                        v = _cast(x[k, i], dtype)
                if _impl.static(rank == 1):
                    factor = _cast(y[i], dtype)
                    if k == lanes:
                        v = factor
                    v = v * factor
                elif _impl.static(rank == 2):
                    v = v * _cast(y[k, i], dtype)
                elif _impl.static(transform == "square"):
                    v = v * v
                elif _impl.static(transform == "abs"):
                    if _impl.static(dtype in _FLOAT_TYPES):
                        v = _bit_cast(_abs_bits(v, dtype), dtype)
                    else:
                        v = _abs(v)
                total = _lane_combine(total, v, op, dtype)
            if _impl.static(width == 1):
                out[k] = total
            else:
                partial[k, c] = total

        # Parent p owns every child it reads, including the slot it overwrites.
        bounds = _impl.static((pass0, pass1, pass2, pass3))
        for level in _impl.static(range(len(levels))):
            for task in range(bounds[level]):
                if _impl.static(_given(valid)):
                    if valid[None] == 0:
                        continue
                k = task // levels[level][0]
                parent = task % levels[level][0]
                first = parent * _LANE_CHUNK
                count = _min(_LANE_CHUNK, levels[level][1] - first)
                if _impl.static(cuda):
                    first = parent
                    count = _impl.static(levels[level][1] // levels[level][0])
                total = initial
                for j in range(count):
                    pos = (first + j) * levels[level][2]
                    if _impl.static(cuda):
                        pos = first + j * levels[level][0]
                    total = _lane_combine(total, partial[k, pos], op, dtype)
                if _impl.static(level == len(levels) - 1):
                    out[k] = total
                else:
                    pos = first * levels[level][2]
                    partial[k, pos] = total

    return reduce_rows


def _lane_array(a):
    if isinstance(a, _Field):
        d = _describe(a, _LANE_TYPES, "Expected a scalar lane dtype")
        view = _view(a, ()) if d.kind == "scalar" else None
        if view is None:
            raise FieldLayoutError("Expected contiguous dense scalar storage")
        return _FieldView(view.ptr, view.nbytes, d.shape, d.dtype), d.dtype
    arch = _impl.current_cfg().arch
    if isinstance(a, _np.ndarray):
        if arch == _ti_core.Arch.cuda or not a.flags.c_contiguous:
            raise FieldLayoutError("NumPy lanes require contiguous CPU storage")
    elif isinstance(a, _ScalarNdarray):
        if a._owner() is not _impl.get_runtime().prog:
            raise FieldLayoutError("Lane array belongs to another program")
    elif hasattr(a, "is_contiguous"):
        import torch

        if not isinstance(a, torch.Tensor):
            raise FieldLayoutError("Expected a Torch tensor")
        device = "cuda:0" if arch == _ti_core.Arch.cuda else "cpu"
        if str(a.device) != device or not a.is_contiguous() or a.requires_grad:
            raise FieldLayoutError(f"Expected contiguous detached tensor on {device}")
    else:
        raise FieldLayoutError("Expected a scalar ndarray, field or tensor")
    return a, _ti_type(a.dtype)


def _lane_operand(a):
    if isinstance(a, _Field):
        desc = _describe(a, _LANE_TYPES, "Expected a numeric lane field")
        view = _view(a, desc.element_shape, scalar_rank=1)
        if view is None:
            raise FieldLayoutError("Expected contiguous dense scalar or AoS storage")
        return view, desc.dtype, desc.shape, desc.element_shape
    array, dtype = _lane_array(a)
    return array, dtype, tuple(array.shape), ()


def _lane_reshape(a, dtype, shape):
    """Reinterpret validated contiguous storage without changing its ownership."""
    if isinstance(a, _FieldView):
        return _FieldView(a.ptr, a.nbytes, shape, dtype)
    if tuple(a.shape) == shape:
        return a
    if isinstance(a, _ScalarNdarray):
        ptr = _impl.get_runtime().prog.get_ndarray_data_ptr_as_int(a.arr)
        return _FieldView(ptr, _prod(shape) * _ti_core.data_type_size(dtype), shape, dtype)
    return a.reshape(shape)


@_lru_cache(None)
def _rank_kernel(dtype, op):
    floating = dtype in _FLOAT_TYPES
    work = dtype
    if op == "sum":
        work = _primitive_types.f64 if floating else _primitive_types.i64

    @_ViewKernel
    def fold(out: _NdarrayType(), rows: _NdarrayType(), ranks: _primitive_types.i32, lanes: _primitive_types.i32):
        for k in range(lanes):
            acc = _cast(rows[k], work)
            for r in range(1, ranks):
                value = _cast(rows[r * lanes + k], work)
                if _impl.static(op == "sum"):
                    if _impl.static(floating):
                        # CPU preserves order through a flagless f64 add in a
                        # native call (noinline by default). CUDA also sets
                        # unsafe-fp-math and f32 FTZ on the body. Current CUDA
                        # lowering preserves this single runtime f64 add.
                        acc, unused = _compensated.neumaier_step(acc, _cast(0, work), value)
                    else:
                        acc = _cast(_cast(acc, _primitive_types.u64) + _cast(value, _primitive_types.u64), work)
                elif _impl.static(op == "or"):
                    acc = acc | value
                elif _impl.static(floating):
                    left = _lane_order_bits(_bit_cast(acc, _bits_type(work)), work)
                    right = _lane_order_bits(_bit_cast(value, _bits_type(work)), work)
                    if _abs_bits(value, work) > _infinity_bits(work):
                        acc = value
                    elif _abs_bits(acc, work) <= _infinity_bits(work):
                        # The ordered keys distinguish the two zeros, which tie here.
                        if (_abs_bits(acc, work) | _abs_bits(value, work)) != 0:
                            if _impl.static(op == "min"):
                                if right < left:
                                    acc = value
                            else:
                                if right > left:
                                    acc = value
                elif _impl.static(op == "min"):
                    acc = _min(acc, value)
                else:
                    acc = _max(acc, value)
            result = _cast(acc, dtype)
            if _impl.static(floating):
                if _abs_bits(result, dtype) > _infinity_bits(dtype):
                    shift = _impl.static(51 if dtype == _primitive_types.f64 else 22)
                    result = _bit_cast(_infinity_bits(dtype) | (_cast(1, _bits_type(dtype)) << shift), dtype)
            out[k] = result

    return fold


def _rank_array(a, cuda):
    from taichi.nw import DeviceBuffer, _c_strides, _cuda_device_info

    if not isinstance(a, DeviceBuffer):
        return _lane_array(a)
    if a.dtype not in _LANE_TYPES or a.element_shape or not a.contiguous or not a.ptr:
        raise FieldLayoutError("Expected contiguous scalar DeviceBuffer")
    size = _ti_core.data_type_size(a.dtype)
    if (a.arch != ("cuda" if cuda else "cpu") or a.context != (_cuda_device_info()["context"] if cuda else None)
            or a.strides != _c_strides(a.shape, size) or a.nbytes != _prod(a.shape) * size or a.ptr % size):
        raise FieldLayoutError("Incompatible DeviceBuffer layout or context")
    return _FieldView(a.ptr, a.nbytes, a.shape, a.dtype), a.dtype


def fold_ranks_into(out, rows, *, ranks, lanes, op="sum"):
    """Fold contiguous scalar rows in ascending rank order into out[:lanes].

    Use disjoint lane arrays or live scalar DeviceBuffers. Float sums round
    once from f64. Extrema retain the earliest tie and all float results
    canonicalize NaNs. Integer sums wrap. Integers also support bitwise OR.
    CUDA Torch work must use the legacy default stream.

    Sums match the host rank fold bit for bit except for subnormal flushing. CUDA flushes
    f32 subnormal inputs and results to zero. For f32 and f64, arm64 CPUs on Linux flush
    subnormal inputs, partial sums and results to zero, x64 CPUs flush subnormal results, and
    macOS keeps them. A flushed
    input keeps its sign; a flushed sum has the sign of the sum of the flushed terms, which can
    differ from the sign of the unflushed result.
    """
    arch = _impl.current_cfg().arch
    if arch not in (_ti_core.Arch.x64, _ti_core.Arch.arm64, _ti_core.Arch.cuda):
        raise FieldLayoutError("Rank folds require CPU or CUDA")
    cuda = arch == _ti_core.Arch.cuda
    if cuda:
        from taichi.nw import require_default_cuda_stream

        require_default_cuda_stream()
    if any(isinstance(n, bool) or not isinstance(n, (int, _np.integer)) for n in (ranks, lanes)):
        raise FieldLayoutError("Expected integer ranks and lanes")
    ranks, lanes = int(ranks), int(lanes)
    count = ranks * lanes
    if ranks < 1 or not 1 <= lanes <= 128 or count >= 2**31:
        raise FieldLayoutError("Expected positive ranks, 1..128 lanes and signed i32 extent")
    if isinstance(out, _np.ndarray) and not out.flags.writeable:
        raise FieldLayoutError("Expected writable output")
    out, dtype = _rank_array(out, cuda)
    rows, source = _rank_array(rows, cuda)
    if dtype != source or dtype not in _LANE_TYPES:
        raise FieldLayoutError("Expected matching f32, f64, i32 or i64")
    if op not in ("sum", "min", "max") and (dtype in _FLOAT_TYPES or op != "or"):
        raise FieldLayoutError("Unsupported rank fold operation")
    if tuple(rows.shape) not in ((count,), (ranks, lanes)) or len(out.shape) != 1 or out.shape[0] < lanes:
        raise FieldLayoutError("Expected R x K rows and 1-D output of length >= K")
    start, end = _byte_span(out)
    base, stop = _byte_span(rows)
    if max(start, base) < min(end, stop):
        raise FieldLayoutError("Rank output overlaps rows")
    args = (_FieldView(start, end - start, (lanes,), dtype),
            _FieldView(base, stop - base, (count,), dtype), ranks, lanes)
    _launch_array_kernel(_rank_kernel(dtype, op), args, _gc.collect)


def reduce_lanes_into(out, x, y=None, *, lanes=None, y_norm=False, op="sum", transform=None, mask=None, valid=None):
    """Reduce the leading lanes of (capacity, *grid) x into disjoint out.

    Dense scalar, vector and matrix fields use all components in storage order.
    A scalar grid y paired with a vector field on that grid selects component
    lanes. Both layouts borrow storage. lanes defaults to capacity and is a
    runtime count from 1 to min(capacity, 128). y_norm adds y.y at out[lanes].
    N counts scalar components per lane. Up to 128 use a direct fold.
    Otherwise CUDA uses T workers per lane, the next power of two at
    least ceil(N/32), capped at 262144. Worker t visits t, t+T, ... .
    Each subsequent pass uses P=ceil(T/128) parents, combining children
    p, p+P, ... in order, then T becomes P. CPU groups are consecutive
    runs of at most 128 at every level, starting with T = ceil(N/128).
    Identical inputs give identical bits on the same machine with the same
    compiled instance (build, backend, operand layout, options and N).
    Fast math may reassociate or vectorize a worker fold.
    Capacity times N and worker count above 2**31 - 2**24 raise OverflowError.
    Changing N replaces scratch and may compile a new instance per worker
    bucket. Each program caches one bank per capacity and output dtype,
    shared across lanes and y_norm. At most (capacity + 1) * T slots hold
    one output scalar each. Serialize
    submissions sharing scratch and keep inputs alive through completion.

    Pass shared grid or matching basis y for dots, or transform="square" for squared norms
    and "abs" for extrema. A zero valid flag leaves out unchanged. A shared
    integer grid mask selects entries across all components. Float extrema
    propagate any selected NaN and use +inf for empty min and -inf for
    empty max. Integer extrema use the opposite type limit. Avoid integer
    overflow in arithmetic and absolute values.

    out accepts a scalar Taichi ndarray, a contiguous dense scalar field,
    a writable C-contiguous NumPy array on CPU or a contiguous detached
    Torch tensor on CPU or CUDA device 0 matching the backend. All are 1-D.
    On CUDA, torch.as_tensor(ti.nw.device_buffer(x)) can wrap disjoint
    storage. A DeviceBuffer itself or a CUDA array interface alone is refused.
    """
    if _impl.current_cfg().arch not in (_ti_core.Arch.x64, _ti_core.Arch.arm64, _ti_core.Arch.cuda):
        raise FieldLayoutError("Lane reductions require CPU or CUDA")
    if out is x or out is y or out is mask or isinstance(out, _np.ndarray) and not out.flags.writeable:
        raise FieldLayoutError("Expected writable disjoint output")
    basis, dx, shape, element = _lane_operand(x)
    rank = 0
    strided = False
    if y is not None:
        rhs, dy, ys, ye = _lane_operand(y)
        strided = len(element) == 1 and not ye and ys == shape
        if dx != dy or (not strided and (ye != element or ys not in (shape, shape[1:]))):
            raise FieldLayoutError("Dot operands require matching grid, element shape and dtype")
        rank = 1 if strided or ys == shape[1:] else 2
    if not isinstance(y_norm, bool) or (y_norm and rank != 1):
        raise FieldLayoutError("y_norm requires a shared dot operand")
    if not shape or (not strided and len(shape) < 2):
        raise FieldLayoutError("Expected a basis with a nonempty grid shape")
    capacity, grid, components = (element[0], shape, 1) if strided else (shape[0], shape[1:], _prod(element))
    n = _prod(grid) * components
    if lanes is None:
        lanes = capacity
    if isinstance(lanes, bool) or not isinstance(lanes, (int, _np.integer)) or not 1 <= lanes <= min(128, capacity):
        raise FieldLayoutError("Expected 1 to min(capacity, 128) active lanes")
    lanes = int(lanes)
    active = lanes + int(y_norm)
    cuda = not _host_cpu()
    width, levels = _lane_plan(n, cuda)
    _lane_limits(capacity, n, active * width)
    basis = _lane_reshape(basis, dx, (n, capacity) if strided else (capacity, n))
    rhs = None if not rank else _lane_reshape(rhs, dx, (n,) if rank == 1 else (capacity, n))
    out, dtype = _lane_array(out)
    initial = lane_identity(op, dtype)
    if dx != dtype and (dx, dtype) != (_primitive_types.f32, _primitive_types.f64):
        raise FieldLayoutError("Only f32 to f64 widening is supported")
    if len(out.shape) != 1 or out.shape[0] < lanes + y_norm:
        raise FieldLayoutError("Expected a 1-D output with space for every requested result")
    allowed = {"sum": (None, "square"), "min": (None, "abs"), "max": (None, "abs"), "or": (None,)}
    if transform not in allowed[op] or (y is not None and (op != "sum" or transform is not None)):
        raise FieldLayoutError("Incompatible transform or dot operand")
    field_mask = None
    array_mask = None
    strides = ()
    if mask is not None:
        if isinstance(mask, _Field):
            dm = _describe(mask, _MASK_TYPES + (_primitive_types.i64,), "Expected integer mask")
            if dm.kind != "scalar" or dm.shape != grid or any(dm.offset):
                raise FieldLayoutError("Expected zero-based scalar mask on the operand grid")
            view = _view(mask, (), scalar_rank=1)
            if view is None:
                field_mask = mask
                strides = tuple(components * _prod(grid[d + 1:]) for d in range(len(grid)))
            else:
                array_mask = view
                strides = (components,)
        else:
            array, dm = _lane_array(mask)
            if tuple(array.shape) != grid or dm not in _MASK_TYPES + (_primitive_types.i64,):
                raise FieldLayoutError("Expected integer array mask on the operand grid")
            array_mask = _lane_reshape(array, dm, (_prod(grid),))
            strides = (components,)
    _validity_flag(valid)
    left, right = _byte_span(out)
    flag = _view(valid, (), scalar_rank=0) if valid is not None else None
    for operand in (basis, rhs, array_mask, flag):
        if operand is not None:
            begin, end = _byte_span(operand)
            if max(begin, left) < min(end, right):
                raise FieldLayoutError("Lane output overlaps input storage")
    partial = _lane_storage(capacity, n, dtype, width)
    # Four fan-in-128 passes cover every signed 32-bit CPU extent.
    bounds = [active * parents for parents, _, _ in levels]
    bounds.extend([None] * (4 - len(bounds)))
    args = (
        out, basis, rhs, partial, initial,
        op, transform, rank, array_mask, field_mask, valid, tuple(levels),
        lanes, components, strided, int(y_norm), strides, cuda, width, active * width, *bounds,
    )
    _launch_array_kernel(_lane_kernel(dtype), args, _gc.collect)


__all__ = [
    "BSR3Matrix",
    "CSRMatrix",
    "FieldDescriptor",
    "FieldLayoutError",
    "add_abs",
    "axpby",
    "axpy",
    "box_natural_map_into",
    "check_finite_into",
    "clamp_upper",
    "copy",
    "describe",
    "dot_into",
    "elementwise_max",
    "fill",
    "fold_ranks_into",
    "lane_identity",
    "lincomb",
    "matvec",
    "max_abs_into",
    "mul_and_dot_into",
    "multi_dot_into",
    "norm_into",
    "norm_sq_into",
    "reduce_lanes_into",
    "scale",
    "status_stats_into",
    "sym_eigvals_field",
    "sym_lstsq_field",
    "triangular_solve_field",
    "update_x_r_and_norm_sq_into",
]
