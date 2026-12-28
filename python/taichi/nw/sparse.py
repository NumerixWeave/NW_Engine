# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Numeric fills and direct solves on fixed sparse patterns.

For DirectSolver on CUDA install NVIDIA cuDSS 1.0.x, cuBLAS 13 and NVRTC 13
with ``pip install 'nvidia-cudss-cu13>=1.0,<1.1'``
or supply compatible libraries through the system loader. TI_CUDSS_LIBRARY
selects a specific libcudss.so.1 and takes precedence over wheel discovery.
host_threads=k requests k host threads for the analysis through NVIDIA's threading layer
libcudss_mtlayer_gomp.so.1 (with libgomp.so.1), taken from
TI_CUDSS_THREADING_LIBRARY, else CUDSS_THREADING_LIB, else beside
libcudss.so.1 or from the system loader.
Distributed solves require mpiexec, Open MPI and a compatible cuDSS
communication layer. Pass dedicated communicator addresses and a host
reduce_max callback, then close collectively before freeing communicators.
"""

import gc as _gc
import math as _math
import operator as _operator

from taichi._lib import core as _core
from taichi.lang import impl as _impl
from taichi.lang._ndarray import ScalarNdarray as _Scalar
from taichi.lang.exception import TaichiSyntaxError as _SyntaxError
from taichi.lang.kernel_impl import func as _func
from taichi.lang.ops import atomic_add as _atomic_add
from taichi.lang.ops import atomic_max as _atomic_max
from taichi.lang.ops import cast as _cast
from taichi.lang.ops import max as _max
from taichi.nw import linalg as _la
from taichi.nw._direct import DirectSolver
from taichi.nw._status import STATUS_INACCURATE, STATUS_INVALID_SPARSE_PLAN, STATUS_NONFINITE, STATUS_OK, STATUS_SINGULAR
from taichi.types import primitive_types as _t
from taichi.types.annotations import template as _template
from taichi.types.ndarray_type import NdarrayType as _Array

_Error = _la.FieldLayoutError
_offsets = (_t.i32, _t.i64)


def _index_limit(a_shape, b_shape, *buffers, csr=True):
    """Check local numbering, pointer lengths and physical shapes before allocation."""
    # The last loop index plus one grid stride must stay below 2**31.
    limit = (1 << 31) - (1 << 24)
    if max(*a_shape, *b_shape, int(a_shape[0]) + csr, int(b_shape[0]) + csr) > limit:
        raise OverflowError("Sparse dimensions and storage cannot exceed 2**31 - 2**24 entries")
    for shape in buffers:
        if any(n > limit for n in shape) or _math.prod(map(int, shape)) > limit:
            raise OverflowError("Sparse dimensions and storage cannot exceed 2**31 - 2**24 entries")


def _shape(pair):
    try:
        m, n = map(_operator.index, pair)
        if min(m, n) >= 0:
            return m, n
    except (TypeError, ValueError):
        pass
    raise _Error("Expected two nonnegative local dimensions")


@_func
def _finite(x, dtype: _template()):
    return _la._abs_bits(x, dtype) < _la._infinity_bits(dtype)


@_func
def _interval(ptr: _template(), i, count):
    lo = _cast(ptr[i], _t.i64)
    hi = _cast(ptr[i + 1], _t.i64)
    valid = (0 <= lo) & (lo <= hi) & (hi <= count)
    valid = valid & ((i != 0) | (lo == 0)) & ((i + 2 != ptr.shape[0]) | (hi == count))
    return lo, hi, valid


@_func
def _midpoint(lo, hi):
    return lo + (hi - lo) // 2


@_func
def _find(cols: _template(), start, end, col):
    lo, hi = start, end
    while lo < hi:
        mid = _midpoint(lo, hi)
        if cols[mid] < col:
            lo = mid + 1
        else:
            hi = mid
    slot = _cast(-1, _t.i64)
    if lo < end:
        if cols[lo] == col:
            slot = lo
    return slot


@_func
def _lookup(cols: _template(), start, end, cursor, col):
    slot = _cast(-1, _t.i64)
    if cursor < end:
        candidate = cols[cursor]
        if candidate == col:
            slot = cursor
        elif candidate < col:
            slot = _find(cols, cursor + 1, end, col)
    return slot


@_func
def _add_row(
    out: _template(), cc: _template(), start, end, bc: _template(), b: _template(),
    first, last, n, x, dtype: _template(),
):
    error = STATUS_OK
    if not _finite(x, dtype):
        error = STATUS_NONFINITE
    cursor = start
    previous = -1
    q = first
    while q < last:
        j = bc[q]
        if j <= previous:
            cursor = start
        previous = j
        slot = _cast(-1, _t.i64)
        if 0 <= j < n:
            slot = _lookup(cc, start, end, cursor, j)
        if slot < 0:
            error = STATUS_INVALID_SPARSE_PLAN
        else:
            cursor = slot + 1
            y = b[q]
            term = x * y
            total = out[slot] + term
            out[slot] = total
            if not (_finite(y, dtype) & _finite(term, dtype) & _finite(total, dtype)):
                error = _max(error, STATUS_NONFINITE)
        q += 1
    return error


@_func
def _begin(status: _template(), chain: _template()):
    active = 1
    if _impl.static(chain):
        if status[None] != STATUS_OK:
            active = 0
    else:
        status[None] = STATUS_OK
    return active


@_la._ViewKernel
def _fill(
    out: _Array(), ap: _Array(), ac: _Array(), a: _Array(), bp: _Array(), bc: _Array(), b: _Array(),
    cp: _Array(), cc: _Array(), status: _Array(), slots: _Array(), mask: _Array(),
    na: _t.i32, nb: _t.i32, nc: _t.i32, n: _t.i32, given: _template(), dtype: _template(),
):
    active = _begin(status, _impl.static(given[5]))
    # Every output interval must be disjoint, including masked rows.
    rows = ap.shape[0] - 1
    for r in range(active * cp.shape[0]):
        offset = cp[r]
        invalid = ((r == 0) & (offset != 0)) | ((r == cp.shape[0] - 1) & (offset != nc))
        if r > 0:
            if offset < cp[r - 1]:
                invalid = True
        if invalid:
            _atomic_max(status[None], STATUS_INVALID_SPARSE_PLAN)

    if status[None] != STATUS_OK:
        rows = 0
    for i in range(rows):
        error = STATUS_OK
        selected = 1
        if _impl.static(given[4]):
            selected = mask[i]
            if selected != 0 and selected != 1:
                error = STATUS_INVALID_SPARSE_PLAN
        if selected == 1:
            start = _cast(cp[i], _t.i64)
            end = _cast(cp[i + 1], _t.i64)
            p, stop, ok = _interval(ap, i, na)
            if not ok:
                error = STATUS_INVALID_SPARSE_PLAN
            else:
                if _impl.static(given[2]):
                    r = start
                    previous = -1
                    while r < end:
                        col = cc[r]
                        if col < 0 or col >= n or col <= previous:
                            error = STATUS_INVALID_SPARSE_PLAN
                        previous = col
                        out[r] = _cast(0, dtype)
                        r += 1
                if _impl.static(given[0]):
                    if error != STATUS_OK:
                        p = stop
                    while p < stop:
                        k = ac[p]
                        s = p
                        if _impl.static(given[3]):
                            s = _cast(slots[p], _t.i64)
                        if k < 0 or k >= bp.shape[0] - 1 or s < 0 or s >= a.shape[0]:
                            error = STATUS_INVALID_SPARSE_PLAN
                        else:
                            q, last, good = _interval(bp, k, nb)
                            if not good:
                                error = STATUS_INVALID_SPARSE_PLAN
                            else:
                                if _impl.static(given[1]):
                                    if q < last:
                                        x = a[s]
                                        code = _add_row(out, cc, start, end, bc, b, q, last, n, x, dtype)
                                        error = _max(error, code)
                                else:
                                    if q < last:
                                        error = STATUS_INVALID_SPARSE_PLAN
                        p += 1
        if error != STATUS_OK:
            _atomic_max(status[None], error)


def _runtime(chain):
    if not isinstance(chain, bool):
        raise _Error("chain must be a bool")
    runtime = _impl.get_runtime()
    if runtime.prog is None:
        raise _Error("Expected a live program")
    if not runtime.grad_replaced and (runtime.target_tape is not None or runtime.fwd_mode_manager is not None):
        raise _SyntaxError("Sparse fill does not support differentiation")
    if _impl.current_cfg().arch not in (_core.Arch.x64, _core.Arch.arm64, _core.Arch.cuda):
        raise _SyntaxError("Sparse fill requires CPU or CUDA")
    return runtime


def _field_operand(name, field, scatter, pack):
    try:
        desc = _la._describe(field, _la._VIEW_TYPES, "unsupported sparse field dtype")
    except (_Error, RuntimeError) as exc:
        raise _Error(f"{name}: {exc}") from exc
    status = name == "status"
    if status and (desc.kind != "scalar" or desc.shape):
        raise _Error("status must be a 0-D scalar field")
    shape = desc.shape + desc.element_shape
    if scatter and name == "out":
        block = (desc.kind == "matrix" and len(desc.shape) == 1) or (
            desc.kind == "scalar" and len(desc.shape) == 3
        )
        if not block and (pack or desc.kind != "scalar" or len(desc.shape) != 1):
            raise _Error("out requires square blocks or a flat scalar field for assembly")
    view = _la._view(field, desc.element_shape, scalar_rank=0 if status else 1)
    if desc.layout == "soa" or view is None:
        raise _Error(f"{name} requires a contiguous dense scalar or AoS field in its own cell")
    return view, shape


def _operands(arrays, names, left, right, *, csr=False, scatter=False, pack=False):
    shapes = []
    resolved = None
    for i, operand in enumerate(arrays):
        if operand is None:
            continue
        if isinstance(operand, _Scalar):
            shapes.append(operand.shape)
        else:
            if resolved is None:
                resolved = list(arrays)
            resolved[i], shape = _field_operand(names[i], operand, scatter, pack)
            shapes.append(shape)
    _index_limit(left, right, *shapes, csr=csr)
    out_shape = shapes[0] if arrays[0] is not None else ()
    return (arrays if resolved is None else resolved), out_shape


def _descriptors(runtime, status, *values):
    spans = []

    def check(name, v, types, length=None, ranks=(1,)):
        if v is None and length == 0:
            return 0
        if isinstance(v, _Scalar):
            if v._owner() is not runtime.prog or v.arr is None:
                raise _Error(f"{name} must be a live scalar ndarray in the current program")
            dtype = v.dtype
        elif isinstance(v, _la._FieldView):
            dtype = v.element_type
        else:
            raise _Error(f"{name} requires a scalar ndarray or dense field")
        if dtype not in types or len(v.shape) not in ((0,) if name == "status" else ranks):
            raise _Error(f"Invalid dtype or rank for {name}")
        size = _math.prod(v.shape)
        if size <= 0 or (length is not None and length != size):
            raise _Error(f"Invalid length for {name}")
        begin, end = _la._byte_span(v)
        for left, right in spans:
            if left < end and begin < right:
                raise _Error(f"{name} overlaps a writable array")
        if name in ("status", "out"):
            spans.append((begin, end))
        return size

    check("status", status, (_t.i32,))
    dtype = _t.f32
    for name, v in values:
        if v is not None:
            dtype = v.dtype if isinstance(v, _Scalar) else v.element_type
            if dtype not in (_t.f32, _t.f64):
                raise _Error(f"{name} requires f32 or f64 values")
            break
    return check, dtype


def _launch(body, args):
    _la._launch_array_kernel(body, args, _gc.collect)


def spgemm_values_into(
    out, a_ptr, a_col, a, b_ptr, b_col, b, c_ptr, c_col, status, *, a_shape, b_shape, a_slot=None, row_mask=None, chain=False
):
    """Overwrite selected CSR rows with A @ B in the common f32 or f64 precision.

    Mix scalar ndarrays with contiguous dense fields. Scalar and AoS field
    components are flat in C order. Status is a 0-D i32 scalar. Keep ndarrays
    and the SNode trees owning field storage alive through device completion.
    Every element of a supplied buffer is live. A one-entry field or array
    is one entry. Only None means empty.
    With chain=True a nonzero incoming status suppresses all device work.
    Empty A may retain a padded source buffer.
    Pointers and optional flat A source slots are i32 or i64. Columns and
    the optional binary mask are i32. A mask zero preserves the row.
    The consumer validates sorted unique CSR, slot bounds and symbolic coverage
    once, then checks revision, numbering, mask, fingerprints and exact pointer
    and column arrays before reuse. Equal lengths alone do not identify a pattern.

    Discard output on nonzero scalar i32 status (22 for invalid accesses or
    absent slots takes priority over 2 for nonfinite arithmetic). Local
    dimensions or arrays above 2**31 - 2**24 entries (including CSR pointers)
    raise OverflowError before launch, leaving outputs untouched.
    Invalid C pointers suppress all output writes. Selected C rows must have
    strictly increasing columns. Operand, product and sum checks inspect
    exponent bits. With fast math, overflow detection is best effort only.
    The compiler may assume finite results or reassociate operations, so
    even an overflowing product or sum need not trigger status 2. Use
    fast_math=False when overflow detection is required.
    """
    runtime = _runtime(chain)
    m, k = _shape(a_shape)
    inner, n = _shape(b_shape)
    arrays = (out, a_ptr, a_col, a, b_ptr, b_col, b, c_ptr, c_col, status, a_slot, row_mask)
    names = ("out", "a_ptr", "a_col", "a", "b_ptr", "b_col", "b", "c_ptr", "c_col", "status", "a_slot", "row_mask")
    arrays, _ = _operands(arrays, names, (m, k), (inner, n), csr=True)
    out, a_ptr, a_col, a, b_ptr, b_col, b, c_ptr, c_col, status, a_slot, row_mask = arrays
    if k != inner:
        raise _Error("Inner dimensions differ")

    check, dtype = _descriptors(runtime, status, ("out", out), ("a", a), ("b", b))
    nc = check("out", out, (dtype,), 0 if out is None else None)
    check("c_col", c_col, (_t.i32,), nc)
    check("a_ptr", a_ptr, _offsets, m + 1)
    check("b_ptr", b_ptr, _offsets, k + 1)
    check("c_ptr", c_ptr, _offsets, m + 1)
    na = check("a_col", a_col, (_t.i32,), 0 if a_col is None else None)
    nb = check("b_col", b_col, (_t.i32,), 0 if b_col is None else None)
    check("a", a, (dtype,), na if a_slot is None and (na or a is None) else None)
    check("b", b, (dtype,), nb)
    if a_slot is not None:
        check("a_slot", a_slot, _offsets, na)
    if row_mask is not None:
        check("row_mask", row_mask, (_t.i32,), m)
    if (na and not (m and k)) or (nb and not (k and n)) or (nc and not (m and n)):
        raise _Error("A matrix with a zero dimension must have empty storage")
    given = (bool(na), bool(nb and nc), bool(nc), a_slot is not None, row_mask is not None, chain)
    args = (*arrays, na, nb, nc, n, given, dtype)
    _launch(_fill, args)


@_func
def _selected(index, mask: _template(), labels: _template(), masked: _template()):
    selected = 1
    if _impl.static(masked):
        row = labels[index]
        selected = -1
        if 0 <= row < mask.shape[0]:
            selected = mask[row]
    return selected


@_la._ViewKernel
def _scatter(
    out: _Array(), values: _Array(), slots: _Array(), held: _Array(), status: _Array(),
    mask: _Array(), labels: _Array(), size: _t.i32, given: _template(), dtype: _template(),
    add: _template(), chain: _template(),
):
    active = _begin(status, chain)
    if _impl.static(given[3]):
        for row in range(active * mask.shape[0]):
            flag = mask[row]
            if flag != 0 and flag != 1:
                _atomic_max(status[None], STATUS_INVALID_SPARSE_PLAN)

    if _impl.static(given[0] and not add):
        for i in range(active * size):
            if _selected(i, mask, labels, _impl.static(given[3])) == 1:
                out[i] = _cast(0, dtype)

    if _impl.static(given[1]):
        for i in range(active * slots.shape[0]):
            pos = _cast(slots[i], _t.i64)
            if pos < -1 or pos >= size:
                _atomic_max(status[None], STATUS_INVALID_SPARSE_PLAN)
            elif pos >= 0:
                if _impl.static(given[0]):
                    if _selected(pos, mask, labels, _impl.static(given[3])) == 1:
                        value = values[i]
                        if _finite(value, dtype):
                            _atomic_add(out[pos], value)
                        else:
                            _atomic_max(status[None], STATUS_NONFINITE)

    # Separate top-level loops order identity writes after all additions.
    if _impl.static(given[2]):
        for i in range(active * held.shape[0]):
            pos = _cast(held[i], _t.i64)
            if pos < 0 or pos >= size:
                _atomic_max(status[None], STATUS_INVALID_SPARSE_PLAN)
            else:
                if _impl.static(given[0]):
                    if _selected(pos, mask, labels, _impl.static(given[3])) == 1:
                        out[pos] = _cast(1, dtype)

    if _impl.static(given[0]):
        for i in range(active * size):
            selected = _selected(i, mask, labels, _impl.static(given[3]))
            if selected == 1:
                if not _finite(out[i], dtype):
                    _atomic_max(status[None], STATUS_NONFINITE)
            elif selected != 0:
                _atomic_max(status[None], STATUS_INVALID_SPARSE_PLAN)


def _check_mask(check, mask, labels, rows, size):
    if mask is not None:
        check("row_mask", mask, (_t.i32,), rows)
        check("slot_row", labels, (_t.i32,), size)
    elif labels is not None:
        raise _Error("slot_row requires row_mask")


def _scatter_into(out, values, slots, held, status, shape, mask, labels, add, chain, pack):
    runtime = _runtime(chain)
    rows, cols = _shape(shape)
    arrays = (out, values, slots, held, status, mask, labels)
    names = (
        ("out", "values", "slot", "held_diag", "status", "row_mask", "slot_row") if pack
        else ("out", "tangent", "dst", "held_diag", "status", "row_mask", "slot_row")
    )
    resolved, out_shape = _operands(arrays, names, (rows, cols), (0, 0), scatter=True, pack=pack)
    out, values, slots, held, status, mask, labels = resolved
    if not isinstance(add, bool):
        raise _Error("add must be a bool")
    check, dtype = _descriptors(runtime, status, ("out", out), (names[1], values))
    ranks = (3,) if pack and isinstance(out, _Scalar) else (1, 3)
    size = check("out", out, (dtype,), 0 if out is None else None, ranks)
    output_view = out
    if size:
        if not rows or not cols:
            raise _Error("A zero dimension requires empty out")
        if len(out_shape) == 3:
            _, d, width = out_shape
            if d != width or rows % d or cols % d:
                raise _Error("out requires square blocks dividing both local dimensions")
        if isinstance(out, _Scalar) and len(out_shape) == 3:
            ptr = runtime.prog.get_ndarray_data_ptr_as_int(out.arr)
            output_view = _la._FieldView(ptr, size * _core.data_type_size(dtype), (size,), dtype)
    count = check(names[2], slots, _offsets, 0 if slots is None else None)
    check(names[1], values, (dtype,), count)
    if held is not None:
        check("held_diag", held, _offsets)
    _check_mask(check, mask, labels, rows, size)
    given = (bool(size), bool(count), held is not None, mask is not None)
    _launch(_scatter, (output_view, values, slots, held, status, mask, labels, size, given, dtype, add, chain))


def csr_to_bsr_values_into(out, values, slot, status, *, local_shape, row_mask=None, slot_row=None, chain=False):
    """Clear selected f32/f64 BSR components and sum values at flat i32/i64 slots.

    Mix scalar ndarrays and contiguous dense fields in C order. Output is
    scalar [blocks,d,d] storage or an AoS d by d matrix field on [blocks].
    Other fields flatten to scalar components except the 0-D i32 status.
    Every element of a supplied buffer is live. A one-entry field or array
    is one entry. Only None means empty.
    Slot -1 skips the value. Repeated slots sum
    in unspecified order. A binary i32 row_mask requires an i32 slot_row for
    every component, including padding. Other rows retain their values.
    The consumer validates coordinates and labels and compares fingerprints
    and exact CSR pointers and columns on reuse. Keep ndarrays and the SNode
    trees owning field storage alive until device completion. Discard results
    on status 22 (invalid index) or 2 (nonfinite operand or sum). With
    chain=True a nonzero incoming status skips the fill.
    Dimensions or arrays above 2**31 - 2**24 entries raise OverflowError before launch.
    """
    _scatter_into(out, values, slot, None, status, local_shape, row_mask, slot_row, False, chain, True)


def assemble_csr_values_into(
    out, tangent, dst, held_diag, status, *, local_shape, row_mask=None, slot_row=None, add=False, chain=False
):
    """Sum f32/f64 tangent entries into flat CSR or C-order block storage.

    Output is a 1-D scalar field or ndarray, or square blocks as for pack.
    Inputs may mix ndarrays and contiguous dense scalar or AoS fields.
    Tangents flatten in C order, including [element,row,column] fields.
    Keep ndarrays and the SNode trees owning field storage alive through
    device completion. The same mask, status, size and chaining rules as
    csr_to_bsr_values_into apply.
    Every element of a supplied buffer is live. A one-entry field or array
    is one entry. Only None means empty.
    Each i32/i64 destination of -1 skips its term. Selected slots start at
    zero unless add=True. Dimensions and arrays are limited to
    2**31 - 2**24 entries.
    A selected held slot is overwritten with one, so neither a nonfinite
    value stored there nor a destination collision is reported, and repeated
    held slots are a consumer error.
    The consumer validates coordinates, unique owner-only held slots disjoint
    from active destinations, and exact pattern and map identity on reuse.
    """
    _scatter_into(out, tangent, dst, held_diag, status, local_shape, row_mask, slot_row, add, chain, False)


@_la._ViewKernel
def _average(
    out: _Array(), values: _Array(), slots: _Array(), status: _Array(),
    mask: _Array(), labels: _Array(), size: _t.i32, present: _template(),
    masked: _template(), dtype: _template(), chain: _template(),
):
    active = _begin(status, chain)
    if _impl.static(masked):
        for row in range(active * mask.shape[0]):
            flag = mask[row]
            if flag != 0 and flag != 1:
                _atomic_max(status[None], STATUS_INVALID_SPARSE_PLAN)

    if _impl.static(present):
        for p in range(active * size):
            q = _cast(slots[p], _t.i64)
            left = _selected(p, mask, labels, _impl.static(masked))
            error = STATUS_OK
            if q < 0 or q >= size or (left != 0 and left != 1):
                error = STATUS_INVALID_SPARSE_PLAN
            elif p == q:
                if left == 1:
                    x = values[p]
                    out[p] = x
                    if not _finite(x, dtype):
                        error = STATUS_NONFINITE
            elif p < q:
                right = _selected(q, mask, labels, _impl.static(masked))
                if left == 1 or right == 1:
                    x = values[p]
                    y = values[q]
                    total = x + y
                    mean = total * _cast(0.5, dtype)
                    if not (_finite(x, dtype) & _finite(y, dtype) & _finite(total, dtype) & _finite(mean, dtype)):
                        error = STATUS_NONFINITE
                    if left == 1:
                        out[p] = mean
                    if right == 1:
                        out[q] = mean
            if error != STATUS_OK:
                _atomic_max(status[None], error)


def symmetric_average_into(
    out, values, transpose_slot, status, *, local_shape, row_mask=None, slot_row=None, chain=False
):
    """Average a transpose-closed local pattern asynchronously into disjoint storage.

    The caller validates coordinates and the involution once, then compares
    fingerprints and exact pointer and column arrays before reuse. Supply
    structural zeros and exchanged boundary values. The kernel checks bounds
    (including -1) but omits the indirect reciprocal map read. An in-range map
    that is not an involution can give wrong values with status 0, but never
    an access outside the buffers. The lower slot writes one mean to each
    selected member. Selected diagonals copy directly.
    An unselected partner is still read. Supply i32 slot_row with row_mask.

    Every element of a supplied buffer is live. A one-entry field or array
    is one entry. Only None means empty.
    Keep ndarrays and owning SNode trees alive through completion.
    chain=True skips work after a nonzero status. Discard
    output on failure (22 for invalid indices or masks takes precedence over
    2 for nonfinites). Use fast_math=False for reliable overflow detection.
    """
    runtime = _runtime(chain)
    rows, cols = _shape(local_shape)
    arrays = (out, values, transpose_slot, status, row_mask, slot_row)
    names = ("out", "values", "transpose_slot", "status", "row_mask", "slot_row")
    resolved, _ = _operands(arrays, names, (rows, cols), (0, 0))
    out, values, slots, status, mask, labels = resolved
    check, dtype = _descriptors(runtime, status, ("out", out), ("values", values))
    size = check("out", out, (dtype,), 0 if out is None else None)
    if size and (not rows or not cols):
        raise _Error("A zero dimension requires empty out")
    check("values", values, (dtype,), size)
    check("transpose_slot", slots, _offsets, size)
    _check_mask(check, mask, labels, rows, size)
    _launch(_average, (*resolved, size, bool(size), mask is not None, dtype, chain))


__all__ = [
    "DirectSolver",
    "STATUS_INACCURATE",
    "STATUS_INVALID_SPARSE_PLAN",
    "STATUS_NONFINITE",
    "STATUS_OK",
    "STATUS_SINGULAR",
    "assemble_csr_values_into",
    "csr_to_bsr_values_into",
    "spgemm_values_into",
    "symmetric_average_into",
]
