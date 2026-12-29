"""Resident fixed-pattern Galerkin products on a regular HEX8 grid."""

import argparse
import itertools
import statistics
import time

import numpy as np
import scipy.sparse as sp

import taichi as ti
from taichi.lang import impl
from taichi.lang.util import to_taichi_type


def grid(k, dtype):
    # Unit cubes, Lamé coefficients both one, full Gauss integration.
    corners = np.array(list(itertools.product(range(2), repeat=3)))
    signs = 2 * corners - 1
    element = np.zeros((8, 3, 8, 3))
    for point in signs / np.sqrt(3):
        factors = (1 + signs * point) / 2
        g = signs * np.roll(factors, 1, axis=1) * np.roll(factors, 2, axis=1)
        element += (np.einsum("ia,jb->iajb", g, g) + np.einsum("ib,ja->iajb", g, g)
                    + np.einsum("ij,ab->iajb", g @ g.T, np.eye(3))) / 8
    nodes = np.arange(k**3).reshape((k,) * 3)
    base = nodes[:-1, :-1, :-1].ravel()
    conn = base[:, None] + corners @ np.array([k*k, k, 1])
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(-1, 24)
    size = 3 * k**3
    # Assemble one local row at a time to bound temporary COO storage.
    a = sp.csr_matrix((size, size), dtype=dtype)
    for row, vals in enumerate(element.reshape(24, 24)):
        a += sp.csr_matrix((np.tile(vals.astype(dtype), len(base)),
                            (np.repeat(dofs[:, row], 24), dofs.ravel())), shape=a.shape)
    xyz = np.indices(nodes.shape).reshape(3, -1).T
    agg = np.ravel_multi_index((xyz // 3).T, ((k + 2) // 3,) * 3)
    modes = np.empty((len(xyz), 3, 6), dtype=dtype)
    modes[:, :, :3] = np.eye(3)
    modes[:, :, 3:] = np.cross(np.eye(3), (xyz % 3 - 1)[:, None, :]).transpose(0, 2, 1)
    tentative = sp.csr_matrix((modes.ravel(), (np.repeat(6 * agg, 3)[:, None] + np.arange(6)).ravel(),
                               np.arange(size + 1) * 6), shape=(size, 6 * (agg.max() + 1)))
    p = tentative - sp.diags(dtype(0.5) / a.diagonal()) @ (a @ tentative)
    # Retain all components of each adjacent node and all six aggregate columns.
    line = sp.diags([np.ones(k - abs(d)) for d in (-1, 0, 1)], [-1, 0, 1], dtype=bool, format="csr")
    near = sp.kron(sp.kron(line, line), line, format="csr")
    membership = sp.csr_matrix((np.ones(len(agg), bool), (nodes.ravel(), agg)))
    return (on_pattern(a, sp.kron(near, np.ones((3, 3), bool), format="csr")),
            on_pattern(p, sp.kron(near @ membership, np.ones((3, 6), bool), format="csr")), dofs, element)


def on_pattern(values, pattern):
    pattern.eliminate_zeros()
    pattern.sort_indices()
    rows, cols = pattern.nonzero()
    return sp.csr_matrix((values[rows, cols].A1, pattern.indices, pattern.indptr), shape=pattern.shape)


def upload(x, fields=False):
    allocate = ti.field if fields else ti.ndarray
    result = allocate(to_taichi_type(x.dtype.type), shape=x.shape)
    result.from_numpy(x)
    return result


def resident(x):
    if max(*x.shape, x.nnz, len(x.indptr)) >= 2**31:
        raise OverflowError("CSR exceeds signed i32 limits")
    return upload(x.indptr.astype(np.int32)), upload(x.indices.astype(np.int32)), upload(x.data)


@ti.func
def binary_lookup(cols: ti.template(), start, end, cursor, col):
    return ti.nw.sparse._find(cols, start, end, col)


@ti.kernel
def copy_words(dst: ti.types.ndarray(), src: ti.types.ndarray()):
    for i in range(src.shape[0]):
        dst[i] = src[i]


def measure(fn, repeats, status=None):
    def once():
        ti.sync()
        start = time.perf_counter()
        fn()
        ti.sync()
        return time.perf_counter() - start

    def check():
        if status is not None:
            code = status[None]
            if code != 0:
                raise RuntimeError(code)

    runtime = impl.get_runtime()
    before = runtime.get_num_compiled_functions()
    first = once()
    label = "first_compile" if runtime.get_num_compiled_functions() > before else "first_cached"
    check()
    times = [once() for _ in range(repeats)]
    check()
    median = statistics.median(times)
    print(f"{label}={first:.6g}s warm={median:.6g}s range=[{min(times):.6g},{max(times):.6g}]s")
    return median


def stage(label, x, y, left, right, repeats, masked):
    start = time.perf_counter()
    structure = x.copy()
    structure.data[:] = 1
    other = y.copy()
    other.data[:] = 1
    pattern = structure.astype(bool) @ other.astype(bool)
    pattern.sort_indices()
    print(label, "symbolic_s", time.perf_counter() - start, "nnz", x.nnz, y.nnz, pattern.nnz)
    c = pattern.astype(x.dtype)
    result = resident(c)
    status = ti.ndarray(ti.i32, shape=())
    status[None] = -1
    widths = np.diff(y.indptr).astype(np.int64)
    work = np.asarray(structure.astype(np.int64) @ widths)
    active = np.arange(x.shape[0]) % 2 == 0 if masked else np.ones(x.shape[0], bool)
    mask = upload(active.astype(np.int32)) if masked else None
    products = int(work[active].sum())
    print("selected", active.sum(), "products", products, "mean/max per row", work[active].mean(), work[active].max())

    def fill():
        ti.nw.sparse.spgemm_values_into(result[2], *left, *right, *result[:2], status,
                                       a_shape=x.shape, b_shape=y.shape, row_mask=mask)

    duration = measure(fill, repeats, status)
    print("products/s", products / duration)
    moved = product_bytes(x, y, c, active, masked, products, ti.nw.sparse._lookup is binary_lookup)
    copy_reference(moved, repeats)
    c.data[:] = result[2].to_numpy()
    rows, cols = pattern.nonzero()
    ref = (x.astype(np.float64) @ y.astype(np.float64))[rows, cols].A1
    scale = (abs(x.astype(np.float64)) @ abs(y.astype(np.float64)))[rows, cols].A1
    error = abs(c.data - ref)
    selected = active[rows]
    factor = 2 * np.diff(x.indptr).astype(float)[rows] * np.finfo(x.dtype).eps
    bound = factor / (1 - factor) * scale
    print("max abs error", error[selected].max(), "cancelling slots", ((abs(ref) < scale / 100) & selected).sum())
    if not np.all(error[selected] <= bound[selected]) or not np.all(c.data[~selected] == 1):
        raise ArithmeticError(label)
    return c, result


def product_bytes(x, y, c, active, masked, products, binary):
    # Successful lower_bound probes by interval width and insertion rank,
    # including the final equality read. HEX8 row widths are bounded.
    width = int(np.diff(c.indptr).max())
    probes = np.ones((width + 1, width + 1), dtype=np.int8)
    for n in range(1, width + 1):
        mid = n // 2
        probes[n, :mid + 1] += probes[mid, :mid + 1]
        probes[n, mid + 1:n + 1] += probes[n - mid - 1, :n - mid]

    item = x.dtype.itemsize
    moved = 8 + 4 * (2 * len(c.indptr) - 1)
    if masked:
        moved += 4 * active.size
    for row in np.flatnonzero(active):
        cols = c.indices[c.indptr[row]:c.indptr[row + 1]]
        inner = x.indices[x.indptr[row]:x.indptr[row + 1]]
        lengths = y.indptr[inner + 1] - y.indptr[inner]
        moved += 16 + (4 + item) * len(cols) + 12 * len(inner) + item * np.count_nonzero(lengths)
        # Gather the visited right rows together, restarting the cursor at each.
        ends = np.cumsum(lengths)
        if not ends.size or not ends[-1]:
            continue
        starts = ends - lengths
        offsets = np.arange(ends[-1]) + np.repeat(y.indptr[inner] - starts, lengths)
        rank = np.searchsorted(cols, y.indices[offsets])
        if binary:
            moved += 4 * int(probes[len(cols), rank].sum())
        else:
            cursor = np.roll(rank, 1) + 1
            cursor[starts[lengths > 0]] = 0
            gap = cursor < rank
            moved += 4 * (len(rank) + int(probes[len(cols) - cursor[gap] - 1, rank[gap] - cursor[gap] - 1].sum()))
    return moved + products * (4 + 3 * item)


def copy_reference(moved, repeats):
    chunks, tail = divmod(moved // 2, 2**26)
    pairs = []
    for size, count in [(2**26, chunks), (tail, 1)]:
        if size and count:
            # A single i32 status write can leave a two-byte half-copy tail.
            dtype, n = (ti.i16, size // 2) if size % 4 else (ti.i32, size // 4)
            pairs.append((ti.ndarray(dtype, shape=n), ti.ndarray(dtype, shape=n), count))

    def copy():
        for dst, src, count in pairs:
            for _ in range(count):
                copy_words(dst, src)

    print("copy of the bytes moved", moved)
    print("copy read+write GB/s", moved / measure(copy, repeats) / 1e9)


def pack_fixture(a):
    if max(*a.shape, a.nnz) > 2**31 - 2**24:
        raise OverflowError("BSR pack exceeds the sparse entry limit")
    reference = a.tobsr(blocksize=(3, 3))
    reference.sort_indices()
    rows = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    # Every neighboring node contributes a complete 3 by 3 block.
    within = np.arange(a.nnz) - a.indptr[rows]
    slots = a.indptr[rows - rows % 3] + (within // 3) * 9 + (rows % 3) * 3 + a.indices % 3
    labels = np.empty(a.nnz, np.int32)
    labels[slots] = rows
    return a.data, slots.astype(np.int32), None, reference.data, np.abs(reference.data), labels


def assembly_fixture(a, dofs, element, k):
    if dofs.size * 24 >= 2**31:
        raise OverflowError("HEX8 triplet count exceeds signed i32")
    n = a.shape[0]
    fixed = 3 * k * k
    # Free CSR entries retain structural zeros. Each held row stores only its diagonal.
    rows = np.repeat(np.arange(n), np.diff(a.indptr))
    free = (rows >= fixed) & (a.indices >= fixed)
    keys = rows[free] * n + a.indices[free]
    held = np.arange(fixed, dtype=np.int32)
    slots = np.full((len(dofs), 24, 24), -1, np.int32)
    for start in range(0, len(dofs), 4096):
        batch = dofs[start:start + 4096]
        i, j = batch[:, :, None], batch[:, None, :]
        active = (i >= fixed) & (j >= fixed)
        targets = (i * n + j)[active]
        positions = np.searchsorted(keys, targets)
        if not np.array_equal(keys[positions], targets):
            raise ValueError("missing free CSR entry")
        slots[start:start + len(batch)][active] = fixed + positions

    # Independent SciPy sums of rounded contributions, including cancellation.
    def assemble(weights):
        total = sp.csr_matrix(a.shape, dtype=np.float64)
        for row, vals in enumerate(weights):
            total += sp.csr_matrix((np.tile(vals, len(dofs)), (np.repeat(dofs[:, row], 24), dofs.ravel())),
                                   shape=a.shape)
        return np.r_[np.ones(fixed), total[rows[free], a.indices[free]].A1]

    rounded = element.astype(a.dtype).reshape(24, 24)
    ref = assemble(rounded.astype(np.float64))
    scale = assemble(np.abs(rounded.astype(np.float64)))
    labels = np.r_[held, rows[free].astype(np.int32)]
    return np.tile(rounded.ravel(), len(dofs)), slots.ravel(), held, ref, scale, labels


def scatter_stage(a, fixture, args):
    values, slots, held, ref, scale, labels = fixture

    def operand(data):
        return upload(data, args.fields)

    dtype = to_taichi_type(values.dtype.type)
    if args.fields:
        if held is None:
            out = ti.Matrix.field(3, 3, dtype, shape=len(ref), layout=ti.Layout.AOS)
        else:
            out = ti.field(dtype, shape=ref.shape)
        status = ti.field(ti.i32, shape=())
    else:
        out = ti.ndarray(dtype, shape=ref.shape)
        status = ti.ndarray(ti.i32, shape=())
    src = operand(values.reshape(-1, 24, 24) if args.fields and held is not None else values)
    dst = operand(slots)
    map_bytes = slots.nbytes + 4
    if held is None:
        print("pack", "entries", len(values), "blocks", len(ref))
        op = ti.nw.sparse.csr_to_bsr_values_into
        inputs = (out, src, dst, status)
    else:
        map_bytes += held.nbytes
        print("assembly", "triplets", len(values), "held", len(held), "slots", len(ref))
        op = ti.nw.sparse.assemble_csr_values_into
        inputs = (out, src, dst, operand(held), status)

    # At most eight elements share a node. Packing has one term per slot.
    factor = 0 if held is None else 8 * np.finfo(values.dtype).eps
    for masked in ([False, True] if args.masked else [False]):
        kw = {}
        active = slots >= 0
        moved = map_bytes
        selected = np.ones(ref.shape, dtype=bool)
        if masked:
            mask = (np.arange(a.shape[0], dtype=np.int32) + 1) % 2
            kw.update(row_mask=operand(mask), slot_row=operand(labels))
            moved += mask.nbytes + 8 * (2 * ref.size + int(active.sum()))
            if held is not None:
                moved += 8 * held.size
            selected = mask[labels].astype(bool)
            active[active] = selected[slots[active]]
            selected = selected.reshape(ref.shape)
        out.fill(-93)
        status[None] = -1
        print("masked", masked, "active entries", active.sum())
        elapsed = measure(lambda: op(*inputs, local_shape=a.shape, **kw), args.repeats, status)
        print("active entries/s", int(active.sum()) / elapsed)
        identities = 0 if held is None else int(selected.ravel()[held].sum())
        moved += values.itemsize * (2 * int(selected.sum()) + 3 * int(active.sum()) + identities)
        copy_reference(moved, args.repeats)
        actual = out.to_numpy().astype(np.float64)
        error = np.abs(actual - ref)
        cancelling = (np.abs(ref) < scale / 100) & selected
        print("max abs error", error[selected].max(), "cancelling slots", cancelling.sum())
        if not np.all(actual[~selected] == -93) or not np.all(error[selected] <= factor / (1 - factor) * scale[selected]):
            raise ArithmeticError("scatter failed reference check")


def average_fixture(a):
    # Transposing slot numbers preserves partners even at explicit zeros.
    if max(*a.shape, a.nnz) > 2**31 - 2**24:
        raise OverflowError("Average exceeds sparse fill limits")
    indexed = a.copy()
    indexed.data = np.arange(a.nnz, dtype=np.int32)
    transposed = indexed.T.tocsr()
    np.testing.assert_array_equal(transposed.indptr, a.indptr)
    np.testing.assert_array_equal(transposed.indices, a.indices)
    slots = transposed.data
    del indexed, transposed
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int32), np.diff(a.indptr))
    perturbed = a.copy()
    perturbed.data[rows < a.indices] += a.dtype.type(0.001)
    reference = (perturbed + perturbed.T) * 0.5
    return perturbed.data, slots, rows, reference[rows, a.indices].A1


def average_stage(a, args):
    values, slots, rows, ref = average_fixture(a)
    allocate = ti.field if args.fields else ti.ndarray
    out = allocate(to_taichi_type(values.dtype.type), shape=values.shape)
    status = allocate(ti.i32, shape=())
    inputs = (out, upload(values, args.fields), upload(slots, args.fields), status)
    map_bytes = slots.nbytes + 4
    for masked in ([False, True] if args.masked else [False]):
        kw = {}
        selected = np.ones(values.size, bool)
        moved = map_bytes
        reads = values.size
        if masked:
            mask = (np.arange(a.shape[0], dtype=np.int32) + 1) % 2
            kw.update(row_mask=upload(mask, args.fields), slot_row=upload(rows, args.fields))
            selected = mask[rows].astype(bool)
            reads = int((selected | selected[slots]).sum())
            pairs = (values.size - a.shape[0]) // 2
            moved += mask.nbytes + 8 * (values.size + pairs)
        out.fill(-93)
        status[None] = -1
        print("symmetric average", "masked", masked, "selected slots", selected.sum())
        elapsed = measure(lambda: ti.nw.sparse.symmetric_average_into(*inputs, local_shape=a.shape, **kw),
                          args.repeats, status)
        print("selected slots/s", int(selected.sum()) / elapsed)
        moved += values.itemsize * (reads + int(selected.sum()))
        copy_reference(moved, args.repeats)
        actual = out.to_numpy()
        np.testing.assert_array_equal(actual, np.where(selected, ref, -93))
        if not masked and actual.tobytes() != actual[slots].tobytes():
            raise ArithmeticError("transpose partners differ in bits")


def run(k, args):
    a, p, dofs, element = grid(k, np.float64 if args.double else np.float32)
    scatter_stage(a, pack_fixture(a), args)
    scatter_stage(a, assembly_fixture(a, dofs, element, k), args)
    r = p.T.tocsr()
    da, dp = resident(a), resident(p)
    ap, dap = stage("AP", a, p, da, dp, args.repeats, False)
    dr = resident(r)
    stage("R AP", r, ap, dr, dap, args.repeats, False)
    if args.masked:
        stage("masked AP", a, p, da, dp, args.repeats, True)
        stage("masked R AP", r, ap, dr, dap, args.repeats, True)
    average_stage(a, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", type=int, nargs="+")
    parser.add_argument("--arch", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--variant", choices=["cursor", "binary"], default="cursor")
    parser.add_argument("--double", action="store_true")
    parser.add_argument("--fields", action="store_true", help="use dense fields for averaging, pack and assembly")
    parser.add_argument("--masked", action="store_true")
    parser.add_argument("--repeats", type=int, default=100)
    options = parser.parse_args()
    print("lookup", options.variant, "average and scatter storage", "fields" if options.fields else "ndarrays")
    if options.variant == "binary":
        # Select the lookup before Taichi specializes the product kernel.
        ti.nw.sparse._lookup = binary_lookup
    ti.init(arch=getattr(ti, options.arch), enable_fallback=False, offline_cache=False)
    for size in options.sizes:
        if size < 2 or options.repeats < 1:
            parser.error("sizes must be >= 2 and repeats >= 1")
        print("nodes per side", size)
        run(size, options)
