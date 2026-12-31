# Copyright 2026 Shmuel Osovski. Licensed under the Apache License, Version 2.0.
"""Numbering and patches of an unstructured mesh, in NumPy only.

A mesh is a connectivity table ``conn`` (elements, nodes per element) and node
coordinates. Nothing here depends on the element type.
"""
import numpy as np


def morton_keys(points, bits=20):
    """Z-order key of every point, ``bits`` bits per axis of the bounding box."""
    points = np.asarray(points, dtype=np.float64)
    low = points.min(axis=0)
    span = np.maximum(points.max(axis=0) - low, np.finfo(np.float64).tiny)
    cells = np.minimum(((points - low) / span * (1 << bits)).astype(np.uint64), (1 << bits) - 1)
    keys = np.zeros(len(points), dtype=np.uint64)
    for bit in range(bits):
        for axis in range(3):
            keys |= ((cells[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return keys


def element_order(conn, x):
    """Elements along the Z-order curve of their centroids: new position -> old element."""
    return np.argsort(morton_keys(x[conn].mean(axis=1)), kind="stable")


def first_touch(conn, nodes):
    """Number the nodes in the order the elements first use them: old node -> new node.

    Nodes no element uses keep their relative order after the used ones.
    """
    flat = conn.ravel()
    _, first = np.unique(flat, return_index=True)
    used = flat[np.sort(first)]
    new = np.full(nodes, -1, dtype=np.int64)
    new[used] = np.arange(len(used))
    unused = np.flatnonzero(new < 0)
    new[unused] = len(used) + np.arange(len(unused))
    return new


def renumber(conn, x):
    """Elements in Z-order and nodes by first touch.

    Returns ``(elements, node_new)``: element ``elements[i]`` of the input becomes element
    ``i``, and node ``n`` becomes node ``node_new[n]``.
    """
    elements = element_order(conn, x)
    return elements, first_touch(conn[elements], len(x))


def shuffle(conn, nodes, rng):
    """A random numbering, as ``renumber`` returns one."""
    node_new = rng.permutation(nodes)
    return rng.permutation(len(conn)), node_new


def inverse(permutation):
    """The permutation that undoes ``permutation``."""
    out = np.empty(len(permutation), dtype=np.int64)
    out[permutation] = np.arange(len(permutation))
    return out


def apply_numbering(conn, node_values, elements, node_new):
    """Connectivity and nodal arrays in the numbering ``(elements, node_new)``.

    A nodal result ``r`` computed in the new numbering reads back as ``r[node_new]``, and a
    result per element as ``r[inverse(elements)]``.
    """
    moved = []
    for values in node_values:
        out = np.empty_like(values)
        out[node_new] = values
        moved.append(out)
    return node_new[conn[elements]].astype(conn.dtype), moved


def build_patches(conn, patch_elements, nodes=None):
    """Patches of ``patch_elements`` consecutive elements with a local numbering of their nodes.

    Patch ``p`` holds elements ``p*patch_elements`` up to the next patch, so the elements
    should already be in an order that keeps neighbours together. ``nodes`` is the number
    of nodes of the mesh when some are used by no element (default: one plus the largest node index used).
    Every node is owned by the lowest patch that uses it. The local nodes of a patch are its owned nodes, then the
    nodes it uses and another patch owns (its ribbon).

    Returns a dict:
      num_patches
      owned_offsets, total_offsets  (num_patches + 1,) prefix sums of owned / local nodes
      l2g      local slot -> node, patch after patch (total_offsets[-1],)
      g2r      node -> number in the order "owned nodes of patch 0, of patch 1, ..."
      l2r      local slot -> that number
      local_conn  (elements, nodes per element) index of each node among the local nodes
                  of the element's patch
    """
    elements, nv = conn.shape
    nodes = int(conn.max()) + 1 if nodes is None else int(nodes)
    num_patches = -(-elements // patch_elements)
    patch = np.repeat(np.arange(elements) // patch_elements, nv)
    pair_keys = patch.astype(np.int64) * nodes + conn.ravel()
    keys, slot_of_incidence = np.unique(pair_keys, return_inverse=True)
    pair_patch, pair_node = keys // nodes, keys % nodes
    owner = np.full(nodes, num_patches, dtype=np.int64)
    np.minimum.at(owner, pair_node, pair_patch)
    owned = owner[pair_node] == pair_patch
    # Within a patch: owned nodes first, each group by node number.
    order = np.lexsort((pair_node, ~owned, pair_patch))
    rank = np.empty(len(keys), dtype=np.int64)
    rank[order] = np.arange(len(keys))
    total_offsets = np.concatenate(([0], np.cumsum(np.bincount(pair_patch, minlength=num_patches))))
    owned_offsets = np.concatenate(([0], np.cumsum(np.bincount(pair_patch[owned], minlength=num_patches))))
    l2g = pair_node[order]
    local = rank - total_offsets[pair_patch]
    g2r = np.arange(nodes, dtype=np.int64)
    used = np.zeros(nodes, dtype=bool)
    used[pair_node] = True
    g2r[pair_node[owned]] = owned_offsets[pair_patch[owned]] + local[owned]
    # Nodes no element uses go after all owned ones, so g2r stays a permutation.
    g2r[~used] = owned_offsets[-1] + np.arange(np.count_nonzero(~used))
    return dict(num_patches=num_patches, owned_offsets=owned_offsets, total_offsets=total_offsets,
                l2g=l2g, g2r=g2r, l2r=g2r[l2g],
                local_conn=local[slot_of_incidence].reshape(elements, nv))


def patch_statistics(conn, patch_elements):
    """Node traffic of a patch-local cache against a loop that gathers per element.

    ``gather_ratio`` is local nodes loaded per element-node incidence: 1 means the cache
    saves nothing, 0.1 that it loads a tenth of what the plain loop gathers.
    """
    p = build_patches(conn, patch_elements)
    local = np.diff(p["total_offsets"])
    owned = np.diff(p["owned_offsets"])
    return dict(patches=p["num_patches"], patch_elements=patch_elements, max_local_nodes=int(local.max()),
                mean_local_nodes=float(local.mean()), ribbon_fraction=float(1 - owned.sum() / local.sum()),
                local_nodes_per_element=float(local.sum() / len(conn)),
                gather_ratio=float(local.sum() / conn.size))


def cuthill_mckee(conn, nodes, reverse=True):
    """Reverse Cuthill-McKee numbering on the graph "two nodes share an element": old node -> new.

    Each level is ordered by the place of the first parent, then by the number of elements
    at the node. Every component starts at its node with the fewest elements. Nodes no
    element uses come last.
    """
    elements, nv = conn.shape
    flat = conn.ravel()
    count = np.bincount(flat, minlength=nodes)
    start = np.concatenate(([0], np.cumsum(count)))
    element_of = (np.argsort(flat, kind="stable") // nv)
    visited = count == 0
    element_done = np.zeros(elements, dtype=bool)
    order = []
    by_degree = np.argsort(count, kind="stable")
    cursor = 0
    position = np.zeros(nodes, dtype=np.int64)
    while True:
        while cursor < nodes and visited[by_degree[cursor]]:
            cursor += 1
        if cursor == nodes:
            break
        frontier = by_degree[cursor:cursor + 1]
        visited[frontier] = True
        while len(frontier):
            order.append(frontier)
            position[frontier] = np.arange(len(frontier))
            # Elements at the frontier, each with the place of its first frontier node.
            lengths = count[frontier]
            slots = np.repeat(start[frontier], lengths) + (np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths))
            touched = element_of[slots]
            parent = np.repeat(position[frontier], lengths)
            fresh = ~element_done[touched]
            touched, parent = touched[fresh], parent[fresh]
            if not len(touched):
                break
            first = np.full(elements, np.iinfo(np.int64).max)
            np.minimum.at(first, touched, parent)
            touched = np.unique(touched)
            element_done[touched] = True
            candidates = conn[touched].ravel()
            parent = np.repeat(first[touched], nv)
            keep = ~visited[candidates]
            candidates, parent = candidates[keep], parent[keep]
            best = np.full(nodes, np.iinfo(np.int64).max)
            np.minimum.at(best, candidates, parent)
            candidates = np.unique(candidates)
            frontier = candidates[np.lexsort((candidates, count[candidates], best[candidates]))]
            visited[frontier] = True
    used = np.concatenate(order) if order else np.empty(0, dtype=np.int64)
    if reverse:
        used = used[::-1]
    return inverse(np.concatenate((used, np.flatnonzero(count == 0))))


def node_morton(x):
    """Nodes along the Z-order curve of their coordinates: old node -> new."""
    return inverse(np.argsort(morton_keys(x), kind="stable"))


def boundary_layer(x, layers):
    """Distance of every node to the bounding box, in layers of ``1 / layers`` of the longest side."""
    x = np.asarray(x, dtype=np.float64)
    low, high = x.min(axis=0), x.max(axis=0)
    depth = np.minimum(x - low, high - x).min(axis=1) / (high - low).max()
    return np.floor(depth * layers + .5).astype(np.int64)


def boundary_first(x, layers):
    """Boundary nodes first, the others in their given order: old node -> new.

    A mesher that numbers points, curves and surfaces before volumes gives this on a block.
    """
    return inverse(np.argsort(boundary_layer(x, layers) > 0, kind="stable"))


def front_order(x, layers):
    """Layer after layer from the boundary inward, each along the Z-order curve: old node -> new.

    Stands for an advancing-front mesher.
    """
    return inverse(np.lexsort((morton_keys(x), boundary_layer(x, layers))))


def insertion_order(x, rng, bits=10):
    """Coarse points first, then each finer level in random order: old node -> new.

    Stands for a mesher that refines by inserting points where the mesh is worst, so that
    consecutive points are unrelated in space.
    """
    x = np.asarray(x, dtype=np.float64)
    low = x.min(axis=0)
    cells = ((x - low) / (x.max(axis=0) - low).max() * ((1 << bits) - 1) + .5).astype(np.int64)
    cells |= 1 << bits
    level = np.log2(cells & -cells).astype(np.int64).min(axis=1)
    return inverse(np.lexsort((rng.permutation(len(x)), -level)))


ROW_NUMBERINGS = ("good", "shuffled", "structured", "random", "boundary", "front", "insertion")


def row_numbering(name, conn, x, rng):
    """The numbering a row's mesh arrives in, as ``apply_numbering`` takes it.

    "good" keeps the generator's elements and nodes and "shuffled" permutes both at random.
    The others put the elements in Z-order, as a solver that sorts its elements does, and
    number the nodes as the generator did ("structured"), at random, boundary first, by
    fronts from the boundary or in a refinement order.
    """
    nodes = len(x)
    if name == "good":
        return np.arange(len(conn)), np.arange(nodes)
    if name == "shuffled":
        return shuffle(conn, nodes, rng)
    elements = element_order(conn, x)
    layers = max(2, round(len(conn) ** (1 / 3)))
    node_new = {"structured": lambda: np.arange(nodes), "random": lambda: rng.permutation(nodes),
                "boundary": lambda: boundary_first(x, layers), "front": lambda: front_order(x, layers),
                "insertion": lambda: insertion_order(x, rng)}[name]()
    return elements, node_new


NODE_PATHS = ("op", "rcm", "morton")


def path_numbering(path, conn, x, patch_elements):
    """How a benchmark path renumbers the row's mesh: ``(elements, node_new, patches)``.

    ``None`` for a path that keeps the row's numbering. "follow" keeps the nodes and sorts
    the elements by their lowest node. Every other path puts the elements in Z-order and
    numbers the nodes by first touch ("op"), reverse Cuthill-McKee, the Z-order of their
    coordinates, or patch after patch ("patch", with its patches).
    """
    if path == "follow":
        return np.argsort(conn.min(axis=1), kind="stable"), np.arange(len(x)), None
    if path not in (*NODE_PATHS, "patch"):
        return None
    elements = element_order(conn, x)
    ordered = conn[elements]
    if path == "patch":
        patches = build_patches(ordered, patch_elements, len(x))
        return elements, patches["g2r"], patches
    node_new = {"op": lambda: first_touch(ordered, len(x)), "rcm": lambda: cuthill_mckee(ordered, len(x)),
                "morton": lambda: node_morton(x)}[path]()
    return elements, node_new, None


def lines_per_group(conn, bytes_per_node, group=32, line=64):
    """Cache lines one nodal load touches across ``group`` consecutive elements, mean over groups.

    For each local node the loads of a group of threads go to ``conn[e:e+group, a]``; the
    count is of distinct lines of ``line`` bytes among them, summed over the local nodes
    and divided by their number. 1 is the least; ``group`` means every load is on its own.
    """
    whole = len(conn) // group * group
    lines = (conn[:whole].astype(np.int64) * bytes_per_node // line).reshape(-1, group, conn.shape[1])
    ordered = np.sort(lines, axis=1)
    return float(((np.diff(ordered, axis=1) != 0).sum(axis=1) + 1).mean())


def round_up(value, step=32):
    return -(-int(value) // step) * step


def meshtaichi_metadata(conn, x, patch_elements):
    """Metadata of a mesh for ``ti.Mesh.generate_meta``, cells-to-vertices only.

    Cells are patched in Z-order of their centroids. Only vertices and cells and the
    relation from a cell to its vertices are described, which is what a loop over
    cells that reads and accumulates vertex attributes needs. A patch has no ribbon cells.
    Returns ``(data, patches)`` with ``patches`` from ``build_patches`` on the sorted cells.
    """
    cells = element_order(conn, x)
    p = build_patches(conn[cells], patch_elements, len(x))
    if np.diff(p["total_offsets"]).max() > 65535:
        raise ValueError("local vertex indices are stored in 16 bits")
    cell_offsets = np.minimum(np.arange(p["num_patches"] + 1) * patch_elements, len(conn))
    cell_g2r = inverse(cells)
    verts = dict(order=0, num=len(x), max_num_per_patch=round_up(np.diff(p["total_offsets"]).max()),
                 owned_offsets=p["owned_offsets"], total_offsets=p["total_offsets"],
                 l2g_mapping=p["l2g"], l2r_mapping=p["l2r"], g2r_mapping=p["g2r"])
    cell = dict(order=3, num=len(conn), max_num_per_patch=round_up(patch_elements),
                owned_offsets=cell_offsets, total_offsets=cell_offsets,
                l2g_mapping=cells, l2r_mapping=np.arange(len(conn)), g2r_mapping=cell_g2r)
    relation = dict(from_order=3, to_order=0, value=p["local_conn"].ravel())
    data = dict(num_patches=p["num_patches"], elements=[verts, cell], relations=[relation],
                attrs=dict(x=np.asarray(x, dtype=np.float64).ravel()))
    return data, p


def cell_vertices(data):
    """The vertices a mesh-for over cells reaches, as the engine lowers the accesses.

    Returns ``(global, reordered)``, each (cells, vertices per cell) in the global cell
    numbering: vertex ``j`` of the cell through the local-to-global and through the
    local-to-reordered mapping.
    """
    by_order = {e["order"]: e for e in data["elements"]}
    verts, cells = by_order[0], by_order[3]
    value = np.asarray(next(r for r in data["relations"] if (r["from_order"], r["to_order"]) == (3, 0))["value"])
    size = len(value) // int(cells["total_offsets"][-1])
    out_global = np.full((cells["num"], size), -1, dtype=np.int64)
    out_reordered = np.full((cells["num"], size), -1, dtype=np.int64)
    l2g, l2r, cell_l2g = (np.asarray(m) for m in (verts["l2g_mapping"], verts["l2r_mapping"], cells["l2g_mapping"]))
    for p in range(data["num_patches"]):
        first = cells["total_offsets"][p]
        for i in range(cells["owned_offsets"][p + 1] - cells["owned_offsets"][p]):
            local = value[(i + first) * size:(i + first + 1) * size] + verts["total_offsets"][p]
            out_global[cell_l2g[i + first]] = l2g[local]
            out_reordered[cell_l2g[i + first]] = l2r[local]
    return out_global, out_reordered
