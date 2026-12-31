# Copyright 2026 Shmuel Osovski. Licensed under the Apache License, Version 2.0.
"""Tests of meshpatch using NumPy and pytest without Taichi."""
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

import meshpatch

ELL = Path(__file__).resolve().parents[3] / "tests" / "python" / "ell.json"


def grid_mesh(kind, side):
    """Structured hexahedra or six tetrahedra per cube, lexicographic numbering."""
    corners = np.array(list(itertools.product(range(2), repeat=3)))
    if kind == "hex":
        offsets = corners[None]
    else:
        offsets = []
        for perm in itertools.permutations(np.eye(3, dtype=int)):
            offsets.append([[0, 0, 0], perm[0], perm[0] + perm[1], [1, 1, 1]])
        offsets = np.array(offsets)
    base = np.indices((side,) * 3).reshape(3, -1).T
    nodes = base[:, None, None, :] + offsets[None]
    conn = np.ravel_multi_index(nodes.reshape(-1, offsets.shape[1], 3).transpose(2, 0, 1), (side + 1,) * 3)
    x = np.indices((side + 1,) * 3).reshape(3, -1).T.astype(np.float64)
    return conn.astype(np.int32), x


def test_reader_matches_the_engine_fixture():
    # tests/python/test_mesh.py expects 892 for the sum of vertex ids over all cells of this mesh.
    data = json.loads(ELL.read_text())
    global_ids, _ = meshpatch.cell_vertices(data)
    assert global_ids.min() >= 0 and global_ids.sum() == 892


@pytest.mark.parametrize("kind", ["hex", "tet"])
@pytest.mark.parametrize("patch_elements", [1, 7, 48, 10**6])
def test_metadata_reproduces_the_connectivity(kind, patch_elements):
    conn, x = grid_mesh(kind, 5)
    rng = np.random.default_rng(3)
    elements, node_new = meshpatch.shuffle(conn, len(x), rng)
    conn, (x,) = meshpatch.apply_numbering(conn, [x], elements, node_new)
    data, patches = meshpatch.meshtaichi_metadata(conn, x, patch_elements)
    global_ids, reordered = meshpatch.cell_vertices(data)
    assert (global_ids == conn).all()
    verts = data["elements"][0]
    g2r = verts["g2r_mapping"]
    assert (reordered == g2r[conn]).all()
    assert sorted(g2r) == list(range(len(x)))
    # The engine takes the reordered number of an owned vertex as owned offset plus local index.
    for p in range(data["num_patches"]):
        owned = verts["owned_offsets"][p + 1] - verts["owned_offsets"][p]
        start = verts["total_offsets"][p]
        assert (verts["l2r_mapping"][start:start + owned] == verts["owned_offsets"][p] + np.arange(owned)).all()
        ribbon = verts["l2r_mapping"][start + owned:verts["total_offsets"][p + 1]]
        assert ((ribbon < verts["owned_offsets"][p]) | (ribbon >= verts["owned_offsets"][p + 1])).all()
    assert np.diff(verts["total_offsets"]).max() <= verts["max_num_per_patch"]
    assert verts["owned_offsets"][-1] == len(x)
    assert data["relations"][0]["value"].max() < np.diff(verts["total_offsets"]).max()


@pytest.mark.parametrize("kind", ["hex", "tet"])
def test_patches_cover_every_incidence(kind):
    conn, x = grid_mesh(kind, 6)
    elements, node_new = meshpatch.renumber(conn, x)
    conn, (x,) = meshpatch.apply_numbering(conn, [x], elements, node_new)
    p = meshpatch.build_patches(conn, 20)
    patch = np.arange(len(conn)) // 20
    slots = p["total_offsets"][patch][:, None] + p["local_conn"]
    assert (p["l2g"][slots] == conn).all()
    assert (p["l2r"][slots] == p["g2r"][conn]).all()
    assert (slots < p["total_offsets"][patch + 1][:, None]).all()


def test_renumbering_keeps_the_mesh():
    conn, x = grid_mesh("hex", 4)
    rng = np.random.default_rng(5)
    shuffled, (xs,) = meshpatch.apply_numbering(conn, [x], *meshpatch.shuffle(conn, len(x), rng))
    again, (xa,) = meshpatch.apply_numbering(shuffled, [xs], *meshpatch.renumber(shuffled, xs))
    key = lambda c, pts: sorted(map(tuple, pts[c].reshape(len(c), -1)))
    assert key(conn, x) == key(shuffled, xs) == key(again, xa)
    # Z-order with first-touch numbering keeps the nodes of an element close in memory.
    spread = lambda c: np.median(c.max(axis=1) - c.min(axis=1))
    assert spread(again) < spread(shuffled) / 2


def test_cache_saves_more_on_larger_patches():
    conn, x = grid_mesh("hex", 16)
    conn, _ = meshpatch.apply_numbering(conn, [], *meshpatch.renumber(conn, x))
    small, large = (meshpatch.patch_statistics(conn, n)["gather_ratio"] for n in (8, 512))
    assert large < small < 1


def element_pass(conn, x, u, vol):
    """A stand-in for an element pass: a value per element and a sum on shared nodes."""
    per_element = (x[conn] * u[conn]).sum(axis=(1, 2)) * vol
    share = x[conn] * per_element[:, None, None] + u[conn]
    return per_element, share


def assembled(conn, share, nodes):
    force = np.zeros((nodes, 3))
    np.add.at(force, conn, share)
    return force


@pytest.fixture(params=["hex", "tet"])
def shuffled_mesh(request):
    conn, x = grid_mesh(request.param, 5)
    rng = np.random.default_rng(11)
    conn, (x,) = meshpatch.apply_numbering(conn, [x], *meshpatch.shuffle(conn, len(x), rng))
    return conn, x, rng.uniform(-1, 1, x.shape), rng.uniform(1, 2, len(conn))


def test_results_read_back_in_the_first_numbering(shuffled_mesh):
    conn, x, u, vol = shuffled_mesh
    stress, share = element_pass(conn, x, u, vol)
    force = assembled(conn, share, len(x))
    elements, node_new = meshpatch.renumber(conn, x)
    conn2, (x2, u2) = meshpatch.apply_numbering(conn, [x, u], elements, node_new)
    stress2, share2 = element_pass(conn2, x2, u2, vol[elements])
    assert np.allclose(stress2[meshpatch.inverse(elements)], stress, rtol=1e-13)
    assert np.allclose(assembled(conn2, share2, len(x))[node_new], force, rtol=1e-12, atol=1e-12)


def test_patch_scratch_gives_the_same_forces(shuffled_mesh):
    conn, x, u, vol = shuffled_mesh
    force = assembled(conn, element_pass(conn, x, u, vol)[1], len(x))
    elements = meshpatch.element_order(conn, x)
    patches = meshpatch.build_patches(conn[elements], 16)
    node_new = patches["g2r"]
    conn2, (x2, u2) = meshpatch.apply_numbering(conn, [x, u], elements, node_new)
    _, share = element_pass(conn2, x2, u2, vol[elements])
    scratch = np.zeros((patches["total_offsets"][-1], 3))
    first = patches["total_offsets"][np.arange(len(conn)) // 16]
    np.add.at(scratch, first[:, None] + patches["local_conn"], share)
    out = np.zeros_like(force)
    np.add.at(out, patches["l2r"], scratch)
    assert np.allclose(out[node_new], force, rtol=1e-12, atol=1e-12)


def test_mesh_attributes_give_the_same_forces(shuffled_mesh):
    conn, x, u, vol = shuffled_mesh
    stress, share = element_pass(conn, x, u, vol)
    force = assembled(conn, share, len(x))
    data, _ = meshpatch.meshtaichi_metadata(conn, x, 48)
    verts, cells = data["elements"]
    g2r, order = verts["g2r_mapping"], cells["l2g_mapping"]
    # Attributes are stored in the reordered numbering; cell r of that numbering is cell order[r].
    xr, ur = np.empty_like(x), np.empty_like(u)
    xr[g2r], ur[g2r] = x, u
    reordered = meshpatch.cell_vertices(data)[1][order]
    stress_r, share_r = element_pass(reordered, xr, ur, vol[order])
    assert np.allclose(stress_r[cells["g2r_mapping"]], stress, rtol=1e-13)
    assert np.allclose(assembled(reordered, share_r, len(x))[g2r], force, rtol=1e-12, atol=1e-12)


def truncated(kind, side, drop):
    """A grid mesh without its last elements, so some nodes belong to no element."""
    conn, x = grid_mesh(kind, side)
    return conn[:-drop], x


@pytest.mark.parametrize("kind", ["hex", "tet"])
@pytest.mark.parametrize("row", meshpatch.ROW_NUMBERINGS)
def test_every_numbering_gives_the_same_result(kind, row):
    conn, x = truncated(kind, 6, 40)
    assert len(np.unique(conn)) < len(x)
    rng = np.random.default_rng(7)
    u, vol = rng.uniform(-1, 1, x.shape), rng.uniform(1, 2, len(conn))
    elements, node_new = meshpatch.row_numbering(row, conn, x, rng)
    assert sorted(node_new) == list(range(len(x))) and sorted(elements) == list(range(len(conn)))
    conn, (x, u) = meshpatch.apply_numbering(conn, [x, u], elements, node_new)
    vol = vol[elements]
    stress, share = element_pass(conn, x, u, vol)
    force = assembled(conn, share, len(x))
    for path in (*meshpatch.NODE_PATHS, "follow", "patch", "reference"):
        plan = meshpatch.path_numbering(path, conn, x, 16)
        if plan is None:
            assert path == "reference"
            continue
        elements, node_new, patches = plan
        assert sorted(node_new) == list(range(len(x))), path
        conn2, (x2, u2) = meshpatch.apply_numbering(conn, [x, u], elements, node_new)
        stress2, share2 = element_pass(conn2, x2, u2, vol[elements])
        assert np.allclose(stress2[meshpatch.inverse(elements)], stress, rtol=1e-13), path
        out = assembled(conn2, share2, len(x))
        if patches is not None:
            scratch = np.zeros((patches["total_offsets"][-1], 3))
            first = patches["total_offsets"][np.arange(len(conn)) // 16]
            np.add.at(scratch, first[:, None] + patches["local_conn"], share2)
            out = np.zeros_like(force)
            np.add.at(out, patches["l2r"], scratch)
        assert np.allclose(out[node_new], force, rtol=1e-12, atol=1e-12), path
    data, _ = meshpatch.meshtaichi_metadata(conn, x, 48)
    assert sorted(data["elements"][0]["g2r_mapping"]) == list(range(len(x)))
    assert (meshpatch.cell_vertices(data)[0] == conn).all()


def test_cuthill_mckee_narrows_the_band():
    conn, x = grid_mesh("hex", 8)
    rng = np.random.default_rng(2)
    conn, (x,) = meshpatch.apply_numbering(conn, [x], *meshpatch.shuffle(conn, len(x), rng))
    band = lambda c: int((c.max(axis=1) - c.min(axis=1)).max())
    for reverse in (False, True):
        numbered = meshpatch.cuthill_mckee(conn, len(x), reverse)[conn]
        # A lexicographic 9 x 9 x 9 grid has band 91; a random numbering nearly all nodes.
        assert band(numbered) < 3 * 91 < band(conn)


def test_generator_order_touches_fewer_lines_than_z_order():
    conn, x = grid_mesh("tet", 16)
    sorted_conn, _ = meshpatch.apply_numbering(conn, [], *meshpatch.renumber(conn, x))
    rng = np.random.default_rng(4)
    shuffled, _ = meshpatch.apply_numbering(conn, [], *meshpatch.shuffle(conn, len(x), rng))
    lines = [meshpatch.lines_per_group(c, 12) for c in (conn, sorted_conn, shuffled)]
    assert lines[0] < lines[1] < lines[2]


class FakeField:
    """Stands for a Taichi field: keeps what is loaded and returns zeros of its shape otherwise."""

    def __init__(self, shape=None, tail=()):
        self.shape, self.tail, self.values = shape, tail, None

    def from_numpy(self, values):
        assert values.flags.c_contiguous
        self.values = np.array(values)

    def to_numpy(self):
        return self.values

    def fill(self, value):
        pass


@pytest.fixture
def bench(monkeypatch):
    """mpbench imported with a stand-in for Taichi whose kernels do nothing."""
    import importlib
    import sys
    from unittest.mock import MagicMock

    ti = MagicMock()
    ti.field = lambda dtype, shape=None: FakeField(shape)
    ti.Vector.field = lambda n, dtype, shape=None: FakeField(shape, (n,))
    ti.Matrix.field = lambda n, m, dtype, shape=None: FakeField(shape, (n, m))
    ti.kernel = lambda function: (lambda *args: None)
    ti.func = lambda function: function
    ti.template = lambda: None
    attributes = {}
    model = MagicMock()
    model.verts.get_member_field = model.cells.get_member_field = lambda name: attributes.setdefault(name, FakeField())
    ti.lang.mesh._TetMesh.return_value.build.return_value = model
    monkeypatch.setitem(sys.modules, "taichi", ti)
    monkeypatch.setitem(sys.modules, "taichi.nw", MagicMock())
    monkeypatch.delitem(sys.modules, "mpbench", raising=False)
    module = importlib.import_module("mpbench")
    yield module, attributes
    sys.modules.pop("mpbench", None)


@pytest.mark.parametrize("family", ["mesh", "meshlaw"])
@pytest.mark.parametrize("kind,points", [("tet4", 700), ("tet10", 4 * 350), ("hex8", 8 * 100), ("hex20", 8 * 50)])
def test_set_up_of_every_row_and_path(bench, family, kind, points):
    """Builds every path of every row on a mesh with unused nodes and reads its outputs back."""
    mpbench, attributes = bench
    nq = mpbench.ELEMENT_COUNTS[kind][1]
    for numbering in meshpatch.ROW_NUMBERINGS:
        row = f"{family}-{kind}-{numbering}"
        assert row in mpbench.MESH_ROWS
        for path in mpbench.paths(row):
            attributes.clear()
            run, reset, outputs = mpbench.mesh_case(row, points, None, np.float32, np.random.default_rng(1), path)
            nodes, elements = mpbench.MESH_INFO["nodes"], mpbench.MESH_INFO["elements"]
            for name in ("reference", "op", path):
                reset()
                run(name)
                assert set(outputs) == {"forces", "stress"}
                # The stand-in kernels write nothing: give each output field values of its shape.
                force = outputs["forces"].field
                stress = outputs["stress"].field
                if hasattr(force, "fields"):
                    for component in force.fields:
                        component.values = np.zeros(nodes)
                    stress.values = np.zeros((elements, nq, 6))
                else:
                    force.values = np.zeros((nodes, 3))
                    stress.values = np.zeros((elements, nq, 6))
                assert outputs["forces"].to_numpy().shape == (nodes, 3)
                assert outputs["stress"].to_numpy().shape == (elements, nq, 6)
