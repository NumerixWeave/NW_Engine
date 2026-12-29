# Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

import os

import numpy as np
import pytest

import taichi as ti
from tests import test_utils

this_dir = os.path.dirname(os.path.abspath(__file__))
model_file_path = os.path.join(this_dir, "ell.json")


@test_utils.test(require=ti.extension.mesh)
def test_mesh_patch_idx():
    mesh_builder = ti.lang.mesh._TetMesh()
    mesh_builder.verts.place({"idx": ti.i32})
    model = mesh_builder.build(ti.Mesh.load_meta(model_file_path))

    @ti.kernel
    def foo():
        for v in model.verts:
            v.idx = ti.mesh_patch_idx()

    foo()
    idx = model.verts.idx.to_numpy()
    assert idx[0] == 0
    assert idx.sum() == 0


def _test_mesh_for(cell_reorder=False, vert_reorder=False, extra_tests=True):
    mesh_builder = ti.lang.mesh._TetMesh()
    mesh_builder.verts.place({"t": ti.i32}, reorder=vert_reorder)
    mesh_builder.cells.place({"t": ti.i32}, reorder=cell_reorder)
    model = mesh_builder.build(ti.Mesh.load_meta(model_file_path))

    @ti.kernel
    def cell_vert():
        for c in model.cells:
            for j in range(c.verts.size):
                c.t += c.verts[j].id

    cell_vert()
    total = model.cells.t.to_numpy().sum()
    model.cells.t.fill(0)
    assert total == 892

    @ti.kernel
    def vert_cell():
        for v in model.verts:
            for j in range(v.cells.size):
                v.t += v.cells[j].id

    vert_cell()
    total = model.verts.t.to_numpy().sum()
    model.verts.t.fill(0)
    assert total == 1104

    if not extra_tests:
        return

    @ti.kernel
    def cell_cell():
        for c in model.cells:
            for j in range(c.cells.size):
                c.t += c.cells[j].id

    cell_cell()
    total = model.cells.t.to_numpy().sum()
    model.cells.t.fill(0)
    assert total == 690

    @ti.kernel
    def vert_vert():
        for v in model.verts:
            for j in range(v.verts.size):
                v.t += v.verts[j].id

    vert_vert()
    total = model.verts.t.to_numpy().sum()
    model.verts.t.fill(0)
    assert total == 1144


@test_utils.test(require=ti.extension.mesh)
def test_mesh_for():
    _test_mesh_for(False, False)
    _test_mesh_for(False, True)


@test_utils.test(require=ti.extension.mesh, optimize_mesh_reordered_mapping=False)
def test_mesh_reordered_opt():
    _test_mesh_for(True, True, False)


@test_utils.test(require=ti.extension.mesh, mesh_localize_to_end_mapping=False)
def test_mesh_localize_mapping0():
    _test_mesh_for(False, False, False)
    _test_mesh_for(True, True, False)


@test_utils.test(require=ti.extension.mesh, mesh_localize_from_end_mapping=True)
def test_mesh_localize_mapping1():
    _test_mesh_for(False, False, False)
    _test_mesh_for(True, True, False)


@test_utils.test(require=ti.extension.mesh)
def test_mesh_reorder():
    vec3i = ti.types.vector(3, ti.i32)
    mesh_builder = ti.lang.mesh._TetMesh()
    mesh_builder.verts.place({"s": ti.i32, "s3": vec3i}, reorder=True)
    model = mesh_builder.build(ti.Mesh.load_meta(model_file_path))

    id2 = np.array([x**2 for x in range(len(model.verts))])
    id123 = np.array([[x**1, x**2, x**3] for x in range(len(model.verts))])
    model.verts.s.from_numpy(id2)
    model.verts.s3.from_numpy(id123)

    @ti.kernel
    def foo():
        for v in model.verts:
            assert v.s == v.id**2
            assert v.s3[0] == v.id**1 and v.s3[1] == v.id**2 and v.s3[2] == v.id**3
            v.s = v.id**3
            v.s3 *= v.id

    foo()

    id3 = model.verts.s.to_numpy()
    id234 = model.verts.s3.to_numpy()

    for i in range(len(model.verts)):
        assert model.verts.s[i] == i**3
        assert id3[i] == i**3
        assert model.verts.s3[i][0] == i**2
        assert model.verts.s3[i][1] == i**3
        assert model.verts.s3[i][2] == i**4
        assert id234[i][0] == i**2
        assert id234[i][1] == i**3
        assert id234[i][2] == i**4


@test_utils.test(require=ti.extension.mesh)
def test_mesh_minor_relations():
    mesh_builder = ti.lang.mesh._TetMesh()
    mesh_builder.verts.place({"y": ti.i32})
    mesh_builder.edges.place({"x": ti.i32})
    model = mesh_builder.build(ti.Mesh.load_meta(model_file_path))
    model.edges.x.fill(1)

    @ti.kernel
    def foo():
        for v in model.verts:
            for i in range(v.cells.size):
                c = v.cells[i]
                for j in range(c.edges.size):
                    e = c.edges[j]
                    v.y += e.x

    foo()
    total = model.verts.y.to_numpy().sum()
    assert total == 576


@test_utils.test(require=ti.extension.mesh, demote_no_access_mesh_fors=True)
def test_multiple_meshes():
    mesh_builder = ti.lang.mesh._TetMesh()
    mesh_builder.verts.place({"y": ti.i32})
    meta = ti.Mesh.load_meta(model_file_path)
    model1 = mesh_builder.build(meta)
    model2 = mesh_builder.build(meta)

    model1.verts.y.from_numpy(np.array([x**2 for x in range(len(model1.verts))]))

    @ti.kernel
    def foo():
        for v in model1.verts:
            model2.verts.y[v.id] = v.y

    foo()
    out = model2.verts.y.to_numpy()
    for i in range(len(out)):
        assert out[i] == i**2


@test_utils.test(require=ti.extension.mesh)
def test_mesh_local():
    mesh_builder = ti.lang.mesh._TetMesh()
    mesh_builder.verts.place({"a": ti.i32})
    model = mesh_builder.build(ti.Mesh.load_meta(model_file_path))
    ext_a = ti.field(ti.i32, shape=len(model.verts))

    @ti.kernel
    def foo(cache: ti.template()):
        if ti.static(cache):
            ti.mesh_local(ext_a, model.verts.a)
        for f in model.faces:
            m = f.verts[0].id + f.verts[1].id + f.verts[2].id
            f.verts[0].a += m
            f.verts[1].a += m
            f.verts[2].a += m
            ext_a[f.verts[0].id] += m
            ext_a[f.verts[1].id] += m
            ext_a[f.verts[2].id] += m

    foo(False)
    res1 = model.verts.a.to_numpy()
    res2 = ext_a.to_numpy()
    model.verts.a.fill(0)
    ext_a.fill(0)
    foo(True)
    res3 = model.verts.a.to_numpy()
    res4 = ext_a.to_numpy()

    for i in range(len(model.verts)):
        assert res1[i] == res2[i]
        assert res1[i] == res3[i]
        assert res1[i] == res4[i]


@test_utils.test(require=ti.extension.mesh, experimental_auto_mesh_local=True)
def test_auto_mesh_local():
    mesh_builder = ti.lang.mesh._TetMesh()
    mesh_builder.verts.place({"a": ti.i32, "s": ti.i32})
    model = mesh_builder.build(ti.Mesh.load_meta(model_file_path))
    ext_a = ti.field(ti.i32, shape=len(model.verts))

    @ti.kernel
    def foo(cache: ti.template()):
        for v in model.verts:
            v.s = v.id
        if ti.static(cache):
            ti.mesh_local(ext_a, model.verts.a)
        for f in model.faces:
            m = f.verts[0].s + f.verts[1].s + f.verts[2].s
            f.verts[0].a += m
            f.verts[1].a += m
            f.verts[2].a += m
            for i in range(3):
                ext_a[f.verts[i].id] += m

    foo(False)
    res1 = model.verts.a.to_numpy()
    res2 = ext_a.to_numpy()
    model.verts.a.fill(0)
    ext_a.fill(0)
    foo(True)
    res3 = model.verts.a.to_numpy()
    res4 = ext_a.to_numpy()

    for i in range(len(model.verts)):
        assert res1[i] == res2[i]
        assert res1[i] == res3[i]
        assert res1[i] == res4[i]


@test_utils.test(require=ti.extension.mesh)
def test_nested_mesh_for():
    mesh_builder = ti.lang.mesh._TetMesh()
    mesh_builder.faces.place({"a": ti.i32, "b": ti.i32})
    model = mesh_builder.build(ti.Mesh.load_meta(model_file_path))

    @ti.kernel
    def foo():
        for f in model.faces:
            for i in range(f.verts.size):
                f.a += f.verts[i].id
            for v in f.verts:
                f.b += v.id

    a = model.faces.a.to_numpy()
    b = model.faces.b.to_numpy()
    assert (a == b).all() == 1


@test_utils.test(require=ti.extension.mesh)
def test_multiple_mesh_major_relations():
    mesh = ti.lang.mesh._TetMesh()
    mesh.verts.place({"s": ti.i32, "s_": ti.i32, "s1": ti.i32, "a": ti.i32, "b": ti.i32, "c": ti.i32})
    mesh.edges.place({"s2": ti.i32})
    mesh.cells.place({"s3": ti.i32})

    model = mesh.build(ti.Mesh.load_meta(model_file_path))

    @ti.kernel
    def foo():
        for u in model.verts:
            u.s1 = u.id
        for e in model.edges:
            e.s2 = e.id
        for c in model.cells:
            c.s3 = c.id

        ti.mesh_local(model.verts.s1, model.edges.s2, model.cells.s3)
        for u in model.verts:
            a, b, c = 0, 0, 0
            for i in range(u.verts.size):
                a += u.verts[i].s1
            for i in range(u.edges.size):
                b += u.edges[i].s2
            for i in range(u.cells.size):
                c += u.cells[i].s3
            u.s = a * b * c

        for u in model.verts:
            for i in range(u.verts.size):
                u.a += u.verts[i].s1
        for u in model.verts:
            for i in range(u.edges.size):
                u.b += u.edges[i].s2
        for u in model.verts:
            for i in range(u.cells.size):
                u.c += u.cells[i].s3
        for u in model.verts:
            u.s_ = u.a * u.b * u.c

    foo()

    sum1 = model.verts.s.to_numpy().sum()
    sum2 = model.verts.s_.to_numpy().sum()
    assert sum1 == sum2


def _grid(kind, side):
    """Connectivity, order of the elements and number of nodes of a grid with shuffled numbers."""
    corners = {
        "tri": [[(0, 0, 0), (1, 0, 0), (1, 1, 0)], [(0, 0, 0), (1, 1, 0), (0, 1, 0)]],
        "quad": [[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]],
        "tet": [
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
            [(0, 0, 0), (1, 1, 0), (0, 1, 0), (1, 1, 1)],
            [(0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)],
            [(0, 0, 0), (0, 1, 1), (0, 0, 1), (1, 1, 1)],
            [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)],
            [(0, 0, 0), (1, 0, 1), (1, 0, 0), (1, 1, 1)],
        ],
        "hex": [
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
        ],
    }[kind]
    order = 2 if kind in ("tri", "quad") else 3
    cells = np.indices((side,) * order).reshape(order, -1).T
    if order == 2:
        cells = np.pad(cells, ((0, 0), (0, 1)))
    nodes = cells[:, None, None] + np.array(corners)[None]
    size = side + 1
    conn = (nodes @ np.array([size * size, size, 1])).reshape(-1, len(corners[0]))
    used, conn = np.unique(conn, return_inverse=True)
    conn = conn.reshape(-1, len(corners[0]))
    rng = np.random.default_rng(3)
    # The elements keep their order, so that consecutive ones share nodes across a patch border.
    return rng.permutation(len(used))[conn], order, len(used)


def _patched_metadata(conn, order, nodes, patch_elements):
    """Metadata with the relation from elements to vertices, in patches of consecutive elements.

    A vertex belongs to the first patch that uses it and is a ribbon vertex of the others.
    """
    patches = -(-len(conn) // patch_elements)
    owner = np.full(nodes, -1)
    l2g, value, owned_offsets, total_offsets = [], [], [0], [0]
    for p in range(patches):
        part = conn[p * patch_elements : (p + 1) * patch_elements]
        local = np.unique(part)
        owned = local[owner[local] < 0]
        owner[owned] = p
        local = np.concatenate([owned, local[owner[local] != p]])
        position = np.empty(nodes, dtype=int)
        position[local] = np.arange(len(local))
        value.append(position[part].ravel())
        l2g.append(local)
        owned_offsets.append(owned_offsets[-1] + len(owned))
        total_offsets.append(total_offsets[-1] + len(local))
    g2r = np.empty(nodes, dtype=int)
    for p, local in enumerate(l2g):
        count = owned_offsets[p + 1] - owned_offsets[p]
        g2r[local[:count]] = owned_offsets[p] + np.arange(count)
    l2g = np.concatenate(l2g)
    cell_ids = np.arange(len(conn))
    cell_offsets = np.minimum(np.arange(patches + 1) * patch_elements, len(conn))
    verts = {
        "order": 0,
        "num": nodes,
        "max_num_per_patch": int(np.diff(total_offsets).max()),
        "owned_offsets": owned_offsets,
        "total_offsets": total_offsets,
        "l2g_mapping": l2g,
        "l2r_mapping": g2r[l2g],
        "g2r_mapping": g2r,
    }
    elements = {
        "order": order,
        "num": len(conn),
        "max_num_per_patch": patch_elements,
        "owned_offsets": cell_offsets,
        "total_offsets": cell_offsets,
        "l2g_mapping": cell_ids,
        "l2r_mapping": cell_ids,
        "g2r_mapping": cell_ids,
    }
    return {
        "num_patches": patches,
        "elements": [verts, elements],
        "relations": [{"from_order": order, "to_order": 0, "value": np.concatenate(value)}],
        "attrs": {"x": np.zeros(3 * nodes)},
    }


def _global(attribute, count):
    """An attribute in the global numbering, whether or not it is stored reordered."""
    return np.array([attribute[i] for i in range(count)])


@pytest.mark.parametrize("reorder", [False, True])
@pytest.mark.parametrize(
    "kind, side, patch_elements", [("tri", 6, 10), ("quad", 8, 10), ("tet", 4, 50), ("hex", 5, 16)]
)
@test_utils.test(require=ti.extension.mesh)
def test_several_patches_against_plain_loop(kind, side, patch_elements, reorder):
    conn, order, nodes = _grid(kind, side)
    count, size = conn.shape
    data = _patched_metadata(conn, order, nodes, patch_elements)
    assert data["num_patches"] > 3 and count % patch_elements
    # Some vertices belong to one patch and are used by another.
    assert data["elements"][0]["total_offsets"][-1] > nodes

    name = "faces" if order == 2 else "cells"
    builder = ti.lang.mesh._TetMesh()
    builder.verts.place({"a": ti.i32, "f": ti.i32, "g": ti.f32}, reorder=reorder)
    getattr(builder, name).place({"entries": ti.i32, "s": ti.i32}, reorder=reorder)
    model = builder.build(ti.Mesh.generate_meta(data))
    entities = getattr(model, name)

    table = ti.field(ti.i32, shape=conn.shape)
    table.from_numpy(conn.astype(np.int32))
    a, f = ti.field(ti.i32, shape=nodes), ti.field(ti.i32, shape=nodes)
    g, s = ti.field(ti.f32, shape=nodes), ti.field(ti.i32, shape=count)

    @ti.kernel
    def fill():
        for v in model.verts:
            v.a = 3 * v.id + 1
        for i in a:
            a[i] = 3 * i + 1

    @ti.kernel
    def plain():
        for e in range(count):
            total = 0
            for j in range(size):
                total += (j + 1) * a[table[e, j]]
            s[e] = total
            for j in range(size):
                f[table[e, j]] += total + j
                g[table[e, j]] += 0.5 * (j + 1)

    @ti.kernel
    def mesh_for(cache: ti.template()):
        if ti.static(cache):
            ti.mesh_local(model.verts.a, model.verts.f, model.verts.g)
        for e in entities:
            total = 0
            for j in range(e.verts.size):
                total += (j + 1) * e.verts[j].a
            e.s = total
            e.entries = e.verts.size
            for j in range(e.verts.size):
                e.verts[j].f += total + j
                e.verts[j].g += 0.5 * (j + 1)

    fill()
    plain()
    # The sums are exact in both types, so the order of the atomic additions does not matter.
    for cache in (False, True):
        for field in (model.verts.f, model.verts.g, entities.s, entities.entries):
            field.fill(0)
        mesh_for(cache)
        assert (_global(entities.entries, count) == size).all()
        assert (_global(entities.s, count) == s.to_numpy()).all()
        assert (_global(model.verts.f, nodes) == f.to_numpy()).all()
        assert (_global(model.verts.g, nodes) == g.to_numpy()).all()


@test_utils.test(require=ti.extension.mesh)
def test_relation_table_of_uneven_length():
    conn, order, nodes = _grid("hex", 2)
    data = _patched_metadata(conn, order, nodes, 4)
    data["relations"][0]["value"] = data["relations"][0]["value"][:-1]
    with pytest.raises(ValueError, match="same number of entries"):
        ti.Mesh.generate_meta(data)


@test_utils.test(require=ti.extension.mesh)
def test_relation_of_elements_not_in_the_metadata():
    conn, order, nodes = _grid("tri", 2)
    data = _patched_metadata(conn, order, nodes, 4)
    data["relations"].append({"from_order": 3, "to_order": 0, "value": [0, 1, 2, 3]})
    builder = ti.lang.mesh._TriMesh()
    builder.faces.place({"entries": ti.i32})
    model = builder.build(ti.Mesh.generate_meta(data))

    @ti.kernel
    def count():
        for f in model.faces:
            f.entries = f.verts.size

    count()
    assert (model.faces.entries.to_numpy() == 3).all()


@pytest.mark.parametrize("on_built_mesh", [False, True])
@test_utils.test(arch=ti.cuda)
def test_mesh_local_rejects_vector_attributes(on_built_mesh):
    conn, order, nodes = _grid("hex", 3)
    builder = ti.lang.mesh._TetMesh()
    builder.cells.place({"s": ti.f32})
    attributes = {"a": ti.f32, "x": ti.types.vector(3, ti.f32)}
    if not on_built_mesh:
        builder.verts.place(attributes)
    model = builder.build(ti.Mesh.generate_meta(_patched_metadata(conn, order, nodes, 8)))
    if on_built_mesh:
        model.verts.place(attributes)

    @ti.kernel
    def gather():
        ti.mesh_local(model.verts.a, model.verts.x)
        for c in model.cells:
            for j in range(c.verts.size):
                c.s += c.verts[j].a + c.verts[j].x.sum()

    with pytest.raises(RuntimeError, match="attribute x of the verts .* holds scalar attributes only"):
        gather()


@test_utils.test(arch=ti.cuda)
def test_mesh_local_larger_than_shared_memory():
    # One patch of 5832 vertices: two attributes and the index map need 68 KB.
    conn, order, nodes = _grid("hex", 17)
    assert nodes == 5832
    builder = ti.lang.mesh._TetMesh()
    builder.verts.place({"a": ti.f32, "f": ti.f32})
    model = builder.build(ti.Mesh.generate_meta(_patched_metadata(conn, order, nodes, len(conn))))

    @ti.kernel
    def cached():
        ti.mesh_local(model.verts.a, model.verts.f)
        for c in model.cells:
            for j in range(c.verts.size):
                c.verts[j].f += c.verts[j].a

    with pytest.raises(RuntimeError, match="shared memory per block"):
        cached()


@test_utils.test(arch=ti.cuda)
def test_index_map_larger_than_shared_memory():
    # One patch of 13824 vertices: the index map alone needs 54 KB, without ti.mesh_local.
    conn, order, nodes = _grid("hex", 23)
    assert nodes == 13824
    builder = ti.lang.mesh._TetMesh()
    builder.verts.place({"f": ti.f32})
    model = builder.build(ti.Mesh.generate_meta(_patched_metadata(conn, order, nodes, len(conn))))

    @ti.kernel
    def scatter():
        for c in model.cells:
            for j in range(c.verts.size):
                c.verts[j].f += 1.0

    with pytest.raises(RuntimeError, match="cached also without ti.mesh_local"):
        scatter()
