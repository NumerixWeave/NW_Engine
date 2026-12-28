"""Generate larger benchmark decks alongside the shipped inputs."""
import argparse
from contextlib import contextmanager, redirect_stdout
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory, TemporaryFile

# The NumerixWeave public tree: NW_PUBLIC, or a folder named "public" beside this file.
PUBLIC = Path(os.environ.get("NW_PUBLIC") or Path(__file__).resolve().parent / "public")
FEM = PUBLIC / "examples/fem/demos"
FFT = PUBLIC / "examples/fft/demos"


def edit_config(source, replacements):
    text = source.read_text()
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise ValueError(f"expected exactly one {old!r} in {source}")
        text = text.replace(old, new)
    return text


@contextmanager
def outputs(data, config, text):
    """Stage both files. Hard links publish completed files without overwriting."""
    for path in (data, config):
        if os.path.lexists(path):
            raise FileExistsError(f"output already exists: {path}")
    data.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data.parent) as tmp:
        staged = Path(tmp) / data.name
        draft = Path(tmp) / config.name
        draft.write_text(text)
        yield staged
        os.link(staged, data)
        try:
            os.link(draft, config)
        except OSError:
            data.unlink()
            raise


def fem_report(data, config, elements, nodes, minimum):
    dofs = 3 * nodes
    if dofs < minimum:
        raise ValueError(f"{elements} elements, {nodes} nodes, {dofs} displacement DOFs "
                         f"below minimum {minimum}. Increase the refinement and retry.")
    return dict(file=str(data), config=str(config), elements=elements, nodes=nodes,
                displacement_dofs=dofs)


def fem25(n):
    import meshio
    import numpy as np

    demo = FEM / "25_zhang2023_plate_impact_spall"
    h = 2e-6
    column = runpy.run_path(str(demo / "gen_mesh.py"))["build"](h)
    zs = np.unique(column.points[:, 2])
    data = demo / "meshes" / f"a3_h2um_lat{n}.inp"
    config = demo / f"config_lat{n}.yaml"
    text = edit_config(demo / "config.yaml", {
        "  file: meshes/a3_h2um.inp": f"  file: meshes/{data.name}",
    })
    report = fem_report(data, config, (len(zs) - 1) * n**2, len(zs) * (n + 1)**2, 750_000)
    with outputs(data, config, text) as staged:
        ids = np.arange(report["nodes"]).reshape(len(zs), n + 1, n + 1)
        z, y, x = np.meshgrid(zs, h * np.arange(n + 1), h * np.arange(n + 1), indexing="ij")
        points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        base = ids[:-1, :-1, :-1].reshape(-1, 1)
        row = n + 1
        bottom = np.array([0, 1, row + 1, row])
        cells = base + np.concatenate((bottom, bottom + row**2))
        sets = {
            "flyer": ids[zs < 0], "interface": ids[zs == 0], "target": ids[zs > 0],
            "free_face": ids[-1], "flyer_back": ids[0],
            "x_min": ids[:, :, 0], "x_max": ids[:, :, -1],
            "y_min": ids[:, 0, :], "y_max": ids[:, -1, :],
        }
        mesh = meshio.Mesh(points, [("hexahedron", cells)],
                           point_sets={name: group.ravel() for name, group in sets.items()},
                           cell_sets={"0": [np.arange(len(cells))]})
        meshio.write(staged, mesh, file_format="abaqus")
    return report


def fft06(n):
    import numpy as np

    demo = FFT / "06_woven_fibre_orientation"
    weave = runpy.run_path(str(demo / "make_microstructure.py"))
    size = weave["GRID"][0]
    data = demo / f"microstructure_{n}.npz"
    config = demo / f"config_hill_{n}.yaml"
    text = edit_config(demo / "config_hill.yaml", {
        "  dims: [24, 24, 24]": f"  dims: [{n}, {n}, {n}]",
        "  spacing: 1.0": f"  spacing: {size / n!r}",
        "    path: ./microstructure.npz": f"    path: ./{data.name}",
    })
    with outputs(data, config, text) as staged:
        tow = [max(1, round(weave[key] * n / size))
               for key in ("TOW_WIDTH", "TOW_GAP", "TOW_THICK")]
        phase = weave["make_plain_weave"]((n, n, n), *tow)
        np.savez_compressed(staged, phase=phase)
        def fractions(array):
            return {name: float(np.mean(array == i))
                    for i, name in enumerate(("matrix", "warp", "weft"))}
        with np.load(demo / "microstructure.npz") as shipped:
            reference = fractions(shipped["phase"])
    return dict(file=str(data), config=str(config), voxels=phase.size, nodes=None,
                displacement_dofs=None, fractions=fractions(phase), shipped_24_fractions=reference)


def hex_lattice(k):
    """Trilinear weights with a common integer denominator k**3, x fastest."""
    offsets = ((0, 0), (1, 0), (1, 1), (0, 1))
    corners = [(x, y, z) for z in (0, 1) for x, y in offsets]
    stencils = []
    for z in range(k + 1):
        for y in range(k + 1):
            for x in range(k + 1):
                weights = []
                for index, (i, j, l) in enumerate(corners):
                    w = (x if i else k-x) * (y if j else k-y) * (z if l else k-z)
                    if w:
                        weights.append((index, w))
                stencils.append(weights)
    row = k + 1
    plane = row * row
    quads = [tuple(y * row + x + j * row + i for i, j in offsets)
             for y in range(k) for x in range(k)]
    hexes = [tuple(index + (z + layer) * plane for layer in (0, 1) for index in quad)
             for z in range(k) for quad in quads]
    return stencils, quads, hexes


def centre_jacobian(points):
    """det(dX/dxi) on the [-1,1]^3 reference hex at xi=0."""
    rows = []
    for i in range(3):
        a = points[6][i] - points[0][i]
        b = points[5][i] - points[3][i]
        c = points[2][i] - points[4][i]
        d = points[1][i] - points[7][i]
        rows.append((a+b+c+d, a-b+c-d, a+b-c-d))
    (a,b,c), (d,e,f), (g,h,i) = rows
    return (a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)) / 512


def subdivide_bar(source, staged, k):
    parser = runpy.run_path(str(PUBLIC / "tools/refine_hex_inp.py"))
    parent = parser["parse_inp"](source)
    (hex_type, hexes), = parent.hex_blocks
    (quad_type, quads), = parent.quad_blocks
    elsets = dict(parent.elsets)
    original = {name: set(ids) for name, ids in parent.nsets}
    if parent.other_blocks or set(elsets["0"]) != {eid for eid, _ in hexes}:
        raise ValueError("expected a single volume region 0 covering all HEX8s")
    surfaces = {name: set(elsets[name]) for name in original}
    nodes = parent.nodes.copy()
    boundary = {name: set(ids) for name, ids in original.items()}
    stencils, tiles, bricks = hex_lattice(k)
    shared = {}
    next_node = max(nodes) + 1
    denominator = k**3

    def lattice(corners, stencils):
        nonlocal next_node
        grid = []
        for weights in stencils:
            if len(weights) == 1:
                grid.append(corners[weights[0][0]])
                continue
            # Exact interpolation weights attached to global corner IDs identify
            # an edge/face point even when neighbours number the face in reverse.
            terms = [(corners[index], weight) for index, weight in weights]
            key = None
            if len(terms) < 8:
                key = tuple(sorted(n * (denominator + 1) + w for n, w in terms))
                if key in shared:
                    grid.append(shared[key])
                    continue
            xyz = [0., 0., 0.]
            for n, w in terms:
                x, y, z = parent.nodes[n]
                xyz[0] += w*x
                xyz[1] += w*y
                xyz[2] += w*z
            nodes[next_node] = tuple(v / denominator for v in xyz)
            if key is not None:
                shared[key] = next_node
            grid.append(next_node)
            next_node += 1
        return grid

    starts = {}
    eid = 0
    min_det = math.inf
    invalid = 0
    with TemporaryFile(mode="w+") as connectivity:
        for cell_type, parents, pattern in ((quad_type, quads, tiles), (hex_type, hexes, bricks)):
            is_quad = cell_type == quad_type
            local = stencils[:(k+1)**2] if is_quad else stencils
            connectivity.write(f"*ELEMENT, TYPE={cell_type}\n")
            for old_id, corners in parents:
                grid = lattice(corners, local)
                starts[old_id] = eid + 1
                if is_quad:
                    for name, members in original.items():
                        on_face = all(n in members for n in corners)
                        if on_face != (old_id in surfaces[name]):
                            raise ValueError(f"boundary sets disagree on {name}, quad {old_id}")
                        if on_face:
                            boundary[name].update(grid)
                for offsets in pattern:
                    child = [grid[i] for i in offsets]
                    eid += 1
                    if not is_quad:
                        det = centre_jacobian([nodes[i] for i in child])
                        min_det = min(min_det, det)
                        if not math.isfinite(det) or det <= 0:
                            invalid += 1
                    connectivity.write(f"{eid}," + ",".join(map(str, child)) + "\n")

        result = dict(elements=len(hexes)*k**3, nodes=len(nodes), displacement_dofs=3*len(nodes),
                      boundary_nodes_shipped={n: len(v) for n, v in original.items()},
                      boundary_nodes_new={n: len(v) for n, v in boundary.items()},
                      min_centre_jacobian=min_det, invalid_centre_jacobians=invalid)
        if invalid or result["displacement_dofs"] < 2_000_000:
            result["error"] = "invalid centre Jacobian or fewer than 2,000,000 displacement DOFs"
            raise BarValidationError(result)

        with staged.open("w") as out:
            out.write("*HEADING\nSubdivided quarter round bar\n*NODE\n")
            for nid, (x, y, z) in nodes.items():
                out.write(f"{nid},{x:.17g},{y:.17g},{z:.17g}\n")
            connectivity.seek(0)
            shutil.copyfileobj(connectivity, out)
            for name, old_ids in parent.elsets:
                width = k**3 if name == "0" else k**2
                out.write(f"*ELSET, ELSET={name}\n")
                for old_id in old_ids:
                    first = starts[old_id]
                    write_ids(out, range(first, first + width))
            for name, members in boundary.items():
                out.write(f"*NSET, NSET={name}\n")
                write_ids(out, sorted(members))
    return result


def write_ids(out, ids):
    for start in range(0, len(ids), 16):
        out.write(",".join(map(str, ids[start:start+16])) + "\n")


class BarValidationError(ValueError):
    pass


def fem04b(k):
    demo = FEM / "04b_gtn_round_bar_quasistatic"
    source = FEM / "04_gtn_round_bar/meshes/round_bar_quarter.inp"
    data = demo / f"meshes/round_bar_quarter_k{k}.inp"
    config = demo / f"config_k{k}.yaml"
    text = edit_config(demo / "config.yaml", {
        "  file: meshes/round_bar_quarter.inp": f"  file: meshes/{data.name}",
    })
    report = dict(file=str(data), config=str(config))
    try:
        with outputs(data, config, text) as staged:
            report.update(subdivide_bar(source, staged, k))
    except BarValidationError as exc:
        report.update(exc.args[0])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="case", required=True)
    commands.add_parser("fem25").add_argument("--lateral", dest="size", type=int, default=20)
    commands.add_parser("fft06").add_argument("--n", dest="size", type=int, default=128)
    commands.add_parser("fem04b").add_argument("--k", dest="size", type=int, default=3)
    args = parser.parse_args()
    function = {"fem25": fem25, "fft06": fft06, "fem04b": fem04b}[args.case]
    size = args.size
    if not math.isfinite(size) or size <= 0:
        parser.error("size or scale must be positive and finite")
    try:
        with redirect_stdout(sys.stderr):
            report = function(size)
    except (ValueError, OSError, ImportError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(report))
    return int("error" in report)


if __name__ == "__main__":
    sys.exit(main())
