# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Generated face operations and scalar blocks of ``ti.nw.elements``: one row each (keys in ``_native_table``)."""

_MODULE = "taichi.nw.elements:"
_FACES = (("tri3", 3), ("tri6", 6), ("quad4", 4), ("quad8", 8))


def _row(name, function, inputs, outputs, file, keys, filled=(), **optional):
    """``inputs`` as ``(name, signature)`` and ``keys`` as the key of each operand and result in the fixture."""
    return {
        "name": name,
        "function": _MODULE + function,
        "inputs": tuple((operand, signature, "normal") for operand, signature in inputs),
        "static": (),
        "outputs": outputs,
        "fast_bound": 256,
        "filled": filled,
        "fixture": (file, {operand: keys[operand] for operand, _ in inputs},
                    {result: keys[result] for result, _ in outputs if result in keys}),
        **optional,
    }


def _surface_frame(face, n):
    return _row(f"surface_frame_{face}", "surface_frame", (("X", f"f{n}x3"), ("dN", f"f{n}x2")),
                (("frame", "f3x3"), ("area", "f"), ("status", "i")), "face_elements",
                {"X": f"X_{face}", "dN": f"dN_{face}", "frame": f"frame_{face}", "area": f"area_{face}"},
                filled=("frame",), folds=("dN",))


def _face_jump(function, face, n, operator, outputs, **optional):
    inputs = (("bottom", f"f{n}x3"), ("top", f"f{n}x3"), ("N", f"f{n}"), (operator, "f3x3"))
    keys = {"bottom": f"bottom_{face}", "top": f"top_{face}", "N": f"N_{face}", operator: operator}
    keys.update({result: f"{result}_{face}" for result, signature in outputs if signature != "i"})
    return _row(f"{function}_{face}", function, inputs, outputs, "face_elements", keys, **optional)


def _scalar_block(function, table, signature, n, **optional):
    return _row(f"{function}_{n}", function, ((table, signature), ("weight", "f")), (("block", f"f{n}x{n}"),),
                "scalar_blocks", {table: f"{table}_{n}", "weight": "weight", "block": f"{function}_{n}"}, **optional)


ROWS = (
    *(_surface_frame(face, n) for face, n in _FACES),
    *(_face_jump("face_local_jump", face, n, "R", (("jump", "f3"), ("direction", "f2"), ("status", "i")),
                 folds=("R",)) for face, n in _FACES),
    *(_face_jump("face_tangent_action", face, n, "C", (("force", f"f{n}x3"),)) for face, n in _FACES),
    *(_scalar_block("scalar_mass_block", "N", f"f{n}", n) for n in (4, 8, 10, 20)),
    *(_scalar_block("scalar_diffusion_block", "dN_dX", f"f{n}x3", n) for n in (4, 8, 10)),
    # In the order of the formula 229 values are held at once, 458 registers in f64 where a CUDA
    # thread has 255; block by block 64.
    _scalar_block("scalar_diffusion_block", "dN_dX", "f20x3", 20, order="blocks"),
)
