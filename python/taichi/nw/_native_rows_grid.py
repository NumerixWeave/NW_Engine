# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Generated operations of ``ti.nw.grid``: one row each (keys in ``_native_table``)."""


def _row(name, module, function, inputs, outputs, filled=(), **fixed):
    """The row of one grid dimension and one set of operands of ``function``. Its fixture keys
    are the operand and result names behind the name of the row."""
    return {
        "name": name,
        "function": f"taichi.nw.{module}:{function}",
        "inputs": inputs,
        "static": (),
        "fixed": tuple(fixed.items()),
        "outputs": outputs,
        "fast_bound": 256,
        "filled": filled,
        "fixture": ("native_grid", {key: f"{name}.{key}" for key, _, _ in inputs},
                    {key: f"{name}.{key}" for key, signature in outputs if signature != "i"}),
    }


def _complex(name, signature):
    return (name + "_re", signature, "normal"), (name + "_im", signature, "normal")


def _parts(name, signature):
    return (name + "_re", signature), (name + "_im", signature)


def _gradient(kind, x, g, dim):
    return _row(f"gradient_mode_{kind}_{dim}d", "_grid_spectral", "gradient_mode",
                _complex("x", x) + _complex("d", f"f{dim}"), _parts("g", g))


def _adjoint(kind, f, y, dim):
    return _row(f"gradient_adjoint_mode_{kind}_{dim}d", "_grid_spectral", "gradient_adjoint_mode",
                _complex("f", f) + _complex("d", f"f{dim}"), _parts("y", y))


def _projection(function, dim):
    square = f"f{dim}x{dim}"
    return _row(f"{function}_{dim}d", "_grid_spectral", function,
                _complex("B", square) + _complex("d", f"f{dim}") + (("r", "f", "normal"),), _parts("T", square))


def _green(dim, floor):
    square = f"f{dim}x{dim}"
    constants = tuple((name, "f", "positive") for name in ("lam", "mu") + ("floor",) * floor)
    return _row(f"isotropic_green_mode_{dim}d" + "_floor" * floor, "_grid_green", "isotropic_green_mode",
                _complex("B", square) + _complex("d", f"f{dim}") + constants,
                _parts("T", square) + (("status", "i"),), filled=("T_re", "T_im"))


def _diffusion(scheme, dim, h="f"):
    patch = f"f{3**dim}"
    return _row(f"diffusion_row_{scheme}_{dim}d" + "_per_axis" * (h != "f"), "grid", "diffusion_row",
                (("D", patch, "normal"), ("u", patch, "normal"), ("h", h, "positive")),
                (("value", "f"), ("status", "i")), scheme=scheme)


ROWS = (
    *(row for dim in (2, 3) for row in (
        _gradient("scalar", "f", f"f{dim}", dim),
        _gradient("vector", f"f{dim}", f"f{dim}x{dim}", dim),
        _adjoint("vector", f"f{dim}", "f", dim),
        _adjoint("matrix", f"f{dim}x{dim}", f"f{dim}", dim),
        _projection("project_gradient_mode", dim),
        _projection("project_sym_gradient_mode", dim),
    )),
    # In one dimension the two schemes are one row; "isotropic" takes one spacing only.
    *(_diffusion("compact", dim) for dim in (1, 2, 3)),
    *(_diffusion("compact", dim, f"f{dim}") for dim in (2, 3)),
    *(_diffusion("isotropic", dim) for dim in (2, 3)),
    *(_green(dim, floor) for dim in (2, 3) for floor in (False, True)),
)
