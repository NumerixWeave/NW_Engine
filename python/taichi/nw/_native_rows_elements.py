# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Generated operations of ``ti.nw.elements``: one row each (keys in ``_native_table``)."""

_MODULE = "taichi.nw.elements:"


def _row(name, function, inputs, output, answer, operands, file="stiffness_columns", **fixed):
    """The row of one arithmetic of ``function``: one storage, with F or without."""
    return {
        "name": name,
        "function": _MODULE + function,
        "inputs": inputs,
        "static": (),
        "fixed": tuple(fixed.items()),
        "outputs": (output,),
        "fast_bound": 256,
        "filled": (),
        "fixture": (file, operands, {output[0]: answer}),
    }


_F = ("F", "f3x3", "near_identity")
_A, _B, _W = [(name, signature, "normal") for name, signature in (("grad_a", "f3"), ("grad_b", "f3"), ("weight", "f"))]
_C, _K = ("C", "f6x6", "normal"), ("K", "f3x3", "normal")


_STORAGES = ("mandel", "voigt", "voigt_gamma")


def _stiffness_block(storage, accumulate=False):
    keys = {"grad_a": "grad_a", "grad_b": "grad_b", "C": storage, "weight": "weight"}
    if accumulate:
        return _row(f"stiffness_block_accumulate_{storage}", "stiffness_block_accumulate", (_K, _A, _B, _C, _W),
                    ("total", "f3x3"), "total", {"K": "K", **keys}, storage=storage)
    return _row(f"stiffness_block_{storage}", "stiffness_block", (_A, _B, _C, _W), ("block", "f3x3"), "block", keys,
                storage=storage)


def _stiffness_column(storage, with_F):
    keys = {"grad_b": "grad_b", "C": storage, "weight": "weight", **({"F": "F"} if with_F else {})}
    return _row(f"stiffness_column_{storage}" + "_with_F" * with_F, "stiffness_column",
                (_B, _C, _W) + (_F,) * with_F, ("column", "f6x3"), "column_with_F" if with_F else "column", keys,
                storage=storage)


def _stiffness_from_column(with_F, accumulate):
    function = "stiffness_block_accumulate_from_column" if accumulate else "stiffness_block_from_column"
    output = ("total", "f3x3") if accumulate else ("block", "f3x3")
    keys = {"grad_a": "grad_a", "H": "H_with_F" if with_F else "H", **({"F": "F"} if with_F else {})}
    if accumulate:
        keys = {"K": "K", **keys}
    return _row(function + "_with_F" * with_F, function,
                (_K,) * accumulate + (_A, ("H", "f6x3", "normal")) + (_F,) * with_F, output,
                output[0] + "_with_F" * with_F, keys)


def _pk1_stiffness_column(storage, signature):
    keys = {"grad_b": "grad_b", "A": storage, "weight": "weight"}
    return _row(f"pk1_stiffness_column_{storage}", "pk1_stiffness_column", (_B, ("A", signature, "normal"), _W),
                ("column", "f9x3"), "pk1_column", keys, storage=storage)


def _pk1_stiffness_block(storage, signature, accumulate):
    function = "pk1_stiffness_block_accumulate" if accumulate else "pk1_stiffness_block"
    keys = {"grad_a": "grad_a", "grad_b": "grad_b", "A": storage, "weight": "weight"}
    if accumulate:
        keys = {"K": "K", **keys}
    output = "total" if accumulate else "block"
    return _row(f"{function}_{storage}", function, (_K,) * accumulate + (_A, _B, ("A", signature, "normal"), _W),
                (output, "f3x3"), "pk1_" + output, keys, storage=storage)


def _nodal(function, n):
    # An operation on the n nodes of an element at one point: 3 components in 3 dimensions.
    operands = {
        "V_el": (f"f{n}x3", f"values_{n}"),
        "f_el": (f"f{n}x3", f"values_{n}"),
        "P": ("f3x3", "stress"),
        "dN_dX": (f"f{n}x3", f"dN_dX_{n}"),
        "dN_dxi": (f"f{n}x3", f"dN_dxi_{n}"),
        "Jinv": ("f3x3", f"Jinv_{n}"),
        "dV": ("f", f"volume_{n}"),
    }
    names = {
        "element_gather_grad": ("V_el", "dN_dX"),
        "element_force_accumulate": ("f_el", "P", "dN_dX", "dV"),
        "element_pullback_grad": ("V_el", "dN_dxi", "Jinv"),
        "element_pullback_force": ("f_el", "P", "dN_dxi", "Jinv", "dV"),
    }[function]
    output = ("grad", "f3x3") if "V_el" in names else ("force", f"f{n}x3")
    return _row(f"{function}_{n}", function, tuple((name, operands[name][0], "normal") for name in names), output,
                f"{output[0]}_{n}", {name: operands[name][1] for name in names}, file="element_points")


def _element_map(function, n):
    # detJ, the inverse or the physical gradients, and the status of the map of n nodes at one point.
    inverse = function == "element_pullback_map"
    return {
        "name": f"{function}_{n}",
        "function": _MODULE + function,
        "inputs": (("X_el", f"f{n}x3", "near_tetrahedron"), ("dN_dxi", f"f{n}x3", "near_tetrahedron"),
                   ("rtol", "f", "tolerance")),
        "static": (),
        "outputs": (("detJ", "f"), ("Jinv", "f3x3") if inverse else ("dN_dX", f"f{n}x3"), ("status", "i")),
        "fast_bound": 256,
        # Not "filled": an inverted map has a status and valid results.
        "filled": (),
        "fixture": (
            "element_maps",
            {"X_el": f"X_{n}", "dN_dxi": f"dN_dxi_{n}", "rtol": "rtol"},
            {"detJ": "det", "status": "status", **({"Jinv": "Jinv"} if inverse else {"dN_dX": f"dN_dX_{n}"})},
        ),
    }


def _cfl_point(fractions, n):
    # The sums of element_cfl_length after one more point, and the status of the map.
    return {
        "name": f"element_cfl_point{'_fractions' * fractions}_{n}",
        "function": "taichi.nw._elem_cfl:cfl_point",
        "inputs": (("X_el", f"f{n}x3", "near_tetrahedron"), ("dN_dxi", f"f{n}x3", "near_tetrahedron"),
                   ("weight", "f", "normal"), ("rtol", "f", "tolerance"), ("volume", "f", "normal"),
                   ("energy", "f", "normal"), *((("reciprocal", f"f{n}", "normal"),) if fractions else ())),
        "static": (),
        "outputs": (("volume_sum", "f"), ("energy_sum", "f"), ("status", "i")),
        "fast_bound": 256,
        "filled": (),
        "fixture": (
            "element_maps",
            {"X_el": f"X_{n}", "dN_dxi": f"dN_dxi_{n}", "weight": "weight", "rtol": "rtol", "volume": "volume",
             "energy": "energy", **({"reciprocal": f"reciprocal_{n}"} if fractions else {})},
            {"volume_sum": "volume_sum", "status": "status",
             "energy_sum": f"energy_{'fractions' if fractions else 'equal'}_{n}"},
        ),
    }


def _fbar(step, n):
    # The two steps of a point of fbar_dilatation after the map.
    U, D = [(name, f"f{n}x3", "near_tetrahedron") for name in ("U", "dN_dxi")]
    Jinv = ("Jinv", "f3x3", "near_identity")
    keys = {"dN_dxi": f"dN_dxi_{n}", "Jinv": f"Jinv_{n}"}
    if step == "deformation":
        inputs, outputs = (U, D, Jinv), (("adj", "f3x3"), ("J", "f"))
        keys, answers = {"U": f"values_{n}", **keys}, {"adj": f"adj_{n}", "J": f"J_{n}"}
    else:
        inputs = (D, Jinv, ("adj", "f3x3", "normal"), ("weight", "f", "normal"))
        outputs = (("increment", f"f{n}x3"),)
        keys = {**keys, "adj": "stress", "weight": f"volume_{n}"}
        answers = {"increment": f"dilatation_{n}"}
    return {
        "name": f"fbar_{step}_{n}",
        "function": f"taichi.nw._elem_fbar:fbar_{step}",
        "inputs": inputs,
        "static": (),
        "outputs": outputs,
        "fast_bound": 256,
        "filled": (),
        "fixture": ("element_points", keys, answers),
    }


ROWS = (
    *(_stiffness_column(storage, with_F) for storage in _STORAGES for with_F in (False, True)),
    *(_stiffness_block(storage) for storage in _STORAGES),
    *(_stiffness_from_column(with_F, accumulate=True) for with_F in (False, True)),
    _pk1_stiffness_column("flat81", "f81"),
    _pk1_stiffness_column("t4", "f9x9"),
    _row("pk1_stiffness_block_accumulate_from_column", "pk1_stiffness_block_accumulate_from_column",
         (_K, _A, ("H", "f9x3", "normal")), ("total", "f3x3"), "pk1_total",
         {"K": "K", "grad_a": "grad_a", "H": "pk1_H"}),
    *(_stiffness_block(storage, accumulate=True) for storage in _STORAGES),
    *(_stiffness_from_column(with_F, accumulate=False) for with_F in (False, True)),
    *(_pk1_stiffness_block(storage, signature, accumulate)
      for accumulate in (False, True) for storage, signature in (("flat81", "f81"), ("t4", "f9x9"))),
    _row("pk1_stiffness_block_from_column", "pk1_stiffness_block_from_column", (_A, ("H", "f9x3", "normal")),
         ("block", "f3x3"), "pk1_block", {"grad_a": "grad_a", "H": "pk1_H"}),
    _row("geometric_stiffness_block", "geometric_stiffness_block", (_A, _B, ("sigma", "f3x3", "normal"), _W),
         ("block", "f3x3"), "geometric",
         {"grad_a": "grad_a", "grad_b": "grad_b", "sigma": "sigma", "weight": "weight"}),
    *(_nodal(function, n)
      for function in ("element_gather_grad", "element_pullback_grad", "element_force_accumulate",
                       "element_pullback_force")
      for n in (4, 8, 10, 20)),
    *(_element_map(function, n) for function in ("isoparametric_map", "element_pullback_map") for n in (4, 8, 10, 20)),
    *(_cfl_point(fractions, n) for fractions in (False, True) for n in (4, 8, 10, 20)),
    *(_fbar(step, n) for step in ("deformation", "gradient") for n in (4, 8, 10, 20)),
)
