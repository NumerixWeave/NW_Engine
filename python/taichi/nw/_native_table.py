# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Operations whose native body is generated from their Python formula, and which form a kernel takes.

This module and the files it reads are data: they import no Taichi, so the
generator, the tests and the benchmark read them without loading it.

The rows are in ``_native_rows_<module>.py``, one file per module of
``ti.nw`` and one tuple ``ROWS`` in each; ``_native_order.py`` lists the names
in the order of their operation ids. ``GENERATED`` holds the rows in that
order. A row has:

* ``name``: the native operation, also the name of its row in the benchmark.
* ``function``: ``module:function`` of the Python formula. Called with its
  operands by name, the compile-time keywords and ``native=False`` it builds
  the inline form; with ``native=True`` it inserts the native statement. It
  returns a tuple of the results, or the result itself when there is one. The
  generator records the inline form of this function and writes the native
  body from it, and refuses a row whose function inserts another operation.
* ``inputs``: ``(parameter, signature, test data)`` per operand. A signature
  is ``f`` for a scalar of the element type or ``f`` and a shape (``f3``,
  ``f3x3``, ``f9x9``). Test data is ``near_identity`` (the identity plus
  entries of magnitude up to 0.2), ``normal``, ``symmetric`` (the symmetric
  part of a normal square matrix), ``near_tetrahedron`` (n x 3:
  the unit tetrahedron in nodes 0 to 3, the others at node 0, plus entries of
  magnitude up to 0.1; as coordinates and as shape gradients together it is
  a map of positive determinant), ``tolerance`` (up to 0.001),
  ``positive`` (0.5 plus the magnitude of a normal number: a floor, a weight)
  or ``fraction`` (between 0.02 and 0.1). The signature ``i`` is an i32
  scalar with the test data ``status``: zero, and one as its failure. It
  is a status the function compares, as that of a decomposition; the first
  operand is of the element type.
* ``static``: ``(keyword, (value of bit 0, value of bit 1))`` per compile-time
  keyword. Each takes one bit of an i32 flags operand, in this order, which
  the native statement receives after the operands.
* ``outputs``: ``(name, signature)`` per result; ``i`` is an i32 scalar.
* ``fast_bound``: with ``fast_math`` the two forms agree, in every result
  entry, within this many units of rounding of the sum of the magnitudes of
  the terms the entry is made of. Without it they agree bit for bit, except
  in f32 on CUDA for a target from sm_100 on: there they agree to a few such
  units, because the compiler packs pairs of f32 operations differently in
  the two forms (see ``nw_tensor_ops.h``).
* ``filled``: the results that hold a failure fill wherever a status is not
  zero; there the two forms agree bit for bit under every math setting.
* ``fixture``: ``(file, {parameter: key}, {result: key})``, the oracle
  fixtures of the tests, where each operand is found in a case and where the
  expected value of a result is. The file is named relative to the mechanics
  fixtures. A key is a name in the case, or for an operand its position in
  the list ``inputs`` of the case; the key ``None`` of a result is the whole
  ``expected`` of the case. A fourth element ``{key: value}`` takes only the
  cases of the file that have these values, where one file holds cases of
  several shapes.

Optional keys:

* ``fixed``: ``(keyword, value)`` per compile-time keyword that has one value
  in this row (a str, a bool or an int). A function whose keyword changes the
  arithmetic or the operands has one row, one body and one operation per
  value; ``static`` puts all the values into one body, which a call computes
  before it chooses.
* ``fast_reference``: what ``fast_bound`` is relative to. ``"terms"``
  (default) is the sum of the magnitudes of the terms of each entry.
  ``"operands"`` is the largest magnitude of an operand entry of the point,
  for an operation that iterates: its terms cancel again in every step, so
  their magnitudes grow without bound while its error stays a multiple of
  the rounding of its operands.
* ``fast_unit``: with ``"operands"``, the results whose entries are of
  unit size whatever the operands are (a rotation): ``fast_bound`` is
  relative to one for them.
* ``points``: further test points, each ``{parameter: values}`` with the
  entries of the operand in row order (a number for a scalar); an operand
  that is not named has its value of the first regular point. They are for
  what the random data does not reach (two close roots). The two forms are
  compared on them as on the regular points.
* ``precise_points``: the same, compared without ``fast_math`` only: points
  at which a function leaves the finite numbers or the normal range, where
  ``fast_math`` promises nothing.
* ``fast_free``: the results that are compared only where the same bits are
  asked for (eigenvectors: with close roots a reordered sum chooses another basis).
* ``fast_invariant``: required with ``fast_free``. ``(kind, {"f32": bound,
  "f64": bound})``: what each form is held to instead elsewhere, at
  every point with finite operands and a zero status, in units of rounding.
  ``"eigen"`` (results ``evals``, ``evecs``): ``A V - V L`` relative to the
  largest entry of ``A``, and ``V^T V - I``. ``"singular"`` (``U``, ``s``,
  ``V``): ``U S V^T - F`` relative to the largest entry of ``F``, and the
  orthogonality of ``U`` and ``V``. ``"exponential"`` (``out``): the
  difference from the exponential of the symmetric operand computed in f64,
  relative to its largest entry times ``max(1, |A|)``.
* ``zero_sign``: the results in which a zero may have either sign in the two
  forms (the maximum or minimum of zeros of opposite sign).
* ``cpu``: ``"inline"`` or ``"call"``, what the engine does with the body on
  the CPU backends by default. Without the key a body of at most
  ``CPU_INLINE_OPERATIONS`` arithmetic operations is inlined and a larger one
  is a call. On CUDA every generated body is inlined.
* ``folds``: the operands of which a non-finite entry can reach a status only
  through ``x - x`` or a product with zero. With ``fast_math`` Taichi drops
  such a term from the inline form and the body keeps it, so the inline form
  may miss the failure that the body reports. Without the key the statuses of
  the two forms are the same under every math setting.
* ``routes``: ``{(backend, dtype): form}`` or ``{(backend, dtype, device):
  form}`` with ``"*"`` for any dtype, the form ``native="auto"`` takes:
  ``"native"`` or ``"inline"``. The device is the text of the environment
  variable ``TI_NW_DEVICE`` and a key with it is looked up first. A missing
  key is the inline form. One measured cell changes one line of the row.

``ROUTES`` holds the routes of all rows as ``{(name,) + key: form}``.
"""

import os as _os
import runpy as _runpy

# Largest number of + - * / of a body that is inlined on the CPU by default.
# Measured on an arm64 CPU: a body of 42 operations costs 1.1 to 1.7 times the
# inline form as a call and nothing inlined; one of 934 is within 0.97 to 1.12
# either way and compiles in half the time in f32 only as a call.
CPU_INLINE_OPERATIONS = 200

_HERE = _os.path.dirname(_os.path.abspath(__file__))


def _load():
    rows = {}
    for file in sorted(_os.listdir(_HERE)):
        if file.startswith("_native_rows_") and file.endswith(".py"):
            for entry in _runpy.run_path(_os.path.join(_HERE, file))["ROWS"]:
                if entry["name"] in rows:
                    raise ValueError(f"two rows are named {entry['name']}")
                rows[entry["name"]] = entry
    order = _runpy.run_path(_os.path.join(_HERE, "_native_order.py"))["ORDER"]
    if len(set(order)) != len(order) or set(order) != set(rows):
        different = sorted(set(order) ^ set(rows)) or sorted(name for name in order if order.count(name) > 1)
        raise ValueError(f"_native_order.py and the rows of _native_rows_*.py differ in {different}")
    return tuple(rows[name] for name in order)


GENERATED = _load()
ROUTES = {(entry["name"],) + tuple(key): form for entry in GENERATED for key, form in entry.get("routes", {}).items()}


def canonical(value, choices):
    """Use the matching literal so subclass formatting cannot change an operation name."""
    return choices[choices.index(value)]


def row(name):
    """The row of ``GENERATED`` named ``name``."""
    for entry in GENERATED:
        if entry["name"] == name:
            return entry
    raise KeyError(name)


def shape(signature):
    """Shape of a signature: ``f3x3`` -> ``(3, 3)``, ``f`` and ``i`` -> ``()``."""
    return tuple(int(n) for n in signature[1:].split("x")) if signature[1:] else ()


def flags(entry, static):
    """The flags operand for the values ``static`` of the compile-time keywords of ``entry``."""
    value = 0
    for bit, (keyword, choices) in enumerate(entry["static"]):
        value |= choices.index(static[keyword]) << bit
    return value


def variants(entry):
    """Every combination of the compile-time keywords of ``entry``, in the order of its flags."""
    out = []
    for value in range(1 << len(entry["static"])):
        out.append({keyword: choices[value >> bit & 1] for bit, (keyword, choices) in enumerate(entry["static"])})
    return out


def call(entry, formula, operands, native, static):
    """The results, as a tuple, of ``formula`` (the function of ``entry``) on ``operands`` in the
    order of the row, for the values ``static`` of its compile-time keywords."""
    named = {name: value for (name, _, _), value in zip(entry["inputs"], operands)}
    results = formula(**named, **dict(entry.get("fixed", ())), **static, native=native)
    return results if isinstance(results, tuple) else (results,)


def route(name, backend, dtype, device=""):
    """``"native"`` or ``"inline"`` for an operation on a backend (``x64``, ``arm64``, ``cuda``),
    a dtype (``f32``, ``f64``) and a device."""
    keys = [(name, backend, dtype), (name, backend, "*")]
    if device:
        keys = [(name, backend, dtype, device), (name, backend, "*", device)] + keys
    for key in keys:
        if key in ROUTES:
            return ROUTES[key]
    return "inline"
