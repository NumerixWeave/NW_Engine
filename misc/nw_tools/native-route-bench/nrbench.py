#!/usr/bin/env python3
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Native route against inline form: paired, randomised timing of ti.nw operations.

    nrbench.py run --arch cuda --dtype f64 --out results/cuda-f64.jsonl
    nrbench.py run ... --dry-run
    nrbench.py table results/cuda-f64.jsonl

``run`` times every cell (row, call sites, points, fast math, evaluations per
point) in ``--rounds`` rounds, a number fixed before the run. A round runs each
path of the cell once, each in a fresh process, in an order drawn at random
for that round. One run writes one file. ``table`` compares two paths of a
cell round by round, inside one run only. See README.md for the rows, the
phases and the rule.

Every operation of ``taichi/nw/_native_table.py`` has a row ``gen:<name>``
made from its row there: a new generated operation needs no code here.
"""

import argparse
import importlib.util
import itertools
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path



def _module_from_file(name, *parts):
    """A module of the source tree, read as a file: the driver never imports Taichi."""
    path = Path(__file__).resolve().parents[3].joinpath(*parts)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TABLE = _module_from_file("nw_native_table", "python", "taichi", "nw", "_native_table.py")
# Rows made from the table: "gen:<operation>" -> its row there.
GENERATED = {"gen:" + entry["name"]: entry for entry in TABLE.GENERATED}
# Element assembly loops: "assembly-<tangent>-<element>" -> (tangent, nodes, quadrature points).
ELEMENTS = {"tet4": (4, 1), "hex8": (8, 8), "tet10": (10, 4), "hex20": (20, 8)}
LOOPS = {f"assembly-{tangent}-{name}": (tangent, *size)
         for tangent in ("pk2", "pk1") for name, size in ELEMENTS.items()}
# The same matrices in two passes: "split-<tangent>-<element>" (see _build_split).
SPLITS = {f"split-{tangent}-{name}": (tangent, *ELEMENTS[name])
          for tangent in ("pk2", "pk1") for name in ("hex8", "hex20")}
LOOPS.update(SPLITS)
# Bytes of the gradients and columns one pass of a split row stores.
SPLIT_WORKSPACE_BYTES = 40_000_000
ROWS = ("inverse3", "inverse3-consumer", "pullback", "null") + tuple(LOOPS) + tuple(GENERATED)
NATIVE_PATHS = {"native": "default", "native-inline": "inline", "native-outline": "outline"}
PATHS = {
    "inverse3": ("native", "native-inline", "native-outline", "op", "reference", "copy"),
    "inverse3-consumer": ("native", "native-inline", "native-outline", "op", "reference", "copy"),
    "pullback": ("native", "native-inline", "native-outline", "op", "reference", "copy"),
    "null": ("op",),
    **{row: ("native", "op", "reference", "copy") for row in LOOPS},
    # The element loops also with the other way to read a gradient row (see _build_loop).
    **{row: ("native", "op", "op-inplace", "reference", "copy") for row in LOOPS if row.startswith("assembly-pk2")},
    **{row: ("native", "op", "op-inplace", "reference", "reference-copied", "copy")
       for row in LOOPS if row.startswith("assembly-pk1")},
    **{row: ("native", "native-inline", "native-outline", "op", "copy") for row in GENERATED},
}
# One point in FAILURE_PERIOD has a singular matrix, in the inverse rows.
FAILURE_PERIOD = 64
STATUS_SINGULAR = 19
# Points generated and validated at a time: bounds the float64 temporaries of the check.
CHUNK = 8192
# The same for the elements of an assembly row, whose matrix has up to 3,600 entries.
ELEMENT_CHUNK = 256
# Values per point and site: (inputs, outputs without the i32 status, largest field).
VALUES = {"inverse3": (9, 10, 9), "inverse3-consumer": (9, 10, 9), "pullback": (99, 90, 81), "null": (9, 9, 9)}


def _count(signature):
    return math.prod(TABLE.shape(signature))


for _row, _entry in GENERATED.items():
    _in = [_count(signature) for _, signature, _ in _entry["inputs"]]
    _out = [_count(signature) for _, signature in _entry["outputs"] if signature != "i"]
    VALUES[_row] = (sum(_in), sum(_out), max(_in + _out))
# A compile-time gain requires an upper ratio bound below 1 − COMPILE_GAIN.
COMPILE_GAIN = 0.10

# Two-sided 95% quantiles of Student's t for 1 to 30 degrees of freedom.
_T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


class ValidationError(Exception):
    """The outputs of a process are not those of its row."""


def paired_ratio(numerator, denominator, margin, gain=None):
    """Geometric mean of the per-round ratios, its 95% interval and the verdict.

    ``numerator[r]`` and ``denominator[r]`` are the two measurements of round
    ``r``. The interval uses Student's t on log ratios through 30 degrees of freedom and a
    normal approximation above that. Fix the number of rounds before the run. Verdict:
    ``"slower"`` when the
    whole interval is above ``1 + margin``, ``"faster"`` when it is below
    ``1 - margin``, ``"neutral"`` when it lies inside the two, ``"undecided"``
    otherwise. Fewer than three rounds are ``"undecided"``. So is any sample
    that is not a positive finite number: such a round is not dropped, since
    dropping it would select the rounds by their outcome; ``reason`` says so.
    With ``gain``, ``gain_claimed`` is True only when the whole interval is
    below ``1 - gain``.
    """
    if len(numerator) != len(denominator):
        raise ValueError("the two paths have different numbers of rounds")
    n = len(numerator)
    result = {"rounds": n, "ratio": None, "low": None, "high": None, "verdict": "undecided", "reason": "",
              "gain_claimed": False}
    samples = list(numerator) + list(denominator)
    if n == 0:
        result["reason"] = "no rounds"
        return result
    if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in samples):
        result["reason"] = "a sample is not a positive finite number"
        return result
    logs = [math.log(a / b) for a, b in zip(numerator, denominator)]
    mean = statistics.fmean(logs)
    result["ratio"] = math.exp(mean)
    if n < 3:
        result["reason"] = "fewer than three rounds"
        return result
    half = (_T95[n - 2] if n - 1 <= len(_T95) else 1.96) * statistics.stdev(logs) / math.sqrt(n)
    low, high = math.exp(mean - half), math.exp(mean + half)
    if low > 1 + margin:
        verdict = "slower"
    elif high < 1 - margin:
        verdict = "faster"
    elif low >= 1 - margin and high <= 1 + margin:
        verdict = "neutral"
    else:
        verdict = "undecided"
        result["reason"] = "the interval crosses a limit"
    result.update(low=low, high=high, verdict=verdict, gain_claimed=gain is not None and high < 1 - gain)
    return result


def traffic_and_growth(medians, path, points, reuse):
    """Two figures that say what bounds a cell, from warm medians ``{(path, points, reuse): seconds}``.

    ``copy/op``: the time of the kernel that only moves the data of the cell
    over the time of the inline form; near 1 the cell measures memory traffic
    and the launch, not the operation. ``growth``: the time of ``path`` at the
    largest ``reuse`` of the run over its time at the smallest, with the two
    values; equal to their ratio when the time is all arithmetic, 1 when the
    arithmetic does not show. Either is None when the run lacks the cells.
    """
    copy, op = medians.get(("copy", points, reuse)), medians.get(("op", points, reuse))
    traffic = copy / op if copy and op else None
    reuses = sorted(r for name, n, r in medians if name == path and n == points)
    growth = None
    if len(reuses) > 1 and medians[(path, points, reuses[0])] > 0:
        growth = (medians[(path, points, reuses[-1])] / medians[(path, points, reuses[0])], reuses[0], reuses[-1])
    return traffic, growth


def memory_estimate(row, points, sites, dtype):
    """``(device bytes, host bytes)`` one process of the cell needs, estimated.

    Device: the input and output fields. Host: the inputs, the outputs read
    back, one transient copy of the largest field while it is filled or read,
    and the float64 temporaries of one validation chunk.
    """
    item = 4 if dtype == "f32" else 8
    if row in LOOPS:
        shapes, elements = _loop_shapes(row, points), points // LOOPS[row][2]
        entries = [math.prod(shape) for shape in shapes.values()] + [elements * (3 * LOOPS[row][1]) ** 2]
        device = sum(entries) * item
        if row in SPLITS:
            _, nodes, per_element = LOOPS[row]
            device += _split_elements(row, elements, item) * per_element * nodes * 30 * item
        return device, device + max(entries) * item + 4 * sum(entries) // max(elements, 1) * ELEMENT_CHUNK * 8
    inputs, outputs, largest = VALUES[row]
    cells = points * sites
    # A native path of a generated row also holds the fields of its inline twin.
    copies = 2 if row in GENERATED else 1
    device = copies * cells * ((inputs + outputs) * item + 4)
    host = device + cells * largest * item + 16 * CHUNK * sites * (inputs + outputs) * 8
    return device, host


# ---- element assembly loops ----


def _loop_shapes(row, points):
    """Shapes of the inputs of an assembly row for ``points`` quadrature points, the elements first."""
    tangent, nodes, per_element = LOOPS[row]
    elements = points // per_element
    shapes = {"grad": (elements, per_element, nodes, 3), "weight": (elements, per_element)}
    if row in SPLITS and tangent == "pk2":
        shapes["S"] = (elements, per_element, 3, 3)
    if tangent == "pk2":
        return {**shapes, "C": (elements, per_element, 6, 6), "U": (elements, nodes, 3)}
    return {**shapes, "A": (elements, per_element, 81)}


def _split_elements(row, elements, item):
    """Elements per pass of a split row: the largest power of two whose gradients (3 values per
    point and node) and columns (27) fit SPLIT_WORKSPACE_BYTES, at most the elements there are."""
    _, nodes, per_element = LOOPS[row]
    fit = max(1, SPLIT_WORKSPACE_BYTES // (per_element * nodes * 30 * item))
    return max(1, min(1 << (fit.bit_length() - 1), elements))


def _loop_inputs(row, points, dtype, np):
    """Regular random operands: weights in 0.5 to 1.5, small displacements, a symmetric stress,
    tangents without symmetry."""
    data = {key: np.empty(shape, dtype) for key, shape in _loop_shapes(row, points).items()}
    for index, start in enumerate(range(0, len(data["grad"]), ELEMENT_CHUNK)):
        rng = np.random.default_rng([2663, index])
        for key, value in data.items():
            part = value[start:start + ELEMENT_CHUNK]
            part[...] = rng.uniform(0.5, 1.5, part.shape) if key == "weight" else rng.standard_normal(part.shape)
            if key == "U":
                part *= 0.05
            if key == "S":
                part[...] = 0.5 * (part + np.swapaxes(part, 2, 3))
    return data


def _loop_expected(row, data, np, path="op"):
    """The element matrices in float64, from dense products with the operators of all the nodes;
    for ``copy`` the sums that path stores."""
    grad, weight = data["grad"].astype(np.float64), data["weight"].astype(np.float64)
    elements, per_element, nodes = grad.shape[:3]
    if path == "copy":
        # Every entry an evaluation of a point loads; the displacements are loaded at each point.
        total = sum(value.astype(np.float64).reshape(elements, -1).sum(axis=1) * (per_element if key == "U" else 1)
                    for key, value in data.items())
        K = np.ones((3 * nodes, 3 * nodes)) * total[:, None, None]
        if row in SPLITS:
            K = 3 * K + np.repeat(grad.sum(axis=(1, 3)), 3, axis=1)[:, :, None]
        return {"K": K}
    # X[3i + j, 3a + k]: the displacement gradient of a unit displacement k of node a.
    X = np.einsum("eqaj,ik->eqijak", grad, np.eye(3)).reshape(elements, per_element, 9, 3 * nodes)
    if LOOPS[row][0] == "pk1":
        A = data["A"].astype(np.float64).reshape(elements, per_element, 9, 9)
        return {"K": np.einsum("eq,eqrs->ers", weight, np.swapaxes(X, 2, 3) @ (A @ X))}
    F = np.eye(3) + np.einsum("eak,eqaj->eqkj", data["U"].astype(np.float64), grad)
    # The strain increment sym(F^T dF) as a full tensor, and C on its tensorial shear entries.
    T = np.einsum("eqki,eqkjc->eqijc", F, X.reshape(elements, per_element, 3, 3, 3 * nodes))
    T = 0.5 * (T + np.swapaxes(T, 2, 3))
    voigt = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])
    stress = data["C"].astype(np.float64) @ T[:, :, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    T, stress = (x.reshape(elements, per_element, 9, 3 * nodes) for x in (T, stress[:, :, voigt]))
    K = np.einsum("eq,eqrs->ers", weight, np.swapaxes(T, 2, 3) @ stress)
    if "S" in data:
        initial = np.einsum("eq,eqai,eqij,eqbj->eab", weight, grad, data["S"].astype(np.float64), grad, optimize=True)
        K += np.einsum("eab,ik->eaibk", initial, np.eye(3)).reshape(K.shape)
    return {"K": K}


def _build_loop(row, path, points, fp, ti, data):
    """The assembly of one element matrix per element: a loop over its quadrature points, over
    the column nodes and, inside, over the row nodes, all run at run time.

    The element loop of NumerixWeave (``apps/tifem/src/tifem/FE_integrators/_tl_assembly.py``),
    one thread per element, with its ``block_dim``. ``native`` and ``op`` are
    ``_native_material_point`` (PK2, storage voigt, with F) and ``_tl_accumulate_pk1_native``
    (first Piola, flat81) in their column form; ``reference`` is what those kernels run without
    the engine's operations, ``_reference_material_point`` on ``B + B_NL`` and the two-stage
    loop of ``_tl_accumulate_pk1``. ``copy`` loads every operand entry of a point and stores
    the matrix.

    ``native`` and ``op`` read a gradient row through ``node``, as that code does. A ``ti.func``
    receives a matrix by value, so each call copies the gradients of all nodes, once per node
    pair, and the run-time row index keeps the copy in private memory. ``op-inplace`` is ``op``
    with the row read from the matrix itself, and ``reference-copied`` (PK1) is ``reference`` with
    the rows read through ``node``. The two pairs separate the copy from the arithmetic.

    What that code runs by default (``_native_stiffness.py``): in f64 PK1 takes the operations
    and PK2 the reference loop. HEX20 in f64 on CUDA takes neither: both tangents are assembled
    in the split form of ``_build_split``. In f32 both take the reference loop. These rows
    leave out the geometric part of PK2, the scatter of the diagonal, the geometry and the law.
    """
    tangent, nodes, per_element = LOOPS[row]
    elements, size = points // per_element, 3 * nodes
    native = path in NATIVE_PATHS
    pk1 = tangent == "pk1"
    copied = path == "reference-copied"
    plain = copied or path == "reference"
    stress_rows = 9 if pk1 else 6
    voigt = ((0, 3, 4), (3, 1, 5), (4, 5, 2))
    fields = {
        "grad": ti.Matrix.field(nodes, 3, fp, shape=(elements, per_element)),
        "weight": ti.field(fp, shape=(elements, per_element)),
        "K": ti.field(fp, shape=(elements, size, size)),
    }
    if pk1:
        fields["A"] = ti.Vector.field(81, fp, shape=(elements, per_element))
    else:
        fields["C"] = ti.Matrix.field(6, 6, fp, shape=(elements, per_element))
        fields["U"] = ti.Matrix.field(nodes, 3, fp, shape=elements)
    grads, weights, out = fields["grad"], fields["weight"], fields["K"]
    tangents, displacements = fields["A" if pk1 else "C"], fields.get("U")

    @ti.func
    def node(grad, a):
        return ti.Vector([grad[a, 0], grad[a, 1], grad[a, 2]])

    @ti.func
    def node_inplace(grad: ti.template(), a):
        return ti.Vector([grad[a, 0], grad[a, 1], grad[a, 2]])

    gradient_row = node_inplace if path == "op-inplace" else node

    @ti.func
    def columns(K: ti.template(), D, grad, F, w):
        for b in range(nodes):
            gb = gradient_row(grad, b)
            H = ti.Matrix.zero(fp, stress_rows, 3)
            if ti.static(pk1):
                H = ti.nw.elements.pk1_stiffness_column(gb, D, w, storage="flat81", native=native)
            else:
                H = ti.nw.elements.stiffness_column(gb, D, w, storage="voigt", F=F, native=native)
            for a in range(nodes):
                ga = gradient_row(grad, a)
                block = ti.Matrix.zero(fp, 3, 3)
                for i, k in ti.static(ti.ndrange(3, 3)):
                    block[i, k] = K[3 * a + i, 3 * b + k]
                if ti.static(pk1):
                    block = ti.nw.elements.pk1_stiffness_block_accumulate_from_column(block, ga, H, native=native)
                else:
                    block = ti.nw.elements.stiffness_block_accumulate_from_column(block, ga, H, F=F, native=native)
                for i, k in ti.static(ti.ndrange(3, 3)):
                    K[3 * a + i, 3 * b + k] = block[i, k]

    @ti.func
    def reference_pk1(K: ti.template(), A, grad, w):
        zero = A[0] * grad[0, 0] * 0
        for b in range(nodes):
            gb = ti.Vector.zero(fp, 3)
            if ti.static(copied):
                gb = node(grad, b)
            T = ti.Vector.zero(fp, 27)
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                acc = zero
                for l in ti.static(range(3)):
                    if ti.static(copied):
                        acc += A[i * 27 + j * 9 + k * 3 + l] * gb[l]
                    else:
                        acc += A[i * 27 + j * 9 + k * 3 + l] * grad[b, l]
                T[i * 9 + j * 3 + k] = acc
            for a in range(nodes):
                ga = ti.Vector.zero(fp, 3)
                if ti.static(copied):
                    ga = node(grad, a)
                for i, k in ti.static(ti.ndrange(3, 3)):
                    s = zero
                    for j in ti.static(range(3)):
                        if ti.static(copied):
                            s += ga[j] * T[i * 9 + j * 3 + k]
                        else:
                            s += grad[a, j] * T[i * 9 + j * 3 + k]
                    K[3 * a + i, 3 * b + k] += s * w

    @ti.func
    def strain_operator(grad, G):
        # The linear operator B plus B_NL of the displacement gradient G, shear rows halved.
        B = ti.Matrix.zero(fp, 6, size)
        N = ti.Matrix.zero(fp, 6, size)
        for a in ti.static(range(nodes)):
            for i in ti.static(range(3)):
                B[i, 3 * a + i] = grad[a, i]
                for k in ti.static(range(3)):
                    N[i, 3 * a + k] = G[k, i] * grad[a, i]
            for i, j in ti.static(((0, 1), (0, 2), (1, 2))):
                r = ti.static(voigt[i][j])
                B[r, 3 * a + i] = 0.5 * grad[a, j]
                B[r, 3 * a + j] = 0.5 * grad[a, i]
                for k in ti.static(range(3)):
                    N[r, 3 * a + k] = 0.5 * (G[k, i] * grad[a, j] + G[k, j] * grad[a, i])
        return B + N

    @ti.func
    def reference_pk2(K: ti.template(), C, B, w):
        for j in range(size):
            h = ti.Vector.zero(fp, 6)
            for l in ti.static(range(6)):
                for k in ti.static(range(6)):
                    h[l] += C[l, k] * B[k, j]
                if ti.static(l >= 3):
                    h[l] *= 2
            for i in range(size):
                s = C[0, 0] * 0
                for l in ti.static(range(6)):
                    s += B[l, i] * h[l]
                K[i, j] += s * w

    @ti.kernel
    def copy():
        ti.loop_config(block_dim=256)
        for e in range(elements):
            total = ti.cast(0, fp)
            for q in range(per_element):
                total += grads[e, q].sum() + tangents[e, q].sum() + weights[e, q]
                if ti.static(not pk1):
                    total += displacements[e].sum()
            for i, j in ti.ndrange(size, size):
                out[e, i, j] = total

    @ti.kernel
    def run():
        ti.loop_config(block_dim=256)
        for e in range(elements):
            K = ti.Matrix.zero(fp, size, size)
            for q in range(per_element):
                grad, D, w = grads[e, q], tangents[e, q], weights[e, q]
                G = ti.Matrix.zero(fp, 3, 3)
                if ti.static(not pk1):
                    G = displacements[e].transpose() @ grad
                if ti.static(not plain):
                    F = G
                    for i in ti.static(range(3)):
                        F[i, i] += 1
                    columns(K, D, grad, F, w)
                elif ti.static(pk1):
                    reference_pk1(K, D, grad, w)
                else:
                    reference_pk2(K, D, strain_operator(grad, G), w)
            for i, j in ti.ndrange(size, size):
                out[e, i, j] = K[i, j]

    for key, value in data.items():
        fields[key].from_numpy(value)
    return copy if path == "copy" else run, fields


def _build_split(row, path, points, fp, ti, data):
    """The assembly of the element matrices in two passes over a batch of elements: one thread
    per point stores the gradients and the weighted 9x3 columns of all nodes, then one thread
    per 3x3 block sums the block over the points.

    ``_tl_split_pass`` of NumerixWeave (``apps/tifem/src/tifem/FE_integrators/_tl_assembly.py``),
    its default for HEX20 in f64 on CUDA, with its field layouts, ``block_dim`` and batch size.
    A column is the derivative of the first Piola stress in the displacement of a node. For PK1
    it is ``pk1_stiffness_column``. For PK2 it is ``F`` times ``stiffness_column`` plus the
    geometric part, written out here as there; both tangents then use
    ``pk1_stiffness_block_accumulate_from_column``. ``native`` and ``op`` differ in the form of
    these operations. ``reference`` is the split form with the plain sums that code has beside
    each operation; it does not run by default, where ``reference`` means the element loop
    (the path of that name of the ``assembly`` rows). ``copy`` moves the data of both passes.
    Left out: the scatter of the diagonal in the second pass, the geometry and the law.
    """
    tangent, nodes, per_element = LOOPS[row]
    elements, size = points // per_element, 3 * nodes
    native = path in NATIVE_PATHS
    pk1 = tangent == "pk1"
    voigt = ((0, 3, 4), (3, 1, 5), (4, 5, 2))
    batch = _split_elements(row, elements, data["weight"].dtype.itemsize)
    fields = {
        "grad": ti.Matrix.field(nodes, 3, fp, shape=(elements, per_element)),
        "weight": ti.field(fp, shape=(elements, per_element)),
        "K": ti.field(fp, shape=(elements, size, size)),
    }
    if pk1:
        fields["A"] = ti.Vector.field(81, fp, shape=(elements, per_element))
    else:
        fields["C"] = ti.Matrix.field(6, 6, fp, shape=(elements, per_element))
        fields["S"] = ti.Matrix.field(3, 3, fp, shape=(elements, per_element))
        fields["U"] = ti.Matrix.field(nodes, 3, fp, shape=elements)
    grads, weights, out = fields["grad"], fields["weight"], fields["K"]
    tangents, stresses, displacements = fields["A" if pk1 else "C"], fields.get("S"), fields.get("U")
    # The workspace of a pass, not an output.
    stored_grads = ti.Vector.field(3, fp, shape=(batch, per_element, nodes))
    stored_columns = ti.Matrix.field(9, 3, fp, shape=(batch, nodes, per_element))

    @ti.func
    def pk1_column(gb, A, w):
        H = ti.Matrix.zero(fp, 9, 3)
        if ti.static(path == "reference"):
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                acc = A[i * 27 + j * 9 + k * 3] * gb[0]
                for l in ti.static(range(1, 3)):
                    acc += A[i * 27 + j * 9 + k * 3 + l] * gb[l]
                H[3 * i + j, k] = acc * w
        else:
            H = ti.nw.elements.pk1_stiffness_column(gb, A, w, storage="flat81", native=native)
        return H

    @ti.func
    def pk2_column(gb, S, C, F, w):
        dS = ti.Matrix.zero(fp, 6, 3)
        if ti.static(path == "reference"):
            B = ti.Matrix.zero(fp, 6, 3)
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                # The two halves of a shear row come from (i, j) and (j, i).
                if ti.static(i == j):
                    B[i, k] = F[k, i] * gb[i]
                else:
                    B[ti.static(voigt[i][j]), k] += 0.5 * F[k, i] * gb[j]
            dS = C @ B * w
        else:
            dS = ti.nw.elements.stiffness_column(gb, C, w, storage="voigt", F=F, native=native)
        H = ti.Matrix.zero(fp, 9, 3)
        for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
            acc = F[i, 0] * dS[ti.static(voigt[0][j]), k]
            for l in ti.static(range(1, 3)):
                acc += F[i, l] * dS[ti.static(voigt[l][j]), k]
            H[3 * i + j, k] = acc
        sg = S @ gb * w
        for i, j in ti.static(ti.ndrange(3, 3)):
            H[3 * i + j, i] += sg[j]
        return H

    @ti.func
    def add_block(block, ga, H):
        result = block
        if ti.static(path == "copy"):
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                result[i, k] += H[3 * i + j, k] + ga[j]
        elif ti.static(path == "reference"):
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                result[i, k] += ga[j] * H[3 * i + j, k]
        else:
            result = ti.nw.elements.pk1_stiffness_block_accumulate_from_column(block, ga, H, native=native)
        return result

    @ti.kernel
    def split_pass(start: ti.i32, count: ti.i32):
        ti.loop_config(block_dim=256)
        for slot, q in ti.ndrange(count, per_element):
            e = start + slot
            grad, D, w = grads[e, q], tangents[e, q], weights[e, q]
            F = ti.Matrix.zero(fp, 3, 3)
            S = ti.Matrix.zero(fp, 3, 3)
            total = ti.cast(0, fp)
            if ti.static(not pk1):
                S = stresses[e, q]
                U = displacements[e]
                if ti.static(path == "copy"):
                    total = U.sum() + S.sum()
                else:
                    F = U.transpose() @ grad
                    for i in ti.static(range(3)):
                        F[i, i] += 1
            if ti.static(path == "copy"):
                total += grad.sum() + D.sum() + w
            for b in range(nodes):
                gb = ti.Vector([grad[b, 0], grad[b, 1], grad[b, 2]])
                H = ti.Matrix.zero(fp, 9, 3)
                if ti.static(path == "copy"):
                    for r, k in ti.static(ti.ndrange(9, 3)):
                        H[r, k] = total
                elif ti.static(pk1):
                    H = pk1_column(gb, D, w)
                else:
                    H = pk2_column(gb, S, D, F, w)
                stored_grads[slot, q, b] = gb
                stored_columns[slot, b, q] = H
        # Runs after the first loop. Threads of one (slot, b) share its columns.
        ti.loop_config(block_dim=256)
        for slot, b, a in ti.ndrange(count, nodes, nodes):
            block = ti.Matrix.zero(fp, 3, 3)
            for q in range(per_element):
                block = add_block(block, stored_grads[slot, q, a], stored_columns[slot, b, q])
            for i, k in ti.static(ti.ndrange(3, 3)):
                out[start + slot, 3 * a + i, 3 * b + k] = block[i, k]

    def run():
        for start in range(0, elements, batch):
            split_pass(start, min(batch, elements - start))

    for key, value in data.items():
        fields[key].from_numpy(value)
    return run, fields


# ---- worker: one path of one cell in this process ----


def _failing(start, stop, np):
    """Mask of the points of ``[start, stop)`` whose matrix is singular, in the inverse rows."""
    return np.arange(start, stop) % FAILURE_PERIOD == FAILURE_PERIOD - 1


def _inputs(row, n, sites, dtype, np):
    """Distinct inputs for every call site, the same for every path of a cell.

    Drawn chunk by chunk into arrays of the final dtype, so that the float64
    draws of one chunk are the only temporaries.
    """
    if row in LOOPS:
        return _loop_inputs(row, n, dtype, np)
    shapes = {"pullback": {"F": (3, 3), "P": (3, 3), "A": (9, 9)}}.get(row, {"A": (3, 3)})
    kinds = {}
    if row in GENERATED:
        shapes = {name: TABLE.shape(signature) for name, signature, _ in GENERATED[row]["inputs"]}
        kinds = {name: kind for name, _, kind in GENERATED[row]["inputs"]}
    data = {key: np.empty((n, sites) + shape, np.int32 if kinds.get(key) == "status" else dtype)
            for key, shape in shapes.items()}
    for index, start in enumerate(range(0, n, CHUNK)):
        stop = min(start + CHUNK, n)
        rng = np.random.default_rng([2663, index])
        m = stop - start
        if row in GENERATED:
            for key, shape in shapes.items():
                if kinds[key] == "near_identity":
                    data[key][start:stop] = np.eye(*shape) + 0.2 * rng.uniform(-1, 1, (m, sites) + shape)
                elif kinds[key] == "near_tetrahedron":
                    data[key][start:stop] = np.eye(*shape, k=-1) + 0.1 * rng.uniform(-1, 1, (m, sites) + shape)
                elif kinds[key] == "tolerance":
                    data[key][start:stop] = 1e-3 * rng.uniform(0, 1, (m, sites) + shape)
                elif kinds[key] == "status":
                    data[key][start:stop] = 0
                elif kinds[key] == "positive":
                    data[key][start:stop] = 0.5 + np.abs(rng.standard_normal((m, sites) + shape))
                elif kinds[key] == "fraction":
                    data[key][start:stop] = rng.uniform(0.02, 0.1, (m, sites) + shape)
                elif kinds[key] == "symmetric":
                    full = rng.standard_normal((m, sites) + shape)
                    data[key][start:stop] = 0.5 * (full + full.swapaxes(-1, -2))
                else:
                    data[key][start:stop] = rng.standard_normal((m, sites) + shape)
        elif row in ("inverse3", "inverse3-consumer"):
            a = np.eye(3) + rng.uniform(-0.25, 0.25, (m, sites, 3, 3))
            # A zero last row makes every product of the determinant exactly zero.
            a[_failing(start, stop, np), :, 2, :] = 0
            data["A"][start:stop] = a
        elif row == "pullback":
            data["F"][start:stop] = np.eye(3) + 0.2 * rng.uniform(-1, 1, (m, sites, 3, 3))
            data["P"][start:stop] = rng.standard_normal((m, sites, 3, 3))
            data["A"][start:stop] = rng.standard_normal((m, sites, 9, 9))
        else:
            data["A"][start:stop] = rng.standard_normal((m, sites, 3, 3))
    return data


def _scale(r, reuse):
    """Factor of the r-th evaluation of a point: 1 for r = 0, exact in f32."""
    return 1.0 + r / 1024.0


def _expected(row, data, reuse, np, path="op"):
    """Outputs of ``path`` in float64 from the stored inputs, summed over the evaluations.

    ``copy`` stores its inputs; every other path stores the result of the row.
    At a singular point of the inverse rows the inverse and determinant are 0 here.
    Evaluation ``r`` scales one input by ``c_r``. We scale each term by its own power of ``c_r``
    so we compute the inverses once.
    """
    wide = {key: value.astype(np.float64) for key, value in data.items()}
    factors = [_scale(r, reuse) for r in range(reuse)]

    def power(k):
        return math.fsum(c ** k for c in factors)

    if row in ("inverse3", "inverse3-consumer"):
        a = wide["A"]
        if path == "copy":
            return {"inverse": a * power(1), "det": a[..., 0, 0] * power(1)}
        ok = a[..., 2, :].any(axis=-1)
        inv = np.zeros_like(a)
        inv[ok] = np.linalg.inv(a[ok])
        # inverse(c A) = inverse(A) / c and det(c A) = c^3 det(A).
        return {"inverse": inv * power(-1), "det": np.where(ok, np.linalg.det(a), 0.0) * power(3)}
    if row == "pullback":
        f = wide["F"]
        if path == "copy":
            return {"S": wide["P"] * reuse + f * power(1), "K": wide["A"] * reuse}
        b = np.linalg.inv(f)
        s = b @ wide["P"]
        lead = f.shape[:2]
        # With F scaled by c: S = S1 / c and K = B B (A - corr(S1) / c) / c^2.
        corr = np.zeros(lead + (3, 3, 3, 3))
        for i in range(3):
            corr[..., i, :, i, :] = np.swapaxes(s, -1, -2)

        def both(g):
            return np.einsum("...im,...kn,...mjnl->...ijkl", b, b, g, optimize=True).reshape(*lead, 9, 9)

        tangent = both(wide["A"].reshape(*lead, 3, 3, 3, 3)) * power(-2) - both(corr) * power(-3)
        return {"S": s * power(-1), "K": tangent}
    a = wide["A"]
    return {"out": (a @ a) * power(2)}


def _require(condition, *what):
    if not condition:
        raise ValidationError(" ".join(str(x) for x in what))


def _validate_generated(row, path, data, got, twin, rounded, start, np):
    """A chunk of a generated row. Every input is regular, so every status is zero.

    ``copy`` fills floating results with the input sum and sets statuses to zero. The inline
    form (``op``) must be finite. Its values are the
    business of the unit tests. A native path must return what the inline
    twin returned in the same process: the same statuses and the same bits,
    or, where ``rounded``, values within the bound of the table. There a
    result the row lists under ``fast_free`` (eigenvectors, singular vectors)
    is not compared: two roundings of the formula need not share it. Each form
    is held to what defines it instead, by the check of the unit tests.
    """
    entry = GENERATED[row]
    dtype = next(iter(data.values())).dtype
    eps = float(np.finfo(dtype).eps)
    bits = np.uint32 if dtype == np.float32 else np.uint64
    n = next(iter(data.values())).shape[0]
    free = entry.get("fast_free", ()) if rounded else ()
    total = sum(value.astype(np.float64).reshape(n, value.shape[1], -1).sum(axis=-1) for value in data.values())
    for name, signature in entry["outputs"]:
        _require(name in got, row, path, "has no output", name)
        have = got[name]
        if signature == "i":
            _require(not have.any(), row, path, name, "is not zero in the chunk at", start)
            continue
        _require(np.isfinite(have).all(), row, path, name, "is not finite in the chunk at", start)
        if path == "copy":
            want = total.reshape(total.shape + (1,) * (have.ndim - 2))
            error = float(np.abs(have.astype(np.float64) - want).max())
            scale = max(float(np.abs(total).max()), 1.0)
            _require(error <= 4096 * eps * scale, row, path, name, "differs by", error, "in the chunk at", start)
        elif path in NATIVE_PATHS:
            _require(twin is not None and name in twin, row, path, "has no inline twin for", name)
            if name in free:
                continue
            if rounded:
                bound = entry["fast_bound"] * eps * max(float(np.abs(twin[name]).max()), 1.0)
                error = float(np.abs(have.astype(np.float64) - twin[name].astype(np.float64)).max())
                _require(error <= bound, row, path, name, "differs from the inline form by", error, "at", start)
            else:
                _require(np.array_equal(have.view(bits), twin[name].view(bits)), row, path, name,
                         "does not have the bits of the inline form in the chunk at", start)
    if free and path != "copy":
        for form, results in ((path, got), *([("its inline twin", twin)] if path in NATIVE_PATHS else [])):
            _require_invariants(row, form, data, results, start, np)


def _require_invariants(row, form, data, results, start, np):
    """The results of one form of a row with ``fast_invariant``, held to what defines them."""
    entry = GENERATED[row]
    compare = _module_from_file("nw_native_compare", "tests", "python", "nw_native_compare.py")
    flat = lambda value: value.reshape((-1,) + value.shape[2:])
    operands = {name: flat(value) for name, value in data.items()}
    fp = next(value.dtype.type for name, value in operands.items() if name == entry["inputs"][0][0])
    ordered = [flat(results[name]) for name, _ in entry["outputs"]]
    for what, error, bound, valid in compare.invariant_errors(entry, operands, ordered, fp):
        held = valid & (error <= bound)
        _require(held.all(), row, form, what, "is", float(error[np.argmin(held)]), "in the chunk at", start)


def _validate_chunk(row, path, data, got, reuse, fast_math, start, np, twin=None, packed=False):
    if row in GENERATED:
        _require(reuse == 1, row, "is measured with one evaluation per point")
        return _validate_generated(row, path, data, got, twin, fast_math or packed, start, np)
    if row in LOOPS:
        _require(reuse == 1, row, "is measured with one evaluation per point")
    dtype = next(iter(data.values())).dtype
    eps = float(np.finfo(dtype).eps)
    n = next(iter(data.values())).shape[0]
    inverse_row = row in ("inverse3", "inverse3-consumer")
    failing = _failing(start, start + n, np) if inverse_row else np.zeros(n, bool)
    # At a singular point the reference expressions have no defined result.
    compared = ~failing if path == "reference" or (inverse_row and path != "copy") else np.ones(n, bool)
    wanted = _loop_expected(row, data, np, path) if row in LOOPS else _expected(row, data, reuse, np, path)
    for key, want in wanted.items():
        _require(key in got, row, path, "has no output", key)
        have = got[key].astype(np.float64)[compared]
        _require(np.isfinite(have).all(), row, path, key, "is not finite at a regular point, chunk at", start)
        scale = max(float(np.abs(want[compared]).max()), 1.0)
        error = float(np.abs(have - want[compared]).max())
        _require(error <= 4096 * eps * scale * reuse, row, path, key, "differs by", error, "in the chunk at", start)
    if "status" in got and (path in ("reference", "copy") or row in ("pullback", "inverse3-consumer")):
        # Paths without a status store zero; the consumer row drops the status of the operation.
        _require(not got["status"].any(), row, path, "stored a nonzero status in the chunk at", start)
    if inverse_row and path not in ("reference", "copy"):
        _require(not got["det"][failing].any(), row, path, "determinant of a singular point is not zero")
        inverse = got["inverse"][failing]
        bits = inverse.view(np.uint32 if dtype == np.float32 else np.uint64)
        if row == "inverse3":
            status = got["status"]
            _require(np.all(status[failing] == STATUS_SINGULAR * reuse), row, path, "status of a singular point")
            _require(not status[~failing].any(), row, path, "nonzero status at a regular point")
            _require(np.all(bits == 0), row, path, "the inverse of a singular point is not filled with +0")
        else:
            # In every mode the rejected inverse is NaN in all nine entries.
            _require(np.isnan(inverse).all(), row, path, "the inverse of a singular point is not filled with NaN")
            if reuse == 1 and not fast_math:
                # One evaluation, no rewriting: the canonical quiet NaN itself.
                nan = 0x7FC00000 if dtype == np.float32 else 0x7FF8000000000000
                _require(np.all(bits == nan), row, path, "the NaN fill is not the canonical quiet NaN")


def _packs_f32(args, core):
    """Whether pairs of f32 operations may be joined into packed ones, which do not always
    give the last bits of the separate operations: on CUDA for a target from sm_100 on."""
    if args.arch != "cuda" or args.dtype != "f32" or os.environ.get("TI_NW_CUDA_SLP") == "0":
        return False
    return int(core.nw_cuda_emitted_target().removeprefix("sm_")) >= 100


def _validate(row, path, data, got, reuse, fast_math, np, twin=None, packed=False):
    """Raise ValidationError unless the outputs of ``path`` are those of the row.

    ``twin`` holds the outputs of the inline form, for a native path of a
    generated row (see ``_validate_generated``); ``packed`` is ``_packs_f32``.

    Generated rows use inline comparisons. Other rows use float64 references in chunks of CHUNK
    points or ELEMENT_CHUNK elements. The statuses and failure fills of
    the inverse rows are checked exactly; the bits of the NaN fill only for one
    evaluation without fast math, since the payload of a sum of NaNs is not fixed.
    """
    n = next(iter(data.values())).shape[0]
    for value in list(data.values()) + list(got.values()):
        _require(value.shape[0] == n, row, path, "an array has", value.shape[0], "points, not", n)
    chunk = ELEMENT_CHUNK if row in LOOPS else CHUNK
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        _validate_chunk(row, path, {key: value[start:stop] for key, value in data.items()},
                        {key: value[start:stop] for key, value in got.items()}, reuse, fast_math, start, np,
                        twin and {key: value[start:stop] for key, value in twin.items()}, packed)


def _build_generated(entry, path, n, sites, fp, ti, fields):
    """The timed kernel of a row of the table; fills ``fields`` with its operands and results.

    The operation is the function the table names, called with the first
    value of each compile-time keyword. ``copy`` fills floating results with the sum of floating
    operands and sets statuses to zero.
    """
    import importlib  # pylint: disable=import-outside-toplevel

    from taichi.nw import tensors as t  # pylint: disable=import-outside-toplevel

    def field(signature, dtype):
        shape = TABLE.shape(signature)
        if len(shape) == 2:
            return ti.Matrix.field(shape[0], shape[1], dtype, shape=(n, sites))
        if len(shape) == 1:
            return ti.Vector.field(shape[0], dtype, shape=(n, sites))
        return ti.field(dtype, shape=(n, sites))

    operands = [field(signature, ti.i32 if signature == "i" else fp) for _, signature, _ in entry["inputs"]]
    results = [field(signature, ti.i32 if signature == "i" else fp) for _, signature in entry["outputs"]]
    fields.update({name: f for (name, _, _), f in zip(entry["inputs"], operands)})
    fields.update({name: f for (name, _), f in zip(entry["outputs"], results)})
    module, _, function = entry["function"].partition(":")
    formula = getattr(importlib.import_module(module), function)
    static = TABLE.variants(entry)[0]
    native = path in NATIVE_PATHS
    count, produced = len(operands), len(results)

    def copy(*values):
        entries = []
        for (_, signature, _), value in zip(entry["inputs"], values):
            if signature == "i":
                # A status operand is zero and has no part in the sum.
                continue
            shape = TABLE.shape(signature)
            value = t._local(value)
            indices = itertools.product(*[range(extent) for extent in shape])
            entries += [t._at(value, *index) for index in indices] if shape else [value]
        total = t._local(t._sum(entries))
        out = []
        for _, signature in entry["outputs"]:
            shape = TABLE.shape(signature)
            if signature == "i":
                out.append(t._Expr(0, dtype=ti.i32))
            elif len(shape) == 2:
                out.append(t._make_matrix([[total] * shape[1] for _ in range(shape[0])], fp))
            elif len(shape) == 1:
                out.append(t._make_matrix([total] * shape[0], fp))
            else:
                out.append(total)
        return tuple(out)

    def call(*values):
        if path == "copy":
            return copy(*values)
        return TABLE.call(entry, formula, values, native, static)

    @ti.kernel
    def run():
        for p in range(n):
            for s in ti.static(range(sites)):
                out = call(*[operands[i][p, s] for i in ti.static(range(count))])
                for j in ti.static(range(produced)):
                    results[j][p, s] = out[j]

    return run


def _build(row, path, n, sites, reuse, fp, ti, data):
    """Fields and the timed kernel. Every site reads its own inputs and stores every output."""
    if row in SPLITS:
        return _build_split(row, path, n, fp, ti, data)
    if row in LOOPS:
        return _build_loop(row, path, n, fp, ti, data)
    native = path in NATIVE_PATHS
    one = 1.0
    step = 1.0 / 1024.0
    fields = {}

    def matrix(name, rows, cols):
        fields[name] = ti.Matrix.field(rows, cols, fp, shape=(n, sites))
        return fields[name]

    def scalar(name, dtype=None):
        fields[name] = ti.field(dtype or fp, shape=(n, sites))
        return fields[name]

    if row in GENERATED:
        run = _build_generated(GENERATED[row], path, n, sites, fp, ti, fields)

    elif row in ("inverse3", "inverse3-consumer"):
        A, inverse, det = matrix("A", 3, 3), matrix("inverse", 3, 3), scalar("det")
        status = scalar("status", ti.i32)
        consumer = row == "inverse3-consumer"

        @ti.func
        def evaluate(X):
            B = ti.Matrix.zero(fp, 3, 3)
            J = ti.cast(0, fp)
            code = 0
            if ti.static(path == "copy"):
                B = X
                J = X[0, 0]
            elif ti.static(path == "reference"):
                # The expressions of a consumer call site without the engine.
                B = X.inverse()
                J = X.determinant()
            elif ti.static(consumer):
                # The consumer's call sites keep the inverse and the determinant and drop the status.
                B, J, unused = ti.nw.tensors.inverse3_det(X, on_failure="nan", native=native)
            else:
                B, J, code = ti.nw.tensors.inverse3_det(X, native=native)
            return B, J, code

        @ti.kernel
        def run():
            for p in range(n):
                for s in ti.static(range(sites)):
                    if ti.static(reuse == 1):
                        inverse[p, s], det[p, s], status[p, s] = evaluate(A[p, s])
                    else:
                        B = ti.Matrix.zero(fp, 3, 3)
                        J = ti.cast(0, fp)
                        code = 0
                        for r in range(reuse):
                            Bi, Ji, ci = evaluate(A[p, s] * (one + r * step))
                            B += Bi
                            J += Ji
                            code += ci
                        inverse[p, s], det[p, s], status[p, s] = B, J, code

    elif row == "pullback":
        F, P, S = matrix("F", 3, 3), matrix("P", 3, 3), matrix("S", 3, 3)
        A, K = matrix("A", 9, 9), matrix("K", 9, 9)
        status = scalar("status", ti.i32)

        @ti.func
        def evaluate(Pm, Am, X):
            Sr = ti.Matrix.zero(fp, 3, 3)
            Kr = ti.Matrix.zero(fp, 9, 9)
            code = 0
            if ti.static(path == "copy"):
                # Every input is loaded and reaches a stored result.
                Sr = Pm + X
                Kr = Am
            elif ti.static(path == "reference"):
                # One contraction with both inverses, written out.
                B = X.inverse()
                Sr = B @ Pm
                G = Am
                for i, j, l in ti.static(ti.ndrange(3, 3, 3)):
                    G[3 * i + j, 3 * i + l] -= Sr[l, j]
                for i, j, k, l in ti.static(ti.ndrange(3, 3, 3, 3)):
                    v = ti.cast(0, fp)
                    for m, q in ti.static(ti.ndrange(3, 3)):
                        v += B[i, m] * B[k, q] * G[3 * m + j, 3 * q + l]
                    Kr[3 * i + j, 3 * k + l] = v
            else:
                Sr, Kr, code = ti.nw.kinematics.pk1_to_pk2_pullback(Pm, Am, X, native)
            return Sr, Kr, code

        @ti.kernel
        def run():
            for p in range(n):
                for s in ti.static(range(sites)):
                    if ti.static(reuse == 1):
                        S[p, s], K[p, s], status[p, s] = evaluate(P[p, s], A[p, s], F[p, s])
                    else:
                        Sa = ti.Matrix.zero(fp, 3, 3)
                        Ka = ti.Matrix.zero(fp, 9, 9)
                        code = 0
                        for r in range(reuse):
                            Si, Ki, ci = evaluate(P[p, s], A[p, s], F[p, s] * (one + r * step))
                            Sa += Si
                            Ka += Ki
                            code += ci
                        S[p, s], K[p, s], status[p, s] = Sa, Ka, code

    else:
        A, out = matrix("A", 3, 3), matrix("out", 3, 3)

        @ti.kernel
        def run():
            for p in range(n):
                for s in ti.static(range(sites)):
                    acc = ti.Matrix.zero(fp, 3, 3)
                    for r in range(reuse):
                        X = A[p, s] * (one + r * step)
                        acc += X @ X
                    out[p, s] = acc

    for key, value in data.items():
        fields[key].from_numpy(value)
    return run, fields


def _device(arch, ti):
    """What ran the kernel: the CUDA device, or the processor."""
    if arch == "cuda":
        d = ti.nw.cuda_device()
        return {"name": d.name, "uuid": d.uuid, "compute_capability": list(d.compute_capability),
                "driver_version": d.driver_version}
    model = platform.processor()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            names = [line.split(":", 1)[1].strip() for line in handle if line.lower().startswith("model name")]
        model = names[0] if names else model
    except OSError:
        pass
    return {"name": model or platform.machine(), "machine": platform.machine(), "cores": os.cpu_count()}


def worker(args):
    clock = time.perf_counter
    start = clock()
    import numpy as np  # pylint: disable=import-outside-toplevel
    import taichi as ti  # pylint: disable=import-outside-toplevel
    from taichi._lib import core  # pylint: disable=import-outside-toplevel
    from taichi.nw import _native  # pylint: disable=import-outside-toplevel

    imported = clock()
    fp = ti.f32 if args.dtype == "f32" else ti.f64
    dtype = np.float32 if args.dtype == "f32" else np.float64
    ti.init(arch=getattr(ti, args.arch), default_fp=fp, fast_math=bool(args.fast_math), offline_cache=False,
            enable_fallback=False, log_level=ti.ERROR)
    _native.set_inline_policy(NATIVE_PATHS.get(args.path, "default"))
    data = _inputs(args.row, args.points, args.sites, dtype, np)
    run, fields = _build(args.row, args.path, args.points, args.sites, args.reuse, fp, ti, data)
    # Filling the fields launches the engine's own kernels: the runtime, the
    # device context and the field storage exist before the timed kernel.
    ti.sync()
    initialised = clock()
    run()
    ti.sync()
    first = clock()
    warm = []
    for _ in range(args.repeats):
        t0 = clock()
        run()
        ti.sync()
        warm.append(clock() - t0)
    # Validity, outside every timed phase.
    got = {key: field.to_numpy() for key, field in fields.items() if key not in data}
    valid, why = True, ""
    try:
        twin = None
        if args.row in GENERATED and args.path in NATIVE_PATHS:
            # The inline form on the same inputs, in its own fields, after every timed phase.
            twin_run, twin_fields = _build(args.row, "op", args.points, args.sites, args.reuse, fp, ti, data)
            twin_run()
            twin = {key: field.to_numpy() for key, field in twin_fields.items() if key not in data}
        _validate(args.row, args.path, data, got, args.reuse, args.fast_math, np, twin, _packs_f32(args, core))
    except ValidationError as error:
        valid, why = False, str(error)
    median = statistics.median(warm)
    first_launch = first - initialised
    print(json.dumps(dict(
        kind="result", run_id=args.run_id, seed=args.seed, rounds_planned=args.rounds,
        row=args.row, path=args.path, arch=args.arch, dtype=args.dtype, fast_math=args.fast_math, sites=args.sites,
        points=args.points, reuse=args.reuse, repeats=args.repeats, round=args.round, position=args.position,
        import_s=imported - start, init_s=initialised - imported, first_launch_s=first_launch,
        warm_median_s=median, warm_min_s=min(warm), warm_s=warm,
        # The first launch compiles and runs once; one warm run is taken off it.
        compile_s=first_launch - median,
        ns_per_evaluation=median * 1e9 / (args.points * args.sites * args.reuse),
        valid=valid, invalid_reason=why,
        device=_device(args.arch, ti),
        wheel=dict(version=ti.__version__, commit=core.get_commit_hash(), native_identity=ti.nw.native_identity(),
                   capabilities=ti.nw.CAPABILITIES_VERSION, package=os.path.dirname(os.path.abspath(ti.__file__))),
        python=sys.executable,
    )))
    return 0 if valid else 3


# ---- driver ----


def _worker_env(scratch):
    """Environment of one worker: no Taichi offline cache and no CUDA driver cache."""
    env = dict(os.environ)
    for name in ("TI_OFFLINE_CACHE_FILE_PATH", "TI_ARCH", "TI_NW_CUDA_TARGET", "TI_NW_CUDA_LOOP_UNROLL", "TI_NW_CUDA_SLP"):
        env.pop(name, None)
    env["TI_OFFLINE_CACHE"] = "0"
    env["CUDA_CACHE_DISABLE"] = "1"
    env["CUDA_CACHE_PATH"] = str(scratch / "cuda-cache")
    return env


def _load(arch):
    """What else the machine was doing when a worker started: nobody stops the other users.

    The one-minute load average and, for CUDA, the utilisation and memory in
    use of the GPUs and the number of compute processes, as nvidia-smi gives them.
    """
    load = {}
    try:
        load["loadavg_1min"] = os.getloadavg()[0]
    except OSError:
        pass
    smi = shutil.which("nvidia-smi") if arch == "cuda" else None
    if smi:
        for key, query in (("gpu", "--query-gpu=utilization.gpu,memory.used"),
                           ("compute_processes", "--query-compute-apps=pid")):
            try:
                text = subprocess.run([smi, query, "--format=csv,noheader"], capture_output=True, text=True,
                                      timeout=30, check=False).stdout
            except (OSError, subprocess.TimeoutExpired):
                continue
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            load[key] = lines if key == "gpu" else len(lines)
    return load


def _cells(args):
    """Every combination; an assembly row has one call site and one evaluation, whatever is asked."""
    return [(row, sites, points, fast, reuse) for row in args.rows
            for sites in ([1] if row in LOOPS else args.sites) for points in args.points
            for fast in args.fast_math for reuse in ([1] if row in LOOPS else args.reuse)]


def _arms(args, row):
    arms = [(path, args.python) for path in PATHS[row] if not args.paths or path in args.paths]
    if row == "null" and args.base_python:
        arms.append(("base", args.base_python))
    return arms


def run(args):
    cells = _cells(args)
    workers = sum(len(_arms(args, cell[0])) for cell in cells) * args.rounds
    # A size that does not fit is refused before any process starts.
    gib = 2.0 ** 30
    refused = []
    largest = (0, 0)
    for row, sites, points, _, _ in cells:
        if row in LOOPS and (points <= 0 or points % LOOPS[row][2]):
            refused.append(f"{row}: {points} is not a multiple of its {LOOPS[row][2]} quadrature points per element")
            continue
        device, host = memory_estimate(row, points, sites, args.dtype)
        largest = max(largest[0], device), max(largest[1], host)
        if device > args.device_memory_gib * gib or host > args.host_memory_gib * gib:
            refused.append(f"{row} sites={sites} points={points}: fields {device / gib:.2f} GiB, "
                           f"host {host / gib:.2f} GiB")
    print(f"{len(cells)} cells, {workers} processes in {args.rounds} rounds; largest cell: fields "
          f"{largest[0] / gib:.2f} GiB, host {largest[1] / gib:.2f} GiB", file=sys.stderr)
    if refused:
        print("refused, over --device-memory-gib or --host-memory-gib, or not whole elements:\n  " + "\n  ".join(sorted(set(refused))),
              file=sys.stderr)
        return 2
    if args.rounds < 3:
        print("fewer than three rounds decide nothing", file=sys.stderr)
        return 2
    if args.dry_run:
        return 0
    if os.path.exists(args.out) and os.path.getsize(args.out):
        print(f"{args.out} holds another run: one run per file", file=sys.stderr)
        return 2
    run_id = time.strftime("%Y%m%dT%H%M%S") + "-" + os.urandom(4).hex()
    rng = random.Random(args.seed)
    failures = 0
    with open(args.out, "w", encoding="utf-8") as out:
        # The header of the run: table checks every round of every path against it.
        out.write(json.dumps(dict(
            kind="run", run_id=run_id, seed=args.seed, rounds=args.rounds, arch=args.arch, dtype=args.dtype,
            repeats=args.repeats, cells=[list(cell) for cell in cells],
            paths={row: [path for path, _ in _arms(args, row)] for row in args.rows},
            started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), load=_load(args.arch))) + "\n")
        for row, sites, points, fast, reuse in cells:
            arms = _arms(args, row)
            for round_index in range(args.rounds):
                order = arms[:]
                rng.shuffle(order)
                for position, (path, python) in enumerate(order):
                    load = _load(args.arch)
                    code = None
                    with tempfile.TemporaryDirectory(prefix="nrbench-") as scratch:
                        command = [python, str(Path(__file__).resolve()), "worker", "--arch", args.arch, "--dtype",
                                   args.dtype, "--row", row, "--path", "op" if path == "base" else path, "--sites",
                                   str(sites), "--points", str(points), "--fast-math", str(fast), "--reuse",
                                   str(reuse), "--repeats", str(args.repeats), "--round", str(round_index),
                                   "--position", str(position), "--run-id", run_id, "--seed", str(args.seed),
                                   "--rounds", str(args.rounds)]
                        try:
                            result = subprocess.run(command, capture_output=True, text=True, cwd=scratch,
                                                    env=_worker_env(Path(scratch)), timeout=args.worker_timeout,
                                                    check=False)
                            stdout, stderr, code = result.stdout, result.stderr, result.returncode
                        except subprocess.TimeoutExpired:
                            stdout, stderr = "", f"no result after {args.worker_timeout} s"
                    lines = [line for line in stdout.splitlines() if line.startswith("{")]
                    record = None
                    if lines:
                        try:
                            record = json.loads(lines[-1])
                        except ValueError:
                            record = None
                    if record is None:
                        record = dict(kind="result", run_id=run_id, seed=args.seed, rounds_planned=args.rounds,
                                      row=row, sites=sites, points=points, fast_math=fast, reuse=reuse,
                                      arch=args.arch, dtype=args.dtype, round=round_index, position=position,
                                      valid=False, invalid_reason="no result: " + stderr[-2000:])
                    elif code != 0 and record.get("valid"):
                        # A process that did not end cleanly is not a measurement, whatever it printed.
                        record["valid"] = False
                        record["invalid_reason"] = f"exit status {code}: " + stderr[-2000:]
                    record.update(path=path, returncode=code, load=load)
                    failures += not record["valid"]
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    print(f"{row} sites={sites} points={points} fast={fast} reuse={reuse} round={round_index} "
                          f"{path}: {'ok' if record['valid'] else 'INVALID'}", file=sys.stderr)
    return 1 if failures else 0


PHASES = (("warm", "warm_median_s"), ("compile", "compile_s"), ("first", "first_launch_s"), ("init", "init_s"))


def load_runs(files):
    """``({run id: header}, {run id: [result records]}, problems)`` of result files."""
    headers, results, problems = {}, {}, []
    for name in files:
        with open(name, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                run_id = record.get("run_id")
                if not run_id:
                    problems.append(f"{name}:{number}: a record without a run id is not used")
                elif record.get("kind") == "run":
                    if run_id in headers:
                        problems.append(f"{name}:{number}: run {run_id} is declared twice")
                    headers[run_id] = record
                else:
                    results.setdefault(run_id, []).append(record)
    for run_id in sorted(set(results) - set(headers)):
        problems.append(f"run {run_id} has results and no header line: not used")
        del results[run_id]
    return headers, results, problems


def cell_state(header, records, row, path, against):
    """``(state, reason, pairs)`` of one cell of one run for the pair ``path``/``against``.

    ``pairs`` is the list of ``(path record, against record)`` by round when
    ``state`` is ``"ok"``: every planned round of both paths present exactly
    once, valid, on one device and (unless a wheel is the thing compared) one wheel.
    """
    rounds = header["rounds"]
    by_path = {path: {}, against: {}}
    for record in records:
        if record["path"] in by_path:
            slot = by_path[record["path"]]
            if record["round"] in slot:
                return "duplicate", f"round {record['round']} of {record['path']} is recorded twice", []
            slot[record["round"]] = record
    for name, slot in by_path.items():
        if name not in header["paths"].get(row, []):
            return "absent", f"{name} is not a path of this run", []
        missing = sorted(set(range(rounds)) - set(slot))
        if missing or set(slot) - set(range(rounds)):
            return "incomplete", f"{name} has {len(slot)} of {rounds} rounds", []
    pairs = [(by_path[path][r], by_path[against][r]) for r in range(rounds)]
    used = [record for pair in pairs for record in pair]
    bad = [record for record in used if not record.get("valid")]
    if bad:
        return "invalid", f"{bad[0]['path']} round {bad[0]['round']}: {bad[0].get('invalid_reason', '')[:200]}", []
    if len({json.dumps(record.get("device"), sort_keys=True) for record in used}) != 1:
        return "mixed", "the records are from more than one device", []
    if against != "base" and len({json.dumps(record.get("wheel"), sort_keys=True) for record in used}) != 1:
        return "mixed", "the records are from more than one wheel", []
    return "ok", "", pairs


def table(args):
    headers, results, problems = load_runs(args.files)
    if args.run:
        unknown = sorted(set(args.run) - set(headers))
        problems += [f"run {run_id} is not in these files" for run_id in unknown]
        results = {run_id: records for run_id, records in results.items() if run_id in args.run}
    status = 0
    # Cells of each run, and the runs that measured each cell on each device.
    cells, measured = {}, {}
    for run_id, records in results.items():
        for record in records:
            key = (record["arch"], record["dtype"], record["row"], record["sites"], record["points"],
                   record["fast_math"], record["reuse"])
            cells.setdefault((run_id, key), []).append(record)
            measured.setdefault((json.dumps(record.get("device"), sort_keys=True), key), set()).add(run_id)
    # Runs are never pooled: a cell measured by two runs needs a choice.
    twice = {key: runs for key, runs in measured.items() if len(runs) > 1}
    if twice:
        (_, key), runs = sorted(twice.items())[0]
        problems.append(f"{len(twice)} cells are in more than one run (first: {' '.join(map(str, key))} in "
                        f"{', '.join(sorted(runs))}); runs are not pooled, name one with --run")
    for problem in problems:
        print("PROBLEM:", problem)
    if twice:
        return 1
    status = 1 if problems else 0

    # Warm medians of each path over the cells of a run.
    series = {}
    for (run_id, key), records in cells.items():
        for path in {record["path"] for record in records}:
            times = [record["warm_median_s"] for record in records if record["path"] == path and record.get("valid")]
            if times:
                family = (run_id, key[0], key[1], key[2], key[3], key[5])
                series.setdefault(family, {})[(path, key[4], key[6])] = statistics.median(times)

    print("run | arch dtype row sites points fast reuse | device | path/against | phase | rounds ratio [low, high] "
          "verdict | copy/op, growth with reuse")
    compared = 0
    for run_id, key in sorted(cells):
        header, records = headers[run_id], cells[(run_id, key)]
        against = "base" if key[2] == "null" else args.against
        other = key[:5] + (1 - key[5],) + key[6:]
        device = (records[0].get("device") or {}).get("name", "?")
        for path in header["paths"].get(key[2], []):
            if path == against or (args.path_filter and key[2] != "null" and path != args.path_filter):
                continue
            if against not in header["paths"].get(key[2], []):
                continue
            label = f"{run_id} | {' '.join(map(str, key))} | {device} | {path}/{against}"
            compared += 1
            state, reason, pairs = cell_state(header, records, key[2], path, against)
            if state != "ok":
                print(label, "|", state.upper() + ":", reason)
                status = 1
                continue
            # Both math settings of the cell must be measured and valid before either gives a verdict.
            if (run_id, other) in cells:
                other_state, other_reason, _ = cell_state(header, cells[(run_id, other)], key[2], path, against)
            else:
                other_state, other_reason = "absent", "not in this run"
            family = (run_id, key[0], key[1], key[2], key[3], key[5])
            traffic, growth = traffic_and_growth(series.get(family, {}), path, key[4], key[6])
            shown = "copy/op n/a" if traffic is None else f"copy/op {traffic:.2f}"
            if growth is not None:
                shown += f", x{growth[0]:.1f} from reuse {growth[1]} to {growth[2]}"
            for phase, field in PHASES:
                compile_phase = phase in ("compile", "first")
                margin = args.margin_warm if phase == "warm" else args.margin_compile
                r = paired_ratio([a[field] for a, _ in pairs], [b[field] for _, b in pairs], margin,
                                 COMPILE_GAIN if compile_phase else None)
                interval = "[n/a]" if r["low"] is None else f"[{r['low']:.3f}, {r['high']:.3f}]"
                ratio = "n/a" if r["ratio"] is None else f"{r['ratio']:.3f}"
                verdict = r["verdict"]
                if verdict == "undecided" and r["reason"]:
                    verdict += f" ({r['reason']})"
                if compile_phase and r["verdict"] == "faster":
                    verdict += ", gain claimed" if r["gain_claimed"] else (
                        f", no gain claimed (not below {1 - COMPILE_GAIN:.2f})")
                if other_state != "ok":
                    verdict = f"WITHHELD: fast_math={other[5]} is {other_state} ({other_reason}); was {verdict}"
                    status = 1
                print(label, "|", phase, "|", r["rounds"], ratio, interval, verdict, "|",
                      shown if phase == "warm" else "")
    if not compared:
        print("PROBLEM: no run holds two paths of one cell: nothing is compared")
        status = 1
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("--arch", required=True, choices=("cpu", "cuda"))
    p.add_argument("--dtype", required=True, choices=("f32", "f64"))
    p.add_argument("--rows", nargs="+", choices=ROWS, default=list(ROWS))
    p.add_argument("--paths", nargs="+", default=None, help="subset of the paths of each row")
    p.add_argument("--sites", nargs="+", type=int, default=[1, 8])
    p.add_argument("--points", nargs="+", type=int, default=[4096, 262144])
    p.add_argument("--fast-math", nargs="+", type=int, choices=(0, 1), default=[0, 1])
    p.add_argument("--reuse", nargs="+", type=int, default=[1], help="evaluations per point and site in one launch")
    p.add_argument("--rounds", type=int, default=7,
                   help="rounds, fixed before the run; each runs every path once in random order")
    p.add_argument("--repeats", type=int, default=100, help="warm launches per process")
    p.add_argument("--seed", type=int, default=20261224, help="seed of the path order")
    p.add_argument("--python", default=sys.executable, help="interpreter of the workers (this one by default)")
    p.add_argument("--base-python", default=None, help="interpreter of another wheel, for the null row")
    p.add_argument("--worker-timeout", type=float, default=1800.0)
    p.add_argument("--device-memory-gib", type=float, default=8.0, help="largest field storage of a cell")
    p.add_argument("--host-memory-gib", type=float, default=16.0, help="largest host memory of a process")
    p.add_argument("--dry-run", action="store_true", help="print the size of the run and stop")
    p.add_argument("--out", required=True, help="a new file: one run per file")
    p.set_defaults(function=run)
    p = commands.add_parser("table")
    p.add_argument("files", nargs="+")
    p.add_argument("--run", nargs="+", default=None, help="run ids to read, when a cell is in several runs")
    p.add_argument("--path", dest="path_filter", default=None, help="numerator path (all paths by default)")
    p.add_argument("--against", default="op", help="path in the denominator (the null row uses 'base')")
    p.add_argument("--margin-warm", type=float, default=0.03)
    p.add_argument("--margin-compile", type=float, default=0.05)
    p.set_defaults(function=table)
    p = commands.add_parser("worker")
    for name, kind in (("arch", str), ("dtype", str), ("row", str), ("path", str), ("sites", int), ("points", int),
                       ("fast-math", int), ("reuse", int), ("repeats", int), ("round", int), ("position", int),
                       ("run-id", str), ("seed", int), ("rounds", int)):
        p.add_argument("--" + name, type=kind, required=True)
    p.set_defaults(function=worker)
    args = parser.parse_args()
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
