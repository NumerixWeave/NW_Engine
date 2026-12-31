# Copyright 2026 Shmuel Osovski. Licensed under the Apache License, Version 2.0.
"""Isolated mechanics microbenchmarks for the NW engine."""
import argparse
import ctypes
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback
import zlib

import numpy as np
import taichi as ti
from taichi.nw import solvers

import meshpatch


PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
ROWS = ("T-inverse3", "T-inverse3-nan", "T-inverse3-wrapped", "T-mandel", "T-full", "T-isotropic", "E1-hex8", "E1-tet4", "E1-tet10", "E1-hex20",
        "E2-hex8", "E2-tet4", "E2-tet10", "E2-hex20",
        "E3-hex8", "E3-tet4", "E3-tet10", "E3-hex20", "S1-polish", "S1-unpolished",
        "S1-direct-polish", "S1-direct-unpolished", "S2-full",
        "S2-apply", "S3-simplex", "S3-curvature", "G-compact", "G-isotropic", "L-factor3", "L-factor5",
        "L-solve3", "L-solve5", "U-elementwise_max", "U-clamp_upper", "U-add_abs", "U-lincomb",
        "U-add_abs-vector", "U-lincomb-ndarray", "U-lincomb-diagonal")


# Local nodes and quadrature points per element.
ELEMENT_COUNTS = {"hex8": (8, 8), "hex20": (20, 8), "tet4": (4, 1), "tet10": (10, 4)}
PK1_ROWS = tuple(f"{op}-{kind}" for op in ("pk1", "pk1col") for kind in ELEMENT_COUNTS)
STIFFCOL_ROWS = tuple("stiffcol-" + kind for kind in ELEMENT_COUNTS)
STIFFASM_ROWS = tuple("stiffasm-" + kind for kind in ELEMENT_COUNTS)
ASSEMBLY_ROWS = STIFFASM_ROWS + tuple("pk1asm-" + kind for kind in ELEMENT_COUNTS)
PK1_DIAGNOSTICS = tuple(f"{op}-{kind}" for op in ("pk1stream", "pk1unroll") for kind in ("hex8", "hex20"))
ROWS += ("stiffness-hex8", "stiffness-hex20") + PK1_ROWS + STIFFCOL_ROWS
ROWS += tuple(f"{op}-{kind}" for op in ("fbar", "cornerlen", "cfl") for kind in ("hex8", "hex20", "tet4", "tet10"))
ROWS += tuple(f"{op}-{kind}" for op in ("frame", "localjump", "tangent", "mass") for kind in ("tri3", "tri6", "quad4", "quad8"))

ROWS += tuple("K-" + name for name in (
    "green_strain", "hw_increment", "hw_pk1_jvp",
    "spatial_to_pk2", "spatial_pullback_jvp", "pk1_to_pk2_pullback", "admissible_rank1_jump",
))

ROWS += tuple("K-hw_increment_velocity-" + kind for kind in ("tet4", "hex8", "tet10", "hex20"))
ROWS += ("P-pk2_to_pk1_tangent",)

# An operation repeated on its own result over data loaded once, so that arithmetic and not memory
# decides: the number is that of the steps per point.
FUSED_ROWS = {"F-hw_increment-1": "axial", "F-hw_increment-8": "axial", "F-rank1_jump-1": "lemma", "F-rank1_jump-8": "lemma"}
ROWS += tuple(FUSED_ROWS)

# Products with the stiffness of linear elasticity on the mesh, so that a product without stored matrices can take part.
ELASTIC_ROWS = tuple("elastic-" + kind for kind in ELEMENT_COUNTS)
MATVEC_ROWS = tuple("matvec-" + kind for kind in ELEMENT_COUNTS) + ELASTIC_ROWS
# Extra paths of the E3 rows. They split the pull-back pass to show where its time goes:
# "reread" loads the reference table again for each op instead of holding it over the point,
# "grad" uses the pull-back only for the gradient and "force" only for the force.
# "native" and "native-reread" are "op" and "reread" with the native bodies of the gradient and the force;
# "native-all" is "native" with that of the map too.
E3_SPLIT_PATHS = ("reread", "grad", "force", "native", "native-reread", "native-all")
# Other formulations and layouts of the same operation, each compared with the reference.
VARIANT_PATHS = ("soa", "row", "rowmap", "matrixfree")
ROWS += MATVEC_ROWS

SBLOCK_ROWS = tuple("sblock-" + kind for kind in ELEMENT_COUNTS)
# The same blocks on a distorted mesh: every element has gradients of its own.
SGEOM_ROWS = tuple("sgeom-" + kind for kind in ELEMENT_COUNTS)
# Rows with no second implementation to compare with: timing and counters only.
TIMING_ROWS = ("trust-well",)
ROWS += SBLOCK_ROWS + SGEOM_ROWS + TIMING_ROWS + ("status-stats",)
# One implicit step of a J2 law with seven local unknowns, with and without its tangent.
LOCAL_STATE_ROWS = ("S4-tangent", "S4-update")
ROWS += LOCAL_STATE_ROWS
# Extra paths of these rows: (loop, elimination). "library" is that of "op"; see "Local state with seven
# unknowns" in the README for the loops.
LOCAL_STATE_VARIANTS = {
    "two-pass": ("two-pass", "native"),
    "after": ("two-pass-after", "native"),
    "allcolumns": ("two-pass", "native-all"),
    "nobounds": ("two-pass-nobounds", "native"),
    "inline": ("two-pass", "float"),
    "noequal": ("two-pass", "float-noequal"),
    "refbody": ("two-pass", "reference"),
    "bits": ("two-pass", "bits"),
    "shift": ("two-pass", "shift"),
    "call": ("library", "call"),
    "op-floatcmp": ("library", "float"),
    "op-shift": ("library", "shift"),
    "flat": ("flat", "native"),
    "flat-bits": ("flat", "bits"),
    "flat-shift": ("flat", "shift"),
    "flat-after": ("flat-after", "native"),
    "flat-after-bits": ("flat-after", "bits"),
    "flat-after-shift": ("flat-after", "shift"),
}
# Largest accepted difference from the reference, relative to the largest entry of the field, and
# largest share of points with another iteration count. Statuses must all be 0.
LOCAL_STATE_LIMITS = {"f64": 1e-8, "f32": 1e-2}
LOCAL_STATE_OTHER_COUNTS = 0.02


def local_state_variants(row):
    """The extra paths of ``row``: without a tangent there is nothing to do after the loop and one column only."""
    if row == "S4-tangent":
        return tuple(LOCAL_STATE_VARIANTS)
    return tuple(name for name in LOCAL_STATE_VARIANTS if "after" not in name and name != "allcolumns")


def validate_local_state(reference, values, dtype):
    """Raise unless every status is 0 and the results are those of the reference to the limits above."""
    for name, value in values.items():
        expected = reference[name]
        if name == "status":
            failed = int(np.count_nonzero(value) + np.count_nonzero(expected))
            if failed:
                raise ValueError(f"local state: {failed} nonzero statuses")
        elif name == "iterations":
            share = float(np.mean(value != expected))
            if share > LOCAL_STATE_OTHER_COUNTS:
                raise ValueError(f"local state: another iteration count at {share:.1%} of the points")
        else:
            error = float(np.abs(value.astype(np.float64) - expected).max() / np.abs(expected).max())
            if not error <= LOCAL_STATE_LIMITS[dtype]:
                raise ValueError(f"local state: {name} differs from the reference by {error:.1e}")
# An element pass on a mesh that arrives in a good or in a random numbering. "meshlaw" adds local
# iterations and a stored state per point. Opt-in rows: a sweep without --rows leaves them out.
MESH_ROWS = tuple(f"{family}-{kind}-{numbering}" for family in ("mesh", "meshlaw")
                  for kind in ELEMENT_COUNTS for numbering in meshpatch.ROW_NUMBERINGS)
# Element kinds with a mesh-for path.
MESHFOR_KINDS = ("tet4", "hex8")
# Paths of those rows whose own result is compared with the reference.
MESH_VARIANTS = ("rcm", "morton", "follow", "aos", "patch", "meshfor", "meshfor-nocache")
TRUST_MATRIX = [[4., 1., 0., 0.], [1., 3., 1., 0.], [0., 1., 2., .5], [0., 0., .5, 1.]]
TRUST_TOLERANCE = {"f32": 1e-4, "f64": 1e-10}
# Largest accepted difference between reference and op, in ulp of the largest output, for the
# rows that fail on it. Integer outputs of these rows must be equal.
COMPARISON_GATES = {"sblock": 64, "sgeom": 4096, "matvec": 4096, "elastic": 4096, "status": 0, "mesh": 4096, "meshlaw": 4096}


def validate_trust(values, rhs, tolerance):
    """Raise unless every point ended with status 0 at a finite stationary point of the row's energy."""
    x = values["x"].astype(np.float64)
    failures = int(np.count_nonzero(values["status"]))
    if failures or not np.isfinite(x).all():
        raise ValueError(f"trust-well: {failures} nonzero statuses, finite x: {bool(np.isfinite(x).all())}")
    gradient = x @ np.array(TRUST_MATRIX) + (x * x).sum(axis=1, keepdims=True) * x - rhs.astype(np.float64)
    worst = float(np.abs(gradient).max())
    if not worst <= 4 * tolerance:
        raise ValueError(f"trust-well: largest gradient entry {worst:.3e} exceeds 4 x {tolerance:.0e}")
    return worst


def gate_comparison(row, comparison):
    """Raise when a gated row's op differs from its reference by more than COMPARISON_GATES allows."""
    limit = COMPARISON_GATES.get(row.split("-")[0])
    if limit is None or comparison is None:
        return
    for name, record in comparison.items():
        if record.get("different_values", 0) or record.get("max_diff_ulp", 0) > limit:
            raise ValueError(f"{row}: output {name} differs from the reference beyond {limit} ulp: {record}")

NEWTON_ROWS = ("N-iters", "N-inverse", "N-nofallback", "N-nolinesearch", "N-nobounds",
               "N-nofinite", "N-bare", "N-refstop")


# Bytes of the spare field allocated before the fields of a row, per --placements step. No multiple
# of the 32 MiB blocks of the CUDA memory pool, so the fields fill the pool differently each time.
PLACEMENT_STEP = 11 << 20
# A record is marked unstable when its 90th percentile exceeds its fastest sample by this factor,
# and a row when the medians of its placements differ by it.
UNSTABLE_SPREAD = 1.25


def pool_reserved_mib():
    """MiB that the CUDA memory pool of the fields has from the driver, or None if it cannot be read."""
    reserved_mem_current = 5
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        device, pool, value = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_uint64()
        if (driver.cuDeviceGet(ctypes.byref(device), ctypes.c_int(0))
                or driver.cuDeviceGetDefaultMemPool(ctypes.byref(pool), device)
                or driver.cuMemPoolGetAttribute(pool, ctypes.c_int(reserved_mem_current), ctypes.byref(value))):
            return None
    except (AttributeError, OSError):
        return None
    return value.value / 2**20


def timing_record(samples, calls, launched, synced):
    """The timing fields of a record, with what tells a slow kernel from a slow launch."""
    ordered = sorted(samples)
    p90 = ordered[math.ceil(0.9*len(ordered)) - 1]
    grows = launched is not None and synced is not None and launched != synced
    return dict(warm_min_s=ordered[0], warm_median_s=statistics.median(ordered), warm_p90_s=p90, warm_max_s=ordered[-1],
                call_median_s=statistics.median(calls), pool_reserved_mib_launched=launched,
                pool_reserved_mib_synced=synced, unstable=bool(grows or p90 > UNSTABLE_SPREAD*ordered[0]))


def report_unstable(records):
    """One line for each row, path and dtype whose time depends on the sample or on the placement of its fields."""
    groups = {}
    for record in records:
        if "warm_median_s" in record:
            groups.setdefault((record["row"], record["path"], record["dtype"], record["points"]), []).append(record)
    lines = []
    for key, group in groups.items():
        medians = [record["warm_median_s"] for record in group]
        if max(medians) > UNSTABLE_SPREAD*min(medians) or any(record.get("unstable") for record in group):
            fastest = min(record["warm_min_s"] for record in group)
            shown = " ".join(f"{1e3*median:.4f}" for median in medians)
            lines.append(f"unstable {' '.join(map(str, key))}: medians {shown} ms, fastest sample {1e3*fastest:.4f} ms")
    return lines


def unchanged():
    pass


ACTION_SHAPES = {
    "A-sym_outer": ((3, 3), (3,), (3,)),
    "A-jump_basis": ((6, 3), (3,)),
    "A-axial": ((3,), (3, 3)),
    "A-hat": ((3, 3), (3,)),
    "A-cofactor": ((3, 3), (3, 3)),
    "A-congruence": ((3, 3), (3, 3), (3, 3)),
    "A-voigt_average_bulk_modulus": ((), (6, 6)),
    "A-low_rank_update_apply": ((6,), (6, 6), (6,), (), (6, 6), (6,)),
}
ROWS += tuple(ACTION_SHAPES)


def action_case(row, count, fp, dtype, rng):
    def allocate(shape):
        if len(shape) == 2:
            return ti.Matrix.field(*shape, fp, shape=count)
        if shape:
            return ti.Vector.field(shape[0], fp, shape=count)
        return ti.field(fp, shape=count)

    result, *inputs = ACTION_SHAPES[row]
    out = allocate(result)
    traceful = (True, True, True, False, False, False)
    args = [allocate(shape) for shape in inputs]
    for index, (data, shape) in enumerate(zip(args, inputs)):
        values = rng.uniform(-1, 1, (count, *shape)).astype(dtype)
        if row == "A-low_rank_update_apply" and index == 4:
            # The first component is omega0, the rest are activation flags.
            values[:, 1:] = values[:, 1:] > 0
        data.from_numpy(values)

    @ti.kernel
    def run(path: ti.template()):
        for p in range(count):
            if ti.static(path == "copy"):
                # Fold every input component into a result-sized store.
                total = ti.cast(0, fp)
                for k in ti.static(range(len(inputs))):
                    if ti.static(len(inputs[k]) == 0):
                        total += args[k][p]
                    else:
                        total += args[k][p].sum()
                if ti.static(len(result) == 2):
                    out[p] = ti.Matrix.zero(fp, result[0], result[1]) + total
                elif ti.static(len(result) == 1):
                    out[p] = ti.Vector.zero(fp, result[0]) + total
                else:
                    out[p] = total
            elif ti.static(row == "A-sym_outer"):
                if ti.static(path == "op"):
                    out[p] = ti.nw.tensors.sym_outer(args[0][p], args[1][p])
                else:
                    out[p] = (args[0][p].outer_product(args[1][p]) + args[1][p].outer_product(args[0][p])) * ti.cast(0.5, fp)
            elif ti.static(row == "A-jump_basis"):
                if ti.static(path == "op"):
                    out[p] = ti.nw.tensors.jump_basis(args[0][p])
                else:
                    basis = ti.Matrix.zero(fp, 6, 3)
                    for b in ti.static(range(6)):
                        i, j = ti.static(PAIRS[b])
                        scale = ti.cast(1, fp)
                        if ti.static(i != j):
                            scale = ti.sqrt(ti.cast(2, fp))
                        for m in ti.static(range(3)):
                            val = ti.cast(0, fp)
                            if ti.static(i == m):
                                val += args[0][p][j]
                            if ti.static(j == m):
                                val += args[0][p][i]
                            basis[b, m] = scale * ti.cast(0.5, fp) * val
                    out[p] = basis
            elif ti.static(row == "A-axial"):
                if ti.static(path == "op"):
                    out[p] = ti.nw.tensors.axial(args[0][p])
                else:
                    A = args[0][p]
                    out[p] = ti.cast(0.5, fp) * ti.Vector([A[2, 1]-A[1, 2], A[0, 2]-A[2, 0], A[1, 0]-A[0, 1]])
            elif ti.static(row == "A-hat"):
                if ti.static(path == "op"):
                    out[p] = ti.nw.tensors.hat(args[0][p])
                else:
                    v = args[0][p]
                    z = ti.cast(0, fp)
                    out[p] = ti.Matrix([[z, -v[2], v[1]], [v[2], z, -v[0]], [-v[1], v[0], z]])
            elif ti.static(row == "A-cofactor"):
                if ti.static(path == "op"):
                    out[p] = ti.nw.tensors.cofactor(args[0][p])
                else:
                    A = args[0][p]
                    B = ti.Matrix.zero(fp, 3, 3)
                    for i, j in ti.static(ti.ndrange(3, 3)):
                        r, s = (i+1)%3, (i+2)%3
                        u, v = (j+1)%3, (j+2)%3
                        B[i, j] = A[r, u]*A[s, v] - A[r, v]*A[s, u]
                    out[p] = B
            elif ti.static(row == "A-congruence"):
                if ti.static(path == "op"):
                    out[p] = ti.nw.tensors.congruence(args[0][p], args[1][p])
                else:
                    out[p] = args[1][p] @ args[0][p] @ args[1][p].transpose()
            elif ti.static(row == "A-voigt_average_bulk_modulus"):
                if ti.static(path == "op"):
                    out[p] = ti.nw.tensors.voigt_average_bulk_modulus(args[0][p])
                else:
                    total = ti.cast(0, fp)
                    for i, j in ti.static(ti.ndrange(3, 3)):
                        total += args[0][p][i, j]
                    out[p] = total / ti.cast(9, fp)
            elif ti.static(row == "A-low_rank_update_apply"):
                C, x, g = args[0][p], args[1][p], args[2][p]
                V, flags = args[3][p], args[4][p]
                one = ti.cast(1, fp)
                if ti.static(path == "op"):
                    w = ti.Vector.zero(fp, 6)
                    w[0] = flags[0] - g
                    for b in ti.static(range(1, 6)):
                        if ti.static(traceful[b]):
                            w[b] = (one - g) * flags[b]
                    out[p] = ti.nw.tensors.low_rank_update_apply(C, x, g, V, w)
                else:
                    y = g * (C @ x)
                    for b in ti.static(range(1, 6)):
                        if ti.static(traceful[b]):
                            if flags[b] > 0:
                                mode = ti.Vector([V[j, b] for j in ti.static(range(6))])
                                y += ((one - g) * mode.dot(x)) * mode
                    first = ti.Vector([V[j, 0] for j in ti.static(range(6))])
                    y += ((flags[0] - g) * first.dot(x)) * first
                    out[p] = y

    return run, unchanged, {"result": out}


# T-inverse3-nan: the op with on_failure="nan". T-inverse3-wrapped: the op
# with the default zero fill, then a runtime branch (if the status is not zero)
# that writes NaN for callers that detect nonfinite values. The "op" paths of
# these two rows measure what the keyword saves. Point p is singular (a zero
# last row) when p % INVERSE3_FAILURE_PERIOD is the last index, in all three
# rows; benchmark() checks and then masks those points before comparing.
INVERSE3_FAILURE_PERIOD = 64
INVERSE3_STATUS_SINGULAR = 19


def inverse3_failing(n):
    return np.arange(n) % INVERSE3_FAILURE_PERIOD == INVERSE3_FAILURE_PERIOD - 1


def inverse3_case(row, n, fp, dtype, rng):
    A, inverse = [ti.Matrix.field(3, 3, fp, shape=n) for _ in range(2)]
    det = ti.field(fp, shape=n)
    status = ti.field(ti.i32, shape=n)
    # Strict diagonal dominance keeps the stock inverse defined except at the
    # failing points, whose zero row makes every determinant product exactly 0.
    data = (np.eye(3) + rng.uniform(-0.25, 0.25, (n, 3, 3))).astype(dtype)
    data[inverse3_failing(n), 2, :] = 0
    A.from_numpy(data)

    # The quiet NaN from its bits, which fast math cannot fold away.
    nan_type, nan_bits = (ti.i32, 0x7FC00000) if fp == ti.f32 else (ti.i64, 0x7FF8000000000000)

    @ti.kernel
    def run(path: ti.template()):
        for p in range(n):
            X = A[p]
            if ti.static(path == "op" and row == "T-inverse3"):
                inverse[p], det[p], status[p] = ti.nw.tensors.inverse3_det(X)
            elif ti.static(path == "op" and row == "T-inverse3-nan"):
                inverse[p], det[p], status[p] = ti.nw.tensors.inverse3_det(X, on_failure="nan")
            elif ti.static(path == "op"):
                B, J, code = ti.nw.tensors.inverse3_det(X)
                if code != 0:
                    nan = ti.bit_cast(nan_type(nan_bits), fp)
                    for i, j in ti.static(ti.ndrange(3, 3)):
                        B[i, j] = nan
                inverse[p], det[p], status[p] = B, J, code
            elif ti.static(path == "reference"):
                inverse[p] = X.inverse()
                det[p] = X.determinant()
                status[p] = 0
            else:
                inverse[p], det[p], status[p] = X, X[0, 0], 0

    return run, unchanged, {"inverse": inverse, "det": det, "status": status}


def inverse3_mask(row, path, values, failing):
    """Check the failing points of an "op" path, then zero their inverse and
    status in every path, where stock inversion is not finite and reports no
    status. The inverse and status of singular points then compare equal.
    Their determinants are still compared."""
    if path == "op":
        code, bits = values["status"], values["inverse"].view(np.uint32 if values["inverse"].dtype == np.float32 else np.uint64)
        if np.any(code[~failing]) or np.any(code[failing] != INVERSE3_STATUS_SINGULAR):
            raise AssertionError(f"{row}: statuses {histogram(code)} for {int(failing.sum())} singular points")
        nan = 0x7FC00000 if bits.dtype == np.uint32 else 0x7FF8000000000000
        fill = 0 if row == "T-inverse3" else nan
        if np.any(bits[failing] != fill):
            raise AssertionError(f"{row}: unexpected inverse at a singular point")
    masked = dict(values)
    masked["inverse"] = np.where(failing[:, None, None], 0, values["inverse"]).astype(values["inverse"].dtype)
    masked["status"] = np.where(failing, 0, values["status"]).astype(values["status"].dtype)
    return masked


def tensor_case(row, n, fp, dtype, rng):
    if row.startswith("T-inverse3"):
        return inverse3_case(row, n, fp, dtype, rng)
    form = row.split("-")[1]
    F, S, G, out = [ti.Matrix.field(3, 3, fp, shape=n) for _ in range(4)]
    order = {"mandel": 6, "full": 9, "isotropic": 1}[form]
    C = ti.Matrix.field(order, order, fp, shape=1 if form == "isotropic" else n)
    # Generate the same Mandel tangent for the two storage layouts.
    indices = [next(k for k, pair in enumerate(PAIRS) if pair in ((i, j), (j, i)))
               for i, j in itertools.product(range(3), repeat=2)]
    basis = np.eye(6)[indices] / np.sqrt(np.where(np.array(indices) < 3, 1, 2))[:, None]

    F.from_numpy((np.eye(3) + rng.normal(0, .1, (n, 3, 3))).astype(dtype))
    s = rng.uniform(-1, 1, (n, 3, 3)).astype(dtype)
    S.from_numpy((s + s.transpose(0, 2, 1)) * .5)
    G.from_numpy(rng.uniform(-1, 1, (n, 3, 3)).astype(dtype))
    if form != "isotropic":
        m = rng.uniform(-.2, .2, (n, 6, 6)).astype(dtype)
        m = (m + m.transpose(0, 2, 1)) * .5 + np.eye(6, dtype=dtype)
        C.from_numpy((basis.astype(dtype) @ m @ basis.T.astype(dtype)) if form == "full" else m)

    # tifem/tests/integration/manager/test_grouped_stateless_hyperelastic.py:145-150,
    # and test_grouped_oriented_elastic.py:233-237 for stored C, translated from NumPy.
    @ti.func
    def reference(f, s, g, i):
        h = f.transpose() @ g
        e = .5 * (h + h.transpose())
        ds = ti.Matrix.zero(fp, 3, 3)
        if ti.static(form == "isotropic"):
            ds = 2.0 * e.trace() * ti.Matrix.identity(fp, 3) + 6.0 * e
        elif ti.static(form == "full"):
            for j, k, a, b in ti.static(ti.ndrange(3, 3, 3, 3)):
                ds[j, k] += C[i][3*j+k, 3*a+b] * e[a, b]
        else:
            strain = ti.Vector([e[a, b] * (1.0 if a == b else 2**.5)
                                for a, b in ti.static(PAIRS)])
            stress = C[i] @ strain
            for k in ti.static(range(6)):
                a, b = ti.static(PAIRS[k])
                ds[a, b] = stress[k] / ti.static(1.0 if a == b else math.sqrt(2))
                ds[b, a] = ds[a, b]
        return g @ s + f @ ds

    @ti.kernel
    def run(path: ti.template()):
        for i in out:
            f, s, g = F[i], S[i], G[i]
            if ti.static(path == "copy"):
                value = f + s + g
                if ti.static(form != "isotropic"):
                    value += C[i].sum()
                out[i] = value
            elif ti.static(path == "reference"):
                out[i] = reference(f, s, g, i)
            elif ti.static(form == "isotropic"):
                out[i], _ = ti.nw.tensors.two_point_tangent_apply_isotropic(f, s, 2., 3., g)
            else:
                out[i], _ = ti.nw.tensors.two_point_tangent_apply(f, s, C[i], g)

    return run, unchanged, {"dP": out}


# ticonstit/Microstructure/multiphase/kks_coupling.py:185-242, binary species j=0.
@ti.func
def kks_residual(x, p):
    c, rt_vm = p[0], p[7]
    phi = ti.Vector([p[1], p[2], p[3]])
    eq = ti.Vector([p[4], p[5], p[6]])
    mu = ti.Vector([rt_vm * (ti.log(x[k]) + ti.log(eq[2] / eq[k])
                             - ti.log((1 - eq[2]) / (1 - eq[k])) - ti.log(1 - x[k]))
                    for k in ti.static(range(2))])
    return ti.Vector([-c + x[0]*phi[0] + x[1]*phi[1] + x[2]*phi[2], mu[0] - mu[1],
                      -rt_vm * (ti.log(x[2]) - ti.log(1 - x[2])) + mu[1]])


@ti.func
def kks_jacobian(x, p):
    d = ti.Vector([p[7] * (1 / (1 - x[k]) + 1 / x[k]) for k in ti.static(range(3))])
    return ti.Matrix([[p[1], p[2], p[3]], [d[0], -d[1], 0.], [0., d[1], -d[2]]])


# ticonstit/Microstructure/multiphase/kks_coupling.py:126-132,163-271.
@ti.func
def in_bounds(x, lo, hi):
    inside = True
    for k in ti.static(range(3)):
        inside = inside and x[k] >= lo and x[k] <= hi
    return inside


@ti.func
def kks_reference(seed, p, lo, tol, fp: ti.template(), refstop: ti.template()):
    c, T, R, Vm = p[0], p[7], 1.0, 1.0
    phis = ti.Vector([p[1], p[2], p[3]])
    c_i_eq = ti.Matrix([[p[4]], [p[5]], [p[6]]])
    c_i = ti.Matrix([[seed[0]], [seed[1]], [seed[2]]])
    hi = 1.0 - lo
    j = ti.static(0)
    for k in ti.static(range(3)):
        c_i[k, j] = ti.min(ti.max(c_i[k, j], lo), hi)
    concentrations_vector = ti.Vector.zero(fp, 3)
    if ti.static(refstop):
        concentrations_vector = c_i[:, j]
    stepper = 0
    conv = True
    failed = False
    while stepper < ti.static(33 if refstop else 32) and conv:
        R_i_j = ti.Matrix(
            [
                [-c + c_i[0, 0] * phis[0] + c_i[1, 0] * phis[1] + c_i[2, 0] * phis[2]],
                [
                    R
                    * T
                    * (
                        ti.log(c_i[0, 0])
                        + ti.log(c_i_eq[2, 0] / c_i_eq[0, 0])
                        - ti.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[0, 0]))
                        - ti.log(1 - c_i[0, 0])
                    )
                    / Vm
                    - R
                    * T
                    * (
                        ti.log(c_i[1, 0])
                        + ti.log(c_i_eq[2, 0] / c_i_eq[1, 0])
                        - ti.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[1, 0]))
                        - ti.log(1 - c_i[1, 0])
                    )
                    / Vm
                ],
                [
                    -R * T * (ti.log(c_i[2, 0]) - ti.log(1 - c_i[2, 0])) / Vm
                    + R
                    * T
                    * (
                        ti.log(c_i[1, 0])
                        + ti.log(c_i_eq[2, 0] / c_i_eq[1, 0])
                        - ti.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[1, 0]))
                        - ti.log(1 - c_i[1, 0])
                    )
                    / Vm
                ],
            ]
        )
        F = R_i_j[:, j]
        if ti.static(refstop):
            # Stopping test of solvers._newton_loop (unpolished).
            norm = ti.nw.solvers._residual_norm(F, 3)
            if not ti.nw.solvers._all_finite(F, 3, fp):
                failed = True
                break
            if norm <= tol:
                conv = False
                break
            if stepper == 32:
                break
        jacobian_total = ti.Matrix(
            [
                [phis[0], phis[1], phis[2]],
                [
                    R * T * (1 / (1 - c_i[0, 0]) + 1 / c_i[0, 0]) / Vm,
                    -R * T * (1 / (1 - c_i[1, 0]) + 1 / c_i[1, 0]) / Vm,
                    0,
                ],
                [
                    0,
                    R * T * (1 / (1 - c_i[1, 0]) + 1 / c_i[1, 0]) / Vm,
                    -R * T * (1 / (1 - c_i[2, 0]) + 1 / c_i[2, 0]) / Vm,
                ],
            ]
        )
        J = ti.Matrix.zero(fp, 3, 3)
        for row in range(3):
            for col in range(3):
                J[row, col] = jacobian_total[row, j * 3 + col]
        J_inv = J.inverse()
        delta_c = J_inv @ F
        trial = ti.Vector.zero(fp, 3)
        for k in ti.static(range(3)):
            trial[k] = c_i[k, j] - delta_c[k]
        # Halving keeps the direction; past 2**-60 a step still leaving the box points out of it.
        halvings = 0
        while not in_bounds(trial, lo, hi) and halvings < 60:
            delta_c *= 0.5
            for k in ti.static(range(3)):
                trial[k] = c_i[k, j] - delta_c[k]
            halvings += 1
        if not in_bounds(trial, lo, hi):
            failed = True
            for k in ti.static(range(3)):
                trial[k] = c_i[k, j]
        for k in ti.static(range(3)):
            c_i[k, j] = trial[k]
            concentrations_vector[k] = trial[k]
        if ti.static(not refstop):
            F_norm = F.norm()
            conv = F_norm > tol and ti.abs(F).max() > tol
            if ti.math.isnan(F_norm) or ti.math.isinf(F_norm):
                failed = True
        if failed:
            conv = False
        stepper += 1
    return concentrations_vector, ti.cast(failed or conv, ti.i32), stepper


NEWTON_TOLERANCE = {np.float32: 1e-6, np.float64: 1e-12}


# solvers._small_direction, specialized to order three for N-nofinite.
def direction_without_solution_check(J, r, n, dt):
    i32 = solvers._primitive_types.i32
    zero = solvers._Expr(0.0, dtype=dt)
    one = solvers._Expr(1.0, dtype=dt)
    init = solvers._impl.expr_init
    a = [[solvers._at(J, i, j) for j in range(n)] for i in range(n)]
    finite = init(solvers._all_of_finite([a[i][j] for i in range(n) for j in range(n)], dt))
    bad_input = solvers._Expr(solvers.STATUS_NONFINITE, dtype=i32)

    def larger(current, value):
        # lu_factor's max: the candidate wins only if strictly larger.
        return solvers._ops.select(value > current, value, current)

    tol = solvers._Expr(solvers._LU_DEFAULT_PIVOT_TOL[solvers._float_key(dt)], dtype=dt)
    # Row maxima, a zero maximum read as one, and their reciprocals.
    inv_rows = []
    for i in range(n):
        m = zero
        for j in range(n):
            m = larger(m, solvers._ops.abs(a[i][j]))
        m = init(m)
        inv_rows.append(init(one / solvers._ops.select(m > zero, m, one)))
    # Augmented rows of R = D_r^{-1} J | D_r^{-1} r.
    rows = [[init(a[i][j] * inv_rows[i]) for j in range(n)] + [init(solvers._at(r, i) * inv_rows[i])] for i in range(n)]
    col_max = []
    for j in range(n):
        m = zero
        for i in range(n):
            m = larger(m, solvers._ops.abs(rows[i][j]))
        m = init(m)
        col_max.append(init(solvers._ops.select(m > zero, m, one)))
    passed = None
    inv_pivots = []
    for k in range(n):
        if k < n - 1:
            # First row p >= k of largest |R_pk| (lu_factor starts from 0 and row k).
            best = solvers._Expr(k, dtype=i32)
            best_value = zero
            for p in range(k, n):
                magnitude = init(solvers._ops.abs(rows[p][k]))
                take = magnitude > best_value
                best_value = init(solvers._ops.select(take, magnitude, best_value))
                best = init(solvers._ops.select(take, solvers._Expr(p, dtype=i32), best))
            # Exchange rows k and best, as lu_factor does (columns k.. and the right-hand side).
            old_k = rows[k]
            new_k = []
            for c in range(k, n + 1):
                value = old_k[c]
                for p in range(k + 1, n):
                    value = solvers._ops.select(best == p, rows[p][c], value)
                new_k.append(init(value))
            for p in range(k + 1, n):
                rows[p] = rows[p][:k] + [init(solvers._ops.select(best == p, old_k[c], rows[p][c])) for c in range(k, n + 1)]
            rows[k] = old_k[:k] + new_k
        pivot = rows[k][k]
        ok = solvers._ops.abs(pivot) > tol * col_max[k]
        passed = ok if passed is None else passed & ok
        inv_pivot = init(one / pivot)
        inv_pivots.append(inv_pivot)
        for p in range(k + 1, n):
            f = init(rows[p][k] * inv_pivot)
            rows[p] = rows[p][: k + 1] + [init(rows[p][c] - f * rows[k][c]) for c in range(k + 1, n + 1)]
    z = [None] * n
    for step in range(n):
        i = n - 1 - step
        acc = rows[i][n]
        for j in range(i + 1, n):
            acc = acc - rows[i][j] * z[j]
        z[i] = init(acc * inv_pivots[i])
    computed = solvers._all_of_finite(inv_rows + inv_pivots, dt)
    status = solvers._ops.select(
        finite,
        solvers._ops.select(passed, solvers._Expr(solvers.STATUS_OK, dtype=i32), solvers._Expr(solvers.STATUS_ZERO_PIVOT, dtype=i32)),
        bad_input,
    )
    exact = solvers._ops.select(finite, solvers._ops.select(computed, solvers._Expr(1, dtype=i32), solvers._Expr(0, dtype=i32)), solvers._Expr(1, dtype=i32))
    p = solvers._make_matrix([-z[i] for i in range(n)], dt)
    return init(status), p, init(exact)


# S1 specialization of solvers._newton_loop. Static row switches produce
# separate kernels with the same stopping test and polishing pass.
@ti.func
def diagnostic_loop(x0, params, tol, fp: ti.template(), row: ti.template()):
    lower = ti.Vector([tol, tol, tol])
    upper = ti.Vector([1-tol, 1-tol, 1-tol])
    x = x0
    r = kks_residual(x, params)
    rho = solvers._residual_norm(r, 3)
    finite_try = True
    if ti.static(row not in ("N-nofinite", "N-bare")):
        finite_try = solvers._all_finite(r, 3, fp)
    status = solvers._status_of(finite_try, rho, tol)
    if ti.static(row not in ("N-nobounds", "N-bare")):
        if not solvers._inside(x, lower, upper, 3, fp, (True, True)):
            status = solvers.STATUS_OUTSIDE_BOUNDS
    iters = 0
    x_try, r_try, rho_try = x, r, rho
    running = 1
    while running == 1:
        iterate = 0
        if status == solvers.STATUS_ITERATION_LIMIT and iters < 32:
            iterate = 1
        final = 0
        if status == solvers.STATUS_OK:
            final = 1
        if iterate == 0 and final == 0:
            running = 0
        else:
            J = kks_jacobian(x, params)
            fstatus = 0
            p = solvers._zeros(3, fp)
            if ti.static(row in ("N-inverse", "N-bare")):
                p = -(J.inverse() @ r)
            else:
                exact = 1
                if ti.static(row == "N-nofinite"):
                    fstatus, p, exact = direction_without_solution_check(J, r, 3, fp)
                else:
                    fstatus, p, exact = solvers._small_direction(J, r, 3, fp)
                if ti.static(row != "N-nofallback"):
                    if exact == 0:
                        fallback = solvers.lu_factor(J)
                        fstatus = fallback.status
                        p = -solvers.lu_solve(fallback, r)
            if final == 1:
                running = 0
                x_polished = x + p
                if ti.static(row in ("N-nobounds", "N-bare")):
                    if fstatus == solvers.STATUS_OK:
                        x = x_polished
                else:
                    if fstatus == solvers.STATUS_OK and solvers._inside(x_polished, lower, upper, 3, fp, (True, True)):
                        x = x_polished
            else:
                iters += 1
                if fstatus != solvers.STATUS_OK:
                    status = solvers._shared_status(fstatus)
                else:
                    alpha = ti.cast(1, fp)
                    if ti.static(row not in ("N-nobounds", "N-bare")):
                        halvings = 0
                        inside = solvers._inside(x + alpha * p, lower, upper, 3, fp, (True, True))
                        while halvings < 60 and not inside:
                            alpha *= 0.5
                            halvings += 1
                            inside = solvers._inside(x + alpha * p, lower, upper, 3, fp, (True, True))
                        if not inside:
                            status = solvers.STATUS_OUTSIDE_BOUNDS
                    if status == solvers.STATUS_ITERATION_LIMIT:
                        if ti.static(row in ("N-nolinesearch", "N-bare")):
                            x += alpha * p
                            r = kks_residual(x, params)
                            rho = solvers._residual_norm(r, 3)
                            if ti.static(row != "N-bare"):
                                finite_try = solvers._all_finite(r, 3, fp)
                            status = solvers._status_of(finite_try, rho, tol)
                        else:
                            accepted = 0
                            backtracks = 0
                            searching = 1
                            while searching == 1:
                                x_try = x + alpha * p
                                r_try = kks_residual(x_try, params)
                                rho_try = solvers._residual_norm(r_try, 3)
                                if ti.static(row != "N-nofinite"):
                                    finite_try = solvers._all_finite(r_try, 3, fp)
                                if finite_try and rho_try <= (1 - 1e-4 * alpha) * rho:
                                    accepted = 1
                                    searching = 0
                                elif backtracks < 0:
                                    alpha *= 0.5
                                    backtracks += 1
                                else:
                                    searching = 0
                            accepted = 1  # S1 uses accept_failed_step=True.
                            if accepted == 1:
                                x, r, rho = x_try, r_try, rho_try
                                status = solvers._status_of(finite_try, rho, tol)
                            else:
                                status = solvers.STATUS_LINE_SEARCH_FAILED
    return x, rho, status, iters


def newton_case(row, n, fp, dtype, rng):
    seed, out = [ti.Vector.field(3, fp, shape=n) for _ in range(2)]
    params = ti.Vector.field(8, fp, shape=n)
    status = ti.field(ti.i32, shape=n)
    p = np.tile(np.array([.3, .2, .3, .5, .16, .27, .4, 1.], dtype=dtype), (n, 1))
    p[:, 0] += rng.uniform(-.04, .04, n)
    params.from_numpy(p)
    seed.from_numpy(rng.uniform(.15, .45, (n, 3)).astype(dtype))
    tol = NEWTON_TOLERANCE[dtype]
    diagnostic = row in NEWTON_ROWS
    op_polish = row in ("S1-polish", "S1-direct-polish")
    linear_solve = "direct" if row.startswith("S1-direct-") else "pivoted"
    counts = ti.field(ti.i32, shape=n) if diagnostic else None

    @ti.kernel
    def run(path: ti.template(), counted: ti.template()):
        for i in out:
            x, data = seed[i], params[i]
            if ti.static(path == "copy"):
                out[i], status[i] = x + data.sum(), 0
            else:
                value, code, steps = x, 0, 0
                if ti.static(path == "reference" or path == "N-refstop"):
                    value, code, steps = kks_reference(x, data, tol, tol, fp, ti.static(path == "N-refstop"))
                elif ti.static(path in NEWTON_ROWS or path == "full-copy"):
                    value, _, code, steps = diagnostic_loop(x, data, tol, fp, path)
                else:
                    value, _, code, steps = ti.nw.solvers.local_newton(
                        x, data, kks_residual, kks_jacobian, lower=tol, upper=1-tol,
                        tol=tol, max_iter=32, max_backtracks=0, accept_failed_step=True,
                        polish=ti.static(path == "polished" or (path == "op" and op_polish)),
                        linear_solve=linear_solve)
                out[i], status[i] = value, code
                if ti.static(diagnostic and counted):
                    counts[i] = steps

    if diagnostic:
        return run, counts, {"roots": out, "status": status}
    return lambda path: run(path, False), unchanged, {"roots": out, "status": status}


# ticonstit/CompositeBoxel.py:1589-1595 and bricks/implicit_local.py:236-243.
@ti.func
def condensed_reference(a, b, j, d):
    return a - b @ j.inverse() @ d


def condense_case(row, n, fp, dtype, rng):
    apply = row == "S2-apply"

    def block(m, k, diagonal=0):
        field = ti.Matrix.field(m, k, fp, shape=n)
        values = rng.uniform(-.25, .25, (n, m, k)).astype(dtype)
        if diagonal:
            values += diagonal * np.eye(m, dtype=dtype)
        field.from_numpy(values)
        return field

    A, B, J, D = block(9, 9), block(9, 3), block(3, 3, 2), block(3, 9)
    v = ti.Vector.field(9, fp, shape=n if apply else 1)
    if apply:
        v.from_numpy(rng.uniform(-1, 1, (n, 9)).astype(dtype))
    out = ti.Vector.field(9, fp, shape=n) if apply else ti.Matrix.field(9, 9, fp, shape=n)

    @ti.kernel
    def run(path: ti.template()):
        for i in out:
            a, b, j, d = A[i], B[i], J[i], D[i]
            if ti.static(path == "copy"):
                payload = b.sum() + j.sum() + d.sum()
                if ti.static(apply):
                    out[i] = v[i] + a.sum() + payload
                else:
                    out[i] = a + payload
            elif ti.static(path == "reference"):
                mat = condensed_reference(a, b, j, d)
                if ti.static(apply):
                    out[i] = mat @ v[i]
                else:
                    out[i] = mat
            else:
                factor = ti.nw.solvers.lu_factor(j)
                if ti.static(apply):
                    out[i], _ = ti.nw.solvers.condense_tangent_apply(a, b, factor, d, v[i])
                else:
                    out[i], _ = ti.nw.solvers.condense_tangent(a, b, factor, d)

    return run, unchanged, {"tangent_action" if apply else "tangent": out}


# J2 plasticity with a Voce radius R(p) = 1 + Q (1 - exp(-b p)) and two Armstrong-Frederick
# backstresses, stresses in units of the initial yield stress. Unknowns: the stress
# (xx, yy, zz, xy, xz, yz) and the plastic increment.
J2_CONSTANTS = np.array([384.61538461538464, 576.9230769230769, .5, 10., 300., 600., 10., 10.])  # G, lambda, Q, b, C1, g1, C2, g2
J2_TOLERANCE = {np.float32: 5e-6, np.float64: 1e-12}
J2_HISTORY_POINTS = 1024
_J2_WEIGHTS = np.array([1., 1., 1., 2., 2., 2.])


def j2_flow_numpy(stress, dp, X):
    G, lam, Q, b, C1, g1, C2, g2 = J2_CONSTANTS
    C, g = np.array([C1, C2]), np.array([g1, g2])
    a = 1/(1 + g*dp[:, None])
    eta = stress - (a[:, :, None]*X).sum(1)
    eta[:, :3] -= eta[:, :3].mean(1, keepdims=True)
    q = np.sqrt(1.5*(_J2_WEIGHTS*eta*eta).sum(1))
    Y = ((g*a*a)[:, :, None]*X).sum(1)
    return 1.5*eta/np.maximum(q, 1e-30)[:, None], q, (C*a).sum(1), (C*a*a).sum(1), Y, a


def j2_history(count, steps, rng):
    """Trial stress, p and both backstresses at the start of the last of ``steps`` random turning steps."""
    G, lam, Q, b, C1, g1, C2, g2 = J2_CONSTANTS
    stress, p, X = np.zeros((count, 6)), np.zeros(count), np.zeros((count, 2, 6))
    turn = rng.normal(size=(count, 6))
    for step in range(steps):
        if step:
            turn = .7*turn + .7*rng.normal(size=(count, 6))
        trial = stress + 2*G*1.5e-4*turn
        trial[:, :3] += lam*1.5e-4*turn[:, :3].sum(1, keepdims=True)
        if step == steps - 1:
            break
        x = np.concatenate([trial, np.full((count, 1), 1e-12)], axis=1)
        active = j2_flow_numpy(trial, np.zeros(count), X)[1] > 1 + Q*(1 - np.exp(-b*p))
        for _ in range(8):
            N, q, ca, caa, Y, _ = j2_flow_numpy(x[:, :6], x[:, 6], X)
            dp, decay = x[:, 6], Q*np.exp(-b*(p + x[:, 6]))
            r = np.concatenate([x[:, :6] - trial + 2*G*dp[:, None]*N, (q - dp*ca - 1 - Q + decay)[:, None]], axis=1)
            MN, NY = _J2_WEIGHTS*N, (_J2_WEIGHTS*N*Y).sum(1)
            P = np.eye(6)
            P[:3, :3] -= 1/3
            J = np.zeros((count, 7, 7))
            scale = (2*G*dp/np.maximum(q, 1e-30))[:, None]
            J[:, :6, :6] = np.eye(6) + scale[:, :, None]*(1.5*P - N[:, :, None]*MN[:, None, :])
            J[:, :6, 6] = 2*G*N + scale*(1.5*Y - N*NY[:, None])
            J[:, 6, :6], J[:, 6, 6] = MN, NY - caa - b*decay
            J[~active] = np.eye(7)
            x -= np.where(active[:, None], np.linalg.solve(J, r[:, :, None])[:, :, 0], 0)
            x[:, 6] = np.maximum(x[:, 6], 0)
        dp = np.where(active, x[:, 6], 0)
        N, _, _, _, _, a = j2_flow_numpy(x[:, :6], dp, X)
        C = np.array([C1, C2])
        X = np.where(active[:, None, None], a[:, :, None]*(X + (2/3*C*dp[:, None])[:, :, None]*N[:, None, :]), X)
        stress, p = np.where(active[:, None], x[:, :6], trial), p + dp
    return np.concatenate([trial, p[:, None], X.reshape(count, 12)], axis=1)


@ti.func
def j2_mises(s):
    return ti.sqrt(1.5*(s[0]*s[0] + s[1]*s[1] + s[2]*s[2] + 2*(s[3]*s[3] + s[4]*s[4] + s[5]*s[5])))


@ti.func
def j2_deviator(s):
    mean = (s[0] + s[1] + s[2])/3
    return ti.Vector([s[0] - mean, s[1] - mean, s[2] - mean, s[3], s[4], s[5]])


@ti.func
def j2_flow(x, state, c, fp: ti.template()):
    eta = j2_deviator(ti.Vector([x[k] for k in range(6)]))
    Y = ti.Vector.zero(fp, 6)
    ca, caa = ti.cast(0, fp), ti.cast(0, fp)
    for i in ti.static(range(2)):
        a = 1/(1 + c[5 + 2*i]*x[6])
        for k in ti.static(range(6)):
            eta[k] -= a*state[7 + 6*i + k]
            Y[k] += c[5 + 2*i]*a*a*state[7 + 6*i + k]
        ca += c[4 + 2*i]*a
        caa += c[4 + 2*i]*a*a
    q = j2_mises(eta)
    return 1.5*eta/q, q, ca, caa, Y


def j2_law(fp):
    """``(residual, jacobian, blocks)`` with params = (state, constants); blocks are (A, B, D) for the stress."""
    @ti.func
    def residual(x, params: ti.template()):
        state, c = params[0], params[1]
        N, q, ca, _caa, _Y = j2_flow(x, state, c, fp)
        r = ti.Vector.zero(fp, 7)
        for k in ti.static(range(6)):
            r[k] = x[k] - state[k] + 2*c[0]*x[6]*N[k]
        r[6] = q - x[6]*ca - 1 - c[2]*(1 - ti.exp(-c[3]*(state[6] + x[6])))
        return r

    @ti.func
    def jacobian(x, params: ti.template()):
        state, c = params[0], params[1]
        N, q, _, caa, Y = j2_flow(x, state, c, fp)
        MN = ti.Vector([N[0], N[1], N[2], 2*N[3], 2*N[4], 2*N[5]])
        NY = MN.dot(Y)
        scale = 2*c[0]*x[6]/q
        J = ti.Matrix.zero(fp, 7, 7)
        for i in ti.static(range(6)):
            for j in ti.static(range(6)):
                J[i, j] = -scale*N[i]*MN[j]
            J[i, i] += 1 + 1.5*scale
            J[i, 6] = 2*c[0]*N[i] + scale*(1.5*Y[i] - N[i]*NY)
            J[6, i] = MN[i]
        # The deviatoric projector is the identity less 1/3 on the normal components.
        for i in ti.static(range(3)):
            for j in ti.static(range(3)):
                J[i, j] -= .5*scale
        J[6, 6] = NY - caa - c[2]*c[3]*ti.exp(-c[3]*(state[6] + x[6]))
        return J

    @ti.func
    def blocks(x, params: ti.template()):
        elastic = j2_elastic(params[1], fp)
        select = ti.Matrix.zero(fp, 6, 7)
        load = ti.Matrix.zero(fp, 7, 6)
        for i in ti.static(range(6)):
            select[i, i] = 1
            for j in ti.static(range(6)):
                load[i, j] = -elastic[i, j]
        return ti.Matrix.zero(fp, 6, 6), select, load

    return residual, jacobian, blocks


@ti.func
def j2_elastic(c, fp: ti.template()):
    C = ti.Matrix.zero(fp, 6, 6)
    for i in ti.static(range(6)):
        C[i, i] = 2*c[0]
    for i in ti.static(range(3)):
        for j in ti.static(range(3)):
            C[i, j] += c[1]
    return C


@ti.func
def eliminate_all_columns(J, rhs, pivot_tol, fp: ti.template(), n: ti.template(), m: ti.template()):
    """``(J^-1 rhs, ok)``: rows scaled, pivots chosen and exchanged by selects, every column in every call."""
    A, X, ok = J, rhs, True
    for i in ti.static(range(n)):
        big = ti.cast(0, fp)
        for j in ti.static(range(n)):
            big = ti.max(big, ti.abs(A[i, j]))
        ok = ok and big > 0
        scale = ti.select(big > 0, 1/big, ti.cast(0, fp))
        for j in ti.static(range(n)):
            A[i, j] *= scale
        for j in ti.static(range(m)):
            X[i, j] *= scale
    for k in ti.static(range(n)):
        row, big = k, ti.abs(A[k, k])
        for i in ti.static(range(k + 1, n)):
            take = ti.abs(A[i, k]) > big
            big, row = ti.select(take, ti.abs(A[i, k]), big), ti.select(take, i, row)
        ok = ok and big > pivot_tol
        for i in ti.static(range(k + 1, n)):
            swap = row == i
            for j in ti.static(range(k, n)):
                upper, lower = A[k, j], A[i, j]
                A[k, j], A[i, j] = ti.select(swap, lower, upper), ti.select(swap, upper, lower)
            for j in ti.static(range(m)):
                upper, lower = X[k, j], X[i, j]
                X[k, j], X[i, j] = ti.select(swap, lower, upper), ti.select(swap, upper, lower)
        inverse = 1/ti.select(ok, A[k, k], ti.cast(1, fp))
        for i in ti.static(range(k + 1, n)):
            f = A[i, k]*inverse
            for j in ti.static(range(k + 1, n)):
                A[i, j] -= f*A[k, j]
            for j in ti.static(range(m)):
                X[i, j] -= f*X[k, j]
    for i in ti.static(range(n - 1, -1, -1)):
        inverse = 1/ti.select(ok, A[i, i], ti.cast(1, fp))
        for c in ti.static(range(m)):
            for j in ti.static(range(i + 1, n)):
                X[i, c] -= A[i, j]*X[j, c]
            X[i, c] *= inverse
    return X, ok


@ti.func
def j2_reference_loop(x0, params: ti.template(), lo, hi, tol, pivot_tol, fp: ti.template(), columns: ti.template(),
                      residual: ti.template(), jacobian: ti.template(), blocks: ti.template()):
    """Newton in plain Taichi code: each pass is one trial residual and, if accepted, one elimination.

    The passes of a solve with a tangent all carry the columns of the tangent; they are zero until
    the last one. ``columns`` is 7 with a tangent and 1 without. The bounds are those of the plastic
    increment alone. The limits match ``local_newton``: 10 backtracks and 60 halvings.
    """
    x, step, a, rho = x0, ti.Vector.zero(fp, 7), ti.cast(0, fp), ti.cast(0, fp)
    status, count, rejected, seeded, running = 0, 0, 0, 0, 1
    C = ti.Matrix.zero(fp, 6, 6)
    while running == 1:
        y = x + a*step
        r = residual(y, params)
        size = r.norm()
        if seeded == 1 and not size <= (1 - 1e-4*a)*rho:
            rejected += 1
            a *= .5
            if rejected > 10:
                status, running = 17, 0
        else:
            count += seeded
            seeded, rejected = 1, 0
            x, rho = y, size
            done = rho <= tol
            rhs = ti.Matrix.zero(fp, 7, columns)
            for i in ti.static(range(7)):
                rhs[i, 0] = -r[i]
            A, B = ti.Matrix.zero(fp, 6, 6), ti.Matrix.zero(fp, 6, 7)
            if ti.static(columns > 1):
                if done:
                    A_c, B_c, D_c = blocks(x, params)
                    A, B = A_c, B_c
                    for i in ti.static(range(7)):
                        for j in ti.static(range(6)):
                            rhs[i, 1 + j] = D_c[i, j]
            if not done and count == 50:
                status, running = 16, 0
            else:
                X, ok = eliminate_all_columns(jacobian(x, params), rhs, pivot_tol, fp, 7, columns)
                if not ok:
                    status, running = 19, 0
                elif done:
                    running = 0
                    if ti.static(columns > 1):
                        for i in ti.static(range(6)):
                            for j in ti.static(range(6)):
                                total = A[i, j]
                                for k in ti.static(range(7)):
                                    total -= B[i, k]*X[k, 1 + j]
                                C[i, j] = total
                else:
                    for i in ti.static(range(7)):
                        step[i] = X[i, 0]
                    a = ti.cast(1, fp)
                    halvings = 0
                    while halvings < 60 and not (lo < x[6] + a*step[6] and x[6] + a*step[6] < hi):
                        a *= .5
                        halvings += 1
                    if halvings == 60:
                        status, running = 18, 0
    return x, status, count, C


def eliminate_variant(J, rhs, every, fp, kind, equal):
    """``(status, X)`` as the native body of ``linear_solve="row_scaled"`` gives them, in Taichi code.

    ``kind`` "bits" repeats it: magnitudes are compared as integers, which order like the
    values, so that no comparison uses the floating-point unit. "float" compares the values; the arithmetic is
    the same. "shift" does not scale the rows: the magnitudes that choose and test the pivots get the
    power of two of their row added to their exponent, which leaves n divisions and no
    product for the scaling. Its pivots can differ, since a power of two is not the largest entry
    itself. Without ``equal`` the multiplier of two equal rows can miss 1 by rounding.
    """
    n, m = solvers._shape_of(solvers._Expr(rhs))
    return _eliminate_variant(J, rhs, every, fp, n, m, kind, equal)


# Per type: the integer type and, as integers, the exponent bits, the bits of 1, of the smallest normal number
# and of the largest number with a normal reciprocal, 16 eps as a difference of exponents, a key below all
# others, every bit but the sign, and zero.
MAGNITUDE_BITS = {
    "f64": (ti.i64, 0x7FF << 52, 0x3FF << 52, 1 << 52, 0x7FD << 52, 48 << 52, -(1 << 62), (1 << 63) - 1, 0),
    "f32": (ti.i32, 0xFF << 23, 0x7F << 23, 1 << 23, 0xFD << 23, 19 << 23, -(1 << 30), (1 << 31) - 1, 0),
}


def bit_constant(fp, index):
    bits = MAGNITUDE_BITS["f64" if fp == ti.f64 else "f32"]
    return solvers._Expr(bits[index], dtype=bits[0])


def bit_vector(fp, index, n):
    return solvers._make_matrix([bit_constant(fp, index)]*n, MAGNITUDE_BITS["f64" if fp == ti.f64 else "f32"][0])


def bits_of(value, fp):
    return ti.bit_cast(value, MAGNITUDE_BITS["f64" if fp == ti.f64 else "f32"][0])


def magnitude(value, fp):
    """The bits of ``|value|`` as a nonnegative integer."""
    return bits_of(value, fp) & bit_constant(fp, 7)


@ti.func
def _eliminate_variant(J, rhs, every, fp: ti.template(), n: ti.template(), m: ti.template(), kind: ti.template(),
                       equal: ti.template()):
    exponent, unit = bit_constant(fp, 1), bit_constant(fp, 2)
    smallest, largest = bit_constant(fp, 3), bit_constant(fp, 4)
    tol_bits, lowest = bit_constant(fp, 5), bit_constant(fp, 6)
    zero, one = ti.cast(0, fp), ti.cast(1, fp)
    pivot_tol = ti.bit_cast(unit - tol_bits, fp)
    A = ti.Matrix.zero(fp, n, n)
    X = ti.Matrix.zero(fp, n, m)
    inverses = ti.Vector.zero(fp, n)
    column_max = ti.Vector.zero(fp, n)
    column_key = bit_vector(fp, 6, n)
    shift = bit_vector(fp, 8, n)
    finite = smallest < largest
    ok = smallest < largest
    for i in ti.static(range(n)):
        top = bit_constant(fp, 8)
        big = zero
        for j in ti.static(range(n)):
            A[i, j] = J[i, j]
            top = ti.max(top, magnitude(A[i, j], fp))
            if ti.static(kind == "float"):
                big = ti.select(ti.abs(A[i, j]) > big, ti.abs(A[i, j]), big)
        finite = finite & (top < exponent)
        scale = one
        if ti.static(kind == "float"):
            ok = ok & (big >= ti.bit_cast(smallest, fp)) & (big <= ti.bit_cast(largest, fp))
            scale = 1/big
        else:
            ok = ok & (top >= smallest) & (top <= largest)
            if ti.static(kind == "bits"):
                scale = 1/ti.bit_cast(top, fp)
            else:
                shift[i] = unit - (top & exponent)
        for j in ti.static(range(n)):
            if ti.static(kind != "shift"):
                A[i, j] *= scale
            if ti.static(kind == "float"):
                column_max[j] = ti.select(ti.abs(A[i, j]) > column_max[j], ti.abs(A[i, j]), column_max[j])
            else:
                key = magnitude(A[i, j], fp)
                if ti.static(kind == "shift"):
                    key = ti.select(key == 0, lowest, key + shift[i])
                column_key[j] = ti.max(column_key[j], key)
        X[i, 0] = rhs[i, 0]*scale
        if ti.static(m > 1):
            if every != 0:
                for c in ti.static(range(1, m)):
                    X[i, c] = rhs[i, c]*scale
    for k in ti.static(range(n)):
        row = k
        if ti.static(kind == "float"):
            best = ti.abs(A[k, k])
            for i in ti.static(range(k + 1, n)):
                take = ti.abs(A[i, k]) > best
                row = ti.select(take, i, row)
                best = ti.select(take, ti.abs(A[i, k]), best)
            ok = ok & (best > pivot_tol*column_max[k]) & (best >= ti.bit_cast(smallest, fp))
        else:
            best_key = lowest
            for i in ti.static(range(k, n)):
                key = magnitude(A[i, k], fp)
                if ti.static(kind == "shift"):
                    key = ti.select(key == 0, lowest, key + shift[i])
                take = key > best_key
                row = ti.select(take, i, row)
                best_key = ti.select(take, key, best_key)
            ok = ok & (best_key > column_key[k] - tol_bits) & (best_key >= smallest)
        for i in ti.static(range(k + 1, n)):
            swap = row == i
            for j in ti.static(range(k, n)):
                upper, lower = A[k, j], A[i, j]
                A[k, j] = ti.select(swap, lower, upper)
                A[i, j] = ti.select(swap, upper, lower)
            top_x, low_x = X[k, 0], X[i, 0]
            X[k, 0] = ti.select(swap, low_x, top_x)
            X[i, 0] = ti.select(swap, top_x, low_x)
            if ti.static(kind == "shift"):
                top_s, low_s = shift[k], shift[i]
                shift[k] = ti.select(swap, low_s, top_s)
                shift[i] = ti.select(swap, top_s, low_s)
        pivot = A[k, k]
        inverses[k] = 1/pivot
        f = ti.Vector.zero(fp, n)
        for i in ti.static(range(k + 1, n)):
            value = A[i, k]
            f[i] = value*inverses[k]
            if ti.static(equal and kind == "float"):
                f[i] = ti.select(value == pivot, one, ti.select(value == -pivot, -one, f[i]))
            if ti.static(equal and kind != "float"):
                sign = ti.select(bits_of(value, fp) == bits_of(pivot, fp), one, -one)
                f[i] = ti.select(magnitude(value, fp) == magnitude(pivot, fp), sign, f[i])
            for j in ti.static(range(k + 1, n)):
                A[i, j] -= f[i]*A[k, j]
            X[i, 0] -= f[i]*X[k, 0]
        if ti.static(m > 1):
            if every != 0:
                for i in ti.static(range(k + 1, n)):
                    swap = row == i
                    for c in ti.static(range(1, m)):
                        top_x, low_x = X[k, c], X[i, c]
                        X[k, c] = ti.select(swap, low_x, top_x)
                        X[i, c] = ti.select(swap, top_x, low_x)
                for i in ti.static(range(k + 1, n)):
                    for c in ti.static(range(1, m)):
                        X[i, c] -= f[i]*X[k, c]
    for i in ti.static(range(n - 1, -1, -1)):
        for j in ti.static(range(i + 1, n)):
            X[i, 0] -= A[i, j]*X[j, 0]
        X[i, 0] *= inverses[i]
    if ti.static(m > 1):
        if every != 0:
            for i in ti.static(range(n - 1, -1, -1)):
                for c in ti.static(range(1, m)):
                    for j in ti.static(range(i + 1, n)):
                        X[i, c] -= A[i, j]*X[j, c]
                    X[i, c] *= inverses[i]
    status = ti.select(finite, ti.select(ok, 0, 1), 2)
    for i in ti.static(range(n)):
        for c in ti.static(range(m)):
            X[i, c] = ti.select(status == 0, X[i, c], zero)
    return status, X


@ti.func
def reference_elimination(J, rhs, fp: ti.template(), n: ti.template(), m: ti.template(), pivot_tol: ti.template()):
    X, ok = eliminate_all_columns(J, rhs, pivot_tol, fp, n, m)
    return ti.select(ok, 0, 1), X


def local_state_elimination(kind, fp, pivot_tol):
    """What stands in for ``solvers._row_scaled_solve`` while a kernel with this elimination is compiled."""
    native = solvers._row_scaled_solve

    def every_column(J, rhs, every=True):
        return native(J, rhs, True)

    def reference(J, rhs, every=True):
        n, m = solvers._shape_of(solvers._Expr(rhs))
        return reference_elimination(J, rhs, fp, n, m, pivot_tol)

    def variant(J, rhs, every=True):
        return eliminate_variant(J, rhs, int(every) if isinstance(every, bool) else every, fp,
                                 kind.split("-")[0], not kind.endswith("noequal"))

    return {"native": native, "call": native, "native-all": every_column, "reference": reference}.get(kind, variant)


@ti.func
def j2_two_pass_loop(x0, params: ti.template(), lower, upper, tol, fp: ti.template(), columns: ti.template(),
                     width: ti.template(), bounded: ti.template(), residual: ti.template(), jacobian: ti.template(),
                     blocks: ti.template()):
    """The iteration with the Jacobian at the head of a pass, one pass after the residual at the same point.

    The columns of the tangent are solved in the pass that finds the iterate converged. ``columns``
    is their number, 0 without a tangent, and ``width`` that of the right-hand side.
    """
    x, p, a = x0, ti.Vector.zero(fp, 7), ti.cast(1, fp)
    r = residual(x, params)
    rho = r.norm()
    status = solvers._status_of(solvers._all_finite(r, 7, fp), rho, tol)
    if ti.static(bounded):
        if not solvers._inside(x, lower, upper, 7, fp, (True, True)):
            status = 18
    count, running = 0, 1
    C = ti.Matrix.zero(fp, 6, 6)
    while running == 1:
        final = 0
        if ti.static(columns > 0):
            if status == 0:
                final = 1
        if final == 0 and not (status == 16 and count < 50):
            running = 0
        else:
            J = jacobian(x, params)
            rhs = ti.Matrix.zero(fp, 7, width)
            A, B = ti.Matrix.zero(fp, 6, 6), ti.Matrix.zero(fp, 6, 7)
            for i in ti.static(range(7)):
                rhs[i, 0] = -r[i]
            if ti.static(columns > 0):
                if final == 1:
                    A_c, B_c, D_c = blocks(x, params)
                    A, B, rhs = A_c, B_c, D_c
            code, X = solvers._row_scaled_solve(J, rhs, final)
            if final == 1:
                running = 0
                status = solvers._shared_status(code)
                if ti.static(columns > 0):
                    if code == 0:
                        C = solvers._condensed(A, B, X, False, 7, 6, 6, fp)
            else:
                count += 1
                if code != 0:
                    status = solvers._shared_status(code)
                else:
                    for i in ti.static(range(7)):
                        p[i] = X[i, 0]
                    a = ti.cast(1, fp)
                    if ti.static(bounded):
                        halvings = 0
                        inside = solvers._inside(x + a*p, lower, upper, 7, fp, (True, True))
                        while halvings < 60 and not inside:
                            a *= .5
                            halvings += 1
                            inside = solvers._inside(x + a*p, lower, upper, 7, fp, (True, True))
                        if not inside:
                            status = 18
                    if status == 16:
                        accepted, backtracks, searching = 0, 0, 1
                        y, t, size = x, r, rho
                        finite = solvers._all_finite(r, 7, fp)
                        while searching == 1:
                            y = x + a*p
                            t = residual(y, params)
                            size = t.norm()
                            finite = solvers._all_finite(t, 7, fp)
                            if finite and size <= (1 - 1e-4*a)*rho:
                                accepted, searching = 1, 0
                            elif backtracks < 10:
                                a *= .5
                                backtracks += 1
                            else:
                                searching = 0
                        if accepted == 1:
                            x, r, rho = y, t, size
                            status = solvers._status_of(finite, rho, tol)
                        else:
                            status = 17
    return x, status, count, C


@ti.func
def j2_flat_loop(x0, params: ti.template(), lower, upper, tol, fp: ti.template(), columns: ti.template(),
                 width: ti.template(), after: ti.template(), residual: ti.template(), jacobian: ti.template(), blocks: ti.template()):
    """The iteration and the tests of ``local_newton`` with one trial residual per pass of a single loop.

    The library keeps the trials of a step in a loop of their own. An accepted trial is linearized in the pass that evaluated its residual, so that a compiler
    can share what residual and Jacobian have in common. ``columns`` is the number of inputs of the
    tangent, 0 without one, ``width`` that of the right-hand side in the loop. With ``after`` the loop solves one column per pass and keeps the last
    Jacobian; the tangent is solved once after the loop, by all threads together.
    """
    x, step, a, rho = x0, ti.Vector.zero(fp, 7), ti.cast(0, fp), ti.cast(0, fp)
    status, count, rejected, seeded, running = 0, 0, 0, 0, 1
    C = ti.Matrix.zero(fp, 6, 6)
    J_end = ti.Matrix.zero(fp, 7, 7)
    if not solvers._inside(x0, lower, upper, 7, fp, (True, True)):
        status, running = 18, 0
    while running == 1:
        y = x + a*step
        r = residual(y, params)
        size = r.norm()
        finite = solvers._all_finite(r, 7, fp)
        if seeded == 1 and not (finite and size <= (1 - 1e-4*a)*rho):
            if rejected < 10:
                rejected += 1
                a *= .5
            else:
                status, running = 17, 0
        else:
            count += seeded
            seeded, rejected = 1, 0
            x, rho = y, size
            done = finite and rho <= tol
            solve = 1
            if not finite:
                status, running, solve = 2, 0, 0
            elif done:
                running = 0
                if ti.static(columns == 0):
                    solve = 0
            elif count == 50:
                status, running, solve = 16, 0, 0
            if solve == 1:
                J = jacobian(x, params)
                if ti.static(after):
                    if done:
                        J_end = J
                        solve = 0
                if solve == 1:
                    every = 0
                    rhs = ti.Matrix.zero(fp, 7, width)
                    A, B = ti.Matrix.zero(fp, 6, 6), ti.Matrix.zero(fp, 6, 7)
                    for i in ti.static(range(7)):
                        rhs[i, 0] = -r[i]
                    if ti.static(width > 1):
                        if done:
                            every = 1
                            A_c, B_c, D_c = blocks(x, params)
                            A, B, rhs = A_c, B_c, D_c
                    code, X = solvers._row_scaled_solve(J, rhs, every)
                    if code != 0:
                        status, running = ti.select(code == 1, 19, 2), 0
                    elif done:
                        if ti.static(width > 1):
                            C = solvers._condensed(A, B, X, False, 7, 6, 6, fp)
                    else:
                        for i in ti.static(range(7)):
                            step[i] = X[i, 0]
                        a = ti.cast(1, fp)
                        halvings = 0
                        inside = solvers._inside(x + a*step, lower, upper, 7, fp, (True, True))
                        while halvings < 60 and not inside:
                            a *= .5
                            halvings += 1
                            inside = solvers._inside(x + a*step, lower, upper, 7, fp, (True, True))
                        if not inside:
                            status, running = 18, 0
    if ti.static(after):
        if status == 0:
            A_e, B_e, D_e = blocks(x, params)
            code_e, Z = solvers._row_scaled_solve(J_end, D_e, 1)
            if code_e != 0:
                status = ti.select(code_e == 1, 19, 2)
            else:
                C = solvers._condensed(A_e, B_e, Z, False, 7, 6, 6, fp)
    return x, status, count, C


def local_state_case(row, n, fp, dtype, rng):
    """One J2 step per point; the states are those of ``J2_HISTORY_POINTS`` random strain paths, repeated.

    Points whose trial stress is inside the yield surface take the elastic step, as in a real update.
    """
    tangent = row == "S4-tangent"
    states = j2_history(min(n, J2_HISTORY_POINTS), 20, rng)
    state = ti.Vector.field(19, fp, shape=n)
    state.from_numpy(states[np.arange(n) % len(states)].astype(dtype))
    constants = ti.Vector.field(8, fp, shape=n)
    constants.from_numpy(np.tile(J2_CONSTANTS.astype(dtype), (n, 1)))
    stress = ti.Vector.field(6, fp, shape=n)
    status, iterations = [ti.field(ti.i32, shape=n) for _ in range(2)]
    C_out = ti.Matrix.field(6, 6, fp, shape=n if tangent else 1)
    tol = J2_TOLERANCE[dtype]
    pivot_tol = 16*float(np.finfo(dtype).eps)
    columns = 7 if tangent else 1
    residual, jacobian, blocks = j2_law(fp)

    def loop_of(path):
        return LOCAL_STATE_VARIANTS.get(path, ("library", "native"))[0]

    inputs = 6 if tangent else 0

    def after_loop(path):
        return loop_of(path).endswith("-after")

    def loop_width(path):
        return 1 if after_loop(path) else max(inputs, 1)

    @ti.kernel
    def run(path: ti.template()):
        for p in state:
            s, c = state[p], constants[p]
            if ti.static(path == "copy"):
                total = s.sum() + c.sum()
                for k in ti.static(range(6)):
                    stress[p][k] = total
                if ti.static(tangent):
                    C_out[p] = ti.Matrix.one(fp, 6, 6)*total
                status[p], iterations[p] = 0, 0
            else:
                trial = ti.Vector([s[k] for k in range(6)])
                X0 = ti.Vector([s[7 + k] for k in range(6)])
                X1 = ti.Vector([s[13 + k] for k in range(6)])
                C = j2_elastic(c, fp)
                result = trial
                code, count = 0, 0
                if j2_mises(j2_deviator(trial) - X0 - X1) > 1 + c[2]*(1 - ti.exp(-c[3]*s[6])):
                    largest = (j2_mises(j2_deviator(trial)) + j2_mises(X0) + j2_mises(X1))/(3*c[0])
                    x = ti.Vector([trial[0], trial[1], trial[2], trial[3], trial[4], trial[5], 1e-9*largest])
                    params = (s, c)
                    if ti.static(path == "reference"):
                        x_r, code_r, count_r, C_r = j2_reference_loop(
                            x, params, ti.cast(0, fp), largest*(1 + 1e-6), tol, pivot_tol, fp,
                            columns, residual, jacobian, blocks)
                        x, code, count = x_r, code_r, count_r
                        if ti.static(tangent):
                            C = C_r
                    else:
                        # The loop of this path; "op" and "pivoted" use the library.
                        big, none = ti.cast(1e30, fp), ti.cast(0, fp)
                        lower = ti.Vector([-big, -big, -big, -big, -big, -big, none])
                        upper = ti.Vector([big, big, big, big, big, big, largest*(1 + 1e-6)])
                        if ti.static(loop_of(path) in ("flat", "flat-after")):
                            x_n, code_n, count_n, C_n = j2_flat_loop(
                                x, params, lower, upper, tol, fp, inputs, loop_width(path), after_loop(path),
                                residual, jacobian, blocks)
                            x, code, count = x_n, code_n, count_n
                            if ti.static(tangent):
                                C = C_n
                        elif ti.static(loop_of(path).startswith("two-pass")):
                            x_n, code_n, count_n, C_n = j2_two_pass_loop(
                                x, params, lower, upper, tol, fp, 0 if ti.static(after_loop(path)) else inputs,
                                loop_width(path), ti.static(loop_of(path) != "two-pass-nobounds"),
                                residual, jacobian, blocks)
                            x, code, count = x_n, code_n, count_n
                            if ti.static(tangent):
                                C = C_n
                            if ti.static(after_loop(path)):
                                if code == 0:
                                    A, B, D = blocks(x, params)
                                    code_t, X = solvers._row_scaled_solve(jacobian(x, params), D, 1)
                                    code = solvers._shared_status(code_t)
                                    if code == 0:
                                        C = solvers._condensed(A, B, X, False, 7, 6, 6, fp)
                        elif ti.static(tangent and path != "pivoted"):
                            x_n, _, code_n, count_n, C_n, tangent_code = ti.nw.solvers.local_newton_tangent(
                                x, params, residual, jacobian, blocks, tol=tol, max_iter=50,
                                lower=lower, upper=upper, polish=False)
                            x, code, count, C = x_n, code_n, count_n, C_n
                            if code == 0:
                                code = tangent_code
                        elif ti.static(tangent):
                            x_n, _, code_n, count_n, factor = ti.nw.solvers.local_newton(
                                x, params, residual, jacobian, tol=tol, max_iter=50,
                                lower=lower, upper=upper, polish=False, return_factor=True)
                            A, B, D = blocks(x_n, params)
                            C_n, tangent_code = ti.nw.solvers.condense_tangent(A, B, factor, D)
                            x, code, count, C = x_n, code_n, count_n, C_n
                            if code == 0:
                                code = tangent_code
                        else:
                            x_n, _, code_n, count_n = ti.nw.solvers.local_newton(
                                x, params, residual, jacobian, tol=tol, max_iter=50,
                                lower=lower, upper=upper,
                                polish=False, linear_solve="pivoted" if ti.static(path == "pivoted") else "row_scaled")
                            x, code, count = x_n, code_n, count_n
                    for k in ti.static(range(6)):
                        result[k] = x[k]
                stress[p] = result
                if ti.static(tangent):
                    C_out[p] = C
                status[p], iterations[p] = code, count

    def launch(path):
        # The library looks the elimination up when a kernel is compiled, at the first launch of its path.
        kind = LOCAL_STATE_VARIANTS.get(path, ("library", "native"))[1]
        native = solvers._row_scaled_solve
        policy = ti.nw._native.set_inline_policy("outline" if kind == "call" else "default")
        solvers._row_scaled_solve = local_state_elimination(kind, fp, pivot_tol)
        try:
            run(path)
        finally:
            solvers._row_scaled_solve = native
            ti.nw._native.set_inline_policy(policy)

    outputs = {"stress": stress, "status": status, "iterations": iterations}
    if tangent:
        outputs["tangent"] = C_out
    return launch, unchanged, outputs


# LU alone at orders 3 and 5. "op" is ti.nw.solvers.lu_factor or lu_solve as
# the engine dispatches them: the unrolled register body for the solve on every
# backend and for the factor on CUDA except order 5 in f32, the general body
# for the factor in that case and on the CPU backends. "reference" is the
# general (rolled) body on every backend, reached through the private
# _lu_factor_rolled and _lu_solve_rolled. Where the factor is the general body
# the row therefore times the same body twice. Both bodies perform the same
# operations, so the comparison expects a zero difference in every field. The
# solve rows factor once, outside the timing.
def lu_case(row, n, fp, dtype, rng):
    from taichi.nw import _lu

    kind = row.split("-")[1]
    order = int(kind[-1])
    solve = kind.startswith("solve")
    A = ti.Matrix.field(order, order, fp, shape=n)
    # Gaussian entries plus the order on the diagonal: well conditioned in
    # practice, not necessarily diagonally dominant.
    A.from_numpy((rng.standard_normal((n, order, order)) + order * np.eye(order)).astype(dtype))
    status = ti.field(ti.i32, shape=n)
    if solve:
        b = ti.Vector.field(order, fp, shape=n)
        b.from_numpy(rng.standard_normal((n, order)).astype(dtype))
        factors = ti.nw.solvers.LUFactorFields(order, fp, n)
        out = ti.Vector.field(order, fp, shape=n)

        @ti.kernel
        def factor_all():
            for i in A:
                factors.store(ti.nw.solvers.lu_factor(A[i]), i)

        factor_all()

        @ti.kernel
        def run(path: ti.template()):
            for i in out:
                fac = factors.load(i)
                if ti.static(path == "copy"):
                    out[i] = b[i] + fac.lu.sum() + fac.row_scale.sum() + fac.col_scale.sum()
                    status[i] = fac.perm.sum() + fac.status
                elif ti.static(path == "reference"):
                    out[i] = _lu._lu_solve_rolled(fac, b[i])
                    status[i] = fac.status
                else:
                    out[i] = ti.nw.solvers.lu_solve(fac, b[i])
                    status[i] = fac.status

        return run, unchanged, {"x": out, "status": status}

    out = ti.Matrix.field(order, order, fp, shape=n)
    row_scale = ti.Vector.field(order, fp, shape=n)
    col_scale = ti.Vector.field(order, fp, shape=n)
    minimum = ti.field(fp, shape=n)
    perm = ti.Vector.field(order, ti.i32, shape=n)

    @ti.func
    def store(i, fac):
        out[i] = fac.lu
        row_scale[i] = fac.row_scale
        col_scale[i] = fac.col_scale
        minimum[i] = fac.min_scaled_pivot
        perm[i] = fac.perm
        status[i] = fac.status

    @ti.kernel
    def run(path: ti.template()):
        for i in out:
            a = A[i]
            if ti.static(path == "copy"):
                out[i] = a
                row_scale[i] = ti.Vector([a[0, j] for j in ti.static(range(order))])
                col_scale[i] = ti.Vector([a[j, 0] for j in ti.static(range(order))])
                minimum[i] = a[0, 0]
                perm[i] = ti.Vector.zero(ti.i32, order)
                status[i] = 0
            elif ti.static(path == "reference"):
                store(i, _lu._lu_factor_rolled(a))
            else:
                store(i, ti.nw.solvers.lu_factor(a))

    outputs = {"lu": out, "row_scale": row_scale, "col_scale": col_scale, "min_scaled_pivot": minimum,
               "perm": perm, "status": status}
    return run, unchanged, outputs


# tifem/Elements/Element_class_TL.py:127-133.
@ti.func
def jacobian_map(x, dn):
    j = x.transpose() @ dn
    return j, dn @ j.inverse()


# tifem/Elements/Element_class_TL.py:228-249,261-300 (tensorial shear).
@ti.func
def linear_B(dN_dxyz, fp: ti.template(), nverts: ti.template()):
    B = ti.Matrix.zero(fp, 6, 3*nverts)
    for i in ti.static(range(nverts)):
        col_u = 3 * i
        col_v = 3 * i + 1
        col_w = 3 * i + 2
        dN_dx = dN_dxyz[i, 0]
        dN_dy = dN_dxyz[i, 1]
        dN_dz = dN_dxyz[i, 2]

        B[0, col_u] = dN_dx
        B[1, col_v] = dN_dy
        B[2, col_w] = dN_dz
        # Tensorial shear is half the sum of the cross derivatives.
        B[3, col_u] = 0.5 * dN_dy
        B[3, col_v] = 0.5 * dN_dx
        B[4, col_w] = 0.5 * dN_dx
        B[4, col_u] = 0.5 * dN_dz
        B[5, col_v] = 0.5 * dN_dz
        B[5, col_w] = 0.5 * dN_dy
    return B  # [6x3nverts]


@ti.func
def nonlinear_B(dN_dxyz, U, fp: ti.template(), nverts: ti.template()):
    BNL = ti.Matrix.zero(fp, 6, 3*nverts)
    disp_grad = U.transpose() @ dN_dxyz

    for i in ti.static(range(nverts)):
        col_u = 3 * i
        col_v = 3 * i + 1
        col_w = 3 * i + 2
        dN_dx = dN_dxyz[i, 0]
        dN_dy = dN_dxyz[i, 1]
        dN_dz = dN_dxyz[i, 2]

        # Normal rows: disp_grad[:, k] * dN/dx_k.
        BNL[0, col_u] = disp_grad[0, 0] * dN_dx
        BNL[0, col_v] = disp_grad[1, 0] * dN_dx
        BNL[0, col_w] = disp_grad[2, 0] * dN_dx

        BNL[1, col_u] = disp_grad[0, 1] * dN_dy
        BNL[1, col_v] = disp_grad[1, 1] * dN_dy
        BNL[1, col_w] = disp_grad[2, 1] * dN_dy

        BNL[2, col_u] = disp_grad[0, 2] * dN_dz
        BNL[2, col_v] = disp_grad[1, 2] * dN_dz
        BNL[2, col_w] = disp_grad[2, 2] * dN_dz

        # Tensorial shear rows.
        BNL[3, col_u] = 0.5 * (disp_grad[0, 0] * dN_dy + disp_grad[0, 1] * dN_dx)
        BNL[3, col_v] = 0.5 * (disp_grad[1, 0] * dN_dy + disp_grad[1, 1] * dN_dx)
        BNL[3, col_w] = 0.5 * (disp_grad[2, 0] * dN_dy + disp_grad[2, 1] * dN_dx)

        BNL[4, col_u] = 0.5 * (disp_grad[0, 0] * dN_dz + disp_grad[0, 2] * dN_dx)
        BNL[4, col_v] = 0.5 * (disp_grad[1, 0] * dN_dz + disp_grad[1, 2] * dN_dx)
        BNL[4, col_w] = 0.5 * (disp_grad[2, 0] * dN_dz + disp_grad[2, 2] * dN_dx)

        BNL[5, col_u] = 0.5 * (disp_grad[0, 1] * dN_dz + disp_grad[0, 2] * dN_dy)
        BNL[5, col_v] = 0.5 * (disp_grad[1, 1] * dN_dz + disp_grad[1, 2] * dN_dy)
        BNL[5, col_w] = 0.5 * (disp_grad[2, 1] * dN_dz + disp_grad[2, 2] * dN_dy)

    return BNL  # [6x3nverts]


def hex20_derivatives(signs, edges, points, linear):
    midpoints = np.array([(signs[i] + signs[j]) / 2 for i, j in edges])
    deriv = np.empty((len(points), 20, 3))
    for q, xi in enumerate(points):
        values = (1 + signs * xi).prod(axis=1) / 8
        deriv[q, :8] = linear[q] * (signs @ xi - 2)[:, None] + values[:, None] * signs
        for a, mid in enumerate(midpoints, 8):
            axis = np.flatnonzero(mid == 0)[0]
            j, k = [d for d in range(3) if d != axis]
            fj, fk = 1 + mid[j]*xi[j], 1 + mid[k]*xi[k]
            bubble = 1 - xi[axis]**2
            deriv[q, a, axis] = -xi[axis]*fj*fk / 2
            deriv[q, a, j] = bubble*mid[j]*fk / 4
            deriv[q, a, k] = bubble*fj*mid[k] / 4
    return deriv


def element_data(kind, count, dtype, rng):
    corners = np.array(list(itertools.product(range(2), repeat=3)))
    edges = []
    if kind.startswith("hex"):
        offsets = corners[None, :, :]
        signs = 2 * corners - 1
        deriv = np.empty((8, 8, 3))
        for q, xi in enumerate(signs / np.sqrt(3)):
            for d in range(3):
                other = [i for i in range(3) if i != d]
                deriv[q, :, d] = signs[:, d] * (1 + signs[:, other] * xi[other]).prod(axis=1) / 8
        if kind == "hex20":
            edges = [(i, j) for i, j in itertools.combinations(range(8), 2)
                     if np.count_nonzero(corners[i] != corners[j]) == 1]
            deriv = hex20_derivatives(signs, edges, signs / np.sqrt(3), deriv)
        weight = 1.
    else:
        tets = []
        for perm in itertools.permutations(np.eye(3, dtype=int)):
            tet = np.array([[0, 0, 0], perm[0], perm[0]+perm[1], [1, 1, 1]])
            if np.linalg.det(tet[1:]) < 0:
                tet[[1, 2]] = tet[[2, 1]]
            tets.append(tet)
        offsets = np.array(tets)
        deriv = np.vstack((-np.ones(3), np.eye(3)))[None]
        weight = 1/6
        if kind == "tet10":
            edges = list(itertools.combinations(range(4), 2))
            b = (5 - np.sqrt(5)) / 20
            bary = b + (1 - 4*b) * np.eye(4)
            grad = deriv[0]
            vertices = (4*bary[:, :, None] - 1) * grad
            mids = [4 * (bary[:, i, None]*grad[j] + bary[:, j, None]*grad[i]) for i, j in edges]
            deriv = np.concatenate((vertices, np.stack(mids, axis=1)), axis=1)
            weight = 1/24
    cells = math.ceil(count / len(offsets))
    side = math.ceil(cells ** (1/3) - 1e-10)
    shape = (side, side, math.ceil(cells / side**2))
    node_shape = tuple(i+1 for i in shape)
    cell_ids = np.arange(count) // len(offsets)
    base = np.array(np.unravel_index(cell_ids, shape)).T
    nodes = base[:, None, :] + offsets[np.arange(count) % len(offsets)]
    conn = np.ravel_multi_index(nodes.transpose(2, 0, 1), node_shape).astype(np.int32)
    x = np.indices(node_shape).reshape(3, -1).T
    x = ((x + rng.uniform(-.1, .1, x.shape)) / side).astype(dtype)
    if edges:
        pairs = np.sort(conn[:, edges], axis=2)
        unique, ids = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
        mids = x[unique].mean(axis=1)
        mids += (rng.uniform(-.015, .015, mids.shape) / side).astype(dtype)
        conn = np.column_stack((conn, len(x) + ids.reshape(pairs.shape[:2]))).astype(np.int32)
        x = np.vstack((x, mids))
    u = (.01 * x + rng.uniform(-.01, .01, x.shape) / side).astype(dtype)
    return conn, x, u, deriv.astype(dtype), weight


def element_case(row, points, fp, dtype, rng):
    kind = row.split("-")[1]
    pullback = row.startswith("E3")
    force = pullback or row.startswith("E2")
    nv, nq = ELEMENT_COUNTS[kind]
    if points % nq:
        raise ValueError(f"{row} needs a multiple of {nq} quadrature points")
    ne = points // nq
    ids, xyz, disp, derivatives, weight = element_data(kind, ne, dtype, rng)
    conn = ti.field(ti.i32, shape=(ne, nv))
    conn.from_numpy(ids)
    X, U = [ti.Vector.field(3, fp, shape=len(xyz)) for _ in range(2)]
    X.from_numpy(xyz)
    U.from_numpy(disp)
    derivatives_field = ti.Matrix.field(nv, 3, fp, shape=nq)
    derivatives_field.from_numpy(derivatives)
    # Equal copies of the table, so the loads of the "reread" path cannot be merged into one.
    table_grad = table_force = derivatives_field
    if pullback:
        table_grad, table_force = [ti.Matrix.field(nv, 3, fp, shape=nq) for _ in range(2)]
        table_grad.from_numpy(derivatives)
        table_force.from_numpy(derivatives)
    vol = ti.field(fp, shape=(ne, nq) if force else (1, 1))
    det = grad = nodal = None
    if force:
        nodal = ti.Vector.field(3, fp, shape=len(xyz))
    else:
        det = ti.field(fp, shape=(ne, nq))
        grad = ti.Matrix.field(nv, 3, fp, shape=(ne, nq))

    # Python functions, so that native= is a Python bool.
    def pullback_map(path, *operands):
        keywords = {"native": True} if path == "native-all" else {}
        return ti.nw.elements.element_pullback_map(*operands, **keywords)

    def pullback_grad(path, *operands):
        keywords = {"native": True} if path.startswith("native") else {}
        return ti.nw.elements.element_pullback_grad(*operands, **keywords)

    def pullback_force(path, *operands):
        keywords = {"native": True} if path.startswith("native") else {}
        return ti.nw.elements.element_pullback_force(*operands, **keywords)

    @ti.func
    def gather(field: ti.template(), e):
        return ti.Matrix.rows([field[conn[e, a]] for a in ti.static(range(nv))])

    @ti.kernel
    def store_volumes():
        for e, q in vol:
            vol[e, q] = (gather(X, e).transpose() @ derivatives_field[q]).determinant() * weight

    if force:
        store_volumes()

    # tifem/FE_integrators/FE_integrator_Disp_Elastic.py:745-756,824-853,898-903
    # and _tl_assembly.py:54-60. Only force is observed.
    @ti.kernel
    def run(path: ti.template()):
        for e in range(ne):
            x = ti.Matrix.zero(fp, nv, 3)
            u = ti.Matrix.zero(fp, nv, 3)
            if ti.static(force and (path == "op" or pullback)):
                x = ti.nw.elements.element_gather(X, conn, e, ti.static(nv))
                u = ti.nw.elements.element_gather(U, conn, e, ti.static(nv))
            else:
                x = gather(X, e)
                if ti.static(force):
                    u = gather(U, e)
            local = ti.Matrix.zero(fp, nv, 3)
            for q in range(nq):
                dn = derivatives_field[q]
                if ti.static(path == "copy"):
                    if ti.static(force):
                        local += x + u + dn + vol[e, q]
                    else:
                        grad[e, q], det[e, q] = x + dn, dn[0, 0]
                else:
                    jac = 0.0
                    g = ti.Matrix.zero(fp, nv, 3)
                    inv = ti.Matrix.zero(fp, 3, 3)
                    if ti.static(pullback and path != "reference"):
                        jac, inv, _ = pullback_map(path, x, dn)
                        if ti.static(path in ("grad", "force")):
                            g = dn @ inv
                    elif ti.static(path == "reference" and not pullback):
                        j, g_ref = jacobian_map(x, dn)
                        jac, g = j.determinant(), g_ref
                    else:
                        jac, g_op, _ = ti.nw.elements.isoparametric_map(x, dn)
                        g = g_op
                    if ti.static(force):
                        ident = ti.Matrix.identity(fp, 3)
                        f = ident
                        if ti.static(pullback and path in ("reread", "native-reread")):
                            again = table_grad[q]
                            f += pullback_grad(path, u, again, inv)
                        elif ti.static(pullback and path in ("op", "grad", "native", "native-all")):
                            f += pullback_grad(path, u, dn, inv)
                        elif ti.static(path == "op" or pullback):
                            f += ti.nw.elements.element_gather_grad(u, g)
                        else:
                            f += u.transpose() @ g
                        strain = .5 * (f.transpose() @ f - ident)
                        if ti.static(path == "reference" and not pullback):
                            _jb, gb = jacobian_map(x, dn)
                            _jn, gn = jacobian_map(x, dn)
                            b = linear_B(gb, fp, nv)
                            bnl = nonlinear_B(gn, u, fp, nv)
                            elastic = ti.Matrix([[8., 2., 2., 0., 0., 0.],
                                                 [2., 8., 2., 0., 0., 0.],
                                                 [2., 2., 8., 0., 0., 0.],
                                                 [0., 0., 0., 6., 0., 0.],
                                                 [0., 0., 0., 0., 6., 0.],
                                                 [0., 0., 0., 0., 0., 6.]])
                            strain6 = ti.Vector([strain[i, j] for i, j in ti.static(PAIRS)])
                            stress6 = elastic @ strain6
                            ms = stress6 * ti.Vector([1., 1., 1., 2., 2., 2.])
                            flat = (b + bnl).transpose() @ ms * vol[e, q]
                            for a, d in ti.static(ti.ndrange(nv, 3)):
                                local[a, d] += flat[3*a+d]
                        else:
                            stress = 2 * strain.trace() * ident + 6 * strain
                            if ti.static(pullback and path in ("reread", "native-reread")):
                                last = table_force[q]
                                local = pullback_force(path, local, f @ stress, last, inv, jac * weight)
                            elif ti.static(pullback and path in ("op", "force", "native", "native-all")):
                                local = pullback_force(path, local, f @ stress, dn, inv, jac * weight)
                            else:
                                local = ti.nw.elements.element_force_accumulate(local, f @ stress, g, jac * weight)
                    else:
                        det[e, q], grad[e, q] = jac, g
            if ti.static(force):
                if ti.static(path == "op" or (pullback and path != "copy")):
                    ti.nw.elements.element_force_scatter(nodal, local, conn, e)
                else:
                    for a in range(nv):
                        for d in ti.static(range(3)):
                            ti.atomic_add(nodal[conn[e, a]][d], local[a, d])

    if force:
        return run, lambda: nodal.fill(0), {"forces": nodal}
    return run, unchanged, {"detJ": det, "dN_dX": grad}


# tipf/stencils/iso_divergence.py:14-36, specialized to a scalar coefficient and unknown.
@ti.func
def compact_reference(D: ti.template(), u: ti.template(), I, neighbor_map: ti.template(), dx):
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    return (
        (D[x[2], y[1]] + D[x[1], y[1]])
        * (u[x[2], y[1]] - u[x[1], y[1]])
        - (D[x[1], y[1]] + D[x[0], y[1]])
        * (u[x[1], y[1]] - u[x[0], y[1]])
        + (D[x[1], y[2]] + D[x[1], y[1]])
        * (u[x[1], y[2]] - u[x[1], y[1]])
        - (D[x[1], y[1]] + D[x[1], y[0]])
        * (u[x[1], y[1]] - u[x[1], y[0]])
    ) / (2.0 * dx**2)



# tipf/stencils/iso_divergence.py:218-274.
@ti.func
def iso_divergence_on_gradient_scalar_compact_karma(
    D: ti.template(), u: ti.template(), I, neighbor_map: ti.template(), dx
):
    """Scalar-field form of :func:`iso_divergence_on_gradient_compact_karma`: ``∇·(D ∇u)``."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    a_05x_05y = (D[x[1], y[1]] + D[x[2], y[1]] + D[x[1], y[2]] + D[x[2], y[2]]) / 4
    a_m05x_05y = (D[x[1], y[1]] + D[x[0], y[1]] + D[x[1], y[2]] + D[x[0], y[2]]) / 4
    a_05x_m05y = (D[x[1], y[1]] + D[x[2], y[1]] + D[x[1], y[0]] + D[x[2], y[0]]) / 4
    a_m05x_m05y = (D[x[1], y[1]] + D[x[0], y[1]] + D[x[1], y[0]] + D[x[0], y[0]]) / 4

    F_05x = (
        ((D[x[2], y[1]] + D[x[1], y[1]] + a_05x_05y + a_05x_m05y) / 4)
        * (u[x[2], y[1]] - u[x[1], y[1]])
        / dx
    )
    F_05y = (
        ((D[x[1], y[2]] + D[x[1], y[1]] + a_05x_05y + a_m05x_05y) / 4)
        * (u[x[1], y[2]] - u[x[1], y[1]])
        / dx
    )
    F_m05x = (
        ((D[x[1], y[1]] + D[x[0], y[1]] + a_m05x_05y + a_m05x_m05y) / 4)
        * (u[x[0], y[1]] - u[x[1], y[1]])
        / dx
    )
    F_m05y = (
        ((D[x[1], y[1]] + D[x[1], y[0]] + a_05x_m05y + a_m05x_m05y) / 4)
        * (u[x[1], y[0]] - u[x[1], y[1]])
        / dx
    )
    D_10 = (F_05x + F_m05x + F_05y + F_m05y) / dx

    F_05x_05y = (
        ((D[x[2], y[2]] + D[x[1], y[1]] + D[x[1], y[2]] + D[x[2], y[1]]) / 4)
        * (u[x[2], y[2]] - u[x[1], y[1]])
        / (ti.sqrt(2) * dx)
    )
    F_m05x_05y = (
        ((D[x[0], y[2]] + D[x[1], y[1]] + D[x[1], y[2]] + D[x[0], y[1]]) / 4)
        * (u[x[0], y[2]] - u[x[1], y[1]])
        / (ti.sqrt(2) * dx)
    )
    F_05x_m05y = (
        ((D[x[2], y[0]] + D[x[1], y[1]] + D[x[2], y[1]] + D[x[1], y[0]]) / 4)
        * (u[x[2], y[0]] - u[x[1], y[1]])
        / (ti.sqrt(2) * dx)
    )
    F_m05x_m05y = (
        ((D[x[0], y[0]] + D[x[1], y[1]] + D[x[1], y[0]] + D[x[0], y[1]]) / 4)
        * (u[x[0], y[0]] - u[x[1], y[1]])
        / (ti.sqrt(2) * dx)
    )
    D_11 = (F_05x_05y + F_m05x_05y + F_05x_m05y + F_m05x_m05y) / (ti.sqrt(2) * dx)

    return (2 / 3) * D_10 + (1 / 3) * D_11



def grid_case(row, n, fp, dtype, rng):
    nx = math.isqrt(n)
    while n % nx:
        nx -= 1
    shape = (nx, n // nx)
    scheme = row.split("-")[1]
    D, u, out = [ti.field(fp, shape=shape) for _ in range(3)]
    D.from_numpy(rng.uniform(.25, 1.75, shape).astype(dtype))
    u.from_numpy(rng.uniform(-1, 1, shape).astype(dtype))
    triplet = ti.types.vector(3, ti.i32)
    neighbors = ti.types.struct(x=triplet, y=triplet).field(shape=shape)
    dp, up = [ti.Vector.field(9, fp, shape=shape) for _ in range(2)]

    @ti.func
    def patch(field: ti.template(), i):
        x, y = neighbors[i].x, neighbors[i].y
        return ti.Vector([field[x[a], y[b]] for a, b in ti.static(ti.ndrange(3, 3))])

    @ti.kernel
    def init_neighbors():
        for i, j in out:
            neighbors[i, j].x = ti.Vector([(i + a + shape[0]) % shape[0] for a in ti.static(range(-1, 2))])
            neighbors[i, j].y = ti.Vector([(j + a + shape[1]) % shape[1] for a in ti.static(range(-1, 2))])

    @ti.kernel
    def pack():
        for i in ti.grouped(out):
            dp[i], up[i] = patch(D, i), patch(u, i)

    init_neighbors()
    pack()

    @ti.kernel
    def run(path: ti.template()):
        for i in ti.grouped(out):
            if ti.static(path == "reference"):
                if ti.static(scheme == "compact"):
                    out[i] = compact_reference(D, u, i, neighbors, 1.0)
                else:
                    out[i] = iso_divergence_on_gradient_scalar_compact_karma(D, u, i, neighbors, 1.0)
            else:
                d, v = ti.Vector.zero(fp, 9), ti.Vector.zero(fp, 9)
                if ti.static(path in ("gather-op", "gather-copy")):
                    d, v = patch(D, i), patch(u, i)
                else:
                    d, v = dp[i], up[i]
                if ti.static(path in ("copy", "gather-copy")):
                    out[i] = d.sum() + v.sum()
                else:
                    value, _ = ti.nw.grid.diffusion_row(d, v, 1.0, scheme=scheme)
                    out[i] = value

    return run, unchanged, {"stencil_value": out}


@ti.func
def simplex_reference(x, M, fp: ti.template()):
    for i in range(3):
        for j in range(3):
            if i != j:
                M[i, j] = -M[i, j]
    pending = 1
    while pending:
        ids = ti.Vector.zero(ti.i32, 3)
        count = 0
        for i in range(3):
            if x[i] <= 0:
                ids[count] = i
                count += 1
        A = M
        b = -x
        u = ti.Vector.zero(fp, 3)
        for l in range(count):
            k = ids[l]
            pivot = k
            for r in range(l + 1, count):
                i = ids[r]
                if abs(A[i, k]) > abs(A[pivot, k]):
                    pivot = i
            for r in range(count):
                j = ids[r]
                A[k, j], A[pivot, j] = A[pivot, j], A[k, j]
            b[k], b[pivot] = b[pivot], b[k]
            for r in range(l + 1, count):
                i = ids[r]
                f = A[i, k] / A[k, k]
                for t in range(l + 1, count):
                    j = ids[t]
                    A[i, j] -= f * A[k, j]
                b[i] -= f * b[k]
        for l in range(count):
            k = ids[count - 1 - l]
            for r in range(count - l, count):
                j = ids[r]
                b[k] -= A[k, j] * u[j]
            u[k] = b[k] / A[k, k]
        pending = 0
        for i in range(3):
            if x[i] <= 0:
                x[i] = 0
            else:
                for r in range(count):
                    j = ids[r]
                    x[i] += M[i, j] * u[j]
                if x[i] < 0:
                    pending = 1
    return x / x.sum()


def bounded_case(row, n, fp, dtype, rng):
    simplex = row == "S3-simplex"
    m = 3 if simplex else 6
    a = ti.Matrix.field(m, m, fp, shape=n)
    out = ti.Vector.field(m, fp, shape=n)
    x = ti.Vector.field(m, fp, shape=n)
    quotient = ti.field(fp, shape=n)
    if simplex:
        data = np.broadcast_to(np.eye(3) + 1, (n, 3, 3)).copy()
        seeds = rng.uniform(.2, .4, (n, 3))
        seeds[0::4, 0] *= -.5
        seeds[1::4, :2] *= -.5
        seeds[2::4, :2] = 0
        seeds[:, 2] = 1 - seeds[:, :2].sum(axis=1)
        x.from_numpy(seeds.astype(dtype))
    else:
        data = rng.uniform(-.05, .05, (n, m, m))
        data += data.transpose(0, 2, 1).copy()
        data += np.diag([-4, 1, 2, 2, 3, 3])
    a.from_numpy(data.astype(dtype))
    tol = float(np.finfo(dtype).eps)
    from taichi.nw._curvature import _jacobi_dir

    @ti.kernel
    def run(path: ti.template()):
        for i in out:
            H = a[i]
            if ti.static(simplex):
                if ti.static(path == "copy"):
                    out[i] = x[i] + H.sum()
                elif ti.static(path == "reference"):
                    out[i] = simplex_reference(x[i], H, fp)
                else:
                    out[i], _ = ti.nw.solvers.weighted_simplex_project(x[i], H)
            else:
                if ti.static(path == "copy"):
                    # Read the same 21 independent entries as the solver.
                    payload = ti.Vector.zero(fp, 6)
                    for j in ti.static(range(6)):
                        for k in ti.static(range(j + 1)):
                            payload[j] += H[j, k]
                    out[i] = payload
                    quotient[i] = H[0, 0]
                else:
                    v = ti.Vector([1, 2, 3, 4, 5, 6], dt=fp)
                    value = ti.cast(0, fp)
                    if ti.static(path == "reference"):
                        for j in ti.static(range(6)):
                            for k in ti.static(range(j)):
                                H[k, j] = H[j, k]
                        shift = ti.cast(0, fp)
                        for j in ti.static(range(6)):
                            total = ti.cast(0, fp)
                            for k in ti.static(range(6)):
                                total += abs(H[j, k])
                            shift = ti.max(shift, total)
                        v /= v.norm()
                        for _ in range(32):
                            w = shift * v - H @ v
                            length = w.norm()
                            if length > 0 and not ti.math.isnan(length):
                                v = w / length
                        value = v.dot(H @ v)
                    elif ti.static(path == "jacobi"):
                        v, value, _ = _jacobi_dir(H, 6, tol, 12)
                    else:
                        v, value, _ = ti.nw.solvers.min_curvature_dir(H, 6, tol, 64)
                    # Compare the action of the sign-invariant projector on e0.
                    out[i] = v * v[0]
                    quotient[i] = value

    return run, unchanged, {"phi": out} if simplex else {"projector_column": out, "curvature": quotient}


def _element_paths(evaluate, results, traffic):
    """Match logical operand reads plus result writes with a streaming copy."""
    # One read and one write per copied word. Halfwords cover odd f32 counts.
    word = 4 if traffic % 8 == 0 else 2
    count = traffic // (2*word)
    source, target = [ti.field(ti.i32 if word == 4 else ti.i16, shape=count) for _ in range(2)]
    source.fill(1)
    outputs = {}

    @ti.kernel
    def copy(source: ti.template(), target: ti.template()):
        for i in range(count):
            target[i] = source[i]

    def run(path):
        outputs.clear()
        if path == "copy":
            copy(source, target)
            outputs["copy"] = target
        else:
            evaluate(path)
            outputs.update(results)

    return run, unchanged, outputs


@ti.func
def engineering_B(g, fp: ti.template()):
    x, y, z = g
    o = ti.cast(0, fp)
    return ti.Matrix([[x, o, o], [o, y, o], [o, o, z], [y, x, o], [z, o, x], [o, z, y]])


def assembly_paths(kind):
    local = ("column_local",) if ELEMENT_COUNTS[kind][1] <= 8 else ()
    return ("reference", "column", "pair_field", "pair_local") + local + ("copy",)


def assembly_traffic(path, n, nq, width, inputs_per_point=82):
    """Logical field accesses, excluding the untimed global values reset."""
    pairs = n*n
    block = 9*pairs
    # Element zero, scatter source and atomic destination read/write.
    reads, writes = 2*block, 2*block
    if path in ("reference", "column", "pair_field"):
        reads += nq*(inputs_per_point + 3*n + 3*pairs + block)
        writes += nq*block
    elif path == "pair_local":
        reads += nq*pairs*(inputs_per_point + 6)
        writes += block
    elif path == "column_local":
        reads += nq*n*(inputs_per_point + 3 + 3*n)
        writes += block
    elif path == "copy":
        inputs = nq*(inputs_per_point + 3*n)
        reads += inputs + block
        writes += inputs + block
    else:
        raise ValueError(path)
    return dict(bytes_read_per_element=reads*width + 4*pairs, bytes_written_per_element=writes*width)


def assembly_case(row, points, fp, dtype, rng, measured):
    kind = row.split("-")[1]
    n, nq = ELEMENT_COUNTS[kind]
    if points % nq:
        raise ValueError(f"{row} needs a multiple of {nq} points")
    ne, nd = points // nq, 3*n
    ids, xyz, _, D, weight = element_data(kind, ne, dtype, rng)
    # Sorted ordered node pairs form block CSR values. All incident elements
    # use the same slot, including for shared quadratic edge nodes.
    keys = ids.astype(np.int64)[:, :, None]*len(xyz) + ids[:, None, :]
    unique, inverse = np.unique(keys.ravel(), return_inverse=True)
    slots = ti.field(ti.i32, shape=(ne, n, n))
    slots.from_numpy(inverse.reshape(ne, n, n).astype(np.int32))
    values = ti.field(fp, shape=9*len(unique))
    del keys, unique, inverse
    gradients = ti.Vector.field(3, fp, shape=(ne, nq, n))
    material = row in STIFFASM_ROWS
    hrows = 6 if material else 9
    inputs_per_point = 37 if material else 82
    shape = (6, 6) if material else (81,)
    tangent = (ti.Matrix.field(6, 6, fp, shape=(ne, nq)) if material
               else ti.Vector.field(81, fp, shape=(ne, nq)))
    weights = ti.field(fp, shape=(ne, nq))
    J = xyz[ids].transpose(0, 2, 1)[:, None] @ D
    gradients.from_numpy(D @ np.linalg.inv(J))
    weights.from_numpy((weight*np.linalg.det(J)).astype(dtype))
    tangent.from_numpy(rng.uniform(-1, 1, (ne, nq) + shape).astype(dtype))
    blocks = ti.field(fp, shape=(ne, nd, nd))

    @ti.func
    def make_column(g, A, w):
        if ti.static(material):
            return ti.nw.elements.stiffness_column(g, A, w, "voigt_gamma")
        else:
            return ti.nw.elements.pk1_stiffness_column(g, A, w)

    @ti.func
    def add_column(K, g, H):
        if ti.static(material):
            return ti.nw.elements.stiffness_block_accumulate_from_column(K, g, H)
        else:
            return ti.nw.elements.pk1_stiffness_block_accumulate_from_column(K, g, H)

    @ti.func
    def load_block(e, a, b):
        return ti.Matrix([[blocks[e, 3*a+i, 3*b+k] for k in range(3)] for i in range(3)])

    @ti.func
    def store_block(e, a, b, K):
        for i, k in ti.static(ti.ndrange(3, 3)):
            blocks[e, 3*a+i, 3*b+k] = K[i, k]

    @ti.func
    def clear(e):
        for i, k in ti.ndrange(nd, nd):
            blocks[e, i, k] = ti.cast(0, fp)

    @ti.func
    def scatter(e):
        for a, b in ti.ndrange(n, n):
            base = 9*slots[e, a, b]
            for i, k in ti.static(ti.ndrange(3, 3)):
                ti.atomic_add(values[base + 3*i + k], blocks[e, 3*a+i, 3*b+k])

    @ti.kernel
    def assemble(path: ti.template()):
        for e in range(ne):
            clear(e)
            if ti.static(path == "pair_local"):
                for b, a in ti.ndrange(n, n):
                    K = ti.Matrix.zero(fp, 3, 3)
                    for q in range(nq):
                        K = ti.nw.elements.pk1_stiffness_block_accumulate(
                            K, gradients[e, q, a], gradients[e, q, b], tangent[e, q], weights[e, q])
                    store_block(e, a, b, K)
            elif ti.static(path == "column_local"):
                for b in range(n):
                    columns = [make_column(
                        gradients[e, q, b], tangent[e, q], weights[e, q]) for q in range(nq)]
                    for a in range(n):
                        K = ti.Matrix.zero(fp, 3, 3)
                        for q in ti.static(range(nq)):
                            K = add_column(
                                K, gradients[e, q, a], columns[q])
                        store_block(e, a, b, K)
            else:
                for q in range(nq):
                    A, w = tangent[e, q], weights[e, q]
                    for b in range(n):
                        gb = gradients[e, q, b]
                        H = ti.Matrix.zero(fp, hrows, 3)
                        if ti.static(path == "reference" and material):
                            H = A @ engineering_B(gb, fp)
                        elif ti.static(path == "reference"):
                            for r, k in ti.static(ti.ndrange(9, 3)):
                                for l in ti.static(range(3)):
                                    H[r, k] += A[9*r + 3*k + l]*gb[l]
                        elif ti.static(path == "column"):
                            H = make_column(gb, A, w)
                        for a in range(n):
                            ga = gradients[e, q, a]
                            K = load_block(e, a, b)
                            if ti.static(path == "reference" and material):
                                K += w * (engineering_B(ga, fp).transpose() @ H)
                            elif ti.static(path == "reference"):
                                for i, k in ti.static(ti.ndrange(3, 3)):
                                    value = ti.cast(0, fp)
                                    for j in ti.static(range(3)):
                                        value += ga[j]*H[3*i + j, k]
                                    K[i, k] += w*value
                            elif ti.static(path == "column"):
                                K = add_column(K, ga, H)
                            elif ti.static(material):
                                K = ti.nw.elements.stiffness_block_accumulate(K, ga, gb, A, w, "voigt_gamma")
                            else:
                                K = ti.nw.elements.pk1_stiffness_block_accumulate(K, ga, gb, A, w)
                            store_block(e, a, b, K)
            scatter(e)

    @ti.kernel
    def copy(saved: ti.template(), sink: ti.template()):
        for e in range(ne):
            clear(e)
            for q in range(nq):
                sink[e, q, 0] = weights[e, q]
                A = tangent[e, q]
                for r in ti.static(range(inputs_per_point - 1)):
                    if ti.static(material):
                        sink[e, q, r+1] = A[r//6, r%6]
                    else:
                        sink[e, q, r+1] = A[r]
                for a in range(n):
                    g = gradients[e, q, a]
                    for i in ti.static(range(3)):
                        sink[e, q, inputs_per_point+3*a+i] = g[i]
            for i, k in ti.ndrange(nd, nd):
                blocks[e, i, k] = saved[e, i, k]
            scatter(e)

    def reset():
        values.fill(0)

    def run(path):
        if path == "copy":
            copy(*buffers)
        else:
            assemble(path)

    buffers = []
    if measured == "copy":
        # Preserve the same scatter payload without recomputing any stiffness.
        saved = ti.field(fp, shape=(ne, nd, nd))
        sink = ti.field(fp, shape=(ne, nq, inputs_per_point+3*n))
        reset()
        assemble("reference")
        saved.copy_from(blocks)
        buffers = [saved, sink]
    return run, reset, {"values": values}


def compare_assembly(ref, actual):
    """Check every scattered entry and the sum, allowing for atomic reordering."""
    if ref.shape != actual.shape:
        raise ValueError("different assembly output sizes")
    peak = error = norm = 0.0
    for start in range(0, ref.size, 1 << 20):
        r = ref[start:start+(1 << 20)].astype(np.float64)
        x = actual[start:start+(1 << 20)]
        if not np.isfinite(r).all() or not np.isfinite(x).all():
            raise ValueError("non-finite assembly output")
        peak = max(peak, float(np.abs(r).max()))
        norm += float(np.abs(r).sum())
        error = max(error, float(np.abs(r-x).max()))
    eps = 100*np.finfo(ref.dtype).eps
    ref_sum = float(ref.sum(dtype=np.float64))
    actual_sum = float(actual.sum(dtype=np.float64))
    if error > eps*peak or abs(ref_sum-actual_sum) > eps*norm:
        raise ValueError(f"assembly mismatch: max error {error} vs {eps*peak}, "
                         f"sum error {abs(ref_sum-actual_sum)} vs {eps*norm}")
    indices = np.linspace(0, ref.size-1, 7, dtype=np.int64)
    return {"values": dict(max_abs_diff=error, largest_output=peak,
                           reference_sum=ref_sum, actual_sum=actual_sum,
                           indices=indices.tolist(), reference_samples=ref[indices].tolist(),
                           actual_samples=actual[indices].tolist())}


def stiffness_case(row, points, fp, dtype, rng):
    mode, kind = row.split("-")
    pk1 = mode not in ("stiffness", "stiffcol")
    unroll = mode == "pk1unroll"
    n, nq = ELEMENT_COUNTS[kind]
    if points % nq:
        raise ValueError(f"{row} needs a multiple of {nq} points")
    ne = points // nq
    ids, xyz, _, D, weight = element_data(kind, ne, dtype, rng)
    if ids.shape != (ne, n) or D.shape != (nq, n, 3):
        raise ValueError(f"{row} has inconsistent connectivity or derivative tables")
    gradients = ti.Vector.field(3, fp, shape=(ne, nq, n))
    weights = ti.field(fp, shape=(ne, nq))
    if pk1:
        tangent = ti.Vector.field(81, fp, shape=(ne, nq))
    else:
        tangent = ti.Matrix.field(6, 6, fp, shape=(ne, nq))
    blocks = ti.Matrix.field(3, 3, fp, shape=(ne, n, n))
    J = xyz[ids].transpose(0, 2, 1)[:, None] @ D
    gradients.from_numpy(D @ np.linalg.inv(J))
    weights.from_numpy((weight*np.linalg.det(J)).astype(dtype))
    shape = (81,) if pk1 else (6, 6)
    tangent.from_numpy(rng.uniform(-1, 1, (ne, nq) + shape).astype(dtype))

    @ti.kernel
    def pairs(path: ti.template(), stream: ti.template()):
        for e, a, b in ti.ndrange(ne, n, n):
            K = ti.Matrix.zero(fp, 3, 3)
            for q in range(nq):
                if ti.static(stream):
                    if q > 0:
                        K = blocks[e, a, b]
                ga, gb = gradients[e, q, a], gradients[e, q, b]
                C, w = tangent[e, q], weights[e, q]
                if ti.static(pk1):
                    if ti.static(path == "op"):
                        K = ti.nw.elements.pk1_stiffness_block_accumulate(K, ga, gb, C, w)
                    else:
                        for i, k in ti.static(ti.ndrange(3, 3)):
                            value = ti.cast(0, fp)
                            for j, l in ti.static(ti.ndrange(3, 3)):
                                value += ga[j]*C[27*i + 9*j + 3*k + l]*gb[l]
                            K[i, k] += w*value
                elif ti.static(path == "op" or path == "pair" or path == "pair_stream"):
                    K = ti.nw.elements.stiffness_block_accumulate(K, ga, gb, C, w, "voigt_gamma")
                else:
                    K += w * (engineering_B(ga, fp).transpose() @ C @ engineering_B(gb, fp))
                if ti.static(stream):
                    blocks[e, a, b] = K
            if ti.static(not stream):
                blocks[e, a, b] = K

    @ti.func
    def store_column_block(e, q, a, b, H, w, path: ti.template()):
        ga = gradients[e, q, a]
        K = ti.Matrix.zero(fp, 3, 3)
        if q > 0:
            K = blocks[e, a, b]
        if ti.static(path == "op"):
            K = ti.nw.elements.pk1_stiffness_block_accumulate_from_column(K, ga, H)
        else:
            for i, k in ti.static(ti.ndrange(3, 3)):
                value = ti.cast(0, fp)
                for j in ti.static(range(3)):
                    value += ga[j]*H[3*i + j, k]
                K[i, k] += w*value
        blocks[e, a, b] = K

    @ti.kernel
    def columns(path: ti.template()):
        for e, b in ti.ndrange(ne, n):
            for q in range(nq):
                gb = gradients[e, q, b]
                A, w = tangent[e, q], weights[e, q]
                H = ti.Matrix.zero(fp, 9, 3)
                if ti.static(path == "op"):
                    H = ti.nw.elements.pk1_stiffness_column(gb, A, w)
                else:
                    for r, k in ti.static(ti.ndrange(9, 3)):
                        for l in ti.static(range(3)):
                            H[r, k] += A[9*r + 3*k + l]*gb[l]
                if ti.static(unroll and path == "op"):
                    for a in ti.static(range(n)):
                        store_column_block(e, q, a, b, H, w, path)
                else:
                    for a in range(n):
                        store_column_block(e, q, a, b, H, w, path)

    @ti.func
    def store_material_block(e, q, a, b, H, w, path: ti.template()):
        ga = gradients[e, q, a]
        K = ti.Matrix.zero(fp, 3, 3)
        if q > 0:
            K = blocks[e, a, b]
        if ti.static(path == "op_ref"):
            # The sparse first stage already included the weight.
            K += engineering_B(ga, fp).transpose() @ H
        elif ti.static(path == "ref_op" or path == "column_late"):
            K += w * ti.nw.elements.stiffness_block_from_column(ga, H)
        elif ti.static(path == "column" or path == "column_unroll"):
            K = ti.nw.elements.stiffness_block_accumulate_from_column(K, ga, H)
        else:
            K += w * (engineering_B(ga, fp).transpose() @ H)
        blocks[e, a, b] = K

    @ti.kernel
    def material_columns(path: ti.template()):
        for e, b in ti.ndrange(ne, n):
            for q in range(nq):
                gb = gradients[e, q, b]
                C, w = tangent[e, q], weights[e, q]
                H = ti.Matrix.zero(fp, 6, 3)
                if ti.static(path == "column_late"):
                    H = ti.nw.elements.stiffness_column(gb, C, ti.cast(1, fp), "voigt_gamma")
                elif ti.static(path == "column" or path == "column_unroll" or path == "op_ref"):
                    H = ti.nw.elements.stiffness_column(gb, C, w, "voigt_gamma")
                else:
                    H = C @ engineering_B(gb, fp)
                if ti.static(path == "column_unroll"):
                    for a in ti.static(range(n)):
                        store_material_block(e, q, a, b, H, w, path)
                else:
                    for a in range(n):
                        store_material_block(e, q, a, b, H, w, path)

    def run(path):
        if path == "two_stage" or (mode == "stiffcol" and path not in ("pair", "pair_stream")):
            material_columns(path)
        elif pk1 and (path == "reference" or (path == "op" and mode in ("pk1col", "pk1unroll"))):
            columns(path)
        else:
            pairs(path, path == "pair_stream" or (mode == "pk1stream" and path == "op"))

    # Count distinct input and output bytes once, independent of pair reuse.
    scalars = ne*(nq*(3*n + 1 + math.prod(shape)) + 9*n*n)
    return _element_paths(run, {"blocks": blocks}, scalars*np.dtype(dtype).itemsize)


def volume_action_case(row, points, fp, dtype, rng):
    op, kind = row.split("-")
    brick = kind.startswith("hex")
    nq = 8 if brick else (4 if kind == "tet10" and op != "cornerlen" else 1)
    if points % nq:
        raise ValueError(f"{row} needs a multiple of {nq} points")
    ne = points // nq
    ids, xyz, disp, deriv, weight = element_data(kind, ne, dtype, rng)
    n = ids.shape[1]
    quadratic = n in (10, 20)
    corners = corner_D = None
    if op == "cfl":
        order = [0, 4, 6, 2, 1, 5, 7, 3] if brick else list(range(4))
        linear = element_data("hex8" if brick else "tet4", 1, dtype, rng)[3]
        corners = ti.Matrix.field(len(order), 3, fp, shape=ne)
        corners.from_numpy(xyz[ids[:, order]])
        corner_D = ti.Matrix.field(len(order), 3, fp, shape=len(linear))
        corner_D.from_numpy(np.ascontiguousarray(linear[:, order]))
    if op == "cornerlen":
        deriv = element_data("hex8" if brick else "tet4", 1, dtype, rng)[3]
        if brick:
            order = [0, 4, 6, 2, 1, 5, 7, 3]
            ids[:, :8] = ids[:, order]
            deriv = deriv[:, order]
        n = deriv.shape[1]
        ids = ids[:, :n]
    X, U = [ti.Matrix.field(n, 3, fp, shape=ne) for _ in range(2)]
    X.from_numpy(xyz[ids])
    U.from_numpy(disp[ids])
    D = ti.Matrix.field(deriv.shape[1], 3, fp, shape=nq)
    D.from_numpy(np.ascontiguousarray(deriv))
    w = ti.field(fp, shape=nq)
    w.fill(weight)
    scalar = ti.field(fp, shape=ne)
    outputs = {"scalar": scalar}
    grad = None  # Kernel capture visits both static branches before pruning.
    if op == "fbar":
        grad = ti.Matrix.field(n, 3, fp, shape=ne)
        outputs["grad"] = grad
    faces = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
             (2, 3, 7, 6), (3, 0, 4, 7)) if brick else ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))

    @ti.kernel
    def run(path: ti.template()):
        for i in range(ne):
            x = X[i]
            if ti.static(op == "cfl"):
                if ti.static(path in ("op", "native")):
                    h, _ = ti.nw.elements.element_cfl_length(x, D, w, nq, native=ti.static(path == "native"))
                    scalar[i] = h
                elif ti.static(path == "reference"):
                    volume = ti.cast(0, fp)
                    energy = ti.cast(0, fp)
                    for q in range(nq):
                        d = D[q]
                        jac = x.transpose() @ d
                        dv = w[q] * ti.abs(jac.determinant())
                        gradients = d @ jac.inverse()
                        volume += dv
                        energy += dv * n * gradients.norm_sqr()
                    scalar[i] = ti.cast(2, fp) * ti.sqrt(volume / energy)
                else:
                    h, _ = ti.nw.elements.corner_dilatational_length(corners[i], corner_D, quadratic)
                    scalar[i] = h
            elif ti.static(op == "fbar"):
                u = U[i]
                if ti.static(path in ("op", "native")):
                    j, g, _ = ti.nw.elements.fbar_dilatation(x, u, D, w, native=ti.static(path == "native"))
                    scalar[i], grad[i] = j, g
                else:
                    V = ti.cast(0, fp)
                    v = V
                    G = ti.Matrix.zero(fp, n, 3)
                    for q in range(nq):
                        J = x.transpose() @ D[q]
                        d = D[q] @ J.inverse()
                        F = ti.Matrix.identity(fp, 3) + u.transpose() @ d
                        dv = w[q]*J.determinant()
                        V += dv
                        v += dv*F.determinant()
                        G += dv*F.determinant()*(d @ F.inverse())
                    scalar[i], grad[i] = v/V, G/v
            elif ti.static(path == "op"):
                h, _ = ti.nw.elements.corner_dilatational_length(x, D, quadratic)
                scalar[i] = h
            else:
                volume = ti.cast(0, fp)
                area = ti.cast(0, fp)
                if ti.static(brick):
                    for q in ti.static(range(8)):
                        volume += (x[:8, :].transpose() @ D[q]).determinant()
                else:
                    edges = D[0].transpose() @ x
                    volume = edges[0, :].dot(edges[1, :].cross(edges[2, :])) / 2
                for f in ti.static(faces):
                    a = x[f[2], :]-x[f[0], :]
                    b = x[f[1], :]-x[f[0], :]
                    if ti.static(brick):
                        b = x[f[3], :]-x[f[1], :]
                    area = ti.max(area, a.cross(b).norm()/2)
                scalar[i] = ti.abs(volume)/area
                if ti.static(quadratic):
                    scalar[i] /= 2

    # Logical traffic per element includes each point table and all stored outputs.
    scalars = 3*n + nq*3*n + 1
    if op == "fbar":
        scalars += 6*n + nq
    elif op == "cfl":
        scalars += nq
    return _element_paths(run, outputs, ne*scalars*np.dtype(dtype).itemsize)


def face_action_case(row, points, fp, dtype, rng):
    op, kind = row.split("-")
    n = int(kind[-1])
    if op == "mass":
        nf = (points + n - 1) // n
        x, y = [ti.field(fp, shape=points) for _ in range(2)]
        x.from_numpy(rng.random(points).astype(dtype))
        ptr = ti.field(ti.i32, shape=points+1)
        ids = np.arange(nf*n, dtype=np.int32) % points
        ptr.from_numpy(np.r_[0, np.cumsum(np.bincount(ids))].astype(np.int32))
        face, slot = [ti.field(ti.i32, shape=len(ids)) for _ in range(2)]
        order = np.argsort(ids, kind="stable").astype(np.int32)
        face.from_numpy(order // n)
        slot.from_numpy(order % n)
        conn = ti.field(ti.i32, shape=(nf, n))
        conn.from_numpy(ids.reshape(nf, n))
        N = ti.field(fp, shape=(9, n))
        N.from_numpy(rng.random((9, n)).astype(dtype))
        w = ti.field(fp, shape=(nf, 9))
        w.from_numpy(rng.random((nf, 9)).astype(dtype))

        @ti.kernel
        def mass(path: ti.template()):
            for i in range(points):
                if ti.static(path == "op"):
                    y[i] = ti.nw.elements.face_mass_apply(i, x, ptr, face, slot, conn, N, w)
                else:
                    total = ti.cast(0, fp)
                    for k in range(ptr[i], ptr[i+1]):
                        f = face[k]
                        for q in ti.static(range(9)):
                            s = ti.cast(0, fp)
                            for a in ti.static(range(n)):
                                s += N[q, a]*x[conn[f, a]]
                            total += w[f, q]*N[q, slot[k]]*s
                    y[i] = total

        # Two offsets per row, face/slot per incidence, one connectivity
        # index per interpolation term. Each point reads N, x, weight and N_b.
        indices = 2*points + len(ids)*(2 + 9*n)
        floats = points + len(ids)*9*(2*n + 2)
        return _element_paths(mass, {"mass": y}, indices*4 + floats*np.dtype(dtype).itemsize)

    # "soa" is the op on fields that keep each component contiguous.
    layouts = (ti.Layout.AOS, ti.Layout.SOA)
    nodal = [rng.random((points, n, 3)).astype(dtype) for _ in range(2)]
    D = ti.Matrix.field(n, 2, fp, shape=())
    d = rng.normal(size=(n, 2))
    D[None] = (d-d.mean(axis=0)).tolist()
    shape = ti.Vector.field(n, fp, shape=())
    shape.fill(1/n)
    C = ti.Matrix.field(3, 3, fp, shape=())
    C[None] = rng.random((3, 3)).tolist()
    fields = []
    for layout in layouts:
        X, U = [ti.Matrix.field(n, 3, fp, shape=points, layout=layout) for _ in range(2)]
        fields.append((X, U, ti.Matrix.field(3 if op == "frame" else n, 3, fp, shape=points, layout=layout),
                       ti.field(fp, shape=points), ti.Vector.field(3, fp, shape=points, layout=layout),
                       ti.Vector.field(2, fp, shape=points, layout=layout)))
    for X, U, *_ in fields:
        X.from_numpy(nodal[0])
        U.from_numpy(nodal[1])
    if op == "localjump":
        C[None] = np.linalg.qr(rng.normal(size=(3, 3)))[0].tolist()

    @ti.kernel
    def run(path: ti.template(), X: ti.template(), U: ti.template(), out: ti.template(), area: ti.template(),
            local_out: ti.template(), slide: ti.template()):
        for i in range(points):
            x = X[i]
            if ti.static(op == "frame"):
                if ti.static(path == "op"):
                    R, jac, _ = ti.nw.elements.surface_frame(x, D[None])
                    out[i], area[i] = R, jac
                else:
                    g = D[None].transpose() @ x
                    cross = g[0, :].cross(g[1, :])
                    normal = cross/(cross.norm()+ti.cast(1e-30, fp))
                    tangent = g[0, :]/(g[0, :].norm()+ti.cast(1e-30, fp))
                    out[i] = ti.Matrix.rows([normal, tangent, normal.cross(tangent)])
                    area[i] = cross.norm()
            elif ti.static(path == "op"):
                if ti.static(op == "localjump"):
                    local, direction, _ = ti.nw.elements.face_local_jump(x, U[i], shape[None], C[None])
                    local_out[i], slide[i] = local, direction
                else:
                    out[i] = ti.nw.elements.face_tangent_action(x, U[i], shape[None], C[None])
            else:
                jump = ti.Vector.zero(fp, 3)
                for a in ti.static(range(n)):
                    jump += shape[None][a]*(U[i][a, :]-x[a, :])
                if ti.static(op == "localjump"):
                    local = C[None] @ jump
                    shear = ti.Vector([local[1], local[2]])
                    local_out[i] = local
                    slide[i] = shear/(shear.norm()+ti.cast(1e-30, fp))
                else:
                    out[i] = shape[None].outer_product(C[None] @ jump)

    results = {}

    def evaluate(path):
        used = fields[path == "soa"]
        run("op" if path == "soa" else path, *used)
        _, _, out, area, local_out, slide = used
        results.update({"frame": {"frame": out, "area": area}, "localjump": {"jump": local_out, "direction": slide},
                        "tangent": {"forces": out}}[op])

    scalars = {"frame": 5*n + 10, "localjump": 7*n + 9 + 5, "tangent": 10*n + 9}[op]
    return _element_paths(evaluate, results, points*scalars*np.dtype(dtype).itemsize)


# Extra paths of K-hw_pk1_jvp: hw_pk1_tangent in place of nine directions, inline and native.
TANGENT_PATHS = ("tangent", "tangent-native")


def kinematics_case(row, n, fp, dtype, rng):
    op = row.split("-")[1]
    kin = ti.nw.kinematics
    # Kernel creation reads all closure cells before static branch selection.
    velocity = grad = tangent = C = rotation = projected = None
    if op == "hw_increment_velocity":
        nodes = {"tet4": 4, "hex8": 8, "tet10": 10, "hex20": 20}[row.split("-")[2]]
        velocity, grad = [ti.Matrix.field(nodes, 3, fp, shape=n) for _ in range(2)]
        velocity.from_numpy(rng.normal(scale=0.1, size=(n, nodes, 3)).astype(dtype))
        g = rng.normal(scale=0.1, size=(n, nodes, 3))
        grad.from_numpy((g-g.mean(axis=1, keepdims=True)).astype(dtype))

    def matrices(size):
        data = np.eye(size) + rng.normal(scale=0.04, size=(n, size, size))
        f = ti.Matrix.field(size, size, fp, shape=n)
        f.from_numpy(data.astype(dtype))
        return f

    F, X = matrices(3), matrices(3)
    out = ti.Matrix.field(3, 3, fp, shape=n)
    outputs = {"value": out}
    if op in ("spatial_pullback_jvp", "pk1_to_pk2_pullback", "hw_pk1_jvp"):
        size = 6 if op == "spatial_pullback_jvp" else 9
        tangent = ti.Matrix.field(size, size, fp, shape=n)
        outputs["tangent"] = tangent
        C = matrices(6 if op == "hw_pk1_jvp" else size)
    if op == "pk1_to_pk2_pullback":
        projected = ti.Matrix.field(6, 6, fp, shape=n)
        outputs["voigt"] = projected
    if op in ("hw_increment", "hw_increment_velocity"):
        rotation = ti.Matrix.field(3, 3, fp, shape=n)
        outputs["rotation"] = rotation

    @ti.func
    def basis(b: ti.template()):
        i, j = ti.static(PAIRS[b])
        M = ti.Matrix.zero(fp, 3, 3)
        w = ti.cast(1, fp)
        if ti.static(i != j):
            w = w / ti.sqrt(ti.cast(2, fp))
        M[i, j] = w
        M[j, i] = w
        return M

    @ti.kernel
    def run(path: ti.template()):
        for p in out:
            A, Z = F[p], X[p]
            I = ti.Matrix.identity(fp, 3)
            half = ti.cast(0.5, fp)
            S = (Z + Z.transpose()) * half
            if ti.static(path == "copy"):
                out[p] = A
                if ti.static(op in ("hw_increment", "hw_increment_velocity")):
                    rotation[p] = Z
                elif ti.static(op in ("spatial_pullback_jvp", "pk1_to_pk2_pullback")):
                    tangent[p] = C[p]
                    if ti.static(op == "pk1_to_pk2_pullback"):
                        projected[p] = ti.Matrix.identity(fp, 6) * A[0, 0]
                elif ti.static(op == "hw_pk1_jvp"):
                    tangent[p] = ti.Matrix.identity(fp, 9) * A[0, 0]
            elif ti.static(op == "green_strain"):
                if ti.static(path == "op"):
                    out[p] = kin.green_strain(A)
                else:
                    out[p] = (A.transpose() @ A - I) * half
            elif ti.static(op == "admissible_rank1_jump"):
                normal = ti.Vector.unit(3, 0, fp)
                trial = Z @ normal
                if ti.static(path == "op"):
                    a, lo, hi, flag, status = kin.admissible_rank1_jump(
                        A, normal, half, ti.Vector.zero(fp, 3), trial)
                    out[p] = a.outer_product(normal)
                else:
                    q = A.inverse().transpose() @ normal
                    m = q / q.norm()
                    y = trial.dot(m)
                    bound = half / q.norm()
                    if ti.abs(y) >= bound:
                        trial += (half * ti.select(y > 0, bound, -bound) - y) * m
                    out[p] = trial.outer_product(normal)
            elif ti.static(op == "pk1_to_pk2_pullback"):
                if ti.static(path == "op"):
                    out[p], D, code = kin.pk1_to_pk2_pullback(Z, C[p], A)
                    tangent[p] = D
                    projected[p] = ti.nw.tensors.mandel_to_voigt(ti.nw.tensors.t4_minor_projection_to_mandel(D))
                else:
                    B = A.inverse()
                    Y = B @ Z
                    out[p] = Y
                    material = C[p]
                    G = ti.Matrix.zero(fp, 9, 9)
                    T = ti.Matrix.zero(fp, 9, 9)
                    D = ti.Matrix.zero(fp, 9, 9)
                    for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                        G[3*i+j, 3*k+l] = material[3*i+j, 3*k+l] - ti.cast(i == k, fp) * Y[l, j]
                    for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                        acc = ti.cast(0, fp)
                        for r in ti.static(range(3)):
                            acc += B[i, r] * G[3*r+j, 3*k+l]
                        T[3*i+j, 3*k+l] = acc
                    for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                        acc = ti.cast(0, fp)
                        for r in ti.static(range(3)):
                            acc += B[k, r] * T[3*i+j, 3*r+l]
                        D[3*i+j, 3*k+l] = acc
                    tangent[p] = D
                    for a, b in ti.static(ti.ndrange(6, 6)):
                        i, j = ti.static(PAIRS[a])
                        k, l = ti.static(PAIRS[b])
                        weight = ti.cast(ti.static(0.25 if k == l else 0.5), fp)
                        projected[p][a, b] = weight * (
                            D[3*i+j, 3*k+l] + D[3*j+i, 3*k+l] +
                            D[3*i+j, 3*l+k] + D[3*j+i, 3*l+k])
            elif ti.static(op in ("spatial_to_pk2", "spatial_pullback_jvp")):
                if ti.static(path == "op"):
                    if ti.static(op == "spatial_to_pk2"):
                        out[p], code = kin.spatial_to_pk2(S, A)
                    else:
                        out[p], D, code = kin.spatial_pullback_jvp(S, ti.nw.tensors.voigt_to_mandel(C[p]), A, True)
                        tangent[p] = ti.nw.tensors.mandel_to_voigt(D)
                else:
                    B = A.inverse()
                    Y = A.determinant() * (B @ S @ B.transpose())
                    out[p] = Y
                    if ti.static(op == "spatial_pullback_jvp"):
                        M = B @ B.transpose()
                        T = ti.Matrix.zero(fp, 6, 6)
                        D = ti.Matrix.zero(fp, 6, 6)
                        for b in ti.static(range(6)):
                            E = basis(b)
                            pushed = B @ E @ B.transpose()
                            i, j = ti.static(PAIRS[b])
                            unit = ti.Matrix.zero(fp, 3, 3)
                            unit[i, j] = ti.cast(1, fp)
                            unit[j, i] = ti.cast(1, fp)
                            m, y = M[i, j], Y[i, j]
                            if ti.static(i != j):
                                m += M[j, i]
                                y += Y[j, i]
                            geo = -(M @ unit @ Y) - (Y @ unit @ M)
                            geo += half * (Y * m + M * y)
                            for a in ti.static(range(6)):
                                i0, j0 = ti.static(PAIRS[a])
                                left = basis(a)
                                acc = ti.cast(0, fp)
                                for r, s in ti.static(ti.ndrange(3, 3)):
                                    acc += left[r, s] * pushed[r, s]
                                T[a, b], D[a, b] = acc, geo[i0, j0]
                        scales = ti.Vector.zero(fp, 6)
                        for a in ti.static(range(6)):
                            scales[a] = ti.sqrt(ti.cast(ti.static(1 if a < 3 else 2), fp))
                        CM = ti.Matrix.zero(fp, 6, 6)
                        for a, b in ti.static(ti.ndrange(6, 6)):
                            CM[a, b] = C[p][a, b] * scales[a] / scales[b]
                        push = A.determinant() * T @ CM @ T.transpose()
                        for a, b in ti.static(ti.ndrange(6, 6)):
                            D[a, b] += half*(push[a, b]+push[b, a])*scales[b]/scales[a]
                        tangent[p] = D
            elif ti.static(op == "hw_increment_velocity" and path in ("op", "native")):
                out[p], rotation[p] = kin.hw_increment_velocity(
                    velocity[p], grad[p], half, native=ti.static(path == "native"))
            else:
                H = ti.Matrix.zero(fp, 3, 3)
                E = ti.Matrix.zero(fp, 3, 3)
                R = ti.Matrix.zero(fp, 3, 3)
                W = ti.Matrix.zero(fp, 3, 3)
                B = ti.Matrix.zero(fp, 3, 3)
                if ti.static(path == "op" or path in TANGENT_PATHS):
                    H, E, R, W, B, code = kin.hw_increment(Z, A)
                else:
                    B = ((A + Z) * half).inverse()
                    H = (A - Z) @ B
                    if ti.static(op == "hw_increment_velocity"):
                        H = velocity[p].transpose() @ grad[p] * half
                    E = (H + H.transpose()) * half
                    spin = (H - H.transpose()) * ti.cast(0.125, fp)
                    W = (I - spin).inverse()
                    R = W @ (I + spin)
                if ti.static(op == "hw_pk1_jvp"):
                    J, L = A.determinant(), A.inverse()
                    # Different law matrices, stresses and a full eigenstrain, so that exchanged operands show.
                    eigen = (A + A.transpose()) * ti.cast(0.125, fp)
                    carried = S + eigen
                    law = ti.Matrix.zero(fp, 6, 6)
                    law_stress = ti.Matrix.zero(fp, 6, 6)
                    if ti.static(path == "op" or path in TANGENT_PATHS):
                        law = ti.nw.tensors.voigt_to_mandel(C[p])
                        law_stress = ti.nw.tensors.voigt_to_mandel(C[p].transpose())
                    else:
                        out[p] = J * S @ L.transpose()
                    if ti.static(path in TANGENT_PATHS):
                        out[p], tangent[p] = kin.hw_pk1_tangent(
                            L, J, H, R, W, B, carried, eigen, S, law_stress, law, storage="t4",
                            native=ti.static(path == "tangent-native"))
                    else:
                        for b in range(9):
                            G = ti.Matrix.zero(fp, 3, 3)
                            G[b//3, b%3] = ti.cast(1, fp)
                            P = ti.Matrix.zero(fp, 3, 3)
                            if ti.static(path == "op"):
                                stress, P = kin.hw_pk1_jvp(
                                    G, L, J, H, R, W, B, carried, eigen, S, law_stress, law)
                                if b == 0:
                                    out[p] = stress
                            else:
                                h = (I-half*H) @ G @ B
                                w = W @ ((h-h.transpose()) * ti.cast(0.125, fp)) @ (I+R) @ R.transpose()
                                ds = w @ carried - carried @ w
                                de = (h+h.transpose())*half - w @ eigen + eigen @ w
                                u = ti.Vector.zero(fp, 6)
                                e = ti.Vector.zero(fp, 6)
                                for a in ti.static(range(6)):
                                    i, j = ti.static(PAIRS[a])
                                    u[a], e[a] = ds[i, j], de[i, j]
                                v = C[p].transpose() @ u + C[p] @ e
                                mid = ti.Matrix.zero(fp, 3, 3)
                                for a in ti.static(range(6)):
                                    i, j = ti.static(PAIRS[a])
                                    mid[i, j] = v[a]
                                    mid[j, i] = v[a]
                                P = J*(w @ S - S @ w + R @ mid @ R.transpose() + (L @ G).trace()*S) @ L.transpose()
                                P -= J*S @ L.transpose() @ G.transpose() @ L.transpose()
                            for i, j in ti.static(ti.ndrange(3, 3)):
                                tangent[p][3*i+j, b] = P[i, j]
                else:
                    rotation[p] = R
                    out[p] = E
                    if ti.static(op == "hw_increment_velocity"):
                        out[p] = E / half

    return run, unchanged, outputs


# Extra paths of P-pk2_to_pk1_tangent. "reference9" is the shorter loop form, for a C with minor symmetries;
# the others are the operation with its native body and with a C in Mandel form.
MATERIAL_PATHS = ("reference9", "native", "mandel", "mandel-native")


def material_tangent_case(row, n, fp, dtype, rng):
    """dP/dF from the PK2 stress and the material tangent, against the nested loops of a constitutive law."""
    small = rng.normal(size=(n, 6, 6))
    pairs = [PAIRS.index(tuple(sorted(divmod(r, 3)))) for r in range(9)]
    scale = np.array([1, 1, 1, 2**-0.5, 2**-0.5, 2**-0.5])[pairs]
    F, S = [ti.Matrix.field(3, 3, fp, shape=n) for _ in range(2)]
    C6 = ti.Matrix.field(6, 6, fp, shape=n)
    C, out = [ti.Vector.field(81, fp, shape=n) for _ in range(2)]
    F.from_numpy((np.eye(3) + rng.normal(scale=0.04, size=(n, 3, 3))).astype(dtype))
    stress = rng.normal(size=(n, 3, 3))
    S.from_numpy((stress + stress.transpose(0, 2, 1)).astype(dtype))
    C6.from_numpy(small.astype(dtype))
    full = small[:, pairs][:, :, pairs] * scale[:, None] * scale
    C.from_numpy(full.reshape(n, 81).astype(dtype))

    @ti.kernel
    def run(path: ti.template()):
        for p in out:
            X, Y = F[p], S[p]
            if ti.static(path == "copy"):
                A = C[p]
                A[0] += X.sum() + Y.sum()
                out[p] = A
            elif ti.static(path in ("mandel", "mandel-native")):
                out[p] = ti.nw.kinematics.pk2_to_pk1_tangent(X, Y, C6[p], native=ti.static(path == "mandel-native"))
            elif ti.static(path in ("op", "native")):
                out[p] = ti.nw.kinematics.pk2_to_pk1_tangent(X, Y, C[p], native=ti.static(path == "native"))
            else:
                D = C[p]
                A = ti.Vector.zero(fp, 81)
                half = ti.cast(0.5, fp)
                for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                    value = ti.cast(i == k, fp) * Y[l, j]
                    if ti.static(path == "reference9"):
                        for m, r in ti.ndrange(3, 3):
                            value += X[i, m] * D[m*27 + j*9 + l*3 + r] * X[k, r]
                    else:
                        for m, r, s in ti.ndrange(3, 3, 3):
                            strain = half * (ti.cast(l == r, fp) * X[k, s] + ti.cast(l == s, fp) * X[k, r])
                            value += X[i, m] * D[m*27 + j*9 + r*3 + s] * strain
                    A[i*27 + j*9 + k*3 + l] = value
                out[p] = A

    return run, unchanged, {"tangent": out}


@ti.func
def axial_half_rotation(H, fp: ti.template()):
    """The half rotation of ``hw_increment`` from the axial vector ``a`` of ``W = (H - H^T)/8``.

    ``(I - W)^-1 = (I + W + a a^T)/(1 + a.a)`` and ``R = 2 (I - W)^-1 - I``.
    """
    a = ti.Vector([H[2, 1]-H[1, 2], H[0, 2]-H[2, 0], H[1, 0]-H[0, 1]]) * ti.cast(0.125, fp)
    one = ti.cast(1, fp)
    d = ti.cast(2, fp) / (one + a.dot(a))
    b = d * a
    x, y, z = b[0]*a[1], b[0]*a[2], b[1]*a[2]
    # The diagonal of d (1 + a a^T) - I, without the difference of two numbers near one.
    u, v, w = b[0]*a[0], b[1]*a[1], b[2]*a[2]
    return ti.Matrix([[one - (v + w), x - b[2], y + b[1]],
                      [x + b[2], one - (u + w), z - b[0]],
                      [y - b[1], z + b[0], one - (u + v)]])


@ti.func
def rank1_jump_reference(F, n, c, current, trial, lemma: ti.template(), fp: ti.template()):
    """``admissible_rank1_jump`` with branches. The determinants of both phases are formed from
    their gradients or, with ``lemma``, as ``J (1 + s a.q)`` with ``q = F^-T n``."""
    zero, one, half = ti.cast(0, fp), ti.cast(1, fp), ti.cast(0.5, fp)
    B, J, status = ti.nw.tensors.inverse3_det(F, require_positive=True)
    a = trial
    if status == 0:
        q = B.transpose() @ n
        length = q.norm()
        status = ti.nw.kinematics.STATUS_OUTSIDE_BOUNDS
        if length > zero and c > zero and c < one:
            m = q / length
            lo, hi = -c / length, (one - c) / length
            x, y = current.dot(m), trial.dot(m)
            if lo < x and x < hi:
                if y <= lo or y >= hi:
                    a += ((x + ti.select(y <= lo, lo, hi)) * half - y) * m
                plus, minus = zero, zero
                if ti.static(lemma):
                    s = a.dot(q)
                    plus, minus = J * (one + s / c), J * (one - s / (one - c))
                else:
                    jump = a.outer_product(n)
                    plus, minus = (F + jump / c).determinant(), (F - jump / (one - c)).determinant()
                if plus > zero and minus > zero:
                    status = 0
    return a, status


def fused_case(row, n, fp, dtype, rng):
    """A step of an explicit stress update with ``hw_increment``, or a jump iteration with bounds."""
    op, steps = row.split("-")[1], int(row.split("-")[2])
    kin = ti.nw.kinematics
    # The end gradient, the start gradient and a third operand: the stress, or the jump directions.
    F, start, third, out = [ti.Matrix.field(3, 3, fp, shape=n) for _ in range(4)]
    status = ti.field(ti.i32, shape=n)
    for data in (F, start):
        data.from_numpy((np.eye(3) + rng.normal(scale=0.04, size=(n, 3, 3))).astype(dtype))
    stress = rng.normal(size=(n, 3, 3))
    third.from_numpy((stress + stress.transpose(0, 2, 1)).astype(dtype))

    @ti.func
    def increment(before, after, path: ti.template()):
        """Strain increment, half rotation and status of one step."""
        half = ti.cast(0.5, fp)
        D, R, code = ti.Matrix.zero(fp, 3, 3), ti.Matrix.zero(fp, 3, 3), 0
        if ti.static(path == "op"):
            H, E, Q, A, B, c = kin.hw_increment(before, after)
            D, R, code = E, Q, c
        elif ti.static(path == "axial"):
            B, J, c = ti.nw.tensors.inverse3_det((before + after) * half, require_positive=True)
            H = (after - before) @ B
            D, R, code = (H + H.transpose()) * half, axial_half_rotation(H, fp), c
        else:
            H = (after - before) @ ((before + after) * half).inverse()
            I = ti.Matrix.identity(fp, 3)
            W = (H - H.transpose()) * ti.cast(0.125, fp)
            D, R = (H + H.transpose()) * half, (I - W).inverse() @ (I + W)
        return D, R, code

    @ti.kernel
    def run(path: ti.template()):
        for p in range(n):
            X, Y, S = F[p], start[p], third[p]
            I = ti.Matrix.identity(fp, 3)
            code = 0
            if ti.static(path == "copy"):
                out[p] = X + Y + S
            elif ti.static(op == "hw_increment"):
                move = (X - Y) * ti.cast(1 / steps, fp)
                before = Y
                for _ in range(steps):
                    after = before + move
                    D, R, c = increment(before, after, path)
                    code |= c
                    S = R @ S @ R.transpose() + ti.cast(2, fp) * D.trace() * I + ti.cast(6, fp) * D
                    S = R @ S @ R.transpose()
                    before = after
                out[p] = X.determinant() * S @ X.inverse().transpose()
            else:
                normal = ti.Vector([Y[0, 0], Y[1, 0], Y[2, 0]])
                c = ti.cast(0.375, fp)
                a = ti.Vector.zero(fp, 3)
                for k in range(steps):
                    # The step grows, so later trials meet a bound.
                    trial = a + S @ normal * (ti.cast(0.125, fp) * ti.cast(k + 1, fp))
                    moved, failed = trial, 0
                    if ti.static(path == "op"):
                        r, lo, hi, flag, s = kin.admissible_rank1_jump(X, normal, c, a, trial)
                        moved, failed = r, s
                    else:
                        r, s = rank1_jump_reference(X, normal, c, a, trial, ti.static(path == "lemma"), fp)
                        moved, failed = r, s
                    if failed == 0:
                        a = moved
                    code += failed
                out[p] = a.outer_product(normal)
            status[p] = code

    return run, unchanged, {"value": out, "status": status}


def update_case(row, n, fp, dtype, rng):
    name = row.split("-")[1]
    arrays = row.endswith("-ndarray")
    diagonal = row.endswith("-diagonal")
    vector = diagonal or row.endswith("-vector")
    width = 3 if vector else 1
    make = ti.ndarray if arrays else ti.field

    def allocate():
        return ti.Vector.field(3, fp, shape=n) if vector else make(fp, shape=n)

    out, x, v, a = [allocate() for _ in range(4)]
    mass = ti.field(fp, shape=n)
    mask = ti.field(ti.i32, shape=n)
    valid = ti.field(ti.i32, shape=())
    # Each copied scalar accounts for one read and one write.
    traffic = {"clamp_upper": 2, "elementwise_max": 3, "add_abs": 3, "lincomb": 4}
    scalars = 3*width + 1 if diagonal else traffic[name]*width
    size, odd = divmod(n*scalars, 2)
    src, dst = [make(fp, shape=size) for _ in range(2)]
    tail = ti.field(fp, shape=())
    for field in (x, v, a):
        field.from_numpy(rng.normal(size=(n, width) if vector else n).astype(dtype))
    src.fill(1)
    mass.from_numpy(rng.uniform(1, 2, size=n).astype(dtype))
    mask.fill(1)
    valid[None] = 1
    arg = ti.types.ndarray() if arrays else ti.template()

    @ti.kernel
    def reference(out: arg, x: arg, v: arg, a: arg, dt: ti.f64, half_dt2: ti.f64):
        for i in out:
            if ti.static(diagonal):
                if valid[None] and mask[i]:
                    out[i] = out[i] + dt*mass[i]*v[i]
            elif ti.static(name == "elementwise_max"):
                out[i] = ti.max(out[i], v[i])
            elif ti.static(name == "add_abs"):
                out[i] = out[i] + ti.abs(v[i])
            elif ti.static(name == "clamp_upper"):
                finite = 0
                if ti.static(fp == ti.f32):
                    finite = (ti.bit_cast(out[i], ti.i32) & 0x7f800000) != 0x7f800000
                else:
                    exponent = ti.i64(2047) << 52
                    finite = (ti.bit_cast(out[i], ti.i64) & exponent) != exponent
                if finite:
                    out[i] = ti.min(out[i], ti.cast(dt, fp))
            else:
                out[i] = x[i] + dt*v[i] + half_dt2*a[i]

    @ti.kernel
    def copy(dst: arg, src: arg):
        if ti.static(diagonal):
            for i in mask:
                if valid[None] and mask[i]:
                    for j in ti.static(range(5)):
                        dst[i + j*n] = src[i + j*n]
        else:
            for i in dst:
                dst[i] = src[i]
        if ti.static(odd):
            tail[None] = ti.cast(1, fp)

    dt = 0.125
    half_dt2 = dt**2 / 2
    operation = getattr(ti.nw.linalg, name)
    args = (out, v)
    kwargs = {}
    if diagonal:
        args = (out, (1, (dt, mass)), (out, v))
        kwargs = dict(mask=mask, valid=valid)
    elif name == "lincomb":
        args = (out, (1, dt, half_dt2), (x, v, a))
    elif name == "clamp_upper":
        args = (out, dt)

    def run(path):
        if path == "reference":
            reference(out, x, v, a, dt, half_dt2)
        elif path == "copy":
            copy(dst, src)
        else:
            operation(*args, **kwargs)

    return run, lambda: out.copy_from(x), {"out": out}


MATVEC_INFO = {}


def scalar_block_case(row, points, fp, dtype, rng):
    """Mass plus diffusion block of a scalar unknown, summed over the points of an element."""
    kind = row.split("-")[1]
    n, nq = ELEMENT_COUNTS[kind]
    if points % nq:
        raise ValueError(f"{row} needs a multiple of {nq} points")
    ne = points // nq
    derivatives, weight = element_data(kind, ne, dtype, rng)[3:]
    grads = ti.Matrix.field(n, 3, fp, shape=nq)
    grads.from_numpy(derivatives)
    shapes = ti.Vector.field(n, fp, shape=nq)
    shapes.from_numpy(rng.uniform(-.2, 1, (nq, n)).astype(dtype))
    coef = ti.field(fp, shape=ne)
    coef.from_numpy(rng.uniform(1, 2, ne).astype(dtype))
    out = ti.field(fp, shape=(ne, n, n))

    # tifem/FE_integrators/FE_integrator_Thermal.py, capacity and conductivity assembly:
    # every node pair of the element at every point.
    @ti.kernel
    def run(path: ti.template()):
        for e in range(ne):
            K = ti.Matrix.zero(fp, n, n)
            if ti.static(path == "copy"):
                K += coef[e]
            else:
                for q in range(nq):
                    N, g = shapes[q], grads[q]
                    w = coef[e] * weight
                    if ti.static(path == "op"):
                        K += ti.nw.elements.scalar_mass_block(N, 2 * w)
                        K += ti.nw.elements.scalar_diffusion_block(g, 3 * w)
                    else:
                        for a, b in ti.static(ti.ndrange(n, n)):
                            K[a, b] += w * (2 * N[a] * N[b] + 3 * (g[a, 0] * g[b, 0] + g[a, 1] * g[b, 1] + g[a, 2] * g[b, 2]))
            for a, b in ti.static(ti.ndrange(n, n)):
                out[e, a, b] = K[a, b]

    # One thread per row. K is symmetric, so row a is stored as column a and the threads of a warp
    # write neighbouring entries.
    @ti.kernel
    def rows():
        for e, a in ti.ndrange(ne, n):
            w = coef[e] * weight
            total = ti.Vector.zero(fp, n)
            for q in range(nq):
                g_a = ti.Vector([grads[q][a, j] for j in ti.static(range(3))])
                total += ti.nw.elements.scalar_mass_row(shapes[q], shapes[q][a], 2 * w)
                total += ti.nw.elements.scalar_diffusion_row(grads[q], g_a, 3 * w)
            for b in ti.static(range(n)):
                out[e, b, a] = total[b]

    return (lambda path: rows() if path == "row" else run(path)), unchanged, {"K": out}


def scalar_geometry_case(row, points, fp, dtype, rng):
    """The blocks of :func:`scalar_block_case` from the coordinates of each element of a distorted mesh."""
    kind = row.split("-")[1]
    n, nq = ELEMENT_COUNTS[kind]
    if points % nq:
        raise ValueError(f"{row} needs a multiple of {nq} points")
    ne = points // nq
    ids, xyz, _, derivatives, weight = element_data(kind, ne, dtype, rng)
    X = ti.Matrix.field(n, 3, fp, shape=ne)
    X.from_numpy(xyz[ids])
    D = ti.Matrix.field(n, 3, fp, shape=nq)
    D.from_numpy(derivatives)
    shapes = ti.Vector.field(n, fp, shape=nq)
    shapes.from_numpy(rng.uniform(-.2, 1, (nq, n)).astype(dtype))
    out = ti.field(fp, shape=(ne, n, n))
    # Of each point: the weighted volume and dV Jinv Jinv^T, all that a row needs of the geometry.
    volume = ti.field(fp, shape=(ne, nq))
    metric = ti.Matrix.field(3, 3, fp, shape=(ne, nq))

    @ti.kernel
    def blocks(path: ti.template()):
        for e in range(ne):
            x = X[e]
            K = ti.Matrix.zero(fp, n, n)
            if ti.static(path == "copy"):
                K += x.sum()
            else:
                for q in range(nq):
                    N = shapes[q]
                    det, g, _ = ti.nw.elements.isoparametric_map(x, D[q])
                    w = det * weight
                    if ti.static(path == "op"):
                        K += ti.nw.elements.scalar_mass_block(N, 2 * w)
                        K += ti.nw.elements.scalar_diffusion_block(g, 3 * w)
                    else:
                        for a, b in ti.static(ti.ndrange(n, n)):
                            K[a, b] += w * (2 * N[a] * N[b] + 3 * (g[a, 0] * g[b, 0] + g[a, 1] * g[b, 1] + g[a, 2] * g[b, 2]))
            for a, b in ti.static(ti.ndrange(n, n)):
                out[e, a, b] = K[a, b]

    @ti.func
    def add_row(total, a, q, w, M):
        d_a = ti.Vector([D[q][a, j] for j in ti.static(range(3))])
        return (total + ti.nw.elements.scalar_mass_row(shapes[q], shapes[q][a], 2 * w)
                + ti.nw.elements.scalar_diffusion_row(D[q], d_a, 3 * M))

    # "row": the geometry of all points in a first loop, then one thread per row.
    @ti.kernel
    def rows():
        for e in range(ne):
            x = X[e]
            for q in range(nq):
                det, inv, _ = ti.nw.elements.element_pullback_map(x, D[q])
                volume[e, q] = det * weight
                metric[e, q] = det * weight * (inv @ inv.transpose())
        for e, a in ti.ndrange(ne, n):
            total = ti.Vector.zero(fp, n)
            for q in range(nq):
                total = add_row(total, a, q, volume[e, q], metric[e, q])
            for b in ti.static(range(n)):
                out[e, b, a] = total[b]

    # "rowmap": every row computes the geometry again.
    @ti.kernel
    def rows_with_map():
        for e, a in ti.ndrange(ne, n):
            x = X[e]
            total = ti.Vector.zero(fp, n)
            for q in range(nq):
                det, inv, _ = ti.nw.elements.element_pullback_map(x, D[q])
                w = det * weight
                total = add_row(total, a, q, w, w * (inv @ inv.transpose()))
            for b in ti.static(range(n)):
                out[e, b, a] = total[b]

    kernels = {"row": rows, "rowmap": rows_with_map}
    return (lambda path: kernels[path]() if path in kernels else blocks(path)), unchanged, {"K": out}


def trust_case(row, n, fp, dtype, rng):
    """One trust-region minimization per point: a convex quadratic plus a quartic, four unknowns."""
    rhs, out = [ti.Vector.field(4, fp, shape=n) for _ in range(2)]
    status, iters = [ti.field(ti.i32, shape=n) for _ in range(2)]
    rhs.from_numpy(rng.uniform(-2, 2, (n, 4)).astype(dtype))
    tol = TRUST_TOLERANCE["f64" if fp == ti.f64 else "f32"]

    @ti.func
    def evaluate(x, b: ti.template()):
        A = ti.Matrix(TRUST_MATRIX, fp)
        s = x.dot(x)
        return A @ x + s * x - b, A + s * ti.Matrix.identity(fp, 4) + 2 * x.outer_product(x), ti.cast(0, fp)

    # E(x + dx) - E(x) without subtracting the two energies.
    @ti.func
    def decrease(x, dx, g, b: ti.template()):
        A = ti.Matrix(TRUST_MATRIX, fp)
        s = x.dot(x)
        t = 2 * x.dot(dx) + dx.dot(dx)
        return (A @ x - b).dot(dx) + .5 * dx.dot(A @ dx) + .25 * t * (2 * s + t)

    @ti.kernel
    def run(path: ti.template()):
        for p in range(n):
            b = rhs[p]
            if ti.static(path == "copy"):
                out[p], status[p], iters[p] = b, 0, 0
            else:
                x, code, count = ti.nw.solvers.local_trust_minimize(
                    ti.Vector.zero(fp, 4), b, evaluate, decrease, tol=ti.cast(tol, fp), max_iter=60)
                out[p], status[p], iters[p] = x, code, count

    return run, unchanged, {"x": out, "status": status, "iterations": iters, "_rhs": rhs}


def status_case(row, n, fp, dtype, rng):
    """Two counts of a status field and the largest magnitudes of two residual fields, in one launch."""
    status = ti.field(ti.i32, shape=n)
    status.from_numpy(rng.integers(0, 4, n).astype(np.int32))
    first, second = [ti.field(fp, shape=n) for _ in range(2)]
    for field in (first, second):
        field.from_numpy(rng.normal(size=n).astype(dtype))
    counts = ti.field(ti.i32, shape=2)
    maxima = ti.field(fp, shape=2)

    # ticonstit CompositeLocalCZM_ti.py:1195-1212, without its running totals.
    @ti.kernel
    def reference():
        failed = 0
        severe = 0
        top0 = ti.cast(0, fp)
        top1 = ti.cast(0, fp)
        for i in status:
            if status[i] != 0:
                failed += 1
            if status[i] >= 2:
                severe += 1
            ti.atomic_max(top0, ti.abs(first[i]))
            ti.atomic_max(top1, ti.abs(second[i]))
        counts[0], counts[1] = failed, severe
        maxima[0], maxima[1] = top0, top1

    @ti.kernel
    def copy():
        codes = 0
        total = ti.cast(0, fp)
        for i in status:
            codes += status[i]
            total += first[i] + second[i]
        counts[0], maxima[0] = codes, total

    def run(path):
        if path == "op":
            ti.nw.linalg.status_stats_into(counts, maxima, status, [first, second], predicates=(("ne", 0), ("ge", 2)))
        elif path == "copy":
            copy()
        else:
            reference()

    def reset():
        counts.fill(0)
        maxima.fill(0)

    return run, reset, {"counts": counts, "maxima": maxima}


def matvec_case(row, points, fp, dtype, rng):
    """Stored element matrices times a nodal vector, against the assembled block-sparse product."""
    kind = row.split("-")[1]
    n, nq = ELEMENT_COUNTS[kind]
    if points % nq:
        raise ValueError(f"{row} needs a multiple of {nq} points")
    ne = points // nq
    elastic = row in ELASTIC_ROWS
    ids, xyz, _, derivatives, weight = element_data(kind, ne, dtype, rng)
    nodes = int(ids.max()) + 1
    size = 3*n
    conn = ti.field(ti.i32, shape=(ne, n))
    conn.from_numpy(ids)
    K = ti.field(fp, shape=(ne, size, size))
    x, y = [ti.Vector.field(3, fp, shape=nodes) for _ in range(2)]
    x.from_numpy(rng.uniform(-1, 1, (nodes, 3)).astype(dtype))

    # One block per distinct node pair, in row order, with the slot of every element pair.
    rows = np.repeat(ids, n, axis=1).astype(np.int64)
    cols = np.tile(ids, (1, n)).astype(np.int64)
    keys, inverse = np.unique((rows*nodes + cols).ravel(), return_inverse=True)
    pointer, index, slot = [ti.field(ti.i32, shape=shape) for shape in (nodes + 1, len(keys), (ne, n, n))]
    pointer.from_numpy(np.searchsorted(keys // nodes, np.arange(nodes + 1)).astype(np.int32))
    index.from_numpy((keys % nodes).astype(np.int32))
    slot.from_numpy(inverse.reshape(ne, n, n).astype(np.int32))
    values = ti.field(fp, shape=(len(keys), 3, 3))

    # Coordinates, and equal copies of the table so that its loads are not merged.
    X = ti.Vector.field(3, fp, shape=nodes)
    X.from_numpy(xyz[:nodes])
    table, table_grad, table_force = tables = [ti.Matrix.field(n, 3, fp, shape=nq) for _ in range(3)]
    for t in tables:
        t.from_numpy(derivatives)

    @ti.kernel
    def stiffness():
        for e in range(ne):
            x_el = ti.nw.elements.element_gather(X, conn, e, ti.static(n))
            for q in range(nq):
                det, g, _ = ti.nw.elements.isoparametric_map(x_el, table[q])
                for a in range(n):
                    for b in range(n):
                        dot = g[a, 0]*g[b, 0] + g[a, 1]*g[b, 1] + g[a, 2]*g[b, 2]
                        for i, j in ti.static(ti.ndrange(3, 3)):
                            entry = 2*g[a, i]*g[b, j] + 3*g[a, j]*g[b, i]
                            if ti.static(i == j):
                                entry += 3*dot
                            K[e, 3*a + i, 3*b + j] += det*weight*entry

    @ti.kernel
    def pattern():
        for e, r, c in K:
            K[e, r, c] = ti.cast((e*7 + r*13 + c*29) % 33 - 16, fp) / 64

    @ti.kernel
    def assemble():
        for e, a, b in ti.ndrange(ne, n, n):
            for i, j in ti.static(ti.ndrange(3, 3)):
                ti.atomic_add(values[slot[e, a, b], i, j], K[e, 3*a + i, 3*b + j])

    if elastic:
        stiffness()
    else:
        pattern()
    assemble()
    assembled = ti.nw.linalg.BSR3Matrix(pointer, index, values, (nodes, nodes))

    @ti.kernel
    def elements(path: ti.template()):
        # Both element paths zero the result inside the clock, as the reference kernel does.
        y.fill(0)
        if ti.static(path == "reference"):
            # tifem/FE_integrators/FE_integrator_Disp_Elastic.py:944-958: one thread per element row.
            ti.loop_config(block_dim=256)
            for e, vi in ti.ndrange(ne, size):
                total = ti.cast(0, fp)
                for vj in range(size):
                    total += K[e, vi, vj] * x[conn[e, vj // 3]][vj % 3]
                ti.atomic_add(y[conn[e, vi // 3]][vi % 3], total)
        elif ti.static(path == "matrixfree"):
            for e in range(ne):
                x_el = ti.nw.elements.element_gather(X, conn, e, ti.static(n))
                u_el = ti.nw.elements.element_gather(x, conn, e, ti.static(n))
                local = ti.Matrix.zero(fp, n, 3)
                for q in range(nq):
                    dn = table[q]
                    det, inv, _ = ti.nw.elements.element_pullback_map(x_el, dn)
                    again = table_grad[q]
                    grad = ti.nw.elements.element_pullback_grad(u_el, again, inv)
                    stress = 3*(grad + grad.transpose()) + 2*grad.trace()*ti.Matrix.identity(fp, 3)
                    last = table_force[q]
                    local = ti.nw.elements.element_pullback_force(local, stress, last, inv, det*weight)
                ti.nw.elements.element_force_scatter(y, local, conn, e)
        else:
            for e in range(ne):
                x_el = ti.nw.elements.element_gather(x, conn, e, ti.static(n))
                y_el = ti.nw.elements.element_matrix_apply(K, e, x_el)
                ti.nw.elements.element_force_scatter(y, y_el, conn, e)

    def evaluate(path):
        if path == "bsr":
            assembled.matvec(x, y)
        else:
            elements(path)

    # Element matrix and gathered vector read, result written, per element.
    traffic = ne*(size*size + 2*size)*np.dtype(dtype).itemsize
    MATVEC_INFO.update(nodes=nodes, assembled_blocks=len(keys))
    return _element_paths(evaluate, {"y": y}, traffic)


MESH_INFO = {}
# Entries of the state the "meshlaw" rows read and write at every point.
MESH_HISTORY = 10


class MappedField:
    """A field read back in the numbering of the row: ``to_numpy()[index]``."""

    def __init__(self, field, index):
        self.field, self.index = field, index

    def to_numpy(self):
        return self.field.to_numpy()[self.index]


class StackedFields:
    """Scalar fields read as the components of one vector field."""

    def __init__(self, fields):
        self.fields = fields

    def to_numpy(self):
        return np.stack([field.to_numpy() for field in self.fields], axis=-1)


def reference_volumes(conn, x, derivatives, weight, dtype):
    """Weighted Jacobian determinant of every point, in f64 and in blocks to bound host memory."""
    out = np.empty((len(conn), len(derivatives)), dtype=dtype)
    table = derivatives.astype(np.float64)
    step = 1 << 18
    for start in range(0, len(conn), step):
        corners = x[conn[start:start + step]].astype(np.float64)
        out[start:start + step] = np.linalg.det(np.einsum("eai,qaj->eqij", corners, table)) * weight
    return out


def mesh_case(row, points, fp, dtype, rng, path):
    """Internal force of a total-Lagrangian element pass under different numberings, layouts and caches.

    Each force path gathers coordinates and displacements, evaluates each point (gradient, stress,
    stored volume, stress written back) and adds the element force to shared nodes. The
    "meshlaw" rows add a fixed number of local iterations and a state of MESH_HISTORY values
    read and written per point, as an inelastic law would.

    The row fixes the numbering the mesh arrives in (meshpatch.row_numbering): "good" is
    the structured generator's, "shuffled" permutes nodes and elements at random, and the
    others have the elements in Z-order with the nodes as generated ("structured"), at
    random, boundary first, by fronts from the boundary, or in a refinement order. Paths:
      reference  plain loop in that numbering, every point field stored on its own
      op         elements in Z-order and nodes numbered by first touch
      rcm, morton  elements in Z-order and nodes by reverse Cuthill-McKee or by the Z-order
                 of their coordinates
      follow     nodes kept, elements sorted by their lowest node
      aos        the row's numbering with all point fields in one cell per (element, point)
      patch      one thread per patch of consecutive elements: forces are summed without
                 atomics in a scratch array, then added once per local node
      meshfor    kinds of MESHFOR_KINDS: the engine's mesh-for with scalar vertex attributes
                 cached per patch (the cache does not take vector attributes)
      meshfor-nocache  the same loop without cached attributes; the index map of the
                 vertices stays cached
      copy       add coordinates, displacements and volume without evaluating the material law
      gather     sum nodal values into the first stress slot without scattering forces
    Results are compared in the numbering of the row.
    """
    family, kind, numbering = row.split("-")
    heavy = family == "meshlaw"
    nv, nq = ELEMENT_COUNTS[kind]
    if points % nq:
        raise ValueError(f"{row} needs a multiple of {nq} quadrature points")
    ne = points // nq
    conn0, x0, u0, derivatives, weight = element_data(kind, ne, dtype, rng)
    nn = len(x0)
    conn0, (x0, u0) = meshpatch.apply_numbering(conn0, [x0, u0], *meshpatch.row_numbering(numbering, conn0, x0, rng))
    vol0 = reference_volumes(conn0, x0, derivatives, weight, dtype)
    hist0 = None
    if heavy:
        hist0 = rng.uniform(-.01, .01, (ne, nq, MESH_HISTORY)).astype(dtype)
        # Symmetric start of the iterated tensor, so every iterate stays symmetric.
        start = hist0[..., :9].reshape(ne, nq, 3, 3)
        hist0[..., :9] = (.5 * (start + start.transpose(0, 1, 3, 2))).reshape(ne, nq, 9)
    table = ti.Matrix.field(nv, 3, fp, shape=nq)
    table.from_numpy(derivatives)
    patch_elements = int(os.environ.get("MPBENCH_PATCH", 16))
    meshfor_elements = int(os.environ.get("MPBENCH_MESHFOR_PATCH", 256))
    MESH_INFO.update(elements=ne, nodes=nn)

    @ti.func
    def law(s, h):
        a = ti.Matrix.zero(fp, 3, 3)
        for i, j in ti.static(ti.ndrange(3, 3)):
            a[i, j] = h[3*i + j]
        for _step in range(8):
            a = .5 * (a + s) - .01 * (a @ a @ a) / (1 + (a * a).sum())
        out = h
        for i, j in ti.static(ti.ndrange(3, 3)):
            out[3*i + j] = a[i, j]
        out[9] = h[9] + (a * a).sum()
        return s - .05 * a, out

    @ti.func
    def point(local, x, u, dn, w, h):
        _jac, g, _status = ti.nw.elements.isoparametric_map(x, dn)
        ident = ti.Matrix.identity(fp, 3)
        f = ident + ti.nw.elements.element_gather_grad(u, g)
        strain = .5 * (f.transpose() @ f - ident)
        s = 2 * strain.trace() * ident + 6 * strain
        h_new = h
        if ti.static(heavy):
            s, h_new = law(s, h)
        local = ti.nw.elements.element_force_accumulate(local, f @ s, g, w)
        return local, ti.Vector([s[i, j] for i, j in ti.static(PAIRS)]), h_new

    @ti.func
    def element_points(e, x, u, vol: ti.template(), sig: ti.template(), hold: ti.template(), hnew: ti.template()):
        local = ti.Matrix.zero(fp, nv, 3)
        for q in range(nq):
            h = ti.Vector.zero(fp, MESH_HISTORY)
            if ti.static(heavy):
                h = hold[e, q]
            local, s6, h_new = point(local, x, u, table[q], vol[e, q], h)
            sig[e, q] = s6
            if ti.static(heavy):
                hnew[e, q] = h_new
        return local

    forces = []

    def dataset(elements, node_new, aos):
        """Fields of the mesh in the numbering (elements, node_new); None keeps the row's."""
        conn, x, u, vol, hist = conn0, x0, u0, vol0, hist0
        node_index, element_index = slice(None), slice(None)
        if elements is not None:
            conn, (x, u) = meshpatch.apply_numbering(conn0, [x0, u0], elements, node_new)
            vol = vol0[elements]
            if heavy:
                hist = hist0[elements]
            node_index, element_index = node_new, meshpatch.inverse(elements)
        d = dict(conn=ti.field(ti.i32, shape=conn.shape), vol=ti.field(fp), sig=ti.Vector.field(6, fp))
        d["X"], d["U"], d["F"] = [ti.Vector.field(3, fp, shape=nn) for _ in range(3)]
        point_fields = [d["vol"], d["sig"]]
        if heavy:
            d["hold"], d["hnew"] = [ti.Vector.field(MESH_HISTORY, fp) for _ in range(2)]
            point_fields += [d["hold"], d["hnew"]]
        builder = ti.FieldsBuilder()
        if aos:
            builder.dense(ti.ij, (ne, nq)).place(*point_fields)
        else:
            for field in point_fields:
                builder.dense(ti.ij, (ne, nq)).place(field)
        d["tree"] = builder.finalize()
        d["conn"].from_numpy(conn)
        d["X"].from_numpy(x)
        d["U"].from_numpy(u)
        d["vol"].from_numpy(vol)
        if heavy:
            d["hold"].from_numpy(hist)
        else:
            # Placeholders for the template arguments; the compiled loop does not touch them.
            d["hold"] = d["hnew"] = d["vol"]
        forces.append(d["F"])
        d["outputs"] = {"forces": MappedField(d["F"], node_index), "stress": MappedField(d["sig"], element_index)}
        return d

    def plain(d):
        conn, X, U, F, vol, sig, hold, hnew = (d[k] for k in ("conn", "X", "U", "F", "vol", "sig", "hold", "hnew"))

        @ti.kernel
        def run(mode: ti.template()):
            for e in range(ne):
                x = ti.nw.elements.element_gather(X, conn, e, ti.static(nv))
                u = ti.nw.elements.element_gather(U, conn, e, ti.static(nv))
                if ti.static(mode == "gather"):
                    sig[e, 0] = ti.Vector.zero(fp, 6) + (x + u).sum()
                else:
                    local = ti.Matrix.zero(fp, nv, 3)
                    if ti.static(mode == "copy"):
                        for q in range(nq):
                            local += x + u + vol[e, q]
                            sig[e, q] = ti.Vector.zero(fp, 6) + vol[e, q]
                            if ti.static(heavy):
                                hnew[e, q] = hold[e, q]
                    else:
                        local = element_points(e, x, u, vol, sig, hold, hnew)
                    ti.nw.elements.element_force_scatter(F, local, conn, e)

        return run

    def patched(d, patches):
        conn, X, U, F, vol, sig, hold, hnew = (d[k] for k in ("conn", "X", "U", "F", "vol", "sig", "hold", "hnew"))
        count = patches["num_patches"]
        offsets = ti.field(ti.i32, shape=count + 1)
        offsets.from_numpy(patches["total_offsets"].astype(np.int32))
        slots = int(patches["total_offsets"][-1])
        local_conn = ti.field(ti.i32, shape=(ne, nv))
        local_conn.from_numpy(patches["local_conn"].astype(np.int32))
        # The nodal fields are numbered by g2r, so a local slot maps to its node through l2r.
        node_of_slot = ti.field(ti.i32, shape=slots)
        node_of_slot.from_numpy(patches["l2r"].astype(np.int32))
        scratch = ti.Vector.field(3, fp, shape=slots)

        @ti.kernel
        def run():
            for p in range(count):
                first = offsets[p]
                for i in range(first, offsets[p + 1]):
                    scratch[i] = ti.Vector.zero(fp, 3)
                for e in range(p * patch_elements, ti.min((p + 1) * patch_elements, ne)):
                    x = ti.nw.elements.element_gather(X, conn, e, ti.static(nv))
                    u = ti.nw.elements.element_gather(U, conn, e, ti.static(nv))
                    local = element_points(e, x, u, vol, sig, hold, hnew)
                    for a in ti.static(range(nv)):
                        slot = first + local_conn[e, a]
                        # One thread owns the patch, so a plain load and store is enough here.
                        scratch[slot] = scratch[slot] + ti.Vector([local[a, 0], local[a, 1], local[a, 2]])
                for i in range(first, offsets[p + 1]):
                    F[node_of_slot[i]] += scratch[i]

        return run

    def mesh_for():
        if kind not in MESHFOR_KINDS:
            raise ValueError(f"no mesh-for path for {kind}")
        data, patches = meshpatch.meshtaichi_metadata(conn0, x0, meshfor_elements)
        by_order = {element["order"]: element for element in data["elements"]}
        local_nodes = int(np.diff(patches["total_offsets"]).max())
        # Per slot of the largest patch: the index mapping and three cached vectors.
        shared_bytes = by_order[0]["max_num_per_patch"] * (4 + 9 * np.dtype(dtype).itemsize)
        if shared_bytes > 48 * 1024:
            raise ValueError(f"{shared_bytes} bytes of block-local storage per patch; lower MPBENCH_MESHFOR_PATCH")
        MESH_INFO.update(meshfor_patches=data["num_patches"], meshfor_local_nodes=local_nodes,
                         meshfor_shared_bytes=shared_bytes)
        builder = ti.lang.mesh._TetMesh()
        # One scalar attribute per component: the cache handles scalar attributes only.
        builder.verts.place({name + str(d): fp for name in "xuf" for d in range(3)}, reorder=True)
        # One matrix per point field with a row per point: the memory layout of reference.
        cell_attributes = {"vol": ti.types.vector(nq, fp), "sig": ti.types.matrix(nq, 6, fp)}
        if heavy:
            history = ti.types.matrix(nq, MESH_HISTORY, fp)
            cell_attributes.update(hold=history, hnew=history)
        builder.cells.place(cell_attributes, reorder=True)
        model = builder.build(ti.Mesh.generate_meta(data))
        # The attribute fields are stored in the reordered numbering.
        g2r, cells = by_order[0]["g2r_mapping"], by_order[3]["l2g_mapping"]
        for name, values in (("x", x0), ("u", u0)):
            moved = np.empty_like(values)
            moved[g2r] = values
            for d in range(3):
                model.verts.get_member_field(name + str(d)).from_numpy(np.ascontiguousarray(moved[:, d]))
        model.cells.get_member_field("vol").from_numpy(vol0[cells])
        if heavy:
            model.cells.get_member_field("hold").from_numpy(hist0[cells])
        force = [model.verts.get_member_field("f" + str(d)) for d in range(3)]
        stress = model.cells.get_member_field("sig")
        forces.extend(force)

        @ti.kernel
        def run(cache: ti.template()):
            if ti.static(cache):
                ti.mesh_local(model.verts.x0, model.verts.x1, model.verts.x2, model.verts.u0, model.verts.u1,
                              model.verts.u2, model.verts.f0, model.verts.f1, model.verts.f2)
            for c in model.cells:
                x = ti.Matrix.zero(fp, nv, 3)
                u = ti.Matrix.zero(fp, nv, 3)
                for a in ti.static(range(nv)):
                    x[a, 0] = c.verts[a].x0
                    x[a, 1] = c.verts[a].x1
                    x[a, 2] = c.verts[a].x2
                    u[a, 0] = c.verts[a].u0
                    u[a, 1] = c.verts[a].u1
                    u[a, 2] = c.verts[a].u2
                local = ti.Matrix.zero(fp, nv, 3)
                for q in range(nq):
                    h = ti.Vector.zero(fp, MESH_HISTORY)
                    if ti.static(heavy):
                        for k in ti.static(range(MESH_HISTORY)):
                            h[k] = c.hold[q, k]
                    local, s6, h_new = point(local, x, u, table[q], c.vol[q], h)
                    for k in ti.static(range(6)):
                        c.sig[q, k] = s6[k]
                    if ti.static(heavy):
                        for k in ti.static(range(MESH_HISTORY)):
                            c.hnew[q, k] = h_new[k]
                for a in ti.static(range(nv)):
                    c.verts[a].f0 += local[a, 0]
                    c.verts[a].f1 += local[a, 1]
                    c.verts[a].f2 += local[a, 2]

        outputs = {"forces": MappedField(StackedFields(force), g2r),
                   "stress": MappedField(stress, by_order[3]["g2r_mapping"])}
        return run, outputs

    # Only what this worker runs: its own path, and reference and op for the comparison.
    runners = {}
    row_data = dataset(None, None, False)
    row_run = plain(row_data)
    for mode in ("reference", "copy", "gather"):
        runners[mode] = (lambda mode=mode: row_run("force" if mode == "reference" else mode), row_data["outputs"])
    kernels = []

    def renumbered(name, aos=False):
        elements, node_new, patches = meshpatch.path_numbering(name, conn0, x0, patch_elements)
        d = dataset(elements, node_new, aos)
        if patches is None:
            kernels.append(plain(d))
            runners[name] = (lambda launch=kernels[-1]: launch("force"), d["outputs"])
        else:
            runners[name] = (patched(d, patches), d["outputs"])
            local = np.diff(patches["total_offsets"])
            MESH_INFO.update(patches=patches["num_patches"], patch_elements=patch_elements,
                             local_nodes_per_element=float(local.sum() / ne))

    renumbered("op")
    if path == "aos":
        d = dataset(None, None, True)
        kernels.append(plain(d))
        runners[path] = (lambda: kernels[-1]("force"), d["outputs"])
    elif path in ("rcm", "morton", "follow", "patch"):
        renumbered(path)
    elif path.startswith("meshfor"):
        mesh_run, mesh_outputs = mesh_for()
        runners[path] = (lambda: mesh_run(path == "meshfor"), mesh_outputs)

    outputs = {}

    def run(name):
        launch, fields = runners[name]
        launch()
        outputs.clear()
        outputs.update(fields)

    def reset():
        for field in forces:
            field.fill(0)

    return run, reset, outputs


def paths(row):
    if row in MESH_ROWS:
        common = ("reference", "op", "rcm", "morton", "follow", "aos", "patch", "copy", "gather")
        return common + (("meshfor", "meshfor-nocache") if row.split("-")[1] in MESHFOR_KINDS else ())
    if row in ELASTIC_ROWS:
        return ("reference", "op", "matrixfree", "bsr", "copy")
    if row in MATVEC_ROWS:
        return ("reference", "op", "bsr", "copy")
    if row.startswith("cfl-"):
        return ("reference", "op", "native", "corner", "copy")
    if row in SBLOCK_ROWS:
        return ("reference", "op", "row", "copy")
    if row.startswith(("frame-", "localjump-", "tangent-")):
        return ("reference", "op", "soa", "copy")
    if row in SGEOM_ROWS:
        return ("reference", "op", "row", "rowmap", "copy")
    if row.startswith(("fbar-", "K-hw_increment_velocity-")):
        return ("reference", "op", "native", "copy")
    if row.startswith("E3-"):
        return ("reference", "op", "copy", *E3_SPLIT_PATHS)
    if row in FUSED_ROWS:
        return ("reference", "op", FUSED_ROWS[row], "copy")
    if row == "K-hw_pk1_jvp":
        return ("reference", "op", *TANGENT_PATHS, "copy")
    if row == "P-pk2_to_pk1_tangent":
        return ("reference", "op", *MATERIAL_PATHS, "copy")
    if row in TIMING_ROWS:
        return ("op", "copy")
    if row in LOCAL_STATE_ROWS:
        return ("reference", "op", "pivoted", *local_state_variants(row), "copy")
    if row == "S3-curvature":
        return ("reference", "op", "jacobi", "copy")
    if row in STIFFASM_ROWS:
        return ("reference", "column", "pair_field", "column_local", "copy")
    if row in STIFFCOL_ROWS:
        return ("reference", "column", "pair", "pair_stream", "op_ref", "ref_op", "column_unroll", "column_late")
    if row.startswith("stiffness-"):
        return ("reference", "two_stage", "op", "copy")
    if row in ASSEMBLY_ROWS:
        return assembly_paths(row.split("-")[1])
    if row in PK1_DIAGNOSTICS:
        return ("reference", "op")
    if row in PK1_ROWS:
        return ("reference", "op", "naive", "copy")
    if row in NEWTON_ROWS:
        return ("diagnostic",)
    return ("reference", "op", "copy", "gather-op", "gather-copy") if row.startswith("G-") else ("reference", "op", "copy")


def compare_quantity(reference, op):
    peak = max(np.abs(reference).max(), np.abs(op).max())
    # At the largest finite value the next representable number is infinity.
    if peak == np.finfo(reference.dtype).max:
        spacing = peak - np.nextafter(peak, reference.dtype.type(0))
    else:
        spacing = np.spacing(peak)
    error = float(np.abs(reference.astype(np.float64) - op).max())
    return dict(largest_output=float(peak), max_abs_diff=error, max_diff_ulp=error / float(spacing))


def compare_integers(reference, op):
    """Elementwise comparison of an integer output (status, permutation)."""
    reference, op = reference.astype(np.int64), op.astype(np.int64)
    return dict(largest_output=int(max(np.abs(reference).max(), np.abs(op).max())),
                max_abs_diff=int(np.abs(reference - op).max()),
                different_values=int(np.count_nonzero(reference != op)))


def compare_outputs(reference, op):
    """One record per output field, every element of every field compared."""
    return {name: (compare_quantity if np.issubdtype(value.dtype, np.floating) else compare_integers)(value, op[name])
            for name, value in reference.items()}


def field_checksum(value):
    """Float64 sum of a floating field; CRC-32 of the bytes of an integer one,
    which a sum would not tell from a reordering (a permutation, two statuses)."""
    if np.issubdtype(value.dtype, np.floating):
        return float(value.sum(dtype=np.float64))
    return zlib.crc32(value.tobytes())


def histogram(values):
    keys, counts = np.unique(values, return_counts=True)
    return {int(key): int(count) for key, count in zip(keys, counts)}


def newton_diagnostic(args, row, fp, dtype):
    run, counts, fields = newton_case(row, args.points, fp, dtype, np.random.default_rng(2606))
    tol = NEWTON_TOLERANCE[dtype]
    record = dict(row=row, arch=args.arch, points=args.points, dtype=args.dtype, tolerance=tol,
                  taichi_commit=ti._lib.core.get_commit_hash(), capabilities_version=ti.nw.CAPABILITIES_VERSION)
    timings = {}
    totals = {}
    roots = {}
    stats = {}
    if row == "N-iters":
        cases = ("polished", "unpolished", "reference", "N-nobounds")
    elif row == "N-refstop":
        cases = ("unpolished", "reference", row)
    elif row == "N-bare":
        cases = ("polished", "full-copy", row, "reference", "unpolished")
    else:
        cases = ("polished", "full-copy", row)
    for case in cases:
        if row != "N-iters":
            samples = []
            ti.sync()
            for _ in range(1 + args.repeats):
                start = time.perf_counter()
                run(case, False)
                ti.sync()
                samples.append(time.perf_counter() - start)
            median = statistics.median(samples[1:])
            timings[case] = dict(first_launch_s=samples[0], warm_median_ns_per_point=median*1e9/args.points,
                                 points_per_second=args.points/median)
            # Validate the specialization that actually ran under the clock.
            roots[case] = fields["roots"].to_numpy()
            timed_status = fields["status"].to_numpy()
            if np.any(timed_status):
                raise AssertionError(f"{row} {case}: unsuccessful timed solve")
        run(case, True)
        steps = counts.to_numpy()
        status = fields["status"].to_numpy()
        counted_roots = fields["roots"].to_numpy()
        if np.any(status) or not np.isfinite(counted_roots).all():
            raise AssertionError(f"{row} {case}: unsuccessful solve, statuses {histogram(status)}")
        if row != "N-iters":
            np.testing.assert_allclose(counted_roots, roots[case], atol=tol, rtol=0)
        else:
            roots[case] = counted_roots
        # local_newton.iters excludes the final polishing direction.
        passes = steps + int(case not in ("unpolished", "reference", "N-refstop"))
        totals[case] = passes
        stats[case] = dict(iterations=histogram(steps), direction_solves=histogram(passes), status=histogram(status))
        if row != "N-iters":
            total = int(passes.sum())
            timings[case]["warm_ns_per_iteration"] = median*1e9/total if total else None

    if "full-copy" in totals:
        np.testing.assert_array_equal(totals["polished"], totals["full-copy"])
    baseline = cases[0]
    differences = {}
    for case in cases[1:]:
        np.testing.assert_allclose(roots[case], roots[baseline], atol=tol, rtol=0)
        differences[case] = float(np.max(np.abs(roots[case] - roots[baseline])))
    if row == "N-iters":
        np.testing.assert_array_equal(totals["polished"], totals["N-nobounds"])
        record["different_iteration_counts_vs_reference"] = {
            case: int(np.count_nonzero(totals[case] - int(case == "polished") != totals["reference"]))
            for case in ("polished", "unpolished")}
        record["different_direction_counts_vs_reference"] = {
            case: int(np.count_nonzero(totals[case] != totals["reference"])) for case in ("polished", "unpolished")}
        record["unpolished_reference_max_abs_diff"] = float(np.max(np.abs(roots["unpolished"] - roots["reference"])))
    else:
        control = "reference" if row == "N-refstop" else "full-copy"
        base_ns = timings[control]["warm_median_ns_per_point"]
        variant_ns = timings[row]["warm_median_ns_per_point"]
        record.update(repeats=args.repeats, timings=timings, control=control,
                      variant_over_control=variant_ns/base_ns, saved_ns_per_point=base_ns-variant_ns,
                      different_direction_counts_vs_control=int(np.count_nonzero(totals[row] != totals[control])))
        if row == "N-bare":
            record["bare_over_reference"] = variant_ns/timings["reference"]["warm_median_ns_per_point"]
    record.update(baseline=baseline, max_abs_diff=differences, counts=stats)
    return record


def benchmark(args, row):
    fp = getattr(ti, args.dtype)
    dtype = np.float32 if args.dtype == "f32" else np.float64
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=fp,
            offline_cache=False, fast_math=False, print_full_traceback=True)
    spare = None
    if args.placement:
        spare = ti.field(ti.i32, shape=args.placement*PLACEMENT_STEP // 4)
        spare.fill(0)
    if row in NEWTON_ROWS:
        return newton_diagnostic(args, row, fp, dtype)
    maker = {"stiffasm": assembly_case, "stiffcol": stiffness_case, "pk1asm": assembly_case, "pk1col": stiffness_case, "pk1": stiffness_case, "pk1stream": stiffness_case,
             "pk1unroll": stiffness_case, "stiffness": stiffness_case, "K": kinematics_case, "F": fused_case, "P": material_tangent_case, "A": action_case, "fbar": volume_action_case, "cfl": volume_action_case, "cornerlen": volume_action_case, "matvec": matvec_case, "elastic": matvec_case, "mesh": mesh_case, "meshlaw": mesh_case, "frame": face_action_case,
             "localjump": face_action_case, "tangent": face_action_case, "mass": face_action_case, "T": tensor_case, "E1": element_case, "E2": element_case, "E3": element_case, "S1": newton_case,
             "sblock": scalar_block_case, "sgeom": scalar_geometry_case, "trust": trust_case, "status": status_case, "S2": condense_case, "S4": local_state_case, "S3": bounded_case, "G": grid_case, "L": lu_case, "U": update_case}[row.split("-")[0]]
    extra = (args.path,) if row in ASSEMBLY_ROWS or row in MESH_ROWS else ()
    run, reset, outputs = maker(row, args.points, fp, dtype, np.random.default_rng(2606), *extra)

    calls = []

    def measure():
        reset()
        ti.sync()
        start = time.perf_counter()
        run(args.path)
        calls.append(time.perf_counter() - start)
        ti.sync()
        return time.perf_counter() - start

    # Inputs a maker hands over for validation only; they are not outputs.
    inputs = {name: outputs.pop(name) for name in [name for name in outputs if name.startswith("_")]}
    cold = measure()
    stationarity = None
    if row in TIMING_ROWS and args.path == "op":
        # Checked after the first launch and before any timed sample, so a wrong result is not timed.
        first = {name: field.to_numpy() for name, field in outputs.items()}
        stationarity = validate_trust(first, inputs["_rhs"].to_numpy(), TRUST_TOLERANCE[args.dtype])
    calls.clear()
    samples = [measure() for _ in range(args.repeats)]
    # Outside the samples: does a launch take memory that the synchronization gives back?
    reset()
    ti.sync()
    run(args.path)
    launched = pool_reserved_mib() if args.arch == "cuda" else None
    ti.sync()
    synced = pool_reserved_mib() if args.arch == "cuda" else None

    def read_outputs(path):
        values = {name: field.to_numpy() for name, field in outputs.items()}
        if row.startswith("T-inverse3"):
            values = inverse3_mask(row, path, values, inverse3_failing(args.points))
        return values

    values = read_outputs(args.path)
    checksum = [field_checksum(v) for v in values.values()]

    def observe(path):
        if args.path == path:
            return values
        reset()
        run(path)
        ti.sync()
        return read_outputs(path)

    timing_only = (row.startswith("cfl-") and args.path == "corner") or row in TIMING_ROWS
    if not timing_only:
        ref = observe("two_stage" if row.startswith("stiffness-") else "reference")
    if timing_only:
        comparison = None
    elif row in ASSEMBLY_ROWS:
        candidate = observe("column") if args.path == "reference" else values
        comparison = compare_assembly(ref["values"], candidate["values"])
    else:
        if row in STIFFCOL_ROWS:
            op = observe("column") if args.path == "reference" else values
        elif row.startswith("stiffness-") and args.path == "reference":
            op = values
        else:
            op = values if args.path in ("naive", "bsr", "jacobi", "axial", "lemma", "pivoted", *LOCAL_STATE_VARIANTS, *TANGENT_PATHS, *MATERIAL_PATHS, *E3_SPLIT_PATHS, *VARIANT_PATHS, *MESH_VARIANTS) else observe("gather-op" if args.path.startswith("gather-") else "op")
        if any(not np.isfinite(v).all() for v in (*ref.values(), *op.values())):
            raise ValueError(f"non-finite {row} reference or op output")
        comparison = compare_outputs(ref, op)
    gate_comparison(row, comparison)
    if row in LOCAL_STATE_ROWS and args.path != "copy":
        validate_local_state(ref, values, args.dtype)
    median = statistics.median(samples)
    result = dict(row=row, path=args.path, points=args.points, arch=args.arch, dtype=args.dtype,
                  repeats=args.repeats, first_launch_s=cold, warm_median_ns_per_point=median*1e9/args.points,
                  **timing_record(samples, calls, launched, synced), placement=args.placement, checksum=checksum,
                  points_per_second=args.points/median, comparison=comparison,
                  taichi_commit=ti._lib.core.get_commit_hash(), capabilities_version=ti.nw.CAPABILITIES_VERSION)
    if row in MATVEC_ROWS:
        result.update(MATVEC_INFO)
    if row in MESH_ROWS:
        result.update(MESH_INFO, points_per_element=ELEMENT_COUNTS[row.split("-")[1]][1],
                      warm_median_ns_per_element=median*1e9/MESH_INFO["elements"])
    if row in STIFFCOL_ROWS or row in PK1_ROWS or row in PK1_DIAGNOSTICS or row in ASSEMBLY_ROWS or row in MATVEC_ROWS:
        n, nq = ELEMENT_COUNTS[row.split("-")[1]]
        ne = args.points // nq
        if row in ASSEMBLY_ROWS:
            result.update(assembly_traffic(args.path, n, nq, np.dtype(dtype).itemsize, 37 if row in STIFFASM_ROWS else 82))
            result["unique_node_pairs"] = ref["values"].size // 9
        result.update(elements=ne, nodes_per_element=n, points_per_element=nq,
                      warm_median_ns_per_element=median*1e9/ne)
    if row in TIMING_ROWS:
        result.update(failures=int(np.count_nonzero(values["status"])), mean_iterations=float(values["iterations"].mean()),
                      largest_gradient_entry=stationarity)
    if row.startswith("T-inverse3"):
        result.update(singular_points=int(inverse3_failing(args.points).sum()))
    if row in LOCAL_STATE_ROWS:
        result.update(tolerance=J2_TOLERANCE[dtype], iterations=histogram(values["iterations"]),
                      status=histogram(values["status"]))
    if row.startswith("S1"):
        result.update(tolerance=NEWTON_TOLERANCE[dtype], reference_failures=int(np.count_nonzero(ref["status"])),
                      op_failures=int(np.count_nonzero(op["status"])))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", required=True, choices=("cpu", "cuda"))
    p.add_argument("--rows", nargs="+", choices=(*ROWS, *ASSEMBLY_ROWS, *PK1_DIAGNOSTICS, *NEWTON_ROWS, *MESH_ROWS, "newton"), default=ROWS)
    p.add_argument("--points", type=int, required=True)
    p.add_argument("--dtype", required=True, choices=("f32", "f64"))
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker-timeout", type=float, default=None,
                   help="seconds allowed to one row and path, which run in a process of their own; "
                        "a worker that exceeds it is stopped and counted as failed")
    p.add_argument("--placements", type=int, default=1,
                   help="processes per row and path, each with its fields at other places in device memory; "
                        "the paths of a row take turns")
    p.add_argument("--paths", nargs="+", default=None, help="run only these paths of each row that has them")
    p.add_argument("--path", help=argparse.SUPPRESS)
    p.add_argument("--placement", type=int, default=0, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.placements < 1 or args.placement < 0:
        p.error("placements must be positive")
    if args.points < 1 or args.repeats < 20:
        p.error("points must be positive and repeats must be at least 20")
    args.rows = list(dict.fromkeys(row for group in args.rows
                                   for row in (NEWTON_ROWS if group == "newton" else (group,))))
    if args.path:
        if len(args.rows) != 1 or args.path not in paths(args.rows[0]):
            p.error("a worker requires one row and a valid path")
        row = args.rows[0]
        try:
            line = json.dumps(benchmark(args, row), allow_nan=False)
            with args.out.open("a") as out:
                print(line, file=out)
        except Exception:
            print(f"failed {row} {args.path} {args.arch} {args.points} {args.dtype}", file=sys.stderr)
            traceback.print_exc()
            return 1
        return 0
    failed = False
    env = os.environ.copy()
    env.pop("TI_ARCH", None)
    ranked_rows = set(NEWTON_ROWS[1:6]).intersection(args.rows)
    start_offset = args.out.stat().st_size if args.out.exists() else 0
    for row in args.rows:
        for placement, path in itertools.product(
                range(args.placements), [path for path in paths(row) if args.paths is None or path in args.paths]):
            cmd = [sys.executable, __file__, "--arch", args.arch, "--rows", row, "--points",
                   str(args.points), "--dtype", args.dtype, "--repeats", str(args.repeats),
                   "--out", str(args.out), "--path", path, "--placement", str(placement)]
            try:
                bad = subprocess.run(cmd, env=env, timeout=args.worker_timeout).returncode
            except subprocess.TimeoutExpired:
                bad = f"time limit of {args.worker_timeout} s"
            if bad:
                print(f"failed {row} {path} {args.arch} {args.points} {args.dtype} ({bad})", file=sys.stderr, flush=True)
                failed = True
    results = []
    if args.out.exists():
        with args.out.open("rb") as records:
            records.seek(start_offset)
            results = [json.loads(line) for line in records]
    for line in report_unstable(results):
        print(line, flush=True)
    if ranked_rows and not failed:
        ranking = sorted((r for r in results if r["row"] in ranked_rows),
                         key=lambda r: r["saved_ns_per_point"], reverse=True)
        for result in ranking:
            print(f'{result["row"]}: {result["saved_ns_per_point"]:+.3f} warm ns/point saved')
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
