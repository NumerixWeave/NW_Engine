# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Operands of the rows of ``taichi/nw/_native_table.py`` and the comparison of the two forms of a row.

Imports no Taichi, so the comparison itself is tested without a build
(``test_nw_native_gen.py``): it must accept what another rounding of the same
formula gives and reject a formula with one wrong operation.

:func:`compare` has three modes.

``"bits"``: the same bits in both forms.

``"fused"``: without fast math in f32 on CUDA. For a target from sm_100 on the
compiler joins pairs of f32 operations into packed ones (``mul.rn.f32x2``
followed by ``add.rn.f32x2``), and it chooses the pairs by what surrounds the
arithmetic, so an inlined body, a body kept as a call and the inline form are
packed differently. The packed pairs do not always give the last bits of the
separate operations; a product fused into its sum explains the size of the
differences. Every entry is held to ``FUSED_BOUND`` units of rounding of the
sum of the magnitudes of its terms, the statuses to equality.

``"fast"``: with fast math, the bound of the row in the same unit.
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

PUBLIC = pathlib.Path(__file__).resolve().parents[2]
GENERATOR = PUBLIC / "misc/nw_tools/native-gen/nwgen.py"
FIXTURES = pathlib.Path(__file__).with_name("data") / "nw_tensor_oracle" / "mechanics"

REGULAR = 48
# A fixture answer is met within this many units of rounding of the largest operand or
# expected entry.
FIXTURE_BOUND = 128
# Fusing products into sums, chosen at random in every row and evaluated on the host, moved no
# entry by more than 6 of these units (the PK1 pull-back; 2.6 in every other row).
FUSED_BOUND = 16


def shape(signature):
    """``f3x3`` -> ``(3, 3)``, ``f`` and ``i`` -> ``()``."""
    return tuple(int(n) for n in signature[1:].split("x")) if signature[1:] else ()


def integer(entry):
    """The operands of ``entry`` that are i32 statuses."""
    return {name for name, signature, _ in entry["inputs"] if signature == "i"}


def regular(entry, count):
    rng = np.random.default_rng(6400)
    data = {}
    for name, signature, kind in entry["inputs"]:
        extent = shape(signature)
        if kind == "near_identity":
            data[name] = np.eye(*extent) + 0.2 * rng.uniform(-1, 1, (count,) + extent)
        elif kind == "near_tetrahedron":
            data[name] = np.eye(*extent, k=-1) + 0.1 * rng.uniform(-1, 1, (count,) + extent)
        elif kind == "tolerance":
            data[name] = 1e-3 * rng.uniform(0, 1, (count,) + extent)
        elif kind == "status":
            data[name] = np.zeros((count,) + extent, np.int32)
        elif kind == "positive":
            data[name] = 0.5 + np.abs(rng.standard_normal((count,) + extent))
        elif kind == "fraction":
            data[name] = rng.uniform(0.02, 0.1, (count,) + extent)
        elif kind == "symmetric":
            full = rng.standard_normal((count,) + extent)
            data[name] = 0.5 * (full + full.swapaxes(1, 2))
        else:
            data[name] = rng.standard_normal((count,) + extent)
    return data


def fixtures(entry, fp):
    """``(operands, expected results)`` of the oracle cases whose operands this dtype can
    hold: none infinite, no nonzero lost."""
    file, keys, answers, *only = entry["fixture"]
    shapes = {name: shape(signature) for name, signature, _ in entry["inputs"]}
    shapes.update({name: shape(signature) for name, signature in entry["outputs"]})
    points = []
    for case in json.loads((FIXTURES / f"{file}.json").read_text())["cases"]:
        if any(case[key] != value for key, value in (only[0] if only else {}).items()):
            continue
        source = case.get("inputs", case)
        point = {name: np.asarray(source[key], dtype=np.float64).reshape(shapes[name]) for name, key in keys.items()}
        point = {name: value.astype(np.int32) if name in integer(entry) else value for name, value in point.items()}
        with np.errstate(over="ignore", under="ignore"):
            narrow = {name: value.astype(fp) for name, value in point.items()}
        vanished = any(((narrow[name] == 0) & (point[name] != 0)).any() for name in point)
        if not vanished and all(np.isfinite(value).all() for value in narrow.values()):
            expected = case.get("expected", case)
            wanted = {
                result: np.asarray(expected if key is None else expected[key], dtype=np.float64).reshape(shapes[result])
                for result, key in answers.items()
            }
            points.append((point, wanted))
    return points


def inputs(entry, fp, exact):
    """``(operands as arrays of fp, expected results of the fixtures)``: REGULAR regular points,
    then the fixtures, then the failures, then the points of the row; those it has for the
    comparison without fast math only when ``exact``."""
    base_points = regular(entry, REGULAR)
    # Arrays, also for a scalar operand: the failures below are written into copies of them.
    points = [{name: np.array(value[i]) for name, value in base_points.items()} for i in range(REGULAR)]
    cases = fixtures(entry, fp)
    points += [point for point, _ in cases]
    base = points[0]
    for name in base:
        # A status operand has one failure: a status that is not zero.
        for change in ("failed",) if name in integer(entry) else ("nan", "inf", "-inf", "zero", "negated"):
            point = {key: value.copy() for key, value in base.items()}
            flat = point[name].reshape(-1)
            if change == "failed":
                flat[:] = 1
            elif change == "nan":
                flat[0] = np.nan
            elif change == "inf":
                flat[-1] = np.inf
            elif change == "-inf":
                flat[-1] = -np.inf
            elif change == "zero":
                flat[:] = 0
            else:
                flat *= -1
            points.append(point)
    for given in tuple(entry.get("points", ())) + (tuple(entry.get("precise_points", ())) if exact else ()):
        point = {key: value.copy() for key, value in base.items()}
        for name, values in given.items():
            point[name] = np.array(values, np.float64).reshape(point[name].shape)
        points.append(point)
    with np.errstate(over="ignore", under="ignore"):
        data = {
            name: np.array([point[name] for point in points]).astype(np.int32 if name in integer(entry) else fp)
            for name in base
        }
    return data, [expected for _, expected in cases]


def term_magnitudes(jobs):
    """For every ``(entry, data)`` of ``jobs`` ``{"variant/result/magnitude": array}``: for every
    entry of every result the sum of the magnitudes of its terms, evaluated by the generator
    from the recorded formula. One process evaluates them all."""
    with tempfile.TemporaryDirectory() as scratch:
        files, arguments = [], []
        for k, (entry, data) in enumerate(jobs):
            source, target = os.path.join(scratch, f"in{k}.npz"), os.path.join(scratch, f"out{k}.npz")
            np.savez(source, **data)
            files.append(target)
            arguments += [entry["name"], source, target]
        result = subprocess.run(
            [sys.executable, str(GENERATOR), "--evaluate", *arguments],
            capture_output=True, text=True, timeout=1800, check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        out = []
        for target in files:
            with np.load(target) as arrays:
                out.append({key: arrays[key] for key in arrays.files})
        return out


def _check_folds(entry, data, apart):
    """The points ``apart`` at which the forms report different statuses have a non-finite entry in
    an operand named by the row, and a row that names operands has such points."""
    folds = entry.get("folds", ())
    assert apart.any() == bool(folds), (entry["name"], np.flatnonzero(apart))
    reached = np.zeros(len(apart), bool)
    for operand in folds:
        reached |= ~np.isfinite(data[operand]).reshape(len(apart), -1).all(axis=1)
    assert reached[apart].all(), (entry["name"], np.flatnonzero(apart & ~reached))


def _same_kind(a, b):
    """Per entry: both finite, both NaN or the same infinity."""
    return (np.isfinite(a) & np.isfinite(b)) | (np.isnan(a) & np.isnan(b)) | (a == b)


def needs_magnitudes(entry, mode):
    return mode != "bits" and entry.get("fast_reference", "terms") == "terms"


def compare(entry, data, answers, inline, native, mode, magnitudes=None, v=0):
    """Compare the results of the two forms for one combination ``v`` of the compile-time keywords.

    ``inline`` and ``native`` are arrays in the order of the results of
    ``entry``, ``data`` and ``answers`` come from :func:`inputs`, and
    ``magnitudes`` is an element of :func:`term_magnitudes` where
    :func:`needs_magnitudes`. Raises AssertionError.
    """
    assert mode in ("bits", "fused", "fast")
    name = entry["name"]
    fp = next(value.dtype.type for key, value in data.items() if key not in integer(entry))
    bits = np.uint32 if fp == np.float32 else np.uint64
    eps, tiny, top = (float(getattr(np.finfo(fp), key)) for key in ("eps", "tiny", "max"))
    n = len(next(iter(data.values())))
    reference = entry.get("fast_reference", "terms")
    floats = [value.reshape(n, -1) for key, value in data.items() if key not in integer(entry)]
    finite_operands = np.all([np.isfinite(value).all(axis=1) for value in floats], axis=0)
    subnormal_operand = np.any([((value != 0) & (np.abs(value) < tiny)).any(axis=1) for value in floats], axis=0)
    with np.errstate(invalid="ignore"):
        # Per point, the largest magnitude of an entry of an operand of the element type.
        largest_operand = np.max([np.abs(value.astype(np.float64)).max(axis=1) for value in floats], axis=0)
    failed = np.zeros(n, bool)
    dropped = np.zeros(n, bool)
    statuses = 0
    for (result, signature), a, b in zip(entry["outputs"], inline, native):
        if signature == "i":
            # Statuses: the same in both forms. Where the arithmetic may round differently this is
            # a property of these operands, none of which has a tested value within rounding of
            # its test.
            apart = np.zeros(n, bool)
            if mode == "fast" and reference == "terms":
                written, folded = (magnitudes[f"{v}/{result}/{key}"] for key in ("value", "folded"))
                apart = written != folded
                _check_folds(entry, data, apart)
                np.testing.assert_array_equal(a[apart], folded[apart])
                np.testing.assert_array_equal(b[apart], written[apart])
            np.testing.assert_array_equal(b[~apart], a[~apart], err_msg=f"{name} {result} {v}")
            dropped |= apart
            failed |= ~apart & (a != 0)
            statuses += 1
    if statuses:
        assert failed.any() and not (failed | dropped)[:REGULAR].any(), (name, v)
    for (result, signature), a, b in zip(entry["outputs"], inline, native):
        if signature == "i":
            continue
        a_bits, b_bits = a.view(bits), b.view(bits)
        if result in entry["filled"]:
            np.testing.assert_array_equal(b_bits[failed], a_bits[failed], err_msg=f"{name} {result} {v}")
            if dropped.any():
                # The body failed there: it returns the fill, whatever the inline form does.
                fill = magnitudes[f"{v}/{result}/value"].view(bits)
                np.testing.assert_array_equal(b_bits[dropped], fill[dropped], err_msg=f"{name} {result} {v}")
        if mode != "bits" and result in entry.get("fast_free", ()):
            continue
        if mode == "bits":
            # The same arithmetic in the same order: the same bits wherever the value is a
            # number, infinities and signed zeros included, also in the results of a
            # failure. Only the payload of a computed NaN is left to the processor; it is
            # a NaN in both forms or in neither.
            if result in entry["filled"]:
                np.testing.assert_array_equal(b_bits, a_bits, err_msg=f"{name} {result} {v}")
            same = (a_bits == b_bits) | (np.isnan(a) & np.isnan(b))
            if result in entry.get("zero_sign", ()):
                # The sign of a zero of these results is not fixed (the larger of zeros of
                # opposite sign); both forms return a zero.
                same |= (a == 0) & (b == 0)
            assert same.all(), (name, result, v, np.argwhere(~same)[:4])
            continue
        units = entry["fast_bound"]
        if reference == "terms":
            size = magnitudes[f"{v}/{result}/magnitude"]
            if mode == "fused":
                units = FUSED_BOUND
        else:
            # The bound of the operation itself: relative to its operands. A failure
            # has zero results in both forms, which a size of zero demands.
            # A result of unit size (a rotation) does not scale with them.
            scale = np.ones(n) if result in entry.get("fast_unit", ()) else largest_operand
            size = np.where(failed, 0.0, scale).reshape((n,) + (1,) * (a.ndim - 1)) * np.ones(a.shape)
        assert size.shape == a.shape
        # Claimed wherever every term is a finite number of the type; the results of a
        # failure with finite operands are among them, with terms that are all zero.
        claimed = np.isfinite(size) & (size < top / 4)
        claimed[dropped] = False
        assert claimed[:REGULAR].all()
        if mode == "fused":
            # f32 arithmetic on CUDA flushes subnormal numbers, the evaluation on the host does
            # not: nothing is claimed at a point with a subnormal operand.
            claimed[subnormal_operand] = False
            # Another rounding does not turn a NaN or an infinity that came from an operand
            # into anything else.
            kind = _same_kind(a, b)
            kind[finite_operands] = True
            assert kind.all(), (name, result, v, "kind", np.argwhere(~kind)[:4])
        assert np.isfinite(a[claimed]).all() and np.isfinite(b[claimed]).all(), (name, result, v, "not finite")
        with np.errstate(invalid="ignore", over="ignore"):
            error = np.abs(b.astype(np.float64) - a.astype(np.float64))
            bound = units * eps * size + tiny
        worst = np.argwhere(claimed & ~(error <= bound))
        assert not len(worst), (name, result, v, worst[:4], error[tuple(worst[0])], bound[tuple(worst[0])])
    if mode != "bits" and entry.get("fast_free"):
        for form, results in (("inline", inline), ("native", native)):
            check_invariants(entry, data, results, form)
    # The fixtures: where the status is zero, the expected values, which are not computed
    # from the formula the two forms share.
    answered = 0
    for k, expected in enumerate(answers):
        index = REGULAR + k
        # A status the fixture names is that of both forms, also where it is a failure.
        for (result, signature), a, b in zip(entry["outputs"], inline, native):
            if signature == "i" and result in expected:
                assert a[index] == b[index] == expected[result], (name, result, v, k)
        if failed[index]:
            continue
        answered += 1
        largest = max(float(np.abs(data[key][index]).max()) for key in data)
        for form in (inline, native):
            for (result, _), values in zip(entry["outputs"], form):
                if result in expected:
                    scale = max(largest, float(np.abs(expected[result]).max()))
                    difference = np.abs(values[index].astype(np.float64) - expected[result])
                    assert np.all(difference <= FIXTURE_BOUND * eps * scale), (name, result, v, k)
    assert answered, (name, v)


def invariant_errors(entry, data, results, fp):
    """``[(what, error, bound, valid)]`` of one form of a row with ``fast_invariant``: per
    point the largest error of what defines the result, the error it may have, and whether the
    point is claimed (finite operands and results, a zero status). All in f64."""
    kind, bounds = entry["fast_invariant"]
    eps = float(np.finfo(fp).eps)
    limit = bounds["f32" if fp == np.float32 else "f64"] * eps
    out = {name: values.astype(np.float64) for (name, _), values in zip(entry["outputs"], results)}
    n = len(results[0])
    identity = np.eye(3)
    worst = lambda difference: np.abs(difference).reshape(n, -1).max(axis=1)
    # The largest step down of a vector: zero where its entries ascend. The operations sort, so
    # no rounding is allowed for.
    descent = lambda values: np.maximum(values[:, :-1] - values[:, 1:], 0.0).max(axis=1)
    with np.errstate(all="ignore"):
        operand = data["F" if kind == "singular" else "A"].astype(np.float64)
        size = worst(operand)
        valid = np.isfinite(size) & (size < float(np.finfo(fp).max) / 4)
        if "status" in out:
            valid &= out["status"] == 0
        tiny = float(np.finfo(fp).tiny)
        if kind == "eigen":
            V, L = out["evecs"], out["evals"]
            valid &= np.isfinite(worst(V)) & np.isfinite(worst(L))
            return [
                ("A V - V L", worst(operand @ V - V * L[:, None, :]), limit * size + tiny, valid),
                ("V^T V - I", worst(V.swapaxes(1, 2) @ V - identity), limit * np.ones(n), valid),
                ("the descent of the ascending L", descent(L), np.zeros(n), valid),
            ]
        if kind == "singular":
            U, s, V = out["U"], out["s"], out["V"]
            valid &= np.isfinite(worst(U)) & np.isfinite(worst(s)) & np.isfinite(worst(V))
            return [
                ("U S V^T - F", worst((U * s[:, None, :]) @ V.swapaxes(1, 2) - operand), limit * size + tiny, valid),
                ("U^T U - I", worst(U.swapaxes(1, 2) @ U - identity), limit * np.ones(n), valid),
                ("V^T V - I", worst(V.swapaxes(1, 2) @ V - identity), limit * np.ones(n), valid),
                ("the ascent of the descending s", descent(-s), np.zeros(n), valid),
            ]
        # The exponential of the symmetric operand of this type, computed in f64.
        finite = np.where(valid[:, None, None], operand, 0.0)
        roots, vectors = np.linalg.eigh(finite)
        expected = (vectors * np.exp(roots)[:, None, :]) @ vectors.swapaxes(1, 2)
        largest = worst(expected)
        valid &= np.isfinite(largest) & (largest < float(np.finfo(fp).max) / 4) & np.isfinite(worst(out["out"]))
        return [("out - exp(A)", worst(out["out"] - expected), limit * np.maximum(1.0, size) * largest + tiny, valid)]


def check_invariants(entry, data, results, form):
    """The results that two roundings of one formula need not share (eigenvectors, singular
    vectors, the exponential of a matrix), held to what defines them: at every point with
    finite operands and a zero status, within the bound of the row."""
    fp = next(value.dtype.type for key, value in data.items() if key not in integer(entry))
    checks = invariant_errors(entry, data, results, fp)
    assert checks[0][3][:REGULAR].all(), (entry["name"], form)
    for what, error, bound, valid in checks:
        outside = np.argwhere(valid & ~(error <= bound)).ravel()
        assert not len(outside), (entry["name"], what, form, outside[:4], error[outside[0]], bound[outside[0]])
