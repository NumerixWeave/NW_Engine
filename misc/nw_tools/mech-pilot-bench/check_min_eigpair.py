# Copyright 2026 Shmuel Osovski. Licensed under the Apache License, Version 2.0.
"""Accuracy and operation counts of three algorithms for the smallest eigenpair, without the engine.

Runs the source of the trust solver's Jacobi sweeps and ``min_curvature_dir``
(tridiagonal form) from this source tree on numbers that count their
operations, and the shifted power iteration that is the reference of the row
S3-curvature. mpmath gives the eigenvalues to 40 digits. Each line is one
family of random 6x6 matrices: the largest error of the value and the largest
residual, both in epsilons of the largest entry, the iterations (mean/largest),
the number of failures and the operations per matrix. A failure is a status
other than OK, a vector that is not a unit vector or a nonzero inactive tail.
f32 runs a second time with subnormal numbers flushed to zero, as on CUDA.
The family "fixed" holds small matrices with weak couplings, some with
inactive rows.

    python check_min_eigpair.py [MATRICES_PER_FAMILY]
"""
import collections
import operator
import sys
import types
from pathlib import Path

import mpmath as mp
import numpy as np

SOURCE = Path(__file__).resolve().parents[3] / "python/taichi/nw"
FAMILIES = ("bench", "random", "gap1e-2", "gap1e-4", "gap1e-8", "double", "cluster", "multi5", "scaled", "posdef", "weak", "tiny")
N = 6


def family(name, count, rng):
    if name == "bench":
        data = rng.uniform(-0.05, 0.05, (count, N, N))
        return data + data.transpose(0, 2, 1) + np.diag([-4, 1, 2, 2, 3, 3])
    if name in ("weak", "tiny"):
        # Equal or close diagonal entries. Couplings of about one epsilon of
        # either type, or with squares at the lower end of its range.
        exponents = [(-10, -5), (-19, -14)] if name == "weak" else [(-23, -17), (-163, -152)]
        lower, upper = np.array(exponents)[rng.integers(0, 2, count)].T
        size = 10.0 ** (lower + (upper - lower) * rng.uniform(size=count))
        data = np.tril(rng.uniform(-1, 1, (count, N, N)), -1) * size[:, None, None]
        data[:, range(N), range(N)] = rng.choice([-1, 1, 1, 1.0005, 3], (count, N))
        return data + np.tril(data, -1).transpose(0, 2, 1)
    values = np.sort(rng.uniform(-1, 1, (count, N)), axis=1)
    if name.startswith("gap"):
        values[:, 1] = values[:, 0] + float(name[3:])
    elif name == "double":
        values[:, 1] = values[:, 0]
    elif name == "cluster":
        values[:, 1:4] = values[:, :1] + 1e-6 * rng.uniform(0, 1, (count, 3))
    elif name == "multi5":
        values[:] = [1, 1, 1, 1, 1, 3]
    elif name == "posdef":
        values = 10.0 ** rng.uniform(-10, 0, (count, N))
    basis = np.linalg.qr(rng.normal(size=(count, N, N)))[0]
    data = (basis * values[:, None]) @ basis.transpose(0, 2, 1)
    if name == "scaled":
        row_scale = 10.0 ** rng.uniform(-6, 0, (count, N))
        data = data * row_scale[:, :, None] * row_scale[:, None]
    return (data + data.transpose(0, 2, 1)) / 2


def fixed():
    """Lower triangles and active sizes that need care with weak couplings."""
    cases = []
    for b in (1e-8, 2e-11, 1e-16, 5e-17):
        cases += [([[1], [b, 1]], 2), ([[1], [b, 1], [0, 0, 3]], 3), ([[1], [b, 1], [0, 0, 1.0005]], 3),
                  ([[1], [b, 1], [0, 0, 0]], 2)]
    for e in (1e-20, 1e-22, 1e-154, 1e-156, 1e-160):
        cases.append(([[1], [e, 2], [e, 0, 3]], 3))
    cases.append(([[1], [1.05e-19, -1], [1.1e-19, 1, 1]], 3))
    for rows, size in cases:
        A = np.zeros((len(rows), len(rows)))
        for i, row in enumerate(rows):
            A[i, :i + 1] = A[:i + 1, i] = row
        yield A, size


def flushed(value):
    """value in f32, a subnormal number as zero."""
    value = np.float32(value)
    return value if abs(value) >= np.finfo(np.float32).tiny else np.float32(0)


counts = collections.Counter()


class Number:
    """A float of the precision ``dtype`` that counts operations."""

    dtype = np.float64

    def __init__(self, value):
        self.value = Number.dtype(raw(value))

    def __neg__(self):
        return Number(-self.value)

    def __abs__(self):
        return Number(abs(self.value))


def raw(x):
    return x.value if isinstance(x, Number) else x


def counted(kind, function):
    def apply(a, b):
        counts[kind] += 1
        return Number(function(Number.dtype(raw(a)), Number.dtype(raw(b))))

    return apply


def compared(function):
    return lambda a, b: bool(function(raw(a), raw(b)))


for method, kind in (("add", "add"), ("sub", "add"), ("mul", "mul"), ("truediv", "div")):
    apply = counted(kind, getattr(operator, method))
    setattr(Number, f"__{method}__", apply)
    setattr(Number, f"__r{method}__", lambda a, b, apply=apply: apply(b, a))
for method in ("lt", "le", "gt", "ge", "eq", "ne"):
    setattr(Number, f"__{method}__", compared(getattr(operator, method)))


def sqrt(x):
    counts["sqrt"] += 1
    return Number(np.sqrt(raw(x)))


class Array:
    """The part of ti.Matrix and ti.Vector that the two sources use."""

    def __init__(self, data):
        self.data = np.empty(np.shape(data), object)
        for index in np.ndindex(self.data.shape):
            self.data[index] = Number(data[index])

    def __getitem__(self, index):
        return self.data[index]

    def __setitem__(self, index, value):
        self.data[index] = Number(value)

    def __mul__(self, factor):
        return Array(np.array([x * factor for x in self.data], object))

    def __matmul__(self, vector):
        return Array(np.array([sum_of(row, vector.data) for row in self.data], object))

    def dot(self, other):
        return sum_of(self.data, other.data)

    def norm(self):
        return sqrt(self.dot(self))


def sum_of(a, b):
    total = a[0] * b[0]
    for x, y in zip(a[1:], b[1:]):
        total = total + x * y
    return total


iterations = [0]
NAMES = dict(
    ops=types.SimpleNamespace(
        cast=lambda value, dtype: Number(value), sqrt=sqrt, select=lambda c, a, b: a if c else b,
        max=lambda a, b: a if a > b else b, min=lambda a, b: a if a < b else b),
    s=types.SimpleNamespace(
        STATUS_OK=0, STATUS_OUTSIDE_BOUNDS=1, STATUS_NONFINITE=2, STATUS_ITERATION_LIMIT=3,
        _finite=lambda value, dtype: bool(np.isfinite(raw(value)))),
    Matrix=types.SimpleNamespace(zero=lambda dtype, n, m: Array(np.zeros((n, m))), identity=lambda dtype, n: Array(np.eye(n))),
    Vector=types.SimpleNamespace(zero=lambda dtype, n: Array(np.zeros(n))),
    static=lambda x: x, template=lambda: None, iterations=iterations,
    _epsilon=lambda dtype: 2.0**-23 if dtype == np.float32 else 2.0**-52,
)


def load(file, name):
    """The function ``name`` of ``file`` as Python code. Assigning a matrix copies it in Taichi."""
    text = (SOURCE / file).read_text()
    text = text[text.index(f"def {name}("):]
    text = text[:text.index("\n\n\ndef ")]
    assert text.count("original = A\n") == 1
    text = text.replace("original = A\n", "original = Array(A.data)\n")
    for counter in ("sweeps", "steps"):
        text = text.replace(f"{counter} += 1", f"{counter} += 1; iterations[0] = {counter}")
    names = dict(NAMES, Array=Array)
    exec(text, names)
    return names[name]


def power(H, size, tol, limit, n, dtype):
    """32 steps of v <- (shift - H) v from a fixed vector, as in the benchmark."""
    v = Array(np.arange(1.0, n + 1))
    shift = Number(0)
    for row in H.data:
        total = Number(0)
        for x in row:
            total = total + abs(x)
        shift = shift if shift > total else total
    v = v * (Number(1) / v.norm())
    for _ in range(32):
        product = H @ v
        w = Array(np.array([shift * v[i] - product[i] for i in range(n)], object))
        length = w.norm()
        if length > 0:
            v = Array(np.array([x / length for x in w.data], object))
    iterations[0] = 32
    return v, v.dot(H @ v), 0


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    mp.mp.dps = 40
    np.seterr(all="ignore")
    algorithms = (("power", power, 32), ("jacobi", load("_curvature.py", "_jacobi"), 12),
                  ("op", load("_curvature.py", "_smallest"), 64))
    rng = np.random.default_rng(1)
    for dtype, number in ((np.float64, np.float64), (np.float32, np.float32), (np.float32, flushed)):
        Number.dtype = number
        eps = float(np.finfo(dtype).eps)
        for name in (*FAMILIES, "fixed"):
            cases = list(fixed()) if name == "fixed" else [(A, N) for A in family(name, count, rng)]
            cases = [(A.astype(dtype), size) for A, size in cases]
            smallest = [mp.eigsy(mp.matrix(A[:size, :size].astype(float).tolist()), eigvals_only=True)[0]
                        for A, size in cases]
            print(dtype.__name__ + (" flushed" if number is flushed else ""), name)
            for label, algorithm, limit in algorithms:
                counts.clear()
                errors, residuals, steps, failures = [], [], [], 0
                for (A, size), exact in zip(cases, smallest):
                    iterations[0] = 0
                    v, value, status = algorithm(Array(A), size, Number(eps), limit, len(A), dtype)
                    unit = float(abs(A[:size, :size]).max()) * eps
                    direction = np.array([float(x.value) for x in v.data])
                    failures += bool(status != 0 or abs(np.linalg.norm(direction) - 1) > 16 * eps
                                     or direction[size:].any())
                    direction = direction[:size]
                    errors.append(abs(float(mp.mpf(float(raw(value))) - exact)) / unit)
                    residuals.append(np.linalg.norm(A[:size, :size].astype(float) @ direction
                                                    - float(exact) * direction) / unit)
                    steps.append(iterations[0])
                per_matrix = " ".join(f"{kind} {counts[kind] / len(cases):.0f}" for kind in ("add", "mul", "div", "sqrt"))
                print(f"  {label:8s} value {max(errors):8.2g}  residual {max(residuals):8.2g}  "
                      f"steps {np.mean(steps):.1f}/{max(steps)}  failures {failures}  {per_matrix}", flush=True)


if __name__ == "__main__":
    main()
