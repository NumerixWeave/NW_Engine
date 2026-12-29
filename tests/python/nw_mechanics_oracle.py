"""Read the mechanics fixtures and compare against decimal references."""

from decimal import Decimal
import json
from pathlib import Path

import numpy as np
import taichi as ti


def cases(name):
    path = Path(__file__).with_name("data") / "nw_tensor_oracle" / "mechanics" / (name+".json")
    return json.loads(path.read_text())["cases"]


def field(dtype, value, vector=False):
    data = np.asarray(value, dtype=float)
    if vector:
        data = data.ravel()
    if data.ndim == 2:
        f = ti.Matrix.field(*data.shape, dtype, shape=())
    elif data.ndim == 1:
        f = ti.Vector.field(data.size, dtype, shape=())
    else:
        f = ti.field(dtype, shape=())
    refill(f, data, dtype)
    return f


def refill(f, value, dtype):
    fp = np.float32 if dtype == ti.f32 else np.float64
    f.from_numpy(np.asarray(value, dtype=fp))


def check(dtype, actual, expected, operands, condition=1):
    fp = np.float32 if dtype == ti.f32 else np.float64
    largest = max(np.max(np.abs(np.asarray(a, dtype=fp))) for a in operands if a is not None)
    bound = 100 * Decimal.from_float(float(np.spacing(largest))) * Decimal(str(condition))
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    for value, target in zip(actual.flat, expected.flat):
        assert np.isfinite(value)
        error = abs(Decimal.from_float(float(value)) - Decimal(str(target)))
        assert error <= bound, (value, target, error, bound)
