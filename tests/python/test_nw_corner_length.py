"""The closed-form hexahedron volume of corner_dilatational_length against the Gauss sum it stands for."""

import itertools

import numpy as np
import pytest

import taichi as ti
from taichi.nw import elements as el
from tests import test_utils

_SIGNS = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)])
_FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
_COUNT = 40


def _derivatives():
    tables = []
    for point in itertools.product((-1, 1), repeat=3):
        f = 1 + _SIGNS * np.array(point) / np.sqrt(3)
        tables.append(np.stack([_SIGNS[:, d] * np.delete(f, d, axis=1).prod(axis=1) / 8 for d in range(3)], axis=1))
    return np.array(tables)


def _solids(fp):
    """Elements with a volume: distorted, inverted, collapsed to wedge, pyramid and tetrahedron, small and large."""
    rng = np.random.default_rng(8)
    X = (_SIGNS + 1) / 2 + rng.uniform(-0.2, 0.2, (_COUNT, 8, 3))
    wedge, pyramid, tet = X.copy(), X.copy(), X.copy()
    wedge[:, 3], wedge[:, 7] = wedge[:, 2], wedge[:, 6]
    pyramid[:, 5:] = pyramid[:, 4:5]
    tet[:, 3], tet[:, 4:] = tet[:, 2], tet[:, 4:5]
    # The squared areas grow as the fourth power and stay normal numbers: CUDA and the CPUs flush f32 subnormals.
    scales = (1e-8, 1e9) if fp == np.float32 else (1e-70, 1e70)
    return {"distorted": X, "inverted": X[:, [4, 5, 6, 7, 0, 1, 2, 3]], "wedge": wedge, "pyramid": pyramid,
            "tetrahedron": tet, **{f"scale {s:g}": X * s for s in scales}}


def _collapsed(fp):
    """Elements whose volume or largest area is exactly zero, below the range of the dtype, or not a number."""
    rng = np.random.default_rng(9)
    X = (_SIGNS + 1) / 2 + rng.uniform(-0.2, 0.2, (_COUNT, 8, 3))
    out = {"zero": 0 * X, "point": np.repeat(X[:, :1], 8, axis=1), "line": X * [0, 1, 0],
           "tiny": X * (1e-15 if fp == np.float32 else 1e-110)}
    for axis in range(3):
        for level in (0.0, 0.3):
            flat = X.copy()
            flat[:, :, axis] = level
            out[f"flat {axis} {level}"] = flat
    for value in (np.nan, np.inf):
        spoiled = X.copy()
        spoiled[np.arange(_COUNT), rng.integers(8, size=_COUNT), rng.integers(3, size=_COUNT)] = value
        out[str(value)] = spoiled
    return out


def _run(dtype, families, quadratic):
    """Length and status of the operation, and those of the Gauss sum with the same areas."""
    fp = np.float32 if dtype == ti.f32 else np.float64
    data = np.concatenate(list(families.values())).astype(fp)
    X = ti.Matrix.field(8, 3, dtype, shape=len(data))
    X.from_numpy(data)
    D = ti.Matrix.field(8, 3, dtype, shape=8)
    D.from_numpy(_derivatives().astype(fp))
    h, code = ti.field(dtype, shape=(2, len(data))), ti.field(ti.i32, shape=(2, len(data)))

    @ti.kernel
    def run():
        for i in X:
            x = X[i]
            h[0, i], code[0, i] = el.corner_dilatational_length(x, D, quadratic)
            volume, largest = ti.cast(0, dtype), ti.cast(0, dtype)
            for q in range(8):
                J = ti.Matrix.zero(dtype, 3, 3)
                for a in ti.static(range(1, 8)):
                    J += (x[a, :] - x[0, :]).outer_product(D[q][a, :])
                volume += J.determinant()
            for f in ti.static(_FACES):
                largest = ti.max(largest, (x[f[2], :] - x[f[0], :]).cross(x[f[3], :] - x[f[1], :]).norm())
            length, status = ti.cast(0, dtype), el.STATUS_SINGULAR
            if largest > 0 and ti.abs(volume) > 0:
                length, status = ti.abs(volume) / largest, el.STATUS_OK
                if ti.static(not quadratic):
                    length *= 2
            h[1, i], code[1, i] = length, status

    run()
    shape = (2, len(families), _COUNT)
    return h.to_numpy().reshape(shape), code.to_numpy().reshape(shape)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("quadratic", [False, True])
def test_volume_is_the_gauss_sum(dtype, quadratic):
    fp = np.float32 if dtype == ti.f32 else np.float64
    families = _solids(fp)
    (h, expected), code = _run(dtype, families, quadratic)
    assert (code == el.STATUS_OK).all()
    for name, a, b in zip(families, h, expected):
        np.testing.assert_allclose(a, b, rtol=32 * np.finfo(fp).eps, atol=0, err_msg=name)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_collapsed_elements_are_singular(dtype):
    families = _collapsed(np.float32 if dtype == ti.f32 else np.float64)
    h, code = _run(dtype, families, False)
    for k, name in enumerate(families):
        assert (code[:, k] == el.STATUS_SINGULAR).all() and (h[:, k] == 0).all(), name
