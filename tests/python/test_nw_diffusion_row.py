# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Conservative variable-coefficient diffusion rows of ti.nw.grid.

The NumPy reference assembles the whole operator link by link (each link adds
``w g`` to its two off-diagonal entries and subtracts it from its two
diagonal entries), with the 2-D isotropic coefficients formed per plaquette,
and then multiplies by ``u``; the operation evaluates one cell from its
patch.
"""

import itertools

import numpy as np
import pytest

import taichi as ti
from taichi.nw import grid as gd
from tests import test_utils

DTYPES = [ti.f32, ti.f64]
CASES = [(1, "compact"), (2, "compact"), (3, "compact"), (1, "isotropic"), (2, "isotropic"), (3, "isotropic")]


def _np(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


def _eps(dtype):
    return float(np.finfo(_np(dtype)).eps)


def _offsets(dim):
    # Patch order: entry p is the p-th offset, axis 0 slowest.
    return list(itertools.product((-1, 0, 1), repeat=dim))


def _unit(dim, axis, sign=1):
    o = [0] * dim
    o[axis] = sign
    return tuple(o)


def _operator(D, h, scheme, periodic):
    """Dense matrix of the diffusion operator on the grid of ``D`` (float64), assembled per link.

    ``h`` holds one spacing per axis. ``periodic=False`` keeps only the links
    whose cells (and plaquettes, for the 2-D isotropic scheme) lie in the array.
    """
    D = D.astype(np.float64)
    shape = D.shape
    dim = D.ndim
    A = np.zeros((D.size, D.size))
    iso = scheme == "isotropic" and dim > 1

    def shifted(I, o):
        idx = tuple(i + d for i, d in zip(I, o))
        if periodic:
            return tuple(i % s for i, s in zip(idx, shape))
        return idx if all(0 <= i < s for i, s in zip(idx, shape)) else None

    def link(a, b, wg):
        if a is None or b is None:
            return
        i = np.ravel_multi_index(a, shape)
        j = np.ravel_multi_index(b, shape)
        A[i, j] += wg
        A[j, i] += wg
        A[i, i] -= wg
        A[j, j] -= wg

    def plaquette(I, lower):
        # Mean of D over the 2x2 cells whose lowest corner is I + lower.
        cells = [shifted(I, (lower[0] + a, lower[1] + b)) for a in (0, 1) for b in (0, 1)]
        if any(c is None for c in cells):
            return None
        return sum(D[c] for c in cells) / 4

    for I in itertools.product(*map(range, shape)):
        for a in range(dim):
            J = shifted(I, _unit(dim, a))
            if J is None:
                continue
            if not iso:
                link(I, J, (D[I] + D[J]) / 2 / h[a] ** 2)
            elif dim == 3:
                link(I, J, (D[I] + D[J]) / 2 / (3 * h[0] ** 2))
            else:
                t = _unit(2, 1 - a)
                m1 = plaquette(I, (0, 0))
                m2 = plaquette(I, (-t[0], -t[1]))
                if m1 is not None and m2 is not None:
                    link(I, J, (D[I] + D[J] + m1 + m2) / 4 * 2 / (3 * h[0] ** 2))
        if iso and dim == 2:
            m = plaquette(I, (0, 0))
            if m is not None:
                link(I, shifted(I, (1, 1)), m / (6 * h[0] ** 2))
                link(shifted(I, (1, 0)), shifted(I, (0, 1)), m / (6 * h[0] ** 2))
        if iso and dim == 3:
            for o in [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]:
                J = shifted(I, o)
                if J is not None:
                    link(I, J, (D[I] + D[J]) / 2 / (6 * h[0] ** 2))
    return A


def _bounds(A, u):
    """Per row: sum over off-diagonal entries of |A_IJ| (|u_J| + |u_I|), the scale of its rounding."""
    off = np.abs(A - np.diag(np.diag(A)))
    au = np.abs(u)
    return off @ au + off.sum(axis=1) * au


def _patch_reference(D, u, h, scheme):
    """``(value, bound)`` of the centre row of the operator assembled on the open 3**d block of a patch."""
    dim = {3: 1, 9: 2, 27: 3}[D.size]
    A = _operator(D.reshape((3,) * dim), h, scheme, periodic=False)
    c = (D.size - 1) // 2
    row = A[c]
    used = np.nonzero(row)[0]
    ub = u.astype(np.float64)
    value = row[used] @ ub[used]
    others = [j for j in used if j != c]
    bound = sum(abs(row[j]) * (abs(ub[j]) + abs(ub[c])) for j in others)
    return value, bound


def _rows(dtype, D, u, h, scheme):
    """``diffusion_row`` on each patch row of ``D`` and ``u``, in a parallel loop.

    ``h`` is ``("python", value)`` (a number or a tuple, compiled in),
    ``("scalar", array)`` (one run-time spacing per row) or ``("vector",
    array)`` (a run-time spacing vector per row).
    """
    n, P = D.shape
    dim = {3: 1, 9: 2, 27: 3}[P]
    Df = ti.Vector.field(P, dtype, shape=n)
    uf = ti.Vector.field(P, dtype, shape=n)
    out = ti.field(dtype, shape=n)
    st = ti.field(ti.i32, shape=n)
    Df.from_numpy(np.ascontiguousarray(D.astype(_np(dtype))))
    uf.from_numpy(np.ascontiguousarray(u.astype(_np(dtype))))
    kind, hv = h
    if kind == "python":

        @ti.kernel
        def run_python():
            for i in out:
                r, s = gd.diffusion_row(Df[i], uf[i], hv, scheme=scheme)
                out[i] = r
                st[i] = s

        run_python()
    else:
        if kind == "scalar":
            hf = ti.field(dtype, shape=n)
        else:
            hf = ti.Vector.field(dim, dtype, shape=n)
        hf.from_numpy(np.ascontiguousarray(np.asarray(hv).astype(_np(dtype))))

        @ti.kernel
        def run_field():
            for i in out:
                r, s = gd.diffusion_row(Df[i], uf[i], hf[i], scheme=scheme)
                out[i] = r
                st[i] = s

        run_field()
    result = out.to_numpy()
    assert result.dtype == _np(dtype)
    return result.astype(np.float64), st.to_numpy()


def _random_patches(rng, n, dim, dtype, d_low=0.5, d_high=2.0):
    P = 3**dim
    D = rng.uniform(d_low, d_high, (n, P)).astype(_np(dtype))
    u = rng.normal(size=(n, P)).astype(_np(dtype))
    return D, u


def _spacings(rng, n, dim, scheme):
    if scheme == "isotropic" and dim > 1:
        return np.repeat(rng.uniform(0.5, 2.0, (n, 1)), dim, axis=1)
    return rng.uniform(0.5, 2.0, (n, dim))


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim,scheme", CASES)
@pytest.mark.parametrize("spacing", ["python", "scalar", "vector"])
def test_rows_match_the_assembled_operator(dtype, dim, scheme, spacing):
    per_axis = not (scheme == "isotropic" and dim > 1)
    if spacing == "vector" and not per_axis:
        pytest.skip("the isotropic scheme takes one scalar spacing")
    rng = np.random.default_rng(461 + 10 * dim + len(scheme))
    n = 24
    D, u = _random_patches(rng, n, dim, dtype)
    h = _spacings(rng, n, dim, scheme).astype(_np(dtype))
    if spacing == "python":
        # One compiled spacing for every row, either a tuple of axis spacings or a scalar.
        h[:] = h[0]
        value = tuple(float(x) for x in h[0]) if per_axis and dim > 1 else float(h[0, 0])
        got, status = _rows(dtype, D, u, ("python", value), scheme)
    elif spacing == "scalar":
        h[:, 1:] = h[:, :1]
        got, status = _rows(dtype, D, u, ("scalar", h[:, 0]), scheme)
    else:
        got, status = _rows(dtype, D, u, ("vector", h), scheme)
    assert np.all(status == gd.STATUS_OK)
    for i in range(n):
        ref, bound = _patch_reference(D[i], u[i], tuple(float(x) for x in h[i]), scheme)
        assert abs(got[i] - ref) <= 32 * _eps(dtype) * bound, (i, got[i], ref, bound)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim,scheme", CASES)
def test_exact_for_affine_coefficient_and_quadratic_field(dtype, dim, scheme):
    # D = d0 + b.x and u = c0 + g.x + x^T H x / 2 at the cell coordinates
    # x_a = o_a h_a: div(D grad u) at the centre is d0 tr(H) + b.g.
    rng = np.random.default_rng(509 + dim)
    n = 16
    offsets = np.array(_offsets(dim), dtype=np.float64)
    D = np.empty((n, 3**dim))
    u = np.empty((n, 3**dim))
    expected = np.empty(n)
    h = _spacings(rng, n, dim, scheme)
    for i in range(n):
        x = offsets * h[i]
        d0 = rng.uniform(1.0, 2.0)
        b = rng.uniform(-0.3, 0.3, dim)
        c0 = rng.normal()
        g = rng.normal(size=dim)
        H = rng.normal(size=(dim, dim))
        H = H + H.T
        D[i] = d0 + x @ b
        u[i] = c0 + x @ g + 0.5 * np.einsum("pa,ab,pb->p", x, H, x)
        expected[i] = d0 * np.trace(H) + b @ g
    # The cast patches are what the operation sees; the expectation keeps
    # the exact polynomial, so the tolerance covers the rounding of the inputs.
    D = D.astype(_np(dtype))
    u = u.astype(_np(dtype))
    h = h.astype(_np(dtype))
    iso = scheme == "isotropic" and dim > 1
    got, status = _rows(dtype, D, u, ("scalar", h[:, 0]) if iso else ("vector", h), scheme)
    assert np.all(status == gd.STATUS_OK)
    for i in range(n):
        _, bound = _patch_reference(D[i], u[i], tuple(float(v) for v in h[i]), scheme)
        assert abs(got[i] - expected[i]) <= 64 * _eps(dtype) * bound, (i, got[i], expected[i], bound)


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim,scheme", CASES)
def test_constant_coefficient_reduces_to_the_laplacian(dtype, dim, scheme):
    # D = c: c times the constant-coefficient Laplacian with the weights of
    # each scheme (compact 1/h_a^2; 2-D nine-point 2/3 axial and 1/6
    # diagonal; 3-D nineteen-point 1/3 axial and 1/6 face-diagonal, over h^2).
    rng = np.random.default_rng(557 + dim)
    n = 16
    offsets = _offsets(dim)
    centre = (3**dim - 1) // 2
    c = rng.uniform(0.5, 2.0, n)
    D = np.repeat(c[:, None], 3**dim, axis=1).astype(_np(dtype))
    u = rng.normal(size=(n, 3**dim)).astype(_np(dtype))
    iso = scheme == "isotropic" and dim > 1
    h = _spacings(rng, n, dim, scheme).astype(_np(dtype))
    got, status = _rows(dtype, D, u, ("scalar", h[:, 0]) if iso else ("vector", h), scheme)
    assert np.all(status == gd.STATUS_OK)
    for i in range(n):
        total = 0.0
        bound = 0.0
        hi = h[i].astype(np.float64)
        for p, o in enumerate(offsets):
            nonzero = sum(1 for v in o if v != 0)
            if nonzero == 0:
                continue
            if not iso:
                w = 0.0
                if nonzero == 1:
                    axis = next(a for a in range(dim) if o[a] != 0)
                    w = 1.0 / hi[axis] ** 2
            elif dim == 2:
                w = (2.0 / 3.0 if nonzero == 1 else 1.0 / 6.0) / hi[0] ** 2
            else:
                w = {1: 1.0 / 3.0, 2: 1.0 / 6.0, 3: 0.0}[nonzero] / hi[0] ** 2
            du = float(u[i, p]) - float(u[i, centre])
            total += w * du
            bound += w * (abs(float(u[i, p])) + abs(float(u[i, centre])))
        expected = float(D[i, 0]) * total
        assert abs(got[i] - expected) <= 32 * _eps(dtype) * float(D[i, 0]) * bound, (i, got[i], expected)


def _grid_rows(dtype, D, us, h, scheme, boundary):
    """``diffusion_row`` at every cell of a grid, the patch gathered from fields as a consumer kernel does.

    ``boundary`` is ``"periodic"`` (wrapped indices) or ``"clamped"``
    (exterior indices clamped to the nearest cell). One kernel launch per
    field in ``us``; returns the rows and the statuses of each.
    """
    shape = D.shape
    dim = len(shape)
    offs = _offsets(dim)
    P = len(offs)
    periodic = boundary == "periodic"
    Df = ti.field(dtype, shape=shape)
    uf = ti.field(dtype, shape=shape)
    out = ti.field(dtype, shape=shape)
    st = ti.field(ti.i32, shape=shape)
    Df.from_numpy(np.ascontiguousarray(D.astype(_np(dtype))))

    @ti.func
    def gather(f: ti.template(), I):
        v = ti.Vector.zero(dtype, P)
        for p in ti.static(range(P)):
            J = I
            for a in ti.static(range(dim)):
                j = I[a] + offs[p][a]
                if ti.static(periodic):
                    j = (j + shape[a]) % shape[a]
                else:
                    j = ti.min(ti.max(j, 0), shape[a] - 1)
                J[a] = j
            v[p] = f[J]
        return v

    @ti.kernel
    def rows():
        for I in ti.grouped(uf):
            r, s = gd.diffusion_row(gather(Df, I), gather(uf, I), h, scheme=scheme)
            out[I] = r
            st[I] = s

    results = []
    for u in us:
        uf.from_numpy(np.ascontiguousarray(u.astype(_np(dtype))))
        rows()
        results.append((out.to_numpy().astype(np.float64), st.to_numpy()))
    return results


_GRIDS = {1: (7,), 2: (5, 6), 3: (4, 5, 3)}


def _grid_spacing(dim, scheme):
    if scheme == "isotropic" and dim > 1:
        return 0.75
    return (0.75, 1.25, 0.5)[:dim] if dim > 1 else 0.75


def _spacing_tuple(h, dim):
    return tuple(h) if isinstance(h, tuple) else (h,) * dim


def _row_scale(D, u, h, dim, scheme):
    # max|D| * (|u_J| + |u_I|) * sum of the link weights: a bound of each row's terms.
    hs = _spacing_tuple(h, dim)
    if scheme == "isotropic" and dim == 2:
        wsum = 10.0 / (3.0 * hs[0] ** 2)
    elif scheme == "isotropic" and dim == 3:
        wsum = 4.0 / hs[0] ** 2
    else:
        wsum = sum(2.0 / x**2 for x in hs)
    return float(np.max(np.abs(D))) * 2.0 * float(np.max(np.abs(u))) * wsum


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim,scheme", CASES)
def test_periodic_grid_matches_operator_and_conserves(dtype, dim, scheme):
    rng = np.random.default_rng(601 + dim + 7 * len(scheme))
    shape = _GRIDS[dim]
    D = rng.uniform(0.2, 3.0, shape).astype(_np(dtype))
    u = rng.normal(size=shape).astype(_np(dtype))
    h = _grid_spacing(dim, scheme)
    ((got, status),) = _grid_rows(dtype, D, [u], h, scheme, "periodic")
    assert np.all(status == gd.STATUS_OK)
    A = _operator(D, _spacing_tuple(h, dim), scheme, periodic=True)
    # The assembled reference is itself symmetric with zero row and column sums.
    np.testing.assert_allclose(A, A.T, rtol=0, atol=1e-12 * np.abs(A).max())
    np.testing.assert_allclose(A.sum(axis=0), 0, atol=1e-12 * np.abs(A).max())
    uf = u.astype(np.float64).ravel()
    ref = A @ uf
    bounds = _bounds(A, uf)
    err = np.abs(got.ravel() - ref)
    assert np.all(err <= 32 * _eps(dtype) * bounds), np.max(err / bounds)
    # Conservation: the rows of a periodic grid sum to zero up to rounding.
    assert abs(got.sum()) <= 32 * _eps(dtype) * bounds.sum(), (got.sum(), bounds.sum())


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim,scheme", CASES)
@pytest.mark.parametrize("boundary", ["periodic", "clamped"])
def test_grid_operator_is_conservative_and_self_adjoint(dtype, dim, scheme, boundary):
    # The same row serves the implicit operator: on a closed grid
    # sum_I R[u]_I = 0, <v, R[u]> = <u, R[v]>, R[1] = 0 and <u, R[u]> <= 0 for D >= 0.
    rng = np.random.default_rng(653 + dim + 11 * len(scheme) + len(boundary))
    shape = _GRIDS[dim]
    D = rng.uniform(0.0, 3.0, shape).astype(_np(dtype))
    u = rng.normal(size=shape).astype(_np(dtype))
    v = rng.normal(size=shape).astype(_np(dtype))
    ones = np.full(shape, 1.5, dtype=_np(dtype))
    h = _grid_spacing(dim, scheme)
    (Ru, su), (Rv, sv), (R1, s1) = _grid_rows(dtype, D, [u, v, ones], h, scheme, boundary)
    assert np.all(su == gd.STATUS_OK) and np.all(sv == gd.STATUS_OK) and np.all(s1 == gd.STATUS_OK)
    n = u.size
    scale = _row_scale(D, np.maximum(np.abs(u), np.abs(v)), h, dim, scheme)
    tol = 32 * _eps(dtype) * scale
    assert abs(Ru.sum()) <= n * tol, Ru.sum()
    assert abs(Rv.sum()) <= n * tol, Rv.sum()
    # A constant field has zero rows: every link difference is exactly zero.
    np.testing.assert_array_equal(R1, 0.0)
    uf = u.astype(np.float64)
    vf = v.astype(np.float64)
    vmax = float(np.max(np.abs(np.concatenate([uf.ravel(), vf.ravel()]))))
    assert abs(np.sum(vf * Ru) - np.sum(uf * Rv)) <= 2 * n * tol * vmax
    assert np.sum(uf * Ru) <= n * tol * vmax


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim,scheme", CASES)
def test_unread_entries_are_ignored(dtype, dim, scheme):
    rng = np.random.default_rng(701 + dim)
    D, u = _random_patches(rng, 2, dim, dtype)
    offsets = _offsets(dim)
    iso = scheme == "isotropic" and dim > 1
    if iso and dim == 2:
        pytest.skip("the 2-D isotropic row reads every patch entry")
    unread = [p for p, o in enumerate(offsets) if sum(1 for x in o if x) > (2 if iso else 1)]
    if not unread:
        pytest.skip("this row reads every patch entry")
    # Row 1 is row 0 with NaN and infinity in the entries the scheme does not read.
    D[1], u[1] = D[0], u[0]
    D[1, unread] = np.nan
    u[1, unread] = np.inf
    got, status = _rows(dtype, D, u, ("python", 0.75), scheme)
    np.testing.assert_array_equal(status, [gd.STATUS_OK, gd.STATUS_OK])
    assert np.isfinite(got[0])
    assert got[1] == got[0]


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim,scheme", CASES)
def test_status_paths(dtype, dim, scheme):
    rng = np.random.default_rng(751 + dim)
    P = 3**dim
    centre = (P - 1) // 2
    neighbour = centre + 1  # +e along the last axis: read by every scheme
    n = 10
    D, u = _random_patches(rng, n, dim, dtype)
    D[:] = D[0]
    u[:] = u[0]
    h = np.full(n, 0.75, dtype=_np(dtype))
    D[1, neighbour] = np.nan
    u[2, centre] = np.inf
    u[3, neighbour] = -np.inf
    h[4] = 0.0
    h[5] = -0.75
    h[6] = np.nan
    h[7] = np.inf
    h[8] = 0.0
    u[8, centre] = np.nan  # a non-finite operand wins over a bad spacing
    D[9] = 0.0  # zero diffusivity is not an error
    got, status = _rows(dtype, D, u, ("scalar", h), scheme)
    S_OK, S_NF, S_BAD = gd.STATUS_OK, gd.STATUS_NONFINITE, gd.STATUS_BAD_SPACING
    np.testing.assert_array_equal(status, [S_OK, S_NF, S_NF, S_NF, S_BAD, S_BAD, S_NF, S_NF, S_NF, S_OK])
    assert (S_OK, S_NF, S_BAD) == (0, 2, 21)
    # The value is the formula in every case: a negative spacing gives the
    # value of its magnitude, a zero spacing a non-finite value.
    assert np.isfinite(got[0])
    assert got[5] == got[0]
    assert not np.isfinite(got[1]) and not np.isfinite(got[4])
    assert got[9] == 0.0


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
@pytest.mark.parametrize("dtype", DTYPES)
def test_per_axis_status(dtype):
    rng = np.random.default_rng(797)
    D, u = _random_patches(rng, 4, 3, dtype)
    h = np.array([[0.5, 1.0, 1.5], [0.5, 0.0, 1.5], [0.5, 1.0, -1.5], [np.nan, 1.0, 1.5]], dtype=_np(dtype))
    _, status = _rows(dtype, D, u, ("vector", h), "compact")
    np.testing.assert_array_equal(
        status, [gd.STATUS_OK, gd.STATUS_BAD_SPACING, gd.STATUS_BAD_SPACING, gd.STATUS_NONFINITE]
    )


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim,scheme", CASES)
def test_native_form_with_python_spacings(dtype, dim, scheme):
    """A spacing given as a Python number is an operand of the native body: the bits of the inline form."""
    rng = np.random.default_rng(601 + dim)
    n = 16
    D, u = (ti.Vector.field(3**dim, dtype, shape=n) for _ in range(2))
    D.from_numpy(rng.uniform(0.5, 2.0, (n, 3**dim)).astype(_np(dtype)))
    u.from_numpy(rng.normal(size=(n, 3**dim)).astype(_np(dtype)))
    spacings = [0.3] if scheme == "isotropic" and dim > 1 else [0.3, (0.3, 0.7, 0.3)[:dim], (0.3,) * dim]
    value = [ti.Vector.field(len(spacings), dtype, shape=n) for _ in range(2)]
    status = [ti.Vector.field(len(spacings), ti.i32, shape=n) for _ in range(2)]

    def evaluate(native):
        def row(patch_d, patch_u, k):
            return gd.diffusion_row(patch_d, patch_u, spacings[k], scheme=scheme, native=native)

        @ti.kernel
        def run():
            for i in range(n):
                for k in ti.static(range(len(spacings))):
                    r, s = row(D[i], u[i], k)
                    value[native][i][k], status[native][i][k] = r, s

        run()
        return value[native].to_numpy(), status[native].to_numpy()

    (inline, ok), (native, native_ok) = evaluate(False), evaluate(True)
    assert np.all(inline != 0) and not np.any(ok) and not np.any(native_ok)
    np.testing.assert_array_equal(native, inline)


def _error_kernel(fn, fields):
    """A kernel reading each field of ``fields`` at ``[None]`` and passing the values to ``fn``."""
    if len(fields) == 2:
        f0, f1 = fields

        @ti.kernel
        def run2():
            fn(f0[None], f1[None])

        return run2
    f0, f1, f2 = fields

    @ti.kernel
    def run3():
        fn(f0[None], f1[None], f2[None])

    return run3


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
def test_operand_errors():
    p9 = ti.Vector.field(9, ti.f64, shape=())
    p27 = ti.Vector.field(27, ti.f64, shape=())
    p5 = ti.Vector.field(5, ti.f64, shape=())
    q9 = ti.Vector.field(9, ti.f32, shape=())
    i9 = ti.Vector.field(9, ti.i32, shape=())
    h32 = ti.field(ti.f32, shape=())
    hv2 = ti.Vector.field(2, ti.f64, shape=())
    hv3 = ti.Vector.field(3, ti.f64, shape=())
    row = gd.diffusion_row
    type_cases = [
        (lambda D, u: row(D, u, 0.0), (p9, p9), "spacing must be finite and > 0"),
        (lambda D, u: row(D, u, -1.0), (p9, p9), "spacing must be finite and > 0"),
        (lambda D, u: row(D, u, float("nan")), (p9, p9), "spacing must be finite and > 0"),
        (lambda D, u: row(D, u, float("inf")), (p9, p9), "spacing must be finite and > 0"),
        (lambda D, u: row(D, u, True), (p9, p9), "spacing must be a number"),
        (lambda D, u: row(D, u, (1.0, 0.0)), (p9, p9), "spacing must be finite and > 0"),
        (lambda D, u: row(D, u, (1.0, 2.0, 3.0)), (p9, p9), "h must have 2 spacings"),
        (lambda D, u: row(D, u, (1.0, 1.0), scheme="isotropic"), (p9, p9), "one spacing h for every axis"),
        (lambda D, u, h: row(D, u, h, scheme="isotropic"), (p9, p9, hv2), "one scalar spacing h"),
        (lambda D, u, h: row(D, u, h), (p9, p9, hv3), r"h must be a scalar or a 2-vector"),
        (lambda D, u, h: row(D, u, h), (p9, p9, h32), "h must have the dtype of the patches"),
        (lambda D, u: row(D, u, 1.0), (p5, p5), "vector of 3, 9 or 27 entries"),
        (lambda D, u: row(D, u, 1.0), (p9, p27), "patches of 2-D and 3-D grids"),
        (lambda D, u: row(D, u, 1.0), (p9, q9), "mix element types"),
        (lambda D, u: row(D, u, 1.0), (i9, i9), "supports f32 and f64"),
    ]
    for fn, fields, message in type_cases:
        with pytest.raises(ti.TaichiTypeError, match=message):
            _error_kernel(fn, fields)()
    for bad in ("karma", "Compact", None, 2):
        with pytest.raises(ti.TaichiSyntaxError, match="scheme must be 'compact' or 'isotropic'"):
            _error_kernel(lambda D, u, s=bad: row(D, u, 1.0, scheme=s), (p9, p9))()
    with pytest.raises(ti.TaichiSyntaxError, match="only inside kernels"):
        row(ti.Vector([0.0] * 9), ti.Vector([0.0] * 9), 1.0)


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_python_spacing_must_be_a_normal_number_of_the_patch_dtype(dtype, native):
    """1e60 and 1e-60 are finite and positive in Python and infinite and zero in f32."""
    p = ti.Vector.field(9, dtype, shape=())
    p.fill(1)
    smallest = float(np.finfo(_np(dtype)).tiny)
    # ti.init makes the CPU flush f64 subnormals to zero in the Python thread as well, so in f64 the
    # refused values may arrive as zero.
    refused = [smallest / 2, smallest * (1 - 2.0**-20)] + ([1e60, 3.5e38, 1e-40, 1e-60] if dtype == ti.f32 else [])
    for h in refused + [(1.0, h) for h in refused]:
        with pytest.raises(ti.TaichiTypeError, match="spacing must be finite and > 0" + (", and a normal number of" if dtype == ti.f32 else "")):
            _error_kernel(lambda D, u, h=h: gd.diffusion_row(D, u, h, native=native), (p, p))()
    largest = float(np.finfo(_np(dtype)).max)
    for h in (smallest, largest):
        _error_kernel(lambda D, u, h=h: gd.diffusion_row(D, u, h, native=native), (p, p))()
