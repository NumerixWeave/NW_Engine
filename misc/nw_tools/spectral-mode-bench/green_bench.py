# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Isotropic Green operator on a packed spectrum: stored inverse per bin against the closed form."""

import numpy as np
import taichi as ti

ROWS = ("iso-green", "iso-green-refresh")
LAM, MU = 1.5, 1.0


def repeats(row, path, wanted):
    """The host inverse takes seconds on large grids and is repeated 5 times."""
    return min(wanted, 5) if row == "iso-green-refresh" and path == "reference" else wanted


def make_case(row, path, n, fp, pattern):
    """Rotated scheme with stored symbols. "-refresh" also forms what new elastic constants require."""
    shape, h, depth = (n,) * 3, (1.0 / n,) * 3, n // 2 + 1
    # The reference stores its arrays for the whole spectrum, as the solver does.
    xi_re, xi_im = (ti.Vector.field(4, fp, shape=shape) for _ in range(2))
    N_re = N_im = None
    stored = path != "op"
    if stored:
        N_re, N_im = (ti.Matrix.field(3, 3, fp, shape=shape) for _ in range(2))
    spec = ti.field(fp, shape=(9, n, n, depth, 2))

    @ti.kernel
    def fill():
        for I in ti.grouped(xi_re):
            d_re, d_im = ti.nw.grid.derivative_symbol(I, shape, h, scheme="rotated", nyquist="native", dtype=fp)
            s = d_re.norm_sqr() + d_im.norm_sqr()
            for a in ti.static(range(3)):
                xi_re[I][a], xi_im[I][a] = d_re[a], d_im[a]
            xi_re[I][3] = ti.select(s > 0.0, 1.0 / s, ti.cast(0.0, fp))
            xi_im[I][3] = s

    fill()

    def refresh():
        """Inverse of the acoustic tensor of every bin with NumPy, copied to the device."""
        xi = xi_re.to_numpy()[..., :3].reshape(-1, 3) + 1j * xi_im.to_numpy()[..., :3].reshape(-1, 3)
        square = np.einsum("ni,ni->n", xi.conj(), xi).real
        outer = np.einsum("nk,nm->nkm", xi.conj(), xi)
        K = LAM * outer + MU * outer.transpose(0, 2, 1) + MU * square[:, None, None] * np.eye(3)
        inverse = np.zeros_like(K)
        inverse[square > 0] = np.linalg.inv(K[square > 0])
        inverse = inverse.reshape(shape + (3, 3))
        N_re.from_numpy(np.ascontiguousarray(inverse.real))
        N_im.from_numpy(np.ascontiguousarray(inverse.imag))

    if stored:
        refresh()

    @ti.kernel
    def reset():
        for c, x, y, z, p in spec:
            spec[c, x, y, z, p] = pattern(c, x, y, z, p)

    @ti.kernel
    def apply(lam: fp, mu: fp):
        for x, y, z in ti.ndrange(n, n, depth):
            I = ti.Vector([x, y, z])
            B_re, B_im = ti.Matrix.zero(fp, 3, 3), ti.Matrix.zero(fp, 3, 3)
            for i, j in ti.static(ti.ndrange(3, 3)):
                B_re[i, j] = spec[3 * i + j, x, y, z, 0]
                B_im[i, j] = spec[3 * i + j, x, y, z, 1]
            T_re, T_im = B_re, B_im
            a, b = xi_re[I], xi_im[I]
            if ti.static(path == "op"):
                T_re, T_im, status = ti.nw.grid.isotropic_green_mode(
                    B_re, B_im, ti.Vector([a[0], a[1], a[2]]), ti.Vector([b[0], b[1], b[2]]), lam, mu)
            else:
                M_re, M_im = N_re[I], N_im[I]
                if ti.static(path == "copy"):
                    for i, j in ti.static(ti.ndrange(3, 3)):
                        T_re[i, j] += M_re[i, j] + a[(i + j) % 3]
                        T_im[i, j] += M_im[i, j] + b[(i + j) % 3]
                else:
                    u_re, u_im = ti.Vector.zero(fp, 3), ti.Vector.zero(fp, 3)
                    v_re, v_im = ti.Vector.zero(fp, 3), ti.Vector.zero(fp, 3)
                    for m, l in ti.static(ti.ndrange(3, 3)):
                        v_re[m] += a[l] * B_re[m, l] + b[l] * B_im[m, l]
                        v_im[m] += a[l] * B_im[m, l] - b[l] * B_re[m, l]
                    for i, m in ti.static(ti.ndrange(3, 3)):
                        u_re[i] += M_re[i, m] * v_re[m] - M_im[i, m] * v_im[m]
                        u_im[i] += M_re[i, m] * v_im[m] + M_im[i, m] * v_re[m]
                    # The solver keeps the result in f64 until it is stored, also for f32 fields.
                    out_re, out_im = ti.Matrix.zero(ti.f64, 3, 3), ti.Matrix.zero(ti.f64, 3, 3)
                    for i, j in ti.static(ti.ndrange(3, 3)):
                        out_re[i, j] = a[j] * u_re[i] - b[j] * u_im[i]
                        out_im[i, j] = a[j] * u_im[i] + b[j] * u_re[i]
                    for i, j in ti.static(ti.ndrange(3, 3)):
                        T_re[i, j], T_im[i, j] = out_re[i, j], out_im[i, j]
            for i, j in ti.static(ti.ndrange(3, 3)):
                spec[3 * i + j, x, y, z, 0] = T_re[i, j]
                spec[3 * i + j, x, y, z, 1] = T_im[i, j]

    def run():
        if row.endswith("refresh") and path == "reference":
            refresh()
        apply(LAM, MU)

    return run, reset, lambda: {"spec": spec.to_numpy()}, n * n * depth, (24 if path == "op" else 42, 18)
