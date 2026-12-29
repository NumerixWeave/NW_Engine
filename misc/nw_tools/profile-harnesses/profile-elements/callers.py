# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""f64 element callers. Taichi is initialized by rbench before this import."""
from pathlib import Path

import numpy as np
import taichi as ti


def vector(n):
    return ti.Vector.field(3, ti.f64, shape=n)


def hourglass(n, path):
    import pytest
    from _helpers.hourglass_hex8 import build_elastic_manager, elastic_config
    from _helpers.tiny_hex8_mesh import hex8_box

    side = round(n ** (1 / 3))
    if side**3 != n:
        raise ValueError("hourglass needs a cubic element count")
    mesh = hex8_box((side,) * 3, (side,) * 3, {"x0": "x-"})
    rng = np.random.default_rng(533)
    mesh.XYZnp += 0.15 * rng.uniform(-1, 1, mesh.XYZnp.shape)
    clamp = [dict(field="displacement", region="x0", components=list("xyz"), value=0.)]
    raw = elastic_config(Path.cwd(), "deviatoric_fluctuation", clamp)
    with pytest.MonkeyPatch.context() as mp:
        m = build_elastic_manager(mp, mesh, raw)
    f = m.strategy.components.fe_operators["mechanical"].integrator
    stiffness_entry = f._hg_stiffness_entry

    @ti.func
    def zero_entry(element, H, row, col):
        return 0.0

    if path != "reference":
        # Leave mean-gradient bulk kinematics active on warped cells.
        f._hg_stiffness_entry = zero_entry
    x, y = vector(m.Nnodes), vector(m.Nnodes)
    x.from_numpy(rng.standard_normal((m.Nnodes, 3)))

    @ti.kernel
    def diagonal():
        for e, row in ti.ndrange(n, 24):
            node = m.ICON[e, row // 3]
            ti.atomic_add(m.GlobalDiag[node][row % 3],
                          stiffness_entry(e, f._hg_H[e], row, row))

    @ti.kernel
    def factored():
        for e in range(n):
            u = ti.Matrix.zero(ti.f64, 8, 3)
            for a in ti.static(range(8)):
                for c in ti.static(range(3)):
                    u[a, c] = x[m.ICON[e, a]][c]
            force = f._hg_stabilisation_force(e, u)
            for a, c in ti.static(ti.ndrange(8, 3)):
                ti.atomic_add(y[m.ICON[e, a]][c], force[3*a+c])

    def prepare():
        f.Calc_Element_Stiffness()
        if path == "candidate":
            diagonal()

    def apply():
        f.Mat_Vec_Ku(x, y)
        if path == "candidate":
            factored()

    return prepare, apply, (y, m.GlobalDiag)


def cohesive(n, face_size, path):
    from test_cohesive_interface import _cohesive_params, _quad4_face_xy, _quad8_face_xy
    from ticonstit.Cohesive import CohesiveInput, CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad4, FaceQuad8
    from tifem.fe_operators.adapters import _cohesive_diag_accumulate, _cohesive_matvec_accumulate

    face, xy = ((FaceQuad4(), _quad4_face_xy()) if face_size == 4
                else (FaceQuad8(), _quad8_face_xy()))
    law = CohesiveLaw(params=_cohesive_params(), law_kind="bilinear")
    elem = CohesiveInterface(n, face=face, law=law)
    nn = elem.nnodes
    nodes = n * nn
    conn = elem.connectivity
    elem.set_connectivity(np.arange(nodes, dtype=np.int32).reshape(n, nn))
    X, U, x, y, diag = [vector(nodes) for _ in range(5)]
    coords = np.zeros((nn, 3))
    coords[:, :2] = np.tile(xy, (2, 1))
    X.from_numpy(np.tile(coords, (n, 1)))
    disp = np.zeros((n, nn, 3))
    disp[:, face_size:, 2] = 4e-7
    disp[::2, face_size:, 0] = 1e-7
    U.from_numpy(disp.reshape(nodes, 3))
    x.from_numpy(np.random.default_rng(533).standard_normal((nodes, 3)))
    if path == "reference":
        def prepare():
            diag.fill(0)
            elem.Calc_Element_Stiffness_Cohesive(X, U, 0.)
            _cohesive_diag_accumulate(elem.Ktangent, conn, diag, nn)

        def apply():
            y.fill(0)
            _cohesive_matvec_accumulate(elem.Ktangent, conn, x, y, nn)

        return prepare, apply, (y, diag)

    weighted = ti.Matrix.field(3, 3, ti.f64, shape=(n, elem.nGP))

    @ti.kernel
    def freeze():
        for e in range(n):
            for gp in range(elem.nGP):
                d, R, jac = elem._midsurface_kinematics(X, U, e, gp)
                shear = ti.Vector([d[1], d[2]])
                ds = shear.norm()
                out = law.update(CohesiveInput(delta_n=d[0], delta_s=ds,
                    delta_max_in=elem.max_delta[e, gp], damage_in=elem.damage[e, gp],
                    dt=0., eta=0.))
                D = ti.Matrix.zero(ti.f64, 3, 3)
                D[0, 0] = out.dTn_dn
                D[1, 1] = out.dTs_ds
                D[2, 2] = out.dTs_ds
                if ds > 1e-9 * d.norm() + 1e-30:
                    unit = shear / ds
                    sec = out.T_s / ds
                    for i in ti.static(range(2)):
                        D[0, i+1] = 0.5 * (out.dTn_ds + out.dTs_dn) * unit[i]
                        D[i+1, 0] = D[0, i+1]
                        for j in ti.static(range(2)):
                            D[i+1, j+1] = sec * int(i == j) + (out.dTs_ds-sec)*unit[i]*unit[j]
                W = (R.transpose() @ D @ R) * (elem.gp_w[gp] * jac)
                weighted[e, gp] = W
                for a in range(nn):
                    scale = elem.N_qp[gp, a % face_size] ** 2
                    for c in ti.static(range(3)):
                        ti.atomic_add(diag[conn[e, a]][c], scale * W[c, c])

    @ti.kernel
    def action():
        for e in range(n):
            local = ti.Matrix.zero(ti.f64, face_size, 3)
            for gp in range(elem.nGP):
                jump = ti.Vector.zero(ti.f64, 3)
                for a in range(face_size):
                    jump += elem.N_qp[gp, a] * (x[conn[e, a+face_size]] - x[conn[e, a]])
                traction = weighted[e, gp] @ jump
                for a in range(face_size):
                    for c in ti.static(range(3)):
                        local[a, c] += elem.N_qp[gp, a] * traction[c]
            for a, c in ti.ndrange(face_size, 3):
                ti.atomic_add(y[conn[e, a]][c], -local[a, c])
                ti.atomic_add(y[conn[e, a+face_size]][c], local[a, c])

    def prepare():
        diag.fill(0)
        freeze()

    def apply():
        y.fill(0)
        action()

    return prepare, apply, (y, diag)
