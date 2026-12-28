# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Fixed inputs and production entry points of each switch row.

Each builder returns (run, outputs, state): `run` is the timed workload,
`outputs` yields (name, array) pairs for the comparison, and `state` reads back
whether the switch was compiled in. A switch missing from the tree raises
ValueError("<name>: not in this tree").
"""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import taichi as ti


def fixture(public, relative):
    tests = public / "libs/ticonstit/tests"
    path = tests / relative
    sys.path[:0] = [str(tests), str(path.parent)]
    return importlib.import_module(path.stem)


def czm(public, n, on, tangent):
    import ticonstit.CompositeLocalCZM_ti as m

    t = fixture(public, "unit/cohesive/test_local_czm_host_device_parity.py")
    require(m, "FACTOR_REUSE")
    m.FACTOR_REUSE = on
    solver = m.LocalCZMDeviceSolver(
        t.C_YARN, t.C_MATRIX, t.resolve_chen2021_params(t.PARAMS_RAW)
    )
    inputs = m.allocate_device_inputs(n)
    out = m.allocate_device_state(n, diagnostics=False)
    eps = ti.field(ti.f64, shape=(n, 3, 3))
    ids = np.arange(n) % 2
    fy = t.F_YARN[ids]
    m.upload_device_inputs(
        inputs, t.NORMALS[ids], t.A_GAMMA[ids], fy, 1 - fy, np.zeros(n)
    )
    m.upload_degradation_slopes(inputs, np.full(n, -0.7), np.full(n, -0.3), n)
    m.upload_strain(eps, t.LOAD[0] * t._strain_directions()[ids])

    blocks = solver._scratch(inputs)

    def run():
        solver.solve(
            n,
            eps,
            inputs,
            out,
            use_q_cache=False,
            return_tangent=tangent,
            drive_derivative=tangent,
        )

    def outputs():
        if np.any(out.status.to_numpy() != m.STATUS_CONVERGED):
            raise ValueError("CZM did not converge")
        for name, field in vars(out).items():
            if hasattr(field, "to_numpy"):
                yield name, field.to_numpy()

    return run, outputs, lambda: blocks.factor_reuse


def plastic(public, n, on):
    from ticonstit.bricks import anisotropic_plasticity as m

    require(m, "KNOT_TANGENT_FACTOR_REUSE")
    m.KNOT_TANGENT_FACTOR_REUSE = on
    t = fixture(public, "integration/backends/test_anisotropic_backend_portability.py")
    block = t._build("nixon", ti.f64)
    batch = t._SmallStrainBatch(block, n)
    batch.upload(np.zeros(6), t._SPECS["nixon"].path[0], 0.0, t._NIXON_DT)

    def outputs():
        counts = batch.counts.to_numpy()
        if not np.all(counts[:, 2] == 1) or not np.all(
            batch.scalars.to_numpy()[:, 4] > 0
        ):
            raise ValueError("expected converged plastic final segments")
        for key in ("stress", "tangent", "scalars", "counts"):
            yield key, getattr(batch, key).to_numpy()

    return lambda: batch.launch(n), outputs, lambda: m.KNOT_TANGENT_FACTOR_REUSE


def cohesive(public, n, on, two, k_steps):
    from tifft.SimManager.SimData import SimData
    from tifft.domains.material_domain_manager import (
        YarnCohesiveDomainData,
        YarnFiberPlaneData,
    )
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.utils.elastic_tensor import tensor4_to_voigt_pattern2

    t = fixture(public, "unit/cohesive/test_two_plane_cohesive.py")
    C = t._iso()
    ops = t.two_plane_operators(C, t.N_T, t.N_F)
    elastic = ElasticIsotropic(dict(E=t.E_SIC, nu=t.NU_SIC, rho=1.0))

    def field(value):
        value = np.asarray(value, np.float64)
        if value.ndim == 0:
            f = ti.field(ti.f64, n)
        elif value.ndim == 1:
            f = ti.Vector.field(value.size, ti.f64, n)
        else:
            f = ti.Matrix.field(*value.shape, ti.f64, n)
        f.from_numpy(np.broadcast_to(value, (n,) + value.shape).copy())
        return f

    @ti.data_oriented
    class Plane:
        is_axial_pf = False
        has_fiber = two

        def __init__(self, normal, acoustic, eta, penalties, parity):
            self.normal, self.acoustic = field(normal), field(acoustic)
            self.eta = field(eta)
            self.kn, self.ks = map(field, penalties)
            self.contact_state = ti.field(ti.i32, n)
            self.contact_state.from_numpy(
                ((np.arange(n) + parity) % 2).astype(np.int32)
            )
            self.weight = ti.field(ti.f64, n)
            self.weight.from_numpy(np.where((np.arange(n) + parity) % 3 == 0, 0.3, 1.0))

        normal_at = YarnCohesiveDomainData.normal_at
        eta_at = YarnCohesiveDomainData.eta_at
        plane_at = YarnCohesiveDomainData.plane_at

        @ti.func
        def degradation_at(self, k):
            return self.weight[k]

    class Fiber(Plane):
        axis_at = YarnFiberPlaneData.axis_at
        eta_at = YarnFiberPlaneData.eta_at
        plane_at = YarnFiberPlaneData.plane_at

    first = Plane(t.N_T, ops.A_TT, t.ETA_T, t._penalties(ops, "T", t.ETA_T), 0)
    second = Fiber(t.N_F, ops.A_FF, t.ETA_F, t._penalties(ops, "F", t.ETA_F), 1)
    first._normal_const = ti.Vector(t.N_T, ti.f64)
    second._axis_const = ti.Vector(t.N_F, ti.f64)
    first._A_const = ti.Matrix(ops.A_TT, ti.f64)
    second._A_FF_const = ti.Matrix(ops.A_FF, ti.f64)
    second._A_TF_const = ti.Matrix(ops.A_TF, ti.f64)
    first.eta_Gamma, second.eta_F = t.ETA_T, t.ETA_F
    for plane, axis in ((first, "T"), (second, "F")):
        plane.normal_varies = False
        plane._K_n_const, plane._K_s_const = map(
            float, t._penalties(ops, axis, t.ETA_T if axis == "T" else t.ETA_F)
        )
    first.fiber = second
    first.a1 = field(1.0)
    indices = ti.field(ti.i32, n)
    indices.from_numpy(np.arange(n, dtype=np.int32))

    @ti.func
    def frozen_weight(d, a1, kappa, ratio):
        return d

    @ti.data_oriented
    class Domain(SimData):
        @ti.func
        def _read_damage_at(self, index):
            return first.weight[index[0]]

        @ti.func
        def _pf_ratio_at(self, index):
            return 1.0

    material_domain = SimpleNamespace(mat_id=0, voxel_indices=indices)
    first.params = {"kappa_Gamma": 0.0}
    pf = SimpleNamespace(degradation_local=frozen_weight)
    if two:
        material_domain.yarn_cohesive = first
    else:
        stiff = ti.field(ti.f64, (n, 6, 6))
        stiff.from_numpy(
            np.broadcast_to(tensor4_to_voigt_pattern2(C), (n, 6, 6)).copy()
        )
        material_domain.constitutive_kind = "composite_pair"
        material_domain.composite_data = SimpleNamespace(C_eff_p2=stiff)
        material_domain.composite_pf = SimpleNamespace(PF_Spall=pf)
        material_domain.composite_cohesive = first
        first.acoustic_eff, first.normal_unit = first.acoustic, first.normal
        first.eta_Gamma, first.K_n, first.K_s = first.eta, first.kn, first.ks

    # No FFT, output files or phase-field solve for this frozen material fixture.
    @ti.data_oriented
    class Green:
        def fill_Xi(self, real, imag):
            pass

        @ti.func
        def phase_frequency(self, x, y, z):
            return ti.Vector.zero(ti.f64, 3), ti.Vector.zero(ti.f64, 3)

    empty = SimpleNamespace(ndof=0)
    manager = SimpleNamespace(
        domains=[material_domain], plastic_dof_map=empty, pff_dof_map=empty
    )
    material = SimpleNamespace(
        StressModel=SimpleNamespace(elastic=elastic, thermal=None), PF_Spall=pf
    )
    domain = Domain(
        1,
        1.0,
        3,
        (n, 1, 1),
        "Implicit",
        manager,
        {0: material},
        Green(),
        Output=lambda *args, **kw: None,
        fft_backend=object(),
        torch_device="cpu",
        cache_cohesive_jump_inverses=on,
    )
    shape = domain.dims

    def array():
        return ti.Matrix.ndarray(3, 3, ti.f64, shape=shape)

    directions = [array(), array()]
    rng = np.random.default_rng(20260905)
    for direction in directions:
        raw = rng.normal(scale=0.001, size=shape + (3, 3))
        direction.from_numpy((raw + raw.swapaxes(-1, -2)) * 0.5)
    y, zeros = array(), array()

    def run():
        domain.invalidate_cohesive_jump_inverses()
        for i in range(k_steps):
            domain.Apply_C_deps(directions[i % 2], y, zeros)

    def outputs():
        for i, direction in enumerate(directions):
            domain.Apply_C_deps(direction, y, zeros)
            yield f"stress{i}", y.to_numpy()
            yield f"zeros{i}", zeros.to_numpy()

    def state():
        cache = domain._cohesive_jump_inverses
        if on and cache[0].build_count != domain._cohesive_jump_epoch:
            raise ValueError("expected one cache build per invalidation")
        if bool(cache) != domain.cache_cohesive_jump_inverses:
            raise ValueError("unexpected jump-cache dispatch")
        return domain.cache_cohesive_jump_inverses

    return run, outputs, state


def require(obj, name):
    if not hasattr(obj, name):
        raise ValueError(f"{name}: not in this tree")


def vector(n):
    return ti.Vector.field(3, ti.f64, shape=n)


def hourglass(n, on, k):
    import pytest
    from _helpers.hourglass_hex8 import build_elastic_manager, elastic_config
    from _helpers.tiny_hex8_mesh import hex8_box

    from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator

    require(MechanicalIntegrator, "enable_hourglass_factored_tangent")
    side = round(n ** (1 / 3))
    if side**3 != n:
        raise ValueError("hourglass needs a cubic element count")
    mesh = hex8_box((side,) * 3, (side,) * 3, {"x0": "x-"})
    rng = np.random.default_rng(533)
    mesh.XYZnp += 0.15 * rng.uniform(-1, 1, mesh.XYZnp.shape)
    clamp = [dict(field="displacement", region="x0", components=list("xyz"), value=0.0)]
    raw = elastic_config(Path.cwd(), "deviatoric_fluctuation", clamp)
    with pytest.MonkeyPatch.context() as mp:
        m = build_elastic_manager(mp, mesh, raw)
    f = m.strategy.components.fe_operators["mechanical"].integrator

    if on:
        f.enable_hourglass_factored_tangent()
    x, y = vector(m.Nnodes), vector(m.Nnodes)
    x.from_numpy(rng.standard_normal((m.Nnodes, 3)))

    def run():
        f.Calc_Element_Stiffness()
        for _ in range(k):
            f.Mat_Vec_Ku(x, y)

    return run, lambda: element_outputs(y, m.GlobalDiag), lambda: f._hg_factored_tangent


def element_outputs(y, diag):
    for name, field in (("action", y), ("diagonal", diag)):
        values = field.to_numpy()
        if not np.any(values):
            raise ValueError(f"trivial {name}")
        yield name, values


def interface(n, face_size, on, k):
    from test_cohesive_matrix_free_tangent import _operator
    from test_cohesive_interface import _cohesive_params, _quad4_face_xy, _quad8_face_xy
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad4, FaceQuad8

    face, xy = (
        (FaceQuad4(), _quad4_face_xy())
        if face_size == 4
        else (FaceQuad8(), _quad8_face_xy())
    )
    law = CohesiveLaw(params=_cohesive_params(), law_kind="bilinear")
    elem = CohesiveInterface(
        n, face=face, law=law, tangent="matrix_free" if on else "assembled"
    )
    nn = elem.nnodes
    nodes = n * nn
    elem.set_connectivity(np.arange(nodes, dtype=np.int32).reshape(n, nn))
    x, y = vector(nodes), vector(nodes)
    coords = np.zeros((nn, 3))
    coords[:, :2] = np.tile(xy, (2, 1))
    coords = np.tile(coords, (n, 1))
    disp = np.zeros((n, nn, 3))
    disp[:, face_size:, 2] = 4e-7
    disp[::2, face_size:, 0] = 1e-7
    op, sim = _operator(elem, coords, disp.reshape(nodes, 3), ti.f64, np.float64)
    x.from_numpy(np.random.default_rng(533).standard_normal((nodes, 3)))

    def run():
        op.update_operator(sim)
        for _ in range(k):
            op.apply_A(x, sim, y)

    return (
        run,
        lambda: element_outputs(y, sim.GlobalDiag),
        lambda: elem.matrix_free_tangent,
    )
