# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Caller workloads and compile-time path observation."""
import importlib
import importlib.util
from pathlib import Path
import sys
import numpy as np

ADAPTERS = {
    "damage": ("ticonstit.utils.tensor_spectral", "SPECTRAL_DAMAGE", "spectral_damage_selected_path"),
    "tisolvers": ("tisolvers.utils.eig3", "EIG3", "eig3_selected_path"),
    "yld": ("ticonstit.criteria.yld_common", "YLD_SPECTRAL", "yld_spectral_selected_path"),
    "symeig": ("ticonstit.MechBase", None, "principal_eig_uses_engine"),
}


def setup(public, family, path, dtype):
    sys.path[:0] = [str(p) for p in sorted((public / "libs").glob("*/src"))]
    name, prefix, selector = ADAPTERS[family]
    module = importlib.import_module(name)
    if not Path(module.__file__).resolve().is_relative_to(public):
        raise ValueError(f"wrong source tree for {name}")
    engine = importlib.import_module(name.split(".")[0] + "._nw_engine")
    version = getattr(engine.engine(), "CAPABILITIES_VERSION", 0)
    if path == "native" and version < 18:
        raise RuntimeError(f"engine capabilities {version}, need 18")
    original = getattr(module, selector)
    if prefix:
        keys = ((op, dtype, engine.current_arch_name()) for op in getattr(module, prefix + "_OPERATIONS"))
        setattr(module, prefix + "_QUALIFIED", frozenset(keys) if path == "native" else frozenset())
    if hasattr(module, "PRINCIPAL_EIG_ENGINE_IN_F64"):
        # The f64 rows compare the engine solver as well, which the library uses in f32 only.
        module.PRINCIPAL_EIG_ENGINE_IN_F64 = True
    observed = set()

    def observe(*args):
        if prefix:
            decision = original(*args)
            observed.add(decision)
        else:
            decision = path == "native" and original(*args)
            observed.add("native" if decision else "reference")
        return decision

    setattr(module, selector, observe)
    return module, observed, version


def fixture(public, file):
    spec = importlib.util.spec_from_file_location("caller_fixture", public / "libs" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def yld_fixture(public):
    return fixture(public, "ticonstit/tests/unit/criteria/test_yld_native_spectral.py")


def build(ti, mod, a, public):
    if a.row == "tisolvers-vcycle":
        return vcycle(ti, public)
    n = a.points
    dt = getattr(ti, a.dtype)
    scale = 1 + .2 * np.cos(2 * np.pi * np.arange(n) / n)
    q, _ = np.linalg.qr(np.random.default_rng(27).normal(size=(3, 3)))
    eig = np.array([-.0007, .0002, .0011])
    if a.row == "tisolvers-invsqrt":
        eig = [1.5, 1.5 * (1 + 1e-9), 3.] if a.inputs == "near-double" else [.5, 1.3, 2.7]
    if a.inputs == "near-isotropic":
        rel = 1e-13 if a.dtype == "f64" else 1e-6
        eig = 2.**-10 * (1 + rel * np.array([-1., .3, .7]))
    matrices = scale[:, None, None] * ((q * eig) @ q.T)
    if a.row == "tisolvers-invsqrt":
        test = solver_fixture(public)
        if a.inputs == "near-double":
            # Include the test's constrained nodal blocks alongside rotated close pairs.
            for j, block in enumerate(test._BC_BLOCKS):
                start = 2 * j + 1
                matrices[start::8] = scale[start::8, None, None] * block
    if a.inputs == "mixed":
        matrices[::10] = 0
        matrices[1::10] = np.diag([.001, 0., 0.])
    if a.row.startswith("yld"):
        return yield_row(ti, a, public, scale)
    if a.row in ("symeig-principal", "symeig-values"):
        mech = mod.MechBase(ti_type=dt)
        s = ti.Vector.field(6, dt, shape=n)
        s.from_numpy(matrices[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
        values = ti.Vector.field(3, dt, shape=n)
        if a.row == "symeig-values":
            @ti.kernel
            def run_values():
                for i in s:
                    values[i] = mech.calculate_principal_strain_values(s[i])

            return run_values, dict(values=values), {}

        vectors = ti.Matrix.field(3, 3, dt, shape=n)

        @ti.kernel
        def run():
            for i in s:
                values[i], vectors[i] = mech.calculate_principal_strains(s[i])

        return run, dict(values=values, vectors=vectors), {}
    field = ti.Matrix.field(3, 3, dt, shape=n)
    field.from_numpy(matrices)
    if a.row == "damage-principal":
        from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
        se = StrainEnergyDecomposition(ti_type=dt)
        values = ti.Vector.field(3, dt, shape=n)

        @ti.kernel
        def run():
            for i in field:
                values[i] = se._principal_strains(field[i])

        return run, dict(values=values), {}
    out = ti.Matrix.field(3, 3, dt, shape=n)
    if a.row == "damage-split":
        from ticonstit.PFF.ElasticSpectralDamage import ElasticSpectralDamage
        test = fixture(public, "ticonstit/tests/unit/pff/test_native_spectral_damage.py")
        model = ElasticSpectralDamage(test.K, test.MU, test._AT2Degradation(test.KAPPA).degradation, ti_type=dt)
        tangent = ti.Vector.field(81, dt, shape=n)
        energy = ti.Vector.field(2, dt, shape=n)

        @ti.kernel
        def run():
            for i in field:
                stress, c, pos, neg = model.eval_small_strain(field[i], .37)
                out[i], tangent[i] = stress, c
                energy[i] = ti.Vector([pos, neg])

        return run, dict(stress=out, tangent=tangent, energies=energy), {}

    @ti.kernel
    def run():
        for i in field:
            block = field[i]
            floor = ti.max(1e-30, 1e-10 * ti.abs(block.trace()) / 3)
            if ti.static(mod.use_native_eig3()):
                out[i] = mod.sym_invsqrt3_nw(block, floor)
            else:
                out[i] = test._reference_invsqrt(block, floor)

    return run, dict(invsqrt=out), {}


def solver_fixture(public):
    return fixture(public, "tisolvers/tests/unit/utils/test_native_eig3.py")


def vcycle(ti, public):
    t = solver_fixture(public)
    A, X = t._elastic_problem()
    n = A.shape[0]
    layout = t.LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    prec = t.build_vcycle_preconditioner(A, block_size=3, coords=X, use_block_smoother=True, layout=layout)
    solver = t.CGPCGSolver(layout, dtype=ti.f64, reduction_mode="kahan")
    b, x = solver.build_field("b"), solver.build_field("x")
    solver.place_fields(b, x)
    solver.finalize()
    op = t.AMGLevel(t.as_npcsr(A), None)
    solver.set_operator(op.matvec)
    rhs = A @ np.random.default_rng(11).standard_normal(n)
    b.from_numpy(rhs)
    stats = dict(dofs=n, residual_limit=2*t._RTOL*np.linalg.norm(rhs),
                 solution_l2_limit=4*t._RTOL*np.linalg.norm(rhs)/np.linalg.eigvalsh(A.toarray())[0])

    def run():
        x.fill(0)
        ti.sync()
        import time
        start = time.perf_counter()
        info, it, res = solver.solve(b, x, rtol=t._RTOL, atol=0., maxiter=500, precond=prec)
        ti.sync()
        elapsed = time.perf_counter() - start
        true = np.linalg.norm(rhs - A @ x.to_numpy())
        stats.update(iterations=int(it), residual=float(res), true_residual=true)
        if info or not max(true, res) <= stats["residual_limit"] or not np.isfinite(res):
            raise ValueError(f"solve failed: {stats}")
        return elapsed, elapsed / it

    return run, dict(solution=x), stats


def yield_row(ti, a, public, scale):
    t = yld_fixture(public)
    make, groups = t._CRITERIA["yld" + a.model]
    criterion = make()
    params = (t._EXPONENT, *sum(groups[0][1], ()))
    p = ti.Vector.field(len(params), ti.f64, shape=())
    p[None] = params
    s = ti.Vector.field(6, ti.f64, shape=a.points)
    s.from_numpy(scale[:, None] * np.array([120., -35., 11., 19., -7., 9.]))
    if a.row == "yld-value":
        out = ti.field(ti.f64, shape=a.points)

        @ti.kernel
        def run():
            for i in s:
                out[i] = criterion.value(s[i], 0., p[None])
    elif a.row == "yld-gradient":
        out = ti.Vector.field(6, ti.f64, shape=a.points)

        @ti.kernel
        def run():
            for i in s:
                _, g, _p = criterion.value_grad(s[i], 0., p[None])
                out[i] = g
    else:
        out = ti.Matrix.field(6, 6, ti.f64, shape=a.points)

        @ti.kernel
        def run():
            for i in s:
                _, _g, h, _p, _gp = criterion.value_grad_hess(s[i], 0., p[None])
                out[i] = h
    return run, dict(result=out), {}
