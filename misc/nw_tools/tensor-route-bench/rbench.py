# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Synchronized tensor-adapter route measurements. Run from the driver or with --probe."""

import argparse
from contextlib import redirect_stdout
import json
import os
import signal
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = ("svk", "spectral", "fiber-store", "fiber-acoustic", "svk-deck")
EPS = np.finfo(np.float64).eps
# TI_* settings the workers choose themselves. They are removed from the worker
# environment because Taichi lets TI_* variables override ti.init arguments;
# every other TI_* variable is passed through.
CONTROLLED_TI = (
    "TI_ARCH",
    "TI_OFFLINE_CACHE",
    "TI_OFFLINE_CACHE_FILE_PATH",
    "TI_FAST_MATH",
    "TI_DEFAULT_FP",
)


def timed(ti, launch):
    ti.sync()
    start = time.perf_counter()
    launch()
    ti.sync()
    return time.perf_counter() - start


def select(ti, row, path):
    from ticonstit import CompositeBoxelMandel as cbm, _nw_engine
    from ticonstit.utils import math_utils as mu

    if mu.CONTRACT_QUALIFIED or cbm.QUALIFIED:
        raise RuntimeError("expected default empty adapter sets")
    if row in ("svk", "spectral", "svk-deck"):
        module, key, selector = mu, "CONTRACT_QUALIFIED", "contract_selected_path"
        ops = mu.CONTRACT_OPERATIONS
    else:
        module, key, selector = cbm, "QUALIFIED", "selected_path"
        ops = (
            cbm.ACOUSTIC_OPERATION
            if row == "fiber-acoustic"
            else cbm.MANDEL_TO_VOIGT_OPERATION,
        )
    arch = _nw_engine.current_arch_name()
    if path == "native":
        setattr(module, key, frozenset((op, "f64", arch) for op in ops))
    original = getattr(module, selector)
    decisions = {}

    def observed(*args):
        decision = original(*args)
        if len(args) == 1 or args[0] in ops:
            kernel = ti.lang.impl.get_runtime().current_kernel
            decisions.setdefault(kernel.func.__name__, set()).add(decision)
        elif decision != "reference":
            raise RuntimeError("unselected adapter took native path")
        return decision

    setattr(module, selector, observed)
    return decisions


def point(ti, a):
    from ticonstit.HyperElastic import StVenantKirchhoff

    n = a.points
    rng = np.random.default_rng(2606)
    count = min(n, 257)
    f = 0.04 * rng.normal(size=(count, 3, 3))
    x = rng.normal(size=f.shape)
    if a.row == "svk":
        f += np.eye(3)
        law = StVenantKirchhoff(K=2.1, mu=0.8, ti_type=ti.f64)
    else:
        from ticonstit.Mat_Obj_builder import build_material

        card = dict(
            id=0,
            type="Elastic",
            Elastic=dict(
                E=9 * 2.1 * 0.8 / 7.1, nu=(3 * 2.1 - 2 * 0.8) / (2 * 7.1), rho=1.0
            ),
            PF_model=dict(
                pf_type="spectral",
                mechanical_degradation="spectral",
                params=dict(model="at2_miehe", Gc=4.7, ell=0.125, kappa=1.0e-6),
            ),
        )
        law = build_material(card, ti_type=ti.f64)
        f = (f + f.transpose(0, 2, 1)) / 2
    matrix = ti.types.matrix(3, 3, ti.f64)
    F, X, action = [matrix.field(shape=n) for _ in range(3)]
    stress = matrix.field(shape=n) if a.row == "svk" else None
    F.from_numpy(np.resize(f, (n, 3, 3)))
    X.from_numpy(np.resize(x, (n, 3, 3)))

    @ti.kernel
    def run():
        for p in range(n):
            if ti.static(a.path == "copy"):
                action[p] = X[p]
                if ti.static(a.row == "svk"):
                    stress[p] = F[p]
            elif ti.static(a.row == "svk"):
                P, A = law.eval_pk1(F[p])
                stress[p] = P
                result = matrix(0.0)
                for i, j in ti.static(ti.ndrange(3, 3)):
                    acc = 0.0
                    for k, ell in ti.static(ti.ndrange(3, 3)):
                        acc += A[27 * i + 9 * j + 3 * k + ell] * X[p][k, ell]
                    result[i, j] = acc
                action[p] = result
            else:
                action[p] = law.apply_spectral_pf_tangent(F[p], 0.35, X[p])

    def snapshot():
        outputs = dict(action=action.to_numpy())
        # Conservative infinity-norm input envelopes, per point.
        amp = np.abs(x).max(axis=(1, 2))
        if stress is not None:
            outputs["stress"] = stress.to_numpy()
            E = (f.transpose(0, 2, 1) @ f - np.eye(3)) / 2
            s = np.einsum("ijkl,pkl->pij", abs(law._C4_numpy()), abs(E))
            p_scale = (abs(f) @ s).max(axis=(1, 2))
            outputs["scale_stress"] = np.resize(p_scale, n)
            A = np.array([law.dP_dF(v) for v in f])
            amp = np.einsum("pijkl,pkl->pij", abs(A), abs(x)).max(
                axis=(1, 2)
            ) + 3 * amp * s.max(axis=(1, 2))
        else:
            # Nine terms, isotropic Miehe projector bounded by the elastic moduli.
            amp *= 9 * (3 * 2.1 + 4 * 0.8)
        outputs["scale_action"] = np.resize(amp, n)
        return outputs

    return {"point": run}, snapshot, {}


def fiber(ti, public, work, arch):
    from unittest.mock import patch

    tests = public / "apps/tifft/tests"
    sys.path[:0] = [str(tests / "_helpers"), str(tests / "integration/domains")]
    import test_fiber_rupture_pairs as deck
    from tifft.domains import composite_fiber_fields as fields

    attach_times = []
    original = fields.refresh_composite_fiber_stiffness

    def observe_refresh(rec, **kw):
        attach_times.append(timed(ti, lambda: original(rec, **kw)))

    bridge_type = deck.SimDataBridge

    def local_bridge(**kw):
        kw["torch_device"] = arch
        kw["output_folder"] = str(work / "bridge")
        return bridge_type(**kw)

    with (
        patch.object(fields, "refresh_composite_fiber_stiffness", observe_refresh),
        patch.object(deck, "SimDataBridge", local_bridge),
    ):
        bridge, bundle, _ = deck.build_pair_bridge()
    records = [d.composite_fiber for d in deck.pair_fiber_domains(bridge)]
    if not any(r.has_coh for r in records) or not attach_times:
        raise RuntimeError("missing cohesive pair or initial refresh")
    sd = bridge._sim_data
    deck._set_uniform_strain(sd, np.diag([0.0035, 0.0015, 0.0005]))
    sd.History.fill(0)

    def snapshot():
        arrays = {}
        for i, rec in enumerate(records):
            p2 = rec.data.C_eff_p2.to_numpy()
            arrays[f"store{i}"] = p2
            arrays[f"scale_store{i}"] = abs(p2).max(axis=(1, 2))
            if rec.has_coh:
                arrays[f"acoustic{i}"] = rec.coh.acoustic_eff.to_numpy()
                C = np.array([deck._p2_to_mandel(p) for p in p2])
                N = abs(
                    np.array(
                        [deck.mandel_basis(v) for v in rec.coh.normal_unit.to_numpy()]
                    )
                )
                arrays[f"scale_acoustic{i}"] = (N.transpose(0, 2, 1) @ abs(C) @ N).max(
                    axis=(1, 2)
                )
        for idx, state in sorted(bridge._dm.fiber_families.items()):
            h = state.history.to_numpy()
            arrays[f"history{idx}"] = h
            stiffness = max(
                abs(C).max() for r in records for C in (r.C_plus6, r.C_minus6)
            )
            arrays[f"scale_history{idx}"] = np.maximum(abs(h), stiffness * 0.0035**2)
        return arrays

    history_times = []
    pair_history = fields._update_history_pair_fiber

    def observe_history(*args):
        history_times.append(timed(ti, lambda: pair_history(*args)))

    def history():
        if history_times:
            bridge.update_history_for_domain()
        else:
            with patch.object(fields, "_update_history_pair_fiber", observe_history):
                bridge.update_history_for_domain()
            if len(history_times) != len(records):
                raise RuntimeError(
                    "pair history launch count differs from attached record count"
                )

    meta = dict(
        pair_history_first_s=history_times,
        voxels=int(np.prod(bundle.coarse_shape_xyz)),
        pair_record_voxels=[r.n_voxels for r in records],
        attach_refresh_s=attach_times,
    )
    return (
        {
            "refresh": bridge.refresh_composite_fiber_stiffness,
            "history": history,
        },
        snapshot,
        meta,
    )


def svk_deck(ti, a, public, work):
    import yaml
    from tifft.Sim_managers.config.schema import SimConfig
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    demo = public / "examples/fft/demos/05_hyperelasticity_homogenization"
    raw = yaml.safe_load((demo / "config.yaml").read_text())
    source = demo / raw["microstructure"]["params"]["path"]
    if a.points == 27:
        # Preserve both phases in the tiny probe.
        with np.load(source) as fixture:
            phase = fixture["phase"][::15, ::15, ::15]
        source = work / "probe_phase.npz"
        np.savez(source, phase=phase)
        raw["grid"]["dims"] = list(phase.shape)
    nsteps = 1 + a.repeats
    raw["microstructure"]["params"]["path"] = str(source)
    raw["optimization"]["torch_device"] = a.arch
    raw["output"]["directory"] = str(work / "deck")
    raw["solver"]["time"].update(total=float(nsteps), n_steps=nsteps)
    shear = next(e for e in raw["loading"]["components"] if e["field"] == "F_xy")
    shear["value"] = dict(
        type="tabular", table=[[i + 1, 0.95 if i % 2 else 1.0] for i in range(nsteps)]
    )
    manager = UnifiedSimManager(config=SimConfig(**raw))
    execute = manager.strategy.execute
    times, counts, sums, scales = [], [], [], []

    def measured_steps():
        steps = iter(execute())
        for _ in range(nsteps):
            ti.sync()
            start = time.perf_counter()
            step = next(steps)
            ti.sync()
            times.append(time.perf_counter() - start)
            if a.arch == "cuda" and a.points != 27 and len(times) == 1:
                signal.alarm(0)
            diag = step.diagnostics["mech"]
            counts.append([diag["krylov_iterations"], diag["newton_iterations"]])
            field = manager._bridge._P.to_numpy().reshape(-1, 9)
            sums.append(field.sum(axis=0))
            scales.append(np.abs(field).sum(axis=0).max())
            yield step

    manager.strategy.execute = measured_steps
    manager.run()
    data = dict(
        first_launch_s=times[0],
        later_step_s=times[1],
        warm_median_s=statistics.median(times[1:]),
        warm_min_s=min(times[1:]),
        warm_max_s=max(times[1:]),
        iterations=counts,
        checksum=np.asarray(sums).tolist(),
    )
    return data, dict(checksum=np.asarray(sums), scale_checksum=np.asarray(scales))


def worker(a, public, work):
    sys.path[:0] = [
        str(p)
        for group in ("libs", "apps")
        for p in sorted((public / group).glob("*/src"))
    ]
    import ticonstit
    import taichi as ti

    if not Path(ticonstit.__file__).resolve().is_relative_to(public):
        raise RuntimeError("unexpected ticonstit tree")
    version = ti.nw.CAPABILITIES_VERSION
    result = dict(
        capabilities_version=version, engine_commit=ti._lib.core.get_commit_hash()
    )
    if a.path == "native" and version < 10:
        return dict(**result, unavailable=f"capabilities {version} < 10")
    ti.init(
        arch=getattr(ti, a.arch),
        default_fp=ti.f64,
        fast_math=False,
        enable_fallback=False,
        offline_cache=a.stage != "cold",
        offline_cache_file_path=str(work / "cache"),
    )
    if ti.lang.impl.current_cfg().arch != getattr(ti, a.arch):
        raise RuntimeError("backend differs from requested architecture")
    if bool(ti.lang.impl.current_cfg().offline_cache) != (a.stage != "cold"):
        raise RuntimeError("offline cache setting differs from requested stage")
    decisions = select(ti, a.row, a.path)
    if a.row == "svk-deck":

        def deadline(*_):
            raise TimeoutError(
                "demo 05 did not reach its first completed GPU step in 600 s"
            )

        if a.arch == "cuda" and a.points != 27:
            signal.signal(signal.SIGALRM, deadline)
            signal.alarm(600)
        try:
            result["step"], arrays = svk_deck(ti, a, public, work)
        except (ModuleNotFoundError, TimeoutError) as exc:
            return dict(**result, deck_unavailable=str(exc))
        finally:
            signal.alarm(0)
    else:
        runs, snapshot, meta = (
            point(ti, a) if a.row in ROWS[:2] else fiber(ti, public, work, a.arch)
        )
        result.update(meta)
        for name, run in runs.items():
            first = timed(ti, run)
            data = dict(first_launch_s=first)
            if a.stage == "cold":
                for _ in range(a.repeats):
                    timed(ti, run)
                samples = [timed(ti, run) for _ in range(a.repeats)]
                data.update(
                    warm_median_s=statistics.median(samples),
                    warm_min_s=min(samples),
                    warm_max_s=max(samples),
                )
            result[name] = data
    if a.path != "copy":
        choices = {v for seen in decisions.values() for v in seen}
        if a.stage != "cached" and a.row.startswith("fiber-"):
            expected = {"_refresh_pair_fiber_stiffness"}
            if a.row == "fiber-acoustic":
                expected.add("_update_history_pair_fiber")
            if not expected.issubset(decisions):
                raise RuntimeError(
                    f"missing compiled fiber sites: {expected - decisions.keys()}"
                )
        if (a.stage != "cached" or choices) and choices != {a.path}:
            raise RuntimeError(f"{a.path} compiled selector decisions {decisions}")
        result["compiled_selectors"] = sorted(decisions)
        result["native_taken"] = ("native" in choices) if choices else None
        if a.stage != "seed":
            if a.row != "svk-deck":
                arrays = snapshot()
            if not all(np.isfinite(v).all() for v in arrays.values()):
                raise ValueError("nonfinite snapshot")
            np.savez(work / f"{a.path}-{a.stage}.npz", **arrays)
    if a.stage == "seed":
        cfg = ti.lang.impl.current_cfg()
        result["cache_enabled"] = bool(cfg.offline_cache)
        result["cache_path"] = str(cfg.offline_cache_file_path)
        # Program.finalize writes the compiled kernels. Do this before Python teardown.
        ti.reset()
    return result


def compare(ref, other):
    errors = {}
    with np.load(ref) as left, np.load(other) as right:
        if set(left.files) != set(right.files):
            raise ValueError("different output fields")
        for key in left.files:
            if key.startswith("scale_"):
                continue
            u, v = left[key], right[key]
            if u.shape != v.shape:
                raise ValueError(f"{key} shape mismatch")
            err = abs(u - v).reshape(len(u), -1).max(axis=1)
            scale = np.maximum(left["scale_" + key], np.finfo(np.float64).tiny)
            bound = EPS * (
                8
                if key.startswith("store")
                else 80
                if key.startswith("acoustic")
                else 512
                if key.startswith("history") or key == "checksum"
                else 18
            )
            errors[key] = dict(max_rel_diff=float(np.max(err / scale)), bound=bound)
    return errors


def case(a, public):
    rev = subprocess.run(
        ["git", "-C", str(public), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    result = dict(
        row=a.row,
        arch=a.arch,
        points=a.points,
        process=a.process,
        dtype="f64",
        repeats=a.repeats,
        numerixweave_commit=rev.stdout.strip() if rev.returncode == 0 else None,
    )
    paths = ["reference", "native"] + (["copy"] if a.row in ROWS[:2] else [])
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        for path in paths:
            work = root / path
            work.mkdir()
            env = dict(
                os.environ,
                TMPDIR=str(work),
                XDG_CACHE_HOME=str(work),
                TI_CACHE_HOME=str(work),
                MPLCONFIGDIR=str(work),
                PYTHONDONTWRITEBYTECODE="1",
                NW_PUBLIC=str(public),
            )
            for setting in CONTROLLED_TI:
                env.pop(setting, None)
            result[path] = {}
            for stage in ["cold"] if a.probe else ["cold", "seed", "cached"]:
                cmd = [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    a.arch,
                    "--row",
                    a.row,
                    "--points",
                    str(a.points),
                    "--repeats",
                    str(a.repeats),
                    "--path",
                    path,
                    "--stage",
                    stage,
                ]
                proc = subprocess.run(
                    cmd,
                    cwd=work,
                    env=env,
                    stdout=subprocess.PIPE,
                    text=True,
                )
                lines = proc.stdout.strip().splitlines()
                if proc.returncode:
                    reason = f"worker exited with status {proc.returncode}"
                    if lines:
                        try:
                            reason = json.loads(lines[-1])["error"]
                        except (ValueError, KeyError, TypeError):
                            pass
                    if stage != "cold":
                        result[path]["cached"] = dict(
                            available=False, reason=f"{stage}: {reason}"
                        )
                    result["error"] = f"{path}/{stage}: {reason}"
                    break
                data = json.loads(lines[-1])
                if "deck_unavailable" in data:
                    if stage == "cold":
                        return dict(**result, omitted=data["deck_unavailable"])
                    result[path]["cached"] = dict(
                        available=False, reason=data["deck_unavailable"]
                    )
                    break
                if "unavailable" in data:
                    result.setdefault("error", f"{path}: {data['unavailable']}")
                    result[path] = data
                    break
                if stage == "seed":
                    if not any(
                        p.stat().st_size for p in (work / "cache").rglob("*.tic")
                    ):
                        result[path]["cached"] = dict(
                            available=False,
                            reason="Seed worker finalized without a nonempty .tic in its assigned cache directory",
                            cache_enabled=data["cache_enabled"],
                            configured_path=data["cache_path"],
                            expected_path=str(work / "cache"),
                        )
                        break
                else:
                    result[path][stage] = data
        if all("cold" in result[path] for path in ("reference", "native")):
            reference = root / "reference" / "reference-cold.npz"
            comparisons = {
                "cold": compare(reference, root / "native" / "native-cold.npz")
            }
            for path, label in (
                ("reference", "reference_cached"),
                ("native", "cached"),
            ):
                cached = result[path].get("cached")
                if cached and cached.get("available", True):
                    comparisons[label] = compare(
                        reference, root / path / f"{path}-cached.npz"
                    )
            if a.row == "svk-deck":
                counts = result["reference"]["cold"]["step"]["iterations"]
                result["iterations_equal"] = all(
                    result[path][stage]["step"]["iterations"] == counts
                    for path in paths
                    for stage in result[path]
                    if "step" in result[path][stage]
                )
            values = [e for fields in comparisons.values() for e in fields.values()]
            worst = max(values, key=lambda v: v["max_rel_diff"])
            result.update(
                worst,
                comparisons=comparisons,
                numerical_pass=all(v["max_rel_diff"] <= v["bound"] for v in values),
                native_taken=result["native"]["cold"]["native_taken"],
            )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arch", nargs="?", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--row", choices=ROWS)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--points", type=int)
    p.add_argument("--repeats", type=int)
    p.add_argument("--process", type=int, default=0, choices=range(3))
    p.add_argument("--path", choices=("reference", "native", "copy"))
    p.add_argument("--stage", choices=("cold", "seed", "cached"), default="cold")
    a = p.parse_args()
    if a.path:
        try:
            with redirect_stdout(sys.stderr):
                result = worker(
                    a, Path(os.environ["NW_PUBLIC"]).resolve(strict=True), Path.cwd()
                )
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(json.dumps(dict(error=f"{type(exc).__name__}: {exc}")))
            sys.exit(1)
        print(json.dumps(result, allow_nan=False))
        return
    if not a.probe and not a.row:
        p.error("--row or --probe required")
    rows = [a.row] if a.row else ROWS
    failed = False
    for row in rows:
        args = argparse.Namespace(**vars(a))
        args.row = row
        args.points = (a.points or (4 if a.probe else 65536)) if row in ROWS[:2] else 18
        if row == "svk-deck":
            args.points = 27 if a.probe else 31**3
        args.repeats = a.repeats or (1 if a.probe else 200 if row in ROWS[:2] else 20)
        try:
            record = case(args, Path(os.environ["NW_PUBLIC"]).resolve(strict=True))
            if (a.probe or "omitted" not in record) and not record.get(
                "numerical_pass"
            ):
                record.setdefault("error", "Numerical comparison failed or unavailable")
            if not record.get("iterations_equal", True):
                record.setdefault("error", "Iteration counts differ")
            failed |= "error" in record
        except Exception as exc:
            record = dict(
                row=row,
                arch=a.arch,
                process=a.process,
                points=args.points,
                error=str(exc),
            )
            failed = True
        print(json.dumps(record, allow_nan=False), flush=True)
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
