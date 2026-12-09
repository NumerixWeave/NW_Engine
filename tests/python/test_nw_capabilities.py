# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw capability description used by code that also runs on upstream Taichi."""

import taichi as ti


def test_capability_description():
    caps = ti.nw.capabilities()
    assert caps["version"] == ti.nw.CAPABILITIES_VERSION == 20
    assert caps["operations"]["solvers.lu_solve"]["scaled"] == (True, False)
    assert "cuda_stream" in ti.nw.__all__
    assert caps["operations"]["runtime.cuda_stream"] == {
        "kind": "runtime",
        "dtypes": (),
        "archs": ("cuda",),
        "stream": "legacy_default",
        "deferred_launches": False,
        "derivative": False,
    }
    assert caps["abi"] >= 1
    assert caps["native_identity"] == ti.nw.native_identity()
    transform = caps["operations"]["tensors.tensor4_transform"]
    assert transform["kind"] == "native"
    assert set(transform["archs"]) == {"x64", "arm64", "cuda"}
    assert set(transform["representations"]) == {"full", "mandel"}
    assert transform["derivative"] is False
    add = caps["operations"]["tensors.tensor4_transform_add"]
    assert add["kind"] == "native"
    assert set(add["archs"]) == {"x64", "arm64", "cuda"}
    assert set(add["dtypes"]) == {"f32", "f64"}
    assert add["representations"] == ("mandel",)
    assert add["derivative"] is False
    mode2 = caps["operations"]["tensors.tensor4_mode2"]
    # A local helper whose native= keyword selects a native body on the
    # backends of "native_archs"; readers that ignore the extra keys see the
    # same entry as version 10.
    assert mode2 == {
        "kind": "local",
        "dtypes": ("f32", "f64"),
        "archs": None,
        "derivative": False,
        "native": (False, True),
        "native_archs": transform["archs"],
    }
    # One local entry per inline tensor helper of _TENSOR_HELPERS; the storage
    # types, identity_t4, identity_mandel, sym_projector_t4 and the ti.func
    # conversions (mandel_to_t4 and the like) have none.
    helpers = {
        "tensor4_apply",
        "tensor4_apply_left",
        "tensor4_compose",
        "dyad",
        "dyad_mandel",
        "vol_projector_mandel",
        "dev_projector_mandel",
        "acoustic",
        "tensor4_mode",
        "voigt_to_mandel",
        "mandel_to_voigt",
        "voigt_gamma_to_mandel",
        "mandel_to_voigt_gamma",
        "tensorial_to_mandel",
        "mandel_to_tensorial",
        "engineering_to_mandel",
        "mandel_to_engineering",
        "flat81_to_t4",
        "t4_to_flat81",
        "principal_invariants",
        "deviatoric_invariants",
        "lode_angle",
        "mandel_to_full_map",
        "full_to_mandel_map",
        "t4_to_mandel_full",
        "mandel_full_to_t4",
        "t4_to_full_mandel",
        "full_mandel_to_t4",
        "mandel_to_mandel_full",
        "mandel_full_to_mandel",
        "mandel_to_full_mandel",
        "full_mandel_to_mandel",
    }
    tensor_names = {name[len("tensors.") :] for name in caps["operations"] if name.startswith("tensors.")}
    assert tensor_names == helpers | {"tensor4_transform", "tensor4_transform_add", "tensor4_mode2"}
    assert helpers | {"tensor4_mode2"} <= set(ti.nw.tensors.__all__)
    for name in helpers:
        assert caps["operations"]["tensors." + name] == {
            "kind": "local",
            "dtypes": ("f32", "f64"),
            "archs": None,
            "derivative": False,
        }
    for name in ("_compensated.kahan_step", "_compensated.neumaier_step"):
        step = caps["operations"][name]
        assert step["kind"] == "native"
        assert set(step["archs"]) == {"x64", "arm64", "cuda"}
        assert set(step["dtypes"]) == {"f32", "f64"}
        assert step["derivative"] is False
    for name in ("linalg.axpy", "linalg.dot_into"):
        assert caps["operations"][name]["kind"] == "field"
        assert caps["operations"][name]["archs"] is None
    assert caps["operations"]["linalg.dot_into"]["reduction_modes"] == ("atomic", "kahan", "neumaier")
    mode_archs = caps["operations"]["linalg.dot_into"]["reduction_mode_archs"]
    assert set(mode_archs) == {"atomic", "kahan", "neumaier"}
    assert mode_archs["atomic"] is None
    assert set(mode_archs["kahan"]) == set(mode_archs["neumaier"]) == {"x64", "arm64", "cuda"}
    assert "reduction_modes" not in caps["operations"]["linalg.axpy"]
    assert "reduction_mode_archs" not in caps["operations"]["linalg.axpy"]
    # One entry per public linalg operation, matvec one per matrix format;
    # the sums have reduction modes.
    names = {name[len("linalg.") :] for name in caps["operations"] if name.startswith("linalg.")}
    not_operations = {"FieldDescriptor", "FieldLayoutError", "describe", "CSRMatrix", "BSR3Matrix", "matvec"}
    assert names == set(ti.nw.linalg.__all__) - not_operations | {"csr_matvec", "bsr3_matvec"}
    sums = {
        "dot_into",
        "norm_sq_into",
        "norm_into",
        "multi_dot_into",
        "update_x_r_and_norm_sq_into",
        "mul_and_dot_into",
    }
    scalar_only = {"csr_matvec", "triangular_solve_field", "sym_eigvals_field", "sym_lstsq_field"}
    native_fields = {"sym_eigvals_field", "sym_lstsq_field"}
    for name in names:
        entry = caps["operations"]["linalg." + name]
        assert entry["kind"] == "field" and entry["derivative"] is False
        if name in native_fields:
            assert set(entry["archs"]) == {"x64", "arm64", "cuda"}
        else:
            assert entry["archs"] is None
        assert set(entry["dtypes"]) == {"f32", "f64"}
        assert entry["layouts"] == (("scalar",) if name in scalar_only else ("scalar", "aos", "soa"))
        if name in sums:
            assert entry["reduction_modes"] == ("atomic", "kahan", "neumaier")
            assert entry["reduction_mode_archs"] == mode_archs
        else:
            assert "reduction_modes" not in entry and "reduction_mode_archs" not in entry
        assert list(entry) == list(caps["operations"]["linalg.dot_into" if name in sums else "linalg.axpy"])
    # One entry per public solver operation; all but the Givens rotation are
    # native.
    solver_names = {name[len("solvers.") :] for name in caps["operations"] if name.startswith("solvers.")}
    solver_operations = {name for name in ti.nw.solvers.__all__ if name[0].islower()}
    assert solver_names == solver_operations
    for name in solver_names:
        entry = caps["operations"]["solvers." + name]
        assert set(entry["dtypes"]) == {"f32", "f64"}
        assert entry["derivative"] is False
        if name == "givens_rotation":
            assert entry["kind"] == "local" and entry["archs"] is None
        else:
            assert entry["kind"] == "native"
            assert set(entry["archs"]) == {"x64", "arm64", "cuda"}
    # One local entry per spectral operation; the operations that take the
    # matrix list their methods.
    spectral_names = {name[len("spectral.") :] for name in caps["operations"] if name.startswith("spectral.")}
    with_methods = {"sym_eig3", "sym_eigvals3", "principal_values", "sym_expm"}
    of_decomposition = {
        "eig3_reconstruct",
        "eig3_apply",
        "spd_log",
        "sym_exp",
        "sym_sqrt",
        "sym_invsqrt",
        "spectral_energies",
        "positive_part",
        "eig3_divided_differences",
        "eig3_derivative_apply",
        "eig3_derivative_full",
        "dlog_apply",
        "dlog_full",
        "dexp_apply",
        "dexp_full",
        "dsqrt_apply",
        "dsqrt_full",
        "positive_part_tangent_apply",
        "positive_part_tangent_full",
        "dominant_projector",
    }
    # Polar decomposition and SVD: their method keyword selects the polar iteration.
    with_polar_methods = {"polar3", "svd3"}
    # Operations on a matrix or a vector without a method keyword.
    without_methods = {
        "sym_eigvals3_scaled_jacobi",
        "eig3_min_normalized_gap",
        "skew_exp",
        "polar3_rotation_jvp",
    }
    assert spectral_names == with_methods | with_polar_methods | of_decomposition | without_methods
    assert spectral_names <= set(ti.nw.spectral.__all__)
    local = {"kind": "local", "dtypes": ("f32", "f64"), "archs": None, "derivative": False}
    for name in with_methods:
        assert caps["operations"]["spectral." + name] == {
            **local,
            "methods": ("closed_form", "jacobi", "hybrid", "closed_form_tight"),
            "default_method": "closed_form_tight",
        }
    for name in with_polar_methods:
        assert caps["operations"]["spectral." + name] == {
            **local,
            "methods": ("newton", "qdwh"),
            "default_method": "newton",
        }
    for name in of_decomposition | without_methods:
        assert caps["operations"]["spectral." + name] == local
    # A returned description is a copy.
    caps["operations"].clear()
    assert ti.nw.capabilities()["operations"]


def test_supports():
    assert ti.nw.supports("runtime.cuda_stream", arch=ti.cuda)
    assert ti.nw.supports("runtime.cuda_stream", arch="cuda")
    assert not ti.nw.supports("runtime.cuda_stream", arch=ti.cpu)
    assert not ti.nw.supports("runtime.cuda_stream", arch=ti.cuda, dtype=ti.f64)
    assert ti.nw.supports("tensors.tensor4_transform", dtype=ti.f64, arch=ti.cuda, representation="mandel")
    assert ti.nw.supports("tensors.tensor4_transform", dtype="f32", arch="arm64")
    assert ti.nw.supports("tensors.tensor4_transform", arch=ti.cpu)
    assert not ti.nw.supports("tensors.tensor4_transform", arch=ti.vulkan)
    assert not ti.nw.supports("tensors.tensor4_transform", dtype=ti.i32)
    assert not ti.nw.supports("tensors.tensor4_transform", representation="voigt")
    assert ti.nw.supports("tensors.tensor4_transform_add", dtype=ti.f32, arch=ti.cuda, representation="mandel")
    assert ti.nw.supports("tensors.tensor4_transform_add", dtype="f64", arch="x64")
    assert not ti.nw.supports("tensors.tensor4_transform_add", representation="full")
    assert not ti.nw.supports("tensors.tensor4_transform_add", arch=ti.vulkan)
    assert ti.nw.supports("tensors.tensor4_mode2", dtype=ti.f64, arch=ti.cuda)
    assert ti.nw.supports("tensors.tensor4_mode2", dtype="f32", arch=ti.vulkan)
    assert not ti.nw.supports("tensors.tensor4_mode2", representation="full")
    assert ti.nw.supports("linalg.axpy", arch=ti.vulkan, layout="soa", dtype=ti.f32)
    assert not ti.nw.supports("linalg.axpy", layout="pointer")
    assert ti.nw.supports("solvers.lu_factor", dtype=ti.f64, arch=ti.cuda)
    assert not ti.nw.supports("solvers.lu_factor", arch=ti.vulkan)
    assert ti.nw.supports("solvers.givens_rotation", dtype="f32", arch=ti.vulkan)
    assert ti.nw.supports("tensors.tensor4_apply", dtype=ti.f64, arch=ti.vulkan)
    assert ti.nw.supports("tensors.voigt_gamma_to_mandel", dtype="f32", arch=ti.cuda)
    assert not ti.nw.supports("tensors.tensor4_apply", dtype=ti.i32)
    assert not ti.nw.supports("tensors.tensor4_apply", representation="mandel")
    assert not ti.nw.supports("tensors.mandel_to_t4")
    assert ti.nw.supports("linalg.triangular_solve_field", arch=ti.vulkan, layout="scalar")
    assert not ti.nw.supports("linalg.triangular_solve_field", layout="aos")
    assert ti.nw.supports("linalg.sym_lstsq_field", dtype=ti.f64, arch="arm64", layout="scalar")
    assert not ti.nw.supports("linalg.sym_eigvals_field", arch=ti.vulkan)
    assert not ti.nw.supports("solvers.lu_factor_equilibrated")
    assert ti.nw.supports("_compensated.neumaier_step", dtype=ti.f32, arch=ti.cuda)
    assert not ti.nw.supports("_compensated.kahan_step", arch=ti.vulkan)
    for mode in ("atomic", "kahan", "neumaier"):
        assert ti.nw.supports("linalg.dot_into", reduction_mode=mode, dtype=ti.f32, arch=ti.cuda)
        assert ti.nw.supports("linalg.dot_into", reduction_mode=mode, dtype="f64", arch="arm64")
    assert not ti.nw.supports("linalg.dot_into", reduction_mode="pairwise")
    assert not ti.nw.supports("linalg.dot_into", reduction_mode="kahan", dtype=ti.f16)
    assert not ti.nw.supports("linalg.axpy", reduction_mode="kahan")
    assert ti.nw.supports("linalg.multi_dot_into", reduction_mode="neumaier", dtype=ti.f64, arch=ti.cuda)
    assert not ti.nw.supports("linalg.mul_and_dot_into", reduction_mode="kahan", arch=ti.vulkan)
    assert ti.nw.supports("linalg.check_finite_into", layout="soa", dtype="f32")
    assert not ti.nw.supports("linalg.max_abs_into", reduction_mode="atomic")
    assert ti.nw.supports("linalg.csr_matvec", dtype=ti.f64, arch=ti.cuda, layout="scalar")
    assert not ti.nw.supports("linalg.csr_matvec", layout="aos")
    assert ti.nw.supports("linalg.bsr3_matvec", dtype="f32", layout="soa")
    assert not ti.nw.supports("linalg.bsr3_matvec", reduction_mode="kahan")
    assert not ti.nw.supports("linalg.matvec")
    assert ti.nw.supports("spectral.sym_eig3", dtype=ti.f64, arch=ti.cuda)
    assert ti.nw.supports("spectral.sym_eigvals3", dtype="f32", arch=ti.vulkan)
    assert ti.nw.supports("spectral.eig3_reconstruct", dtype=ti.f64, arch=ti.cpu)
    assert not ti.nw.supports("spectral.sym_eig3", dtype=ti.i32)
    assert ti.nw.supports("spectral.spd_log", dtype="f32", arch=ti.cuda)
    assert ti.nw.supports("spectral.principal_values", dtype=ti.f64, arch=ti.vulkan)
    assert ti.nw.supports("spectral.dlog_full", dtype=ti.f64, arch=ti.cuda)
    assert ti.nw.supports("spectral.positive_part_tangent_apply", dtype="f32", arch=ti.vulkan)
    assert not ti.nw.supports("spectral.dlog_full", dtype=ti.i32)
    assert ti.nw.supports("spectral.polar3", dtype=ti.f64, arch=ti.cuda)
    assert ti.nw.supports("spectral.svd3", dtype="f32", arch=ti.vulkan)
    assert ti.nw.supports("spectral.sym_expm", dtype=ti.f64, arch=ti.cpu)
    assert not ti.nw.supports("spectral.skew_exp", dtype=ti.i32)
    assert not ti.nw.supports("spectral.sym_pow")
    assert not ti.nw.supports("spectral.eig3_projectors")


def test_supports_compensated_dot_into_only_on_native_backends():
    # The compensated modes call the native steps; "atomic" runs everywhere.
    for arch in (ti.cpu, "x64", "arm64", ti.cuda):
        for mode in ("atomic", "kahan", "neumaier"):
            assert ti.nw.supports("linalg.dot_into", reduction_mode=mode, arch=arch)
    for arch in (ti.vulkan, ti.metal, ti.opengl, ti.gles, ti.dx11, ti.amdgpu, "vulkan"):
        assert ti.nw.supports("linalg.dot_into", reduction_mode="atomic", arch=arch)
        assert ti.nw.supports("linalg.dot_into", arch=arch)
        for mode in ("kahan", "neumaier"):
            assert not ti.nw.supports("linalg.dot_into", reduction_mode=mode, arch=arch)
            assert not ti.nw.supports("linalg.dot_into", reduction_mode=mode, dtype=ti.f32, arch=arch)
    # Without a backend the question is whether the mode exists at all.
    assert ti.nw.supports("linalg.dot_into", reduction_mode="kahan")


def test_upstream_namespaces_are_unchanged():
    assert not hasattr(ti.math, "tensor4_transform")
    assert not hasattr(ti.math, "tensor4_transform_add")
    assert not hasattr(ti.linalg, "axpy")
    assert ti.__version__ == (1, 7, 4)
