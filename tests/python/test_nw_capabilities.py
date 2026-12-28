# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""ti.nw capability description used by code that also runs on upstream Taichi."""

import inspect

import pytest

import taichi as ti

# Every operation of CAPABILITIES_VERSION 20, the last version without tiers.
# Each stays "stable".
_VERSION_20_OPERATIONS = (
    ("runtime.cuda_stream", "_compensated.kahan_step", "_compensated.neumaier_step")
    + tuple(
        "tensors." + name
        for name in (
            "tensor4_transform",
            "tensor4_transform_add",
            "tensor4_mode2",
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
        )
    )
    + tuple(
        "spectral." + name
        for name in (
            "sym_eig3",
            "sym_eigvals3",
            "principal_values",
            "sym_expm",
            "polar3",
            "svd3",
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
            "sym_eigvals3_scaled_jacobi",
            "eig3_min_normalized_gap",
            "skew_exp",
            "polar3_rotation_jvp",
        )
    )
    + tuple(
        "linalg." + name
        for name in (
            "copy",
            "fill",
            "scale",
            "axpy",
            "axpby",
            "dot_into",
            "norm_sq_into",
            "norm_into",
            "max_abs_into",
            "check_finite_into",
            "multi_dot_into",
            "update_x_r_and_norm_sq_into",
            "mul_and_dot_into",
            "csr_matvec",
            "bsr3_matvec",
            "triangular_solve_field",
            "sym_eigvals_field",
            "sym_lstsq_field",
        )
    )
    + tuple(
        "solvers." + name
        for name in (
            "lu_factor",
            "lu_solve",
            "triangular_solve",
            "cholesky_factor",
            "cholesky_solve",
            "sym_eigvals",
            "sym_lstsq",
            "givens_rotation",
        )
    )
)

# Fourth-order constants and Mandel conversions with an entry from version 22.
_TENSOR_CONVERSIONS = (
    "identity_t4",
    "sym_projector_t4",
    "t4_minor_projection_to_mandel",
    "mandel_to_t4",
    "sym_part_to_mandel",
    "mandel_to_matrix",
    "matrix_to_mandel",
)

# Callables exported by ti.nw.tensors that have no capability entry, each with
# the reason. Every other exported callable has a "tensors.<name>" entry.
_UNGATED_TENSOR_EXPORTS = {
    "TensorStorageType": "class of the storage types, not an operation",
    "T4": "storage type constructor",
    "T4_9": "storage type constructor",
    "T4_6": "storage type constructor",
    "SymT2": "storage type constructor",
    "T4_6x9": "storage type constructor",
    "T4_9x6": "storage type constructor",
    "pair_index": "Python index arithmetic 3i + j, no Taichi code",
    "t4_get": "component read C[3i + j, 3k + l], a subscript of T4 storage",
    "identity_mandel": "6x6 identity constant; exported without a capability entry",
    "t4_to_mandel": "checked T4-to-Mandel conversion; exported without a capability entry",
}


def _stable_names(operations, namespace):
    """Names of the stable operations of ``namespace``, without its prefix."""
    prefix = namespace + "."
    return {
        name[len(prefix) :]
        for name, entry in operations.items()
        if name.startswith(prefix) and entry["tier"] == "stable"
    }


def _provisional_names(operations, namespace):
    """Names of the provisional operations of ``namespace``, without its prefix."""
    prefix = namespace + "."
    return {
        name[len(prefix) :]
        for name, entry in operations.items()
        if name.startswith(prefix) and entry["tier"] == "provisional"
    }


def test_capability_description():
    caps = ti.nw.capabilities()
    assert caps["version"] == ti.nw.CAPABILITIES_VERSION == 86
    for name in (
        "admissible_rank1_jump",
        "green_strain",
        "hw_increment",
        "hw_increment_velocity",
        "hw_pk1_jvp",
        "hw_pk1_tangent",
        "pk1_to_pk2_pullback",
        "pk2_to_pk1_tangent",
        "spatial_pullback_jvp",
        "spatial_to_pk2",
    ):
        entry = caps["operations"]["kinematics." + name]
        assert entry["tier"] == "provisional" and entry["kind"] == "local"
        assert entry["dtypes"] == ("f32", "f64") and not entry["derivative"]
        if name == "spatial_pullback_jvp":
            assert set(entry["archs"]) == {"arm64", "x64", "cuda"}
        else:
            assert entry["archs"] is None
        # Version 63: native=True of pk1_to_pk2_pullback asks for the native body;
        # version 64 adds "auto"; versions 72 and 76 add the keyword to the others.
        assert entry["native"] == (False, True, "auto")
        assert set(entry["native_archs"]) == {"arm64", "x64", "cuda"}
        assert entry.get("native_nodes") == ((4, 8, 10, 20) if name == "hw_increment_velocity" else None)
        # Version 78.
        assert entry.get("storages") == (("flat81", "t4") if name in ("hw_pk1_tangent", "pk2_to_pk1_tangent") else None)
    # Version 72: these provisional tensor operations take native=.
    for name in ("cofactor", "congruence", "low_rank_update_apply", "sym_outer", "two_point_tangent_apply",
                 "two_point_tangent_apply_isotropic"):
        entry = caps["operations"]["tensors." + name]
        assert entry["tier"] == "provisional" and entry["archs"] is None
        assert entry["native"] == (False, True, "auto")
        assert set(entry["native_archs"]) == {"arm64", "x64", "cuda"}
    for name in ("weighted_simplex_project", "min_curvature_dir", "local_trust_minimize", "local_newton_tangent"):
        entry = caps["operations"]["solvers." + name]
        assert entry["tier"] == "provisional" and entry["kind"] == "local"
        assert set(entry["archs"]) == {"arm64", "x64", "cuda"}
        assert entry["dtypes"] == ("f32", "f64") and not entry["derivative"]
    assert caps["operations"]["solvers.lu_solve"]["scaled"] == (True, False)
    newton = caps["operations"]["solvers.local_newton"]
    assert newton["linear_solves"] == ("pivoted", "direct", "row_scaled")
    assert newton["default_linear_solve"] == "pivoted"
    assert "cuda_stream" in ti.nw.__all__
    assert caps["operations"]["runtime.cuda_stream"] == {
        "kind": "runtime",
        "dtypes": (),
        "archs": ("cuda",),
        "stream": "legacy_default",
        "deferred_launches": False,
        "derivative": False,
        "tier": "stable",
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
        "tier": "stable",
    }
    # One local entry per inline tensor helper of _TENSOR_HELPERS and per
    # constant or Mandel conversion of _TENSOR_CONVERSIONS. Exports without an
    # entry are listed in _UNGATED_TENSOR_EXPORTS.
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
    } | set(_TENSOR_CONVERSIONS)
    tensor_names = _stable_names(caps["operations"], "tensors")
    assert tensor_names == helpers | {"tensor4_transform", "tensor4_transform_add", "tensor4_mode2"}
    assert tensor_names <= set(ti.nw.tensors.__all__)
    # Version 66: six helpers take native=, a native body on the backends of "native_archs".
    # Version 75: tensor4_apply_left as well.
    with_native = {"tensor4_apply", "tensor4_compose", "tensor4_mode", "acoustic", "voigt_to_mandel", "mandel_to_voigt",
                   "tensor4_apply_left"}
    for name in helpers:
        keywords = {}
        if name in with_native:
            keywords = {"native": (False, True, "auto"), "native_archs": ("x64", "arm64", "cuda")}
        assert caps["operations"]["tensors." + name] == {
            "kind": "local",
            "dtypes": ("f32", "f64"),
            "archs": None,
            "derivative": False,
            "tier": "stable",
            **keywords,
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
    # the sums have reduction modes. Provisional operations are checked by
    # their own tests.
    names = _stable_names(caps["operations"], "linalg")
    not_operations = {"lane_identity", "FieldDescriptor", "FieldLayoutError", "describe", "CSRMatrix", "BSR3Matrix", "matvec"}
    provisional = _provisional_names(caps["operations"], "linalg")
    assert provisional == {"add_abs", "box_natural_map_into", "clamp_upper", "elementwise_max", "fold_ranks_into", "lincomb",
                           "reduce_lanes_into", "status_stats_into"}
    assert names == set(ti.nw.linalg.__all__) - not_operations - provisional | {"csr_matvec", "bsr3_matvec"}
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
    # One entry per public stable solver operation; all but the Givens
    # rotation are native.
    solver_names = _stable_names(caps["operations"], "solvers")
    provisional = _provisional_names(caps["operations"], "solvers")
    solver_operations = {name for name in ti.nw.solvers.__all__ if name[0].islower()} - provisional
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
    spectral_names = _stable_names(caps["operations"], "spectral")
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
    local = {"kind": "local", "dtypes": ("f32", "f64"), "archs": None, "derivative": False, "tier": "stable"}
    native = {"native": (False, True, "auto"), "native_archs": ("x64", "arm64", "cuda")}
    # Version 75: the eigenvalue functions take native= with every method.
    native_with_methods = {"sym_eig3", "sym_eigvals3", "principal_values", "sym_expm"}
    for name in with_methods:
        assert caps["operations"]["spectral." + name] == {
            **local,
            "methods": ("closed_form", "jacobi", "hybrid", "closed_form_tight"),
            "default_method": "closed_form_tight",
            **(native if name in native_with_methods else {}),
        }
    for name in with_polar_methods:
        assert caps["operations"]["spectral." + name] == {
            **local,
            "methods": ("newton", "qdwh", "jacobi"),
            "default_method": "jacobi",
            # Version 75: native= with the Newton method.
            **native,
            "native_methods": ("newton", "jacobi"),
        }
    # Version 70: five operations take native=, a native body on the backends of "native_archs".
    # Version 75: twelve more, derivatives of spectral functions and of the polar rotation, the
    # exponential of a decomposition with its derivative and the exponential of a skew matrix.
    with_native = {"sym_eigvals3_scaled_jacobi", "spd_log", "dlog_full", "sym_invsqrt", "positive_part",
                   "dsqrt_full", "dsqrt_apply", "dlog_apply", "positive_part_tangent_full",
                   "positive_part_tangent_apply", "eig3_derivative_full", "eig3_derivative_apply",
                   "polar3_rotation_jvp", "sym_exp", "dexp_full", "dexp_apply", "skew_exp"}
    for name in of_decomposition | without_methods:
        keywords = {}
        if name in with_native:
            keywords = {"native": (False, True, "auto"), "native_archs": ("x64", "arm64", "cuda")}
        assert caps["operations"]["spectral." + name] == {**local, **keywords}
    # A returned description is a copy.
    caps["operations"].clear()
    assert ti.nw.capabilities()["operations"]


@pytest.mark.parametrize(
    "name", ["spgemm_values_into", "csr_to_bsr_values_into", "assemble_csr_values_into", "symmetric_average_into"]
)
def test_sparse_fill(name):
    key = "sparse." + name
    assert ti.nw.capabilities()["operations"][key] == {
        "kind": "runtime",
        "dtypes": ("f32", "f64"),
        "archs": ("x64", "arm64", "cuda"),
        "derivative": False,
        "tier": "provisional",
    }
    assert ti.nw.supports(key, arch=ti.cpu, dtype=ti.f32)
    assert ti.nw.supports(key, arch=ti.cuda, dtype=ti.f64)
    assert not ti.nw.supports(key, arch=ti.vulkan)
    assert not ti.nw.supports(key, dtype=ti.i32)


@pytest.mark.parametrize("name", ["corner_dilatational_length", "face_mass_apply",
                                  "element_matrix_apply", "scalar_diffusion_row", "scalar_mass_row"])
def test_pullback_capabilities(name):
    entry = ti.nw.capabilities()["operations"]["elements." + name]
    assert entry == {"kind": "local", "dtypes": ("f32", "f64"), "archs": None,
                     "derivative": False, "tier": "provisional"}


@pytest.mark.parametrize("name", ["derivative_symbol", "diffusion_row", "gradient_mode", "gradient_adjoint_mode",
                                  "project_gradient_mode", "project_sym_gradient_mode", "isotropic_green_mode"])
def test_grid_operation_capabilities(name):
    key = "grid." + name
    # Version 71: every operation of a cell or a bin but the symbol takes native=.
    native = {} if name == "derivative_symbol" else {
        "native": (False, True, "auto"), "native_archs": ("x64", "arm64", "cuda")}
    assert ti.nw.capabilities()["operations"][key] == {
        "kind": "local", "dtypes": ("f32", "f64"), "archs": None, "derivative": False, "tier": "provisional", **native}
    parameters = inspect.signature(getattr(ti.nw.grid, name)).parameters
    assert ("native" in parameters) == bool(native)
    assert not native or parameters["native"].default is False
    assert ti.nw.supports(key, arch=ti.cuda, dtype=ti.f32)
    assert not ti.nw.supports(key, dtype=ti.i32)


@pytest.mark.parametrize("key", ["grid.compact_diffusion_into", "linalg.box_natural_map_into"])
def test_scalar_field_capabilities(key):
    assert ti.nw.capabilities()["operations"][key] == {
        "kind": "field", "dtypes": ("f32", "f64"), "archs": ("x64", "arm64", "cuda"), "derivative": False,
        "layouts": ("scalar",), "tier": "provisional"}
    assert ti.nw.supports(key, arch=ti.cuda, dtype=ti.f32)
    assert not ti.nw.supports(key, dtype=ti.i32)


@pytest.mark.parametrize("name, operations", [
    ("stiffness_block", ("stiffness_block",)),
    ("stiffness_block_accumulate", ("stiffness_block_accumulate",)),
    ("geometric_stiffness_block", ("geometric_stiffness_block",)),
    ("stiffness_column", ("stiffness_column", "stiffness_block_from_column",
                          "stiffness_block_accumulate_from_column")),
    ("pk1_stiffness_block", ("pk1_stiffness_block", "pk1_stiffness_block_accumulate", "pk1_stiffness_column",
                             "pk1_stiffness_block_from_column", "pk1_stiffness_block_accumulate_from_column")),
])
def test_stiffness_families_with_native_bodies(name, operations):
    key = "elements." + name
    assert ti.nw.capabilities()["operations"][key] == {
        "kind": "local", "dtypes": ("f32", "f64"), "archs": None, "derivative": False, "tier": "provisional",
        "native": (False, True, "auto"), "native_archs": ("x64", "arm64", "cuda"), "native_operations": operations}
    for operation in operations:
        assert inspect.signature(getattr(ti.nw.elements, operation)).parameters["native"].default is False
    assert ti.nw.supports(key, arch=ti.vulkan)


@pytest.mark.parametrize("name", ["element_gather_grad", "element_pullback_grad", "element_force_accumulate",
                                  "element_pullback_force", "isoparametric_map", "element_pullback_map",
                                  "element_cfl_length", "fbar_dilatation"])
def test_nodal_operations_with_native_bodies(name):
    assert ti.nw.capabilities()["operations"]["elements." + name] == {
        "kind": "local", "dtypes": ("f32", "f64"), "archs": None, "derivative": False, "tier": "provisional",
        "native": (False, True, "auto"), "native_archs": ("x64", "arm64", "cuda"), "native_nodes": (4, 8, 10, 20)}
    assert inspect.signature(getattr(ti.nw.elements, name)).parameters["native"].default is False


@pytest.mark.parametrize("name, nodes", [
    ("surface_frame", (3, 4, 6, 8)), ("face_local_jump", (3, 4, 6, 8)), ("face_tangent_action", (3, 4, 6, 8)),
    ("scalar_mass_block", (4, 8, 10, 20)), ("scalar_diffusion_block", (4, 8, 10, 20)),
])
def test_face_and_scalar_operations_with_native_bodies(name, nodes):
    key = "elements." + name
    dim = {"native_dim": 3} if name == "scalar_diffusion_block" else {}
    assert ti.nw.capabilities()["operations"][key] == {
        "kind": "local", "dtypes": ("f32", "f64"), "archs": None, "derivative": False, "tier": "provisional",
        "native": (False, True, "auto"), "native_archs": ("x64", "arm64", "cuda"), "native_nodes": nodes, **dim}
    assert inspect.signature(getattr(ti.nw.elements, name)).parameters["native"].default is False
    assert ti.nw.supports(key, arch=ti.vulkan)


def test_stiffness_column_family_key():
    operations = ti.nw.capabilities()["operations"]
    keys = {key for key in operations if key.startswith("elements.stiffness_") and key.endswith("column")}
    assert keys == {"elements.stiffness_column"}


def test_pk1_family_key():
    operations = ti.nw.capabilities()["operations"]
    assert {key for key in operations if key.startswith("elements.pk1_stiffness")} == {"elements.pk1_stiffness_block"}


def test_direct_solver():
    key = "sparse.direct_solver"
    assert ti.nw.capabilities()["operations"][key] == {
        "kind": "runtime",
        "dtypes": ("f64",),
        "archs": ("x64", "arm64", "cuda"),
        "cuda_requires": ("cuDSS 1.0.x", "cuBLAS 13", "NVRTC 13"),
        "matrix_types": ("general", "symmetric"),
        "operands": ("scalar_ndarray", "scalar_field", "aos_vector_field", "aos_matrix_field"),
        # Version 86: host_threads= on CUDA.
        "host_threads_archs": ("cuda",),
        "host_threads_requires": ("libcudss_mtlayer_gomp.so.1", "libgomp.so.1"),
        "derivative": False,
        "tier": "provisional",
    }
    assert ti.nw.supports(key, dtype=ti.f64, arch=ti.cpu)
    assert not ti.nw.supports(key, dtype=ti.f32)
    assert ti.nw.supports(key, arch=ti.cuda)


def test_distributed_direct_solver():
    key = "sparse.direct_solver_distributed"
    entry = ti.nw.capabilities()["operations"][key]
    assert entry["comm_layers"] == ("nccl", "openmpi")
    assert entry["phases"] == ("analyse", "factorise", "refactorise", "solve")
    # Several processes reject host_threads=.
    assert not any(name.startswith("host_threads") for name in entry)
    assert ti.nw.supports(key, arch=ti.cuda, dtype=ti.f64)
    assert not ti.nw.supports(key, arch=ti.cpu)


def test_operation_tiers():
    operations = ti.nw.capabilities()["operations"]
    for name, entry in operations.items():
        assert entry["tier"] in ("stable", "provisional"), name
        assert list(entry)[-1] == "tier", name
    for name in _VERSION_20_OPERATIONS:
        assert operations[name]["tier"] == "stable", name
    # A provisional operation of a continuum-mechanics module is exported by it.
    for namespace in ("kinematics", "elements", "grid", "sparse"):
        module = getattr(ti.nw, namespace)
        names = _provisional_names(operations, namespace) | _stable_names(operations, namespace)
        if namespace == "sparse" and "direct_solver" in names:
            names.remove("direct_solver_distributed")
            names.remove("direct_solver")
            names.add("DirectSolver")
        assert names <= set(module.__all__)


def test_operation_table_blocks():
    # The description is the stable block and the provisional blocks, each
    # key once, with the tier of its block.
    blocks = [("stable", "", ti.nw._STABLE_OPERATIONS)]
    blocks += [("provisional", namespace + ".", block) for namespace, block in ti.nw._PROVISIONAL_BLOCKS]
    assert {namespace for namespace, _ in ti.nw._PROVISIONAL_BLOCKS} == {
        "runtime",
        "tensors",
        "kinematics",
        "elements",
        "solvers",
        "grid",
        "linalg",
        "sparse",
    }
    seen = set()
    for tier, prefix, block in blocks:
        for name, entry in block.items():
            assert name.startswith(prefix), name
            assert "tier" not in entry, name
            assert name not in seen, name
            seen.add(name)
            assert ti.nw._OPERATIONS[name] == {**entry, "tier": tier}
    assert seen == set(ti.nw._OPERATIONS)


def test_every_tensor_export_is_gated_or_listed():
    # Each callable in ti.nw.tensors.__all__ has a "tensors.<name>" entry or is
    # in _UNGATED_TENSOR_EXPORTS, never both.
    operations = ti.nw.capabilities()["operations"]
    callables = {name for name in ti.nw.tensors.__all__ if callable(getattr(ti.nw.tensors, name))}
    gated = {name for name in callables if "tensors." + name in operations}
    assert callables - gated == set(_UNGATED_TENSOR_EXPORTS), sorted((callables - gated) ^ set(_UNGATED_TENSOR_EXPORTS))
    for name in _TENSOR_CONVERSIONS:
        assert operations["tensors." + name] == {
            "kind": "local",
            "dtypes": ("f32", "f64"),
            "archs": None,
            "derivative": False,
            "tier": "stable",
        }, name


def test_supports_answers_for_both_tiers(monkeypatch):
    # supports() does not depend on the tier; capabilities() reports it.
    entry = {"kind": "local", "dtypes": ("f32", "f64"), "archs": None, "derivative": False}
    entry["tier"] = "provisional"
    monkeypatch.setitem(ti.nw._OPERATIONS, "elements.tier_probe", entry)
    assert ti.nw.supports("elements.tier_probe", dtype=ti.f64, arch=ti.cuda)
    assert not ti.nw.supports("elements.tier_probe", dtype=ti.i32)
    assert ti.nw.capabilities()["operations"]["elements.tier_probe"]["tier"] == "provisional"
    monkeypatch.undo()
    assert not ti.nw.supports("elements.tier_probe")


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
    for name in _TENSOR_CONVERSIONS:
        assert ti.nw.supports("tensors." + name), name
        assert ti.nw.supports("tensors." + name, dtype=ti.f64, arch=ti.cuda), name
        assert ti.nw.supports("tensors." + name, dtype="f32", arch=ti.vulkan), name
        assert not ti.nw.supports("tensors." + name, dtype=ti.i32), name
        assert not ti.nw.supports("tensors." + name, representation="mandel"), name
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


def test_tensor_actions():
    operations = ti.nw.capabilities()["operations"]
    for name in (
        "sym_outer",
        "jump_basis",
        "axial",
        "hat",
        "inverse3_det",
        "cofactor",
        "voigt_average_bulk_modulus",
        "congruence",
        "low_rank_update_apply",
    ):
        # Version 45 lists the values of the on_failure keyword of inverse3_det,
        # version 63 those of its native keyword and the backends of the native body,
        # version 64 the value "auto" of that keyword.
        keywords = {}
        if name == "inverse3_det":
            keywords = {"on_failure": ("zero", "nan"), "native": (False, True, "auto"),
                        "native_archs": ("x64", "arm64", "cuda")}
        entry = operations["tensors." + name]
        if name != "inverse3_det":
            # The native keys are described in test_capability_description.
            entry = {key: value for key, value in entry.items() if not key.startswith("native")}
        assert entry == {
            "kind": "local", "archs": None, "dtypes": ("f32", "f64"),
            "derivative": False, "tier": "provisional", **keywords,
        }
