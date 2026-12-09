"""Compare tensor operations with independently evaluated decimal fixtures."""

from decimal import Decimal
import json
import math
from pathlib import Path
import struct

import pytest
import taichi as ti
from tests import test_utils

tt = pytest.importorskip("taichi.nw.tensors")
DATA = Path(__file__).with_name("data") / "nw_tensor_oracle"
OPERATIONS = (
    "tensor4_transform_full", "tensor4_transform_mandel", "tensor4_transform_add",
    "matrix_to_mandel", "mandel_to_matrix", "t4_to_mandel", "mandel_to_t4",
)


HELPERS = {
    "tensor4_apply_full": "tensor4_apply",
    "tensor4_apply_mandel": "tensor4_apply",
    "tensor4_compose_full": "tensor4_compose",
    "tensor4_compose_mandel": "tensor4_compose",
    "tensor4_apply_mandel_full": "tensor4_apply",
    "tensor4_apply_full_mandel": "tensor4_apply",
    **{f"tensor4_mode_{leg}": "tensor4_mode" for leg in range(4)},
    **{name: name for name in (
        "tensor4_apply_left", "dyad", "dyad_mandel", "vol_projector_mandel",
        "dev_projector_mandel", "acoustic", "tensor4_mode2", "voigt_to_mandel",
        "mandel_to_voigt", "voigt_gamma_to_mandel", "mandel_to_voigt_gamma",
        "tensorial_to_mandel", "mandel_to_tensorial", "engineering_to_mandel",
        "mandel_to_engineering", "flat81_to_t4", "t4_to_flat81",
        "mandel_to_full_map", "full_to_mandel_map", "t4_to_mandel_full",
        "mandel_full_to_t4", "t4_to_full_mandel", "full_mandel_to_t4",
        "mandel_to_mandel_full", "mandel_full_to_mandel",
        "mandel_to_full_mandel", "full_mandel_to_mandel",
    )},
}
# tensor4_apply takes a 6x9 or 9x6 first operand only where these types exist.
REQUIRES = {"tensor4_apply_mandel_full": "T4_6x9", "tensor4_apply_full_mandel": "T4_9x6"}
INVARIANTS = ("principal_invariants", "deviatoric_invariants", "lode_angle")


def max_entry(rows):
    return max(abs(Decimal(x)) for row in rows for x in row)


def tolerance(name, args, dtype):
    epsilon = Decimal(2) ** (-52 if dtype == ti.f64 else -23)
    if name in ("flat81_to_t4", "t4_to_flat81"):
        return Decimal(0)  # Dyadic inputs are exactly representable in both dtypes.
    if name in ("dev_projector_mandel", "vol_projector_mandel"):
        return 2 * epsilon  # Division by three and one subtraction.
    if name in ("mandel_to_full_map", "full_to_mandel_map"):
        return epsilon  # One rounding of 1/sqrt(2).
    if name in HELPERS:
        sizes = [max_entry(arg) for arg in args]
        if name == "acoustic":
            # Nine terms with two direction factors and a Mandel lift.
            return 32 * epsilon * 9 * sizes[0] * sizes[1]**2
        if name == "tensor4_mode2":
            # Nine terms, each with two multiplications.
            return 16 * epsilon * 9 * sizes[0] * sizes[1] * sizes[2]
        if len(args) == 2:
            # Dot-product error <= n eps/(1-n eps) times the absolute term sum.
            terms = 1
            if name.startswith(("tensor4_apply", "tensor4_compose")):
                terms = 9 if name.endswith(("full", "left")) else 6
            elif name.startswith("tensor4_mode_"):
                terms = 3
            return 2 * terms**2 * epsilon * sizes[0] * sizes[1]
        # At most two rounded shear scalings, with total scale at most two.
        return 8 * epsilon * sizes[0]
    if not name.startswith("tensor4_transform"):
        # At most one basis factor per pair, at most two shear indices.
        return 4 * epsilon * max_entry(args[0])
    C, A = args[-2:]
    row_sum = max(sum(abs(Decimal(x)) for x in row) for row in A)
    # Absolute four-leg contraction bound. The Mandel output weight is at
    # most two. Allow 32 eps for basis construction and the two dot products.
    bound = max_entry(C) * row_sum**4
    if name != "tensor4_transform_full":
        bound *= 2
    if name == "tensor4_transform_add":
        bound += max_entry(args[0])
    return 32 * epsilon * bound


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64)
@pytest.mark.parametrize("name", (*OPERATIONS, *HELPERS))
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_tensor_oracle(name, dtype):
    is_helper = name in HELPERS
    helper = getattr(tt, HELPERS[name], None) if is_helper else None
    if is_helper and (helper is None or not hasattr(tt, REQUIRES.get(name, HELPERS[name]))):
        pytest.skip(f"ti.nw.tensors lacks {REQUIRES.get(name, HELPERS[name])}")
    leg = int(name[-1]) if name.startswith("tensor4_mode_") else -1
    assert tt.MANDEL_PAIRS == ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    fixture = json.loads((DATA / f"{name}.json").read_text())
    assert fixture["operation"] == name
    cases = fixture["cases"]
    args = cases[0]["inputs"]

    def field(rows):
        n, m = len(rows), len(rows[0])
        if m == 1:
            return ti.Vector.field(n, dtype, shape=())
        if (n, m) == (9, 9):
            return tt.T4(dtype).field(shape=())
        if (n, m) == (6, 6):
            return tt.T4_6(dtype).field(shape=())
        if (n, m) == (6, 9):
            return tt.T4_6x9(dtype).field(shape=())
        if (n, m) == (9, 6):
            return tt.T4_9x6(dtype).field(shape=())
        return ti.Matrix.field(n, m, dtype, shape=())

    operands = [field(rows) for rows in args]
    expected = cases[0]["expected"]
    square9 = (len(expected), len(expected[0])) == (9, 9)
    out = tt.T4_9(dtype).field(shape=()) if square9 else field(expected)

    @ti.kernel
    def run():
        if ti.static(is_helper):
            if ti.static(len(args) == 0):
                out[None] = helper(dtype)
            elif ti.static(leg >= 0):
                out[None] = helper(operands[0][None], operands[1][None], leg)
            elif ti.static(len(args) == 1):
                out[None] = helper(operands[0][None])
            elif ti.static(len(args) == 2):
                out[None] = helper(operands[0][None], operands[1][None])
            else:
                out[None] = helper(operands[0][None], operands[1][None], operands[2][None])
        elif ti.static(name == "tensor4_transform_full"):
            out[None] = tt.tensor4_transform(operands[0][None], operands[1][None], representation="full")
        elif ti.static(name == "tensor4_transform_mandel"):
            out[None] = tt.tensor4_transform(operands[0][None], operands[1][None], representation="mandel")
        elif ti.static(name == "tensor4_transform_add"):
            out[None] = tt.tensor4_transform_add(operands[0][None], operands[1][None], operands[2][None])
        elif ti.static(name == "matrix_to_mandel"):
            out[None] = tt.matrix_to_mandel(operands[0][None])
        elif ti.static(name == "mandel_to_matrix"):
            out[None] = tt.mandel_to_matrix(operands[0][None])
        elif ti.static(name == "t4_to_mandel"):
            out[None] = tt.t4_to_mandel(operands[0][None])
        else:
            out[None] = tt.mandel_to_t4(operands[0][None])

    for index, case in enumerate(cases):
        for operand, rows in zip(operands, case["inputs"]):
            values = [[float(x) for x in row] for row in rows]
            operand[None] = [r[0] for r in values] if len(values[0]) == 1 else values
        run()
        tol = tolerance(name, case["inputs"], dtype)
        observed = out.to_numpy().tolist()
        for i, row in enumerate(case["expected"]):
            for j, value in enumerate(row):
                actual = Decimal.from_float(float(observed[i] if len(row) == 1 else observed[i][j]))
                assert abs(actual - Decimal(value)) <= tol, (name, index, i, j, actual, value, tol)


def representable(rows, dtype):
    """Whether every decimal entry is a number of ``dtype``."""
    if dtype == ti.f64:
        return all(Decimal(float(x)) == Decimal(x) for row in rows for x in row)
    # Finite f32 range only; a larger entry is not representable.
    return all(
        abs(float(x)) < 2.0**127 and Decimal(struct.unpack("f", struct.pack("f", float(x)))[0]) == Decimal(x)
        for row in rows for x in row
    )


def lode_tolerance(case, epsilon, exact_input):
    """Bound on the angle error from an error ``delta`` of ``cos(3 theta)``.

    ``delta`` allows 64 roundings of the unit deviator and of the cosine's own
    arithmetic. A difference of two numbers of the dtype is rounded relative
    to itself, so with ``exact_input`` the deviator is that accurate whatever
    the size of the isotropic part. Otherwise its entries also carry the input
    rounding times ``condition = max|A| / sqrt(J2)``. The arccosine has slope
    ``1 / sqrt(1 - c^2)`` and moves by at most ``2 sqrt(delta)`` anywhere, the
    bound that holds where two principal values meet.
    """
    delta = 64 * float(epsilon) * (1 if exact_input else 1 + float(case["condition"]))
    reach = abs(math.cos(3 * float(case["expected"][0][0]))) + delta
    slope_bound = delta / math.sqrt(1 - reach * reach) if reach < 1 else math.inf
    return Decimal(min(slope_bound, 2 * math.sqrt(delta)) / 3) + 4 * epsilon


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64)
@pytest.mark.parametrize("name", INVARIANTS)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_invariant_oracle(name, dtype):
    if not hasattr(tt, name):
        pytest.skip(f"ti.nw.tensors lacks {name}")
    helper = getattr(tt, name)
    fixture = json.loads((DATA / f"{name}.json").read_text())
    assert fixture["operation"] == name
    cases = fixture["cases"]
    size = len(cases[0]["expected"])
    A = ti.Matrix.field(3, 3, dtype, shape=())
    out = ti.Vector.field(size, dtype, shape=())

    @ti.kernel
    def run():
        if ti.static(size == 1):
            out[None][0] = helper(A[None])
        else:
            out[None] = helper(A[None])

    epsilon = Decimal(2) ** (-52 if dtype == ti.f64 else -23)
    families = set()
    for index, case in enumerate(cases):
        families.add(case["family"])
        A[None] = [[float(x) for x in row] for row in case["inputs"][0]]
        run()
        observed = out.to_numpy().tolist()
        m = max_entry(case["inputs"][0])
        if name == "lode_angle":
            # A zero deviator gives exactly zero: the stated value of the undefined angle.
            undefined = Decimal(case["condition"]) == 0
            exact_input = representable(case["inputs"][0], dtype)
            bounds = [Decimal(0) if undefined else lode_tolerance(case, epsilon, exact_input)]
            # No bound may be as wide as the range of the angle.
            assert bounds[0] < Decimal(math.pi / 3) / 4, (index, case["family"], bounds)
            assert 0 <= observed[0] <= math.pi / 3 + 4 * float(epsilon), (index, observed)
        elif name == "principal_invariants":
            # Sums of 3, 6 and 6 products of 1, 2 and 3 entries.
            bounds = [8 * epsilon * 3 * m, 16 * epsilon * 6 * m**2, 16 * epsilon * 6 * m**3]
        else:
            # Sums of six products of 2 and 3 deviator entries, each at most 2 max|A|.
            bounds = [16 * epsilon * 6 * (2 * m) ** 2, 16 * epsilon * 6 * (2 * m) ** 3]
        for i, (row, bound) in enumerate(zip(case["expected"], bounds)):
            actual = Decimal.from_float(float(observed[i]))
            assert abs(actual - Decimal(row[0])) <= bound, (name, index, case["family"], i, actual, row[0], bound)
    assert {"zero", "isotropic", "two_equal_low", "two_equal_high_dense", "small_deviator", "random"} <= families


COMPOSED = json.loads((DATA / "composed.json").read_text())


def composed_routes(name):
    if name.endswith("_stress"):
        return ("full", "mandel", "rotate_stress")
    if name.endswith("_energy"):
        return ("work", "engineering_work")
    return {
        "inverse": ("full", "mandel"),
        "layouts": ("voigt", "voigt_gamma", "mandel"),
        "associativity": ("left", "right"),
        "push": ("inline", "native", "modes"),
    }.get(name, ("direct",))


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64, fast_math=False)
@pytest.mark.parametrize("name,route,dtype", [
    (name, route, dtype) for name in COMPOSED for route in composed_routes(name)
    for dtype in ((ti.f64,) if name in ("flat_small", "flat_large") else (ti.f32, ti.f64))
])
def test_composed_tensor_oracle(name, route, dtype):
    case = COMPOSED[name]

    def field(rows):
        n, m = len(rows), len(rows[0])
        if m == 1:
            return ti.Vector.field(n, dtype, shape=())
        return ti.Matrix.field(n, m, dtype, shape=())

    args = [field(rows) for rows in case["inputs"]]
    for arg, rows in zip(args, case["inputs"]):
        data = [[float(x) for x in row] for row in rows]
        arg[None] = [r[0] for r in data] if len(data[0]) == 1 else data
    out = field(case["expected"])
    stress = name.endswith("_stress")
    energy = name.endswith("_energy")
    flat = name.startswith("flat_")
    wave = name.startswith("wave_")
    speed = name.startswith("speed_")
    difference = name.startswith("difference")

    @ti.func
    def second_pk(C, F):
        green = (F.transpose() @ F - ti.Matrix.identity(dtype, 3)) * ti.cast(0.5, dtype)
        return tt.mandel_to_matrix(tt.tensor4_apply(C, tt.sym_part_to_mandel(green)))

    @ti.kernel
    def run():
        if ti.static(stress or energy):
            C, R, e = args[0][None], args[1][None], args[2][None]
            lab = R @ e @ R.transpose()
            if ti.static(route == "rotate_stress"):
                s = tt.mandel_to_matrix(tt.tensor4_apply(C, tt.matrix_to_mandel(e)))
                out[None] = R @ s @ R.transpose()
            elif ti.static(route == "full"):
                full = tt.tensor4_transform(tt.mandel_to_t4(C), R, "full")
                out[None] = tt.tensor4_apply(full, lab)
            else:
                rotated = tt.tensor4_transform(C, R, "mandel")
                x = tt.sym_part_to_mandel(lab)
                if ti.static(route == "engineering_work"):
                    g = tt.mandel_to_engineering(x)
                    out[None][0] = g.dot(tt.mandel_to_voigt_gamma(rotated) @ g) / 2
                else:
                    s = tt.tensor4_apply(rotated, x)
                    if ti.static(energy):
                        out[None][0] = s.dot(x) / 2
                    else:
                        out[None] = tt.mandel_to_matrix(s)
        elif ti.static(name == "inverse"):
            C, R = args[0][None], args[1][None]
            if ti.static(route == "full"):
                rotated = tt.tensor4_transform(tt.mandel_to_t4(C), R, "full")
                out[None] = tt.t4_minor_projection_to_mandel(tt.tensor4_transform(rotated, R.transpose(), "full"))
            else:
                rotated = tt.tensor4_transform(C, R, "mandel")
                out[None] = tt.tensor4_transform(rotated, R.transpose(), "mandel")
        elif ti.static(name == "layouts"):
            C, x = args[0][None], tt.matrix_to_mandel(args[1][None])
            if ti.static(route == "voigt"):
                out[None] = tt.mandel_to_voigt(C) @ tt.mandel_to_tensorial(x)
            elif ti.static(route == "voigt_gamma"):
                out[None] = tt.mandel_to_voigt_gamma(C) @ tt.mandel_to_engineering(x)
            else:
                out[None] = tt.mandel_to_tensorial(tt.tensor4_apply(C, x))
        elif ti.static(name in ("hooke", "compliance")):
            P, D = tt.vol_projector_mandel(dtype), tt.dev_projector_mandel(dtype)
            s = tt.tensor4_apply(12*P + 6*D, tt.matrix_to_mandel(args[0][None]))
            if ti.static(name == "compliance"):
                s = tt.tensor4_apply(P / ti.cast(12, dtype) + D / ti.cast(6, dtype), s)
            out[None] = tt.mandel_to_matrix(s)
        elif ti.static(name == "push"):
            C, A, B = args[0][None], args[1][None], args[2][None]
            if ti.static(route == "modes"):
                I = ti.Matrix.identity(dtype, 3)
                a = tt.tensor4_mode(C, A, 0)
                b = tt.tensor4_mode(a, I, 1)
                c = tt.tensor4_mode(b, B, 2)
                out[None] = tt.tensor4_mode(c, I, 3)
            elif ti.static(route == "native"):
                out[None] = tt.tensor4_mode2(C, A, B, native=True)
            else:
                out[None] = tt.tensor4_mode2(C, A, B, native=False)
        elif ti.static(name == "projection"):
            out[None] = tt.t4_minor_projection_to_mandel(args[0][None])
        elif ti.static(name == "associativity"):
            a, b, c = args[0][None], args[1][None], args[2][None]
            if ti.static(route == "left"):
                out[None] = tt.tensor4_compose(tt.tensor4_compose(a, b), c)
            else:
                out[None] = tt.tensor4_compose(a, tt.tensor4_compose(b, c))
        elif ti.static(name == "reverse_left"):
            C, X = args[0][None], args[1][None]
            swapped = ti.Matrix.zero(dtype, 9, 9)
            for k, l, j in ti.static(ti.ndrange(3, 3, 9)):
                swapped[3*k+l, j] = C[j, 3*l+k]
            out[None] = tt.tensor4_apply_left(X, tt.tensor4_compose(C, swapped))
        elif ti.static(flat):
            restored = tt.flat81_to_t4(tt.t4_to_flat81(args[0][None]))
            out[None] = tt.tensor4_apply(restored, args[1][None])
        elif ti.static(name in ("identity", "reflection", "near_singular")):
            out[None] = tt.tensor4_transform(tt.mandel_to_t4(args[0][None]), args[1][None], "full")
        elif ti.static(name == "pk2"):
            out[None] = second_pk(args[0][None], args[1][None])
        elif ti.static(name == "tangent"):
            F = args[1][None]
            out[None] = tt.tensor4_mode2(tt.mandel_to_t4(args[0][None]), F, F)
        elif ti.static(wave or speed):
            V = args[1][None]
            n = ti.Vector([V[0, 0], V[1, 0], V[2, 0]])
            traction = tt.acoustic(args[0][None], n) @ V
            if ti.static(wave):
                out[None] = traction
            else:
                acoustic_modes = V.transpose() @ traction
                for i in ti.static(range(3)):
                    out[None][i] = ti.sqrt(acoustic_modes[i, i] / 2)
        elif ti.static(difference):
            C, F, H, h = args[0][None], args[1][None], args[2][None], args[3][None][0]
            plus, minus = F + h*H, F - h*H
            out[None] = (plus @ second_pk(C, plus) - minus @ second_pk(C, minus)) / (2*h)
        elif ti.static(name == "newton"):
            # Outermost loops run in parallel, so Newton iterations stay inside the point loop.
            for _ in range(1):
                C, load = args[0][None], args[1][None][0]
                F = ti.Matrix.identity(dtype, 3)
                for i in range(3):
                    s = second_pk(C, F)
                    material = tt.tensor4_mode2(tt.mandel_to_t4(C), F, F)
                    F[0, 0] -= (F[0, 0]*s[0, 0] - load) / (s[0, 0] + material[0, 0])
                    out[None][i] = F[0, 0]

    run()
    # Per-chain input scales include the contraction magnitudes. Allow 64
    # rounding steps along a path through basis maps, dot products and rotations.
    eps = Decimal(2) ** (-52 if dtype == ti.f64 else -23)
    tol = 64 * eps * Decimal(case["scale"])
    observed = out.to_numpy().reshape(len(case["expected"]), -1)
    for i, row in enumerate(case["expected"]):
        for j, expected in enumerate(row):
            bound = tol
            if name == "near_singular":
                # A diagonal map multiplies each component by four known factors.
                small_factors = (*divmod(i, 3), *divmod(j, 3)).count(2)
                bound /= Decimal(4096)**small_factors
            actual = Decimal.from_float(float(observed[i, j]))
            assert abs(actual - Decimal(expected)) <= bound, (name, route, i, j, actual, expected, bound)


@test_utils.test(arch=[ti.cpu, ti.cuda], default_fp=ti.f64, debug=True)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_oracle_checked_minor_symmetry(dtype):
    C = tt.T4(dtype).field(shape=())
    out = tt.T4_6(dtype).field(shape=())
    C[None] = [[float(x) for x in row] for row in COMPOSED["projection"]["inputs"][0]]

    @ti.kernel
    def checked():
        out[None] = tt.t4_to_mandel(C[None])

    with pytest.raises(AssertionError, match="minor symmetries"):
        checked()
        ti.sync()
