import numpy as np
import pytest
import taichi as ti
from taichi.nw import _native, _native_table
from tests import test_utils
from tests.python.nw_mechanics_oracle import cases, check, field
from tests.python.nw_native_compare import regular
from tests.python.test_nw_native_generated import _field, _formula, _run

BODIES = [entry["name"] for entry in _native_table.GENERATED if "grid" in entry["function"]]


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("case", cases("diffusion_row"), ids=lambda c: f"{c['scheme']}-{len(c['inputs']['h'])}d-{c['family']}")
def test_diffusion_row(dtype, case):
    q, scheme = case["inputs"], case["scheme"]
    D, u = field(dtype, q["D"]), field(dtype, q["u"])
    h = field(dtype, q["h"] if scheme == "compact" else q["h"][0])
    result = ti.field(dtype, shape=())

    @ti.kernel
    def run() -> ti.i32:
        result[None], code = ti.nw.grid.diffusion_row(D[None], u[None], h[None], scheme=scheme)
        return code

    assert run() == ti.nw.grid.STATUS_OK
    check(dtype, result[None], case["expected"], q.values())


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("name", BODIES)
def test_native_bits_over_the_exponent_range(name, dtype):
    """Each operand scaled by a power of two of its own, so that products overflow and underflow."""
    entry = _native_table.row(name)
    fp, bits, top = (np.float32, np.uint32, 126) if dtype == ti.f32 else (np.float64, np.uint64, 1022)
    rng = np.random.default_rng(811)
    data = {}
    with np.errstate(over="ignore", under="ignore"):
        for key, value in regular(entry, 512).items():
            scale = np.ldexp(1.0, rng.integers(-top, top, size=(512,) + (1,) * (value.ndim - 1)))
            data[key] = (value * scale).astype(fp)
    got = _run(entry, dtype, data, ("default",))
    for (_, signature), a, b in zip(entry["outputs"], got["formula", 0], got["default", 0]):
        if signature == "i":
            np.testing.assert_array_equal(b, a)
        else:
            assert np.all((a.view(bits) == b.view(bits)) | (np.isnan(a) & np.isnan(b)))


def _kernel(name, native):
    entry, formula = _native_table.row(name), _formula(_native_table.row(name))
    operands = [_field(signature, ti.f32, 1) for _, signature, _ in entry["inputs"]]
    signature = entry["outputs"][0][1]
    result, count = _field(signature, ti.f32, 1), len(operands)

    def call(*values):
        return _native_table.call(entry, formula, values, native, {})[0]

    @ti.kernel
    def run():
        for p in range(1):
            result[p] = call(*[operands[i][p] for i in ti.static(range(count))])

    return run


@test_utils.test(arch=[ti.cpu, ti.cuda])
@pytest.mark.parametrize("name", BODIES)
def test_native_form_is_refused_in_a_derivative_and_for_other_values(name):
    _kernel(name, True)()
    with pytest.raises(ti.TaichiSyntaxError, match="has no derivative"):
        _kernel(name, True).grad()
    for bad in (1, 0, None, "yes"):
        with pytest.raises(ti.TaichiTypeError, match="native must be a compile-time Python bool"):
            _kernel(name, bad)()


@test_utils.test(exclude=[getattr(ti, arch) for arch in _native.NATIVE_ARCHS])
@pytest.mark.parametrize("name", BODIES)
def test_native_form_is_refused_on_other_backends(name):
    with pytest.raises(ti.TaichiSyntaxError, match="has a native implementation only on"):
        _kernel(name, True)()
