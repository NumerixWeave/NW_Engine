# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The generator of native bodies: its committed outputs, the form of a body and what it refuses.

Runs without Taichi: the generator records the Python formulas in a process
of its own, with recorders in place of the engine.
"""

import importlib.util
import json
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

PUBLIC = pathlib.Path(__file__).resolve().parents[2]
TOOL = PUBLIC / "misc/nw_tools/native-gen/nwgen.py"
TABLE = PUBLIC / "python/taichi/nw/_native_table.py"

pytestmark = pytest.mark.skipif(not TOOL.exists() or not TABLE.exists(), reason="sources not found next to the tests")


def _table():
    spec = importlib.util.spec_from_file_location("nw_native_table_under_test", TABLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tool(*arguments):
    command = [sys.executable, str(TOOL), *arguments]
    return subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)


def _names():
    return [entry["name"] for entry in _table().GENERATED] if TABLE.exists() else []


# The function of ti.lang.ops and the helper of nw_tensor_ops.h a body calls for it.
_HELPERS = {"sqrt": "nw_sqrt", "abs": "nw_fabs", "log": "nw_log", "max": "nw_fmax", "min": "nw_fmin",
            "exp": "nw_exp", "sin": "nw_sin", "cos": "nw_cos", "acos": "nw_acos", "pow": "nw_pow"}


def _inner(body):
    """The statements of the template function of a generated file."""
    return body.split(") {\n", 1)[1].split("\n}\n", 1)[0]


def test_committed_outputs_are_what_the_generator_writes():
    result = _tool()
    assert result.returncode == 0, result.stdout + result.stderr


def test_import_without_docstrings():
    result = subprocess.run(
        [sys.executable, "-OO", "-c", "import nwgen; nwgen.install(); import taichi.nw.tensors"],
        cwd=TOOL.parent, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_native_names_use_literal_values():
    source = """
from enum import Enum
import nwgen

class Storage(str, Enum):
    MATERIAL = "mandel"
    PK1 = "flat81"

    def __format__(self, spec):
        raise AssertionError("formatted storage")

class Leg(int):
    def __format__(self, spec):
        raise AssertionError("formatted leg")

nwgen.install()
table = nwgen.load_table()
for name, value in [
    ("stiffness_column_mandel_with_F", Storage.MATERIAL),
    ("stiffness_block_mandel", Storage.MATERIAL),
    ("pk1_stiffness_column_flat81", Storage.PK1),
    ("tensor4_mode_1", Leg(1)),
]:
    row = table.row(name)
    key, _ = row["fixed"][0]
    modified = dict(row, fixed=((key, value),))
    nwgen.record(table, modified, "f32")
    nwgen.check_native_form(table, modified)
"""
    result = subprocess.run([sys.executable, "-c", source], cwd=TOOL.parent, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_truncated_operand_is_refused():
    spec = importlib.util.spec_from_file_location("nwgen", TOOL)
    nwgen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nwgen)
    entries = [object(), object(), object()]
    full = nwgen.Tensor((3,), "f32", entries)
    short = nwgen.Tensor((3,), "f32", entries[:-1])
    assert not nwgen.same_operand(full, short)


def test_order_and_rows_name_the_same_operations():
    table = _table()
    order = [entry["name"] for entry in table.GENERATED]
    assert order[:2] == ["inverse3_det", "pk1_to_pk2_pullback"], "the ids of existing operations moved"
    rows = (PUBLIC / "taichi/inc/nw_generated_ops.inc.h").read_text()
    assert re.findall(r"^PER_NW_GENERATED_OP\((\w+),", rows, re.M) == order
    includes = (PUBLIC / "taichi/runtime/llvm/runtime_module/nw_generated/list.h").read_text()
    assert re.findall(r'^#include "(\w+)\.h"', includes, re.M) == order
    # Lists to which two branches append are merged by union.
    attributes = (PUBLIC / ".gitattributes").read_text()
    for path in ("python/taichi/nw/_native_order.py", "taichi/inc/nw_generated_ops.inc.h",
                 "taichi/runtime/llvm/runtime_module/nw_generated/list.h"):
        assert f"{path} merge=union" in attributes


@pytest.mark.parametrize("name", _names())
def test_body_has_one_operation_per_statement_of_the_element_type(name):
    result = _tool("--body", name)
    assert result.returncode == 0, result.stderr
    body = result.stdout
    inner = _inner(body)
    statements = [line.strip() for line in inner.splitlines()]
    assert statements
    for line in statements:
        # One declaration or one assignment per line, and at most one arithmetic operation in it,
        # or a line of a branch.
        assert re.fullmatch(
            r"(const (T|bool|i32|auto) \w+ = [^;]+|\*?\w+(\[\d+\])? = (\w+|T\([^()]*\)|nw_quiet_nan\(T\(0\)\))"
            r"|(T|bool|decltype\(nw_bits\(T\(0\)\)\)) \w+);|if \(\w+\) \{|\} else \{|\}", line), line
        if line.startswith("const T"):
            assert len(re.findall(r" [-+*/] ", line)) <= 1, line
    # Every branch has both sides, and every name declared before it is assigned in both.
    assert statements.count("} else {") == statements.count("}") == sum(line.startswith("if ") for line in statements)
    for declared in re.findall(r"^\s+(?:T|bool|decltype\(nw_bits\(T\(0\)\)\)) (\w+);$", inner, re.M):
        assert len(re.findall(rf"^\s+{declared} = [^;]+;$", inner, re.M)) == 2, declared
    # No nested choice: it would be control flow until the compiler folds it.
    assert all(line.count(" ? ") <= 1 for line in statements)
    # No loop, no array, no type but T, i32 and bool, no call but the helpers.
    assert not re.search(r"\b(for|while|switch|double|float|f32|f64)\b", inner)
    calls = set(re.findall(r"\b(\w+)\(", inner))
    assert calls <= {"T", "nw_exponent_carry", "nw_carry_set", "nw_quiet_nan", "nw_by_type",
                     "nw_int_by_type", "nw_bits", "nw_from_bits", "decltype", *_HELPERS.values()}, calls
    # Constants are hexadecimal literals converted to T.
    for literal in re.findall(r"\bT\(([^)]*)\)", inner):
        assert re.fullmatch(r"-?0x[0-9a-f.]+p[-+]\d+|0", literal), literal
    # Every result entry is stored exactly once, and one entry per type follows the body.
    table = _table()
    entry = table.row(name)
    results = "|".join(re.escape(result_name) for result_name, _ in entry["outputs"])
    stores = re.findall(rf"^  (\*?(?:{results})(?:\[\d+\])?) = (?:\w+|T\([^()]*\));$", inner, re.M)
    wanted = []
    for result_name, signature in entry["outputs"]:
        count = int(np.prod(table.shape(signature), dtype=int))
        wanted += [f"{result_name}[{k}]" for k in range(count)] if table.shape(signature) else [f"*{result_name}"]
    assert sorted(stores) == sorted(wanted)
    assert f"void nw_{name}_f32(" in body and f"void nw_{name}_f64(" in body
    # The estimate counts a value until its last use, a store included: it is never below the
    # number of distinct values stored, since the stores come at the end; a symmetric result
    # stores one value twice.
    held = int(re.search(r"at most (\d+) values of the element type held at once", body).group(1))
    values = set(re.findall(rf"^  \*?(?:{results})(?:\[\d+\])? = (v\d+);$", inner, re.M))
    assert held >= len(values) - 1


def test_inverse_body_decides_on_combined_words():
    body = _tool("--body", "inverse3_det").stdout
    # Nine entries, the determinant and the reciprocal: eleven words, two tests of a combined word.
    assert body.count("nw_exponent_carry(") == 11 and body.count("nw_carry_set(") == 2
    # Two comparisons of the determinant, chosen by bit 0 of the flags; one fill, chosen by bit 1.
    assert len(re.findall(r"const bool \w+ = \w+ (==|<=) T\(0x0p\+0\);", body)) == 2
    assert len(re.findall(r"\(flags & 1\) \? ", body)) == 1 and len(re.findall(r"\(flags & 2\) \? ", body)) == 1
    assert len(re.findall(r" / ", body)) == 1
    assert len(re.findall(r"const i32 (\w+) = \w+ \? 19 : 0;\n  const i32 \w+ = \w+ \? 2 : \1;", body)) == 1
    # Ten results held to the trailing stores, with the values still needed.
    assert "at most 18 values" in body


def test_body_prints_both_counts_of_held_values():
    """Loaded at first use, and with every operand entry the body reads loaded first."""
    for name, first_use, loaded in (("element_gather_grad_20", 87, 124), ("geometric_stiffness_block", 9, 17)):
        text = _tool("--body", name).stdout
        assert f"at most {first_use} values" in text and f"{first_use} in f32, {2 * first_use} in f64" in text
        assert f"all operands loaded first: {loaded} values, {loaded} registers in f32, {2 * loaded} in f64" in text
        # The headers keep one count: their text is part of the identity of the bodies.
        header = PUBLIC / f"taichi/runtime/llvm/runtime_module/nw_generated/{name}.h"
        assert "loaded first" not in header.read_text()


def test_pullback_is_one_body_in_the_order_of_the_formula():
    body = _tool("--body", "pk1_to_pk2_pullback").stdout
    inner = _inner(body)
    assert len(re.findall(r"  S\[\d\] = ", inner)) == 9 and len(re.findall(r"  dSdE\[\d+\] = ", inner)) == 81
    assert len(re.findall(r"= (P|dPdF|F)\[\d+\];", inner)) == 99
    assert "? 20 : 19" in inner and inner.count(" / ") == 1
    # The results are stored after the arithmetic, in their order.
    assert [int(k) for k in re.findall(r"  dSdE\[(\d+)\] = ", inner)] == list(range(81))
    assert not re.search(r"  dSdE\[\d+\] = .*\n  const T ", inner)


def test_the_order_that_holds_fewest_values_is_written():
    """The tangents need another order than result by result to fit the registers of a device;
    the pull-back holds about as many in every order, so it is written result by result."""
    held = {}
    for name in ("hw_pk1_tangent", "svd3_newton", "dexp_apply", "pk1_to_pk2_pullback"):
        text = (PUBLIC / f"taichi/runtime/llvm/runtime_module/nw_generated/{name}.h").read_text()
        held[name] = int(re.search(r"at most (\d+) values", text).group(1))
    assert held["hw_pk1_tangent"] <= 125 and held["svd3_newton"] <= 70 and held["dexp_apply"] <= 32, held


def test_each_function_is_written_as_its_helper_of_both_types():
    """The probe calls every function with a writing rule: each is one call of its helper on
    values of the element type, and the header defines the helper for f32 and for f64."""
    spec = importlib.util.spec_from_file_location("nwgen_functions_under_test", TOOL)
    nwgen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nwgen)
    assert nwgen.FUNCTIONS == _HELPERS
    result = _tool("--body", "native_math_probe")
    assert result.returncode == 0, result.stderr
    inner = _inner(result.stdout)
    header = (PUBLIC / "taichi/runtime/llvm/runtime_module/nw_tensor_ops.h").read_text()
    # sqrt and log also of an operand as it is given.
    calls = {"sqrt": 6, "abs": 3, "log": 6, "max": 3, "min": 3, "exp": 3, "sin": 3, "cos": 3, "acos": 3, "pow": 3}
    for function, helper in _HELPERS.items():
        arguments = r"\w+, \w+" if function in ("max", "min", "pow") else r"\w+"
        assert len(re.findall(rf"const T \w+ = {helper}\({arguments}\);", inner)) == calls[function], function
        for dtype in ("f32", "f64"):
            assert re.search(rf"^inline {dtype} {helper}\({dtype} \w+(, {dtype} \w+)?\) {{$", header, re.M), helper
        # The comment of the helpers says what the inline form calls on each backend.
        assert re.search(rf"^//   ti\.{function} ", header, re.M), function
    assert "functions: 6 sqrt, 3 abs, 6 log, 3 max, 3 min, 3 exp, 3 sin, 3 cos, 3 acos, 3 pow;" in result.stdout
    # A function call counts as an operation for the choice between a call and inlining.
    assert "51 arithmetic operations" in result.stdout


def test_evaluation_of_the_functions_and_their_term_magnitudes(tmp_path):
    # The host thread may flush subnormals after a Taichi kernel runs.
    # Prepare the inputs and compute the NumPy reference in a fresh process too.
    subprocess.run(
        [sys.executable, "-c",
         "import pathlib, runpy, sys; runpy.run_path(sys.argv[1])['_check_functions'](pathlib.Path(sys.argv[2]))",
         __file__, str(tmp_path)],
        check=True, timeout=600,
    )


def _check_functions(tmp_path):
    a = np.array([[3.0, -2.0, 0.5], [np.nan, 0.0, -0.0], [1e-3, 4.0, 1.0]])
    b = np.array([[4.0, 5.0, -0.5], [1.0, 0.0, 2.0], [1.0, -4.0, 0.0]])
    for fp in (np.float32, np.float64):
        source, target = tmp_path / "in.npz", tmp_path / "out.npz"
        c = np.array([[4.0, 0.0, -0.0], [-1.0, 1e-40, 1e-310], [1.0, 2.0, 0.25]])
        with np.errstate(under="ignore"):
            z = c.astype(fp)
        np.savez(source, a=a.astype(fp), b=b.astype(fp), c=z)
        result = _tool("--evaluate", "native_math_probe", str(source), str(target))
        assert result.returncode == 0, result.stderr
        with np.load(target) as out:
            x, y = a.astype(fp), b.astype(fp)
            with np.errstate(all="ignore"):
                squares = x * x + y * y
                np.testing.assert_array_equal(out["0/root/value"], np.sqrt(squares))
                np.testing.assert_array_equal(out["0/magnitude/value"], np.abs(x))
                # A NaN operand gives the other operand, as the intrinsic of the inline form.
                np.testing.assert_array_equal(out["0/larger/value"], np.fmax(x, y))
                np.testing.assert_array_equal(out["0/smaller/value"], np.fmin(x, y))
                assert out["0/larger/value"][1, 0] == 1 and out["0/smaller/value"][1, 0] == 1
                assert out["0/root/value"].dtype == fp and out["0/logarithm/value"].dtype == fp
            # sqrt: the result and the terms of the argument over the root; 3, 4 -> 5 + 25/5.
            assert out["0/root/magnitude"][0, 0] == 10
            assert out["0/magnitude/magnitude"][0, 1] == 2
            assert out["0/larger/magnitude"][0, 1] == 5 and out["0/smaller/magnitude"][0, 1] == 5
            # log: the result and the terms over the argument, never below 1 for a nonzero
            # argument; log(0) has an infinite magnitude and is not claimed.
            size = out["0/logarithm/magnitude"]
            assert abs(size[0, 0] - (np.log(25.0) + 1)) < 1e-6
            assert abs(size[2, 2] - 1) < 1e-12 and np.isinf(size[1, 1]) and np.isnan(size[1, 0])
            # The functions of an operand as it is given: zeros of both signs, a negative
            # number and subnormal ones give what NumPy gives, in the type of the operand.
            with np.errstate(all="ignore"):
                np.testing.assert_array_equal(out["0/direct_root/value"], np.sqrt(z))
                np.testing.assert_array_equal(out["0/direct_logarithm/value"], np.log(z))
            assert np.signbit(out["0/direct_root/value"][0, 2]) and np.isnan(out["0/direct_root/value"][1, 0])
            assert np.isneginf(out["0/direct_logarithm/value"][0, 1:]).all()
            # No magnitude is finite where a logarithm is not: such an entry is not claimed.
            assert not np.isfinite(out["0/direct_logarithm/magnitude"][[0, 0, 1], [1, 2, 0]]).any()
            with np.errstate(all="ignore"):
                # The same functions of NumPy; a C library may round one unit away from them.
                for result, function in (("exponential", np.exp), ("sine", np.sin), ("cosine", np.cos)):
                    np.testing.assert_allclose(out[f"0/{result}/value"], function(x), rtol=4 * np.finfo(fp).eps)
                    assert out[f"0/{result}/value"].dtype == fp
                np.testing.assert_allclose(out["0/arc_cosine/value"], np.arccos(x * y / squares),
                                           rtol=4 * np.finfo(fp).eps)
                np.testing.assert_allclose(out["0/power/value"], np.power(z, y), rtol=4 * np.finfo(fp).eps)
            # pow: the result times 1 + y dx / x + |log x| dy; 4**4 (1 + 4 + log(4) 4).
            assert abs(out["0/power/magnitude"][0, 0] - 256 * (5 + 4 * np.log(4.0))) < 1e-3
            # exp: the result times one plus the terms of the argument; exp(3) (1 + 3).
            assert abs(out["0/exponential/magnitude"][0, 0] - 4 * np.exp(3.0)) < 1e-4
            # sin and cos: one plus the terms of the argument, the result alone for a zero.
            assert out["0/sine/magnitude"][0, 0] == 4 and out["0/cosine/magnitude"][0, 1] == 3
            assert out["0/sine/magnitude"][1, 1] == 0 and out["0/cosine/magnitude"][1, 1] == 1
            # acos: the result and the terms of the argument over sqrt(1 - x x); 3, 4 -> x = 12/25,
            # a quotient whose terms are 12 * 25 / 25**2.
            x0 = 12.0 / 25.0
            assert abs(out["0/arc_cosine/magnitude"][0, 0] - (np.arccos(x0) + x0 / np.sqrt(1 - x0 * x0))) < 1e-6


def test_a_status_operand_and_a_constant_per_type_are_written():
    """A function of a decomposition takes its status as an i32 operand and compares it; a
    tolerance with a value per type is one constant chosen by the type."""
    body = _tool("--body", "dlog_full").stdout
    assert "const T *evals, const T *evecs, const i32 *status, const T *floor" in body
    assert "void nw_dlog_full_f32(f32 *out, f32 *evals, f32 *evecs, i32 *status, f32 *floor)" in body
    inner = _inner(body)
    (load,) = re.findall(r"const i32 (\w+) = status\[0\];", inner)
    assert re.search(rf"const bool \w+ = {load} == 0;", inner)
    assert inner.count("nw_by_type(T(0), 0x1p-7, 0x1.0c6f7a0b5ed8dp-20)") == 3
    rows = (PUBLIC / "taichi/inc/nw_generated_ops.inc.h").read_text()
    assert 'PER_NW_GENERATED_OP(dlog_full, "f3 f3x3 i f", "f9x9", true)' in rows
    header = (PUBLIC / "taichi/runtime/llvm/runtime_module/nw_tensor_ops.h").read_text()
    assert "inline f32 nw_by_type(f32, f64 single, f64)" in header and "inline f64 nw_by_type(f64, f64, f64 dbl)" in header


def test_bit_patterns_are_written_as_integers_of_the_width_of_the_type():
    """The Green operator scales by powers of two through the exponent bits: masks with a value
    per type, a maximum, a shift, and the way back to a value."""
    result = _tool("--body", "isotropic_green_mode_2d")
    assert result.returncode == 0, result.stderr
    inner = _inner(result.stdout)
    assert re.search(r"const auto (\w+) = nw_bits\(\w+\);\n  const auto \w+ = \1 & "
                     r"nw_int_by_type\(T\(0\), 0x7f800000, 0x7ff0000000000000\);", inner)
    assert re.search(r"const auto \w+ = (\w+) > (\w+) \? \1 : \2;", inner)
    assert len(re.findall(r"const auto \w+ = \w+ >> 1;", inner)) == 1
    # Scales of d, B, mu and the two constants, and the two halves of the last ratio.
    assert len(re.findall(r"const T \w+ = nw_from_bits\(\w+\);", inner)) == 6
    assert "INT(" not in inner
    header = (PUBLIC / "taichi/runtime/llvm/runtime_module/nw_tensor_ops.h").read_text()
    for single, double in (("i32 nw_int_by_type(f32, i64 single, i64)", "i64 nw_int_by_type(f64, i64, i64 dbl)"),
                           ("i32 nw_bits(f32 x)", "i64 nw_bits(f64 x)"),
                           ("f32 nw_from_bits(i32 bits)", "f64 nw_from_bits(i64 bits)")):
        assert "inline " + single in header and "inline " + double in header


def test_the_lowest_i32_keeps_the_width_of_the_type(tmp_path):
    """-2147483648 is a long in C++: written bare it makes a 64-bit word in the f32 body, and
    ``nw_from_bits`` then reads an f64. The value next to it is an int."""
    script = tmp_path / "lowest.py"
    script.write_text(
        "import importlib.util, sys, types\n"
        f"spec = importlib.util.spec_from_file_location('nwgen', {str(TOOL)!r})\n"
        "nwgen = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(nwgen)\n"
        "nwgen.install()\n"
        "table = nwgen.load_table()\n"
        "source = ('from taichi.lang import ops\\nfrom taichi.lang.expr import Expr\\n'\n"
        "          'def formula(A, mask, native=False):\\n    dt = A.element_type()\\n'\n"
        "          '    itype = {\"f32\": \"i32\", \"f64\": \"i64\"}[dt]\\n'\n"
        "          '    return ops.bit_cast(ops.bit_and(ops.bit_cast(A, itype), Expr(mask, dtype=itype)), dt)\\n')\n"
        "toy = types.ModuleType('toy')\n"
        "exec(source, toy.__dict__)\n"
        "sys.modules['toy'] = toy\n"
        "for mask in (-2**31, 1 - 2**31):\n"
        "    row = dict(name='toy', function='toy:formula', inputs=(('A', 'f', 'normal'),), static=(),\n"
        "               fixed=(('mask', mask),), outputs=(('out', 'f'),), filled=())\n"
        "    print(next(line for line in nwgen.body(table, row)[0].splitlines() if ' & ' in line))\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr
    lowest, next_one = result.stdout.splitlines()
    assert lowest.endswith("& nw_int_by_type(T(0), -0x80000000, -0x80000000);"), lowest
    assert next_one.endswith("& -2147483647;"), next_one


def test_evaluation_scales_by_bit_patterns(tmp_path):
    """The result does not depend on the length of the symbol, and an overflow is a status."""
    for fp, large in ((np.float32, 2.0**120), (np.float64, 2.0**1000)):
        d = np.array([[1, 0.5], [large, large / 2], [1 / large, 0.5 / large], [1, 0.5]]).astype(fp)
        B = np.tile(np.array([[1, 2], [3, -1]], fp), (4, 1, 1))
        B[3] *= fp(large)
        lam, mu = np.array([1, 1, 1, 1 / large], fp), np.array([2, 2, 2, 1 / large], fp)
        np.savez(tmp_path / "in.npz", B_re=B, B_im=0 * B, d_re=d, d_im=0 * d, lam=lam, mu=mu)
        result = _tool("--evaluate", "isotropic_green_mode_2d", str(tmp_path / "in.npz"), str(tmp_path / "out.npz"))
        assert result.returncode == 0, result.stderr
        out = np.load(tmp_path / "out.npz")
        T = out["0/T_re/value"]
        assert out["0/status/value"].tolist() == [0, 0, 0, 2] and T.dtype == fp and T[0].all() and not T[3].any()
        np.testing.assert_array_equal(T[1], T[0])
        np.testing.assert_array_equal(T[2], T[0])


def test_a_name_of_taichi_without_a_recorder_is_imported_and_refused_in_a_formula(tmp_path):
    """The modules of the package import whatever they name; a formula that reaches a name
    without a recorder, or a function decorated with one, is refused with the name; so is one
    that decides on such a name, which would be recorded with one side of the decision."""
    script = tmp_path / "missing.py"
    script.write_text(
        "import importlib.util, sys, types\n"
        f"spec = importlib.util.spec_from_file_location('nwgen', {str(TOOL)!r})\n"
        "nwgen = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(nwgen)\n"
        "nwgen.install()\n"
        "table = nwgen.load_table()\n"
        "source = ('import taichi as ti\\nfrom taichi.lang.matrix import Matrix\\n'\n"
        "          'from taichi.lang.kernel_impl import pyfunc\\n@pyfunc\\ndef helper(x):\\n    return x\\n'\n"
        "          'class Kept(Matrix):\\n    pass\\n'\n"
        "          'def formula(A, mode, native=False):\\n'\n"
        "          '    if mode == 3:\\n        return A if ti.math.flag else A * A\\n'\n"
        "          '    if mode == 4:\\n        return A if ti.math.flag == 3 else A * A\\n'\n"
        "          '    if mode == 5:\\n        return {ti.math.flag: A}[ti.math.flag]\\n'\n"
        "          '    return helper(A) if mode == 1 else ti.math.dot(A, A)\\n')\n"
        "toy = types.ModuleType('toy')\n"
        "exec(source, toy.__dict__)\n"
        "sys.modules['toy'] = toy\n"
        "for mode in (1, 2, 3, 4, 5):\n"
        "    row = dict(name='toy', function='toy:formula', inputs=(('A', 'f', 'normal'),), static=(),\n"
        "               fixed=(('mode', mode),), outputs=(('out', 'f'),), filled=())\n"
        "    try:\n"
        "        nwgen.body(table, row)\n"
        "        print('accepted')\n"
        "    except nwgen.Unrecordable as error:\n"
        "        print('refused:', error)\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr
    first, second, third, fourth, fifth = result.stdout.splitlines()
    assert "calls helper decorated with taichi.lang.kernel_impl.pyfunc" in first, first
    assert "uses taichi.math.dot, which has no recorder" in second, second
    assert "refused: " in third and "tests taichi.math.flag, which has no recorder" in third, third
    assert "refused: " in fourth and "compares taichi.math.flag, which has no recorder" in fourth, fourth
    assert "refused: " in fifth and "looks up taichi.math.flag, which has no recorder" in fifth, fifth


def test_evaluation_gives_values_and_term_magnitudes(tmp_path):
    rng = np.random.default_rng(5)
    for fp in (np.float32, np.float64):
        a = (np.eye(3) + 0.2 * rng.uniform(-1, 1, (6, 3, 3))).astype(fp)
        a[4] = np.diag([1.0, 2.0, 0.0])
        a[5, 1, 1] = np.inf
        np.savez(tmp_path / "in.npz", A=a)
        result = _tool("--evaluate", "inverse3_det", str(tmp_path / "in.npz"), str(tmp_path / "out.npz"))
        assert result.returncode == 0, result.stderr
        out = np.load(tmp_path / "out.npz")
        eps = np.finfo(fp).eps
        for v in range(4):
            status, det, inv = (out[f"{v}/{key}/value"] for key in ("status", "det", "inv"))
            assert status.dtype == np.int32 and det.dtype == fp and inv.shape == (6, 3, 3)
            assert status.tolist() == [0, 0, 0, 0, 19, 2]
            np.testing.assert_allclose(det[:4], np.linalg.det(a[:4].astype(np.float64)), rtol=64 * eps)
            np.testing.assert_allclose(inv[:4], np.linalg.inv(a[:4].astype(np.float64)), rtol=0, atol=64 * eps * 4)
            assert np.all(np.isnan(inv[4:])) if v & 2 else not inv[4:].any()
            size = out[f"{v}/det/magnitude"]
            assert size.dtype == np.float64 and np.all(size[:5] >= np.abs(det[:5]))
            # The magnitude of the determinant is the permanent of |A|: every term counted.
            m = np.abs(a[:4].astype(np.float64))
            permanent = sum(m[:, 0, p] * m[:, 1, q] * m[:, 2, r]
                            for p, q, r in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)))
            np.testing.assert_allclose(size[:4], permanent, rtol=1e-6)
            assert not out[f"{v}/inv/magnitude"][4].any() or v & 2


def test_evaluation_folds_the_status_as_fast_math_does(tmp_path):
    # surface_frame reads dN[0] only times X[0] - X[0], which is zero with fast math.
    face = {"X": np.array([[1.0, 0, 0], [2, 0, 0], [1, 1, 0]]), "dN": np.array([[-1.0, -1], [1, 0], [0, 1]])}
    points = {name: np.stack([value] * 4) for name, value in face.items()}
    points["dN"][1, 0, 0] = np.nan
    points["dN"][2, 1, 0] = np.inf
    points["X"][3] = 0
    np.savez(tmp_path / "in.npz", **points)
    result = _tool("--evaluate", "surface_frame_tri3", str(tmp_path / "in.npz"), str(tmp_path / "out.npz"))
    assert result.returncode == 0, result.stderr
    with np.load(tmp_path / "out.npz") as out:
        assert out["0/status/value"].tolist() == [0, 2, 2, 19]
        assert out["0/status/folded"].tolist() == [0, 0, 2, 19]
        np.testing.assert_array_equal(out["0/frame/value"][0], [[0, 0, 1], [1, 0, 0], [0, 1, 0]])


# What a recording cannot follow: (formula, operand signature, result signature, message).
_REFUSALS = {
    "a branch on a value": ("def formula(A, native=False):\n    return (A if A > 0 else -A,)\n", "f", "f",
                            "branches on a value"),
    "a branch on a tensor": ("def formula(A, native=False):\n    return (A if A else A,)\n", "f3", "f3",
                             "branches on a tensor"),
    "a float beside a value": ("def formula(A, native=False):\n    return (A * 0.5,)\n", "f", "f",
                               "give it the operand's type"),
    "a matrix operator": ("def formula(A, native=False):\n    return (A @ A,)\n", "f3x3", "f3x3",
                          "unsupported operand"),
    "a ti.func": ("from taichi.lang.kernel_impl import func\n@func\ndef half(x):\n    y = 16777216.0\n    y += 1.0\n"
                  "    return x\ndef formula(A, native=False):\n    return (half(A),)\n", "f", "f",
                  "the ti.func half has a float literal outside a call"),
    "a ti.func given a Python float": (
        "from taichi.lang.kernel_impl import func\n@func\ndef scaled(x, s):\n    return x * x\n"
        "def formula(A, native=False):\n    return scaled(A, 0.5)\n", "f", "f",
        "the ti.func scaled is given a Python float"),
    "a ti.func that returns inside an if": (
        "from taichi.lang.kernel_impl import func\n@func\ndef early(x):\n    if x > x * x:\n        return x\n"
        "    return x * x\ndef formula(A, native=False):\n    return early(A)\n", "f", "f",
        "the ti.func early has a return inside an if"),
    "a ti.func with a while loop": (
        "from taichi.lang.kernel_impl import func\n@func\ndef loop(x):\n    while x > x * x:\n        x = x * x\n"
        "    return x\ndef formula(A, native=False):\n    return loop(A)\n", "f", "f",
        "the ti.func loop has a while statement"),
    "a ti.func that stores into an entry inside an if": (
        "from taichi.lang.kernel_impl import func\n@func\ndef store(x):\n    y = [x, x]\n    if x > x * x:\n"
        "        y[0] = x * x\n    return y[0]\ndef formula(A, native=False):\n    return store(A)\n", "f", "f",
        "an assignment to an entry or an attribute inside an if"),
    "a ti.func that appends to a list inside an if": (
        "from taichi.lang.kernel_impl import func\n@func\ndef grow(x):\n    y = [x]\n    if x > x * x:\n"
        "        y.append(x * x)\n    return y[-1]\ndef formula(A, native=False):\n    return grow(A)\n", "f", "f",
        "the ti.func grow has a call as a statement inside an if"),
    "a ti.func whose callee changes a list inside an if": (
        "from taichi.lang.kernel_impl import func\ndef put(y, x):\n    y[0] = x\n@func\ndef change(x):\n"
        "    y = [x]\n    if x > x * x:\n        put(y, x * x)\n    return y[0]\n"
        "def formula(A, native=False):\n    return change(A)\n", "f", "f",
        "the ti.func change has a call as a statement inside an if"),
    "a row longer than the others": (
        "from taichi.lang.matrix import make_matrix\nfrom taichi.lang.impl import subscript\n"
        "def formula(A, native=False):\n    e = [subscript(None, A, k) for k in range(3)]\n"
        "    return (make_matrix([e, e, e + e[:1]], A.element_type()),)\n", "f3", "f3x3", "rows of different lengths"),
    "a row shorter than the others": (
        "from taichi.lang.matrix import make_matrix\nfrom taichi.lang.impl import subscript\n"
        "def formula(A, native=False):\n    e = [subscript(None, A, k) for k in range(3)]\n"
        "    return (make_matrix([e, e[:2], e], A.element_type()),)\n", "f3", "f3x3", "rows of different lengths"),
    "too few rows": (
        "from taichi.lang.matrix import make_matrix\nfrom taichi.lang.impl import subscript\n"
        "def formula(A, native=False):\n    e = [subscript(None, A, k) for k in range(3)]\n"
        "    return (make_matrix([e, e], A.element_type()),)\n", "f3", "f3x3", "output out is not f3x3"),
    "too many entries": (
        "from taichi.lang.matrix import make_matrix\nfrom taichi.lang.impl import subscript\n"
        "def formula(A, native=False):\n    e = [subscript(None, A, k) for k in range(3)]\n"
        "    return (make_matrix(e + e[:1], A.element_type()),)\n", "f3", "f3", "output out is not f3"),
    "an int literal out of range": ("def formula(A, native=False):\n    return (A * 2**40,)\n", "f", "f",
                                    "not exact in f32 or not an i32"),
    "an int literal not exact in f32": ("def formula(A, native=False):\n    return (A * 16777217,)\n", "f", "f",
                                        "not exact in f32"),
    "an int annotated as a float": (
        "from taichi.lang.expr import Expr\ndef formula(A, native=False):\n"
        "    return (A * Expr(2, dtype=A.element_type()),)\n", "f", "f", "annotated as"),
    "a float annotated as an int": (
        "from taichi.lang.expr import Expr\nfrom taichi.types import primitive_types\n"
        "def formula(A, native=False):\n    return (Expr(2.0, dtype=primitive_types.i32),)\n", "f", "i",
        "annotated as"),
    "a literal outside its integer type": (
        "from taichi.lang.expr import Expr\nfrom taichi.types import primitive_types\n"
        "def formula(A, native=False):\n    return (Expr(2**31, dtype=primitive_types.i32),)\n", "f", "i",
        "outside the range of i32"),
    "an infinite literal": (
        "from taichi.lang.expr import Expr\ndef formula(A, native=False):\n"
        "    return (A * Expr(float('inf'), dtype=A.element_type()),)\n", "f", "f", "a literal inf"),
    "an addition of a literal zero": (
        "from taichi.lang.expr import Expr\ndef formula(A, native=False):\n"
        "    return (A + Expr(0.0, dtype=A.element_type()),)\n", "f", "f", "literal zero"),
    "an addition of an int zero": ("def formula(A, native=False):\n    return (0 + A,)\n", "f", "f", "literal zero"),
    "a cast": ("import taichi as ti\ndef formula(A, native=False):\n    return (ti.cast(A, ti.f64),)\n", "f", "f",
               "uses taichi.cast, which has no recorder"),
    "integer arithmetic": (
        "from taichi.lang.expr import Expr\nfrom taichi.types import primitive_types\n"
        "def formula(A, native=False):\n    one = Expr(1, dtype=primitive_types.i32)\n    return (one + one,)\n",
        "f", "i", "only f32 and f64 arithmetic"),
    "a shift by a value": (
        "from taichi.lang import ops\ndef formula(A, native=False):\n"
        "    w = ops.bit_cast(A, 'i32' if A.element_type() == 'f32' else 'i64')\n    return (w >> w,)\n", "f", "i",
        "by a literal within its width"),
    "a bitwise AND on a status": (
        "from taichi.lang import ops\nfrom taichi.lang.expr import Expr\ndef formula(A, native=False):\n"
        "    status = ops.select(A > A * 2, Expr(1, dtype='i32'), Expr(0, dtype='i32'))\n"
        "    return (ops.bit_and(status, Expr(3, dtype='i32')),)\n", "f", "i", "not bit patterns"),
    "a product of bit patterns": (
        "from taichi.lang import ops\ndef formula(A, native=False):\n"
        "    w = ops.bit_cast(A, 'i32' if A.element_type() == 'f32' else 'i64')\n    return (w * w,)\n", "f", "i",
        "only f32 and f64 arithmetic"),
    "a bit cast of another width": (
        "from taichi.lang import ops\nfrom taichi.types import primitive_types\n"
        "def formula(A, native=False):\n    return (ops.bit_cast(A, primitive_types.i64 if A.element_type() == "
        "primitive_types.f32 else primitive_types.i32),)\n", "f", "i", "same width"),
    "a function of a Python number": (
        "from taichi.lang import ops\ndef formula(A, native=False):\n    return A * ops.sqrt(2.0)\n", "f", "f",
        "sqrt of something that is not a recorded"),
    "a maximum with a Python float": (
        "from taichi.lang import ops\ndef formula(A, native=False):\n    return ops.max(A, 0.5)\n", "f", "f",
        "give it the operand's type"),
    "a maximum of one value": (
        "from taichi.lang import ops\ndef formula(A, native=False):\n    return ops.max(A)\n", "f", "f",
        "max of fewer than two values"),
    "a function without a writing rule": (
        "from taichi.lang import ops\ndef formula(A, native=False):\n    return ops.tanh(A)\n", "f", "f",
        "tanh"),
    "a power that Taichi rewrites": (
        "from taichi.lang import ops\nfrom taichi.lang.expr import Expr\ndef formula(A, native=False):\n"
        "    return ops.pow(A, Expr(3.0, dtype=A.element_type()))\n", "f", "f",
        "pow with the constant exponent 3.0, which Taichi rewrites"),
    "a result too many": ("def formula(A, native=False):\n    return A, A\n", "f", "f",
                          "returns 2 results and the row names 1"),
    "a matrix that is no result of the row": ("def formula(A, native=False):\n    return A\n", "f3", "f3x3",
                                              "output out is not f3x3"),
    "an error the formula raises": (
        "from taichi.lang.exception import TaichiTypeError\ndef formula(A, native=False):\n"
        "    raise TaichiTypeError('unknown storage')\n", "f", "f", "unknown storage"),
}


@pytest.mark.parametrize("what", sorted(_REFUSALS))
def test_what_a_recording_cannot_follow_is_refused(what, tmp_path):
    source, operand, result_signature, message = _REFUSALS[what]
    # A file, so that the source of a ti.func can be read.
    (tmp_path / "toy.py").write_text(source)
    script = tmp_path / "refuse.py"
    script.write_text(
        "import importlib.util, sys, types\n"
        f"spec = importlib.util.spec_from_file_location('nwgen', {str(TOOL)!r})\n"
        "nwgen = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(nwgen)\n"
        "nwgen.install()\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "import toy\n"
        f"row = dict(name='toy', function='toy:formula', inputs=(('A', {operand!r}, 'normal'),), static=(),\n"
        f"           outputs=(('out', {result_signature!r}),), filled=())\n"
        "nwgen.check_row(row)\n"
        "try:\n"
        "    nwgen.body(nwgen.load_table(), row)\n"
        "    print('accepted')\n"
        "except nwgen.Unrecordable as error:\n"
        "    print('refused:', error)\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("refused: toy") and message in result.stdout, result.stdout


def test_a_ti_func_is_recorded_with_its_branches_as_selections(tmp_path):
    """Both sides of a run-time ``if`` of a ti.func are computed and each name they assign is
    selected by the test; an ``if`` on a compile-time value runs as written; a name first
    assigned inside a side stays local to it; tensors take arithmetic and an index."""
    (tmp_path / "toy.py").write_text(
        "from taichi.lang.expr import Expr\n"
        "from taichi.lang.kernel_impl import func\n"
        "from taichi.lang.matrix import make_matrix\n"
        "@func\n"
        "def pick(v, w, twice):\n"
        "    dt = v.element_type()\n"
        "    r = w[0]\n"
        "    u = v\n"
        "    if v[0] > w[0]:\n"
        "        t = v[0] * v[1]\n"
        "        r = t - w[1]\n"
        "        if t > r:\n"
        "            u = v * t - w\n"
        "    else:\n"
        "        t = w[0] / w[1]\n"
        "        r = t + v[1]\n"
        "    if twice:\n"
        "        r = r * Expr(2.0, dtype=dt)\n"
        "    return make_matrix([r, u[1]], dt)\n"
        "def formula(A, B, native=False):\n"
        "    return pick(A, B, True)\n"
    )
    script = tmp_path / "accept.py"
    script.write_text(
        "import importlib.util, sys\n"
        "import numpy as np\n"
        f"spec = importlib.util.spec_from_file_location('nwgen', {str(TOOL)!r})\n"
        "nwgen = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(nwgen)\n"
        "nwgen.install()\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "import toy\n"
        "row = dict(name='toy', function='toy:formula', inputs=(('A', 'f2', 'normal'), ('B', 'f2', 'normal')),\n"
        "           static=(), outputs=(('out', 'f2'),), filled=())\n"
        "table = nwgen.load_table()\n"
        "print(nwgen.body(table, row)[0])\n"
        "a = np.array([[3.0, 2.0], [1.0, 5.0], [4.0, 0.25]])\n"
        "b = np.array([[1.0, 4.0], [2.0, 8.0], [2.0, 0.5]])\n"
        f"np.savez({str(tmp_path / 'in.npz')!r}, A=a, B=b)\n"
        f"nwgen.evaluate_arrays(table, row, {str(tmp_path / 'in.npz')!r}, {str(tmp_path / 'out.npz')!r})\n"
        f"print('VALUES', np.load({str(tmp_path / 'out.npz')!r})['0/out/value'].tolist())\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr
    text, _, values = result.stdout.partition("VALUES ")
    inner = _inner(text)
    # Two run-time tests, each written once, and selections of r and of the entry of u.
    assert len(re.findall(r" > ", inner)) == 2 and inner.count(" ? ") == 3, inner
    assert "/" in inner and "0x1p+1" in inner
    # Point 0: 3 > 1, t = 6, r = 6 - 4 = 2, t > r so u = v t - w, u[1] = 12 - 4; r doubled.
    # Point 1: 1 > 2 is false, t = 2 / 8, r = 0.25 + 5; u stays v.
    # Point 2: 4 > 2, t = 1, r = 1 - 0.5, t > r, u[1] = 0.25 - 0.5.
    assert json.loads(values) == [[4.0, 8.0], [10.5, 5.0], [1.0, -0.25]]


def _toy_body(tmp_path, source):
    """The body of ``formula(A, B)`` of ``source``, two operands of three entries, results ``out`` and ``code``."""
    (tmp_path / "toy.py").write_text(source)
    script = tmp_path / "toy_body.py"
    script.write_text(
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('nwgen', {str(TOOL)!r})\n"
        "nwgen = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(nwgen)\n"
        "nwgen.install()\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "row = dict(name='toy', function='toy:formula', static=(), filled=(),\n"
        "           inputs=(('A', 'f3', 'normal'), ('B', 'f3', 'normal')), outputs=(('out', 'f'), ('code', 'i')))\n"
        "print(nwgen.body(nwgen.load_table(), row)[0])\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr
    return _inner(result.stdout)


def test_zero_minus_a_value_is_kept(tmp_path):
    """Taichi keeps ``0 - x``, which has no negative zero, so a body does not write ``-x``."""
    inner = _toy_body(tmp_path, (
        "from taichi.lang.expr import Expr\nfrom taichi.lang.impl import subscript\n"
        "def formula(A, B, native=False):\n"
        "    return 0 - subscript(None, A, 0), Expr(0, dtype='i32')\n"))
    assert re.search(r"= T\(0x0p\+0\) - v\d+;", inner), inner


def test_a_status_over_many_tests_keeps_the_operations_of_the_formula(tmp_path):
    """Eight independent tests are not searched for the smallest tree. The statements of the
    status, run as Python, give what the formula says for every outcome of the tests."""
    inner = _toy_body(tmp_path, (
        "from taichi.lang import ops\nfrom taichi.lang.expr import Expr\nfrom taichi.lang.impl import subscript\n"
        "def formula(A, B, native=False):\n"
        "    a = [subscript(None, A, k) for k in range(3)]\n    b = [subscript(None, B, k) for k in range(3)]\n"
        "    one, two, no = (Expr(v, dtype='i32') for v in (1, 2, 0))\n"
        "    first = ops.select((a[0] < b[0]) & (a[1] < b[1]) | (a[2] < b[2]), one, no)\n"
        "    second = ops.select(a[0] < b[1], ops.select(a[1] < b[2], one, two), no)\n"
        "    third = ops.select((a[2] < b[0]) & (second == 2), two, second)\n"
        "    code = ops.select(first == 1, third, ops.select(a[0] < b[2], ops.select(a[1] < b[0], two, one), no))\n"
        "    return ops.select(code == 2, a[0], b[0]), code\n"))
    statements = []
    for line in inner.splitlines():
        target, _, text = line.strip().rstrip(";").partition(" = ")
        statements.append((re.sub(r"^const \w+ |^\*", "", target), _python(text)))
    rng = np.random.default_rng(8)
    seen = set()
    for _ in range(400):
        A, B = rng.uniform(size=3), rng.uniform(size=3)
        values = {"A": A, "B": B, "true": True, "false": False}
        for target, text in statements:
            values[target] = eval(text, {}, values)  # pylint: disable=eval-used
        first = (A[0] < B[0] and A[1] < B[1]) or A[2] < B[2]
        second = (1 if A[1] < B[2] else 2) if A[0] < B[1] else 0
        third = 2 if A[2] < B[0] and second == 2 else second
        code = third if first else ((2 if A[1] < B[0] else 1) if A[0] < B[2] else 0)
        assert values["code"] == code and values["out"] == (A[0] if code == 2 else B[0])
        seen.add(code)
    assert seen == {0, 1, 2}


def _python(text):
    """A right-hand side of a body as a Python expression: ``c ? a : b`` is ``(a if c else b)``."""
    depth = 0
    for place, letter in enumerate(text):
        depth += (letter == "(") - (letter == ")")
        if letter == "?" and depth == 0:
            inside = 0
            for colon in range(place + 1, len(text)):
                inside += {"?": 1, "(": 1, ")": -1}.get(text[colon], 0)
                if text[colon] == ":":
                    if inside == 0:
                        condition, yes, no = text[:place], text[place + 1 : colon], text[colon + 1 :]
                        return f"({_python(yes.strip())} if {_python(condition.strip())} else {_python(no.strip())})"
                    inside -= 1
    if text.startswith("(") and text.endswith(")"):
        return _python(text[1:-1])
    return "not " + text[1:] if text.startswith("!") else text


# A formula with two run-time tests, one inside a side of the other. Both sides hold work of
# their own; the status reads a comparison made in the inner side.
_BRANCHES = """
from taichi.lang import ops
from taichi.lang.expr import Expr
from taichi.lang.impl import subscript
from taichi.lang.kernel_impl import func
@func
def pick(a, b, c):
    dt = a.element_type()
    code = Expr(0, dtype="i32")
    kept = a * b
    r = kept
    u = b
    if a > b:
        t = ops.sqrt(a - b) / c
        r = t / a + kept
        if t > c:
            w = ops.sqrt(t - c) / b
            u = w / t
            code = ops.select(w > a, Expr(1, dtype="i32"), Expr(0, dtype="i32"))
    else:
        s = ops.sqrt(b - a) / c
        r = s / b + kept
    return r, u, code
def formula(A, B, native=False):
    r, u, code = pick(subscript(None, A, 0), subscript(None, B, 0), subscript(None, A, 1))
    return r + u, code
"""


def test_a_side_with_work_of_its_own_is_a_branch(tmp_path):
    """The body, run as Python, returns what the formula says on every path. A side that is not
    taken is not computed: a square root or a quotient there that has no value does not matter."""
    inner = _toy_body(tmp_path, _BRANCHES)
    assert len(re.findall(r"^ +if \(b\d+\) \{$", inner, re.M)) == 2, inner
    # The status reads the two tests made inside the outer side: each is false where it is not made.
    assert len(re.findall(r"^ +b\d+ = false;$", inner, re.M)) == 3, inner
    # What both sides and the rest need is computed once, before the branch.
    assert re.search(r" \* ", inner.split("if (")[0]) and inner.count(" * ") == 1, inner
    program = "\n".join(_branch_python(inner))
    rng = np.random.default_rng(4)
    paths = set()
    for _ in range(400):
        a, b, c = (float(x) for x in rng.uniform(0.05, 2.0, 3))
        values = {"A": [a, c], "B": [b], "sqrt": _real_root}
        exec(program, values)  # pylint: disable=exec-used
        code, u = 0, b
        if a > b:
            t = _real_root(a - b) / c
            r = t / a + a * b
            if t > c:
                w = _real_root(t - c) / b
                u, code = w / t, int(w > a)
        else:
            r = _real_root(b - a) / c / b + a * b
        assert (values["out"], values["code"]) == (r + u, code)
        paths.add((a > b, a > b and t > c, code))
    assert paths == {(False, False, 0), (True, False, 0), (True, True, 0), (True, True, 1)}


def _real_root(x):
    assert x >= 0, "a side that is not taken was computed"
    return x**0.5


def _branch_python(inner):
    """The statements of a body as lines of Python."""
    depth = 0
    for line in inner.splitlines():
        line = line.strip()
        if line in ("}", "} else {"):
            depth -= 1
        if line == "} else {":
            yield "    " * depth + "else:"
        elif line.startswith("if ("):
            yield "    " * depth + f"if {line[4:-3]}:"
        elif " = " in line:
            target, _, text = line.rstrip(";").partition(" = ")
            text = _python(re.sub(r"T\((-?0x[^()]*)\)", lambda m: repr(float.fromhex(m.group(1))), text))
            text = text.replace("nw_sqrt", "sqrt").replace("true", "True").replace("false", "False")
            yield "    " * depth + re.sub(r"^const \w+ |^\*", "", target) + " = " + text
        if line.endswith("{"):
            depth += 1


def test_a_small_side_stays_a_selection(tmp_path):
    source = _BRANCHES.replace("ops.sqrt(a - b) / c", "a - b").replace("ops.sqrt(b - a) / c", "b - a")
    source = source.replace("ops.sqrt(t - c) / b", "t - c").replace("t / a", "t - a").replace("s / b", "s - b").replace("w / t", "w + t")
    inner = _toy_body(tmp_path, source)
    assert "if (" not in inner and " ? " in inner, inner


def test_what_is_accepted_is_written(tmp_path):
    """The counterpart of the refusals: an exact int beside a value, a multiplication by a
    literal zero and a typed constant are recorded."""
    script = tmp_path / "accept.py"
    script.write_text(
        "import importlib.util, sys, types\n"
        f"spec = importlib.util.spec_from_file_location('nwgen', {str(TOOL)!r})\n"
        "nwgen = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(nwgen)\n"
        "nwgen.install()\n"
        "toy = types.ModuleType('toy')\n"
        "exec('from taichi.lang.expr import Expr\\n"
        "def formula(A, native=False):\\n"
        "    return ((A * 0 + A * 16777216) * Expr(0.1, dtype=A.element_type()),)\\n', toy.__dict__)\n"
        "sys.modules['toy'] = toy\n"
        "row = dict(name='toy', function='toy:formula', inputs=(('A', 'f', 'normal'),), static=(),\n"
        "           outputs=(('out', 'f'),), filled=())\n"
        "print(nwgen.body(nwgen.load_table(), row)[0])\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr
    assert "* T(0x0p+0);" in result.stdout and "* T(0x1p+24);" in result.stdout
    assert "* T(0x1.999999999999ap-4);" in result.stdout


@pytest.mark.parametrize("change, message", [
    ({"inputs": (("A", "f3x", "normal"),)}, "operand signature"),
    ({"inputs": (("A", "f0", "normal"),)}, "operand signature"),
    ({"inputs": (("A", "i", "normal"),)}, "operand signature"),
    ({"inputs": (("A", "f3", "uniform"),)}, "test data"),
    ({"outputs": (("out", "g3"),)}, "result signature"),
    ({"outputs": (("A", "f3"),)}, "distinct identifiers"),
    ({"static": (("mode", (1, 2, 3)),)}, "two distinct values"),
    ({"fixed": (("A", "x"),)}, "is an operand"),
    ({"fixed": (("native", True),)}, "is native"),
    ({"fixed": (("mode", 1),), "static": (("mode", (1, 2)),)}, "named twice"),
    ({"fixed": (("mode", 0.5),)}, "a fixed keyword is"),
    ({"cpu": "sometimes"}, "cpu is inline or call"),
    ({"fast_reference": "result"}, "fast_reference is terms or operands"),
    ({"inputs": (("s", "i", "status"), ("A", "f3", "normal"))}, "first operand is of the element type"),
    ({"inputs": (("A", "f3", "normal"), ("s", "i", "normal"))}, "test data"),
    ({"inputs": (("A", "f3", "status"),)}, "test data"),
    ({"filled": ("status",)}, "filled names a result"),
    ({"points": ({"A": (1.0, 2.0)},)}, "a point of points gives 'A'"),
    ({"points": ({"B": (1.0, 2.0, 3.0)},)}, "a point of points gives 'B'"),
    ({"precise_points": ({"A": (1.0, 2.0, 3)},)}, "a point of precise_points gives 'A'"),
    ({"zero_sign": ("status",)}, "zero_sign names a result"),
    ({"folds": ("out",)}, "folds names something"),
    ({"fast_free": ("status",), "fast_invariant": ("exponential", {"f32": 64, "f64": 64})}, "fast_free names a result"),
    ({"fast_free": ("out",)}, "fast_invariant goes with fast_free"),
    ({"fast_invariant": ("exponential", {"f32": 64, "f64": 64})}, "fast_invariant goes with fast_free"),
    ({"fast_free": ("out",), "fast_invariant": ("eigen", {"f32": 64, "f64": 64})}, "fast_invariant is"),
    ({"fast_free": ("out",), "fast_invariant": ("exponential", {"f32": 64})}, "fast_invariant is"),
    ({"fast_free": ("out",), "fast_invariant": ("exponential", {"f32": 64, "f64": 0.5})}, "fast_invariant is"),
    ({"fast_unit": ("status",), "fast_reference": "operands"}, "fast_unit names a result"),
    ({"fast_unit": ("out",)}, "fast_unit is for fast_reference operands"),
    ({"inputs": (("A", "f3", "symmetric"),)}, "symmetric is for a square matrix"),
    ({"inputs": (("A", "f3x2", "symmetric"),)}, "symmetric is for a square matrix"),
])
def test_malformed_rows_are_refused(change, message):
    spec = importlib.util.spec_from_file_location("nwgen_rows_under_test", TOOL)
    nwgen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nwgen)
    row = dict(name="toy", function="toy:formula", inputs=(("A", "f3", "normal"),), static=(),
               outputs=(("out", "f3"), ("status", "i")), filled=("out",))
    nwgen.check_row(row)
    nwgen.check_row({**row, "points": ({"A": (1.0, -0.0, 3.0)},), "precise_points": ({},), "zero_sign": ("out",)})
    with pytest.raises(ValueError, match=message):
        nwgen.check_row({**row, **change})


# What a row's function inserts with native=True: (statement, what the generator says of it).
_NATIVE_FORMS = {
    "its own operation": ("return _native.insert('toy', (A, B), 'toy')", "accepted"),
    "another operation": ("return _native.insert('other', (A, B), 'toy')", "native=True inserts other"),
    "the operands in another order": ("return _native.insert('toy', (B, A), 'toy')", "does not pass the operands"),
    "an operand less": ("return _native.insert('toy', (A,), 'toy')", "does not pass the operands"),
    "nothing": ("pass", "inserts no native statement"),
}


@pytest.mark.parametrize("what", sorted(_NATIVE_FORMS))
def test_a_row_whose_function_inserts_something_else_is_refused(what, tmp_path):
    statement, message = _NATIVE_FORMS[what]
    source = ("from taichi.nw import _native\ndef formula(A, B, *, mode, native=False):\n"
              f"    if native:\n        {statement}\n    return A * B if mode == 'product' else A\n")
    script = tmp_path / "native_form.py"
    script.write_text(
        "import importlib.util, sys, types\n"
        f"spec = importlib.util.spec_from_file_location('nwgen', {str(TOOL)!r})\n"
        "nwgen = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(nwgen)\n"
        "nwgen.install()\n"
        "toy = types.ModuleType('toy')\n"
        f"exec({source!r}, toy.__dict__)\n"
        "sys.modules['toy'] = toy\n"
        "row = dict(name='toy', function='toy:formula', inputs=(('A', 'f', 'normal'), ('B', 'f', 'normal')),\n"
        "           static=(), fixed=(('mode', 'product'),), outputs=(('out', 'f'),), filled=())\n"
        "nwgen.check_row(row)\n"
        "table = nwgen.load_table()\n"
        "assert ' * ' in nwgen.body(table, row)[0].split('{')[-3]\n"
        "try:\n"
        "    nwgen.check_native_form(table, row)\n"
        "    print('accepted')\n"
        "except nwgen.Unrecordable as error:\n"
        "    print('refused:', error)\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr
    assert message in result.stdout, result.stdout


def test_routes_flags_and_cpu_default_of_the_table():
    table = _table()
    inverse = table.row("inverse3_det")
    assert [table.flags(inverse, static) for static in table.variants(inverse)] == [0, 1, 2, 3]
    assert table.variants(inverse)[1] == {"require_positive": True, "on_failure": "zero"}
    assert table.variants(table.row("pk1_to_pk2_pullback")) == [{}]
    assert table.shape("f9x9") == (9, 9) and table.shape("f") == () and table.shape("i") == ()
    for entry in table.GENERATED:
        for backend in ("x64", "arm64", "cuda"):
            assert table.route(entry["name"], backend, "f32") in ("inline", "native")
        for key in entry.get("routes", {}):
            assert table.ROUTES[(entry["name"],) + tuple(key)] == entry["routes"][key]
    assert table.route("no_such_operation", "cuda", "f64") == "inline"
    saved = dict(table.ROUTES)
    try:
        table.ROUTES.clear()
        table.ROUTES.update({("x", "cuda", "*"): "inline", ("x", "cuda", "f64"): "native"})
        table.ROUTES[("x", "cuda", "*", "A100")] = "native"
        assert table.route("x", "cuda", "f64") == "native" and table.route("x", "cuda", "f32") == "inline"
        assert table.route("x", "cuda", "f32", "A100") == "native"
        assert table.route("x", "cuda", "f32", "GB10") == "inline"
    finally:
        table.ROUTES.clear()
        table.ROUTES.update(saved)
    # On the CPU a body is inlined by default up to CPU_INLINE_OPERATIONS operations: the
    # inverse (42) is, the pull-back (934) stays a call.
    rows = (PUBLIC / "taichi/inc/nw_generated_ops.inc.h").read_text()
    assert table.CPU_INLINE_OPERATIONS == 200
    assert 'PER_NW_GENERATED_OP(inverse3_det, "f3x3 i", "f3x3 f i", false)' in rows
    assert 'PER_NW_GENERATED_OP(pk1_to_pk2_pullback, "f3x3 f9x9 f3x3", "f3x3 f9x9 i", true)' in rows


# ---- the comparison of the two forms (nw_native_compare) ----

# For the rows named by the arguments: the recorded formula evaluated in f32 as written, with
# products fused into sums, and with one operation or one operand entry changed. Prints per row
# how many changes were made, how many the comparison missed and how many changed no value.
_COMPARISON = """
import importlib.util, io, random, sys
import numpy as np

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

nwgen, nc = load("nwgen", sys.argv[1]), load("nc", sys.argv[2])
sys.setrecursionlimit(20000)
nwgen.install()
table = nwgen.load_table()

def rebuilt(outputs, change):
    memo = {}
    def go(n):
        if n not in memo:
            args = [go(arg) for arg in n.args]
            changed = change(n, args)
            memo[n] = changed if changed is not None else nwgen.node(n.op, n.dtype, *args, value=n.value) if args else n
        return memo[n]
    return [[go(n) for n in entries] for entries in outputs]

def fused(seed, share):
    rng = random.Random(seed)
    def change(n, args):
        products = [i for i in (0, 1) if n.op in ("add", "sub") and n.dtype == "f32" and args[i].op == "mul"]
        if not products or rng.random() > share:
            return None
        i = rng.choice(products)
        (a, b), c = args[i].args, args[1 - i]
        if n.op == "sub":
            a, c = (a, nwgen.node("neg", "f32", c)) if i == 0 else (nwgen.node("neg", "f32", a), c)
        return nwgen.node("fma", "f32", a, b, c)
    return lambda outputs: rebuilt(outputs, change)

def wrong(chosen, entry, data):
    def change(n, args):
        if n.order != chosen:
            return None
        if n.op != "load":
            return nwgen.node({"add": "sub", "sub": "add", "mul": "add", "div": "mul"}[n.op], n.dtype, *args)
        operand, k = n.value
        values = data[entry["inputs"][operand][0]]
        return nwgen.node("load", n.dtype, value=(operand, (k + 1) % (values.size // len(values))))
    return lambda outputs: rebuilt(outputs, change)

def evaluated(entry, data, rewrite=None):
    source, target = io.BytesIO(), io.BytesIO()
    np.savez(source, **data)
    source.seek(0)
    nwgen.evaluate_arrays(table, entry, source, target, rewrite)
    target.seek(0)
    return dict(np.load(target))

for name in sys.argv[3:]:
    entry = table.row(name)
    data, answers = nc.inputs(entry, np.float32, True)
    reference = evaluated(entry, data)
    results = lambda out: [out[f"0/{result}/value"] for result, _ in entry["outputs"]]
    def accepted(out, mode):
        try:
            nc.compare(entry, data, answers, results(reference), results(out), mode, reference)
        except AssertionError:
            return False
        return True
    assert accepted(reference, "bits") and accepted(reference, "fused")
    for seed, share in enumerate((1.0, 0.5, 0.2)):
        other = evaluated(entry, data, fused(seed, share))
        assert accepted(other, "fused") and not accepted(other, "bits"), (name, seed)
    nodes = []
    def collect(outputs):
        rebuilt(outputs, lambda n, args: nodes.append((n.order, n.op, n.dtype)))
        return outputs
    evaluated(entry, data, collect)
    rng = random.Random(3)
    count = missed = same = 0
    for kinds in (("add", "sub", "mul", "div"), ("load",)):
        chosen = [order for order, op, dtype in nodes if op in kinds and dtype == "f32"]
        for order in rng.sample(chosen, 10):
            other = evaluated(entry, data, wrong(order, entry, data))
            count += 1
            if accepted(other, "fused"):
                equal = accepted(other, "bits")
                same += equal
                missed += not equal
    print("ROW", name, count, missed, same)
"""


def test_the_comparison_accepts_another_rounding_and_rejects_a_wrong_operation(tmp_path):
    """The bound that f32 bodies are held to on CUDA without fast math: sums into which products
    are fused are within it, although their bits differ, and a body with one wrong operation or
    one wrong operand entry is outside unless the change alters no value at any test point."""
    script = tmp_path / "comparison.py"
    script.write_text(_COMPARISON)
    rows = ["fbar_deformation_4", "two_point_tangent_apply_6x6", "surface_frame_tri3", "element_cfl_point_4"]
    compare = pathlib.Path(__file__).with_name("nw_native_compare.py")
    result = subprocess.run([sys.executable, str(script), str(TOOL), str(compare), *rows],
                            capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr
    found = [line.split()[1:] for line in result.stdout.splitlines() if line.startswith("ROW ")]
    assert [name for name, *_ in found] == rows
    for name, count, missed, same in found:
        # No value changes where the operation feeds only a test that stays on its side, or
        # where the other factor is zero.
        assert int(count) == 20 and int(missed) == 0 and int(same) <= 5, (name, count, missed, same)


def test_evaluation_of_several_operations_in_one_call(tmp_path):
    a = np.eye(3)[None] * np.array([2.0, 4.0])[:, None, None]
    np.savez(tmp_path / "a.npz", A=a)
    np.savez(tmp_path / "b.npz", C=np.eye(6)[None], X=np.arange(6.0)[None])
    files = [str(tmp_path / name) for name in ("a.npz", "a_out.npz", "b.npz", "b_out.npz")]
    result = _tool("--evaluate", "inverse3_det", *files[:2], "tensor4_apply_6x6", *files[2:])
    assert result.returncode == 0, result.stderr
    assert np.load(files[1])["0/det/value"].tolist() == [8.0, 64.0]
    assert np.load(files[3])["0/Y/value"].tolist() == [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_svd3_jacobi_small_values_and_nonfinite(tmp_path, dtype):
    info = np.finfo(dtype)
    matrices = np.zeros((7, 3, 3), dtype=dtype)
    matrices[0] = np.diag([1, info.eps, info.eps**2])
    matrices[1] = np.diag([info.tiny / 2, -info.tiny / 4, 0])
    matrices[3:6, 1, 2] = [np.nan, np.inf, -np.inf]
    matrices[6] = 3.4e38 if dtype == np.float32 else 1e308
    source, target = tmp_path / "in.npz", tmp_path / "out.npz"
    np.savez(source, F=matrices)
    result = _tool("--evaluate", "svd3_jacobi", str(source), str(target))
    assert result.returncode == 0, result.stderr
    with np.load(target) as out:
        np.testing.assert_array_equal(out["0/status/value"], [0, 0, 0, 2, 2, 2, 0])
        assert np.isposinf(out["0/s/value"][6, 0])
        expected = abs(np.diagonal(matrices[:3], axis1=1, axis2=2))
        np.testing.assert_allclose(out["0/s/value"][:3], expected, rtol=4 * info.eps, atol=0)
        for name in ("U", "s", "V"):
            assert np.all(out[f"0/{name}/value"][3:6] == 0)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_svd3_jacobi_completion_sort_and_sweeps(tmp_path, dtype):
    from tests.python._nw_svd3_cases import jacobi_cases

    matrices = jacobi_cases(dtype)
    source, target = tmp_path / "in.npz", tmp_path / "out.npz"
    np.savez(source, F=matrices)
    result = _tool("--evaluate", "svd3_jacobi", str(source), str(target))
    assert result.returncode == 0, result.stderr
    with np.load(target) as out:
        assert np.all(out["0/status/value"] == 0)
        u, s, v = (out[f"0/{key}/value"].astype(np.float64) for key in ("U", "s", "V"))
    tol = 16 * np.finfo(dtype).eps
    for left, values, right, matrix in zip(u, s, v, matrices.astype(np.float64)):
        assert values[0] >= values[1] >= values[2] >= 0
        np.testing.assert_allclose(left.T @ left, np.eye(3), atol=tol, rtol=0)
        np.testing.assert_allclose(right.T @ right, np.eye(3), atol=tol, rtol=0)
        reference = np.linalg.svd(matrix, compute_uv=False)
        np.testing.assert_allclose(values, reference, atol=tol * reference[0], rtol=0)
        np.testing.assert_allclose((left * values) @ right.T, matrix, atol=tol * abs(matrix).max(), rtol=0)
