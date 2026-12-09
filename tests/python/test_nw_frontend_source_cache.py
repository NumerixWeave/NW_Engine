# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Source and position-info records of the Python frontend.

Each `Kernel` and `Func` keeps the source text it was transformed from and
the position-info strings built from it. These tests check that compile
errors, debug messages and compiled results stay exactly as when the source
is read and the strings are built afresh on every transform.
"""

import linecache
import os
import re
import sys
import traceback
from inspect import currentframe, getframeinfo

import pytest

import taichi as ti
from taichi.lang import kernel_impl
from taichi.lang.ast import ast_transformer_utils
from tests import test_utils


def _record(decorated):
    """The source record of a decorated kernel or ti.func, or None."""
    owner = getattr(decorated, "_primal", None) or decorated.func
    return owner.__dict__.get("_nw_function_source")


def _without_records(monkeypatch):
    """Read the source and build position info afresh on every transform."""

    def fresh_source(owner):
        return kernel_impl._FunctionSource(owner.func)

    monkeypatch.setattr(kernel_impl, "_get_function_source", fresh_source)
    monkeypatch.setattr(
        ast_transformer_utils.ASTTransformerContext,
        "get_pos_info",
        ast_transformer_utils.ASTTransformerContext._build_pos_info,
    )


def _wrong_call_kernel():

    @ti.func
    def two(a, b):
        return a + b

    # fmt: off
    @ti.func
    def calls_two_wrongly(x):
        return two(x,
                   x,
                   x)
    # fmt: on

    @ti.kernel
    def wrong_call() -> ti.i32:
        s = 0
        for i in range(3):
            s += calls_two_wrongly(i)
        return s

    return wrong_call


WRONG_CALL_MESSAGE = """
File "{file}", line {L_CALLER}, in wrong_call:
            s += calls_two_wrongly(i)
                 ^^^^^^^^^^^^^^^^^^^^
File "{file}", line {L_CALLEE}, in calls_two_wrongly:
        return two(x,
               ^^^^^^
                   x,
                   ^^
                   x)
                   ^^
Too many arguments. Expected (a : <class 'inspect._empty'>, b : <class 'inspect._empty'>), got (x, x, x)."""


def _block_header_kernel():
    # fmt: off
    @ti.kernel
    def block_header():
        for i in range(1,
                       2,
                       3):
            a = 1
            b = 2
    # fmt: on

    return block_header


BLOCK_HEADER_MESSAGE = """
File "{file}", line {L_FOR}, in block_header:
        for i in range(1,
        ^^^^^^^^^^^^^^^^^
                       2,
                       ^^
                       3):
                       ^^^
Range should have 1 or 2 arguments, found 3"""


def _expected(template):
    with open(__file__) as f:
        source = f.read().splitlines()

    def line_of(text):
        # The first match is the code; the templates below it quote it again.
        return next(i + 1 for i, line in enumerate(source) if line.strip() == text)

    return template.format(
        file=__file__,
        L_CALLER=line_of("s += calls_two_wrongly(i)"),
        L_CALLEE=line_of("return two(x,"),
        L_FOR=line_of("for i in range(1,"),
    )


def _normalise_xx(msg):
    # Values printed for the argument list differ between Taichi expression
    # objects; only the position text is under test.
    return re.sub(r"got \(.*\)\.$", "got (x, x, x).", msg, flags=re.S)


@pytest.mark.parametrize(
    "make, error, template",
    [
        (_wrong_call_kernel, ti.TaichiSyntaxError, WRONG_CALL_MESSAGE),
        (_block_header_kernel, ti.TaichiCompilationError, BLOCK_HEADER_MESSAGE),
    ],
    ids=["inlined-multiline-call", "multiline-for-header"],
)
@test_utils.test(arch=ti.cpu)
def test_compile_error_text_is_unchanged(make, error, template, monkeypatch):
    kernel = make()
    with pytest.raises(error) as first:
        kernel()
    msg = first.value.args[0]
    assert _normalise_xx(msg) == _expected(template)
    record = _record(kernel)
    assert record is not None
    ti.reset()
    ti.init(arch=ti.cpu)
    with pytest.raises(error) as warm:
        kernel()
    assert _record(kernel) is record
    assert warm.value.args[0] == msg
    _without_records(monkeypatch)
    fresh_kernel = make()
    with pytest.raises(error) as fresh:
        fresh_kernel()
    assert fresh.value.args[0] == msg


@test_utils.test(arch=ti.cpu)
def test_template_instances_share_position_text():
    @ti.func
    def add(x, k: ti.template()):
        return x + k

    @ti.kernel
    def summed(n: ti.template()) -> ti.i32:
        s = 0
        for j in ti.static(range(4)):
            s += add(j, j)
        s += add(n, 1)
        s += add(n, 2)
        return s

    assert summed(10) == 0 + 2 + 4 + 6 + 11 + 12
    assert summed(20) == 0 + 2 + 4 + 6 + 21 + 22
    func_record = _record(add)
    kernel_record = _record(summed)
    sizes = (len(func_record.pos_info), len(kernel_record.pos_info))
    assert all(sizes)
    # Six call sites in two instances: one record and one string per node.
    ti.reset()
    ti.init(arch=ti.cpu)
    assert summed(10) == 35
    assert _record(add) is func_record
    assert _record(summed) is kernel_record
    assert (len(func_record.pos_info), len(kernel_record.pos_info)) == sizes


@test_utils.test(arch=ti.cpu)
def test_inlined_function_error_through_static_loop():
    frameinfo = getframeinfo(currentframe())

    @ti.func
    def pick(v, i: ti.template()):
        return v[i] + missing_name_in_pick

    @ti.kernel
    def through_static() -> ti.i32:
        v = ti.Vector([1, 2, 3])
        s = 0
        for i in ti.static(range(3)):
            s += pick(v, i)
        return s

    with pytest.raises(ti.TaichiNameError) as e:
        through_static()
    base, file = frameinfo.lineno, frameinfo.filename
    assert e.value.args[0] == (
        f'\nFile "{file}", line {base + 11}, in through_static:\n'
        "            s += pick(v, i)\n"
        "                 ^^^^^^^^^^\n"
        f'File "{file}", line {base + 4}, in pick:\n'
        "        return v[i] + missing_name_in_pick\n"
        "                      ^^^^^^^^^^^^^^^^^^^^\n"
        'Name "missing_name_in_pick" is not defined'
    )


@test_utils.test(arch=ti.cpu)
def test_factory_kernels_keep_their_own_values():
    def make_kernel(c):
        @ti.kernel
        def const() -> ti.i32:
            return c

        return const

    def make_func(c):
        @ti.func
        def scaled(x):
            return c * x

        return scaled

    k1, k2 = make_kernel(1), make_kernel(2)
    f3, f5 = make_func(3), make_func(5)

    @ti.kernel
    def use_both() -> ti.i32:
        return f3(1) + f5(10)

    for _ in range(2):
        assert (k1(), k2(), use_both()) == (1, 2, 53)
        ti.reset()
        ti.init(arch=ti.cpu)
    assert _record(k1) is not _record(k2)
    assert _record(k1).text == _record(k2).text


@test_utils.test(arch=ti.cpu)
def test_closure_value_is_read_at_each_transform():
    def make():
        c = 1

        @ti.kernel
        def read_c() -> ti.i32:
            return c

        def set_c(v):
            nonlocal c
            c = v

        return read_c, set_c

    read_c, set_c = make()
    assert read_c() == 1
    record = _record(read_c)
    set_c(7)
    ti.reset()
    ti.init(arch=ti.cpu)
    assert read_c() == 7
    assert _record(read_c) is record


def _exec_kernel(path, text):
    with open(path, "w") as f:
        f.write(text)
    namespace = {"ti": ti, "value_given_v1": -1}
    exec(compile(text, str(path), "exec"), namespace)
    return namespace["k"]


KERNEL_V1 = """
@ti.kernel
def k() -> ti.i32:
    return 2 + value_given_v1
"""

KERNEL_V2 = """
@ti.kernel
def k() -> ti.i32:
    return 2 + not_defined_v2
"""

KERNEL_V3 = """
@ti.kernel
def k() -> ti.i32:
    return 30 + 3
"""


@test_utils.test(arch=ti.cpu)
def test_redefined_kernel_gets_new_source(tmp_path):
    path = tmp_path / "redefined_kernel.py"
    k1 = _exec_kernel(path, KERNEL_V1)
    assert k1() == 1
    # Same file, same name and node positions, new text.
    k2 = _exec_kernel(path, KERNEL_V2)
    with pytest.raises(ti.TaichiNameError) as e:
        k2()
    assert e.value.args[0] == (
        f'\nFile "{path}", line 4, in k:\n'
        "    return 2 + not_defined_v2\n"
        "               ^^^^^^^^^^^^^^\n"
        'Name "not_defined_v2" is not defined'
    )
    k3 = _exec_kernel(path, KERNEL_V3)
    assert k3() == 33
    assert _record(k3) is not _record(k1)


@test_utils.test(arch=ti.cpu)
def test_changed_file_is_read_again(tmp_path):
    # As with linecache, a function whose file changes on disk is
    # transformed from the new text at its next compile.
    path = tmp_path / "changed_file.py"
    k = _exec_kernel(path, KERNEL_V1)
    assert k() == 1
    st = os.stat(path)
    path.write_text(KERNEL_V1.replace("2 +", "8 +"))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    ti.reset()
    ti.init(arch=ti.cpu)
    assert k() == 7


@test_utils.test(arch=ti.cpu)
def test_changed_linecache_entry_is_read_again(monkeypatch):
    filename = "<nw-linecache-kernel>"
    namespace = {"ti": ti, "value_given_v1": -1}
    exec(compile(KERNEL_V1, filename, "exec"), namespace)
    k = namespace["k"]
    for source, expected in [(KERNEL_V1, 1), (KERNEL_V3, 33)]:
        entry = (len(source), None, source.splitlines(keepends=True), filename)
        monkeypatch.setitem(linecache.cache, filename, entry)
        assert k() == expected
        ti.reset()
        ti.init(arch=ti.cpu)


@test_utils.test(arch=ti.cpu)
def test_replaced_code_is_read_again():
    @ti.kernel
    def k() -> ti.i32:
        return 1

    def replacement() -> ti.i32:
        return 2

    assert k() == 1
    k._primal.func.__code__ = replacement.__code__
    ti.reset()
    ti.init(arch=ti.cpu)
    assert k() == 2


@test_utils.test(arch=ti.cpu)
def test_records_do_not_grow_over_init_cycles():
    @ti.func
    def inc(x):
        return x + 1

    @ti.kernel
    def run(n: ti.i32) -> ti.i32:
        s = 0
        for i in range(n):
            s += inc(i)
        return s

    assert run(4) == 10
    record_ids = (id(_record(inc)), id(_record(run)))
    sizes = (len(_record(inc).pos_info), len(_record(run).pos_info))
    for _ in range(20):
        ti.reset()
        ti.init(arch=ti.cpu)
        assert run(4) == 10
        assert (id(_record(inc)), id(_record(run))) == record_ids
        assert (len(_record(inc).pos_info), len(_record(run).pos_info)) == sizes


OUT_OF_BOUND_MESSAGE = """
(kernel=write_at_c{{counter}}_{instance}) Accessing field (S{{snode}}place<i32>) of size (8, 16) with indices (3, {index})
File "{file}", line {line}, in write_at:
        x[3, n] = 1
        ^^^^^^^
"""


@test_utils.test(require=ti.extension.assertion, debug=True, gdb_trigger=False, arch=ti.cpu)
def test_debug_out_of_bound_message_is_unchanged():
    frameinfo = getframeinfo(currentframe())
    x = ti.field(ti.i32, shape=(8, 16))

    @ti.kernel
    def write_at(n: ti.template()):
        x[3, n] = 1

    messages = []
    for index in (16, 17):
        with pytest.raises(RuntimeError) as e:
            write_at(index)
        messages.append(str(e.value))
    for instance, (index, msg) in enumerate(zip((16, 17), messages)):
        expected = OUT_OF_BOUND_MESSAGE.format(
            instance=instance, index=index, file=frameinfo.filename, line=frameinfo.lineno + 5
        )
        # The kernel counter and the SNode id depend on what ran before.
        msg = re.sub(r"_c\d+_", "_c{counter}_", msg, count=1)
        msg = re.sub(r"\(S\d+place<", "(S{snode}place<", msg, count=1)
        assert msg == expected


@test_utils.test(arch=ti.cpu)
def test_inlined_lookups_stat_source_once_per_compile(tmp_path, monkeypatch):
    path = str(tmp_path / "add_one.py")
    source = "@ti.func\ndef add_one(x):\n    return x + 1\n"
    with open(path, "w") as f:
        f.write(source)
    namespace = {"ti": ti}
    exec(compile(source, path, "exec"), namespace)
    add_one = namespace["add_one"]

    @ti.kernel
    def repeat(n: ti.template()) -> ti.i32:
        x = n
        for i in ti.static(range(8)):
            x = add_one(x)
        return x

    assert repeat(0) == 8
    calls = 0
    original_stat = os.stat

    def count_stat(filename, *args, **kwargs):
        nonlocal calls
        if filename == path:
            calls += 1
        return original_stat(filename, *args, **kwargs)

    monkeypatch.setattr(os, "stat", count_stat)
    assert repeat(1) == 9
    assert calls == 1

    with open(path, "w") as f:
        f.write(source.replace("x + 1", "x + 10"))
    assert repeat(2) == 82


@pytest.mark.parametrize("limit", [None, 0, 4, 100])
def test_traceback_text_matches_extract_stack(monkeypatch, limit):
    from taichi.lang.util import get_traceback

    monkeypatch.setattr(sys, "tracebacklimit", limit, raising=False)

    def original(stacklevel):
        return "".join(traceback.format_list(traceback.extract_stack()[: -1 - stacklevel]))

    def nested(capture, depth, remaining):
        if remaining:
            return nested(capture, depth, remaining - 1)
        return capture(depth)

    for depth in (0, 1, 4, 1000):
        expected, actual = [nested(capture, depth, 6) for capture in (original, get_traceback)]
        assert actual == expected


def test_warm_traceback_does_not_stat(monkeypatch):
    from taichi.lang.util import get_traceback

    calls = []
    original_stat = os.stat

    def count_stat(path, *args, **kwargs):
        calls.append(path)
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(sys, "tracebacklimit", None, raising=False)
    assert get_traceback(stacklevel=0)
    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", count_stat)
        for _ in range(3):
            get_traceback(stacklevel=0)
    assert calls == []


def test_class_statement_skips_frame_inspection(monkeypatch):
    monkeypatch.delitem(linecache.cache, __file__, raising=False)

    def unexpected_inspection(*args, **kwargs):
        pytest.fail("the class statement is available from its file")

    monkeypatch.setattr(kernel_impl.inspect, "getframeinfo", unexpected_inspection)

    class Example:
        inside = kernel_impl._inside_class(2)

    assert Example.inside
    assert not kernel_impl._inside_class(1)
