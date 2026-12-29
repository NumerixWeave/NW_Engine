# Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.
import pytest

import taichi as ti
from taichi.lang import impl
from tests import test_utils


@test_utils.test()
def test_check_field_not_placed():
    a = ti.field(ti.i32)

    @ti.kernel
    def foo():
        pass

    with pytest.raises(RuntimeError, match=r"These field\(s\) are not placed.*"):
        foo()


@test_utils.test()
def test_check_grad_field_not_placed():
    a = ti.field(ti.f32, needs_grad=True)
    ti.root.dense(ti.i, 1).place(a)

    @ti.kernel
    def foo():
        pass

    with pytest.raises(
        RuntimeError,
        match=r"These field\(s\) requrie `needs_grad=True`, however their grad field\(s\) are not placed.*",
    ):
        foo()


@test_utils.test()
def test_check_grad_vector_field_not_placed():
    b = ti.Vector.field(3, ti.f32, needs_grad=True)
    ti.root.dense(ti.i, 1).place(b)

    @ti.kernel
    def foo():
        pass

    with pytest.raises(
        RuntimeError,
        match=r"These field\(s\) requrie `needs_grad=True`, however their grad field\(s\) are not placed.*",
    ):
        foo()


@test_utils.test()
def test_check_grad_matrix_field_not_placed():
    c = ti.Matrix.field(2, 3, ti.f32, needs_grad=True)
    ti.root.dense(ti.i, 1).place(c)

    @ti.kernel
    def foo():
        pass

    with pytest.raises(
        RuntimeError,
        match=r"These field\(s\) requrie `needs_grad=True`, however their grad field\(s\) are not placed.*",
    ):
        foo()


@test_utils.test()
def test_check_grad_struct_field_not_placed():
    d = ti.Struct.field(
        {
            "pos": ti.types.vector(3, float),
            "vel": ti.types.vector(3, float),
            "acc": ti.types.vector(3, float),
            "mass": ti.f32,
        },
        needs_grad=True,
    )
    ti.root.dense(ti.i, 1).place(d)

    @ti.kernel
    def foo():
        pass

    with pytest.raises(
        RuntimeError,
        match=r"These field\(s\) requrie `needs_grad=True`, however their grad field\(s\) are not placed.*",
    ):
        foo()


@test_utils.test()
def test_check_dual_field_not_placed():
    a = ti.field(ti.f32, needs_dual=True)
    ti.root.dense(ti.i, 1).place(a)

    @ti.kernel
    def foo():
        pass

    with pytest.raises(
        RuntimeError,
        match=r"These field\(s\) requrie `needs_dual=True`, however their dual field\(s\) are not placed.*",
    ):
        foo()


@test_utils.test()
def test_check_dual_vector_field_not_placed():
    b = ti.Vector.field(3, ti.f32, needs_dual=True)
    ti.root.dense(ti.i, 1).place(b)

    @ti.kernel
    def foo():
        pass

    with pytest.raises(
        RuntimeError,
        match=r"These field\(s\) requrie `needs_dual=True`, however their dual field\(s\) are not placed.*",
    ):
        foo()


@test_utils.test()
def test_check_dual_matrix_field_not_placed():
    c = ti.Matrix.field(2, 3, ti.f32, needs_dual=True)
    ti.root.dense(ti.i, 1).place(c)

    @ti.kernel
    def foo():
        pass

    with pytest.raises(
        RuntimeError,
        match=r"These field\(s\) requrie `needs_dual=True`, however their dual field\(s\) are not placed.*",
    ):
        foo()


@test_utils.test()
def test_check_dual_struct_field_not_placed():
    d = ti.Struct.field(
        {
            "pos": ti.types.vector(3, float),
            "vel": ti.types.vector(3, float),
            "acc": ti.types.vector(3, float),
            "mass": ti.f32,
        },
        needs_dual=True,
    )
    ti.root.dense(ti.i, 1).place(d)

    @ti.kernel
    def foo():
        pass

    with pytest.raises(
        RuntimeError,
        match=r"These field\(s\) requrie `needs_dual=True`, however their dual field\(s\) are not placed.*",
    ):
        foo()


@test_utils.test()
def test_check_matrix_field_member_shape():
    a = ti.Matrix.field(2, 2, ti.i32)
    ti.root.dense(ti.i, 10).place(a.get_scalar_field(0, 0))
    ti.root.dense(ti.i, 11).place(a.get_scalar_field(0, 1))
    ti.root.dense(ti.i, 10).place(a.get_scalar_field(1, 0))
    ti.root.dense(ti.i, 11).place(a.get_scalar_field(1, 1))

    @ti.kernel
    def foo():
        pass

    with pytest.raises(RuntimeError, match=r"Members of the following field have different shapes.*"):
        foo()


def _count_materialize(monkeypatch):
    runtime = impl.get_runtime()
    calls = []
    materialize = runtime.materialize

    def counted():
        calls.append(1)
        materialize()

    monkeypatch.setattr(runtime, "materialize", counted)
    return calls


@test_utils.test()
def test_checks_run_only_when_fields_are_pending(monkeypatch):
    x = ti.field(ti.i32, shape=4)

    @ti.kernel
    def fill(f: ti.template(), v: ti.i32):
        for i in f:
            f[i] = v

    calls = _count_materialize(monkeypatch)
    fill(x, 1)
    assert len(calls) == 1
    for v in range(3):
        fill(x, v)
        ti.sync()
    assert len(calls) == 1

    # Fields under ti.root, seen first by a kernel call and then by ti.sync().
    y = ti.field(ti.i32, shape=5)
    fill(y, 7)
    assert len(calls) == 2
    z = ti.field(ti.i32, shape=6)
    ti.sync()
    assert len(calls) == 3
    fill(z, 8)

    # A tree of its own: the builder is finalized, but its field is not checked yet.
    w = ti.field(ti.i32)
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, 7).place(w)
    builder.finalize()
    fill(w, 9)
    assert len(calls) == 4

    fill(x, 6)
    ti.sync()
    assert len(calls) == 4
    for f, v in ((x, 6), (y, 7), (z, 8), (w, 9)):
        assert (f.to_numpy() == v).all()


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("case", ["field", "grad", "dual", "shape", "builder"])
@test_utils.test()
def test_failed_check_is_reported_again(case, warm):
    @ti.kernel
    def foo():
        pass

    if warm:
        foo()

    if case == "field":
        x = ti.field(ti.i32)
        message = "are not placed"
    elif case in ("grad", "dual"):
        x = ti.field(ti.f32, needs_grad=case == "grad", needs_dual=case == "dual")
        ti.root.dense(ti.i, 1).place(x)
        message = f"their {case} field"
    elif case == "shape":
        x = ti.Matrix.field(1, 2, ti.i32)
        ti.root.dense(ti.i, 10).place(x.get_scalar_field(0, 0))
        ti.root.dense(ti.i, 11).place(x.get_scalar_field(0, 1))
        message = "have different shapes"
    else:
        x = ti.field(ti.i32)
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, 3).place(x)
        message = "is not finalized"

    for call in (foo, ti.sync, foo, ti.sync):
        with pytest.raises(RuntimeError, match=message):
            call()

    if case == "builder":
        builder.finalize()
        foo()
        ti.sync()
        assert x.shape == (3,)
