# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
import gc
import weakref

import pytest

import taichi as ti
from taichi.lang import impl
from tests import test_utils


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
@test_utils.test(arch=ti.cpu)
def test_collect_after_reset(monkeypatch):
    old = ti.ndarray(ti.i32, shape=1)
    builder = ti.linalg.SparseMatrixBuilder(1, 1, max_num_triplets=1)
    old_ref, builder_ref = weakref.ref(old), weakref.ref(builder)
    ti.reset()
    ti.init(arch=ti.cpu)
    a, b = (ti.ndarray(ti.i32, shape=1) for _ in range(2))
    a[0], b[0] = 11, 22

    # Observe stale requests even when the allocator does not reuse an address.
    calls = []
    with monkeypatch.context() as patch:
        patch.setattr(type(impl.get_runtime().prog), "delete_ndarray", lambda prog, arr: calls.append("scalar"))
        patch.setattr(type(builder.ptr), "delete_ndarray", lambda ptr, prog: calls.append("builder"))
        del old, builder
        gc.collect()

    assert old_ref() is None and builder_ref() is None
    assert calls == []
    assert (a[0], b[0]) == (11, 22)
    a[0], b[0] = 33, 44
    assert (a[0], b[0]) == (33, 44)
