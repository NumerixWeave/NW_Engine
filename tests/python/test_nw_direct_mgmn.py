"""Run with mpiexec and one visible CUDA device per process."""

import ctypes as ct
import os
from unittest.mock import patch

import numpy as np
import pytest

import taichi as ti
from taichi.lang.exception import TaichiRuntimeError
from taichi.nw import _cudss, _direct
from taichi.nw.linalg import FieldLayoutError
from tests import test_utils


class _Id(ct.Structure):
    _fields_ = [("internal", ct.c_byte * 128)]


def _nccl(world):
    lib = ct.CDLL("libnccl.so.2", mode=ct.RTLD_GLOBAL)
    uid = _Id()
    if world.rank == 0:
        assert lib.ncclGetUniqueId(ct.byref(uid)) == 0
    uid = _Id.from_buffer_copy(world.bcast(bytes(uid), root=0))
    device = ct.c_void_p()
    lib.ncclCommInitRank.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, _Id, ct.c_int]
    assert lib.ncclCommInitRank(ct.byref(device), world.size, uid, world.rank) == 0
    return lib, device


def _array(data, dtype=ti.f64, field=False):
    host = np.asarray(data, np.int32 if dtype == ti.i32 else np.float64)
    result = (ti.field if field else ti.ndarray)(dtype, shape=host.shape)
    result.from_numpy(host)
    return result


@test_utils.test(arch=ti.cuda, fast_math=False)
@pytest.mark.parametrize("kind", ["general", "symmetric"])
@pytest.mark.parametrize("field", [False, True])
def test_distributed_direct(kind, field):
    layer = os.getenv("TI_CUDSS_COMM_LAYER")
    if not layer or not os.getenv("TI_CUDSS_LIBRARY"):
        pytest.skip("Set TI_CUDSS_LIBRARY and TI_CUDSS_COMM_LAYER")
    MPI = pytest.importorskip("mpi4py.MPI")
    try:
        _cudss._load()
        ct.CDLL(layer)
    except (OSError, TaichiRuntimeError) as exc:
        pytest.skip(str(exc))

    world = MPI.COMM_WORLD.Dup()
    gates = world.Dup()
    host = device = MPI._addressof(world)
    lib = None
    try:
        if "nccl" in layer.lower():
            lib, comm = _nccl(world)
            device = ct.addressof(comm)

        def reduce_max(values):
            src = np.asarray(values, dtype=np.float64)
            dst = np.empty_like(src)
            gates.Allreduce(src, dst, op=MPI.MAX)
            return dst.tolist()

        n = 16 * world.size + 1
        lo, hi = (r * n // world.size for r in (world.rank, world.rank + 1))
        a = np.diag(np.full(n, 5.)) - np.eye(n, k=1) - np.eye(n, k=-1)
        if kind == "general":
            a -= np.eye(n, k=1)
        local = a[lo:hi]
        rows, cols = np.nonzero(local)
        ptr = np.r_[0, np.cumsum(np.bincount(rows))]
        expected = np.arange(1., n + 1)
        values = _array(local[rows, cols], field=field)
        x = _array(np.zeros(hi - lo), field=field)
        b = _array(local @ expected, field=field)
        wrong = _array(np.zeros(hi - lo + 1))
        with ti.nw.sparse.DirectSolver(
            _array(ptr, ti.i32), _array(cols, ti.i32), n=n, rows=(lo, hi), matrix_type=kind,
            comm_layer=layer, comm_host=host, comm_device=device, reduce_max=reduce_max,
        ) as solver:
            for bad, status in ((0., 19), (np.nan, 2)):
                data = local[rows, cols]
                if world.rank == world.size - 1:
                    data[rows == 0] = bad
                values.from_numpy(data)
                assert world.allgather(solver.analyse(values)) == [status] * world.size
            values.from_numpy(local[rows, cols])
            assert solver.analyse(values) == 0
            assert solver.factorise(values) == 0
            if world.rank == 0:
                with pytest.raises(FieldLayoutError):
                    solver.solve(wrong, x)
            else:
                with pytest.raises(TaichiRuntimeError, match="rank 0 failed"):
                    solver.solve(b, x)
            for update in (False, True):
                if update:
                    local[np.arange(hi - lo), np.arange(lo, hi)] *= -1
                    values.from_numpy(local[rows, cols])
                    b.from_numpy(local @ expected)
                    assert solver.refactorise(values) == 0
                assert solver.solve(b, x) == 0
                diag = solver.diagnostics()
                assert diag["rows"] == (lo, hi)
                assert diag["rank"] == world.rank and diag["size"] == world.size
                assert len(set(world.allgather(diag["eta"]))) == 1
                assert diag["eta"] <= 4e-14
                if kind == "symmetric":
                    assert diag["inertia"] == ((0, n) if update else (n, 0))
                np.testing.assert_allclose(x.to_numpy(), expected[lo:hi], rtol=4e-14)
        solver.close()

        if kind == "general" and not field:
            options = dict(rows=(lo, hi), comm_layer=layer, comm_host=host,
                           comm_device=device, reduce_max=reduce_max)
            if world.size > 1:
                indices = _array(ptr, ti.i32), _array(cols, ti.i32)
                for name, value in (("matrix_type", "symmetric"), ("check", False), ("check_tol", 0.)):
                    extra = {name: value} if world.rank == 0 else {}
                    with pytest.raises(ValueError, match=name):
                        ti.nw.sparse.DirectSolver(*indices, n=n, **options, **extra)
                _asymmetric_exit(world.rank, indices, n, options, values, b, x)
            if world.rank == 0:
                local[0] = 0
            rows, cols = np.nonzero(local)
            ptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=hi-lo))]
            with ti.nw.sparse.DirectSolver(_array(ptr, ti.i32), _array(cols, ti.i32), n=n, **options) as empty:
                values = _array(local[rows, cols])
                assert empty.analyse(values) == 0
                assert empty.factorise(values) == 19
            if world.size == 1:
                _single_rank_cases(options)
    finally:
        if lib is not None:
            assert lib.ncclCommDestroy(comm) == 0
        gates.Free()
        world.Free()



def _single_rank_cases(options):
    from tests.python.test_nw_direct_solver import _scaled_system

    options = dict(options, rows=(0, 2))
    with ti.nw.sparse.DirectSolver(_array([0, 2, 4], ti.i32), _array([0, 1, 0, 1], ti.i32),
                                   n=2, **options) as solver:
        equal = _array([1, 2, 1, 2])
        assert solver.analyse(equal) == 0
        assert solver.factorise(equal) == 19

    a, updated = _scaled_system()
    n = a.shape[0]
    options["rows"] = (0, n)
    rng = np.random.default_rng(777)
    rhs = [a @ rng.standard_normal(n), rng.standard_normal(n)]
    with patch.object(_cudss, "_IR_STEPS", 0), ti.nw.sparse.DirectSolver(
        _array(a.indptr, ti.i32), _array(a.indices, ti.i32), n=n, **options
    ) as solver:
        values = _array(a.data)
        x = _array(np.zeros(n))
        assert solver.analyse(values) == solver.factorise(values) == 0
        assert solver.solve(_array(rhs[0]), x) == 0
        assert solver.refactorise(_array(updated)) == 0
        assert 23 in [solver.solve(_array(b), x) for b in rhs]


def _asymmetric_exit(rank, indices, n, options, values, b, x):
    solver = ti.nw.sparse.DirectSolver(*indices, n=n, **options)
    with pytest.warns(ResourceWarning, match="collective close"):
        if rank == 0:
            with pytest.raises(ValueError, match="local failure"):
                with solver:
                    assert solver.analyse(values) == solver.factorise(values) == 0
                    raise ValueError("local failure")
            # Supply the missing participant after local exit so MPI can
            # report a phase mismatch without aborting the entire launcher.
            with pytest.raises(TaichiRuntimeError, match="mismatched"):
                with _direct._gate(options["reduce_max"], rank, "close"):
                    pass
        else:
            with pytest.raises(TaichiRuntimeError, match="mismatched"):
                with solver:
                    assert solver.analyse(values) == solver.factorise(values) == 0
                    solver.solve(b, x)
    assert solver._state == "closed"
