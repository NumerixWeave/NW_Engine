# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The agreement between the ranks of a distributed DirectSolver, with one thread per rank.

The solver's own gate, partition check and phase methods run here on concurrent
ranks whose reduction waits for all of them, so a rank that leaves out a
reduction or enters one too many breaks the barrier and fails the test. Neither
MPI, cuDSS nor the engine is needed: the definitions are read from the source,
and stand-ins replace the kernels and the cuDSS backend.
"""

import ast
import math
import runpy
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_NW = Path(__file__).resolve().parents[2] / "python/taichi/nw"
_LIFTED = {"_PHASES", "_PRIORITY", "_gate", "_partition", "DirectSolver", "_Distributed"}

pytestmark = pytest.mark.skipif(not (_NW / "_direct.py").is_file(), reason="engine source not found beside the tests")


def _lift():
    """The rank protocol of _direct.py, with stand-ins for everything that touches a device."""
    space = {
        "np": np, "math": math, "time": time, "threading": threading, "contextmanager": contextmanager,
        "st": SimpleNamespace(**runpy.run_path(str(_NW / "_status.py"))),
        "TaichiRuntimeError": type("TaichiRuntimeError", (RuntimeError,), {}),
        "FieldLayoutError": type("FieldLayoutError", (ValueError,), {}),
        "_program": lambda: _PROGRAM,
        "_operand": lambda name, value, size: value,
        "_address": id,
        "_matrix_norm": lambda ptr, operand, norms: norms.fill(operand),
        "_owned_residual": lambda *args: None,
        "_read_norms": lambda norms: norms.values,
    }
    found = set()
    for node in ast.parse((_NW / "_direct.py").read_text(encoding="utf-8")).body:
        names = {node.name} if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else {
            target.id for target in getattr(node, "targets", ()) if isinstance(target, ast.Name)}
        if names & _LIFTED:
            found |= names
            exec(compile(ast.Module([node], []), "_direct.py", "exec"), space)  # pylint: disable=exec-used
    assert found == _LIFTED
    return SimpleNamespace(**space)


_PROGRAM = object()


@pytest.fixture(scope="module")
def direct():
    return _lift()


class _World:
    """A MAX reduction over ``size`` threads. If a rank stays away for ``timeout`` seconds, the others raise."""

    def __init__(self, size, timeout=20.0):
        self.size = size
        self.barrier = threading.Barrier(size, timeout=timeout)
        self.sent = [None] * size
        self.calls = [0] * size

    def reducer(self, rank):
        def reduce_max(values):
            self.calls[rank] += 1
            self.sent[rank] = list(values)
            self.barrier.wait()
            sent = list(self.sent)
            self.barrier.wait()
            assert len({len(v) for v in sent}) == 1, "ranks entered different reductions"
            return [max(column) for column in zip(*sent)]

        return reduce_max

    def run(self, body):
        """Call ``body(rank, reduce_max)`` on every rank; return each rank's result or exception."""
        results = [None] * self.size

        def target(rank):
            try:
                results[rank] = body(rank, self.reducer(rank))
            except Exception as exc:  # pylint: disable=broad-except
                results[rank] = exc

        threads = [threading.Thread(target=target, args=(rank,), daemon=True) for rank in range(self.size)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        assert not any(thread.is_alive() for thread in threads)
        broken = [r for r in results if isinstance(r, threading.BrokenBarrierError)]
        if broken:
            # The error that kept a rank away explains more than the timeouts of the others.
            raise broken[0] from next((r for r in results if isinstance(r, Exception) and r not in broken), None)
        return results


ranks = pytest.mark.parametrize("size", [2, 3, 4])


def test_world_detects_a_missing_rank():
    world = _World(3, timeout=0.2)
    with pytest.raises(threading.BrokenBarrierError):
        world.run(lambda rank, reduce_max: rank == 1 or reduce_max([0.0]))


@ranks
def test_partition(direct, size):
    def body(rank, reduce_max):
        d = SimpleNamespace(rank=rank, size=size, rows=(3 * rank, 3 * rank + 3))
        return direct._partition(reduce_max, d, 3 * size, 5 + rank, rank == size - 1, "symmetric", True, 1e-14)

    assert _World(size).run(body) == [(sum(range(5, 5 + size)), True)] * size


@ranks
@pytest.mark.parametrize("odd", ["overlap", "gap", "late_start", "early_stop", "n",
                                 "matrix_type", "check", "check_tol"])
def test_partition_refused_on_every_rank(direct, size, odd):
    last = size - 1

    def body(rank, reduce_max):
        mine = rank == last
        start = 3 * rank + (mine and {"overlap": -1, "gap": 1}.get(odd, 0))
        start += rank == 0 and odd == "late_start"
        d = SimpleNamespace(rank=rank, size=size, rows=(start, 3 * rank + 3 - (mine and odd == "early_stop")))
        return direct._partition(reduce_max, d, 3 * size + (mine and odd == "n"), 4, False,
                                 "symmetric" if mine and odd == "matrix_type" else "general",
                                 not (mine and odd == "check"), 1e-10 if mine and odd == "check_tol" else 1e-14)

    results = _World(size).run(body)
    assert all(isinstance(r, ValueError) for r in results)
    assert len({str(r) for r in results}) == 1
    options = ("matrix_type", "check", "check_tol")
    assert (odd + " must agree" if odd in options else "rows must partition") in str(results[0])


@ranks
def test_gate_combines_statuses_and_norms(direct, size):
    st = direct.st
    # From the weakest to the strongest: a stronger status on any one rank wins on all.
    order = [st.STATUS_OK, st.STATUS_INACCURATE, st.STATUS_SINGULAR, st.STATUS_NONFINITE]
    for weak, strong in zip(order, order[1:]):
        for owner in range(size):
            def body(rank, reduce_max):
                with direct._gate(reduce_max, rank, "factorise") as lanes:
                    lanes[:] = [strong if rank == owner else weak, float(rank), float(-rank), 1.0]
                return lanes

            assert _World(size).run(body) == [[strong, size - 1.0, 0.0, 1.0]] * size


@ranks
def test_gate_error_reaches_every_rank(direct, size):
    for failing in [{rank} for rank in range(size)] + [set(range(size)), {0, size - 1}]:
        def body(rank, reduce_max):
            with direct._gate(reduce_max, rank, "solve"):
                if rank in failing:
                    raise KeyError(rank)

        for rank, error in enumerate(_World(size).run(body)):
            if rank in failing:
                assert isinstance(error, KeyError) and error.args == (rank,)
            else:
                assert isinstance(error, direct.TaichiRuntimeError)
                assert f"rank {max(failing)} failed in solve" in str(error)


class _Backend:
    def __init__(self, rank, statuses):
        self.rank, self.statuses, self.calls, self.context_error = rank, statuses, [], None

    def guard(self):
        if self.context_error is not None:
            raise self.context_error

    def drop_analysis(self):
        pass

    clear_factor_diagnostics = drop_analysis

    def _status(self, name):
        self.calls.append(name)
        result = self.statuses.get((self.rank, name), 0)
        if isinstance(result, Exception):
            raise result
        return result

    def analyse(self, values):
        return self._status("analyse")

    def factorise(self, values):
        return self._status("factorise")

    def refactorise(self, values):
        return self._status("refactorise")

    def solve(self, b, x):
        return self._status("solve")

    def diagnostics(self):
        return {"npivots": self.rank}


class _Norms:
    values = (0.0, 0.0, 0.0)

    def fill(self, values):
        self.values = tuple(values)

    def to_numpy(self):
        return np.array(self.values)


def _solver(direct, size, rank, reduce_max, statuses=None, empty=False):
    """A distributed solver as its constructor leaves it, without the device allocations."""
    solver = object.__new__(direct._Distributed)
    solver.__dict__.update(
        _reduce=reduce_max, _d=SimpleNamespace(rank=rank, size=size, rows=(rank, rank + 1), hull=(rank, rank + 1)),
        _prog=lambda: _PROGRAM, _thread=threading.current_thread(), _cuda=True, _state="new", _status=-1,
        _n=size, _nnz=1, _local=1, _empty=empty, _matrix_type="general", _check=True, _tol=1e-12,
        _ptr=None, _cols=None, _hull=object(), _norms=_Norms(), _values=None, _eta=None, _anorm=None,
        _times={}, _backend=_Backend(rank, statuses or {}))
    return solver


@ranks
def test_phases_agree(direct, size):
    good = (2.0, 0.0, 0.0)  # row-sum norm, count of rows of zeros, unused

    def body(rank, reduce_max):
        s = _solver(direct, size, rank, reduce_max)
        seen = [s.analyse(good), s.factorise((1.0 + rank, 0.0, 0.0))]
        assert s._anorm == size
        # The residual of the last rank alone is too large.
        s._norms = SimpleNamespace(values=(1.0 if rank == size - 1 else 0.0, 1.0, 1.0))
        seen.append(s.solve(object(), object()))
        eta = s._eta
        s._norms = _Norms()
        # One rank has a row of zeros, then another has a value that is not finite.
        seen.append(s.refactorise((2.0, float(rank == 0), 0.0)))
        seen.append(s.factorise((math.inf if rank == size - 1 else 2.0, float(rank == 0), 0.0)))
        seen.append(s.factorise(good))
        d = s.diagnostics()
        assert (d["npivots"], d["rank"], d["rows"]) == (rank, rank, (rank, rank + 1))
        return seen, eta, s._state, s._backend.calls

    world = _World(size)
    st = direct.st
    expected = [0, 0, st.STATUS_INACCURATE, st.STATUS_SINGULAR, st.STATUS_NONFINITE, 0]
    # A status found before the phase keeps cuDSS from running on any rank.
    calls = ["analyse", "factorise", "solve", "factorise"]
    assert world.run(body) == [(expected, 1.0 / (size + 1.0), "factorised", calls)] * size
    assert len(set(world.calls)) == 1


@ranks
def test_backend_failure_on_one_rank(direct, size):
    def body(rank, reduce_max):
        s = _solver(direct, size, rank, reduce_max, {(0, "factorise"): OSError("status 5")})
        s.analyse((2.0, 0.0, 0.0))
        with pytest.raises(OSError if rank == 0 else direct.TaichiRuntimeError,
                           match="status 5" if rank == 0 else "rank 0 failed in factorise"):
            s.factorise((2.0, 0.0, 0.0))
        # The factor is unusable everywhere, so every rank refuses the next call for its own state.
        with pytest.raises(direct.TaichiRuntimeError, match="state broken"):
            s.solve(object(), object())
        return s._state

    world = _World(size)
    assert world.run(body) == ["broken"] * size
    assert len(set(world.calls)) == 1


@ranks
def test_row_without_entries(direct, size):
    """A row without entries on any rank makes the matrix singular on all, and cuDSS is not called."""
    good = (2.0, 0.0, 0.0)

    def body(rank, reduce_max):
        s = _solver(direct, size, rank, reduce_max, empty=True)
        seen = [s.analyse(good), s._state, s.factorise(good), s._state]
        # A value that is not finite is still the stronger status.
        seen.append(s.factorise((math.inf if rank == 0 else 2.0, 0.0, 0.0)))
        return seen, s._backend.calls

    st = direct.st
    expected = [0, "analysed", st.STATUS_SINGULAR, "failed", st.STATUS_NONFINITE]
    assert _World(size).run(body) == [(expected, [])] * size


@ranks
def test_failed_factorisation_on_one_rank(direct, size):
    good = (2.0, 0.0, 0.0)
    st = direct.st

    def body(rank, reduce_max):
        s = _solver(direct, size, rank, reduce_max, {(size - 1, "refactorise"): st.STATUS_SINGULAR})
        s.analyse(good)
        s.factorise(good)
        assert s._values is good
        assert s.refactorise(good) == st.STATUS_SINGULAR
        # Without a factor the solver must not keep the caller's values alive.
        assert (s._state, s._values) == ("failed", None)
        for call in (lambda: s.refactorise(good), lambda: s.solve(object(), object())):
            with pytest.raises(direct.TaichiRuntimeError, match="state failed"):
                call()
        return s.factorise(good), s._state, s._backend.calls

    calls = ["analyse", "factorise", "refactorise", "factorise"]
    assert _World(size).run(body) == [(0, "factorised", calls)] * size


@ranks
def test_solve_status_of_one_rank(direct, size):
    """A refinement that failed on one rank is reported on all, although the residual is small."""
    good = (2.0, 0.0, 0.0)
    st = direct.st

    def body(rank, reduce_max):
        s = _solver(direct, size, rank, reduce_max, {(size - 1, "solve"): st.STATUS_INACCURATE})
        s.analyse(good)
        s.factorise(good)
        s._norms = SimpleNamespace(values=(0.0, 1.0, 1.0))
        return s.solve(object(), object()), s._eta, s._state

    assert _World(size).run(body) == [(st.STATUS_INACCURATE, 0.0, "factorised")] * size


@ranks
def test_solve_failure_on_one_rank(direct, size):
    good = (2.0, 0.0, 0.0)

    def body(rank, reduce_max):
        s = _solver(direct, size, rank, reduce_max, {(0, "solve"): OSError("status 5")})
        s.analyse(good)
        s.factorise(good)
        with pytest.raises(OSError if rank == 0 else direct.TaichiRuntimeError,
                           match="status 5" if rank == 0 else "rank 0 failed in solve"):
            s.solve(object(), object())
        with pytest.raises(direct.TaichiRuntimeError, match="state broken"):
            s.refactorise(good)
        return s._state

    world = _World(size)
    assert world.run(body) == ["broken"] * size
    assert len(set(world.calls)) == 1


@ranks
def test_diagnostics_failure_reaches_every_rank(direct, size):
    """diagnostics() is collective: a rank whose guard refuses must not leave the others to wait in the next call."""
    def body(rank, reduce_max):
        s = _solver(direct, size, rank, reduce_max)
        s.analyse((2.0, 0.0, 0.0))
        if rank == size - 1:
            s._backend.context_error = OSError("another CUDA context is current")
        with pytest.raises(OSError if rank == size - 1 else direct.TaichiRuntimeError,
                           match="another CUDA context" if rank == size - 1 else f"rank {size - 1} failed in diag"):
            s.diagnostics()
        s._backend.context_error = None
        return s.factorise((2.0, 0.0, 0.0))

    world = _World(size)
    assert world.run(body) == [0] * size
    assert len(set(world.calls)) == 1


@ranks
def test_mismatched_order_stops_every_rank(direct, size):
    def body(rank, reduce_max):
        s = _solver(direct, size, rank, reduce_max)
        s.analyse((2.0, 0.0, 0.0))
        call = s.diagnostics if rank == 0 else lambda: s.factorise((2.0, 0.0, 0.0))
        with pytest.raises(direct.TaichiRuntimeError, match="mismatched collective call order"):
            call()
        entered = world.calls[rank]
        # Later calls fail without another reduction, so no rank waits for one that has given up.
        with pytest.raises(direct.TaichiRuntimeError, match="mismatched collective call order"):
            s.factorise((2.0, 0.0, 0.0))
        return entered, world.calls[rank]

    world = _World(size)
    results = world.run(body)
    assert results == [(3, 3)] * size
