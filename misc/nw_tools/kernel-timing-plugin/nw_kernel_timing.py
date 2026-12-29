# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Pytest plugin that records where Taichi kernel time goes, without touching tests.

Load it with this directory on PYTHONPATH and ``-p nw_kernel_timing`` (for
example through PYTEST_ADDOPTS), and name the output in NW_KERNEL_TIMING_OUT.
With the variable unset or empty the plugin does nothing. With
NW_KERNEL_TIMING_SYNC=1 it synchronises after every launch, so launch times
include device execution.

NW_KERNEL_TIMING_OUT is a file, or a directory: an existing directory, or a
path ending in a path separator, which is created. In a directory the file is
named after the first test file given to pytest: the path as given (relative
to the invocation directory when it lies below it), separators replaced by
"_", ".py" replaced by ".tsv". An invocation without a ".py" argument writes
``pytest-<pid>.tsv``. The file is opened for appending; the header is written
only into an empty file.

One tab-separated row per event, columns ``test phase kernel seconds run wall``.
``wall`` is the wall-clock time (seconds since the epoch, three decimals) at
which the row was written, which for an event is its end; the event started
``seconds`` earlier. It lets a stack sampler's samples be matched to the
compile they fell into. Files written before the column existed have five
columns; readers must accept both:

- ``init``: a ``ti.init`` that created a program. ``kernel`` holds the arch
  the program started on, ``seconds`` the time to create the program, and
  ``run`` the number this initialisation gives to every later row, counted
  from 1 in the process. Rows written before the first ``ti.init`` have run 0.
- ``materialize``: ``Kernel.materialize``, the Python side of a kernel
  (Python AST to frontend IR). The first one after a ``ti.init`` also lays
  out the fields. It runs on every kernel call and returns at once for a
  kernel that is already materialised; only calls of at least 1 ms are written.
- ``compile``: ``Program.compile_kernel``, the IR passes and code generation,
  or a load from the offline cache. It runs on every kernel call and returns
  at once for a kernel compiled earlier in the program, so only calls of at
  least 1 ms are written; the shorter ones are summed per test. A call that
  raised is written as ``compile_failed``, whatever its duration.
- ``first_launch``: the ``Program.launch_kernel`` that directly follows a
  written compile of the same kernel. On CUDA it includes PTX generation, the
  driver's module load and the first execution.
- ``test_setup``, ``test_call``, ``test_teardown``: pytest's own duration of
  the phase; ``kernel`` holds the outcome.
- ``launch_total``, ``compile_calls_under_1ms_total``: per test, the sum over
  all launches and over the unwritten compiles. They are also written when a
  new program is created, so a test with several ``ti.init`` calls has one
  pair of sums per run.

``kernel`` is ``<module>.<qualified name>`` of the Python function. Events
outside a test (collection, session fixtures torn down late) carry the test
id ``<outside-test>``.

Every row is flushed when written, so a process killed at a timeout keeps
what it recorded. Child processes are covered only if they are pytest
processes that inherit the environment. pytest-xdist is not supported.

The recorder never changes what a test sees: the wrapped calls get their
arguments and return values untouched, an exception they raise propagates
unchanged, and an error inside the recorder is swallowed and reported once on
stderr. A ``taichi`` that cannot be imported or lacks one of the wrapped
attributes turns the plugin off with one message; nothing is patched then.
"""

import os
import sys
import time

ENV_OUT = "NW_KERNEL_TIMING_OUT"
HEADER = "test\tphase\tkernel\tseconds\trun\twall\n"
# Calls to compile_kernel and materialize shorter than this are cache hits of
# the running program, one per kernel call; writing them would cost more than
# they do. The phase name compile_calls_under_1ms_total states this value.
MIN_SECONDS = 1e-3
# NW_KERNEL_TIMING_SYNC=1: synchronize after every launch (serialises the GPU queue).
_SYNC = os.environ.get("NW_KERNEL_TIMING_SYNC", "") == "1"
OUTSIDE_TEST = "<outside-test>"

# Read through the module on every use so that a test can install a fake clock.
_clock = time.perf_counter
_wall = time.time


class _State:
    fh = None
    test = OUTSIDE_TEST
    run = 0
    # Sums of the current test.
    small_compiles = 0.0
    launches = 0.0
    # The Python Kernel whose launch_kernel is on the stack, if any.
    kernel = None
    # (id of the compiled data, kernel name) of the last written compile, until
    # the next launch. One slot is enough because the launch of a kernel
    # follows its compile directly, and clearing it at every launch keeps a
    # recycled object id from matching a later launch.
    compiled = None
    errors = 0
    installed = False


_state = _State()


def _say(message):
    stream = sys.__stderr__ or sys.stderr
    try:
        stream.write(f"nw_kernel_timing: {message}\n")
        stream.flush()
    except Exception:
        pass


def _recorder_error():
    """Count an error raised inside the recorder; report the first one."""
    _state.errors += 1
    if _state.errors == 1:
        kind, value = sys.exc_info()[:2]
        _say(
            f"recorder error, rows may be missing: {getattr(kind, '__name__', kind)}: {value}"
            " (reported once)"
        )


def _clean(text):
    return str(text).replace("\t", " ").replace("\n", " ").replace("\r", " ")


def _row(phase, name, seconds):
    fh = _state.fh
    if fh is not None:
        fh.write(f"{_state.test}\t{phase}\t{_clean(name)}\t{seconds:.6f}\t{_state.run}\t{_wall():.3f}\n")


def _kernel_name(kernel):
    func = getattr(kernel, "func", None)
    if func is None:
        return "?"
    return f"{getattr(func, '__module__', '?')}.{getattr(func, '__qualname__', '?')}"


def _output_path(config):
    """The file to append to, or None when the variable is unset."""
    target = os.environ.get(ENV_OUT)
    if not target:
        return None
    is_dir = target.endswith(("/", os.sep)) or os.path.isdir(target)
    if not is_dir:
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return target
    os.makedirs(target, exist_ok=True)
    stem = f"pytest-{os.getpid()}"
    for arg in getattr(config, "args", ()):
        path = str(arg).split("::", 1)[0]
        if not path.endswith(".py"):
            continue
        base = str(config.invocation_params.dir)
        if os.path.isabs(path):
            relative = os.path.relpath(path, base)
            if not relative.startswith(os.pardir):
                path = relative
        path = os.path.normpath(path)
        stem = path[: -len(".py")].lstrip("/\\.").replace("/", "_").replace("\\", "_")
        break
    return os.path.join(target, stem + ".tsv")


def _find_targets():
    """The classes to patch, or a string saying why the recorder cannot work."""
    try:
        from taichi._lib import core
        from taichi.lang import impl, kernel_impl
    except Exception as exc:  # an engine that fails to import fails the tests itself
        return f"cannot import taichi ({type(exc).__name__}: {exc})"
    wanted = (
        (core, "Program", ("compile_kernel", "launch_kernel")),
        (kernel_impl, "Kernel", ("materialize", "launch_kernel")),
        (impl, "PyTaichi", ("create_program",)),
    )
    classes = []
    missing = []
    for module, class_name, methods in wanted:
        cls = getattr(module, class_name, None)
        if cls is None:
            missing.append(f"{module.__name__}.{class_name}")
            continue
        classes.append(cls)
        missing.extend(
            f"{module.__name__}.{class_name}.{method}"
            for method in methods
            if not callable(getattr(cls, method, None))
        )
    if missing:
        return "this taichi lacks " + ", ".join(missing)
    return (core, impl, *classes)


def _install(core, impl, program_cls, kernel_cls, runtime_cls):
    state = _state
    orig_compile = program_cls.compile_kernel
    orig_launch = program_cls.launch_kernel
    orig_materialize = kernel_cls.materialize
    orig_py_launch = kernel_cls.launch_kernel
    orig_create_program = runtime_cls.create_program

    def create_program(self, *args, **kwargs):
        had_program = getattr(self, "prog", None) is not None
        t0 = _clock()
        result = orig_create_program(self, *args, **kwargs)
        try:
            dt = _clock() - t0
            if not had_program and getattr(self, "prog", None) is not None:
                # Close the previous program's sums so that launches are split per run.
                if state.launches or state.small_compiles:
                    _write_totals()
                state.run += 1
                state.compiled = None
                try:
                    arch = core.arch_name(impl.current_cfg().arch)
                except Exception:
                    arch = "?"
                _row("init", arch, dt)
        except Exception:
            _recorder_error()
        return result

    def py_launch(self, *args, **kwargs):
        # Only names the kernel for the compile that happens inside.
        outer = state.kernel
        state.kernel = self
        try:
            return orig_py_launch(self, *args, **kwargs)
        finally:
            state.kernel = outer

    def compile_kernel(self, *args, **kwargs):
        t0 = _clock()
        try:
            data = orig_compile(self, *args, **kwargs)
        except BaseException:
            try:
                _row("compile_failed", _kernel_name(state.kernel), _clock() - t0)
            except Exception:
                _recorder_error()
            raise
        try:
            dt = _clock() - t0
            if dt >= MIN_SECONDS:
                name = _kernel_name(state.kernel)
                state.compiled = (id(data), name)
                _row("compile", name, dt)
            else:
                state.small_compiles += dt
        except Exception:
            _recorder_error()
        return data

    def launch_kernel(self, data, *args, **kwargs):
        t0 = _clock()
        try:
            result = orig_launch(self, data, *args, **kwargs)
            if _SYNC:
                # Wait for the device so that the time includes GPU execution.
                self.synchronize()
            return result
        finally:
            try:
                dt = _clock() - t0
                state.launches += dt
                compiled = state.compiled
                if compiled is not None:
                    state.compiled = None
                    if compiled[0] == id(data):
                        _row("first_launch", compiled[1], dt)
            except Exception:
                _recorder_error()

    def materialize(self, *args, **kwargs):
        t0 = _clock()
        try:
            return orig_materialize(self, *args, **kwargs)
        finally:
            try:
                dt = _clock() - t0
                if dt >= MIN_SECONDS:
                    _row("materialize", _kernel_name(self), dt)
            except Exception:
                _recorder_error()

    program_cls.compile_kernel = compile_kernel
    program_cls.launch_kernel = launch_kernel
    kernel_cls.materialize = materialize
    kernel_cls.launch_kernel = py_launch
    runtime_cls.create_program = create_program
    state.installed = True


def _write_totals():
    _row("launch_total", "-", _state.launches)
    _row("compile_calls_under_1ms_total", "-", _state.small_compiles)
    _state.launches = 0.0
    _state.small_compiles = 0.0


def pytest_configure(config):
    if _state.installed:
        return
    try:
        path = _output_path(config)
        if path is None:
            return
        targets = _find_targets()
        if isinstance(targets, str):
            _say(f"off, nothing is recorded: {targets}")
            return
        # Line buffered: every row reaches the operating system when written.
        fh = open(path, "a", buffering=1, encoding="utf-8")
        if os.fstat(fh.fileno()).st_size == 0:
            fh.write(HEADER)
        _state.fh = fh
        _install(*targets)
    except Exception as exc:
        _state.fh = None
        _say(f"off, nothing is recorded: {type(exc).__name__}: {exc}")


def pytest_runtest_logstart(nodeid, location):
    if _state.fh is None:
        return
    try:
        if _state.launches or _state.small_compiles:
            _write_totals()
        _state.test = _clean(nodeid)
    except Exception:
        _recorder_error()


def pytest_runtest_logreport(report):
    if _state.fh is None:
        return
    try:
        _row(f"test_{report.when}", report.outcome, report.duration)
    except Exception:
        _recorder_error()


def pytest_runtest_logfinish(nodeid, location):
    if _state.fh is None:
        return
    try:
        _write_totals()
    except Exception:
        _recorder_error()
    _state.test = OUTSIDE_TEST


def pytest_sessionfinish(session, exitstatus):
    if _state.fh is None:
        return
    try:
        if _state.launches or _state.small_compiles:
            _write_totals()
    except Exception:
        _recorder_error()


def pytest_unconfigure(config):
    # The wrappers stay in place; with the file gone they only measure.
    fh, _state.fh = _state.fh, None
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass
