# Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.
import importlib.util
import os
import sys

import pytest

try:
    # rerunfailures use xdist version number to determine if it is compatible
    # but a forked xdist has a git hash as its version, so we override it.
    # When the package is missing, the environment check below reports it.
    import pytest_rerunfailures
except ImportError:
    pytest_rerunfailures = None

import taichi as ti

if pytest_rerunfailures is not None:
    pytest_rerunfailures.works_with_current_xdist = lambda: True


def _load_check_env():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "misc", "check_env.py")
    spec = importlib.util.spec_from_file_location("nw_check_env", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_configure(config):
    """Check the test environment once per session, in the main process.

    tests/run_tests.py runs the same check before it starts pytest and sets
    TI_TEST_ENV_CHECKED=1. With TI_TEST_ENV_STRICT=1 a missing requirement
    stops the session.
    """
    config._nw_env_report = None
    if hasattr(config, "workerinput") or os.environ.get("TI_TEST_ENV_CHECKED") == "1":
        return
    report = _load_check_env().session_report(os.environ.get("TI_WANTED_ARCHS", ""))
    config._nw_env_report = report
    if os.environ.get("TI_TEST_ENV_STRICT") == "1" and report.blocking:
        raise pytest.UsageError(
            "TI_TEST_ENV_STRICT=1 and the test environment lacks: "
            + ", ".join(report.blocking)
            + "\n"
            + report.text
        )


def pytest_report_header(config):
    report = getattr(config, "_nw_env_report", None)
    return report.text.splitlines() if report is not None else None


@pytest.fixture(autouse=True)
def wanted_arch(request, req_arch, req_options):
    if req_arch is not None:
        if req_arch == ti.cuda:
            if not request.node.get_closest_marker("run_in_serial"):
                # Optimization only apply to non-serial tests, since serial tests
                # are picked out exactly because of extensive resource consumption.
                # Separation of serial/non-serial tests is done by the test runner
                # through `-m run_in_serial` / `-m not run_in_serial`.
                req_options = {
                    "device_memory_GB": 0.3,
                    "cuda_stack_limit": 1024,
                    **req_options,
                }
            else:
                # Serial tests run without aggressive resource optimization
                req_options = {"device_memory_GB": 1, **req_options}
        ti.init(arch=req_arch, enable_fallback=False, **req_options)
    yield
    if req_arch is not None:
        ti.reset()


def pytest_generate_tests(metafunc):
    if not getattr(metafunc.function, "__ti_test__", False):
        # For test functions not wrapped with @test_utils.test(),
        # fill with empty values to avoid undefined fixtures
        metafunc.parametrize("req_arch,req_options", [(None, None)], ids=["none"])


@pytest.hookimpl(trylast=True)
def pytest_runtest_logreport(report):
    """
    Intentionally crash test workers when a test fails.
    This is to avoid the failing test leaving a corrupted GPU state for the
    following tests.
    """

    interactor = getattr(sys, "xdist_interactor", None)
    if not interactor:
        # not running under xdist, or xdist is not active,
        # or using stock xdist (we need a customized version)
        return

    if report.outcome not in ("rerun", "error", "failed"):
        return

    layoff = False

    for _, loc, _ in report.longrepr.chain:
        if "CUDA_ERROR_OUT_OF_MEMORY" in loc.message:
            layoff = True
            break

    interactor.retire(layoff=layoff)
