# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Tests of misc/check_env.py and of the product code paths that used to
need packages missing from the test environments. Pure Python, no GPU."""

import ast
import ctypes
import importlib.util
import os
import sys

import pytest

PUBLIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_env = _load(os.path.join(PUBLIC, "misc", "check_env.py"), "nw_check_env_under_test")


@pytest.fixture(params=["packaging", "fallback"])
def evaluator(request, monkeypatch):
    if request.param == "packaging":
        if check_env._packaging is None:
            pytest.skip("packaging is not installed")
    else:
        monkeypatch.setattr(check_env, "_packaging", None)
    return request.param


def test_parse_requirements():
    reqs = check_env.parse_requirements(
        "# comment\n"
        "\n"
        "numpy\n"
        "pytest-xdist >= 3.2  # trailing comment\n"
        "Pillow[extra]<11,>=9\n"
        "ninja; platform_system != 'Windows'\n"
    )
    assert reqs == [
        check_env.Requirement("numpy", "", ""),
        check_env.Requirement("pytest-xdist", ">=3.2", ""),
        check_env.Requirement("Pillow", "<11,>=9", ""),
        check_env.Requirement("ninja", "", "platform_system != 'Windows'"),
    ]


@pytest.mark.parametrize(
    "line",
    [
        "git+https://github.com/taichi-dev/pytest-xdist@a3b5ad3038#egg=pytest-xdist",
        "-r other.txt",
        "pytest-xdist @ https://example.invalid/x.whl",
    ],
)
def test_parse_requirements_refuses_urls_and_options(line):
    with pytest.raises(ValueError):
        check_env.parse_requirements(line)


@pytest.mark.parametrize("purpose", ["build", "test"])
def test_shipped_lists_parse(purpose):
    with open(check_env.requirements_path(purpose, PUBLIC), encoding="utf-8") as f:
        reqs = check_env.parse_requirements(f.read())
    names = {check_env.canonical(r.name) for r in reqs}
    assert "setuptools" in names
    assert "numpy" in names


@pytest.mark.parametrize(
    "dist,module",
    [
        ("Pillow", "PIL"),
        ("PyYAML", "yaml"),
        ("pytest-xdist", "xdist"),
        ("pytest-rerunfailures", "pytest_rerunfailures"),
        ("scikit-build", "skbuild"),
        ("numpy", "numpy"),
    ],
)
def test_import_name_for(dist, module):
    assert check_env.import_name_for(dist) == module


@pytest.mark.parametrize(
    "version,specifier,expected",
    [
        ("3.6.1", ">=3.2", True),
        ("3.1.0", ">=3.2", False),
        ("3.9.9", "<4.0.0", True),
        ("4.0.0", "<4.0.0", False),
        ("1.4.5", "~=1.4", True),
        ("2.0", "~=1.4", False),
        ("1.7.2", "==1.*", True),
        ("2.0", "==1.*", False),
        ("2.0", "!=2.0", False),
        ("1.26.4", ">=1.20,<2", True),
        ("2.1.0", "", True),
    ],
)
def test_satisfies(evaluator, version, specifier, expected):
    assert check_env.satisfies(version, specifier) is expected


@pytest.mark.parametrize(
    "system,expected",
    [("Linux", True), ("Darwin", True), ("Windows", False)],
)
def test_marker_applies(evaluator, system, expected):
    env = {"platform_system": system}
    assert check_env.marker_applies("platform_system != 'Windows'", env) is expected


def test_installed_requirement_is_met():
    result = check_env.check_requirement(check_env.Requirement("pytest", "", ""))
    assert result.ok and result.found != "-"


def test_missing_requirement():
    result = check_env.check_requirement(check_env.Requirement("nw-engine-no-such-distribution", "", ""))
    assert result.status == "missing"


def test_version_too_old():
    result = check_env.check_requirement(check_env.Requirement("pytest", ">=1000", ""))
    assert result.status == "version"


def _write_list(tmp_path, purpose, text):
    (tmp_path / check_env.REQUIREMENT_FILES[purpose]).write_text(text, encoding="utf-8")
    return str(tmp_path)


def test_main_exit_codes(tmp_path, capsys):
    root = _write_list(tmp_path, "test", "pytest\nnw-engine-no-such-distribution\n")
    assert check_env.main(["--for", "test", "--root", root]) == 0
    assert "warning: not met: nw-engine-no-such-distribution" in capsys.readouterr().err
    assert check_env.main(["--for", "test", "--root", root, "--strict"]) == 1
    root = _write_list(tmp_path, "build", "pytest\n")
    assert check_env.main(["--for", "build", "--root", root, "--strict"]) == 0
    out = capsys.readouterr().out
    assert "pytest" in out and "ok" in out


def test_main_skips_requirements_whose_marker_does_not_apply(tmp_path):
    root = _write_list(tmp_path, "test", "nw-engine-no-such-distribution; sys_platform == 'nw-no-such-platform'\n")
    assert check_env.main(["--for", "test", "--root", root, "--strict"]) == 0


def test_cuda_library_names():
    names = check_env.cuda_library_names
    assert names("cuda", None, "Linux") == ["libcuda.so"]
    assert names("cuda", None, "Windows") == ["nvcuda.dll"]
    assert names("cusparse", 12, "Linux") == ["libcusparse.so.12", "libcusparse.so.11", "libcusparse.so"]
    assert names("cusolver", 13, "Windows") == ["cusolver64_13.dll", "cusolver64_12.dll"]
    assert names("cublas", 12, "Linux") == ["libcublas.so.11", "libcublas.so.12", "libcublas.so.10", "libcublas.so"]
    assert names("cusparse", None, "Linux") == []


class _FakeDriver:
    def __init__(self, version):
        self.version = version

    def cuDriverGetVersion(self, ref):  # pylint: disable=C0103
        ref._obj.value = self.version
        return 0


def _fake_loader(present, driver_version=12080):
    def load(name):
        if name not in present:
            raise OSError(name)
        return _FakeDriver(driver_version) if name == "libcuda.so" else object()

    return load


def test_check_cuda_finds_libraries_in_engine_order():
    loader = _fake_loader({"libcuda.so", "libcusparse.so.11", "libcusparse.so", "libcublas.so.12"})
    results = {r.name: r for r in check_env.check_cuda(loader, "Linux")}
    assert results["cuda"].ok and "12.8" in results["cuda"].found
    assert results["cusparse"].ok and results["cusparse"].found == "libcusparse.so.11"
    assert results["cusolver"].status == "missing"
    assert results["cublas"].found == "libcublas.so.12"


def test_check_cuda_without_driver():
    results = {r.name: r for r in check_env.check_cuda(_fake_loader(set()), "Linux")}
    assert all(not r.ok for r in results.values())
    assert "needs the CUDA driver" in results["cusparse"].note


def test_check_cuda_old_driver():
    results = {r.name: r for r in check_env.check_cuda(_fake_loader({"libcuda.so"}, 9020), "Linux")}
    assert results["cuda"].status == "version"


def test_check_cuda_on_macos():
    results = check_env.check_cuda(_fake_loader({"libcuda.so"}), "Darwin")
    assert [r.name for r in results] == list(check_env.CUDA_LIBRARIES)
    assert all(not r.ok for r in results)


def test_fake_driver_uses_byref():
    # The fake driver writes through ctypes.byref like the real one.
    value = ctypes.c_int(0)
    _FakeDriver(12080).cuDriverGetVersion(ctypes.byref(value))
    assert value.value == 12080


@pytest.mark.parametrize(
    "wanted,expected",
    [
        ("", "maybe"),
        ("cpu", "no"),
        ("cuda", "yes"),
        ("cpu,gpu", "yes"),
        ("^cuda", "no"),
        ("^vulkan", "maybe"),
    ],
)
def test_cuda_wanted(wanted, expected):
    assert check_env.cuda_wanted(wanted) == expected


def test_session_report_cpu_run_skips_cuda(tmp_path):
    root = _write_list(tmp_path, "test", "pytest\n")
    report = check_env.session_report("cpu", root, _fake_loader({"libcuda.so"}), "Linux")
    assert report.blocking == []
    assert "cusparse" not in report.text


def test_session_report_cuda_run_blocks_on_missing_library(tmp_path):
    root = _write_list(tmp_path, "test", "pytest\n")
    report = check_env.session_report("cuda", root, _fake_loader({"libcuda.so", "libcublas.so.12"}), "Linux")
    assert report.blocking == ["cusparse", "cusolver"]
    assert "test_gpu_sparse_matrix" in report.text


def test_session_report_detected_cuda_names_tests(tmp_path):
    root = _write_list(tmp_path, "test", "pytest\nnw-engine-no-such-distribution\n")
    report = check_env.session_report("", root, _fake_loader({"libcuda.so", "libcublas.so.12"}), "Linux")
    assert report.blocking == ["nw-engine-no-such-distribution"]
    assert "test_sparse_linear_solver.py::test_gpu_sparse_solver" in report.text


def test_session_report_without_driver(tmp_path):
    root = _write_list(tmp_path, "test", "pytest\n")
    report = check_env.session_report("", root, _fake_loader(set()), "Linux")
    assert report.blocking == []
    assert "CUDA tests will not run" in report.text


def test_get_clangpp_does_not_need_distutils(monkeypatch):
    from taichi.lang import util  # pylint: disable=C0415

    monkeypatch.setitem(sys.modules, "distutils", None)
    monkeypatch.setitem(sys.modules, "distutils.spawn", None)
    path = util.get_clangpp()
    assert path is None or os.path.isfile(path)


def test_cli_imports_every_rich_submodule_it_uses():
    # `rich.<name>` is an attribute only once the submodule has been imported.
    # Older rich versions imported some of them as a side effect of the
    # imports here; the CLI imports every one it uses itself.
    path = os.path.join(PUBLIC, "python", "taichi", "_main.py")
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    imported = set()
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names if a.name.startswith("rich."))
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("rich."):
            imported.add(node.module)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "rich":
            used.add("rich." + node.attr)
    assert used, "the CLI no longer uses rich.<submodule>"
    assert used <= imported, sorted(used - imported)
