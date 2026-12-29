"""Exercise the installed verifier without initializing a GPU."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from importlib import metadata
from pathlib import Path

import pytest


@pytest.fixture
def verifier():
    path = metadata.distribution("nw-engine").locate_file("taichi/nw/env_check.py")
    spec = importlib.util.spec_from_file_location("_verifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Library:
    def cuDriverGetVersion(self, value):
        value._obj.value = 13000
        return 0

    def ncclGetVersion(self, value):
        value._obj.value = 22001
        return 0

    def cudssGetProperty(self, prop, value):
        value._obj.value = (1, 0)[prop]
        return 0

    def cuInit(self, flags):
        return 0

    def cuDeviceGetCount(self, count):
        count._obj.value = 1
        return 0

    def cuDeviceGetName(self, name, length, index):
        name.value = b"Example"
        return 0

    def cuDeviceTotalMem(self, size, index):
        size._obj.value = 1024**3
        return 0


@pytest.mark.parametrize("case", ["found", "missing", "version", "override", "empty"])
def test_features(verifier, capsys, monkeypatch, case):
    monkeypatch.setattr(verifier.platform, "system", lambda: "Linux")
    monkeypatch.delenv("TI_CUDSS_LIBRARY", raising=False)
    monkeypatch.delenv("NW_TIDIST_NCCL_LIB", raising=False)
    if case == "override":
        monkeypatch.setenv("TI_CUDSS_LIBRARY", "/absent")
    if case == "empty":
        monkeypatch.setenv("TI_CUDSS_LIBRARY", "")
    calls = []

    def load(name):
        calls.append(name)
        if name == "/absent" or (case == "missing" and "libcudss" in name):
            raise OSError(name)
        lib = Library()
        if case == "version":
            lib.cudssGetProperty = lambda prop, value: 0
        return lib

    code = verifier.main(["--json", "--arch", "cuda", "--require", "cudss,nccl"], loader=load)
    report = json.loads(capsys.readouterr().out)
    assert code == (0 if case == "found" else 1)
    assert report["features"]["cudss"]["status"] == ("found" if case == "found" else "missing")
    assert report["features"]["mgpu"]["libraries"][0]["version"] == "2.20.1"
    assert report["host"]["gpus"] == [{"index": 0, "name": "Example", "memory_mb": 1024}]
    assert "libcusparse.so.13" in calls
    if case == "empty":
        assert not any("libcudss" in path for path in calls)
    if case == "override":
        assert "/absent" in calls and not any("libcudss" in path for path in calls)


def test_consumer(verifier, tmp_path, capsys):
    kit = tmp_path / "kit.json"
    data = dict(schema=1, consumer=dict(name="kit", version="1"),
                requires_engine=dict(version=">=0", capabilities_version=">=999999"),
                packages=[dict(name="nw-engine")])
    kit.write_text(json.dumps(data))
    wheel = tmp_path / "example.whl"
    wheel.write_bytes(b"wheel")
    args = ["--json", "--also", str(kit), "--wheel", str(wheel)]
    assert verifier.main(args) == 0
    output = capsys.readouterr()
    assert "capabilities_version" in output.err
    report = json.loads(output.out)
    assert not report["ok"]
    assert report["definitions"][1] == dict(path=str(kit), sha256=sha256(kit.read_bytes()).hexdigest())
    assert report["identity"]["wheel_sha256"] == sha256(b"wheel").hexdigest()
    assert verifier.main(args + ["--strict"]) == 1
    capsys.readouterr()
    data["features"] = {"bad": {"libraries": [{"name": "x", "linux": ["x"], "version_from": "unknown"}]}}
    kit.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as error:
        verifier.main(args)
    assert error.value.code == 2
    assert json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("case", ["unpacked", "user", "editable", "developer", "core", "definition", "absent"])
def test_providers(verifier, tmp_path, monkeypatch, capsys, case):
    root = tmp_path / "target"
    user = tmp_path / "user"
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.setattr(verifier.site, "ENABLE_USER_SITE", True)
    monkeypatch.setattr(verifier.site, "getusersitepackages", lambda: str(user))

    if case == "user":
        monkeypatch.delenv("PYTHONPATH")
        (user / "taichi").mkdir(parents=True)
        (user / "taichi/__init__.py").touch()
        stock = user / "taichi-1.dist-info"
        stock.mkdir()
        (stock / "METADATA").write_text("Name: taichi\nVersion: 1\n")
        (stock / "RECORD").write_text("taichi/__init__.py,,\n")
    with monkeypatch.context() as isolated:
        isolated.setattr(sys, "path", [str(root)] if case == "user" else [])
        paths = verifier.search_paths()
    monkeypatch.setattr(verifier, "search_paths", lambda: paths)
    if case != "absent":
        info = root / "nw_engine-1.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text("Name: nw-engine\nVersion: 1\nRequires-Python: >=99\n")
        (info / "direct_url.json").write_text(json.dumps({
            "dir_info": {"editable": case == "editable"}, "url": "file:///engine.whl",
            "archive_info": {"hashes": {"sha256": "archive"}},
        }))
        core = "taichi/_lib/core/taichi_python.so"
        entries = {"taichi/__init__.py": b"", core: b"core",
                   verifier.DEFINITION: Path(verifier.__file__).with_name("env_definition.json").read_bytes()}
        rows = []
        for key, data in entries.items():
            path = root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            bad = (case == "core" and key == core) or (case == "definition" and key == verifier.DEFINITION)
            digest = "sha256=" + "A" * 43 if bad else ""
            rows.append(f"{key},{digest},\n")
        if case != "developer":
            (info / "RECORD").write_text("".join(rows))
    code = verifier.main(["--json"], loader=lambda name: None)
    report = json.loads(capsys.readouterr().out)
    assert code == {"user": 3, "core": 3, "definition": 3, "absent": 1}.get(case, 0)
    assert report["identity"]["wheel_sha256"] is None
    if case == "absent":
        assert report["checks"][0]["name"] == "engine not installed"
    elif case in ("editable", "developer"):
        assert report["identity"]["core_sha256"] is None
        assert sum(row["status"] == "unverified" for row in report["checks"]) == 1
    elif case == "user":
        assert str(user) in str(report["checks"]) and str(root) in str(report["checks"])
        assert verifier.main(["--json", "--require", "unknown"]) == 3
    elif case == "unpacked":
        assert any(row["kind"] == "python" and row["status"] == "missing" for row in report["checks"])


def test_wrapper(verifier, tmp_path):
    assert "taichi/nw/env_check.sh" in {str(f) for f in metadata.distribution("nw-engine").files}
    folder = Path(verifier.__file__).parent
    for name in ("env_check.py", "env_check.sh"):
        shutil.copy(folder / name, tmp_path)
    env = dict(os.environ, PYTHON=sys.executable, PYTHONPATH="")
    link = tmp_path / "bin/check"
    link.parent.mkdir()
    link.symlink_to("../env_check.sh")
    cmd = ["sh", str(link), "--json"]
    report = json.loads(subprocess.check_output(cmd, env=env))
    assert report["identity"]["core_commit"] is None
    assert report["identity"]["llvm_version"] is None
    assert set(report["features"]) == {"cuda_sparse", "mgpu", "cudss"}
    assert report["features"]["cudss"]["pip_hint"]
    assert all(f["status"] in ("found", "missing") for f in report["features"].values())
    (tmp_path / "taichi").mkdir()
    (tmp_path / "taichi/__init__.py").write_text("raise RuntimeError()")
    env["PYTHONPATH"] = str(tmp_path)
    assert subprocess.run(cmd, env=env, check=False).returncode == 3


def test_installed(verifier):
    from taichi._lib.utils import ti_python_core
    from taichi.nw import CAPABILITIES_VERSION

    raw = subprocess.check_output([sys.executable, "-I", verifier.__file__, "--json", "--import"])
    report = json.loads(raw)
    assert set(report) == {"schema", "error", "ok", "identity", "host", "checks", "features", "definitions"}
    identity = report["identity"]
    assert set(identity) == set("distribution version taichi_version commit core_commit capabilities_version "
                                "wheel_tags record_sha256 core_sha256 wheel_sha256 llvm_version location".split())
    assert identity["commit"] == identity["core_commit"] == ti_python_core.get_commit_hash()
    assert identity["capabilities_version"] == CAPABILITIES_VERSION
    assert identity["record_sha256"] and identity["core_sha256"]
    assert set(report["host"]) == {"python", "platform", "glibc", "driver_version", "cuda_runtime_version", "gpus"}
    assert all(set(row) == {"kind", "name", "wanted", "found", "status"} for row in report["checks"])
    assert all(set(feature) >= {"status", "libraries"} for feature in report["features"].values())
    assert set(report["definitions"][0]) == {"path", "sha256"}


def test_cpu(verifier, capsys):
    assert verifier.main(["--json", "--strict"], loader=lambda name: None) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["error"] is None
    assert report["host"]["gpus"] is None
    assert all(f["status"] == "missing" for f in report["features"].values())


def test_driver_failure(verifier, capsys, monkeypatch):
    monkeypatch.setattr(verifier.platform, "system", lambda: "Linux")
    driver = Library()
    driver.cuInit = lambda flags: 1
    assert verifier.probe(driver, "nvrtcVersion") is None
    assert verifier.main(["--json", "--arch", "cuda", "--strict"], loader=lambda name: driver) == 1
    assert json.loads(capsys.readouterr().out)["host"]["gpus"] == []


def test_json_usage(verifier, capsys):
    with pytest.raises(SystemExit) as error:
        verifier.main(["--json", "--arch", "unknown"])
    assert error.value.code == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and report["error"]


@pytest.mark.parametrize("fallback", [True, False])
def test_versions(verifier, monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(verifier, "SpecifierSet", None)
    assert verifier.satisfies("2.6.0.dev20240101+cu124", ">=2.5")
    assert verifier.satisfies("1.26.0rc1", ">=1.25")
    assert not verifier.satisfies("1.26.0rc1", ">=1.26")
    assert verifier.satisfies("1.26.post1", ">=1.26")


@pytest.mark.parametrize("system,machine,tag,glibc_ok", [
    ("Linux", "aarch64", "manylinux_2_28_aarch64", False),
    ("Linux", "x86_64", "manylinux2014_x86_64", True),
    ("Darwin", "arm64", "macosx_11_0_universal2", None),
    ("Windows", "AMD64", "win_amd64", None),
])
def test_platform(verifier, monkeypatch, system, machine, tag, glibc_ok):
    monkeypatch.setattr(verifier.platform, "system", lambda: system)
    monkeypatch.setattr(verifier.platform, "machine", lambda: machine)
    results = {}

    def check(kind, name, wanted, found, passed):
        results[name] = passed

    verifier.check_platform(["cp310-cp310-" + tag], dict(platform=system, glibc="2.17"), check)
    assert results["wheel"]
    assert results.get("glibc") is glibc_ok


def test_consumer_feature(verifier, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(verifier.platform, "system", lambda: "Linux")
    lib = dict(name="transport", linux=["kit.so"])
    data = dict(schema=1, consumer=dict(name="kit", version="1"), features={"nccl": dict(libraries=[lib])})
    first = tmp_path / "first.json"
    first.write_text(json.dumps(data))
    args = ["--json", "--also", str(first)]

    def load(name):
        return Library() if name == "kit.so" else None

    assert verifier.main(args, loader=load) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["features"]["nccl"]["status"] == "found"
    assert report["features"]["mgpu"]["status"] == "missing"
    assert verifier.main(args + ["--require", "nccl"], loader=load) == 0
    capsys.readouterr()
    second = tmp_path / "second.json"
    lib["linux"] = ["other.so"]
    second.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as error:
        verifier.main(args + ["--also", str(second)], loader=load)
    assert error.value.code == 2
    assert "conflicting" in json.loads(capsys.readouterr().out)["error"]
