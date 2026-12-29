"""Check the installed environment definition against the engine and its sources."""

import ast
import json
import re
from importlib import metadata
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from taichi._lib.utils import ti_python_core
from taichi.nw import CAPABILITIES_VERSION, _cudss

_ROOT = Path(__file__).resolve().parents[2]
_PATH = "taichi/nw/env_definition.json"


def _source(relative):
    path = _ROOT / relative
    if not path.is_file():
        pytest.skip(f"Engine source unavailable beside tests: {path}")
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def definition():
    try:
        dist = metadata.distribution("nw-engine")
    except metadata.PackageNotFoundError:
        pytest.skip("nw-engine distribution is not installed")
    if dist.read_text("WHEEL") is None:
        pytest.skip("nw-engine has no WHEEL metadata (development install)")
    data = dist.locate_file(_PATH).read_text(encoding="utf-8")
    if "@build" in data:
        pytest.skip("nw-engine uses the unstamped source template")
    assert _PATH in {str(path) for path in dist.files}
    return json.loads(data)


def test_schema(definition):
    assert set(definition) == {"schema", "engine", "python", "platform", "packages", "backends", "features"}
    for key in ("version", "taichi_version"):
        Version(definition["engine"][key])
    for package in definition["packages"]:
        SpecifierSet(package.get("specifier", ""))
    probes = {
        "cuDriverGetVersion", "cusparseGetProperty", "cusolverGetProperty", "cublasGetProperty",
        "cudssGetProperty", "nvrtcVersion", "ncclGetVersion",
    }
    cuda = definition["backends"]["cuda"]
    assert set(cuda) == {"platforms", "libraries"}
    for feature in definition["features"].values():
        assert set(feature) <= {"arch", "driver_min", "env", "libraries", "pip_hint", "note"}
        if "note" in feature:
            assert isinstance(feature["note"], str)
        if "driver_min" in feature:
            Version(feature["driver_min"])
    for group in (cuda, *definition["features"].values()):
        for lib in group["libraries"]:
            assert set(lib) <= {
                "name", "linux", "windows", "version", "min_version", "version_from", "override_env", "relative_to",
            }
            if "version_from" in lib:
                assert lib["version_from"] in probes
            if "min_version" in lib:
                assert lib["version_from"] in probes
                assert re.fullmatch(r"\d+\.\d+", lib["min_version"])
                Version(lib["min_version"])
            if "version" in lib:
                assert lib["version_from"] in probes
                assert lib["version"]
                SpecifierSet(lib["version"])


def test_installed_definition(definition):
    dist = metadata.distribution("nw-engine")
    assert definition["schema"] == 1
    assert "@build" not in json.dumps(definition)
    assert definition["engine"]["commit"]
    assert definition["engine"] == {
        "distribution": "nw-engine",
        "version": dist.version,
        "commit": ti_python_core.get_commit_hash(),
        "capabilities_version": CAPABILITIES_VERSION,
        "taichi_version": ti_python_core.get_version_string(),
    }
    assert definition["platform"] == {"wheel_tags": {"from": "WHEEL Tag"}, "glibc_min": {"from": "WHEEL Tag"}}
    assert definition["python"] == {"from": "Requires-Python"}
    assert "Tag: " in dist.read_text("WHEEL")
    packages = definition["packages"]
    assert packages and all(p["name"] and set(p) <= {"name", "specifier"} for p in packages)
    assert sorted(dist.requires or []) == sorted(p["name"] + p.get("specifier", "") for p in packages)
    assert set(definition["backends"]) == {"cuda"}
    assert set(definition["features"]) == {"cudss", "mgpu", "cuda_sparse"}
    cuda = definition["backends"]["cuda"]
    assert cuda["platforms"] == ["Linux", "Windows"]
    assert cuda["libraries"][0]["min_version"] == "12.0"
    assert cuda["libraries"][0]["version_from"] == "cuDriverGetVersion"
    assert [lib["name"] for lib in cuda["libraries"]] == ["cuda"]
    sparse = definition["features"]["cuda_sparse"]
    assert sparse["arch"] == "cuda" and sparse["note"]
    assert [lib["name"] for lib in sparse["libraries"]] == ["cusparse", "cusolver", "cublas"]
    for lib in cuda["libraries"] + sparse["libraries"]:
        for platform in ("linux", "windows"):
            assert isinstance(lib[platform], list) and lib[platform]
            assert all(isinstance(name, str) and name for name in lib[platform])


def test_setup(definition):
    tree = ast.parse(_source("setup.py"))
    (setup,) = (
        node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "setup"
    )
    args = {kw.arg: kw.value for kw in setup.keywords}
    requires_python = metadata.distribution("nw-engine").metadata["Requires-Python"]
    assert ast.literal_eval(args["python_requires"]) == requires_python
    assert any(
        isinstance(node, ast.Subscript) and ast.unparse(node) == "env_definition['packages']"
        for node in ast.walk(args["install_requires"])
    )
    template = json.loads(_source("python/" + _PATH))
    for key in ("version", "commit", "taichi_version", "capabilities_version"):
        assert template["engine"][key] == "@build"
        template["engine"][key] = definition["engine"][key]
    assert template == definition


def _cpp_name(expression, name, arch, version):
    values = {"lib_name": name, "win_arch_name": arch, "std::to_string(version)": version}
    parts = [part.strip() for part in expression.split("+")]
    return "".join(values[part] if part in values else ast.literal_eval(part) for part in parts)


def test_cuda_loader(definition):
    source = _source("taichi/rhi/cuda/cuda_driver.cpp")
    (driver,) = re.findall(r'\bload_lib\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\)', source)
    libraries = definition["backends"]["cuda"]["libraries"] + definition["features"]["cuda_sparse"]["libraries"]
    assert libraries[0]["linux"] == [driver[0]]
    assert libraries[0]["windows"] == [driver[1]]
    (floor,) = re.findall(r"if\s*\(\s*version\s*<\s*(\d+)\s*\)", source)
    major, minor = map(int, libraries[0]["min_version"].split("."))
    assert major * 1000 + minor * 10 >= int(floor)
    formats = dict(re.findall(r"get_lib_name_(linux|windows)\([^{}]*\)\s*\{\s*return\s+([^;]+);", source))
    fallback = re.findall(
        r"std::string lib_name_linux\s*=\s*([^;]+);\s*loader_\s*=\s*std::make_unique<DynamicLoader>\(lib_name_linux\);",
        source,
    )
    fallback = [expr for expr in fallback if "get_lib_name_linux" not in expr]
    calls = re.findall(
        r'try_load_lib_any_version\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,\s*\{([^}]+)\}\s*\)', source
    )
    assert [name for name, _, _ in calls] == [lib["name"] for lib in libraries[1:]]
    for lib, (name, arch, raw) in zip(libraries[1:], calls):
        for major in (12, 13):
            tokens = {"cuda_version": str(major), "cuda_version-1": str(major - 1)}
            versions = [tokens.get(v, v) for v in re.sub(r"\s+", "", raw).split(",")]
            for platform in ("linux", "windows"):
                expected = [pattern.format_map({"major": major, "major-1": major - 1}) for pattern in lib[platform]]
                actual = [_cpp_name(formats[platform], name, arch, v) for v in versions]
                if platform == "linux":
                    actual.extend(_cpp_name(expr, name, arch, None) for expr in fallback)
                assert actual == expected


def test_cudss_open():
    tree = ast.parse(_source("python/taichi/nw/_cudss.py"))
    (loader,) = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_open")
    assert any(isinstance(node, ast.For) and ast.unparse(node.iter) == "_DEPENDENCIES" for node in ast.walk(loader))
    for node in ast.walk(loader):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not re.search(r"\.so\b|\.dll\b", node.value)


def test_cudss_loader(definition):
    major, minor = _cudss._REQUIRED_VERSION
    version = f">={major}.{minor},<{major}.{minor + 1}"
    cublas, nvrtc = _cudss._DEPENDENCIES
    cudss = definition["features"]["cudss"]
    assert {k: v for k, v in cudss.items() if k != "note"} == {
        "arch": "cuda",
        "driver_min": "13.0",
        "env": [_cudss._LIBRARY_ENV],
        "libraries": [
            {
                "name": "cudss",
                "override_env": _cudss._LIBRARY_ENV,
                "linux": ["nvidia/" + _cudss._CU13_PATH, _cudss._SONAME],
                "relative_to": "nvidia namespace package roots on sys.path",
                "version": version,
                "version_from": "cudssGetProperty",
            },
            {"name": "cublas13", "linux": [cublas]},
            {"name": "nvrtc13", "linux": [nvrtc]},
            {"name": "cuda", "linux": [_cudss._DRIVER]},
        ],
        "pip_hint": "nvidia-cudss-cu13" + version,
    }


def test_mgpu_feature(definition):
    # The consumer's transport opens NCCL, so there is no engine loader to compare against.
    mgpu = definition["features"]["mgpu"]
    assert mgpu["note"].strip()
    assert mgpu["arch"] == "cuda"
    assert mgpu["env"] == ["NW_TIDIST_NCCL_LIB"]
    assert mgpu["libraries"] == [
        {
            "name": "nccl",
            "override_env": "NW_TIDIST_NCCL_LIB",
            "linux": ["libnccl.so.2"],
            "version": ">=2",
            "version_from": "ncclGetVersion",
        }
    ]
