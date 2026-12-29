"""Verify an nw-engine installation without initializing a Taichi runtime."""

import argparse
import base64
import contextlib
import ctypes as ct
import csv
import hashlib
import json
import operator
import os
import platform
import re
import site
import sys
from importlib import metadata
from pathlib import Path

DEFINITION = "taichi/nw/env_definition.json"
PROBES = {
    "cuDriverGetVersion", "ncclGetVersion", "nvrtcVersion", "cudssGetProperty",
    "cusparseGetProperty", "cusolverGetProperty", "cublasGetProperty",
}
OPS = {">=": operator.ge, "<=": operator.le, "==": operator.eq,
       "!=": operator.ne, ">": operator.gt, "<": operator.lt}


try:
    from packaging.specifiers import SpecifierSet
    from packaging.version import InvalidVersion, Version
except ImportError:
    SpecifierSet = None


def release(number):
    match = re.fullmatch(
        r"v?(?:(\d+)!)?(\d+(?:\.\d+)*)"
        r"(?:[-_.]?(alpha|a|beta|b|preview|pre|rc|c)[-_.]?(\d*))?"
        r"(?:-(\d+)|[-_.]?(?:post|rev|r)[-_.]?(\d*))?"
        r"(?:[-_.]?dev[-_.]?(\d*))?(?:\+([\w.-]+))?", number.lower())
    if not match:
        raise ValueError(f"invalid version {number}")
    epoch, numeric, pre, serial, dash, post, dev, local = match.groups()
    parts = list(map(int, numeric.split(".")))
    while parts and not parts[-1]:
        parts.pop()
    stage = -1 if dev is not None and post is None and dash is None else 3
    if pre:
        stage = {"a": 0, "alpha": 0, "b": 1, "beta": 1}.get(pre, 2)
    return (int(epoch or 0), parts, stage, int(serial or 0),
            -1 if post is None and dash is None else int(dash or post or 0),
            float("inf") if dev is None else int(dev or 0),
            re.sub("[-_]", ".", local or ""))


def satisfies(value, spec):
    if not isinstance(spec, str):
        raise ValueError("expected a version specifier")
    if not spec:
        return value is not None
    if SpecifierSet is not None:
        allowed = SpecifierSet(spec)
        try:
            return allowed.contains(Version(str(value)), prereleases=True)
        except InvalidVersion:
            return False
    try:
        actual = release(str(value))
    except ValueError:
        actual = None
    met = actual is not None
    for term in spec.split(","):
        match = re.fullmatch(r"\s*(>=|<=|==|!=|>|<)\s*(\S+)\s*", term)
        if not match or ("+" in match[2] and match[1] not in ("==", "!=")):
            raise ValueError(f"unsupported specifier {term}")
        target = release(match[2])
        if met:
            end = None if target[-1] else -1
            met = OPS[match[1]](actual[:end], target[:end])
    return met


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def validate(data, consumer):
    if type(data["schema"]) is not int or data["schema"] != 1:
        raise ValueError("unsupported schema")
    if consumer:
        if not data["consumer"]["name"] or not data["consumer"]["version"]:
            raise ValueError("missing consumer identity")
        for key, spec in data.get("requires_engine", {}).items():
            if key not in ("version", "capabilities_version"):
                raise ValueError(key)
            satisfies("0", spec)
    else:
        if data["engine"]["distribution"] != "nw-engine" or data["python"] != {"from": "Requires-Python"}:
            raise ValueError("invalid engine metadata")
        for key in ("version", "commit", "taichi_version", "capabilities_version"):
            if not data["engine"][key]:
                raise ValueError(key)
        for key in ("wheel_tags", "glibc_min"):
            if data["platform"][key] != {"from": "WHEEL Tag"}:
                raise ValueError(key)
        if not isinstance(data["backends"]["cuda"]["platforms"], list):
            raise ValueError("invalid CUDA platforms")
    for package in data.get("packages", []):
        if not isinstance(package["name"], str) or not package["name"]:
            raise ValueError("invalid package")
        satisfies("0", package.get("specifier", ""))
    for group in (*data.get("backends", {}).values(), *data.get("features", {}).values()):
        if not isinstance(group["libraries"], list) or not group["libraries"]:
            raise ValueError("missing libraries")
        if "driver_min" in group:
            satisfies("0", ">=" + group["driver_min"])
        for lib in group["libraries"]:
            if not lib["name"] or not (lib.get("linux") or lib.get("windows")):
                raise ValueError("invalid library")
            for system in ("linux", "windows"):
                names = lib.get(system, [])
                if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
                    raise ValueError("invalid library names")
            if "version_from" in lib and lib["version_from"] not in PROBES:
                raise ValueError("unknown version probe")
            if "version" in lib or "min_version" in lib:
                if "version_from" not in lib:
                    raise ValueError("missing version probe")
                satisfies("0", requirement(lib))


def requirement(lib):
    return ">=" + lib["min_version"] if "min_version" in lib else lib.get("version", "")


def load_library(path):
    return ct.CDLL(path)


def probe(handle, symbol):
    major, minor = ct.c_int(), ct.c_int()
    try:
        call = getattr(handle, symbol)
        if symbol == "nvrtcVersion":
            if call(ct.byref(major), ct.byref(minor)):
                return None
        elif symbol.endswith("GetProperty"):
            if call(0, ct.byref(major)) or call(1, ct.byref(minor)):
                return None
        else:
            if call(ct.byref(major)):
                return None
            number = major.value
            if symbol == "ncclGetVersion":
                a, rest = divmod(number, 10000 if number >= 10000 else 1000)
                return f"{a}.{rest // 100}.{rest % 100}"
            return f"{number // 1000}.{number % 1000 // 10}"
        return f"{major.value}.{minor.value}"
    except (AttributeError, OSError):
        return None


def devices(driver):
    count = ct.c_int()
    try:
        if driver.cuInit(0) or driver.cuDeviceGetCount(ct.byref(count)):
            return []
        result = []
        for index in range(count.value):
            name, size = ct.create_string_buffer(256), ct.c_size_t()
            named = driver.cuDeviceGetName(name, len(name), index) == 0
            memory = getattr(driver, "cuDeviceTotalMem_v2", None) or driver.cuDeviceTotalMem
            measured = memory(ct.byref(size), index) == 0
            result.append(dict(index=index, name=name.value.decode(errors="replace") if named else None,
                               memory_mb=size.value // 2**20 if measured else None))
        return result
    except (AttributeError, OSError):
        return None


def candidates(lib, system, driver):
    override = lib.get("override_env")
    if override and override in os.environ:
        yield os.environ[override]
        return
    for name in lib.get(system.lower(), []):
        if "{major" in name:
            if not driver:
                continue
            major = int(driver.split(".")[0])
            name = name.replace("{major}", str(major)).replace("{major-1}", str(major - 1))
        if "relative_to" in lib and name.startswith("nvidia/"):
            for root in search_paths():
                path = Path(root) / name
                if path.is_file():
                    yield str(path)
        else:
            yield name


def opened(names, loader):
    for name in names:
        if not name:
            continue
        try:
            handle = loader(name)
        except OSError:
            continue
        if handle is not None:
            return name, handle
    return None, None


def loaded_path(name):
    if name and "/" not in name and sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/self/maps").read_text().splitlines():
                path = line.split(maxsplit=5)[-1]
                if Path(path).name == name or Path(path).name.startswith(name + "."):
                    return path
        except OSError:
            pass
    return name


def check_group(group, host, loader, check, system, enumerate_gpus=False):
    libraries = []
    driver = host["driver_version"]
    ok = True
    if "driver_min" in group:
        spec = ">=" + group["driver_min"]
        ok = check("driver", "cuda", spec, driver, satisfies(driver, spec))
    local = None
    for lib in group["libraries"]:
        if lib["name"] == "cudss":
            first = next(candidates(lib, system, driver), "")
            if os.path.dirname(first):
                local = Path(first).parent
    # cuDSS may need its sibling libraries loaded before the first successful open.
    for lib in sorted(group["libraries"], key=lambda item: item["name"] == "cudss"):
        names = list(candidates(lib, system, host["driver_version"]))
        if lib["name"] in ("cublas13", "nvrtc13") and local:
            names = [str(local / name) for name in names] + names
        path, handle = opened(names, loader)
        symbol = lib.get("version_from")
        version = probe(handle, symbol) if symbol and handle is not None else None
        if symbol == "cuDriverGetVersion":
            host["driver_version"] = version
        if symbol == "cuDriverGetVersion" and enumerate_gpus:
            host["gpus"] = devices(handle)
            check("device", "cuda", "visible GPU", len(host["gpus"]) if host["gpus"] is not None else None,
                  bool(host["gpus"]))
        spec = requirement(lib)
        met = handle is not None and (not spec or satisfies(version, spec))
        ok &= check("library", lib["name"], spec or "loadable", version or path, met)
        libraries.append(dict(name=lib["name"], path=loaded_path(path), version=version))
    return dict(status="found" if ok else "missing", libraries=libraries)


def search_paths():
    paths = os.environ.get("PYTHONPATH", "").split(os.pathsep) if os.environ.get("PYTHONPATH") else []
    # -I implies -s even when a normal launch would enable the user site.
    enabled = site.ENABLE_USER_SITE
    if sys.flags.isolated:
        enabled = (
            not os.environ.get("PYTHONNOUSERSITE")
            and sys.base_prefix in site.PREFIXES
            and (not hasattr(os, "geteuid") or os.geteuid() == os.getuid())
            and (not hasattr(os, "getegid") or os.getegid() == os.getgid())
        )
    if enabled:
        paths.append(site.getusersitepackages())
    paths.extend(sys.path)
    return list(dict.fromkeys(str(Path(p).resolve()) for p in paths))


def installation(paths, identity, check):
    module = "taichi/__init__.py"
    origin = next((Path(p) / module for p in paths if (Path(p) / module).is_file()), None)
    providers = []
    dist = None
    for candidate in metadata.distributions(path=paths):
        name = candidate.metadata.get("Name", "")
        engine = re.sub("[-_.]+", "-", name.lower()) == "nw-engine"
        top = (candidate.read_text("top_level.txt") or "").splitlines()
        if engine or "taichi" in top or any(str(p).startswith("taichi/") for p in candidate.files or ()):
            providers.append((name, str(candidate.locate_file(module))))
        if engine and dist is None:
            dist = candidate
    if not dist:
        check("engine", "engine not installed", "installed nw-engine", None, False)
        return None
    if len(providers) > 1:
        check("mixed", "providers", "one", providers, False)
    files = {str(f): f for f in dist.files or ()}
    identity["location"] = str(dist.locate_file("taichi"))
    identity["wheel_tags"] = re.findall(r"^Tag: (.+)$", dist.read_text("WHEEL") or "", re.M) or None
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    if module not in files or direct.get("dir_info", {}).get("editable"):
        check("engine", "identity", "identity hashes", "identity hashes unavailable", None)
        return dist
    expected_path = Path(dist.locate_file(module)).resolve()
    if origin is None or origin.resolve() != expected_path:
        check("mixed", "taichi", str(expected_path), str(origin) if origin else None, False)
    for key, entry in files.items():
        path = Path(dist.locate_file(entry))
        if key.endswith(".dist-info/RECORD") and path.is_file():
            identity["record_sha256"] = digest(path)
        core = re.fullmatch(r"taichi/_lib/core/taichi_python[^/]*\.(so|pyd|dylib)", key)
        if core or key == DEFINITION:
            actual = digest(path) if path.is_file() else None
            if core:
                identity["core_sha256"] = actual
            if entry.hash and entry.hash.mode == "sha256":
                expected = base64.urlsafe_b64decode(entry.hash.value + "==").hex()
                if expected != actual:
                    check("mixed", key, expected, actual, False)
    if not identity["core_sha256"]:
        check("engine", "core", "installed", None, False)
    return dist


def check_platform(tags, host, check):
    machine = platform.machine().lower()
    system = platform.system()
    floors = []
    compatible = False
    for tag in tags or ():
        for name in tag.split("-")[-1].split("."):
            if name == "any" or (system == "Windows" and name == "win_" + machine):
                compatible = True
            if system == "Darwin" and name.startswith("macosx") and name.endswith((machine, "universal2")):
                compatible = True
            if system != "Linux" or not name.endswith("_" + machine):
                continue
            if name == "linux_" + machine:
                compatible = True
            match = re.match(r"manylinux_(\d+)_(\d+)_", name)
            if match:
                floors.append(tuple(map(int, match.groups())))
            for legacy, minor in (("1", 5), ("2010", 12), ("2014", 17)):
                if name.startswith("manylinux" + legacy + "_"):
                    floors.append((2, minor))
    check("platform", "wheel", tags, host["platform"], compatible or bool(floors))
    if floors and not compatible:
        spec = ">=" + ".".join(map(str, min(floors)))
        check("platform", "glibc", spec, host["glibc"], satisfies(host["glibc"], spec))


def inspect_core(identity, check):
    os.environ["ENABLE_TAICHI_HEADER_PRINT"] = "0"
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from taichi._lib.utils import ti_python_core as core
            from taichi.nw import CAPABILITIES_VERSION

            identity["core_commit"] = core.get_commit_hash()
            llvm = core.get_llvm_target_support()
            identity["llvm_version"] = None if llvm == "targets unsupported" else llvm
            check("engine", "capabilities_version", identity["capabilities_version"], CAPABILITIES_VERSION,
                  identity["capabilities_version"] == CAPABILITIES_VERSION)
            identity["capabilities_version"] = CAPABILITIES_VERSION
            if identity["commit"] != identity["core_commit"]:
                check("mixed", "commit", identity["commit"], identity["core_commit"], False)
    except (Exception, SystemExit) as error:
        check("engine", "import", "taichi", str(error), False)


def verify(args, loader):
    identity = dict.fromkeys("distribution version taichi_version commit core_commit capabilities_version "
                             "wheel_tags record_sha256 core_sha256 wheel_sha256 llvm_version location".split())
    libc, version = platform.libc_ver()
    system = platform.system()
    host = dict(python=platform.python_version(), platform=f"{system}-{platform.machine()}",
                glibc=version if libc == "glibc" else None, driver_version=None, cuda_runtime_version=None, gpus=None)
    checks, definitions, features = [], [], {}
    report = dict(schema=1, ok=False, error=None, identity=identity, host=host, checks=checks,
                  definitions=definitions, features=features)

    def check(kind, name, wanted, found, passed):
        status = "unverified" if passed is None else "ok" if passed else "missing"
        checks.append(dict(kind=kind, name=name, wanted=wanted, found=found, status=status))
        return passed

    paths = search_paths()
    dist = installation(paths, identity, check)
    path = Path(__file__).with_name("env_definition.json")
    if dist and Path(dist.locate_file(DEFINITION)).is_file():
        path = Path(dist.locate_file(DEFINITION))
    mixed = any(row["kind"] == "mixed" for row in checks)
    documents = []
    groups = {}
    for index, source in enumerate([path, *args.also]):
        try:
            raw = source.read_bytes()
            definitions.append(dict(path=str(source), sha256=hashlib.sha256(raw).hexdigest()))
            data = json.loads(raw)
            validate(data, index > 0)
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            if mixed:
                return report, 3
            raise
        documents.append(data)
        for name, group in data.get("features", {}).items():
            if name in groups and groups[name] != group:
                if mixed:
                    return report, 3
                raise ValueError(f"conflicting feature {name}")
            groups[name] = group
    base = documents[0]
    requested = set()
    for item in args.require:
        for name in item.split(","):
            if name == "nccl" and name not in groups:
                name = "mgpu"
            if name not in groups:
                if mixed:
                    return report, 3
                raise ValueError(f"unknown feature {name}")
            requested.add(name)
    if dist:
        for key, value in base["engine"].items():
            if key in identity and value != "@build":
                identity[key] = value
        check("engine", "version", identity["version"], dist.version, identity["version"] == dist.version)
        spec = dist.metadata.get("Requires-Python", "")
        check("python", "python", spec, host["python"], satisfies(host["python"], spec))
        if identity["wheel_tags"] or not any(row["status"] == "unverified" for row in checks):
            check_platform(identity["wheel_tags"], host, check)
        if args.do_import and not mixed:
            original = sys.path
            try:
                sys.path = paths
                inspect_core(identity, check)
            finally:
                sys.path = original
    if args.wheel:
        identity["wheel_sha256"] = digest(args.wheel)
    for data in documents:
        for key, spec in data.get("requires_engine", {}).items():
            check("engine", key, spec, identity[key], satisfies(identity[key], spec))
        for package in data.get("packages", []):
            name = package["name"]
            spec = package.get("specifier", "")
            found = next((d.version for d in metadata.distributions(name=name, path=paths)), None)
            check("package", name, spec or "installed", found, satisfies(found, spec))

    def optional(kind, name, wanted, found, passed):
        return passed

    if args.arch == "cuda" or any(group.get("arch") == "cuda" for group in groups.values()):
        cuda = base["backends"]["cuda"]
        cuda_check = check if args.arch == "cuda" else optional
        cuda_check("backend", "cuda", cuda["platforms"], system, system in cuda["platforms"])
        check_group(cuda, host, loader, cuda_check, system, enumerate_gpus=args.arch == "cuda")
    if args.arch == "cuda":
        major = int((host["driver_version"] or "13").split(".")[0])
        runtimes = ["libcudart.so"] + [f"libcudart.so.{v}" for v in range(major, 11, -1)] + ["libcudart.so.11.0"]
        if system == "Windows":
            runtimes = ["cudart64_13.dll", "cudart64_12.dll", "cudart64_110.dll"]
        _, runtime = opened(runtimes, loader)
        host["cuda_runtime_version"] = probe(runtime, "cudaRuntimeGetVersion")
    for name, group in groups.items():
        feature = check_group(group, host, loader, check if name in requested else optional, system)
        for key in ("pip_hint", "env"):
            if key in group:
                feature[key] = group[key]
        features[name] = feature
    report["ok"] = all(row["status"] != "missing" for row in checks)
    if any(row["kind"] == "mixed" for row in checks):
        return report, 3
    required_missing = any(features[n]["status"] == "missing" for n in requested)
    return report, int(dist is None or required_missing or (args.strict and not report["ok"]))


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        if self.json_output:
            print(json.dumps(dict(ok=False, error=message)))
        super().error(message)


def main(argv=None, loader=load_library):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--require", "--feature", action="append", default=[])
    parser.add_argument("--also", type=Path, action="append", default=[])
    parser.add_argument("--import", dest="do_import", action="store_true")
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--strict", action="store_true")
    argv = sys.argv[1:] if argv is None else argv
    parser.json_output = "--json" in argv
    if parser.json_output and any(flag in argv for flag in ("-h", "--help")):
        print(json.dumps(dict(ok=True, error=None, help=parser.format_help())))
        return 0
    try:
        args = parser.parse_args(argv)
        report, code = verify(args, loader)
    except (KeyError, ValueError, TypeError, AttributeError, OSError, csv.Error) as error:
        parser.error(str(error))
    if code:
        report["error"] = {1: "environment check failed", 3: "mixed installation"}[code]
    if args.json:
        print(json.dumps(report))
    else:
        print("kind | name | wanted | found | status")
        for row in report["checks"]:
            print(" | ".join(map(str, row.values())))
        for key, value in report["identity"].items():
            print(f"{key} = {value}")
    for row in report["checks"]:
        if row["status"] != "ok":
            print(f"warning: {row['kind']} {row['name']} wanted {row['wanted']}, found {row['found']}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
