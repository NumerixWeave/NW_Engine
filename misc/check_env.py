#!/usr/bin/env python3
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Check the current Python environment against a requirement list.

Usage, from the root of the source tree:

    python misc/check_env.py --for build|test [--arch cpu,cuda] [--strict]

`--for build` reads requirements_dev.txt, the packages that
`python setup.py bdist_wheel` needs; `--for test` reads
requirements_test.txt, the packages the tests under tests/ need besides the
nw-engine wheel. Each requirement is reported as met when its distribution
is installed, its version satisfies the specifier and its import package can
be found. With `--arch cuda` the script also looks for the shared libraries
that the CUDA backend opens at run time, by the names and in the order of
taichi/rhi/cuda/cuda_driver.cpp.

The script prints one table. The exit code is 1 when something is missing
and `--strict` is given, and 0 otherwise; without `--strict` a missing
requirement only produces a warning.

Only the standard library is needed. `packaging` is used for specifiers and
environment markers when it is installed; otherwise a smaller evaluator
handles the forms the two lists use.
"""

import argparse
import ctypes
import importlib.util
import json
import os
import platform
import re
import sys
from importlib import metadata
from typing import Callable, List, NamedTuple, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIREMENT_FILES = {
    "build": "requirements_dev.txt",
    "test": "requirements_test.txt",
}

# Distributions whose import package is not the distribution name with
# dashes replaced by underscores. Keys are canonical names (see canonical()).
IMPORT_NAMES = {
    "pillow": "PIL",
    "pyyaml": "yaml",
    "pytest-xdist": "xdist",
    "scikit-build": "skbuild",
}


def _cuda_libraries():
    path = os.path.join(ROOT, "python", "taichi", "nw", "env_definition.json")
    try:
        with open(path, encoding="utf-8") as stream:
            definition = json.load(stream)
    except FileNotFoundError:
        raise SystemExit(f"Missing environment definition at {path}. Run check_env.py in the source tree.") from None
    driver = definition["backends"]["cuda"]["libraries"]
    sparse = definition["features"]["cuda_sparse"]["libraries"]
    return {lib["name"]: lib for lib in driver + sparse}


_CUDA_PATTERNS = _cuda_libraries()
CUDA_LIBRARIES = tuple(_CUDA_PATTERNS)

_SPARSE_GPU_TESTS = [
    "tests/python/test_sparse_matrix.py::test_gpu_sparse_matrix",
    "tests/python/test_sparse_matrix.py::test_gpu_sparse_matrix_ops",
    "tests/python/test_sparse_linear_solver.py::test_gpu_sparse_solver",
    "tests/python/test_sparse_linear_solver.py::test_gpu_sparse_solver2",
    "tests/python/test_sparse_cg.py::test_cg_cuda",
]

CUDA_LIBRARY_TESTS = {
    "cuda": ["every CUDA test"],
    "cusparse": _SPARSE_GPU_TESTS,
    "cusolver": [
        "tests/python/test_sparse_linear_solver.py::test_gpu_sparse_solver",
        "tests/python/test_sparse_linear_solver.py::test_gpu_sparse_solver2",
    ],
    "cublas": ["tests/python/test_sparse_cg.py::test_cg_cuda"],
}


class Requirement(NamedTuple):
    name: str
    specifier: str
    marker: str


class Result(NamedTuple):
    kind: str  # "python" or "cuda"
    name: str
    wanted: str
    found: str
    status: str  # "ok", "missing", "version", "no import"
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _import_packaging():
    try:
        from packaging.markers import Marker  # pylint: disable=C0415
        from packaging.specifiers import SpecifierSet  # pylint: disable=C0415
        from packaging.version import Version  # pylint: disable=C0415
    except ImportError:
        return None
    return Marker, SpecifierSet, Version


# None when `packaging` is not installed; the fallback evaluators are used then.
_packaging = _import_packaging()


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def import_name_for(dist_name: str) -> str:
    key = canonical(dist_name)
    return IMPORT_NAMES.get(key, key.replace("-", "_"))


_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(.*)$")


def parse_requirements(text: str) -> List[Requirement]:
    """Parse a requirement list: one `name[extras] specifier ; marker` per line.

    Comments start with `#` at the start of a line or after a space. Options
    (`-r`, `-e`, ...) and URLs are refused, so that every line names a
    distribution that can be checked.
    """
    requirements = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = re.sub(r"(^|\s)#.*$", "", raw).strip()
        if not line:
            continue
        if line.startswith("-") or "://" in line or "@" in line:
            raise ValueError(f"line {number}: unsupported requirement {raw.strip()!r}")
        spec, _, marker = line.partition(";")
        match = _NAME_RE.match(spec.strip())
        if not match:
            raise ValueError(f"line {number}: cannot parse {raw.strip()!r}")
        requirements.append(Requirement(match.group(1), re.sub(r"\s+", "", match.group(2)), marker.strip()))
    return requirements


def _marker_environment() -> dict:
    return {
        "os_name": os.name,
        "sys_platform": sys.platform,
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
        "python_version": ".".join(platform.python_version_tuple()[:2]),
    }


def marker_applies(marker: str, environment: Optional[dict] = None) -> bool:
    if not marker:
        return True
    if _packaging is not None:
        Marker = _packaging[0]
        return Marker(marker).evaluate(environment)
    env = _marker_environment()
    env.update(environment or {})
    # Fallback: clauses `name == 'value'` or `name != 'value'` joined by `and`.
    for clause in re.split(r"\s+and\s+", marker.strip()):
        match = re.fullmatch(r"\s*(\w+)\s*(==|!=)\s*(['\"])(.*?)\3\s*", clause)
        if not match or match.group(1) not in env:
            raise ValueError(f"unsupported environment marker {marker!r}")
        equal = str(env[match.group(1)]) == match.group(4)
        if equal != (match.group(2) == "=="):
            return False
    return True


def _version_key(version: str) -> Tuple[int, ...]:
    parts = []
    for part in version.split("+")[0].split("."):
        match = re.match(r"\d+", part)
        if not match:
            break
        parts.append(int(match.group()))
        if match.end() != len(part):
            break
    return tuple(parts)


def _compare(a: Tuple[int, ...], b: Tuple[int, ...]) -> int:
    n = max(len(a), len(b))
    a = a + (0,) * (n - len(a))
    b = b + (0,) * (n - len(b))
    return (a > b) - (a < b)


def _fallback_satisfies(version: str, specifier: str) -> bool:
    have = _version_key(version)
    for clause in specifier.split(","):
        match = re.fullmatch(r"(~=|==|!=|<=|>=|<|>)(.+)", clause.strip())
        if not match:
            raise ValueError(f"unsupported version specifier {specifier!r}")
        op, value = match.groups()
        if op in ("==", "!=") and value.endswith(".*"):
            prefix = _version_key(value[:-2])
            equal = (have + (0,) * len(prefix))[: len(prefix)] == prefix
            ok = equal if op == "==" else not equal
        else:
            want = _version_key(value)
            c = _compare(have, want)
            if op == "~=":
                prefix = want[:-1]
                ok = c >= 0 and _compare(have[: len(prefix)], prefix) == 0
            else:
                ok = {"==": c == 0, "!=": c != 0, "<=": c <= 0, ">=": c >= 0, "<": c < 0, ">": c > 0}[op]
        if not ok:
            return False
    return True


def satisfies(version: str, specifier: str) -> bool:
    if not specifier:
        return True
    if _packaging is not None:
        SpecifierSet, Version = _packaging[1], _packaging[2]
        try:
            return SpecifierSet(specifier).contains(Version(version), prereleases=True)
        except Exception:  # pylint: disable=W0703
            return False
    return _fallback_satisfies(version, specifier)


def installed_version(dist_name: str) -> Optional[str]:
    for name in (dist_name, canonical(dist_name), canonical(dist_name).replace("-", "_")):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def importable(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def check_requirement(req: Requirement) -> Result:
    wanted = req.specifier or "any"
    version = installed_version(req.name)
    if version is None:
        return Result("python", req.name, wanted, "-", "missing")
    if not satisfies(version, req.specifier):
        return Result("python", req.name, wanted, version, "version")
    module = import_name_for(req.name)
    if not importable(module):
        return Result("python", req.name, wanted, version, "no import", f"cannot find module {module}")
    return Result("python", req.name, wanted, version, "ok")


def requirements_path(purpose: str, root: str = ROOT) -> str:
    return os.path.join(root, REQUIREMENT_FILES[purpose])


def check_requirements(purpose: str, root: str = ROOT, environment: Optional[dict] = None) -> List[Result]:
    with open(requirements_path(purpose, root), encoding="utf-8") as f:
        requirements = parse_requirements(f.read())
    return [check_requirement(r) for r in requirements if marker_applies(r.marker, environment)]


def cuda_library_names(library: str, driver_major: Optional[int], system: str) -> List[str]:
    """Expand the source definition's file names in backend search order."""
    patterns = _CUDA_PATTERNS[library]["windows" if system == "Windows" else "linux"]
    if driver_major is None:
        # Version-dependent libraries require a driver even for the unversioned fallback.
        return [] if any("{major" in name for name in patterns) else list(patterns)
    return [name.replace("{major}", str(driver_major)).replace("{major-1}", str(driver_major - 1)) for name in patterns]


Loader = Callable[[str], object]


def _try_load(loader: Loader, name: str):
    try:
        return loader(name)
    except OSError:
        return None


def cuda_driver_version(loader: Optional[Loader] = None, system: Optional[str] = None):
    """Return (library name, driver version) or (None, None) without a driver."""
    loader = loader or ctypes.CDLL
    system = system or platform.system()
    if system not in ("Linux", "Windows"):
        return None, None
    for name in cuda_library_names("cuda", None, system):
        lib = _try_load(loader, name)
        if lib is None:
            continue
        version = ctypes.c_int(0)
        if lib.cuDriverGetVersion(ctypes.byref(version)) != 0:
            return name, None
        return name, version.value
    return None, None


def check_cuda(loader: Optional[Loader] = None, system: Optional[str] = None) -> List[Result]:
    loader = loader or ctypes.CDLL
    system = system or platform.system()
    if system not in ("Linux", "Windows"):
        note = "the CUDA backend runs on Linux and Windows only"
        return [Result("cuda", lib, "-", "-", "missing", note) for lib in CUDA_LIBRARIES]
    driver_name, driver_version = cuda_driver_version(loader, system)
    results = []
    if driver_name is None:
        results.append(Result("cuda", "cuda", "driver >= 10.0", "-", "missing", "no CUDA driver library"))
    elif driver_version is None or driver_version < 10000:
        found = f"{driver_name} (version {driver_version})"
        results.append(Result("cuda", "cuda", "driver >= 10.0", found, "version"))
    else:
        found = f"{driver_name} ({driver_version // 1000}.{driver_version % 1000 // 10})"
        results.append(Result("cuda", "cuda", "driver >= 10.0", found, "ok"))
    major = driver_version // 1000 if driver_version else None
    for library in CUDA_LIBRARIES[1:]:
        names = cuda_library_names(library, major, system)
        wanted = " | ".join(names) if names else "-"
        found = next((n for n in names if _try_load(loader, n) is not None), None)
        if found:
            results.append(Result("cuda", library, wanted, found, "ok"))
        else:
            note = "needs the CUDA driver" if not names else ""
            results.append(Result("cuda", library, wanted, "-", "missing", note))
    return results


def format_table(results: List[Result]) -> str:
    rows = [("kind", "name", "wanted", "found", "status")]
    for r in results:
        status = r.status + (f" ({r.note})" if r.note else "")
        rows.append((r.kind, r.name, r.wanted, r.found, status))
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    lines = []
    for row in rows:
        cells = [row[i].ljust(widths[i]) for i in range(4)] + [row[4]]
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines)


def cuda_wanted(wanted_archs: str) -> str:
    """Read TI_WANTED_ARCHS: "yes" if CUDA is asked for, "no" if it is
    excluded or not among the archs named, "maybe" if all archs are wanted."""
    exclude = wanted_archs.startswith("^")
    names = {a.strip() for a in wanted_archs.lstrip("^").split(",") if a.strip()}
    named = bool(names & {"cuda", "gpu"})
    if not names:
        return "maybe"
    if exclude:
        return "no" if named else "maybe"
    return "yes" if named else "no"


class SessionReport(NamedTuple):
    text: str
    blocking: List[str]


def session_report(
    wanted_archs: str,
    root: str = ROOT,
    loader: Optional[Loader] = None,
    system: Optional[str] = None,
) -> SessionReport:
    """Check the test requirements, and the CUDA libraries when CUDA tests run.

    Missing packages are blocking. Missing CUDA libraries are blocking only
    when CUDA is asked for explicitly; when CUDA is merely available, the
    report names the tests that need them instead.
    """
    results = check_requirements("test", root)
    blocking = [r.name for r in results if not r.ok]
    notes = []
    wanted = cuda_wanted(wanted_archs)
    run_cuda = wanted == "yes"
    if wanted == "maybe":
        run_cuda = cuda_driver_version(loader, system)[0] is not None
        if not run_cuda:
            notes.append("CUDA: no driver library found, CUDA tests will not run.")
    if run_cuda:
        cuda = check_cuda(loader, system)
        results += cuda
        for r in cuda:
            if r.ok:
                continue
            if wanted == "yes":
                blocking.append(r.name)
            tests = ", ".join(CUDA_LIBRARY_TESTS[r.name])
            notes.append(f"CUDA library {r.name} not found; these tests will fail: {tests}")
    text = "Test environment (misc/check_env.py --for test):\n" + format_table(results)
    if notes:
        text += "\n" + "\n".join(notes)
    return SessionReport(text, blocking)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check the environment against a requirement list.")
    parser.add_argument("--for", dest="purpose", required=True, choices=sorted(REQUIREMENT_FILES))
    parser.add_argument("--arch", default="cpu", help="comma-separated: cpu, cuda (default: cpu)")
    parser.add_argument("--strict", action="store_true", help="exit with 1 when something is missing")
    parser.add_argument("--root", default=ROOT, help="directory that holds the requirement lists")
    args = parser.parse_args(argv)

    archs = {a.strip() for a in args.arch.split(",") if a.strip()}
    unknown = archs - {"cpu", "cuda"}
    if unknown:
        parser.error(f"unknown arch: {', '.join(sorted(unknown))}")

    results = check_requirements(args.purpose, args.root)
    if "cuda" in archs:
        results += check_cuda()
    print(f"Environment check for {args.purpose} ({requirements_path(args.purpose, args.root)}):")
    print(format_table(results))

    missing = [r.name for r in results if not r.ok]
    if not missing:
        return 0
    if args.strict:
        print(f"error: not met: {', '.join(missing)}", file=sys.stderr)
        return 1
    print(f"warning: not met: {', '.join(missing)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
