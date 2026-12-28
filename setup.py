# Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

# Optional environment variables supported by setup.py:
#   {DEBUG, RELWITHDEBINFO, MINSIZEREL}
#     build the C++ taichi_python extension with various build types.
#
#   TAICHI_CMAKE_ARGS
#     extra cmake args for C++ taichi_python extension.
#
#   PROJECT_NAME
#     distribution name of the wheel. Defaults to "nw-engine".
#
#   RELEASE_VERSION
#     distribution version of the wheel, with or without a leading "v".
#     Defaults to the content of nw_engine_version.txt. It does not change
#     the Taichi version compiled into the package.
#
# The wheel and the compiled package carry two separate versions. The
# distribution is NW Engine, versioned by nw_engine_version.txt and read at
# runtime with importlib.metadata.version("nw-engine"). The import package is
# still `taichi`, and taichi.__version__ reports the upstream Taichi version
# from version.txt, which identifies the Taichi interface the fork provides.

import ast
import glob
import json
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
from distutils.command.clean import clean
from distutils.dir_util import remove_tree
from pathlib import Path

from setuptools import find_packages
from skbuild import setup
from skbuild.command.egg_info import egg_info

try:
    from skbuild.command.build_py import build_py
except ImportError:
    from setuptools.command.build_py import build_py

root_dir = os.path.dirname(os.path.abspath(__file__))

classifiers = [
    "Development Status :: 4 - Beta",
    "Topic :: Software Development :: Compilers",
    "Topic :: Multimedia :: Graphics",
    "Topic :: Games/Entertainment :: Simulation",
    "Intended Audience :: Science/Research",
    "Intended Audience :: Developers",
    "License :: OSI Approved :: Apache Software License",
    "Programming Language :: Python :: 3.12",
]


def read_version_file(name):
    with open(os.path.join(os.path.dirname(__file__), name), "r") as f:
        return f.read().strip().lstrip("v")


def get_version():
    """Return the distribution version of the NW Engine wheel."""
    if os.getenv("RELEASE_VERSION"):
        return os.environ["RELEASE_VERSION"].strip().lstrip("v")
    return read_version_file("nw_engine_version.txt")


def get_taichi_version():
    """Return the upstream Taichi version compiled into the package.

    CMake receives it as three integers, so version.txt must hold exactly
    MAJOR.MINOR.PATCH.
    """
    return read_version_file("version.txt")


project_name = os.getenv("PROJECT_NAME", "nw-engine")
version = get_version()
TI_VERSION_MAJOR, TI_VERSION_MINOR, TI_VERSION_PATCH = get_taichi_version().split(".")

data_files = glob.glob("python/_lib/runtime/*")
print(data_files)
packages = find_packages("python")
print(packages)

# Our python package root dir is python/
package_dir = "python"
definition_path = Path("taichi/nw/env_definition.json")
template = Path(root_dir) / package_dir / definition_path
env_definition = json.loads(template.read_text(encoding="utf-8"))


def source_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root_dir, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def capabilities_version():
    tree = ast.parse(template.with_name("__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "CAPABILITIES_VERSION" for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("Missing CAPABILITIES_VERSION in taichi.nw")


class BuildPy(build_py):
    def run(self):
        super().run()
        if self.dry_run:
            return
        output = Path(self.build_lib) / definition_path
        if output.resolve() == template.resolve():
            raise RuntimeError("Environment definition must be staged outside the source package")
        definition = json.loads(template.read_text(encoding="utf-8"))
        definition["engine"].update(
            version=version,
            taichi_version=get_taichi_version(),
            commit=source_commit(),
            capabilities_version=capabilities_version(),
        )
        output.write_text(json.dumps(definition, indent=2) + "\n", encoding="utf-8")


def remove_tmp(taichi_dir):
    shutil.rmtree(os.path.join(taichi_dir, "assets"), ignore_errors=True)


class EggInfo(egg_info):
    def finalize_options(self, *args, **kwargs):
        if "" not in self.distribution.package_dir:
            # Issue#4975: skbuild loses the root package dir
            self.distribution.package_dir[""] = package_dir
        return super().finalize_options(*args, **kwargs)


def copy_assets():
    taichi_dir = os.path.join(package_dir, "taichi")
    remove_tmp(taichi_dir)

    # A submodule checkout holds a `.git` pointer file that names the
    # build machine's module directory; it has no use inside the package.
    shutil.copytree(
        "external/assets",
        os.path.join(taichi_dir, "assets"),
        ignore=shutil.ignore_patterns(".git"),
    )


class Clean(clean):
    def run(self):
        super().run()
        self.build_temp = os.path.join(root_dir, "_skbuild")
        if os.path.exists(self.build_temp):
            remove_tree(self.build_temp, dry_run=self.dry_run)
        generated_folders = (
            "bin",
            "dist",
            "python/taichi/assets",
            "python/taichi/_lib/runtime",
            "python/taichi/_lib/c_api",
            "taichi.egg-info",
            "python/taichi.egg-info",
            "nw_engine.egg-info",
            "python/nw_engine.egg-info",
            "build",
        )
        for d in generated_folders:
            if os.path.exists(d):
                remove_tree(d, dry_run=self.dry_run)
        generated_files = ["taichi/common/commit_hash.h", "taichi/common/version.h"]
        generated_files += glob.glob("taichi/runtime/llvm/runtime_module/runtime_*.bc")
        generated_files += glob.glob("python/taichi/_lib/core/*.so")
        generated_files += glob.glob("python/taichi/_lib/core/*.pyd")
        for f in generated_files:
            if os.path.exists(f):
                print(f"removing generated file {f}")
                if not self.dry_run:
                    os.remove(f)


def get_cmake_args():
    import shlex

    num_threads = os.getenv("BUILD_NUM_THREADS", multiprocessing.cpu_count())
    cmake_args = shlex.split(os.getenv("TAICHI_CMAKE_ARGS", "").strip())

    use_msbuild = False
    use_xcode = False

    if os.getenv("DEBUG", "0") in ("1", "ON"):
        cfg = "Debug"
    elif os.getenv("RELWITHDEBINFO", "0") in ("1", "ON"):
        cfg = "RelWithDebInfo"
    elif os.getenv("MINSIZEREL", "0") in ("1", "ON"):
        cfg = "MinSizeRel"
    else:
        cfg = None
    build_options = []
    if cfg:
        build_options.extend(["--build-type", cfg])
    if sys.platform == "win32":
        if os.getenv("TAICHI_USE_MSBUILD", "0") in ("1", "ON"):
            use_msbuild = True
        if use_msbuild:
            build_options.extend(["-G", "Visual Studio 17 2022"])
        else:
            build_options.extend(["-G", "Ninja", "--skip-generator-test"])
    if sys.platform == "darwin":
        if os.getenv("TAICHI_USE_XCODE", "0") in ("1", "ON"):
            use_xcode = True
        if use_xcode:
            build_options.extend(["-G", "Xcode", "--skip-generator-test"])
    sys.argv[2:2] = build_options

    cmake_args += [
        f"-DTI_VERSION_MAJOR={TI_VERSION_MAJOR}",
        f"-DTI_VERSION_MINOR={TI_VERSION_MINOR}",
        f"-DTI_VERSION_PATCH={TI_VERSION_PATCH}",
    ]

    if sys.platform == "darwin" and use_xcode:
        os.environ["SKBUILD_BUILD_OPTIONS"] = f"-jobs {num_threads}"
    elif sys.platform != "win32":
        os.environ["SKBUILD_BUILD_OPTIONS"] = f"-j{num_threads}"
    elif use_msbuild:
        # /M uses multi-threaded build (similar to -j)
        os.environ["SKBUILD_BUILD_OPTIONS"] = f"/M"
    if sys.platform == "darwin":
        if platform.machine() == "arm64":
            cmake_args += ["-DCMAKE_OSX_ARCHITECTURES=arm64"]
        else:
            cmake_args += ["-DCMAKE_OSX_ARCHITECTURES=x86_64"]
    return cmake_args


# Control files to be included in package data
BLACKLISTED_FILES = [
    "libSPIRV-Tools-shared.so",
    "libSPIRV-Tools-shared.dll",
    # Nothing in the engine loads the standalone SPIRV-Tools library.
    "libSPIRV-Tools-shared.dylib",
]

WHITELISTED_FILES = [
    "libMoltenVK.dylib",
]


def cmake_install_manifest_filter(manifest_files):
    def should_include(f):
        basename = os.path.basename(f)
        if basename in WHITELISTED_FILES:
            return True
        if basename in BLACKLISTED_FILES:
            return False
        return f.endswith((".so", "pyd", ".dll", ".bc", ".h", ".dylib", ".cmake", ".hpp", ".lib"))

    return [f for f in manifest_files if should_include(f)]


def sign_development_for_apple_m1():
    """
    Apple enforces codesigning for arm64 targets even for local development
    builds. See discussion here:
        https://github.com/supercollider/supercollider/issues/5603
    """
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            for path in glob.glob("python/taichi/_lib/core/*.so"):
                print(f"signing {path}..")
                subprocess.check_call(["codesign", "--force", "--deep", "--sign", "-", path])
            for path in glob.glob("python/taichi/_lib/c_api/lib/*.so"):
                print(f"signing {path}..")
                subprocess.check_call(["codesign", "--force", "--deep", "--sign", "-", path])
        except:
            print("cannot sign python shared library for macos arm64 build")


copy_assets()

force_plat_name = os.getenv("TAICHI_FORCE_PLAT_NAME", "").strip()
if force_plat_name:
    from skbuild.constants import set_skbuild_plat_name

    set_skbuild_plat_name(force_plat_name)

setup(
    name=project_name,
    packages=packages,
    package_dir={"": package_dir},
    version=version,
    description="NW Engine: a fork of the Taichi programming language for NumerixWeave",
    author="Taichi developers (original authors), Shmuel Osovski",
    maintainer="Shmuel Osovski",
    url="https://github.com/NumerixWeave/NW_Engine",
    project_urls={
        "Source": "https://github.com/NumerixWeave/NW_Engine",
        "Changelog": "https://github.com/NumerixWeave/NW_Engine/blob/main/CHANGELOG.md",
        "Upstream Taichi": "https://github.com/taichi-dev/taichi",
    },
    # Wheels are built and tested for CPython 3.12 only.
    python_requires=">=3.12",
    install_requires=[
        package["name"] + package.get("specifier", "") for package in env_definition["packages"]
    ],
    data_files=[
        (os.path.join("_lib", "runtime"), data_files),
    ],
    keywords=["graphics", "simulation"],
    license="Apache Software License (http://www.apache.org/licenses/LICENSE-2.0)",
    include_package_data=True,
    entry_points={
        "console_scripts": [
            "ti=taichi._main:main",
        ],
    },
    classifiers=classifiers,
    cmake_args=get_cmake_args(),
    cmake_process_manifest_hook=cmake_install_manifest_filter,
    cmdclass={"egg_info": EggInfo, "clean": Clean, "build_py": BuildPy},
    has_ext_modules=lambda: True,
)

sign_development_for_apple_m1()
