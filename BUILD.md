# Build and smoke-test NW Engine

## Prerequisites

The target build is Linux ARM64 with CPython 3.12, Clang/LLVM 22 (including
LLVM development libraries and CMake configuration), a C++17 build
environment, CMake, Ninja and Git. Use a compiler-compatible C++ standard
library and development headers. The Clang command that emits Taichi's
runtime bitcode requests libc++; runtime libraries alone are not sufficient.
The build makes two bitcode files for the host and two for CUDA:
`runtime_<arch>.bc`, and `runtime_nw_<arch>.bc` with the native bodies of
`ti.nw`. An installation needs both; a file of another build is refused.
The recipe below passes `-DTI_WITH_X11=OFF`, which builds without the X11
window of `ti.GUI` and needs no X11 files. With `TI_WITH_X11=ON` (the
default, as upstream) a Linux build needs X11 development headers and a
linkable libX11 even when OpenGL and Vulkan are disabled. Use headers and
libraries visible to your compiler's sysroot. The CUDA smoke test also
needs a working NVIDIA driver and a visible CUDA device.

Run these commands from the root of a recursive source checkout. If the
checkout already exists, run `git submodule update --init --recursive`
before building. Use the recorded commits, not the latest submodule branches.

Automatically generated source archives of a tag contain neither the
submodule contents nor Git metadata. The build reads the commit from Git, so
those archives cannot be built as they are. Clone the tag recursively
instead.

## Build a wheel

Set `LLVM_DIR` and `CLANG_EXECUTABLE` to the matching paths on your machine.
The example assumes an LLVM 22 installation exposed under
`/usr/lib/llvm-22`.

```sh
python3.12 -m venv .build-venv
. .build-venv/bin/activate
python -m pip install -r requirements_dev.txt
python misc/check_env.py --for build --strict
export CC=clang-22 CXX=clang++-22
export LLVM_DIR=/usr/lib/llvm-22/lib/cmake/llvm
export BUILD_NUM_THREADS=4 CMAKE_BUILD_PARALLEL_LEVEL=4
export TAICHI_CMAKE_ARGS="-DCLANG_EXECUTABLE=/usr/lib/llvm-22/bin/clang++ -DTI_WITH_LLVM=ON -DTI_WITH_CUDA=ON -DTI_WITH_OPENGL=OFF -DTI_WITH_VULKAN=OFF -DTI_WITH_X11=OFF -DTI_WITH_C_API=ON -DTI_BUILD_TESTS=OFF"
python setup.py bdist_wheel --dist-dir dist
```

`requirements_dev.txt` lists the Python packages the build needs, and
`misc/check_env.py --for build` reports which of them are missing or too
old; with `--strict` it exits with status 1 in that case.

`TI_WITH_X11=OFF` is how NW Engine wheels are built. Such a build does not
link libX11 and cannot open a `ti.GUI` window: `ti.GUI(...)` raises "This
build of NW Engine has no window support (built with TI_WITH_X11=OFF)",
while `ti.GUI(..., show_gui=False)` still draws to its canvas and saves
images. The option requires `TI_WITH_OPENGL`, `TI_WITH_VULKAN` and
`TI_WITH_GGUI` to be off; CMake stops with an error otherwise. It has no
effect on macOS, Windows or Android.

If Clang cannot find `cxxabi.h`, install the matching system C++ development
headers or explicitly add the compatible include directory through
`-DCMAKE_CXX_FLAGS` in `TAICHI_CMAKE_ARGS`. Do not switch LLVM versions to
work around a header search-path problem.

The opposite clash occurs with the LLVM 22 packages from apt.llvm.org (seen
on x86_64 Ubuntu 24.04 with LLVM 22.1.8). `libc++-22-dev` depends on
`libc++abi-22-dev`, which installs `cxxabi.h` and `__cxxabi_config.h`
directly in `/usr/lib/llvm-22/include`. The build puts that directory on the
include path for LLVM's own headers, so libc++abi's `cxxabi.h` hides the one
of libstdc++, and `taichi/system/demangling.cpp` fails with `conflicting
types for '__cxa_init_primary_exception'` against GCC 13's
`bits/cxxabi_init_exception.h`. libc++ keeps its own copies in
`/usr/lib/llvm-22/include/c++/v1`, which is all the `-stdlib=libc++` runtime
bitcode command needs, so move the two top-level headers out of the include
path. As root, before or after installing the packages:

```sh
for h in cxxabi.h __cxxabi_config.h; do
  dpkg-divert --package nw-engine-env --rename --divert "/usr/lib/llvm-22/include/$h.libcxxabi" --add "/usr/lib/llvm-22/include/$h"
done
```

The diversion also holds across package upgrades. Running the same loop with
`--remove` in place of `--add` puts the headers back.

The recipe produces `dist/nw_engine-0.2.1.dev1-*.whl`. Its distribution name is
`nw-engine` and its version `0.2.1.dev1` comes from `nw_engine_version.txt`.
The package it installs is still imported as `taichi`, and
`taichi.__version__` still reports the upstream Taichi version `1.7.4`
from `version.txt`. Read the fork's own version with
`importlib.metadata.version("nw-engine")`. Setting `RELEASE_VERSION`
changes only the `nw-engine` version, and `PROJECT_NAME` changes only the
distribution name.

Both `nw-engine` and upstream `taichi` provide `import taichi`. Do not
install them in the same environment: pip treats them as unrelated
distributions and lets one overwrite the other's files.

## Verify a clean installation

In a new Python environment, install the wheel you just built. Run the
smoke test from a directory outside the source checkout so it cannot import
the checkout by accident.

```sh
python -m pip install /path/to/checkout/dist/nw_engine-*.whl
```

If `pip list` shows a `taichi` distribution in the environment, uninstall
it or start from a new environment before running the smoke test.

A wheel as built links the build host's shared libraries: the extension
needs `libz3.so.4` (aarch64 build), `libzstd.so.1` and `libz.so.1` at run
time, plus `libX11.so.6` when built with `TI_WITH_X11=ON`, and the x86_64
build also has an absolute RPATH into the build prefix. Install it only on
a host that has them. To move it to another host, run `auditwheel repair`
(with `patchelf`) on the build host. That copies `libz3` and `libzstd` into
the wheel under `nw_engine.libs/`, points the extension at them with a
relative RPATH and retags the wheel (`manylinux_2_39_aarch64` for a build
on glibc 2.39, so pip needs glibc 2.39 or newer). `auditwheel` leaves
`libz.so.1` and `libX11.so.6` to the host. A repaired wheel built with
`TI_WITH_X11=OFF` therefore needs only glibc, `libz.so.1` (on Debian and
Ubuntu, `zlib1g`), `libstdc++.so.6` and `libgcc_s.so.1` from the host; one
built with `TI_WITH_X11=ON` also needs `libX11.so.6` (`libx11-6`).

`auditwheel repair` adds no licence texts. The NW Engine wheels built by
the project carry, after the repair, a folder
`nw_engine-<version>.dist-info/licenses/third_party/` with the licence files
of the third-party components inside the wheel (the vendored libraries,
the statically linked LLVM and GCC runtime, the compiled-in source
dependencies and the shipped data files), each copied unchanged from the
build host into a folder named after its component, and an `INDEX.md` that
gives each component's version, how it is included, the wheel files it
concerns, where the text was read and its SHA-256, and lists the components
for which no licence file was found. A wheel built and repaired with only
the commands above does not have that folder.

Save the following as `smoke.py`:

```python
import os
from importlib import metadata

import taichi as ti

arch = {"cpu": ti.cpu, "cuda": ti.cuda}[os.environ.get("TI_SMOKE_ARCH", "cpu")]
ti.init(arch=arch, enable_fallback=False, offline_cache=False)
values = ti.field(dtype=ti.f64, shape=16)

@ti.kernel
def compute():
    for i in values:
        values[i] = ti.cast(i, ti.f64) ** 2

compute()
assert values[15] == 225.0
assert ti.lang.impl.current_cfg().arch == arch
print(
    metadata.version("nw-engine"),
    ti.__version__,
    ti._lib.core.get_commit_hash(),
    ti.__file__,
    arch,
)
```

Run `python smoke.py` for CPU and `TI_SMOKE_ARCH=cuda python smoke.py` on a
CUDA host. The upstream version check is off by default in this fork; set
`TI_ENABLE_VERSION_CHECK=ON` to enable it. The first printed value is the NW
Engine version from `nw_engine_version.txt` (currently `0.2.1.dev1`) and the second the Taichi version (`(1, 7, 4)`); if
`metadata.version("nw-engine")` raises `PackageNotFoundError`, the
environment is not using the fork wheel. Record the wheel hash, compiler
version, source commit, platform, driver, and backend. The CUDA smoke test
refuses CPU fallback. These checks exercise basic compilation and
execution; they do not replace application regression suites or prove
support on other platforms.

The printed commit is the `HEAD` of the checkout the wheel was built in.
Build from a checkout of this repository at the tag or commit you intend to
record; a commit from any other repository cannot be looked up here.
`ti._lib.core` is an internal Taichi module and may change between versions.

## Run the test suite

The tests under `tests/` run against the installed wheel and need the
packages in `requirements_test.txt`. Install them into the environment that
holds the wheel, check the environment, then run the tests from the root of
the source checkout:

```sh
python -m pip install /path/to/checkout/dist/nw_engine-*.whl
python -m pip install -r requirements_test.txt
python misc/check_env.py --for test
python tests/run_tests.py -a cpu
```

On a CUDA host, check with `--arch cuda` and run with `-a cuda`.

`misc/check_env.py` prints one table: for each requirement the wanted
version, the installed version and whether it is met. `--arch cuda` adds the
libraries the CUDA backend opens at run time: the driver (`libcuda.so`),
cuSPARSE and cuSOLVER (`lib<name>.so.<driver major>`, then the major before
it, then `lib<name>.so`) and cuBLAS (`libcublas.so.11`, `.12`, `.10`, then
`libcublas.so`). Without cuSPARSE and cuSOLVER the CUDA sparse-matrix and
sparse-solver tests fail; the other CUDA tests do not use them.

`tests/run_tests.py`, and `pytest` run directly on `tests/python`, print the
same table at the start of the session. A missing package is a warning;
with `TI_TEST_ENV_STRICT=1` it stops the session before any test runs. A
missing CUDA library stops a strict session only when CUDA is asked for
(`-a cuda` or `-a gpu`); otherwise the table names the tests that will fail.
Optional frameworks (PyTorch, Paddle) are not in the list; the tests that
use them are skipped when they are not installed.

## Diagnostic: emitted CUDA target

CUDA kernels are emitted for the device's own compute capability (capped at
`sm_121`). To measure whether the target matters, set `TI_NW_CUDA_TARGET`
to a lower target, for example `TI_NW_CUDA_TARGET=sm_86`, before the process
first uses CUDA; it is read once, when the CUDA context is created. Only
`sm_` followed by two or three digits is accepted, naming a target that LLVM
22 knows, from `sm_70` up and not above the device. Targets below `sm_70` are
refused because the warp intrinsics are checked against the device, not the
emitted target. Any other value stops the program with an error rather than
being ignored; unset or empty keeps the default.
The device's reported capability does not change. Kernels in the offline
cache are kept apart by target. `ti._lib.core.nw_cuda_emitted_target()`
returns the target the process emitted code for, or `""` if it has not used
CUDA. This switch is a diagnostic, not a supported interface.

## Diagnostic: CUDA loop unrolling and SLP vectorisation

The CUDA optimisation pipeline (LLVM O3) runs with loop unrolling and SLP
vectorisation on. To measure either, set `TI_NW_CUDA_LOOP_UNROLL` or
`TI_NW_CUDA_SLP` to `0` (off) or `1` (on) before the process first uses
CUDA; like `TI_NW_CUDA_TARGET`, each is read once, when CUDA is initialized.
An empty value, like an unset one, selects the default. Any other value
raises an error naming the variable during CUDA initialization, before the
CUDA context is retained.

With unrolling off, LLVM still fully unrolls loops marked
`#pragma clang loop unroll(full)`; the native bodies of `ti.nw` mark every
loop either for full unrolling or to stay rolled, so their code does not
depend on this switch. Loops of Taichi kernels that are not `ti.static`
carry no mark, so the switch decides whether they are unrolled. On explicit
KKS (f64), whose kernels have such loops over small local vectors and matrices, the
per-thread local memory (`__local_depot`) in the PTX of `compute_phi_rate`,
`compute_primary_terms`, `advance_phi` and `compute_c` was 2976, 216, 304
and 0 bytes with unrolling off, and 0, 0, 280 and 0 bytes with it on, equal
to stock Taichi 1.7.4's. SLP on or off made no difference to the step time
of that case.

Kernels in the offline cache and their cached PTX are kept apart by both
settings. `ti._lib.core.nw_cuda_pipeline()` returns the settings the process
used, such as `"unroll=1,slp=1"`, or `""` if it has not used CUDA. These
switches are diagnostics, not a supported interface.

## Diagnostic: store-forwarding audit

`cfg_optimization` replaces a load with a value stored earlier when every
store that may have written the loaded address stored that value. The check
in Taichi 1.7.4 missed stores that a later store through the same index
overwrites, so a load could take a stale value (see `CHANGELOG.md`). Set `TI_NW_FWD_AUDIT=1` to print one line on stderr for
each load (or identical store) that the old check would have replaced and the
current one keeps; set it to a file path to append the lines to that file
instead. Each line names the kernel, the statement, the pointer (field or
ndarray) and the value the old check would have used. The variable is read
once per process; unset, empty or `0` turns the audit off, and then the pass
does no second scan and prints nothing. A line for an identical store can be a
false report: it is printed before the pass checks that the old value equals
the value being stored, so such a store may have been kept by the old check
too. Lines for loads are exact.
Kernels taken from the offline cache are not compiled again and print
nothing, so run with `offline_cache=False` or an empty cache. This switch is a
diagnostic, not a supported interface.

## CUDA PTX offline cache

CUDA saves driver-accepted PTX beside the kernel IR after resolving every task
entry point. Warm launches reuse the image when the build, target and compiler
settings match. Set `TI_NW_CUDA_PTX_CACHE=0` before starting the process to
use only IR. The default is on. Quantized kernels, non-default quantization
options, external bitcode, real-function calls, non-AST kernels, LLVM AOT
and LLVM kernel IR dumps bypass PTX reuse.

## Diagnostic: JIT and offline-cache counters

Set `TI_NW_CUDA_JIT_STATS=1` to print one line on stderr at the end of every
program (when it is finalized, as by `ti.reset()` or a new `ti.init()`),
with the totals of the process so far:

```
[TI_NW_CUDA_JIT_STATS] programs=1 runtime_modules=1 kernel_modules=3 ptx_bytes=... driver_loads=4 cache_memory_hits=... cache_disk_hits=... cache_misses=... cache_disk_failures=... cache_files_read=... cache_read_bytes=... cache_files_written=... cache_write_bytes=... ptx_cache_hits=... ptx_cache_saved=... ptx_cache_rejected=... ptx_cache_bypassed=...
```

`runtime_modules` and `kernel_modules` count the modules registered
on CUDA (the runtime module of each program, and each kernel at its first
launch in a program), `ptx_bytes` the bytes of newly emitted PTX and `driver_loads` the
calls of `cuModuleLoadDataEx`; these four stay 0 on other backends. The
PTX counters count reused images, kernel files published with PTX, rejected
images or envelopes, and registrations that bypassed the PTX cache.
On a clean run, `driver_loads = runtime_modules + kernel_modules`. Each cached
image that reaches the driver and fails loading or task lookup adds one load
for the retry. Rejections before the driver call add no extra load. The other
cache counters count offline-cache lookups (a memory hit finds data the
program already holds, a disk hit reads a `.tic` file, a miss compiles; a
disk failure is a listed `.tic` file that could not be loaded and is also a
miss) and the `.tic` files read and written with their sizes. The variable
is read once per process; unset, empty or `0` prints nothing. The times of
the same path are in the scoped profiler
(`ti.profiler.print_scoped_profiler_info()`), which keeps one tree per
thread: kernel tasks are compiled on the compile threads, so their scopes
are in those threads' trees. This switch is a diagnostic, not a supported
interface.

## Verify an environment

Use the Python interpreter from the environment you want to check. The wrapper
runs in isolated mode and reconstructs the package search order from
`PYTHONPATH`, the enabled user site and the interpreter paths. Locate the
wrapper and read the definition without importing Taichi using metadata.

```sh
check=$(python3 -c 'from importlib.metadata import distribution; print(distribution("nw-engine").locate_file("taichi/nw/env_check.sh"))')
cat "$(dirname "$check")/env_definition.json"
PYTHON=python3 sh "$check" --json --strict
PYTHON=python3 sh "$check" --arch cuda --require cudss,mgpu --import --json --strict
```

Every run probes all defined features. Only features selected by `--require`
(alias `--feature`) can fail the run. `nccl` selects `mgpu` unless a definition
provides its own `nccl`. CUDA requires the driver. Select `cuda_sparse` to
require cuSPARSE, cuSOLVER and cuBLAS. GPU enumeration needs `--arch cuda`.
A failed driver initialization gives an empty GPU list. `--import` checks the
core commit and reads LLVM and capabilities. Running with `-m taichi.nw.env_check`
imports Taichi before verification.

Repeat `--also FILE` for trusted consumer definitions. Each needs `schema` 1
and a `consumer` with `name` and `version`. Optional `requires_engine` maps
`version` and/or `capabilities_version` to version comparisons. Optional
`packages` lists objects with `name` and optional `specifier`. For example,

```json
{
  "schema": 1,
  "consumer": {"name": "kit", "version": "1"},
  "requires_engine": {"capabilities_version": ">=49"},
  "packages": [{"name": "mpi4py"}],
  "features": {
    "transport": {
      "arch": "cuda",
      "driver_min": "12.0",
      "env": ["KIT_NCCL"],
      "libraries": [
        {"name": "nccl", "linux": ["libnccl.so.2"], "override_env": "KIT_NCCL",
         "version": ">=2", "version_from": "ncclGetVersion"}
      ]
    }
  }
}
```

Optional `features` maps names to nonempty `libraries` lists and optional
`arch`, `driver_min`, `env` (variable names), `pip_hint` and `note`. Repeated
feature definitions must agree. Each library needs a name and ordered
`linux` or `windows` candidates. A set `override_env` variable replaces the
list, even when empty. Use `relative_to` for Python roots with `nvidia/` paths.
Use comma-separated comparisons for `version` or a single floor for
`min_version`. Both require a `version_from` probe. Allowed probes are
`cuDriverGetVersion`, `ncclGetVersion`, `nvrtcVersion`, `cudssGetProperty`,
`cusparseGetProperty`, `cusolverGetProperty` and `cublasGetProperty`.
Library presence alone cannot establish MPI or cuFFT build support.

`--json` emits one object with `ok` and `error` (null on successful exit).
Invalid input can return just these fields. Schema 1 reports include

- `identity` with distribution, versions, commits, location, wheel tags and
  RECORD and core SHA-256 hashes. Editable installs report unverified identity.
  Only `--wheel FILE` supplies `wheel_sha256`.
- `host` with Python, platform, glibc, driver and CUDA runtime versions and
  `gpus` (index, name and memory in MB). Unknown values are null.
- `definitions` with path and SHA-256, and `checks` with kind, name, wanted,
  found and status.
- `features` with found or missing status, library names, paths and versions,
  plus `env` and `pip_hint` when defined.

Exit 0 allows warnings. Exit 1 indicates an absent engine, a missing required
feature or a failed check under `--strict`. Exit 2 indicates invalid arguments
or input files. Exit 3 indicates a mixed installation.
