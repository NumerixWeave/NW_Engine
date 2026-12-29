# NW Engine

**A Taichi runtime fork for NumerixWeave, focused on native CUDA support on
NVIDIA GB10.** The fork adapts Taichi's LLVM backend to build on Linux ARM64
and generate native `sm_121` code. Existing Python code still uses
`import taichi`.

## Which runtime should I use?

| If you need… | Start here |
| --- | --- |
| A standard Taichi installation on a platform already supported upstream | Use [upstream Taichi](https://github.com/taichi-dev/taichi). |
| Native `sm_121` on Linux ARM64 and GB10 (for example, DGX Spark) | Install `nw-engine` from PyPI or a wheel from the [releases](https://github.com/NumerixWeave/NW_Engine/releases), or build this fork from source using [BUILD.md](BUILD.md). |
| Direct field cuFFT or native NCCL halo exchange | Those are NumerixWeave features. They are implemented in NumerixWeave, not in this runtime. |

The initial build target is Linux ARM64, CPython 3.12 and LLVM 22. An
earlier GB10 build exercised CPU and CUDA; that does not qualify every
revision of this fork. The releases also have wheels for Linux x86-64 and
macOS ARM64; the notes of each release state what was tested on each
platform. No claim is made for Windows. CPU, CUDA and the C API are enabled in
the documented build; OpenGL and Vulkan are off.

**macOS performance.** Performance work currently targets Linux (x86-64, ARM64
and NVIDIA GPUs). The macOS ARM64 wheel is supported for correctness, but it is
not tuned, and some operations may run slower than in earlier releases. Please
report wrong results on macOS as bugs. Once the Linux wheels have measured
per-device defaults, macOS will get the same performance work.

## Get the source

```sh
git clone --recurse-submodules https://github.com/NumerixWeave/NW_Engine.git
cd NW_Engine
```

[Build a wheel and smoke-test it](BUILD.md). Prebuilt wheels for CPython
3.12 on Linux ARM64, Linux x86-64 and macOS ARM64 are on PyPI:

```sh
python -m pip install nw-engine
```

The same wheels are attached to the GitHub release of their tag, with a
`SHA256SUMS` file. The wheel's distribution is `nw-engine` (version
`0.2.0`), while the package is still imported as `taichi` and
`taichi.__version__` reports the upstream version `1.7.4`. Check the fork's
version with `importlib.metadata.version("nw-engine")`. Stock `taichi` and
`nw-engine` provide the same Python import, so never install both in one
environment. An upstream `pip install taichi` does not select this source.

## Provenance

NW Engine is a fork of
[taichi-dev/taichi](https://github.com/taichi-dev/taichi). It starts from
upstream revision `93c190f` and includes the changes of Taichi v1.7.4
(`b4b956f`). Changes after those revisions are by Shmuel Osovski; the LLVM 22
adaptation draws on Hugh Perkins's
[Quadrants contribution](https://github.com/Genesis-Embodied-AI/quadrants/pull/394).
Original code is copyright The Taichi Authors and licensed under Apache-2.0.
Details are in [PROVENANCE.md](PROVENANCE.md) and [NOTICE](NOTICE).

## Cite, contribute, or report a problem

- **Cite:** Use [CITATION.cff](CITATION.cff) for the fork and record the tag
  or exact commit you used. The DOI for all versions is
  [10.5281/zenodo.25100480](https://doi.org/10.5281/zenodo.25100480); each
  release has its own DOI on that page. For the Taichi language and compiler,
  also cite [Hu et al., 2019](https://doi.org/10.1145/3355089.3356506).
- **Changes and provenance:** [Changelog](CHANGELOG.md) ·
  [Upstream and port history](PROVENANCE.md).
- **Contribute:** [Contributing guide](CONTRIBUTING.md) ·
  [Security reporting](SECURITY.md).
- **License:** [Apache-2.0](LICENSE) · [Attributions](NOTICE).
