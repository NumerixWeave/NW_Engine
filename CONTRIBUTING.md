# Contributing to NW Engine

Use this repository for changes specific to the fork, including GB10
builds, LLVM 22 compatibility and NumerixWeave integration. For issues that
also affect upstream Taichi, link to the corresponding upstream issue when
one exists. See the [code of conduct](CODE_OF_CONDUCT.md).

1. Start from the public development branch once it is available.
2. Clone recursively and follow the [build guide](BUILD.md).
3. Include a focused regression test for behavior changes. For a build or
   backend change, state the OS, architecture, Python, compiler, and
   driver or backend tested. Mark other platforms as untested.
4. Open a pull request with the problem, the change, and reproduction or
   verification steps. Keep generated binaries, machine-specific paths,
   credentials, and private simulation data out of the diff.

For potential vulnerabilities, follow [SECURITY.md](SECURITY.md) instead
of opening a public issue.
