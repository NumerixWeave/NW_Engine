# NW Engine measurement and test tools

Maintenance tools for NW Engine: benchmark harnesses that time `ti.nw`
operations against the callers that use them, pytest plugins and small log
readers. They are not installed with the wheel. Each folder has a README with
what the tool does, how to run it, what it needs and its limits.

Harnesses that measure NumerixWeave code take the path of a NumerixWeave source
tree in `NW_PUBLIC` (or the variables their README names) and the interpreter
of an NW Engine environment in `PYTHON`. Shell scripts are invoked with
`bash`; they are not tracked as executable.

## NumerixWeave source folders

NumerixWeave packages import one another, and the set changes as the tree
grows: importing `tifem`, for example, also imports other NumerixWeave
packages, among them `nw_capabilities` (`libs/nw-capabilities/src`) and
`tiprpo` (`libs/tiprpo/src`). A hand-picked list of folders therefore fails
sooner or later with `ModuleNotFoundError`. The rule is: put every
`libs/*/src` and `apps/*/src` folder of the NumerixWeave tree on `PYTHONPATH`.

```sh
NW=/path/to/NumerixWeave/source/tree
for d in "$NW"/libs/*/src "$NW"/apps/*/src; do PYTHONPATH=$d${PYTHONPATH:+:$PYTHONPATH}; done
export PYTHONPATH
```

The harnesses that take `NW_PUBLIC` put that tree's `src` folders on the path
themselves (each README says which). force-cfg-plugin and
solver-wall-time-per-iteration import NumerixWeave from the caller's
`PYTHONPATH`; set it with the loop above.

## Tools

| Tool | What it does |
|---|---|
| [callsite-sweep](callsite-sweep/) | First launch of a synthetic tensor caller against its number of call sites, in five kernel layouts, with the scoped-profiler breakdown. |
| [consumer-benches](consumer-benches/) | NumerixWeave spectral callers (damage, tisolvers, Yld, MechBase) on their reference and `ti.nw` paths, cold and cached. |
| [demo-large-inputs](demo-large-inputs/) | Builds larger inputs and matching configs for three NumerixWeave demos (FEM 25, FFT 06, FEM 04b). |
| [field-call-cost](field-call-cost/) | Time per call of the `ti.nw.linalg` field operations against plain Taichi kernels, split into Python preparation and kernel launch. |
| [force-cfg-plugin](force-cfg-plugin/) | pytest plugin that forces `cfg_optimization=True` in every `ti.init` and lifts tifem's refusal of it. |
| [hencky-adapter-bench](hencky-adapter-bench/) | Hencky log/exp functions and the Hencky plasticity brick on the reference and native spectral paths. |
| [isolate-crashing-test](isolate-crashing-test/) | Runs each test of one file in its own process and prints those that do not pass. |
| [junit-diff](junit-diff/) | Outcome differences between two pytest JUnit XML files. |
| [kernel-timing-plugin](kernel-timing-plugin/) | pytest plugin recording compile, first-launch and launch time per kernel and test, with its summary tools. |
| [local-solver-bench](local-solver-bench/) | Small dense local solves of NumerixWeave against `ti.nw.solvers` LU and Cholesky. |
| [native-gen](native-gen/) | Writes the native bodies of the operations of `taichi/nw/_native_table.py` from their Python formulas, and checks the committed ones. |
| [native-route-bench](native-route-bench/) | Native body against the inline form of a `ti.nw` operation: paired, randomised processes, compile and run time apart, 1 and 8 call sites. |
| [optin-switch-timing](optin-switch-timing/) | The same NumerixWeave entry point with an opt-in switch off and on. |
| [profile-harnesses](profile-harnesses/) | Element actions at a frozen tangent, production caller against a process-local candidate. |
| [scoped-profile-sum](scoped-profile-sum/) | Sums the engine's scoped-profiler tree in a log over all profiler threads. |
| [solver-wall-time-per-iteration](solver-wall-time-per-iteration/) | Wall time per Krylov iteration of tisolvers CG, BiCGSTAB and GMRES. |
| [spectral-eig-bench](spectral-eig-bench/) | `ti.nw.spectral` eigen, log, exp and polar routines against NumerixWeave and upstream references. |
| [stat-count-pytest](stat-count-pytest/) | Counts `os.stat` calls of a pytest run, with and without an overlaid `taichi` package. |
| [tensor-caller-bench](tensor-caller-bench/) | `ti.nw.tensors` helpers at six NumerixWeave tensor call sites, with a first-launch probe of the push caller. |
| [tensor-route-bench](tensor-route-bench/) | NumerixWeave tensor adapters (SVK, spectral damage, composite fiber, an FFT demo) on reference and native routes. |

Harnesses whose README has a "Worker environment" paragraph give each worker
its own cache and temporary directories. They remove only the `TI_*`
variables they set themselves (the paragraph lists them); every other `TI_*`
variable, for example a compiler switch, reaches the workers unchanged.
tensor-caller-bench is the exception: its workers inherit the whole
environment, including temporary and cache directory variables, and run with
the offline cache off.
