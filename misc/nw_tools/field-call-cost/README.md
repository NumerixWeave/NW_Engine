# Cost per call of the field operations

Times repeated calls of the `ti.nw.linalg` field operations on one set of fields, the same operations written as plain Taichi kernels, and the two parts of an engine call: the Python preparation and the kernel launch. Needs an NW Engine Python environment with NumPy; no NumerixWeave installation.

```sh
bash run_all.sh cpu results
bash run_all.sh cuda results
python fcbench.py --arch cpu --shapes scalar mat9 --elements 1000 --dtypes f64 \
    --ops axpy dot --out selected.jsonl
```

`PYTHON` selects the interpreter of the sweep. The sweep appends to `OUTDIR/ARCH.jsonl`, one JSON line per case: nine operations (`copy`, `fill`, `scale`, `axpy`, `axpby`, `dot`, `norm_sq`, `norm`, `max_abs`) on fields of scalars, 3-vectors, 6-vectors, 3x3 and 9x9 matrices with 1,000 and 1,000,000 elements, in f64 and f32, which is 180 lines per backend, and, for each of the 20 combinations, the 13 kernels of `launch_ladder` and the 11 calls of `reduction_ladder` (below), 480 more lines. Each combination of shape, size and dtype runs in its own process, with backend fallback and the offline cache off. The sweep continues after a failed process and exits nonzero if any failed. The largest case holds two fields of 648 MB.

## Reading a record

All times are microseconds per call: the median over `repeats` batches of `calls` calls, after one batch of warm-up calls. `ti.sync()` precedes every batch.

| Key | Meaning |
|---|---|
| `engine_us`, `plain_us` | Time until the calls returned. On CUDA launches are asynchronous, so for small fields this is host time; with long kernels a full launch queue can add device time. On CPU it includes the computation. |
| `engine_synced_us`, `plain_synced_us` | The same batch including the final `ti.sync()`. |
| `prepare_us` | The public operation with the ways into a Taichi kernel replaced by a Python recorder: operand checks, descriptors, views and the choice of kernel arguments, without a launch. |
| `launch_us` | The engine's kernel launched with the arguments recorded there, the way the operation does it: Taichi's argument processing, the instance lookup if there is one, and the launch. On CPU it includes the computation. |
| `launch_synced_us` | The same batch including the final `ti.sync()`. |
| `kernel`, `arrays` | The kernel the operation launches and the number of array views passed to it. |
| `built_per_call` | Descriptors and views formed per timed engine call, 0 when the kept ones are used; null for an engine without the counters. |
| `values` | One result of each form from the same initial values: the reduction, or the first component of the first element written. Sums can differ in their last digits because the order of additions is not fixed. |

`prepare_us` and `launch_us` are timed separately, so their sum only approximates `engine_us`.

## What an argument costs

`--ops launch_ladder` times the plain copy kernel `y <- x` with one thing changed at a time. Added arguments are never read. Records have `launch_us`, `launch_synced_us` and the number of `templates`, `arrays` and `scalars`. Compare them within one process (same shape, size and dtype):

| `variant` | Compare with | Difference |
|---|---|---|
| `template_field`, `template_none` | `base` | One more template argument: a field, or None as for an absent operand. |
| `template_values` | `base` | A string, a tuple of bools and a dtype as template arguments. |
| `scalar` | `base` | One f64 argument; the first argument of a kernel also adds its argument buffer (on CUDA an allocation, a copy and a release). |
| `array` | `scalar` | An array view in place of the f64 argument; both kernels have an argument buffer. |
| `array_x4` | `array` | Three more array views; a third of the difference is the cost of one. |
| `runtime_bound` | `scalar` | A loop bound known only at launch: a serial task that stores it and, on CUDA, a grid sized by the launcher (the full grid, whatever the bound, on an engine without that). |
| `views` | `views_constant_bound` | The same for a bound read from an array's shape. |
| `views_constant_bound` | `base` | Two views in place of two template fields. |
| `views_scalar_x2` | `views` | Two f64 arguments that are not read. |
| `views_coefficients` | `views_scalar_x2` | The two numbers converted once in the serial task and used in the loop (an axpby). |
| `views_template_x7` | `views` | Seven template arguments: four None, a string, a tuple of four bools and a dtype. |

## Where a reduction spends its time

`--ops reduction_ladder` times one dot product in several forms, with the same two keys. Read f32 and f64 separately: on CUDA every launched thread adds its partial sum to the total, after combining the 32 threads of a warp. Engines built before that combination existed for f64 (see the changelog) do one atomic addition per thread in f64, so on those a median over both types describes neither.

| `variant` | What it is |
|---|---|
| `store_only` | A kernel of one task that writes a number to the 0-D field. |
| `host_read_only` | `out[None]` from Python, which waits for the device. |
| `plain_to_field` | The plain kernel: a constant loop bound, the result written to the 0-D field. The plain form of `dot` in the operation records does the same. |
| `plain_to_python` | The same sum returned to Python, which waits for the device in every call. |
| `plain_to_field_and_read` | `plain_to_field` followed by `out[None]`. |
| `runtime_bound` | `plain_to_field` with the loop bound as an argument. On CUDA the launcher sizes the grid from it; an engine without that starts `saturating_grid_dim` blocks for any field, and the difference is then mostly the cost of that grid. |
| `views`, `views_constant_bound` | Array views with the bound read from the array, and with a constant bound. |
| `engine_atomic`, `engine_kahan`, `engine_neumaier` | `la.dot_into` in each reduction mode. The operation records use the default, `"atomic"`. |

An engine reduction is one kernel launch; that kernel writes the result itself, so there is no transfer or second kernel to time. `prepare_us` and `launch_us` of the operation records split it further. `value` is the content of `out` after the calls (`plain_to_python` does not write it).

## Where one call spends its time

```sh
python fcbench.py --arch cuda --breakdown --out breakdown.jsonl
```

`--breakdown` splits one call into layers, for `copy`, `fill`, `axpy` and `dot` in f64 and `dot` in f32 on a scalar field of shape (32, 32, 32), as the engine operation (`kind` `engine`) and as the matching plain kernel (`plain`). It writes one line per operation, kind and layer. Subtract the plain line from the engine line of the same layer to see where the gap is. `us` is microseconds per call: the mean of a batch of `calls` calls, then the median over `repeats` batches (rounded up to a multiple of 5).

| `layer`, `name` | What `us` covers |
|---|---|
| 0 `check` | No `us`. Read it first: the layers count only if `equivalent` is true. |
| 1 `wrapper` | The public call with `Kernel.__call__` and `Kernel._launch_instance` replaced by a function that does nothing: operand checks, kept views, choice of the kernel. For a plain kernel, the decorator's wrapper. Includes the benchmark's own lambda. |
| 2 `kernel_call` | The Python of the method named by `entry` in the check line, with its C++ calls other than the launch. `parts` splits it: `lookup` (arguments and instance), `make_launch_context`, `setters` (the `setter_calls` calls that store an argument), `argument_python` (the rest of the argument loop and the local functions formed per call), `compile_kernel` (finding the compiled kernel) and `after_launch`. |
| 3 `cpp_launch` | The one call `Program.launch_kernel`. On CPU it includes the computation; on CUDA it can include waiting if the launch queue is full. |
| 4 `sync` | `ti.sync()` after the batch, divided by `calls`: the device work the host did not overlap. `after_each_call_us` is a sync after every single call, `idle_us` one with nothing to wait for. |

Layers 1 to 3 add up to the host time of a call, and with layer 4 to the synced time. On CUDA, host and device overlap, so a longer host layer can shorten the sync: compare `public_synced_us` as well.

A plain kernel enters through `Kernel.__call__`, which looks up the compiled instance for its arguments. A repeated engine operation enters through `Kernel._launch_instance` with the key of the instance it used before, so its `lookup` part is only the test for pending fields and one dictionary access. `entry` `__call__` on an engine line means that the kept launch was not used (or an engine without it).

Layers 2 and 3 come from a copy of these methods and `launch_kernel` in the script, with clock readings between the steps and their cost (`clock_ns`) subtracted. The check line compares it with the public call: the same sequence of recorded calls into C++ (`same_binding_calls`: the generation queries with their component, the context of the same kernel, the setters with their arguments, the lookup of the compiled kernel, and a launch with that compiled kernel and that context; other calls into C++ are not recorded), the same fields afterwards (`same_result`), and the same time (`difference_us`, public minus layers 1 to 3, within `tolerance_us`: the largest of 10 %, 1 microsecond and the interquartile range of the public batches). If the first two fail, no layers are written and the exit status is nonzero. If only the time differs, `equivalent` is false. The copy has to follow changes of `kernel_impl.py`.

The garbage collector is off while timing. `garbage_us` in layer 2 is the time of a collection after the batch, per call, not included in `us`. A kernel call leaves nothing for the collector, so it should be close to zero. In older engines each call leaves a reference cycle that holds its launch context, and `garbage_us` is the work of freeing it.

`cpp_scopes` lists the scopes of Taichi's C++ scoped profiler passed in a separate batch, with calls and microseconds per call. Its clock has a resolution of one microsecond, so only the means are useful. A repeated launch passes none, on CPU or CUDA: the engine looks a task function up once and keeps its handle. Engines without kept handles record `cuda_module_get_function` once per task in every CUDA launch, so there `per_call` is also the number of tasks. The rest of layer 3 cannot be split without new scopes in C++.

## Limits

The plain kernels take the fields as `ti.template()` arguments and the coefficients as f64 numbers. They check nothing, have no mask, flag or device coefficient, and compile once per set of fields. Compile time, masks, device coefficients and the fused operations are not measured; the compensated reduction modes are measured only in `reduction_ladder`.

The script also runs on an engine that predates the counters, which gives the comparison before and after a change of the preparation.
