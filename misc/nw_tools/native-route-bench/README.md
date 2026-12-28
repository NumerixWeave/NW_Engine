# Native route against inline form

Compare `gen:polar3_newton` and `gen:polar3_jacobi` on the same near-identity inputs.

`nrbench.py` times a `ti.nw` operation that has both a native body and an inline Taichi form, and says for each cell whether the native route is faster, neutral or slower than the inline one. It needs an NW engine Python environment with NumPy. Nothing else is imported: the reference expressions are in the file.

```sh
python nrbench.py run --arch cuda --dtype f64 --reuse 1 16 --out results/cuda-f64.jsonl
python nrbench.py run --arch cuda --dtype f64 --reuse 1 16 --out x.jsonl --dry-run   # cells, processes, memory
python nrbench.py run --arch cpu --dtype f32 --rows inverse3 --sites 1 --points 4096 --rounds 3 --out smoke.jsonl
python nrbench.py table results/cuda-f64.jsonl
```

## Rows

| Row | One evaluation | `reference` |
|---|---|---|
| `inverse3` | `ti.nw.tensors.inverse3_det(X)`: inverse, determinant and status, all stored. One point in 64 is singular (a zero last row). | `X.inverse()` and `X.determinant()`, status 0. |
| `inverse3-consumer` | The use NumerixWeave makes of the operation (`libs/ticonstit/src/ticonstit/utils/native_inverse3.py`, `native_inverse3_det`): `on_failure="nan"`, the inverse and the determinant kept, the status dropped. `op` is what its call sites compile today. | The expressions of a call site without the engine: `X.inverse()`, `X.determinant()`. |
| `pullback` | `ti.nw.kinematics.pk1_to_pk2_pullback(P, A, X, native)`: stress, 9x9 tangent and status. `native` asks for the native body of the whole operation. | The same contraction written as one sum over both inverses. |
| `null` | `X @ X`, a kernel without any native operation. Path `op` only. | none |

The rows `assembly-pk2-<element>` and `assembly-pk1-<element>`, for `tet4`, `hex8`, `tet10` and `hex20` (1, 8, 4 and 8 quadrature points), assemble one element matrix per element with one thread per element: over the quadrature points, over the column nodes, which form one weighted column, and over the row nodes, which add one block each, all loops at run time. `pk2` is the material tangent with the deformation gradient formed from nodal displacements (storage `voigt`), `pk1` the full first Piola tangent (`flat81`). The rows `split-pk2-<element>` and `split-pk1-<element>`, for `hex8` and `hex20`, form the matrices in two passes over a batch of elements: one thread per point stores the gradients and one weighted 9x3 column per node, then one thread per 3x3 block sums it over the points. Their `pk2` includes the geometric part, and its second pass uses `pk1_stiffness_block_accumulate_from_column` like `pk1`.

Both follow loops of NumerixWeave (`apps/tifem/src/tifem/FE_integrators/_tl_assembly.py`, chosen in `_native_stiffness.py`), with `block_dim` 256 as there. Which row stands for what that code runs by default:

| Case there | Loop | Row and path |
|---|---|---|
| PK1, f64, TET4, HEX8, TET10; HEX20 on a CPU | element loop with the operations | `assembly-pk1-*`, `op` |
| PK2, f64, TET4, HEX8, TET10; HEX20 on a CPU | element loop without the operations | `assembly-pk2-*`, `reference`; `op` only on request |
| PK1 and PK2, f64, HEX20 on CUDA | split form with the operations | `split-*-hex20`, `op` |
| f32 | element loop without the operations | `assembly-*`, `reference`; on request the operations, on CUDA mostly in a form without a column that no row has |

Do not choose a route for HEX20 in f64 on CUDA from the `assembly` rows: that loop does not run there. The split rows of HEX8 stand for no default there: they measure the other form. The paths are `native` (the operations with `native=True`), `op` (inline), `reference` (the plain sums that code has beside the operations) and `copy` (the memory traffic of the row, with the workspace of a split row). `reference` of a split row is the split form with plain sums, which runs there only when forced; the form without the operations is the element loop. No row has the scatter of the diagonal, the geometry or the material law: gradients, tangent, weight, stress and displacements are fields and the matrix is stored per element. Here `--points` counts quadrature points and must give whole elements, `ns_per_evaluation` is the time per quadrature point, and a cell has one call site and one evaluation whatever `--sites` and `--reuse` say. A split pass holds as many elements as fit 40 MB of gradients and columns, 1,024 HEX20 or 2,048 HEX8 in f64, and one launch is all the passes. Validity: a dense float64 product over all the nodes. Compare with the inline form and with the plain loops:

    nrbench.py run --arch cuda --dtype f64 --rows split-pk1-hex20 split-pk2-hex20 assembly-pk1-hex8 --out results/loop-cuda-f64.jsonl
    nrbench.py table results/loop-cuda-f64.jsonl
    nrbench.py table results/loop-cuda-f64.jsonl --against reference

Two more paths of the `assembly` rows separate the operations from the way the loop reads a gradient row. `native` and `op` call a `ti.func` with the matrix of all gradients as an argument, as NumerixWeave does. Taichi passes a matrix by value, so the call copies all of them for every node pair, and a run-time row index keeps that copy in private memory. `op-inplace` takes the matrix as `ti.template()` and copies nothing; `reference-copied` (PK1) is the plain loop with the copy added. Judge the operations by `op-inplace` against `reference`, or `op` against `reference-copied`; `op` against `reference` measures the copy as well.

    nrbench.py run --arch cuda --dtype f64 --rows assembly-pk1-hex8 split-pk1-hex8 --fast-math 0 --out results/rows-cuda-f64.jsonl
    nrbench.py table results/rows-cuda-f64.jsonl --against reference

Every operation of `python/taichi/nw/_native_table.py` also has a row `gen:<name>` (for example `gen:inverse3_det`, `gen:pk1_to_pk2_pullback`, `gen:tensor4_compose_9x9`), made from its row there: the fields from its signatures, the inputs from its data kinds (`near_identity`: the identity plus entries up to 0.2; `normal`; `positive`: 0.5 plus the magnitude of a normal number; `fraction`: between 0.02 and 0.1; `near_tetrahedron` and `tolerance` for the element maps; a status operand is zero), the call with the first value of each compile-time keyword. A new generated operation needs no code here. These rows have the paths `native`, `native-inline`, `native-outline`, `op` and `copy` (every result entry holds the sum of all operand entries), and one evaluation per point. Their validity has no NumPy oracle: `op` must be finite with zero statuses, and a native path must return what the inline form returns on the same inputs in the same process, after the timed phases: the same statuses, and the same bits without fast math; with it, and in f32 on CUDA for a target from sm_100 on, values within the bound of the table. The results a row lists under `fast_free` (eigenvectors, singular vectors) are not compared there: both forms are held to what defines them (`fast_invariant`), by the check of `tests/python/nw_native_compare.py`. A native path therefore holds the fields twice, and the memory estimate counts that.

    nrbench.py run --arch cuda --dtype f64 --rows gen:inverse3_det gen:pk1_to_pk2_pullback --out results/gen-cuda-f64.jsonl

Paths: `native` (the engine's default call form), `native-inline`, `native-outline` (the inline policy forced), `op` (the inline Taichi form), `reference`, `copy` (loads every input and stores it: the memory traffic of the row; in the `pullback` row the stress slot holds `P + X`, so that the deformation gradient is loaded too).

A kernel holds `--sites` call sites (1 and 8 by default). Each site reads its own input field entry and stores all its outputs, so no site is dead code and no two sites share an operand. `--reuse R` evaluates each site R times per point on a rescaled input and stores the sums: with 4,096 points a launch is short, and R raises the share of the arithmetic in it. What bounds a cell is shown beside its ratio (see below).

## What one process measures

Each path of a cell runs in a process of its own, with the Taichi offline cache off, `CUDA_CACHE_DISABLE=1` and an empty `CUDA_CACHE_PATH`, in an empty working directory.

| Field | Phase |
|---|---|
| `import_s` | importing NumPy and Taichi |
| `init_s` | `ti.init`, field creation and filling (this launches the engine's own kernels, so the runtime and the device context exist), one `ti.sync()` |
| `first_launch_s` | the first launch of the timed kernel, synchronized: its compilation and one run |
| `warm_s`, `warm_median_s` | `--repeats` further launches, each synchronized |
| `compile_s` | `first_launch_s - warm_median_s` |

The outputs are read and checked after the last timed launch, 8,192 points at a time, against a float64 NumPy evaluation of the stored inputs. `copy` must hold its inputs. The statuses and failure fills of the inverse rows are checked exactly: the rejected inverse of `inverse3` is +0 in every entry, that of `inverse3-consumer` is NaN in every entry under both math settings, and the canonical quiet NaN bit for bit for one evaluation without fast math. A failed check is a raised error, not an `assert`, and writes `valid: false`. A process that ends with a non-zero status is invalid whatever it printed. `run` exits non-zero when any process was invalid.

`run` first estimates the memory of every cell: the fields on the device, and on the host the inputs, the outputs read back, a transient copy of the largest field and one validation chunk. A cell over `--device-memory-gib` (8) or `--host-memory-gib` (16) stops the run before any process starts. The `pullback` row with 8 sites in f64 holds 1,516 bytes per point: 3 GiB of fields at 262,144 points, the default larger size, and 12 GiB at 1,048,576.

## What a record holds

One run writes one new file. Its first line is the header of the run: run id, seed, the number of rounds, the cells and the paths of each row. Every result line carries the run id, the seed, the planned rounds, its round and position, the device (name and UUID of the CUDA device, or the processor), the wheel (version, commit of the binary, native identity, capabilities version, where the package was imported from), the interpreter, the exit status, and the load of the machine when the process started: the one-minute load average and, on CUDA, the utilisation and memory in use of each GPU and the number of compute processes as `nvidia-smi` reports them. Other users of the machine are not stopped; the load says what they were doing.

## The comparison

A cell is (row, sites, points, fast math, reuse) for one backend and dtype. `--rounds` is fixed before the run (7 by default; at least 3). In a round every path runs once, in an order drawn at random for that round from `--seed`. `table` pairs two paths round by round and prints, for each phase, the geometric mean of the per-round ratios with its 95% interval (Student's t on the logarithms of the ratios):

- `slower`: the whole interval is above `1 + margin`;
- `faster`: the whole interval is below `1 - margin`;
- `neutral`: the whole interval is inside the two limits;
- `undecided`: the interval crosses a limit, or a sample is not a positive finite number (a first launch shorter than a warm one gives a negative `compile_s`). Such a round is not dropped.

The margins are 3% for the warm run and 5% for compilation (`--margin-warm`, `--margin-compile`). A compile-time gain is a different claim from "not slower": `faster` in the `compile` and `first` phases is marked `gain claimed` only when the whole interval is below 0.90.

What `table` refuses:

- **Pairs across runs.** Two paths are paired only inside one run, and all their records must name one device and one wheel (the `null` row compares two wheels and needs one device). A cell that two runs measured on one device is an error until `--run ID` names the run to read: runs are not pooled.
- **Duplicates and missing rounds.** Every planned round of both paths must be there exactly once. A second record of a round, as a retry would write, makes the cell `DUPLICATE`; a missing one `INCOMPLETE`; an invalid one `INVALID`.
- **One math setting alone.** A verdict of a cell is printed only when the same cell with the other `fast_math` value is in the same run, complete and valid for the same pair. Otherwise the line reads `WITHHELD` with the reason.
- **Results without their header line**, and files in which no run holds two paths of a cell.

In each of these cases `table` exits non-zero.

The interval has its 95% coverage for the number of rounds chosen before the run, on the assumption that the logarithms of the per-round ratios are independent and close to normal. Looking at a result and then adding rounds does not keep that coverage, so an undecided cell stays undecided for its run. A later run with more rounds is a new experiment, reported next to the first one.

### What bounds a cell

A warm ratio says something about the arithmetic of an operation only where the arithmetic shows in the launch. `table` prints two figures beside every warm line, from the warm medians of the same run, and leaves the reading to the reader:

- `copy/op`: the time of the `copy` kernel, which only moves the data of the cell, over the time of the inline form. Near 1 the cell measures memory traffic and the launch.
- `xG from reuse 1 to 16`: the time of this path at the largest `--reuse` of the run over its time at the smallest. 16 would be a launch that is all arithmetic, 1 one in which the arithmetic does not show.

An earlier version turned these into a class with a threshold; on the first measured rows it called cells "not arithmetic" in which the time grew 3.5 to 5.8 times, so the threshold was dropped. Run with `--reuse 1 16` to get the second figure.

The `null` row compares two wheels. Give `run` the interpreter of the other wheel as `--base-python`; its process is the path `base`, drawn into the same rounds, and `table` prints `op/base`. Without it the row only records the times of this wheel. `--python` names the interpreter of the other workers when it is not the one that runs `nrbench.py`.

## Instruction counts of the CUDA code

`ptxcount.py` compiles the timed kernel of a row for each path, in f32 and f64 with fast math off and on, and prints one table per combination: multiplications, additions, subtractions, fused multiply-adds, divisions, reciprocals, comparisons, selections, conversions, branches, calls, loads and stores, the loads and stores of local memory, the size of that memory and the declared registers; with `ptxas` and `cuobjdump` on the path also the registers and the stack bytes of the compiled kernel, for the target the PTX names. A native path of a `gen:` row is checked against the inline form, whose PTX is not kept. The row `unrounded` counts the multiplications, additions and subtractions without a rounding modifier, which `ptxas` may still fuse. A native body kept as a call has a column of its own. `--out DIR` keeps the PTX files.

```sh
python ptxcount.py --out ptx                       # inverse3-consumer, one site, one evaluation
python ptxcount.py --sites 8 --reuse 16 --out ptx8
```

## Limits

The memory figures are estimates from the field sizes; the engine's own allocations are not in them. The two margins are choices, not derived values. `compile_s` is a difference of two measured times, not a time of the compiler alone, and it includes the first run's page faults. Fast math changes the inline form and, on CUDA, the fusion of multiply-adds in both forms, so the two settings are separate cells and are never pooled. The benchmark does not record the CUDA register count and spills; `ptxcount.py` does.
