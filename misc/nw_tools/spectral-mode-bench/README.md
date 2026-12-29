# Fourier-bin benchmarks

Times the per-bin operations of `ti.nw.grid` against the kernels an FFT solver
writes by hand, and against a copy that reads and writes the same number of
scalars. Run with an engine Python environment containing NumPy:

```sh
./run_all.sh cpu results
./run_all.sh cuda results
python bench.py --arch cuda --dtype f64 --grid 256 --rows green sym --out selected.jsonl
```

`PYTHON` selects the sweep interpreter. The sweep appends to
`OUTDIR/ARCH.jsonl` for 64³ and 256³ cells in f64 and f32, with fast math off
and on, continues after a failed worker and exits nonzero if any failed. Each
path starts in a fresh process with the offline cache and backend fallback
off. The harness sizes the memory pool for the grid, 5 GB at 256³; the
`-full` rows add 2.4 GB of arrays in f64.

`bench.py` runs with fast math off unless `--fast-math` is given. The records
with `"fast_math": true` match the solver: it leaves Taichi's default, on
(`capabilities/runner.py:76`), and turns it off only for some f32 plasticity
kernels (`SimManager/SimData.py:74-106`) and where a variational energy
requires it.

## Rows

Source paths are relative to `apps/tifft/src/tifft/` of the NumerixWeave source
tree. The harness holds the formulas and needs no NumerixWeave installation.
"Packed" is the half spectrum `(nx, ny, nz//2 + 1)` in scalar fields
`[component, x, y, z, 2]`. "Full" is the whole spectrum in two 3×3 arrays.

| Row | Timed kernel | Reference |
|---|---|---|
| fill-fourier, fill-forward, fill-rotated | Symbol, 1/\|d\|² and \|d\|² of every bin, modes below the floor set to zero | `Operators/GOps.py:91`, `Operators/Frequencies.py:217-270` |
| lap | Multiply a scalar spectrum by \|d\|², Fourier symbol per bin, packed | `Math/cufft_fields.py:444` |
| grad, div | Gradient of a scalar and adjoint of a vector, packed | `Math/cufft_fields.py:500,548` |
| grad-full, div-full | The same on the first row of the 3×3 arrays | `SimManager/SimData.py:3444,3878` |
| green, green-full | Projection on gradients with stored symbols, rotated scheme | `Operators/GOps.py:129`, `Math/cufft_fields.py:352`, `SimManager/SimData.py:2954` |
| sym | Projection on symmetric gradients, packed | `Sim_managers/wiring/energy_mechanical_projector.py:22,81` |
| iso-green | Isotropic Green operator with stored symbols, packed; the reference also reads a stored inverse | `Sim_managers/wiring/reference_green.py:135`, `Math/cufft_fields.py:352` |
| iso-green-refresh | The same after a change of the elastic constants: the reference first inverts every bin with NumPy, 5 launches | `Sim_managers/wiring/reference_green.py:75-130` |
| diff-fused-\* | Mass term plus diffusion on compactly numbered cells; the reference is one kernel with two loops | `Sim_managers/wiring/damage_channels.py:577` |
| diff-pair-\* | The same against two launches | `domains/fiber_modal_channel.py:375`, `Operators/compact_fd_neumann.py:158` |
| map-number, map-field | Natural map with a number or a field as upper bound, reduced to maximum and sum of squares | `Sim_managers/strategies/sub_solvers/phase_field.py:153,179` |
| map-both | The same with and without the proximal term; two loops in the reference | `Sim_managers/strategies/sub_solvers/phase_field.py:202` |
| map-count-bulk | Two field bounds and a count of invalid entries, reduced into the field dtype | `domains/composite_bulk_pf_drive.py:558` |
| map-count-fibre | The same, reduced into f64 | `domains/fiber_modal_channel.py:319` |

The `diff` rows end in the percent of active cells, 100 or 10 (a shell around
a sphere), and the storage: `alone`, or `shared` with fourteen fields in one
cell. "Bins" in their records are unknowns, and their copy reads each unknown
once from four fields, without the neighbours. The copy of the `map` rows sums
all operands. The operation computes in f64 for f32 fields too. The references
keep the number types of the solver: the phase-field kernels form each entry in
the field dtype and reduce into f64, the counting kernels have an f64 scale.

Paths: `reference`, `op`, `copy`, and for the projections `op-symbol`, which
computes the symbol and the floor in each bin instead of reading eight stored
scalars. Compare it with `op`: it trades memory traffic for arithmetic.

## Reading a record

One JSON line per path. `first_launch_s` includes compilation, and for the
`fill` rows the allocation of the fields. `warm_median_ns_per_bin` is the
median of `--repeats` launches (50), each between two `ti.sync()`. The operands
are restored before every launch, outside the clock. `scalars_read_per_bin` and
`scalars_written_per_bin` count logical accesses. Up to 96 cells per axis the
`op` paths also hold `comparison`, the largest output and the largest
difference from the reference per output. For the `iso-green`, `diff` and `map`
rows `agrees` says whether all but the sums match to 1024 eps of the largest
output; if not, the worker fails after writing its record. In the `green` and
`sym` rows the reference reads symbols that `derivative_symbol` filled, so
their comparison says nothing about the symbols. The symbols of the other rows
differ by more than rounding of the result next to a zero of the sine or
cosine, where the reference loses digits;
`tests/python/test_nw_spectral_replay.py` measures both against exact values.

A 64³ grid is the smaller size of the sweep and the one least bound by memory
bandwidth. These are kernel timings; the transforms are not included.
