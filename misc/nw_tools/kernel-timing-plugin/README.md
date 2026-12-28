# kernel-timing-plugin

A pytest plugin that records where Taichi kernel time goes (program creation,
materialize, compile, first launch, launch totals, pytest phase durations),
plus two readers of its output. Tests are not changed.

| File | Purpose |
|---|---|
| `nw_kernel_timing.py` | the plugin; one TSV row per event (format in its docstring) |
| `summarize_ktimes.py` | per-file, per-test and per-kernel tables; `--compare A B` for two runs |
| `pb_table.py` | one row per run directory, joining the plugin's sums with exit code, wall time and pytest outcome |

## Run

```sh
export PYTHONPATH=/path/to/kernel-timing-plugin:$PYTHONPATH
NW_KERNEL_TIMING_OUT=ktimes/ "$PYTHON" -m pytest -p nw_kernel_timing tests/test_x.py
python3 summarize_ktimes.py ktimes/
python3 summarize_ktimes.py --compare before/ after/ --top 30
python3 pb_table.py RUNS_DIR [STEP_PREFIX] > table.tsv
```

- `NW_KERNEL_TIMING_OUT`: output file, or directory (one file per first test
  file argument). Unset or empty: the plugin does nothing.
- `NW_KERNEL_TIMING_SYNC=1`: synchronise after every launch so launch times
  include device execution (serialises the GPU queue).

`pb_table.py` reads every `RUNS_DIR/STEP_PREFIX*` directory (default prefix
`g-b-`); each holds `timed.json` (`rc`, `wall_s`), `pytest.log`, and
optionally `ktimes.tsv` and `init_cfg.jsonl` (one object per `ti.init` with
`arch` and `cfg_optimization`).

## Needs

pytest and an NW Engine or Taichi build exposing `Program.compile_kernel`,
`Program.launch_kernel`, `Kernel.materialize`, `Kernel.launch_kernel` and
`PyTaichi.create_program`; otherwise the plugin turns itself off with one
message. The readers need Python 3 only.

## Limits

Compiles and materializes shorter than 1 ms are not written individually
(compiles are summed per test). Child processes are covered only if they are
pytest processes inheriting the environment; pytest-xdist is not supported.
Without `NW_KERNEL_TIMING_SYNC=1`, launch times on asynchronous backends
measure submission, not execution. The readers accept the plugin's six-column
rows and the five-column rows of files written before the `wall` column.
