# isolate-crashing-test

Finds the test that crashes, hangs or fails in a test file whose run dies as a
whole (for example a CUDA misaligned-address error that aborts the process).
It collects the file's test ids, runs each one in its own pytest process with
a timeout, and prints `test-id => last outcome line` for every test that did
not pass or skip. `SWEEP_DONE` marks the end of a sweep.

If collection fails, or succeeds without collecting a test, the script prints
which of the two happened and the last 20 lines of the collection output on
stderr, and exits 2 without running a test or printing `SWEEP_DONE`. Once the
sweep runs, the exit status is 0 whatever the outcomes; read the printed
lines.

## Run

```sh
PYTHON=/path/to/venv/bin/python \
  bash isolate_crashing_test.sh /path/to/engine/tests python/test_nw_lu.py cuda
```

Arguments: the engine's `tests` directory, the test file relative to it, and
the `TI_WANTED_ARCHS` value (default `cuda`). `TIMEOUT` sets the seconds per
test (default 300).

## Needs

Bash, GNU `timeout`, and an interpreter with the engine and pytest. The script
sets `HOME=/tmp` and `TI_OFFLINE_CACHE=0` for every run so that no cached
kernel hides a compile fault.

## Limits

One process per test: slow for large files. A test that only fails when run
after another test is reported as passing. The outcome line is the last line
matching `MISALIGNED|passed|failed|skipped|error`, cut to 70 characters; a
killed process without such a line shows an empty outcome. Test ids containing
spaces are split by the shell loop.
