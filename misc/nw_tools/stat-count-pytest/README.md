# stat-count-pytest

Counts the `os.stat` calls a pytest run makes, to see whether a change to the
engine's Python package adds or removes file-system work (for example at
import or kernel-cache lookup).

- `run.sh count`: runs the tests twice, on the installed `taichi` package
  (`base`) and on a copy of it with an overlay of package files copied over it
  (`new`), and prints one `STATCOUNT {'stat': N, 'lstat': M} wall S s` line
  and the pytest outcome per side.
- `run.sh top`: runs the overlay only and prints the total `os.stat` count and
  the seven most frequent six-frame caller chains.

`stat_count.py` and `stat_top.py` are the pytest wrappers the script runs;
they can be used directly as `python stat_count.py <pytest args>`.

## Run

```sh
PYTHON=/path/to/venv/bin/python \
  bash run.sh count /path/to/engine/python/taichi /path/to/engine/public
bash run.sh top /path/to/engine/python/taichi /path/to/engine/public python/test_nw_linalg.py
```

Test files are relative to the public directory's `tests/`. `TI_WANTED_ARCHS`
defaults to `arm64`; `WORK` sets the scratch directory (default: a new
temporary directory, left in place). On the overlay side (`new`) the script
sets `PYTHONPATH` to the overlay copy, replacing any inherited value; the
`base` side keeps the inherited `PYTHONPATH`.

The script exits non-zero when either pytest run fails, and prints
`run.sh: pytest on side base|new exited with status N` on stderr for each
failed side; the other side still runs.

## Needs

Bash, and an interpreter with an installed engine and pytest. The overlay must
contain Python files only (compiled extensions come from the installed
package). The public directory needs `tests/`, `misc/` and
`requirements*.txt`; they are copied into the scratch directory so the tests
run outside the source tree.

## Limits

Counts include pytest's own calls and vary with collection; compare sides
with the same test set. Only `os.stat` and `os.lstat` called through the `os`
module are counted; C-level calls and `os.scandir` are not. The script sets
`HOME=/tmp` and `TI_OFFLINE_CACHE=0`. The scratch directory is not removed.
