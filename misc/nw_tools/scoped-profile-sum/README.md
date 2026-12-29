# scoped-profile-sum

Sums the engine's scoped-profiler tree found in a pytest log over all
profiler threads. Prints the top-level scopes, every scope path to a given
depth, and per scope name the seconds of its outermost occurrences (a scope
nested in one of the same name is not counted twice), with call counts.

## Run

```sh
python3 prof_parse.py pytest.log [--depth N]   # N defaults to 3
```

The log must contain a line starting `== engine scoped profiler`, followed by
the profiler's text output (`ti.profiler.print_scoped_profiler_info()`, one
`[Profiler thread ...]` block per thread). Print that marker and call the
function at session end, for example from a `conftest.py` fixture or plugin.

## Needs

Python 3, standard library only.

## Limits

The parser relies on the profiler's fixed text layout: the indentation of the
time column gives the depth (column 11 + 4 per level). Only rows inside a
`[Profiler thread ...]` block count. When the log has no marker line, or no
row after it, the script prints why and exits 1; another layout therefore
fails rather than printing empty tables. Only rows of at least 0.05 s are
printed in the path and by-name tables. Everything before the first marker
line is ignored.
