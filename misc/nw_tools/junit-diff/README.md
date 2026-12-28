# junit-diff

Compares two pytest junit XML files (for example, the same test files run on
two engine builds). Prints the number of tests per outcome on each side, then
every test whose outcome differs or that appears on one side only, as
`before -> after  classname::name` (`-` for absent).

## Run

```sh
python3 junit_diff.py before.xml after.xml
```

Produce the inputs with `pytest --junitxml=FILE`. The exit status is 0
whether or not outcomes differ, and also for files without test cases: read
the `before N`, `after N` and `differences N` lines.

## Needs

Python 3, standard library only.

## Limits

Tests are matched by `classname::name`; a renamed or moved test shows as one
removal and one addition. When a test case appears twice (an error in
teardown after a pass), the non-passing outcome is kept. Outcomes are
passed, failed, error and skipped; xfail and xpass are reported as junit
writes them.
