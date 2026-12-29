#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# Run every test of one test file in its own pytest process and print the
# tests that did not pass or skip, with the last outcome line of their output.
#   usage: isolate_crashing_test.sh TESTS_DIR TEST_FILE [ARCHS]
#     TESTS_DIR  the engine's tests directory (holding python/...)
#     TEST_FILE  path relative to TESTS_DIR, e.g. python/test_nw_lu.py
#     ARCHS      TI_WANTED_ARCHS value (default cuda)
#   env: PYTHON (interpreter with the engine and pytest; default python3),
#        TIMEOUT (seconds per test; default 300)
#   exit: 2, without SWEEP_DONE, when collection fails or collects no test
set -u
tests_dir=${1:?usage: isolate_crashing_test.sh TESTS_DIR TEST_FILE [ARCHS]}
test_file=${2:?usage: isolate_crashing_test.sh TESTS_DIR TEST_FILE [ARCHS]}
archs=${3:-cuda}
py=${PYTHON:-python3}
cd "$tests_dir" || exit 2
export HOME=/tmp TI_OFFLINE_CACHE=0
collect_log=$(mktemp) || exit 2
trap 'rm -f "$collect_log"' EXIT
TI_WANTED_ARCHS=$archs "$py" -m pytest --collect-only -q -p no:cacheprovider "$test_file" >"$collect_log" 2>&1
collect_rc=$?
ids=$(grep "::" "$collect_log")
if [[ $collect_rc != 0 || -z $ids ]]; then
  if [[ $collect_rc == 0 || $collect_rc == 5 ]]; then
    echo "isolate_crashing_test: no tests collected from $test_file in $PWD" >&2
  else
    echo "isolate_crashing_test: collection of $test_file failed (pytest exit $collect_rc)" >&2
  fi
  tail -n 20 "$collect_log" >&2
  exit 2
fi
for t in $ids; do
  r=$(TI_WANTED_ARCHS=$archs timeout "${TIMEOUT:-300}" "$py" -m pytest -q -p no:cacheprovider "$t" 2>&1 | sed "s/\x1b\[[0-9;]*m//g" | grep -a -E "MISALIGNED|passed|failed|skipped|error" | tail -1 | cut -c1-70)
  case "$r" in *passed*|*skipped*) ;; *) echo "$t => $r";; esac
done
echo SWEEP_DONE
