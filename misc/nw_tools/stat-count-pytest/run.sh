#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# Count os.stat calls of a pytest run, on the installed taichi package and on
# the same package with a source overlay copied over it.
#   usage: run.sh count|top OVERLAY PUBLIC_DIR [TEST_FILE ...]
#     count       run the installed package (side "base") and the overlay
#                 (side "new"); print STATCOUNT lines and pytest outcomes
#     top         run the overlay only; print the total and the top caller chains
#     OVERLAY     directory of taichi package files (e.g. an engine checkout's
#                 python/taichi) copied over a copy of the installed package
#     PUBLIC_DIR  the engine's public directory (tests/, misc/, requirements*.txt)
#     TEST_FILE   relative to PUBLIC_DIR/tests (default: a fixed NW test set)
#   env: PYTHON (interpreter with the engine and pytest; default python3),
#        TI_WANTED_ARCHS (default arm64), WORK (scratch directory; default a
#        new temporary directory)
#   exit: non-zero when a pytest run fails; stderr names the side
set -eu
usage="usage: run.sh count|top OVERLAY PUBLIC_DIR [TEST_FILE ...]"
mode=${1:?$usage}
overlay=$(cd "${2:?$usage}" && pwd)
public=$(cd "${3:?$usage}" && pwd)
shift 3
case "$mode" in count|top) ;; *) echo "$usage" >&2; exit 2 ;; esac
here=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-python3}
if [[ $# == 0 ]]; then
    if [[ $mode == count ]]; then
        set -- python/test_nw_linalg.py python/test_nw_solvers.py python/test_nw_tensor_op_abi.py python/test_matrix.py
    else
        set -- python/test_nw_linalg.py
    fi
fi
work=${WORK:-$(mktemp -d)}
export HOME=/tmp TI_OFFLINE_CACHE=0 TI_WANTED_ARCHS=${TI_WANTED_ARCHS:-arm64}
S=$("$py" -c "import taichi,os;print(os.path.dirname(taichi.__file__))" | tail -1)
mkdir -p "$work/ov" "$work/pub" && cp -r "$S" "$work/ov/taichi" && cp -r "$overlay/." "$work/ov/taichi/"
cp -r "$public/tests" "$public/misc" "$public"/requirements*.txt "$work/pub/"
cd "$work/pub/tests"
status=0
# Run one pytest wrapper through the output filter; the filter's status is not
# the run's, so the wrapper's own exit status is read from PIPESTATUS.
run_side() {
    local side=$1 script=$2 pattern=$3 width=$4 rc
    shift 4
    set +e
    "$py" "$here/$script" "$@" -q -p no:cacheprovider 2>&1 | grep -E "$pattern" | sed "s/^/$side: /" | cut -c1-"$width"
    rc=${PIPESTATUS[0]}
    set -e
    if [[ $rc != 0 ]]; then
        echo "run.sh: pytest on side $side exited with status $rc" >&2
        status=1
    fi
}
if [[ $mode == count ]]; then
    run_side base stat_count.py "STATCOUNT|passed|failed|error" 200 "$@"
    export PYTHONPATH="$work/ov"
    run_side new stat_count.py "STATCOUNT|passed|failed|error" 200 "$@"
else
    export PYTHONPATH="$work/ov"
    run_side new stat_top.py "TOTAL|TOP|passed|failed|error" 330 "$@"
fi
exit "$status"
