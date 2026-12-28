#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# The LU rows (A, B, F) with the inline policy and, for B, the unscaled solve;
# results in out/lu-<arch>.jsonl, failures in out/lu-<arch>.errors.
#   usage: run_lu.sh cpu|cuda
#   env:   PYTHON (engine interpreter), NW_PUBLIC (NumerixWeave source tree)
set -eu
case "${1:-}" in cpu|cuda) arch=$1 ;; *) echo "usage: bash $0 cpu|cuda" >&2; exit 2 ;; esac
: "${NW_PUBLIC:?Set NW_PUBLIC to a NumerixWeave source tree}"
here=$(cd "$(dirname "$0")" && pwd)
cd "$NW_PUBLIC"
export PYTHONPATH=$(printf '%s:' "$PWD"/libs/*/src "$PWD"/apps/*/src)
unset TI_ARCH
out="$here/out"
mkdir -p "$out"
log=$(mktemp "$out/lu-case.XXXXXX")
trap 'rm -f "$log"' EXIT

run_case() {
    local row=$1 points=$2 path=$3 proc
    shift 3
    for proc in 0 1 2; do
        if ! "${PYTHON:-python}" "$here/lsbench.py" --arch "$arch" --dtype f64 \
                --row "$row" --points "$points" --path "$path" --process "$proc" \
                "$@" --out "$out/lu-$arch.jsonl" >"$log" 2>&1; then
            printf '%s %s %s %s process=%s %s: %s\n' "$row" "$arch" "$points" "$path" "$proc" "$*" \
                "$(awk 'NF {last=$0} /^[[:alnum:]_.]+(Error|Exception):/ {err=$0} END {print err ? err : last}' "$log")" >>"$out/lu-$arch.errors"
        fi
    done
}

for row in A B F; do
    for points in 4096 65536 1048576; do
        for path in copy reference native; do
            run_case "$row" "$points" "$path"
        done
        run_case "$row" "$points" native --inline-policy inline
        if [[ $row == B ]]; then
            run_case B "$points" native --unscaled-solve
            run_case B "$points" native --unscaled-solve --inline-policy inline
        fi
    done
done
