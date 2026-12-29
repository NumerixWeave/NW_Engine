#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# Every row, path and size, three processes each; results in out/<arch>.jsonl,
# failures in out/<arch>.errors.
#   usage: run_all.sh cpu|cuda
#   env:   PYTHON (engine interpreter), NW_PUBLIC (NumerixWeave source tree)
set -eu
case "${1:-}" in cpu|cuda) arch=$1 ;; *) echo "usage: $0 cpu|cuda" >&2; exit 2 ;; esac
: "${NW_PUBLIC:?Set NW_PUBLIC to a NumerixWeave source tree}"
here=$(cd "$(dirname "$0")" && pwd)
cd "$NW_PUBLIC"
export PYTHONPATH=$(printf '%s:' "$PWD"/libs/*/src "$PWD"/apps/*/src)
unset TI_ARCH
out="$here/out"
mkdir -p "$out"
log=$(mktemp "$out/case.XXXXXX")
trap 'rm -f "$log"' EXIT
run_case() {
    local row=$1 path=$2 points=$3 dtype=f64 proc
    shift 3
    if [[ $row == E ]]; then dtype=f32; fi
    for proc in 0 1 2; do
        if ! "${PYTHON:-python}" "$here/lsbench.py" --row "$row" --arch "$arch" \
                --dtype "$dtype" --path "$path" --points "$points" --process "$proc" \
                "$@" --out "$out/$arch.jsonl" >"$log" 2>&1; then
            printf '%s %s %s %s %s %s %s: %s\n' "$row" "$arch" "$dtype" "$path" "$points" "$proc" "$*" \
                "$(awk 'NF {last=$0} /^[[:alnum:]_.]+(Error|Exception):/ {err=$0} END {print err ? err : last}' "$log")" >>"$out/$arch.errors"
        fi
    done
}

for row in A B C C_apply D E F; do
    for path in copy reference native; do
        for points in 4096 65536 1048576; do
            run_case "$row" "$path" "$points"
            if [[ $row == [ABF] ]]; then
                run_case "$row" "$path" "$points" --permute
            fi
        done
    done
done
if [[ $arch == cuda ]]; then
    for row in B F; do
        for points in 65536 1048576; do
            run_case "$row" native "$points" --inline-policy inline
        done
    done
fi
