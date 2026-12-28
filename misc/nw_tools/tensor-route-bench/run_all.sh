#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# Rows, sizes and three replicates; one JSON line per case.
#   usage: run_all.sh cpu|cuda [--probe] [row ...]
#   env:   PYTHON (engine interpreter), NW_PUBLIC (NumerixWeave source tree)
set -eu
cd "$(dirname "$0")"
arch=${1:?usage: bash run_all.sh cpu|cuda [--probe] [row ...]}
shift
case "$arch" in cpu|cuda) ;; *) echo "unknown architecture: $arch" >&2; exit 2 ;; esac
python=${PYTHON:-python3}
probe=false
if [[ ${1:-} == --probe ]]; then probe=true; shift; fi
if [[ $# == 0 ]]; then set -- svk spectral fiber-store fiber-acoustic svk-deck; fi
for row in "$@"; do
    case "$row" in svk|spectral|fiber-store|fiber-acoustic|svk-deck) ;;
        *) echo "unknown row: $row" >&2; exit 2 ;;
    esac
done

failed=0
run_case() {
    local row=$1 output status
    shift
    if output=$("$python" -B rbench.py "$arch" --row "$row" --process "$rep" "$@"); then
        printf '%s\n' "$output"
    else
        status=$?
        failed=1
        if [[ -n $output ]]; then
            printf '%s\n' "$output"
        else
            printf '{"row":"%s","arch":"%s","process":%d,"error":"rbench exited with status %d before producing JSON"}\n' "$row" "$arch" "$rep" "$status"
        fi
    fi
}

for rep in 0 1 2; do
    for row in "$@"; do
        if "$probe"; then
            run_case "$row" --probe
        elif [[ $row == svk || $row == spectral ]]; then
            for n in 65536 262144; do run_case "$row" --points "$n"; done
        else
            run_case "$row"
        fi
    done
    if "$probe"; then break; fi
done
exit "$failed"
