#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# Sweep of switch rows, sizes, K and process pairs; one JSON line per pair.
#   usage: run_all.sh cpu|cuda [--probe] [row ...]
#   env:   PYTHON (engine interpreter), NW_PUBLIC (NumerixWeave source tree)
set -eu
cd "$(dirname "$0")"
arch=${1:?usage: run_all.sh cpu|cuda [--probe] [row ...]}
shift
case "$arch" in cpu|cuda) ;; *) exit 2 ;; esac
sizes=(4096 262144)
processes=(0 1 2)
probe=()
if [[ ${1:-} == --probe ]]; then
    sizes=(8)
    processes=(0)
    probe=(--probe)
    shift
fi
if [[ $# == 0 ]]; then set -- czm czm-newton single-plane two-plane quad4 quad8 plastic hourglass; fi
failed=0
for row in "$@"; do
    case "$row" in
        single-plane|two-plane|quad4|quad8|hourglass) steps=(1 10 50) ;;
        czm|czm-newton|plastic) steps=(1) ;;
        *) echo "unknown row $row" >&2; exit 2 ;;
    esac
    if [[ ${#probe[@]} -gt 0 ]]; then steps=(1); fi
    for n in "${sizes[@]}"; do
        for k in "${steps[@]}"; do
            for process in "${processes[@]}"; do
                "${PYTHON:-python3}" -B rbench.py "$arch" --row "$row" --points "$n" \
                    --k "$k" --process "$process" ${probe[@]+"${probe[@]}"} || failed=1
            done
        done
    done
done
exit "$failed"
