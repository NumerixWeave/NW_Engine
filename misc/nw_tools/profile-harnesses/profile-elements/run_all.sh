#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# Element-action sweep; one JSON line per case.
#   usage: run_all.sh [cpu|cuda] [--probe]
#   env:   PYTHON (engine interpreter), NW_PUBLIC (NumerixWeave source tree)
set -eu
cd "$(dirname "$0")"
: "${NW_PUBLIC:?set NW_PUBLIC to the root of a NumerixWeave source tree}"
arch=${1:-cpu}
sizes=(4096 262144)
ks=(1 10 50)
processes=(1 2 3)
repeats=20
if [[ ${2:-} == --probe ]]; then
    sizes=(8)
    ks=(1)
    processes=(1)
    repeats=2
fi
failed=0
for site in hourglass quad4 quad8; do
    for n in "${sizes[@]}"; do
        for k in "${ks[@]}"; do
            for process in "${processes[@]}"; do
                "${PYTHON:-python3}" -B rbench.py "$arch" "$site" --elements "$n" --k "$k" --process "$process" --repeats "$repeats" || failed=1
            done
        done
    done
done
exit "$failed"
