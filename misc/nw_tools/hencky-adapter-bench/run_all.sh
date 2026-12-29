#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# Sweep of rows, input fields, sizes and replicates; one JSON line per case.
#   usage: run_all.sh cpu|cuda [--probe] [row ...]
#   env:   PYTHON (engine interpreter), NW_PUBLIC (NumerixWeave source tree)
set -eu
cd "$(dirname "$0")"
arch=${1:?usage: run_all.sh cpu|cuda [--probe] [row ...]}
shift
case "$arch" in cpu|cuda) ;; *) exit 2 ;; esac
reps=(0 1 2)
sizes=(4096 262144)
options=()
if [[ ${1:-} == --probe ]]; then
    reps=(0)
    sizes=(20)
    options=(--probe)
    shift
fi
if [[ $# == 0 ]]; then set -- fn-log-dlog fn-exp brick; fi
failed=0
for row in "$@"; do
    case "$row" in fn-log-dlog|fn-exp|brick) ;; *) echo "unknown row: $row" >&2; exit 2 ;; esac
    for rep in "${reps[@]}"; do
        for n in "${sizes[@]}"; do
            for inputs in regular mixed; do
                if output=$("${PYTHON:-python3}" -B rbench.py "$arch" --row "$row" --points "$n" \
                    --process "$rep" --inputs "$inputs" ${options[@]+"${options[@]}"}); then
                    printf '%s\n' "$output"
                else
                    status=$?
                    failed=1
                    if [[ -n $output ]]; then
                        printf '%s\n' "$output"
                    else
                        printf '{"row":"%s","arch":"%s","points":%d,"process":%d,"inputs":"%s","error":"case exited %d"}\n' \
                            "$row" "$arch" "$n" "$rep" "$inputs" "$status"
                    fi
                fi
            done
        done
    done
done
exit "$failed"
