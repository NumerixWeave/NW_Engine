#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# Rows, sizes, inputs, dtypes, models and replicates; one JSON line per case.
#   usage: run_all.sh cpu|cuda [--probe] [row ...]
#   env:   PYTHON (engine interpreter), NW_PUBLIC_DAMAGE, NW_PUBLIC_TISOLVERS,
#          NW_PUBLIC_YLD, NW_PUBLIC_SYMEIG (NumerixWeave source trees)
set -eu
cd "$(dirname "$0")"
arch=${1:?usage: run_all.sh cpu|cuda [--probe] [row ...]}
shift
case "$arch" in cpu|cuda) ;; *) exit 2 ;; esac
probe=()
reps=(0 1 2)
if [[ ${1:-} == --probe ]]; then probe=(--probe); reps=(0); shift; fi
if [[ $# == 0 ]]; then
    set -- damage-split damage-principal tisolvers-invsqrt tisolvers-vcycle yld-value yld-gradient yld-hessian symeig-principal symeig-values
fi
failed=0
for row in "$@"; do
    sizes=(4096 262144)
    inputs=(regular)
    dtypes=(f64)
    models=(2004)
    case "$row" in
        damage-split) inputs+=(mixed) ;;
        damage-principal) ;;
        tisolvers-invsqrt) inputs+=(near-double) ;;
        tisolvers-vcycle) sizes=(64) ;;
        yld-value|yld-gradient|yld-hessian)
            sizes=(4096 65536)
            if [[ $row == yld-hessian ]]; then models+=(2011); fi ;;
        symeig-principal|symeig-values) inputs+=(near-isotropic); dtypes+=(f32) ;;
        *) echo "unknown row $row" >&2; exit 2 ;;
    esac
    if [[ ${#probe[@]} != 0 && $row != tisolvers-vcycle ]]; then sizes=(20); fi
    for rep in "${reps[@]}"; do for n in "${sizes[@]}"; do for input in "${inputs[@]}"; do
        for dtype in "${dtypes[@]}"; do for model in "${models[@]}"; do
            if output=$("${PYTHON:-python3}" -B rbench.py "$arch" --row "$row" --process "$rep" --points "$n" --inputs "$input" --dtype "$dtype" --model "$model" ${probe[@]+"${probe[@]}"}); then
                :
            else
                failed=1
            fi
            if [[ -n $output ]]; then printf '%s\n' "$output"; else
                printf '{"row":"%s","arch":"%s","points":%d,"inputs":"%s","dtype":"%s","model":"%s","process":%d,"error":"driver failed"}\n' "$row" "$arch" "$n" "$input" "$dtype" "$model" "$rep"
            fi
        done; done
    done; done; done
done
exit "$failed"
