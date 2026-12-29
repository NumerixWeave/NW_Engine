#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# Sweep of rows, dtypes, inputs, sizes, sites and replicates; one JSON line per case.
#   usage: run_all.sh cpu|cuda [--probe] [row ...]
#   env:   PYTHON (engine interpreter), NW_PUBLIC (NumerixWeave source tree)
set -eu
case "${1:-}" in cpu|cuda) arch=$1; shift ;; *) echo "usage: $0 cpu|cuda [--probe] [rows...]" >&2; exit 2 ;; esac
: "${NW_PUBLIC:?Set NW_PUBLIC to the NumerixWeave public tree}"
unset TI_ARCH
cd "$(dirname "$0")"
probe=false
if [[ ${1:-} == --probe ]]; then probe=true; shift; fi
if [[ $# == 0 ]]; then set -- eig eigvals log log+exp polar; fi
for row in "$@"; do
    dtypes=(f64)
    inputs=(regular near mixed50 mixed01)
    variants=(R)
    case "$row" in
        eig|eigvals) dtypes+=(f32) ;;
        log|log+exp) ;;
        polar) dtypes+=(f32); inputs=(regular stiff singular); variants+=(RU) ;;
        *) echo "unknown row: $row" >&2; exit 2 ;;
    esac
    for dtype in "${dtypes[@]}"; do
        for input in "${inputs[@]}"; do
            for variant in "${variants[@]}"; do
                cmd=("${PYTHON:-python}" -B ebench.py "$arch" --row "$row" --dtype "$dtype"
                     --inputs "$input" --outputs "$variant")
                if $probe; then "${cmd[@]}" --probe; continue; fi
                for points in 65536 1048576; do
                    for sites in 1 4; do
                        for process in 0 1 2; do
                            "${cmd[@]}" --points "$points" --sites "$sites" --process "$process"
                        done
                    done
                done
            done
        done
    done
done
