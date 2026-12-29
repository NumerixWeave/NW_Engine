#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# Sweep of site counts and kernel layouts; one JSON line per case on stdout.
#   usage: run_all.sh cpu|cuda [--probe]
#   env:   PYTHON (interpreter with the engine), SITES ("1 2 4 8"), REPS (3),
#          POINTS (4096), NOCACHE=1 (add a stage with the offline cache off),
#          PROFILE_DIR (profiles-<arch>; raw scoped-profiler trees)
set -eu
cd "$(dirname "$0")"
arch=${1:?usage: run_all.sh cpu|cuda [--probe]}
shift
case "$arch" in cpu|cuda) ;; *) exit 2 ;; esac
extra=()
sites=${SITES:-1 2 4 8}
reps=${REPS:-3}
if [[ ${1:-} == --probe ]]; then extra+=(--probe); sites=${SITES:-1 2}; reps=1; shift; fi
if [[ ${NOCACHE:-0} == 1 ]]; then extra+=(--nocache); fi
profiles=${PROFILE_DIR:-profiles-$arch}
failed=0
for ((rep = 0; rep < reps; rep++)); do
    for n in $sites; do
        variants=single,staged,loop,func-real
        if ((n >= 4)); then variants=single,staged,staged2,loop,func-real; fi
        "${PYTHON:-python3}" -B cbench.py "$arch" --sites "$n" --points "${POINTS:-4096}" \
            --process "$rep" --variants "$variants" --profile-dir "$profiles" \
            ${extra[@]+"${extra[@]}"} || failed=1
    done
done
exit "$failed"
