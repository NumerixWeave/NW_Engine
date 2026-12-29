#!/usr/bin/env bash
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
#
# Every caller row, size, site count and replicate; one JSON line per case.
#   usage: run_all.sh cpu|cuda
#   env:   PYTHON (engine interpreter), NW_PUBLIC (NumerixWeave source tree)
set -eu
case "${1:-}" in cpu|cuda) arch=$1 ;; *) echo "usage: $0 cpu|cuda" >&2; exit 2 ;; esac
: "${NW_PUBLIC:?Set NW_PUBLIC to the NumerixWeave public directory}"
unset TI_ARCH
here=$(cd "$(dirname "$0")" && pwd)
for row in elastic full split store acoustic push; do
    for n in 4096 65536 1048576; do
        for sites in 1 2 4; do
            for process in 0 1 2; do
                "${PYTHON:-python}" -B "$here/tbench.py" "$row" "$arch" "$n" "$sites" "$process"
            done
        done
    done
done
