#!/usr/bin/env bash
set -eu
if [[ $# != 2 || ( $1 != cpu && $1 != cuda ) ]]; then
    echo "usage: $0 cpu|cuda OUTDIR" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$2"
failed=0
for dtype in f64 f32; do
    for points in 4096 65536 1000000; do
        "${PYTHON:-python}" "$here/mpbench.py" --arch "$1" --dtype "$dtype" --points "$points" \
            --placements "${PLACEMENTS:-3}" \
            --out "$2/$1.jsonl" || failed=1
    done
done
exit "$failed"
