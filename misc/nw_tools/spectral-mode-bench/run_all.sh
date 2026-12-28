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
    for grid in 64 256; do
        for fast in "" --fast-math; do
            # Unquoted: an empty setting is no argument.
            "${PYTHON:-python}" "$here/bench.py" --arch "$1" --dtype "$dtype" --grid "$grid" $fast \
                --out "$2/$1.jsonl" || failed=1
        done
    done
done
exit "$failed"
