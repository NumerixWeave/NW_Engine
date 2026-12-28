#!/usr/bin/env bash
set -eu
if [[ $# != 2 || ( $1 != cpu && $1 != cuda ) ]]; then
    echo "usage: $0 cpu|cuda OUTDIR" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$2"
"${PYTHON:-python}" "$here/fcbench.py" --arch "$1" --out "$2/$1.jsonl"
