#!/bin/sh
set -eu
script=$0
while [ -L "$script" ]; do
    target=$(readlink "$script")
    case "$target" in
        /*) script=$target ;;
        *) script=$(dirname "$script")/$target ;;
    esac
done
exec env ENABLE_TAICHI_HEADER_PRINT=0 "${PYTHON:-python3}" -I "$(dirname "$script")/env_check.py" "$@"
