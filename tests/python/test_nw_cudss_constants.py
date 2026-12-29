# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Check the runtime constants against an installed cuDSS include directory."""

import ctypes as ct
import os
import re
from pathlib import Path

import pytest

from taichi.nw import _cudss


def _constants(text, expected):
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    values = {}
    for body in re.findall(r"(?:typedef\s+)?enum\s*\w*\s*\{([^}]*)\}", text):
        if not any(key in body for key in expected):
            continue
        number = 0
        for item in body.split(","):
            name, equal, expr = item.strip().partition("=")
            if equal:
                number = 0
                for term in expr.split("|"):
                    term = term.strip()
                    if term in values:
                        number |= values[term]
                    else:
                        base, _, shift = term.partition("<<")
                        number |= int(base, 0) << int(shift or "0")
            values[name.strip()] = number
            number += 1
    return values


def test_cudss_constants():
    include = os.getenv("TI_CUDSS_INCLUDE_DIR")
    if not include:
        pytest.skip("cuDSS enums and prototypes unchecked. Set TI_CUDSS_INCLUDE_DIR for qualification.")
    types = (Path(include) / "cudss_data_types.h").read_text()
    values = _constants(types, _cudss._ENUM)
    assert {name: values[name] for name in _cudss._ENUM} == _cudss._ENUM

    abi = {"int": ct.c_int, "size_t": ct.c_size_t, "int64_t": ct.c_int64,
           "cudaStream_t": ct.c_void_p, "cudaDataType_t": ct.c_int, "libraryPropertyType": ct.c_int}
    for name in re.findall(r"typedef\s+enum\s+(\w+)", types):
        abi[name] = ct.c_int
    for name in re.findall(r"typedef\s+struct\s+\w+\s*\*\s*(\w+)", types):
        abi[name] = ct.c_void_p

    def argument(param):
        base, pointer = re.fullmatch(r"(?:const\s+)?(\w+)\s*(\*?)\s*\w+", param.strip()).groups()
        if pointer and base in ("void", "char"):
            return ct.c_void_p if base == "void" else ct.c_char_p
        return ct.POINTER(abi[base]) if pointer else abi[base]

    header = (Path(include) / "cudss.h").read_text()
    prototypes = dict(re.findall(r"cudssStatus_t\s+CUDSSAPI\s+(\w+)\s*\(([^)]*)\)", header))
    assert len(_cudss._SIGNATURES) == 16
    assert len(_cudss._DISTRIBUTED_SIGNATURES) == 2
    assert len(_cudss._THREADING_SIGNATURES) == 1
    bound = {**_cudss._SIGNATURES, **_cudss._DISTRIBUTED_SIGNATURES, **_cudss._THREADING_SIGNATURES}
    for name, signature in bound.items():
        assert tuple(argument(arg) for arg in prototypes[name].split(",")) == signature, name


def test_cuda_library_types():
    include = os.getenv("TI_CUDA_INCLUDE_DIR")
    if include:
        header = Path(include) / "library_types.h"
    else:
        header = Path(os.getenv("CUDA_HOME", "/usr/local/cuda")) / "include/library_types.h"
        if not header.is_file():
            header = Path(os.getenv("TI_CUDSS_INCLUDE_DIR", ".")) / "library_types.h"
        if not header.is_file():
            pytest.skip("CUDA type codes unchecked. Set TI_CUDA_INCLUDE_DIR to the directory containing library_types.h.")
    expected = {"CUDA_R_64F": _cudss._R64F, "CUDA_R_32I": _cudss._R32I,
                "MAJOR_VERSION": _cudss._MAJOR, "MINOR_VERSION": _cudss._MINOR, "PATCH_LEVEL": _cudss._PATCH}
    values = _constants(header.read_text(), expected)
    assert {name: values[name] for name in expected} == expected
