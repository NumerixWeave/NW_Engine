# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""The shared list of ti.nw status codes (host only, no kernels)."""

import importlib
import pkgutil

import pytest

import taichi as ti
from taichi.nw import _status

# Values released in 0.1.0; they must not change.
_RELEASED = {
    "solvers": {
        "STATUS_UNINITIALIZED": -1,
        "STATUS_OK": 0,
        "STATUS_ZERO_PIVOT": 1,
        "STATUS_NONFINITE": 2,
        "STATUS_NOT_SPD": 3,
    },
    "spectral": {
        "STATUS_OK": 0,
        "STATUS_NOT_CONVERGED": 1,
        "STATUS_NONFINITE": 2,
        "STATUS_OUTSIDE_DOMAIN": 3,
    },
}

_UNIQUE = {
    "STATUS_ITERATION_LIMIT": 16,
    "STATUS_LINE_SEARCH_FAILED": 17,
    "STATUS_OUTSIDE_BOUNDS": 18,
    "STATUS_SINGULAR": 19,
    "STATUS_INVERTED": 20,
    "STATUS_BAD_SPACING": 21,
    "STATUS_INVALID_SPARSE_PLAN": 22,
    "STATUS_INACCURATE": 23,
}

# Modules that export each unique code.
_EXPORTED_BY = {
    "STATUS_INVALID_SPARSE_PLAN": ("sparse",),
    "STATUS_INACCURATE": ("sparse",),
    "STATUS_ITERATION_LIMIT": ("solvers",),
    "STATUS_LINE_SEARCH_FAILED": ("solvers",),
    "STATUS_OUTSIDE_BOUNDS": ("solvers",),
    "STATUS_SINGULAR": ("elements", "solvers", "sparse"),
    "STATUS_INVERTED": ("elements",),
    "STATUS_BAD_SPACING": ("grid",),
}


# Modules of the package that are command-line scripts and hold no status
# codes. Importing one would add its name to dir(ti.nw) for the rest of the
# session, which the public-name test in test_api.py compares exactly.
_SCRIPT_MODULES = ("env_check",)


def _submodules():
    """Every op module of the ti.nw package, imported (not _status, not the scripts)."""
    names = sorted(info.name for info in pkgutil.iter_modules(ti.nw.__path__))
    return [
        importlib.import_module("taichi.nw." + name)
        for name in names
        if name != "_status" and name not in _SCRIPT_MODULES
    ]


def _status_attributes(module):
    return {
        name: getattr(module, name)
        for name in dir(module)
        if name.startswith("STATUS_") and isinstance(getattr(module, name), int)
    }


@pytest.mark.parametrize("module_name", sorted(_RELEASED))
def test_released_values_unchanged(module_name):
    module = getattr(ti.nw, module_name)
    for name, value in _RELEASED[module_name].items():
        assert getattr(module, name) == value, (module_name, name)
        assert name in module.__all__, (module_name, name)


def test_common_codes_shared():
    assert _status.STATUS_UNINITIALIZED == -1
    assert _status.STATUS_OK == 0
    assert _status.STATUS_NONFINITE == 2
    assert _status.COMMON_CODES == (-1, 0, 2)
    assert ti.nw.solvers.STATUS_UNINITIALIZED == _status.STATUS_UNINITIALIZED
    for module in (ti.nw.solvers, ti.nw.spectral, ti.nw.sparse):
        assert module.STATUS_OK == _status.STATUS_OK
        assert module.STATUS_NONFINITE == _status.STATUS_NONFINITE


def test_sparse_status_exports():
    codes = {name for name in ti.nw.sparse.__all__ if name.startswith("STATUS_")}
    assert codes == {"STATUS_OK", "STATUS_NONFINITE", "STATUS_INVALID_SPARSE_PLAN", "STATUS_SINGULAR", "STATUS_INACCURATE"}
    assert ti.nw.sparse.STATUS_INVALID_SPARSE_PLAN == 22


def test_unique_codes():
    for name, value in _UNIQUE.items():
        assert getattr(_status, name) == value, name
    assert _status.UNIQUE_CODES == tuple(sorted(_UNIQUE.values()))
    assert len(set(_status.UNIQUE_CODES)) == len(_status.UNIQUE_CODES)
    assert _status.FIRST_UNIQUE_CODE == 16
    assert all(code >= 16 for code in _status.UNIQUE_CODES)
    assert not set(_status.UNIQUE_CODES) & set(_status.COMMON_CODES)
    legacy = {code for codes in _status.LEGACY_CODES.values() for code in codes}
    assert legacy == {1, 3}
    assert not set(_status.UNIQUE_CODES) & legacy


def test_unique_codes_exported():
    for name, module_names in _EXPORTED_BY.items():
        for module_name in module_names:
            module = getattr(ti.nw, module_name)
            assert getattr(module, name) == _UNIQUE[name], (module_name, name)
            assert name in module.__all__, (module_name, name)


def test_status_name_common_and_unique():
    assert _status.status_name(-1) == "STATUS_UNINITIALIZED"
    assert _status.status_name(0) == "STATUS_OK"
    assert _status.status_name(2) == "STATUS_NONFINITE"
    for name, value in _UNIQUE.items():
        assert _status.status_name(value) == name
        # A module does not change the meaning of a common or unique code.
        assert _status.status_name(value, module="spectral") == name


def test_status_name_legacy():
    assert _status.status_name(1, module="solvers") == "STATUS_ZERO_PIVOT"
    assert _status.status_name(3, module="solvers") == "STATUS_NOT_SPD"
    assert _status.status_name(1, module="spectral") == "STATUS_NOT_CONVERGED"
    assert _status.status_name(3, module="spectral") == "STATUS_OUTSIDE_DOMAIN"
    assert _status.status_name(1, module="taichi.nw.spectral") == "STATUS_NOT_CONVERGED"
    assert _status.status_name(3, module=ti.nw.solvers) == "STATUS_NOT_SPD"
    ambiguous = _status.status_name(1)
    assert "1" in ambiguous and "STATUS_ZERO_PIVOT" in ambiguous and "STATUS_NOT_CONVERGED" in ambiguous
    ambiguous = _status.status_name(3)
    assert "3" in ambiguous and "STATUS_NOT_SPD" in ambiguous and "STATUS_OUTSIDE_DOMAIN" in ambiguous


@pytest.mark.parametrize(
    "code, module",
    [(4, None), (15, None), (24, None), (-2, None), (1, "elements"), (3, "grid"), (7, "solvers"), (1, "nonexistent")],
)
def test_status_name_unknown(code, module):
    name = _status.status_name(code, module=module)
    assert name.startswith("unknown status") and str(code) in name


@pytest.mark.parametrize("code", [1.5, "x", None, float("nan"), object()])
def test_status_name_never_raises(code):
    assert _status.status_name(code).startswith("unknown status")


def test_status_name_accepts_numpy_integers():
    np = pytest.importorskip("numpy")
    assert _status.status_name(np.int32(19)) == "STATUS_SINGULAR"
    assert _status.status_name(np.int32(1), module="spectral") == "STATUS_NOT_CONVERGED"


def test_no_status_code_defined_outside_the_shared_list():
    # A code at or above 16 must be one of _status, under the same name; no
    # module may add a STATUS_* name with a value from 4 to 15.
    problems = []
    for module in _submodules():
        for name, value in _status_attributes(module).items():
            if value >= _status.FIRST_UNIQUE_CODE:
                if getattr(_status, name, None) != value or value not in _status.UNIQUE_CODES:
                    problems.append(f"{module.__name__}.{name} = {value} is not in taichi.nw._status")
            elif 4 <= value < _status.FIRST_UNIQUE_CODE:
                problems.append(f"{module.__name__}.{name} = {value} is in the closed range 4..15")
    assert not problems, problems


def test_module_local_codes_only_released():
    # 1 and 3 keep the names they had in 0.1.0 and no module adds another
    # name for them; negative codes other than -1 are not yet defined.
    problems = []
    for module in _submodules():
        local = _status.LEGACY_CODES.get(module.__name__.rsplit(".", 1)[-1], {})
        for name, value in _status_attributes(module).items():
            if value in (1, 3) and local.get(value) != name:
                problems.append(f"{module.__name__}.{name} = {value}")
            elif value < 0 and (name, value) != ("STATUS_UNINITIALIZED", -1):
                problems.append(f"{module.__name__}.{name} = {value}")
            elif value in _status.COMMON_CODES and getattr(_status, name, None) != value:
                problems.append(f"{module.__name__}.{name} = {value} renames a common code")
    assert not problems, problems
