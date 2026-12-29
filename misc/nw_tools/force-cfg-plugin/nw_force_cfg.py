# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Pytest plugin: force cfg_optimization on in every ti.init and switch off
tifem's refusal of that setting, to see what the test does with it.
"""
import importlib
import taichi as ti

_orig_init = ti.init
_forced_inits = 0


def _init(*args, **kwargs):
    global _forced_inits
    kwargs["cfg_optimization"] = True
    _forced_inits += 1
    return _orig_init(*args, **kwargs)


ti.init = _init
try:
    import taichi.lang.misc as _misc
    _misc.init = _init
except Exception:
    pass


def pytest_configure(config):
    mod = importlib.import_module("tifem.FE_integrators.FE_integrator_Disp_Plastic")
    n = 0
    for obj in vars(mod).values():
        if isinstance(obj, type) and "_require_safe_cfg_optimization" in vars(obj):
            setattr(obj, "_require_safe_cfg_optimization", staticmethod(lambda *a, **k: None))
            n += 1
    print(f"nw_force_cfg: guard switched off in {n} class(es)")


def pytest_sessionfinish(session, exitstatus):
    # The report never changes the session's exit status: no exception leaves
    # this hook. current_cfg() raises when no program is alive (tests may
    # reset Taichi), so the program is checked first.
    head = f"nw_force_cfg: at end forced_inits={_forced_inits}"
    try:
        if getattr(ti.lang.impl.get_runtime(), "prog", None) is None:
            print(f"{head} no Taichi program alive at session end")
            return
        cfg = ti.lang.impl.current_cfg()
        print(f"{head} cfg_optimization={cfg.cfg_optimization} "
              f"advanced={cfg.advanced_optimization} opt_level={cfg.opt_level}")
    except Exception as exc:
        print(f"{head} configuration unreadable ({type(exc).__name__}: {exc})")
