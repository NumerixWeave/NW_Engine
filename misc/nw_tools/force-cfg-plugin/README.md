# force-cfg-plugin

Pytest plugin that forces `cfg_optimization=True` in every `ti.init` and
switches off tifem's `_require_safe_cfg_optimization` guard in
`tifem.FE_integrators.FE_integrator_Disp_Plastic`, so a test runs with the
setting its code would otherwise refuse. At start it prints
`nw_force_cfg: guard switched off in N class(es)`; N = 0 means that module has
no class with the guard, and pytest still runs. At session end it prints one
`nw_force_cfg: at end forced_inits=N ...` line: N is the number of `ti.init`
calls the plugin forced during the session, followed by the
`cfg_optimization`, `advanced_optimization` and `opt_level` of the program
alive at the end, or by `no Taichi program alive at session end` when the
tests left none. This report never changes pytest's exit status; if the
configuration cannot be read, the line says so instead.

## Run

```sh
NW=/path/to/NumerixWeave/source/tree
for d in "$NW"/libs/*/src "$NW"/apps/*/src; do PYTHONPATH=$d${PYTHONPATH:+:$PYTHONPATH}; done
PYTHONPATH=/path/to/force-cfg-plugin:$PYTHONPATH \
  "$PYTHON" -m pytest -p nw_force_cfg path/to/test_file.py
```

## Needs

An NW Engine (or Taichi) interpreter with pytest, and `tifem` importable:
every `libs/*/src` and `apps/*/src` folder of a NumerixWeave source tree on
`PYTHONPATH`, as in the loop above (see
[NumerixWeave source folders](../README.md#numerixweave-source-folders)).
`tifem` imports other NumerixWeave packages, among them `nw_capabilities` and
`tiprpo`, so a partial list of folders fails with `ModuleNotFoundError`.

## Limits

The patch covers `ti.init` and `taichi.lang.misc.init`; code that imported
`init` under another name before the plugin loaded keeps the original. Only
the classes of that one tifem module are unguarded. The plugin is a probe:
results with the guard off say nothing about whether the setting is safe.
