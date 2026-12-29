# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Tables from the JSON lines of cbench.py: python table.py file.jsonl [...]

Prints, per method and variant, the median over replicates of the first
launch on an empty cache, on a populated cache and the warm median by site
count, then the scopes of the scoped profiler for the cold stage.
"""
import json
import statistics
import sys
from collections import defaultdict

SCOPES = ("compile_kernel", "compile_to_offloads", "cfg_optimization", "store_to_load_forwarding",
          "dead_store_elimination", "whole_kernel_cse", "extract_constant", "compile_taichi_functions",
          "compile_kernel_to_module", "llvm_module_pass", "codegen_compile_task")


def main(paths):
    rows = defaultdict(list)
    errors = []
    for path in paths:
        for line in open(path):
            if line.strip():
                d = json.loads(line)
                rows[(d["method"], d["variant"], d["sites"])].append(d)
                errors += [(d["method"], d["variant"], d["sites"], e) for e in d["errors"]]
    sites = sorted({k[2] for k in rows})

    def med(key, stage, get):
        vals = [get(d[stage]) for d in rows.get(key, []) if stage in d]
        vals = [v for v in vals if v is not None]
        return statistics.median(vals) if vals else None

    def table(title, stage, get, fmt="{:9.3f}"):
        print(f"\n{title}\n{'method':8}{'variant':11}" + "".join(f"{'N=' + str(n):>10}" for n in sites))
        for method, variant in sorted({k[:2] for k in rows}):
            cells = [med((method, variant, n), stage, get) for n in sites]
            if any(c is not None for c in cells):
                print(f"{method:8}{variant:11}" + "".join(
                    " " + (fmt.format(c) if c is not None else f"{'-':>9}") for c in cells))

    stages = ["cold", "cached"] + (["nocache"] if any("nocache" in d for v in rows.values() for d in v) else [])
    for stage in stages:
        table(f"first launch, {stage}, seconds (median of replicates)", stage, lambda s: s["first_launch_s"])
    table("warm median, seconds", "cold", lambda s: s["warm_median_s"], "{:9.5f}")
    for scope in SCOPES:
        def get(s, scope=scope):
            p = s.get("profile") or {}
            return {**p.get("top_scopes_s", {}), **p.get("wrappers_s", {})}.get(scope)
        table(f"scoped profiler, cold stage, all threads: {scope}, seconds", "cold", get)
    worst = max((v for vs in rows.values() for d in vs for v in d["max_rel_diff"].values()), default=None)
    print(f"\nlargest relative difference recorded: {worst}")
    for e in errors:
        print("error:", *e)


if __name__ == "__main__":
    main(sys.argv[1:])
