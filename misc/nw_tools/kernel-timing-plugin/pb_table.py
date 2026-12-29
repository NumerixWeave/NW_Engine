# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""One row per run directory: identity, outcome, wall and the timing plugin's sums.

Usage: pb_table.py RUNS_DIR [STEP_PREFIX]
Reads every directory RUNS_DIR/STEP_PREFIX* (default prefix "g-b-"). Each holds
timed.json ({"rc": ..., "wall_s": ...}), pytest.log, and optionally ktimes.tsv
(nw_kernel_timing output) and init_cfg.jsonl (one JSON object per ti.init with
"arch" and "cfg_optimization").
Columns: step, rc, outcome line, wall_s, inits (archs), cfg values seen,
compile_s, compiles, materialize_s, first_launch_s, launches_s,
compile<1ms_s, init_s, per-run launches for multi-run tests (first, rest).
"""
import collections, glob, json, os, re, sys

root = sys.argv[1]
prefix = sys.argv[2] if len(sys.argv) > 2 else "g-b-"
print("\t".join(["step", "rc", "outcome", "wall_s", "inits", "archs", "cfg", "compile_s", "compiles",
                 "materialize_s", "first_launch_s", "launches_s", "compile_lt1ms_s", "init_s",
                 "launch_run1_s", "launch_later_runs_s", "compile_run1_s", "compile_later_s"]))
for rd in sorted(glob.glob(os.path.join(root, prefix + "*"))):
    if not os.path.isdir(rd):
        continue
    step = os.path.basename(rd)
    try:
        t = json.load(open(os.path.join(rd, "timed.json")))
    except Exception:
        print(f"{step}\t(no timed.json)")
        continue
    outcome = ""
    for line in open(os.path.join(rd, "pytest.log"), errors="replace"):
        # With or without the "=====" banner (pytest -q prints none).
        if re.match(r"^(=+ )?[0-9]+ .*(passed|failed|error|skipped).* in [0-9.]+s", line):
            outcome = line.strip("= \n")
    s = collections.defaultdict(float)
    n = collections.Counter()
    archs = collections.Counter()
    by_run = collections.defaultdict(lambda: collections.defaultdict(float))
    p = os.path.join(rd, "ktimes.tsv")
    if os.path.exists(p):
        for line in open(p):
            f = line.rstrip("\n").split("\t")
            if len(f) < 5 or f[0] == "test":
                continue
            try:
                sec = float(f[3])
            except ValueError:
                continue
            s[f[1]] += sec
            n[f[1]] += 1
            by_run[f[4]][f[1]] += sec
            if f[1] == "init":
                archs[f[2]] += 1
    cfgs = collections.Counter()
    q = os.path.join(rd, "init_cfg.jsonl")
    if os.path.exists(q):
        for line in open(q):
            try:
                r = json.loads(line)
                cfgs[f'{r.get("arch")}:cfg={r.get("cfg_optimization")}'] += 1
            except Exception:
                pass
    runs = sorted((k for k in by_run if k not in ("", "0")), key=int)
    l1 = by_run[runs[0]]["launch_total"] if runs else 0.0
    lr = sum(by_run[k]["launch_total"] for k in runs[1:])
    c1 = by_run[runs[0]]["compile"] if runs else 0.0
    cr = sum(by_run[k]["compile"] for k in runs[1:])
    print("\t".join(str(x) for x in [
        step, t["rc"], outcome, t["wall_s"], n["init"], dict(archs), dict(cfgs),
        round(s["compile"], 2), n["compile"], round(s["materialize"], 2), round(s["first_launch"], 2),
        round(s["launch_total"], 2), round(s["compile_calls_under_1ms_total"], 2), round(s["init"], 2),
        round(l1, 2), round(lr, 2), round(c1, 2), round(cr, 2)]))
