# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Sum the engine's scoped-profiler tree, printed into a pytest log after a
"== engine scoped profiler" marker line, over all profiler threads.

Usage: prof_parse.py PYTEST_LOG [--depth N]
Prints (1) the top-level scopes summed over threads, (2) each reported scope path up
to depth N (default 3) summed over threads, (3) per scope name the seconds of
its outermost occurrences (an occurrence nested inside a scope of the same
name is not counted twice), with call counts. Lists (2) and (3) omit totals below 0.05 s.
"""
import collections, re, sys

path = sys.argv[1]
depth = int(sys.argv[sys.argv.index("--depth") + 1]) if "--depth" in sys.argv else 3
ansi = re.compile(r"\x1b\[[0-9;]*m")
# A row: right-aligned number ending at column 11 + 4 * depth, unit, optional
# percentage, scope name, optional "[calls x mean]".
line_re = re.compile(r"^(\s*[0-9.]+)\s+(ms|s|us|ns)\s+(?:[0-9.]+%\s+)?(.+?)\s*(?:\[\s*(\d+) x .*\])?\s*$")
unit = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
text = ansi.sub("", open(path, errors="replace").read())
marker = re.search(r"^== engine scoped profiler", text, re.MULTILINE)
if marker is None:
    sys.exit("no line starting '== engine scoped profiler'")
text = text[marker.start():]
threads = 0
by_path = collections.defaultdict(float)
calls = collections.defaultdict(int)
outer = collections.defaultdict(float)
outer_calls = collections.defaultdict(int)
stack = []
for raw in text.splitlines():
    if raw.startswith("[Profiler thread"):
        threads += 1
        stack = []
        continue
    if not threads:
        continue  # rows count only inside a thread block
    m = line_re.match(raw)
    if not m:
        continue
    level = (len(m.group(1)) - 11) // 4
    if level < 0:
        continue
    sec = float(m.group(1)) * unit[m.group(2)]
    name = m.group(3).strip()
    n = int(m.group(4) or 0)
    stack = stack[:level] + [name]
    key = " > ".join(stack)
    by_path[key] += sec
    calls[key] += n
    if name != "[unaccounted]" and name not in stack[:-1]:
        outer[name] += sec
        outer_calls[name] += n
if not by_path:
    sys.exit(f"no profiler rows after the marker ({threads} thread blocks)")
print(f"profiler threads: {threads}")
print("\nTop-level scopes (seconds summed over threads):")
for k, v in sorted(((k, v) for k, v in by_path.items() if " > " not in k), key=lambda x: -x[1]):
    print(f"{v:10.3f}  {calls[k]:8d}  {k}")
print(f"\nScope paths to depth {depth} (>= 0.05 s):")
for k, v in sorted(by_path.items(), key=lambda x: (x[0].split(" > ")[0], -x[1])):
    if k.count(" > ") < depth and v >= 0.05:
        print(f"{v:10.3f}  {calls[k]:8d}  {k}")
print("\nBy name, outermost occurrences (>= 0.05 s):")
for k, v in sorted(outer.items(), key=lambda x: -x[1]):
    if v >= 0.05:
        print(f"{v:10.3f}  {outer_calls[k]:8d}  {k}")
