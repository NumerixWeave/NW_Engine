# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Outcome differences between two pytest junit XML files.

Usage: junit_diff.py BEFORE.xml AFTER.xml
Prints the counts per outcome on each side and every test whose outcome
differs or that is present on one side only.
"""
import collections, sys, xml.etree.ElementTree as ET

def outcomes(path):
    res = {}
    for tc in ET.parse(path).getroot().iter("testcase"):
        key = f'{tc.get("classname")}::{tc.get("name")}'
        kind = "passed"
        for child in tc:
            if child.tag in ("failure", "error", "skipped"):
                kind = {"failure": "failed", "error": "error", "skipped": "skipped"}[child.tag]
                break
        # A test can appear twice (an error in teardown after a pass).
        if key in res and res[key] != "passed":
            continue
        res[key] = kind
    return res

a, b = outcomes(sys.argv[1]), outcomes(sys.argv[2])
for name, r in (("before", a), ("after", b)):
    print(name, len(r), dict(collections.Counter(r.values())))
diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
print("differences", len(diff))
for k in diff:
    print(f"  {a.get(k, '-')} -> {b.get(k, '-')}  {k}")
