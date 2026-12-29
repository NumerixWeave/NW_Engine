# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Run pytest with os.stat and os.lstat counted; print the counts and wall
time to stderr at exit as a STATCOUNT line. Arguments go to pytest."""
import os, sys, atexit, time
n = {"stat": 0, "lstat": 0}; t0 = time.time()
_s, _l = os.stat, os.lstat
def stat(*a, **k):
    n["stat"] += 1; return _s(*a, **k)
def lstat(*a, **k):
    n["lstat"] += 1; return _l(*a, **k)
os.stat, os.lstat = stat, lstat
atexit.register(lambda: sys.stderr.write("STATCOUNT %s wall %.1f s\n" % (n, time.time() - t0)))
import pytest
sys.exit(pytest.main(sys.argv[1:]))
