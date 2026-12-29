# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Run pytest with os.stat calls counted per caller chain (six frames); print
the total and the seven most frequent chains to stderr at exit. Arguments go
to pytest."""
import os, sys, atexit, collections
c = collections.Counter()
_s = os.stat
def stat(*a, **k):
    f = sys._getframe(1); chain = []
    for _ in range(6):
        if f is None: break
        chain.append("%s:%s" % (os.path.basename(f.f_code.co_filename), f.f_code.co_name)); f = f.f_back
    c[" < ".join(chain)] += 1
    return _s(*a, **k)
os.stat = stat
def rep():
    sys.stderr.write("TOTAL %d\n" % sum(c.values()))
    for k, v in c.most_common(7): sys.stderr.write("TOP %7d %s\n" % (v, k))
atexit.register(rep)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
