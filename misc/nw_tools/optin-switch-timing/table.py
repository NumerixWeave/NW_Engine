# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Summarize JSONL from run_all.sh (files or stdin)."""

import fileinput
import json
from collections import defaultdict
from statistics import median


def main():
    groups = defaultdict(list)
    for line in fileinput.input():
        if line.strip():
            case = json.loads(line)
            groups[
                tuple(case[key] for key in ("arch", "probe", "row", "points", "k"))
            ].append(case)

    print("arch mode row size K passed/total warm_on/off first_off_s first_on_s")
    for (arch, probe, row, size, k), cases in sorted(groups.items()):
        good = [c for c in cases if c.get("agreement") is True]
        prefix = (
            arch,
            "probe" if probe else "full",
            row,
            size,
            k or "-",
            f"{len(good)}/{len(cases)}",
        )
        if len(good) != len(cases):
            errors = {c.get("error", "disagreement") for c in cases if c not in good}
            print(*prefix, "-", "-", "-", " | ".join(sorted(errors)).replace("\n", " "))
            continue
        ratio = median(c["on"]["warm_s"] / c["off"]["warm_s"] for c in good)
        first = [median(c[side]["first_s"] for c in good) for side in ("off", "on")]
        print(*prefix, f"{ratio:.4f}", *(f"{seconds:.6f}" for seconds in first))


if __name__ == "__main__":
    main()
