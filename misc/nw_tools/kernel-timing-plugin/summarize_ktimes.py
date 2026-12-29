#!/usr/bin/env python3
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Summarise the files written by the nw_kernel_timing pytest plugin.

    summarize_ktimes.py PATH [PATH ...] [--top N] [--tsv DIR] [--json FILE]
    summarize_ktimes.py --compare A B  [--top N] [--tsv DIR] [--json FILE]

A PATH is a recorder file or a directory, of which every ``*.tsv`` is read.

The first form prints, for all inputs together: the seconds per phase of each
file and of each test, the kernels by total compile time (number of compiles,
total and longest compile), and the share of the compile time taken by the
first N kernels. ``--compare`` takes two such inputs, for example the runs of
two engines over the same tests, and prints both sides and the ratio B/A per
kernel and per test, matched by kernel name and by test id, followed by the
names found on one side only.

``--top`` (default 20, 0 for all) limits the printed tables only. ``--tsv``
and ``--json`` always write every row.

A file may lack the header row, the ``run`` column and the ``wall`` column. Lines that are not a
recorder row, such as a last line cut short when the process was killed, are
skipped and counted per file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TEST_PHASES = ("test_setup", "test_call", "test_teardown")
# Column order of the per-file and per-test tables.
PHASES = (
    "test_setup",
    "test_call",
    "test_teardown",
    "init",
    "materialize",
    "compile",
    "compile_failed",
    "first_launch",
    "launch_total",
    "compile_calls_under_1ms_total",
)
SHORT = {
    "test_setup": "setup",
    "test_call": "call",
    "test_teardown": "teardown",
    "compile_failed": "comp_failed",
    "first_launch": "first_launch",
    "launch_total": "launches",
    "compile_calls_under_1ms_total": "compile<1ms",
}
OUTCOME_RANK = {"passed": 0, "skipped": 1, "failed": 2}


def expand(paths):
    """The recorder files named by the arguments, directories expanded."""
    files = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            found = sorted(path.glob("*.tsv"))
            if not found:
                raise SystemExit(f"error: no *.tsv file in {path}")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            raise SystemExit(f"error: no such file or directory: {path}")
    return files


def read_rows(path):
    """Yield (test, phase, name, seconds, run) of one file; count the rest.

    Returns through the generator's value the number of skipped lines.
    """
    skipped = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.endswith("\n"):
                # A line without its end was cut short; its number may be too.
                skipped += 1
                continue
            parts = line.rstrip("\n").split("\t")
            if parts[:2] == ["test", "phase"]:
                continue
            if len(parts) not in (4, 5, 6):
                skipped += 1
                continue
            try:
                seconds = float(parts[3])
            except ValueError:
                skipped += 1
                continue
            yield parts[0], parts[1], parts[2], seconds, parts[4] if len(parts) >= 5 else ""
    return skipped


def _new_phases():
    return {phase: 0.0 for phase in PHASES}


def summarize(files):
    """Aggregate recorder files into per-file, per-test and per-kernel rows."""
    file_rows = []
    tests = {}
    kernels = {}
    for path in files:
        entry = {"file": str(path), "rows": 0, "skipped_lines": 0, "tests": 0, "inits": 0, "seconds": _new_phases()}
        seen_tests = set()
        reader = read_rows(path)
        while True:
            try:
                test, phase, name, seconds, _run = next(reader)
            except StopIteration as stop:
                entry["skipped_lines"] = stop.value or 0
                break
            entry["rows"] += 1
            entry["seconds"][phase] = entry["seconds"].get(phase, 0.0) + seconds
            key = (str(path), test)
            record = tests.get(key)
            if record is None:
                record = tests[key] = {
                    "file": str(path),
                    "test": test,
                    "outcome": "",
                    "inits": 0,
                    "archs": [],
                    "compiles": 0,
                    "seconds": _new_phases(),
                }
            record["seconds"][phase] = record["seconds"].get(phase, 0.0) + seconds
            if phase in TEST_PHASES:
                seen_tests.add(test)
                if OUTCOME_RANK.get(name, 3) >= OUTCOME_RANK.get(record["outcome"], -1):
                    record["outcome"] = name
            elif phase == "init":
                entry["inits"] += 1
                record["inits"] += 1
                if name not in record["archs"]:
                    record["archs"].append(name)
            elif phase in ("compile", "compile_failed", "materialize", "first_launch"):
                kernel = kernels.get(name)
                if kernel is None:
                    kernel = kernels[name] = {
                        "kernel": name,
                        "compiles": 0,
                        "compile_seconds": 0.0,
                        "compile_max_seconds": 0.0,
                        "failed_compiles": 0,
                        "materialize_seconds": 0.0,
                        "first_launch_seconds": 0.0,
                    }
                if phase == "compile":
                    record["compiles"] += 1
                    kernel["compiles"] += 1
                    kernel["compile_seconds"] += seconds
                    kernel["compile_max_seconds"] = max(kernel["compile_max_seconds"], seconds)
                elif phase == "compile_failed":
                    kernel["failed_compiles"] += 1
                elif phase == "materialize":
                    kernel["materialize_seconds"] += seconds
                else:
                    kernel["first_launch_seconds"] += seconds
        entry["tests"] = len(seen_tests)
        file_rows.append(entry)
    kernel_rows = sorted(kernels.values(), key=lambda k: (-k["compile_seconds"], k["kernel"]))
    return {
        "files": file_rows,
        "tests": list(tests.values()),
        "kernels": kernel_rows,
        "compile_seconds": sum(k["compile_seconds"] for k in kernel_rows),
    }


def top_share(summary, top):
    """Compile seconds and share of the first ``top`` kernels (all for 0)."""
    kernels = summary["kernels"] if top <= 0 else summary["kernels"][:top]
    seconds = sum(k["compile_seconds"] for k in kernels)
    total = summary["compile_seconds"]
    return {"kernels": len(kernels), "seconds": seconds, "share": seconds / total if total else 0.0}


def _ratio(a, b):
    return b / a if a else None


def compare(summary_a, summary_b):
    """Match two summaries by kernel name and by test id."""
    kernels_a = {k["kernel"]: k for k in summary_a["kernels"]}
    kernels_b = {k["kernel"]: k for k in summary_b["kernels"]}
    kernel_rows = []
    for name in kernels_a.keys() & kernels_b.keys():
        a, b = kernels_a[name], kernels_b[name]
        kernel_rows.append(
            {
                "kernel": name,
                "a_compiles": a["compiles"],
                "b_compiles": b["compiles"],
                "a_compile_seconds": a["compile_seconds"],
                "b_compile_seconds": b["compile_seconds"],
                "ratio": _ratio(a["compile_seconds"], b["compile_seconds"]),
            }
        )
    kernel_rows.sort(key=lambda r: (-max(r["a_compile_seconds"], r["b_compile_seconds"]), r["kernel"]))

    def by_test(summary):
        merged = {}
        for record in summary["tests"]:
            if record["outcome"] == "":
                continue  # not a test: rows recorded outside one
            slot = merged.setdefault(record["test"], {"compile": 0.0, "call": 0.0, "compiles": 0})
            slot["compile"] += record["seconds"]["compile"]
            slot["call"] += record["seconds"]["test_call"]
            slot["compiles"] += record["compiles"]
        return merged

    tests_a, tests_b = by_test(summary_a), by_test(summary_b)
    test_rows = []
    for name in tests_a.keys() & tests_b.keys():
        a, b = tests_a[name], tests_b[name]
        test_rows.append(
            {
                "test": name,
                "a_compiles": a["compiles"],
                "b_compiles": b["compiles"],
                "a_compile_seconds": a["compile"],
                "b_compile_seconds": b["compile"],
                "compile_ratio": _ratio(a["compile"], b["compile"]),
                "a_call_seconds": a["call"],
                "b_call_seconds": b["call"],
                "call_ratio": _ratio(a["call"], b["call"]),
            }
        )
    test_rows.sort(key=lambda r: (-max(r["a_compile_seconds"], r["b_compile_seconds"]), r["test"]))

    def one_side(mine, other, seconds):
        return sorted(
            ({"name": name, "compile_seconds": seconds(value)} for name, value in mine.items() if name not in other),
            key=lambda r: (-r["compile_seconds"], r["name"]),
        )

    def kernel_seconds(kernel):
        return kernel["compile_seconds"]

    def test_seconds(test):
        return test["compile"]

    matched_a = sum(r["a_compile_seconds"] for r in kernel_rows)
    matched_b = sum(r["b_compile_seconds"] for r in kernel_rows)
    return {
        "kernels": kernel_rows,
        "tests": test_rows,
        "kernels_only_a": one_side(kernels_a, kernels_b, kernel_seconds),
        "kernels_only_b": one_side(kernels_b, kernels_a, kernel_seconds),
        "tests_only_a": one_side(tests_a, tests_b, test_seconds),
        "tests_only_b": one_side(tests_b, tests_a, test_seconds),
        "totals": {
            "a_compile_seconds": summary_a["compile_seconds"],
            "b_compile_seconds": summary_b["compile_seconds"],
            "ratio": _ratio(summary_a["compile_seconds"], summary_b["compile_seconds"]),
            "matched_a_compile_seconds": matched_a,
            "matched_b_compile_seconds": matched_b,
            "matched_ratio": _ratio(matched_a, matched_b),
        },
    }


# --- output -----------------------------------------------------------------


def _num(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _table(headers, rows, out):
    """Print rows as aligned columns; the last column is left-aligned text."""
    cells = [[_num(v) for v in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)]
    last = len(headers) - 1
    for line in [list(headers)] + cells:
        out.write("  ".join(c if i == last else c.rjust(widths[i]) for i, c in enumerate(line)).rstrip() + "\n")


def _limit(rows, top):
    return rows if top <= 0 else rows[:top]


def _more(rows, top, what, out):
    if 0 < top < len(rows):
        out.write(f"... {len(rows) - top} more {what} (--top 0 prints all)\n")


def _phase_cells(seconds):
    return [seconds[phase] for phase in PHASES]


def _file_table(summary):
    headers = ["rows", "skipped", "tests", "inits"] + [SHORT.get(p, p) for p in PHASES] + ["file"]
    rows = [
        [f["rows"], f["skipped_lines"], f["tests"], f["inits"], *_phase_cells(f["seconds"]), f["file"]]
        for f in summary["files"]
    ]
    return headers, rows


def _test_table(summary):
    headers = ["outcome", "inits", "arch"] + [SHORT.get(p, p) for p in PHASES] + ["file", "test"]
    ordered = sorted(summary["tests"], key=lambda t: (-t["seconds"]["compile"], t["file"], t["test"]))
    rows = [
        [t["outcome"] or "-", t["inits"], ",".join(t["archs"]) or "-", *_phase_cells(t["seconds"]), t["file"], t["test"]]
        for t in ordered
    ]
    return headers, rows


def _kernel_table(summary):
    headers = ["compiles", "compile_s", "max_s", "failed", "materialize_s", "first_launch_s", "kernel"]
    rows = [
        [
            k["compiles"],
            k["compile_seconds"],
            k["compile_max_seconds"],
            k["failed_compiles"],
            k["materialize_seconds"],
            k["first_launch_seconds"],
            k["kernel"],
        ]
        for k in summary["kernels"]
    ]
    return headers, rows


def print_summary(summary, top, out):
    out.write("Seconds per phase, by file\n")
    _table(*_file_table(summary), out)
    headers, rows = _test_table(summary)
    out.write("\nSeconds per phase, by test (longest compile time first)\n")
    # The file column repeats the first table; the test id carries the path.
    keep = [i for i, h in enumerate(headers) if h != "file"]
    _table([headers[i] for i in keep], [[r[i] for i in keep] for r in _limit(rows, top)], out)
    _more(rows, top, "tests", out)
    headers, rows = _kernel_table(summary)
    out.write("\nKernels by compile time\n")
    _table(headers, _limit(rows, top), out)
    _more(rows, top, "kernels", out)
    share = top_share(summary, top)
    compiled = sum(1 for k in summary["kernels"] if k["compiles"])
    out.write(
        f"\nCompile time: {summary['compile_seconds']:.3f} s in {compiled} kernels; "
        f"the top {share['kernels']} take {share['seconds']:.3f} s ({100 * share['share']:.1f}%).\n"
    )


COMPARE_KERNEL_HEADERS = ["a_compiles", "b_compiles", "a_compile_s", "b_compile_s", "b/a", "kernel"]
COMPARE_TEST_HEADERS = [
    "a_compiles",
    "b_compiles",
    "a_compile_s",
    "b_compile_s",
    "b/a",
    "a_call_s",
    "b_call_s",
    "b/a_call",
    "test",
]


def _compare_kernel_rows(result):
    return [
        [r["a_compiles"], r["b_compiles"], r["a_compile_seconds"], r["b_compile_seconds"], r["ratio"], r["kernel"]]
        for r in result["kernels"]
    ]


def _compare_test_rows(result):
    return [
        [
            r["a_compiles"],
            r["b_compiles"],
            r["a_compile_seconds"],
            r["b_compile_seconds"],
            r["compile_ratio"],
            r["a_call_seconds"],
            r["b_call_seconds"],
            r["call_ratio"],
            r["test"],
        ]
        for r in result["tests"]
    ]


def _one_side_rows(result):
    rows = []
    for key, kind, side in (
        ("kernels_only_a", "kernel", "a"),
        ("kernels_only_b", "kernel", "b"),
        ("tests_only_a", "test", "a"),
        ("tests_only_b", "test", "b"),
    ):
        rows.extend([kind, side, r["compile_seconds"], r["name"]] for r in result[key])
    return rows


def print_compare(result, label_a, label_b, top, out):
    totals = result["totals"]
    out.write(f"A = {label_a}\nB = {label_b}\n\n")
    out.write(
        f"Compile time: A {totals['a_compile_seconds']:.3f} s, B {totals['b_compile_seconds']:.3f} s, "
        f"B/A {_num(totals['ratio'])}; in kernels on both sides: A {totals['matched_a_compile_seconds']:.3f} s, "
        f"B {totals['matched_b_compile_seconds']:.3f} s, B/A {_num(totals['matched_ratio'])}.\n"
    )
    rows = _compare_kernel_rows(result)
    out.write("\nKernels on both sides\n")
    _table(COMPARE_KERNEL_HEADERS, _limit(rows, top), out)
    _more(rows, top, "kernels", out)
    rows = _compare_test_rows(result)
    out.write("\nTests on both sides\n")
    _table(COMPARE_TEST_HEADERS, _limit(rows, top), out)
    _more(rows, top, "tests", out)
    for key, title in (
        ("kernels_only_a", "Kernels only in A"),
        ("kernels_only_b", "Kernels only in B"),
        ("tests_only_a", "Tests only in A"),
        ("tests_only_b", "Tests only in B"),
    ):
        out.write(f"\n{title}: {len(result[key])}\n")
        if result[key]:
            _table(["compile_s", "name"], [[r["compile_seconds"], r["name"]] for r in result[key]], out)


def _write_tsv(path, headers, rows):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(headers) + "\n")
        for row in rows:
            fh.write("\t".join("" if v is None else (f"{v:.6f}" if isinstance(v, float) else str(v)) for v in row) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Summarise files written by the nw_kernel_timing pytest plugin.",
    )
    parser.add_argument("paths", nargs="*", help="recorder files, or directories of *.tsv files")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two files or directories")
    parser.add_argument("--top", type=int, default=20, help="rows printed per table, and N of the share (0: all)")
    parser.add_argument("--tsv", metavar="DIR", help="also write every table as a TSV file into DIR")
    parser.add_argument("--json", metavar="FILE", help="also write the whole result as JSON")
    args = parser.parse_args(argv)
    if bool(args.compare) == bool(args.paths):
        parser.error("give either PATH arguments or --compare A B")
    tsv_dir = Path(args.tsv) if args.tsv else None
    if tsv_dir is not None:
        tsv_dir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        summary_a = summarize(expand([args.compare[0]]))
        summary_b = summarize(expand([args.compare[1]]))
        result = compare(summary_a, summary_b)
        print_compare(result, args.compare[0], args.compare[1], args.top, sys.stdout)
        if tsv_dir is not None:
            _write_tsv(tsv_dir / "compare_kernels.tsv", COMPARE_KERNEL_HEADERS, _compare_kernel_rows(result))
            _write_tsv(tsv_dir / "compare_tests.tsv", COMPARE_TEST_HEADERS, _compare_test_rows(result))
            _write_tsv(tsv_dir / "compare_one_side.tsv", ["kind", "side", "compile_s", "name"], _one_side_rows(result))
        document = {"a": args.compare[0], "b": args.compare[1], **result}
    else:
        summary = summarize(expand(args.paths))
        print_summary(summary, args.top, sys.stdout)
        if tsv_dir is not None:
            _write_tsv(tsv_dir / "files.tsv", *_file_table(summary))
            _write_tsv(tsv_dir / "tests.tsv", *_test_table(summary))
            _write_tsv(tsv_dir / "kernels.tsv", *_kernel_table(summary))
        document = {**summary, "top": top_share(summary, args.top)}
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(document, fh, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
