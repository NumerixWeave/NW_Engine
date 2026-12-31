#!/usr/bin/env python3
# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Instruction counts of the CUDA code of a benchmark row, for each path.

    ptxcount.py --out ptx-inverse3
    ptxcount.py --row pullback --paths native op --sites 8 --out ptx-pullback

Compiles the timed kernel of ``nrbench.py`` for each path, in f32 and f64 with
fast math off and on, each in a process of its own, keeps the PTX text under
``--out`` and prints one table per (dtype, fast math): how many
multiplications, additions, fused multiply-adds, divisions, reciprocals,
comparisons, selections, branches, calls, loads and stores the kernel holds,
how many of them carry a rounding modifier, the size of its local memory and
its declared registers. Where ``ptxas`` and ``cuobjdump`` are on the path the
table is followed by the registers and the stack bytes per thread of the
compiled kernel. A native body kept as a call is counted in a column
of its own. The counts are of the PTX that the engine hands to the driver;
``ptxas`` may still fuse a multiplication and an addition that carry no
rounding modifier, which the row ``unrounded`` shows.
"""

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL = re.compile(r"(?:^|_)run_c\d+_")
# The PTX that Taichi prints, one file per module, in the working directory.
PTX_FILES = "taichi_kernel_nvptx_*.ptx"
# Row label, pattern of the instruction mnemonic. {T} is f32 or f64. An f32 instruction that
# flushes subnormal numbers carries .ftz.
CLASSES = (
    ("mul", r"mul(\.r[nzmp])?(\.ftz)?\.{T}"),
    ("add", r"add(\.r[nzmp])?(\.ftz)?\.{T}"),
    ("sub", r"sub(\.r[nzmp])?(\.ftz)?\.{T}"),
    ("fma", r"fma(\.r[nzmp])?(\.ftz)?\.{T}"),
    ("neg", r"neg(\.ftz)?\.{T}"),
    ("div", r"div(\.r[nzmp]|\.approx|\.full)?(\.ftz)?\.{T}"),
    ("rcp", r"rcp(\.r[nzmp]|\.approx)?(\.ftz)?\.{T}"),
    ("unrounded", r"(mul|add|sub)(\.ftz)?\.{T}"),
    ("compare", r"setp\.\w+(\.ftz)?\.{T}"),
    ("select", r"selp\.\w+"),
    ("convert", r"cvt\.[\w.]+"),
    ("branch", r"bra(\.uni)?"),
    ("call", r"call(\.uni)?"),
    ("load", r"ld(\.\w+)*"),
    ("store", r"st(\.\w+)*"),
)


def definitions(text):
    """Bodies of the .entry and .func definitions of a PTX module, by name."""
    bodies, name, lines, k = {}, None, text.split("\n"), 0
    while k < len(lines):
        line = lines[k]
        head = re.match(r"^(?:\.visible\s+|\.weak\s+)*\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)", line)
        if head:
            name = head.group(1)
        elif name and line.rstrip().endswith(";") and not line.startswith("\t"):
            name = None
        elif name and line == "{":
            end = lines.index("}", k)
            bodies[name] = "\n".join(lines[k + 1:end])
            name, k = None, end
        k += 1
    return bodies


def count(body, dtype):
    """Counts of one function body: the classes, stack traffic, local memory and registers."""
    other = "f64" if dtype == "f32" else "f32"
    out = {label: 0 for label, _ in CLASSES}
    out.update({"stack load": 0, "stack store": 0, "other-precision": 0, "instructions": 0})
    for line in body.split("\n"):
        code = line.split("//")[0].strip()
        if not code or code.startswith(".") or code.endswith(":") or code in "{}":
            continue
        mnemonic = code.split()[0].rstrip(";")
        out["instructions"] += 1
        for label, pattern in CLASSES:
            if re.fullmatch(pattern.replace("{T}", dtype), mnemonic):
                out[label] += 1
        # Local memory is addressed from the stack pointers.
        if re.fullmatch(r"(ld|st)(\.\w+)*", mnemonic) and re.search(r"%SPL?\b", code):
            out["stack load" if mnemonic.startswith("ld") else "stack store"] += 1
        if re.fullmatch(rf"(mul|add|sub|fma|div|rcp|neg)[\w.]*\.{other}", mnemonic):
            out["other-precision"] += 1
    out["local bytes"] = sum(int(size) for size in re.findall(r"__local_depot\d+\[(\d+)\]", body))
    for kind in ("f32", "f64", "b32", "b64", "pred"):
        out[f"reg {kind}"] = sum(int(m) for m in re.findall(rf"\.reg \.{kind}\s+%\w+<(\d+)>", body))
    return out


def resource_usage(text):
    """``{function: "REG n, STACK n"}`` from the text of ``cuobjdump --dump-resource-usage``."""
    found, name = {}, None
    for line in text.splitlines():
        # The numbers follow the name on its line or on the lines below it.
        head = re.match(r"\s*Function\s+([\w$.]+)\s*:", line)
        if head:
            name, line = head.group(1), line[head.end():]
        if name:
            for key, value in re.findall(r"\b(REG|\w*STACK\w*):\s*(\d+)", line):
                found.setdefault(name, []).append(f"{key} {value}")
    return {name: ", ".join(values) for name, values in found.items()}


def ptxas_report(path, scratch):
    """Registers and stack of the kernels of a PTX file as the device compiler allocates them,
    for the target the file names. Missing tools give an empty report.
    A tool that fails or times out gives a message that says so."""
    ptxas, cuobjdump = shutil.which("ptxas"), shutil.which("cuobjdump")
    if ptxas is None or cuobjdump is None:
        return ""
    target = re.search(r"^\.target\s+(sm_\w+)", Path(path).read_bytes().decode(errors="replace"), re.M)
    # The driver's text ends in a zero byte, which ptxas refuses.
    source, compiled = Path(scratch) / "kernel.ptx", Path(scratch) / "kernel.o"
    source.write_bytes(Path(path).read_bytes().rstrip(b"\0"))
    commands = ([ptxas, *(["-arch", target.group(1)] if target else []), str(source), "-o", str(compiled)],
                [cuobjdump, "--dump-resource-usage", str(compiled)])
    for command in commands:
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            return f"{Path(command[0]).name} failed: {error}"
        if result.returncode != 0:
            return f"{Path(command[0]).name} failed: {(result.stderr or result.stdout).strip()[:200]}"
    usage = resource_usage(result.stdout)
    return "; ".join(value for name, value in usage.items() if KERNEL.search(name))


def worker(args):
    import numpy as np  # pylint: disable=import-outside-toplevel
    import taichi as ti  # pylint: disable=import-outside-toplevel
    from taichi._lib import core  # pylint: disable=import-outside-toplevel
    from taichi.nw import _native  # pylint: disable=import-outside-toplevel

    spec = importlib.util.spec_from_file_location("nw_nrbench", HERE / "nrbench.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    fp = ti.f32 if args.dtype == "f32" else ti.f64
    ti.init(arch=ti.cuda, default_fp=fp, fast_math=bool(args.fast_math), offline_cache=False, enable_fallback=False,
            print_kernel_asm=True, log_level=ti.ERROR)
    _native.set_inline_policy(bench.NATIVE_PATHS.get(args.path, "default"))
    data = bench._inputs(args.row, 256, args.sites, np.float32 if args.dtype == "f32" else np.float64, np)
    run, fields = bench._build(args.row, args.path, 256, args.sites, args.reuse, fp, ti, data)
    run()
    ti.sync()
    got = {key: field.to_numpy() for key, field in fields.items() if key not in data}
    twin = None
    if args.row in bench.GENERATED and args.path in bench.NATIVE_PATHS:
        # The inline form, which a native path is compared with. Its PTX is not that of the path.
        written = set(Path.cwd().glob(PTX_FILES))
        twin_run, twin_fields = bench._build(args.row, "op", 256, args.sites, args.reuse, fp, ti, data)
        twin_run()
        twin = {key: field.to_numpy() for key, field in twin_fields.items() if key not in data}
        for path in set(Path.cwd().glob(PTX_FILES)) - written:
            path.unlink()
    args.arch = "cuda"
    bench._validate(args.row, args.path, data, got, args.reuse, args.fast_math, np, twin, bench._packs_f32(args, core))
    return 0


def collect(folder, dtype):
    """``({function: counts}, kernel file)`` of the timed kernel and of native bodies kept as calls."""
    found, kernel_file = {}, None
    for path in sorted(Path(folder).glob(PTX_FILES)):
        text = path.read_bytes().rstrip(b"\0").decode(errors="replace")
        for name, body in definitions(text).items():
            if KERNEL.search(name):
                found.setdefault("kernel", []).append(count(body, dtype))
                kernel_file = path
            elif name.startswith("nw_"):
                found["body " + name] = [count(body, dtype)]
    # A kernel with several offloaded tasks: the counts are summed.
    summed = {name: {key: sum(part[key] for part in parts) for key in parts[0]} for name, parts in found.items()}
    return summed, kernel_file


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--row", default="inverse3-consumer")
    parser.add_argument("--paths", nargs="+", default=["op", "reference", "native", "native-outline", "copy"])
    parser.add_argument("--dtypes", nargs="+", default=["f32", "f64"], choices=("f32", "f64"))
    parser.add_argument("--fast-math", nargs="+", type=int, default=[0, 1], choices=(0, 1))
    parser.add_argument("--sites", type=int, default=1)
    parser.add_argument("--reuse", type=int, default=1)
    parser.add_argument("--out", default=None, help="folder that keeps the PTX files")
    parser.add_argument("--worker", nargs=3, metavar=("DTYPE", "FAST", "PATH"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        args.dtype, args.fast_math, args.path = args.worker[0], int(args.worker[1]), args.worker[2]
        return worker(args)
    status = 0
    env = dict(os.environ)
    for name in ("TI_OFFLINE_CACHE_FILE_PATH", "TI_ARCH", "TI_NW_CUDA_TARGET", "TI_NW_CUDA_LOOP_UNROLL",
                 "TI_NW_CUDA_SLP"):
        env.pop(name, None)
    for dtype in args.dtypes:
        for fast in args.fast_math:
            columns = {}
            for path in args.paths:
                with tempfile.TemporaryDirectory(prefix="ptxcount-") as scratch:
                    command = [sys.executable, str(Path(__file__).resolve()), "--row", args.row, "--sites",
                               str(args.sites), "--reuse", str(args.reuse), "--worker", dtype, str(fast), path]
                    result = subprocess.run(command, capture_output=True, text=True, cwd=scratch, env=env,
                                            timeout=1800, check=False)
                    if result.returncode != 0:
                        print(f"FAILED {dtype} fast_math={fast} {path}:\n{result.stderr[-2000:]}", file=sys.stderr)
                        status = 1
                        continue
                    found, kernel_file = collect(scratch, dtype)
                    if "kernel" not in found:
                        print(f"NO KERNEL in the PTX of {dtype} fast_math={fast} {path}", file=sys.stderr)
                        status = 1
                        continue
                    report = ptxas_report(kernel_file, scratch)
                    for name, counts in found.items():
                        label = path if name == "kernel" else f"{path}: {name[5:]}"
                        columns[label] = dict(counts, ptxas=report if name == "kernel" else "")
                    if args.out:
                        keep = Path(args.out) / f"{args.row}-{dtype}-fast{fast}-{path}"
                        keep.mkdir(parents=True, exist_ok=True)
                        for file in Path(scratch).glob(PTX_FILES):
                            shutil.copy(file, keep / file.name)
            if not columns:
                continue
            print(f"\n{args.row}, {dtype}, fast_math={fast}, sites={args.sites}, reuse={args.reuse}")
            names = list(columns)
            width = max(16, *(len(name) + 2 for name in names))
            print(f"{'':<16}" + "".join(f"{name:>{width}}" for name in names))
            for key in next(iter(columns.values())):
                if key != "ptxas":
                    print(f"{key:<16}" + "".join(f"{columns[name][key]:>{width}}" for name in names))
            for name in names:
                if columns[name]["ptxas"]:
                    print(f"ptxas, {name}: {columns[name]['ptxas']}")
    return status


if __name__ == "__main__":
    sys.exit(main())
