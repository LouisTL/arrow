#!/usr/bin/env python3
"""
bench.py — times the programs of bench/ in Arrow, C and Python.

    python tools/bench.py --compiler ./arrow2
    python tools/bench.py --compiler ./arrow2 structs array    only these programs
    python tools/bench.py --compiler ./arrow2 --runs 3 --no-python

Each bench/NAME has three versions that print the same line: NAME.arrow,
compiled by the given native compiler; NAME.c, compiled by `clang -O2`
and written to do what the Arrow program does (an array that grows and
checks its indexes, structs allocated one by one, a string allocated and
freed on each pass); NAME.py, run by this Python. Each version is run
--runs times (5 unless said) and the best run is kept.

Time is CPU time (user and system), as the system reports it when the
program ends. Memory is the peak of resident memory, read from
/proc/<pid>/status (VmHWM) every 2 ms while the program runs, so only
where /proc exists. Windows reports no CPU time of a finished program
to Python: there the time is wall-clock time.

Exit status: 0 when every version of a program prints the same line,
1 otherwise.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
EXE = ".exe" if os.name == "nt" else ""


def peak_memory_mb(pid: int):
    """VmHWM of a running process, or None when it cannot be read."""
    try:
        with open(f"/proc/{pid}/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def run_once(cmd: list):
    """Returns (output, seconds, peak memory in MB or None). The programs
    print one line, so their output is read after they end."""
    if not hasattr(os, "wait4"):
        start = time.perf_counter()
        done = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
        return done.stdout, time.perf_counter() - start, None
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    peak = None
    while True:
        pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
        if pid != 0:
            break
        seen = peak_memory_mb(proc.pid)
        if seen is not None:
            peak = seen
        time.sleep(0.002)
    proc.returncode = os.waitstatus_to_exitcode(status)
    return proc.stdout.read(), usage.ru_utime + usage.ru_stime, peak


def best_of(cmd: list, runs: int):
    results = [run_once(cmd) for _ in range(runs)]
    outputs = {r[0] for r in results}
    memory = [r[2] for r in results if r[2] is not None]
    return (outputs.pop() if len(outputs) == 1 else None,
            min(r[1] for r in results),
            min(memory) if memory else None)


def cell(seconds: float, memory) -> str:
    text = f"{seconds:.2f} s" if seconds >= 0.1 else f"{seconds:.3f} s"
    return text + (f", {memory:.0f} MB" if memory is not None else "")


def main() -> int:
    ap = argparse.ArgumentParser(description="time the programs of bench/ in Arrow, C and Python")
    ap.add_argument("names", nargs="*", help="programs of bench/ (default: all)")
    ap.add_argument("--compiler", metavar="PATH", required=True, help="the native Arrow compiler")
    ap.add_argument("--runs", type=int, default=5, help="runs of each version; the best is kept (default: 5)")
    ap.add_argument("--no-python", action="store_true", help="leave the Python versions out")
    args = ap.parse_args()

    compiler = Path(args.compiler).resolve()
    names = args.names or sorted(p.stem for p in BENCH.glob("*.arrow"))
    mismatch = False
    print("| Program | C | Arrow | Python | Arrow / C |")
    print("|---|---|---|---|---|")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in names:
            arrow_exe = tmp / (name + "_arrow" + EXE)
            c_exe = tmp / (name + "_c" + EXE)
            for cmd in ([str(compiler), str(BENCH / (name + ".arrow")), "-o", str(arrow_exe)],
                        ["clang", "-O2", str(BENCH / (name + ".c")), "-o", str(c_exe)]):
                built = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                if built.returncode != 0:
                    print(f"{name}: {' '.join(cmd[:2])} failed\n{built.stdout}{built.stderr}")
                    return 1
            c_out, c_time, c_mem = best_of([str(c_exe)], args.runs)
            a_out, a_time, a_mem = best_of([str(arrow_exe)], args.runs)
            row = [name, cell(c_time, c_mem), cell(a_time, a_mem)]
            outputs = {c_out, a_out}
            if args.no_python:
                row.append("")
            else:
                p_out, p_time, p_mem = best_of([sys.executable, str(BENCH / (name + ".py"))], args.runs)
                row.append(cell(p_time, p_mem))
                outputs.add(p_out)
            ratio = f"{a_time / c_time:.1f} times the time" if c_time > 0 else ""
            if a_mem is not None and c_mem and max(a_mem, c_mem) >= 2:
                ratio += f", {a_mem / c_mem:.1f} times the memory"
            row.append(ratio)
            if len(outputs) != 1 or None in outputs:
                mismatch = True
                row.append("THE VERSIONS DO NOT PRINT THE SAME LINE")
            print("| " + " | ".join(row) + " |", flush=True)
    return 1 if mismatch else 0


if __name__ == "__main__":
    sys.exit(main())
