#!/usr/bin/env python3
"""
reach.py — what each test of examples/ reaches, and what no test reaches.

    python tools/reach.py                  measure, keep the data, print the report
    python tools/reach.py --again          the report from the data of the last run
    python tools/reach.py --without a,b    what nothing reaches any more once the
                                           tests a and b are gone (with --again or not)
    python tools/reach.py --all            the report with one row for every test
    python tools/reach.py --lines          the report with the statements of the
                                           compiler that nothing reaches, by function
    python tools/reach.py --self           measure also the compiler compiling itself
    python tools/reach.py --data FILE      where the data is kept (default: in the
                                           system's temporary directory)

Two measures, one process per test and per measure, as run_tests.py runs
them:

  compile   the statements of compiler.arrow and compiler/*.arrow that run
            while the compiler, hosted by the interpreter, compiles the test.
            clang is not called. Not measured for a test that reads input,
            which the runner does not compile.
  run       the lines of lang.py that run while the interpreter runs the
            test. Not measured for a type_fail, scope_fail or parse_fail
            test, which the runner gives to the compiler only.

A test "reaches nothing of its own" when another test reaches every
statement and every line that it reaches. That says nothing of the values
that it checks: two tests can run the same code with different values.

Like the runner, a measure writes the files that the tests write
(test_output.txt, test_nums.txt). Run from the repository root.

Exit status: 0; 1 when a measure did not end.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANG = ROOT / "lang.py"
COMPILER = ROOT / "compiler.arrow"
EXAMPLES = ROOT / "examples"
SELF = "(the compiler itself)"

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ── one measure, in its own process ──────────────────────────────────

def watch_lines(reached: set) -> None:
    """Every line of lang.py that runs from now on goes into `reached`."""
    lang_file = str(LANG)
    if hasattr(sys, "monitoring"):
        mon = sys.monitoring
        mon.use_tool_id(mon.COVERAGE_ID, "reach")

        def on_line(code, line):
            if code.co_filename == lang_file:
                reached.add(line)
            return mon.DISABLE

        mon.register_callback(mon.COVERAGE_ID, mon.events.LINE, on_line)
        mon.set_events(mon.COVERAGE_ID, mon.events.LINE)
    else:
        def tracer(frame, event, arg):
            if frame.f_code.co_filename != lang_file:
                return None
            if event == "line":
                reached.add(frame.f_lineno)
            return tracer

        sys.settrace(tracer)


def watch_statements(lang, places: list, reached: bytearray) -> None:
    """Gives every statement that lang's parser builds a number, its place
    (file, line, column) in `places`, and sets reached[number] when the
    interpreter runs it. A fn, an import and a type declaration are not
    counted: they run when their file is loaded."""
    names = {}

    def name_of(src_file: str) -> str:
        if src_file not in names:
            names[src_file] = os.path.relpath(os.path.realpath(src_file), ROOT).replace(os.sep, "/")
        return names[src_file]

    def numbered(parse):
        def parse_and_number(self):
            tok = self._current()
            node = parse(self)
            if (node is not None and not hasattr(node, "_reach")
                    and not isinstance(node, (lang.FnDecl, lang.ImportStmt, lang.TypeDecl))):
                node._reach = len(places)
                places.append((name_of(self.src_file), tok.line, tok.col))
                reached.append(0)
            return node
        return parse_and_number

    # An `else if` is parsed by _if_stmt without going through _statement.
    lang.Parser._if_stmt = numbered(lang.Parser._if_stmt)
    lang.Parser._statement = numbered(lang.Parser._statement)

    run = lang.Interpreter._exec

    def run_and_mark(self, node):
        number = getattr(node, "_reach", None)
        if number is not None:
            reached[number] = 1
        return run(self, node)

    lang.Interpreter._exec = run_and_mark


def without_clang() -> None:
    """The compiler's call of clang answers 0 without running it."""
    run = subprocess.run

    def run_but_clang(cmd, *args, **kwargs):
        if isinstance(cmd, str) and cmd.startswith("clang "):
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return run(cmd, *args, **kwargs)

    subprocess.run = run_but_clang


def one_measure(measure: str, source: str, out: str, with_places: bool) -> int:
    result = {}
    lines = set()
    places, reached = [], bytearray()
    if measure == "run":
        watch_lines(lines)
    sys.path.insert(0, str(ROOT))
    import lang
    if measure == "run":
        sys.argv = [str(LANG), source]
    else:
        watch_statements(lang, places, reached)
        without_clang()
        tmp = tempfile.mkdtemp(prefix="reach_")
        sys.argv = [str(LANG), str(COMPILER), source, "-o", os.path.join(tmp, "a.exe")]
    try:
        lang.main()
    except SystemExit:
        pass
    except BaseException as e:  # the interpreter prints this and stops; so does the measure
        result["stopped"] = "%s: %s" % (type(e).__name__, e)
    if measure == "compile":
        shutil.rmtree(tmp, ignore_errors=True)
    if measure == "run":
        result["lines"] = sorted(lines)
    else:
        result["reached"] = [i for i, flag in enumerate(reached) if flag]
        if with_places:
            result["places"] = ["%s:%d:%d" % p for p in places]
        result["count"] = len(places)
    Path(out).write_text(json.dumps(result))
    return 0


# ── every measure ────────────────────────────────────────────────────

def expectation(source: Path) -> str:
    m = re.search(r"(?m)^\s*//\s*EXPECT:\s*(\S+)", source.read_text(encoding="utf-8"))
    return m.group(1) if m else "ok"


def measures_of(source: Path, expect: str) -> list:
    """The measures that match what run_tests.py runs for this test."""
    if expect in ("type_fail", "scope_fail", "parse_fail"):
        return ["compile"]
    if expect == "ok" and "input(" in source.read_text(encoding="utf-8"):
        return ["run"]
    return ["run", "compile"]


def measure_all(with_self: bool) -> dict:
    tests = sorted(EXAMPLES.glob("*.arrow"))
    tmp = Path(tempfile.mkdtemp(prefix="reach_"))
    jobs = []
    for t in tests:
        for m in measures_of(t, expectation(t)):
            jobs.append((t.stem, m, str(t)))
    if with_self:
        jobs.append((SELF, "compile", str(COMPILER)))
    first_compile = next(i for i, j in enumerate(jobs) if j[1] == "compile")

    def run(job_number: int):
        name, measure, source = jobs[job_number]
        out = tmp / ("%d.json" % job_number)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--one", measure, source, str(out)]
        if job_number == first_compile:
            cmd.append("--places")
        try:
            subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=1800 if name == SELF else 300)
        except subprocess.TimeoutExpired:
            return name, measure, None
        return name, measure, json.loads(out.read_text()) if out.exists() else None

    data = {"places": [], "tests": {t.stem: {"expect": expectation(t)} for t in tests}}
    if with_self:
        data["tests"][SELF] = {"expect": "ok"}
    failed = []
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        for name, measure, result in pool.map(run, range(len(jobs))):
            if result is None:
                failed.append("%s (%s)" % (name, measure))
                continue
            if "places" in result:
                data["places"] = result["places"]
            if measure == "run":
                data["tests"][name]["run"] = result["lines"]
            else:
                data["tests"][name]["compile"] = result["reached"]
                data["tests"][name]["count"] = result["count"]
    data["failed"] = failed
    shutil.rmtree(tmp, ignore_errors=True)
    counts = {t["count"] for t in data["tests"].values() if "count" in t}
    assert len(counts) == 1 and counts == {len(data["places"])}, "the compiler's statements differ between two measures"
    return data


# ── the report ───────────────────────────────────────────────────────

def lines_with_code(path: Path) -> set:
    todo = [compile(path.read_text(encoding="utf-8"), str(path), "exec")]
    lines = set()
    while todo:
        code = todo.pop()
        lines.update(line for _, _, line in code.co_lines() if line)
        todo.extend(c for c in code.co_consts if hasattr(c, "co_lines"))
    return lines


def function_at(places: list) -> dict:
    """place number -> (file, function) for the statements inside a function."""
    import unreached
    files = [COMPILER] + sorted((ROOT / "compiler").glob("*.arrow"))
    spans = {}
    for path in files:
        found, _, _, _ = unreached.analyse([path])
        name = path.relative_to(ROOT).as_posix()
        spans[name] = sorted((line, line + size, fn) for fn, (_, line, size, _) in found.items())
    inside = {}
    for number, place in enumerate(places):
        file, line, _ = place.rsplit(":", 2)
        for first, end, fn in spans.get(file, []):
            if first <= int(line) < end:
                inside[number] = (file, fn)
                break
    return inside


def report(data: dict, without: list, show_all: bool, show_lines: bool) -> None:
    places = data["places"]
    tests = {n: t for n, t in data["tests"].items() if n != SELF}
    compiled = {n: set(t.get("compile", [])) for n, t in tests.items()}
    ran = {n: set(t.get("run", [])) for n, t in tests.items()}
    itself = set(data["tests"].get(SELF, {}).get("compile", []))

    def how_many_reach(sets: dict) -> dict:
        count = {}
        for reached in sets.values():
            for x in reached:
                count[x] = count.get(x, 0) + 1
        return count

    by_statement, by_line = how_many_reach(compiled), how_many_reach(ran)
    lang_lines = lines_with_code(LANG)
    print("%d tests." % len(tests))
    print("The compiler's files: %d statements; the tests reach %d%s; %d are never reached%s."
          % (len(places), len(by_statement),
             ", the compiler compiling itself %d more" % len(itself - set(by_statement)) if itself else "",
             len(places) - len(set(by_statement) | itself),
             "" if itself else " by a test (--self measures the compiler compiling itself)"))
    print("lang.py: %d lines with code; the tests that it runs reach %d."
          % (len(lang_lines), len(set(by_line) & lang_lines)))
    if data.get("failed"):
        print("Measures that did not end: " + ", ".join(data["failed"]))

    own = {n: (sum(1 for s in compiled[n] if by_statement[s] == 1),
               sum(1 for line in ran[n] if by_line[line] == 1)) for n in tests}
    rows = sorted(tests, key=lambda n: (own[n][0] + own[n][1], n))
    nothing = [n for n in rows if own[n] == (0, 0)]
    print()
    print("%d tests reach nothing of their own:" % len(nothing))
    for n in nothing:
        print("  %-36s %-13s" % (n, tests[n]["expect"]))
    if show_all:
        print()
        print("The others: statements of the compiler and lines of lang.py that only this test reaches")
        for n in rows:
            if own[n] != (0, 0):
                print("  %-36s %-13s %5d %5d" % (n, tests[n]["expect"], own[n][0], own[n][1]))

    if without:
        unknown = [n for n in without if n not in tests]
        if unknown:
            print("\nNot a test: " + ", ".join(unknown))
        gone = [n for n in without if n in tests]
        kept = [n for n in tests if n not in gone]
        lost_statements = (set().union(*[compiled[n] for n in gone]) - set().union(*[compiled[n] for n in kept])) if gone else set()
        lost_lines = (set().union(*[ran[n] for n in gone]) - set().union(*[ran[n] for n in kept])) if gone else set()
        print()
        print("Without %s: %d statement(s) of the compiler%s and %d line(s) of lang.py are no longer reached%s"
              % ("these %d tests" % len(gone) if len(gone) != 1 else gone[0], len(lost_statements),
                 " (%d not by the compiler compiling itself either)" % len(lost_statements - itself) if itself else "",
                 len(lost_lines), ":" if lost_statements or lost_lines else "."))
        for s in sorted(lost_statements, key=lambda s: (places[s].rsplit(":", 2)[0], int(places[s].rsplit(":", 2)[1]))):
            print("  %-34s last reached by %s" % (places[s].rsplit(":", 1)[0],
                                                  ", ".join(n for n in gone if s in compiled[n])))
        for line in sorted(lost_lines):
            print("  %-34s last reached by %s" % ("lang.py:%d" % line, ", ".join(n for n in gone if line in ran[n])))

    if show_lines:
        inside = function_at(places)
        never = sorted(set(range(len(places))) - set(by_statement) - itself)
        per_function, total = {}, {}
        for number in range(len(places)):
            key = inside.get(number, (places[number].rsplit(":", 2)[0], "(top-level code)"))
            total[key] = total.get(key, 0) + 1
        for number in never:
            key = inside.get(number, (places[number].rsplit(":", 2)[0], "(top-level code)"))
            per_function.setdefault(key, []).append(int(places[number].rsplit(":", 2)[1]))
        print()
        print("Statements of the compiler that %s reaches: %d, in %d functions"
              % ("neither a test nor the compiler compiling itself" if itself else "no test", len(never), len(per_function)))
        for (file, fn), lines in sorted(per_function.items()):
            print("  %-22s %-34s %3d of %3d: lines %s"
                  % (file, fn, len(lines), total[(file, fn)], ranges(sorted(set(lines)))))


def ranges(lines: list) -> str:
    """[3, 4, 5, 9] -> '3-5, 9'"""
    parts, start, prev = [], lines[0], lines[0]
    for line in lines[1:] + [None]:
        if line is not None and line == prev + 1:
            prev = line
            continue
        parts.append(str(start) if start == prev else "%d-%d" % (start, prev))
        start = prev = line
    return ", ".join(parts)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        return one_measure(sys.argv[2], sys.argv[3], sys.argv[4], "--places" in sys.argv[5:])
    ap = argparse.ArgumentParser(description="What each test reaches, and what no test reaches.")
    ap.add_argument("--again", action="store_true", help="report from the data of the last run")
    ap.add_argument("--without", default="", help="comma-separated tests to leave out")
    ap.add_argument("--all", action="store_true", help="one row for every test")
    ap.add_argument("--lines", action="store_true", help="the statements that nothing reaches")
    ap.add_argument("--self", dest="itself", action="store_true", help="also the compiler compiling itself")
    ap.add_argument("--data", default=str(Path(tempfile.gettempdir()) / "arrow_reach.json"))
    args = ap.parse_args()
    if args.again:
        if not Path(args.data).exists():
            print("no data at %s: run without --again first" % args.data)
            return 1
        data = json.loads(Path(args.data).read_text())
    else:
        started = time.time()
        data = measure_all(args.itself)
        Path(args.data).write_text(json.dumps(data))
        print("measured in %d s; the data is in %s" % (time.time() - started, args.data))
    report(data, [n.strip() for n in args.without.split(",") if n.strip()], args.all, args.lines)
    return 1 if data.get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
