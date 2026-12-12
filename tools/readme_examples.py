#!/usr/bin/env python3
"""
readme_examples.py — runs the examples of README.md.

    python tools/readme_examples.py                       on the interpreter
    python tools/readme_examples.py --compiler ./arrow2   and natively

An example is a block of the README that starts with ```arrow. It is a
whole program: it must end without an error, and print natively what
it prints on the interpreter. A comment after a statement that starts
in the first column and is a `print` or a call says what the statement
prints, and the tool checks it on each host:

    print(len(xs));          // 3

(a statement that prints several lines: the lines, with " | " between
them). A line that is a comment holding a statement and what stops it
is tried as well, with the statement put back in the program:

    // count <- "many";      // type error: cannot assign str to 'count' of type int
    // print(size(5));       // Error: expected array in any, got int

After `type error:`, the compiler must refuse the program with a
message that holds the text (only the compiler checks types, so such
a line needs --compiler). After `Error:`, the program must stop with
that message and status 1 on each host. Other comments are not checked.

Exit status: 0 when every example passes, 1 otherwise.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
MARK = "@@readme"
SAYS = re.compile(r"^((?:print|[A-Za-z_][A-Za-z0-9_.]*)\(.*\);)\s*//\s?(.*)$")
STOPS = re.compile(r"^//\s?(\S.*?;)\s+//\s?(type error|Error): (.*)$")


def examples():
    """(line number of the block in the README, its lines) for each ```arrow block."""
    lines = README.read_text(encoding="utf-8").split("\n")
    found, start = [], None
    for i, line in enumerate(lines):
        if start is None and line.startswith("```arrow"):
            start = i
        elif start is not None and line.startswith("```"):
            found.append((start + 1, lines[start + 1:i]))
            start = None
    return found


def with_marks(lines):
    """The program with a line printed before and after each statement that says
    what it prints, and what each of those statements says."""
    program, says = [], {}
    for number, line in enumerate(lines):
        m = SAYS.match(line)
        if m:
            says[number] = m.group(2).rstrip()
            program += ['print("%s %d");' % (MARK, number), m.group(1), 'print("%s end");' % MARK]
        else:
            program.append(line)
    return "\n".join(program) + "\n", says


def printed(output):
    """statement number -> what it printed; and the output without the marks."""
    by_statement, rest, current = {}, [], None
    for line in output.split("\n"):
        if line == MARK + " end":
            current = None
        elif line.startswith(MARK + " "):
            current = int(line.split()[1])
            by_statement[current] = []
        else:
            rest.append(line)
            if current is not None:
                by_statement[current].append(line)
    return {n: " | ".join(ls) for n, ls in by_statement.items()}, "\n".join(rest)


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    return p.returncode, p.stdout + p.stderr


def on_each_host(program, compiler, tmp):
    """(host, exit status, output) on the interpreter, then natively. When the
    compiler refuses the program, the host is "the compiler"."""
    tmp = Path(tmp)
    source = tmp / "example.arrow"
    source.write_text(program, encoding="utf-8")
    yield ("the interpreter",) + run([sys.executable, str(ROOT / "lang.py"), str(source)], tmp)
    if compiler:
        status, out = run([str(compiler), str(source), "-o", str(tmp / "example")], tmp)
        if status != 0:
            yield "the compiler", status, out
        else:
            yield ("the native program",) + run([str(next(tmp.glob("example.exe"), tmp / "example"))], tmp)


def check(first_line, lines, compiler):
    """The problems of one example, as text."""
    problems = []
    program, says = with_marks(lines)
    with tempfile.TemporaryDirectory() as tmp:
        outputs = []
        for host, status, out in on_each_host(program, compiler, tmp):
            if host == "the compiler":
                problems.append("the compiler refuses it:\n" + out.strip())
                continue
            got, plain = printed(out)
            outputs.append(plain)
            if status != 0:
                problems.append("%s ends with status %d:\n%s" % (host, status, plain.strip()))
            for number, text in says.items():
                if got.get(number) != text:
                    problems.append("line %d on %s: the README says %r, the statement prints %r"
                                    % (first_line + 1 + number, host, text, got.get(number)))
        if len(outputs) == 2 and outputs[0] != outputs[1]:
            problems.append("the native program does not print what the interpreter prints")
    return problems


def check_stops(first_line, lines, compiler):
    """The problems of the lines of one example that say what stops them, how
    many of those lines were tried, and how many wait for a compiler."""
    problems, tried, waiting = [], 0, 0
    for number, line in enumerate(lines):
        m = STOPS.match(line)
        if not m:
            continue
        statement, kind, text = m.groups()
        if kind == "type error" and not compiler:
            waiting += 1
            continue
        tried += 1
        where = "line %d" % (first_line + 1 + number)
        program = "\n".join(lines[:number] + [statement] + lines[number + 1:]) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            for host, status, out in on_each_host(program, compiler, tmp):
                if kind == "type error":
                    if host == "the native program":
                        problems.append("%s: the README says a type error, the compiler accepts the statement" % where)
                    elif host == "the compiler" and text not in out:
                        problems.append("%s: the README says %r, the compiler says:\n%s" % (where, text, out.strip()))
                elif host == "the compiler":
                    problems.append("%s: the README says an error while the program runs, the compiler refuses it:\n%s"
                                    % (where, out.strip()))
                elif status != 1 or "Error: " + text not in out:
                    problems.append("%s on %s: the README says %r, the program ends with status %d after:\n%s"
                                    % (where, host, "Error: " + text, status, out.strip()))
    return problems, tried, waiting


def main() -> int:
    ap = argparse.ArgumentParser(description="Runs the examples of README.md.")
    ap.add_argument("--compiler", metavar="PATH", help="a native compiler: the examples are compiled and run as well")
    args = ap.parse_args()
    compiler = Path(args.compiler).resolve() if args.compiler else None
    failed = say_prints = say_stops = waiting = 0
    found = examples()
    for first_line, lines in found:
        problems = check(first_line, lines, compiler)
        more, tried, wait = check_stops(first_line, lines, compiler)
        say_prints += len(with_marks(lines)[1])
        say_stops += tried
        waiting += wait
        if problems + more:
            failed += 1
            print("README.md:%d" % first_line)
            for p in problems + more:
                print("    " + p.replace("\n", "\n    "))
    print("%d examples, %d comments on what a statement prints, %d on what stops one, on %s: %d examples fail"
          % (len(found), say_prints, say_stops, "the interpreter and natively" if compiler else "the interpreter", failed))
    if waiting:
        print("%d comments on a type error were not tried: they need --compiler" % waiting)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
