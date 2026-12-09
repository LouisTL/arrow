#!/usr/bin/env python3
"""
unreached.py — lists the functions of an Arrow program that its
top-level code can never reach, and the top-level variables that
nothing reads or assigns.

    python tools/unreached.py                  the compiler's own sources
    python tools/unreached.py FILE.arrow ...   these files, taken as one program

A function is reached when the top-level code, or a function that is
reached, mentions its name. A name counts as a mention unless it is a
field: `x.name` (but `T.name` is a mention when T is the namespace of an
import) or `name:` in a struct, a parameter list or a match arm. Names
are not told apart by module, so a function is listed only when no code
that can run mentions any function of its name.

Exit status: 0 when nothing is listed, 1 otherwise.
"""

import collections
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FN_HEAD = re.compile(r"fn ([A-Za-z_][A-Za-z0-9_]*)\s*[<(]")
VAR_HEAD = re.compile(r"var ([A-Za-z_][A-Za-z0-9_]*)")
NAMESPACE = re.compile(r'import\s*""\s*as\s+([A-Za-z_][A-Za-z0-9_]*)')
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
BEFORE_DOT = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)?\s*\.\s*$")


def code_lines(text: str) -> list:
    """The lines of text without their comments, each string literal emptied."""
    lines = []
    for line in text.split("\n"):
        kept = []
        i = 0
        in_string = False
        while i < len(line):
            c = line[i]
            if in_string:
                if c == "\\":
                    i += 2
                    continue
                if c == '"':
                    in_string = False
                i += 1
                continue
            if c == '"':
                in_string = True
                kept.append('""')
            elif line.startswith("//", i):
                break
            else:
                kept.append(c)
            i += 1
        lines.append("".join(kept))
    return lines


def mentions(code: str, namespaces: set) -> collections.Counter:
    """How often each name is mentioned in code, fields left out."""
    found = collections.Counter()
    for word in NAME.finditer(code):
        dot = BEFORE_DOT.search(code, 0, word.start())
        if dot:
            owner_is_namespace = (dot.group(1) in namespaces
                                  and not BEFORE_DOT.search(code, 0, dot.start()))
            if not owner_is_namespace:
                continue
        elif code[word.end():].lstrip()[:1] == ":":
            continue
        found[word.group()] += 1
    return found


def shown(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def analyse(files: list):
    """Returns (functions, variables, reached, everywhere): for each function
    its file, first line, number of lines and the names its body mentions;
    the top-level variables as (file, line, name); the names of the functions
    that are reached; how often each name is mentioned in the whole program."""
    code = {path: code_lines(path.read_text()) for path in files}
    namespaces = {m for lines in code.values() for line in lines for m in NAMESPACE.findall(line)}

    functions = {}        # name -> (file, line, number of lines, the names its body mentions)
    variables = []        # (file, line, name)
    top_level = collections.Counter()
    everywhere = collections.Counter()
    for path, lines in code.items():
        i = 0
        while i < len(lines):
            head = FN_HEAD.match(lines[i])
            if not head:
                var = VAR_HEAD.match(lines[i])
                line = lines[i]
                if var:
                    variables.append((path, i + 1, var.group(1)))
                    line = line[var.end():]
                found = mentions(line, namespaces)
                top_level.update(found)
                everywhere.update(found)
                i += 1
                continue
            end = i
            depth = 0
            opened = False
            while end < len(lines):
                depth += lines[end].count("{") - lines[end].count("}")
                opened = opened or "{" in lines[end]
                if opened and depth <= 0:
                    break
                end += 1
            body = "\n".join(lines[i:end + 1])
            found = mentions(body[head.end():], namespaces)
            everywhere.update(found)
            functions[head.group(1)] = (path, i + 1, end - i + 1, set(found))
            i = end + 1

    reached = set()
    to_visit = [name for name in top_level if name in functions]
    while to_visit:
        name = to_visit.pop()
        if name in reached:
            continue
        reached.add(name)
        to_visit.extend(n for n in functions[name][3] if n in functions and n not in reached)
    return functions, variables, reached, everywhere


def main() -> int:
    files = [Path(a).resolve() for a in sys.argv[1:]] or (
        [ROOT / "compiler.arrow"] + sorted((ROOT / "compiler").glob("*.arrow")))
    functions, variables, reached, everywhere = analyse(files)
    unreached = sorted((shown(path), line, name, size)
                       for name, (path, line, size, _) in functions.items() if name not in reached)
    for file, line, name, size in unreached:
        print(f"{file}:{line}: fn {name} ({size} lines)")
    unused = [(path, line, name) for path, line, name in variables if everywhere[name] == 0]
    for path, line, name in unused:
        print(f"{shown(path)}:{line}: var {name} is never used")
    print(f"{len(functions)} functions, {len(unreached)} never reached "
          f"({sum(u[3] for u in unreached)} lines); "
          f"{len(variables)} top-level variables, {len(unused)} never used")
    return 0 if not unreached and not unused else 1


if __name__ == "__main__":
    sys.exit(main())
