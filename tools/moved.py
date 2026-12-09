#!/usr/bin/env python3
"""
moved.py — what changed in the compiler's sources between two trees,
apart from the file each thing is in.

    python tools/moved.py OLD_TREE              OLD_TREE against this tree
    python tools/moved.py OLD_TREE NEW_TREE

For compiler.arrow and compiler/*.arrow of each tree, whatever file a
thing is in, it compares:

  the functions                 by name and by text; a name defined in
                                two files counts twice
  the top-level variables       by the line that declares them
  and the type declarations
  the other comment lines       by text and by how often each occurs
  the other top-level code      line by line, in the order of the files

The comment lines directly above a function or a declaration are part
of its text. It prints what differs: after a move of code from one file
to another, only what was changed on purpose shows. Import lines are
left out.

Exit status: 0, and 2 when the arguments are not one or two trees.
"""

import collections
import difflib
import re
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unreached  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IMPORT_LIST_LINE = re.compile(r"^\s+[A-Za-z_][A-Za-z0-9_, ]*,?$|^\};$")


def load(tree: Path):
    """Returns (functions, declarations, comments, top-level code) of a tree:
    name -> the (file, text) of each function of that name; the texts of the
    declarations and the other comment lines, with their counts; the other
    top-level lines in order."""
    files = [tree / "compiler.arrow"] + sorted((tree / "compiler").glob("*.arrow"))
    functions = collections.defaultdict(list)
    declarations = collections.Counter()
    comments = collections.Counter()
    top = []
    for path in files:
        lines = path.read_text().split("\n")
        taken = set()

        def with_comment_above(first: int, size: int) -> str:
            start = first
            while start > 0 and lines[start - 1].startswith("//") and start - 1 not in taken:
                start -= 1
            taken.update(range(start, first + size))
            return "\n".join(lines[start:first + size])

        found, _, _, _ = unreached.analyse([path])
        for name, (_, line, size, _) in sorted(found.items(), key=lambda item: item[1][1]):
            functions[name].append((path.name, with_comment_above(line - 1, size)))
        for i, line in enumerate(lines):
            if i not in taken and (line.startswith("var ") or line.startswith("type ")):
                declarations[with_comment_above(i, 1)] += 1
        for i, line in enumerate(lines):
            if i in taken or not line.strip():
                continue
            if line.startswith("//"):
                comments[line] += 1
            elif not line.startswith("import ") and not IMPORT_LIST_LINE.match(line):
                top.append(line)
    return functions, declarations, comments, top


def show(sign: str, text: str) -> None:
    for line in text.split("\n"):
        print("    %s %s" % (sign, line[:150]))


def show_diff(before, after) -> None:
    for line in difflib.unified_diff(before, after, lineterm="", n=0):
        if line[:1] in "+-" and line[:3] not in ("+++", "---"):
            show(line[0], line[1:])


def main() -> int:
    if len(sys.argv) not in (2, 3) or not all((Path(a) / "compiler.arrow").is_file() for a in sys.argv[1:]):
        print(__doc__.strip())
        return 2
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    old_tree = Path(sys.argv[1]).resolve()
    new_tree = Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else ROOT
    old_fns, old_decls, old_comments, old_top = load(old_tree)
    new_fns, new_decls, new_comments, new_top = load(new_tree)

    same = moved = 0
    changed = []
    for name in sorted(old_fns):
        before = sorted(text for _, text in old_fns[name])
        after = sorted(text for _, text in new_fns.get(name, []))
        if before == after:
            same += len(before)
            files_before = collections.Counter(f for f, _ in old_fns[name])
            files_after = collections.Counter(f for f, _ in new_fns[name])
            moved += sum((files_before - files_after).values())
        else:
            changed.append(name)
    print("functions: %d before, %d after; %d have the same text, %d of them in another file"
          % (sum(map(len, old_fns.values())), sum(map(len, new_fns.values())), same, moved))
    for name in changed:
        if name not in new_fns:
            print("  gone: %s" % name)
            continue
        print("  changed: %s (%s)" % (name, ", ".join(sorted(f for f, _ in new_fns[name]))))
        show_diff("\n".join(text for _, text in old_fns[name]).split("\n"),
                  "\n".join(text for _, text in new_fns[name]).split("\n"))
    for name in sorted(set(new_fns) - set(old_fns)):
        print("  new: %s (%s)" % (name, new_fns[name][0][0]))

    print("declarations of variables and types: %d before, %d after"
          % (sum(old_decls.values()), sum(new_decls.values())))
    for text in sorted((old_decls - new_decls).elements()):
        show("-", text)
    for text in sorted((new_decls - old_decls).elements()):
        show("+", text)

    print("other comment lines: %d before, %d after"
          % (sum(old_comments.values()), sum(new_comments.values())))
    for line in sorted((old_comments - new_comments).elements()):
        show("-", line)
    for line in sorted((new_comments - old_comments).elements()):
        show("+", line)

    print("other top-level code: %d lines before, %d after" % (len(old_top), len(new_top)))
    show_diff(old_top, new_top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
