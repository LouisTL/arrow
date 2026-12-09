#!/usr/bin/env python3
"""
handoff_names.py — checks section 7 of the handoff against the sources.

    python tools/handoff_names.py HANDOFF.md

Section 7 says where things are by naming functions, variables and
routines between backquotes. This lists the names that are no longer in
compiler.arrow, compiler/*.arrow, lang.py or run_tests.py. A name ending
in * stands for every name that starts that way.

Exit status: 0 when every name is found, 1 otherwise.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = re.compile(r"[@A-Za-z_][A-Za-z0-9_.$@<>*]*")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip())
        return 2
    sources = [ROOT / "compiler.arrow", ROOT / "lang.py", ROOT / "run_tests.py"]
    sources += sorted((ROOT / "compiler").glob("*.arrow"))
    code = "\n".join(p.read_text() for p in sources)
    handoff = Path(sys.argv[1]).read_text()
    start = re.search(r"^## 7\. ", handoff, re.M)
    end = re.search(r"^## 8\. ", handoff, re.M)
    if not start or not end:
        print("no section 7 followed by a section 8 in this file")
        return 2

    names = []
    for quoted in re.findall(r"`([^`]+)`", handoff[start.start():end.start()]):
        if NAME.fullmatch(quoted) and quoted not in names:
            names.append(quoted)

    def found(name: str) -> bool:
        name = name.lstrip("@").replace("<n>", "")
        if name.endswith("*"):
            return re.search(r"\b" + re.escape(name[:-1]) + r"\w", code) is not None
        return all(re.search(r"(?<![A-Za-z0-9_])" + re.escape(part) + r"(?![A-Za-z0-9_])", code)
                   for part in name.split(".") if part)

    missing = [name for name in names if not found(name)]
    for name in missing:
        print(f"not in the sources: {name}")
    print(f"{len(names)} names in section 7, {len(missing)} not in the sources")
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
