#!/usr/bin/env python3
"""
chain.py — builds the native compiler and proves that it compiles itself.

    python tools/chain.py                   the interpreter builds the first compiler (minutes)
    python tools/chain.py --seed ./arrow2   this native compiler builds it instead (seconds)
    python tools/chain.py -o NAME           name of the compiler left in the repository root (arrow2)

Three compilers are built from compiler.arrow: the first by the
interpreter or by the seed, the second by the first, the third by the
second. The second and the third must be the same file, byte for byte.
Both are written under the same name, because a binary holds the name
it was built under.

A seed that is older than a change of the language used by compiler.arrow
cannot compile it; build the first compiler with the interpreter then.

Exit status: 0 when the second and the third are identical, 1 otherwise.
"""

import argparse
import filecmp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""


def build(compiler: list, output: str, what: str) -> None:
    start = time.time()
    proc = subprocess.run(compiler + ["compiler.arrow", "-o", output],
                          cwd=ROOT, capture_output=True, text=True)
    seconds = time.time() - start
    if proc.returncode != 0 or not (ROOT / output).is_file():
        print(f"{what}: failed (exit status {proc.returncode})")
        print((proc.stdout + proc.stderr).rstrip())
        sys.exit(1)
    print(f"{what}: {seconds:.0f} s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="build the native compiler and check that it compiles itself")
    ap.add_argument("--seed", metavar="PATH",
                    help="a native compiler that builds the first compiler instead of the interpreter")
    ap.add_argument("-o", "--output", metavar="NAME", default="arrow2",
                    help="name of the compiler left in the repository root (default: arrow2)")
    args = ap.parse_args()

    first, kept, output = "arrow1" + EXE, "arrow3" + EXE, args.output + EXE
    if args.output in ("arrow1", "arrow3"):
        print("-o: arrow1 and arrow3 are the names this script works with")
        return 1

    if args.seed:
        seed = Path(args.seed).resolve()
        if not seed.is_file():
            print(f"--seed: no such file: {seed}")
            return 1
        build([str(seed)], first, f"first compiler, built by {seed.name}")
    else:
        build([sys.executable, str(ROOT / "lang.py"), "compiler.arrow"], first,
              "first compiler, built by the interpreter")

    build([str(ROOT / first)], output, "second compiler, built by the first")
    shutil.move(ROOT / output, ROOT / kept)
    build([str(ROOT / kept)], output, "third compiler, built by the second")

    if not filecmp.cmp(ROOT / kept, ROOT / output, shallow=False):
        print(f"the second compiler ({kept}) and the third ({output}) differ; both are kept")
        return 1
    (ROOT / first).unlink()
    (ROOT / kept).unlink()
    print(f"the second and the third compiler are identical, byte for byte: {output} is ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
