#!/usr/bin/env python3
"""
compare_compilers.py — runs two native compilers over every example and
over compiler.arrow, and compares what they print and the .ll they write.

    python tools/compare_compilers.py ./arrow_before ./arrow_after
    python tools/compare_compilers.py ./arrow_before ./arrow_after --keep DIR

For a change that should not alter the generated code (code moved, code
removed because it does nothing), build a compiler before the change and
one after it and compare them. To learn whether a rule of the language is
pinned by a test, build a compiler without the rule: no difference means
that no test depends on it.

clang is left out: a stand-in that does nothing is put first in PATH, so
a comparison takes seconds. Both compilers are copied into the repository
root for the run, because a compiler looks for std/ next to itself.
--keep DIR keeps what each compiler printed and wrote, under DIR/a and
DIR/b.

Exit status: 0 when nothing differs, 1 otherwise.
"""

import argparse
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""


def write_clang_stand_in(directory: Path) -> None:
    script = directory / "clang"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    (directory / "clang.bat").write_text("@exit /b 0\n")


def compile_with(compiler: Path, source: Path, out_dir: Path, env: dict):
    """Returns (exit status, what the compiler printed, the .ll it wrote or None)."""
    exe = out_dir / ("out" + EXE)
    ll = out_dir / "out.ll"
    if ll.exists():
        ll.unlink()
    proc = subprocess.run([str(compiler), str(source), "-o", str(exe), "--keep-ll"],
                          cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, errors="replace", timeout=300)
    printed = (proc.stdout + proc.stderr).replace(str(out_dir) + os.sep, "")
    return proc.returncode, printed, ll.read_bytes() if ll.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser(description="compare what two native compilers print and write")
    ap.add_argument("before", help="a native compiler")
    ap.add_argument("after", help="another native compiler")
    ap.add_argument("--keep", metavar="DIR", help="keep what each compiler printed and wrote in DIR")
    args = ap.parse_args()

    sources = sorted((ROOT / "examples").glob("*.arrow")) + [ROOT / "compiler.arrow"]
    copies = [ROOT / ("arrow8" + EXE), ROOT / ("arrow9" + EXE)]
    for given, copy in zip((args.before, args.after), copies):
        if not Path(given).is_file():
            print(f"no such file: {given}")
            return 1
        if copy.exists():
            print(f"{copy.name} is in the way: this script copies the two compilers to arrow8 and arrow9")
            return 1

    different = 0
    wrote_ll = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_clang_stand_in(tmp)
        env = dict(os.environ, PATH=str(tmp) + os.pathsep + os.environ.get("PATH", ""))
        out_dirs = [tmp / "a", tmp / "b"]
        for d in out_dirs:
            d.mkdir()
        keep = Path(args.keep).resolve() if args.keep else None
        try:
            for given, copy in zip((args.before, args.after), copies):
                shutil.copy2(given, copy)
            for source in sources:
                results = [compile_with(copy, source, d, env) for copy, d in zip(copies, out_dirs)]
                (rc_a, text_a, ll_a), (rc_b, text_b, ll_b) = results
                if ll_a is not None or ll_b is not None:
                    wrote_ll += 1
                what = [name for name, same in (("exit status", rc_a == rc_b),
                                                ("what it prints", text_a == text_b),
                                                (".ll", ll_a == ll_b)) if not same]
                if what:
                    different += 1
                    print(f"DIFFERENT ({', '.join(what)}): {source.relative_to(ROOT)}")
                if keep:
                    for side, (rc, text, ll) in zip("ab", results):
                        side_dir = keep / side
                        side_dir.mkdir(parents=True, exist_ok=True)
                        (side_dir / (source.stem + ".txt")).write_text(f"{text}exit status {rc}\n")
                        if ll is not None:
                            (side_dir / (source.stem + ".ll")).write_bytes(ll)
        finally:
            for copy in copies:
                if copy.exists():
                    copy.unlink()

    print(f"{len(sources)} sources, {wrote_ll} of them compiled to a .ll: "
          + ("nothing differs" if different == 0 else f"{different} differ"))
    return 0 if different == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
