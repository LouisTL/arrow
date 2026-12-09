#!/usr/bin/env python3
"""
run_tests.py — runs every .arrow file in examples/ and checks it against
the annotations in the file.

Annotations (anywhere in the file, as `// ...` comments):

    // EXPECT: ok | type_fail | scope_fail | parse_fail | check_fail | runtime_fail
    //OUT: <a line of expected stdout>        (zero or more, in source order)
    //ERR: <text required in the diagnostic>  (zero or more)
    //EXIT: <n>                               (at most one; ok and runtime_fail only)

What each EXPECT asks for:

  ok          (or no annotation)
              the interpreter succeeds; the program compiles and its binary
              succeeds. With //OUT: lines, both outputs must equal them.
              Without, the two outputs are only compared with each other
              ("weak" in the report: they agree, and nothing says that they
              are right). //EXIT: <n> replaces the expected exit status 0
              with n (0-255) on both hosts, for a program that ends with
              exit(5).

  type_fail   the compiler reports "type error" and aborts.
  scope_fail  the compiler reports "scope error" and aborts.
  parse_fail  the compiler reports "parse error" and aborts.
  check_fail  the interpreter and the compiler both abort before the
              program runs.

  runtime_fail
              the program compiles; then the interpreter and the binary
              both exit 1 with the same output, byte for byte. //OUT: lines
              are what is printed before the error (matched as a prefix);
              //ERR: lines are texts required in the output (the error
              message). //EXIT: <n> replaces the expected status 1 with n
              (1-255).

  In every *_fail category each //ERR: text must appear in the compiler's
  diagnostics (its stdout), and for check_fail in the interpreter's output
  too.

Which compiler compiles the tests:

    python run_tests.py
        compiler.arrow hosted by the interpreter
    python run_tests.py --compiler ./arrow2
        this native compiler instead, which takes a quarter of the time
    python run_tests.py --native-compiler ./arrow2
        both, compared on every test: the same .ll for a program that
        compiles, the same diagnostics for one that does not, the same
        output and exit status when the binaries run

    python run_tests.py pattern     only the examples whose name contains pattern

tools/chain.py builds a native compiler. A test that reads input runs on
the interpreter only. Run from the repository root (the lookup of std/
next to the compiler and file_exists_ok both assume it).

Exit status: 0 if every test passes, 1 otherwise.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent.resolve()
EXAMPLES = HERE / "examples"
LANG = HERE / "lang.py"
COMPILER = HERE / "compiler.arrow"

# Set by --native-compiler: a native compiler that compiles every test as
# well as the compiler hosted by the interpreter, to compare the two.
NATIVE_COMPILER = None

# Set by --compiler: a native compiler that compiles every test instead of
# the compiler hosted by the interpreter.
ONLY_COMPILER = None

INTERACTIVE_KEYWORDS = ["input("]


def parse_header(src: str) -> dict:
    """Pull EXPECT / OUT / ERR / EXIT annotations out of the source.
    Annotations can live anywhere in the file as `//` comments; we just
    scan every line. Returns a dict with `expect`, `output`, `contains`,
    `exit` (None when absent) and `header_error` (None when the header is
    well formed)."""
    expect = None
    out_lines = []
    contains = []
    exit_status = None
    header_error = None
    for line in src.splitlines():
        s = line.lstrip()
        if not s.startswith("//"):
            continue
        m = re.match(r"//\s*EXPECT:\s*(\S+)", s)
        if m:
            expect = m.group(1)
            continue
        m = re.match(r"//\s*EXIT:\s*(.*?)\s*$", s)
        if m:
            value = m.group(1)
            if exit_status is not None:
                header_error = "more than one //EXIT: line"
            elif not re.fullmatch(r"\d{1,3}", value) or int(value) > 255:
                header_error = f"//EXIT: wants an integer 0-255, got {value!r}"
            else:
                exit_status = int(value)
            continue
        if s.startswith("//OUT:"):
            content = s[len("//OUT:"):]
            if content.startswith(" "):
                content = content[1:]
            out_lines.append(content)
            continue
        if s.startswith("//ERR:"):
            contains.append(s[len("//ERR:"):].strip())
            continue
    output = ("\n".join(out_lines) + "\n") if out_lines else None
    return {"expect": expect, "output": output, "contains": contains,
            "exit": exit_status, "header_error": header_error}


def run_interp(example: Path) -> tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, str(LANG), str(example)],
        capture_output=True, text=True, timeout=60,
    )
    return proc.returncode, proc.stdout, proc.stderr


def compile_cmd(compiler: list, example: Path, exe: Path, keep_ll: bool) -> list:
    """Every compiler takes the same arguments: <input> -o <exe> [--keep-ll]."""
    cmd = compiler + [str(example), "-o", str(exe)]
    if keep_ll:
        cmd.append("--keep-ll")
    return cmd


def hosted_cmd(example: Path, exe: Path, keep_ll: bool) -> list:
    """compiler.arrow run by the interpreter."""
    return compile_cmd([sys.executable, str(LANG), str(COMPILER)],
                       example, exe, keep_ll)


def first_cmd(example: Path, exe: Path, keep_ll: bool) -> list:
    """The compiler that every test goes through: the one given with
    --compiler, else the compiler hosted by the interpreter."""
    if ONLY_COMPILER is not None:
        return compile_cmd([str(ONLY_COMPILER)], example, exe, keep_ll)
    return hosted_cmd(example, exe, keep_ll)


def native_cmd(example: Path, exe: Path, keep_ll: bool) -> list:
    """The --native-compiler binary, which is compared with first_cmd's."""
    return compile_cmd([str(NATIVE_COMPILER)], example, exe, keep_ll)


def run_compile_only(example: Path, cmd_builder=first_cmd) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "a.exe"
        proc = subprocess.run(
            cmd_builder(example, exe, False),
            capture_output=True, text=True, timeout=180,
        )
        return proc.returncode, proc.stdout, proc.stderr


def run_compile_and_native(example: Path, cmd_builder=first_cmd,
                           keep_ll: bool = False):
    """Compile with the given command, then run the binary it produced.
    Returns (rc, stdout, stderr, compile_stdout, ll_bytes); ll_bytes is
    the .ll that the compiler kept when keep_ll (-o a.exe gives a.ll),
    else None."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        exe = tmp / "a.exe"
        compile_proc = subprocess.run(
            cmd_builder(example, exe, keep_ll),
            capture_output=True, text=True, timeout=180,
        )
        ll = tmp / "a.ll"
        ll_bytes = ll.read_bytes() if (keep_ll and ll.exists()) else None
        if compile_proc.returncode != 0:
            return (compile_proc.returncode, compile_proc.stdout,
                    compile_proc.stderr or "(compile failed)",
                    compile_proc.stdout, ll_bytes)
        real_exe = exe if exe.exists() else tmp / "a"
        if not real_exe.exists():
            exes = (list(tmp.glob("*.exe"))
                    or [p for p in tmp.glob("a*") if p.suffix != ".ll"])
            real_exe = exes[0] if exes else exe
        if not real_exe.exists():
            return (99, compile_proc.stdout,
                    f"(no output binary; compile output: {compile_proc.stdout})",
                    compile_proc.stdout, ll_bytes)
        run_proc = subprocess.run(
            [str(real_exe)], capture_output=True, text=True, timeout=60,
        )
        return (run_proc.returncode, run_proc.stdout, run_proc.stderr,
                compile_proc.stdout, ll_bytes)


def sources_newer_than(binary: Path) -> list:
    """The compiler's source files that were changed after binary was built."""
    built = binary.stat().st_mtime
    sources = [COMPILER] + sorted((HERE / "compiler").glob("*.arrow"))
    return [s.name for s in sources if s.stat().st_mtime > built]


def is_interactive(example: Path) -> bool:
    src = example.read_text(errors="replace")
    return any(kw in src for kw in INTERACTIVE_KEYWORDS)


# ─────────────────────────────────────────────────────────────────────
#  Dispatchers per EXPECT category
# ─────────────────────────────────────────────────────────────────────

def check_check_fail(example: Path, header: dict, verbose: bool):
    """Both hosts must reject at check time: nonzero exit, every //ERR:
    substring present, and the abort line, in each host's output."""
    try:
        ic, iout, ierr = run_interp(example)
    except subprocess.TimeoutExpired:
        return ("TIMEOUT (interp)", "")
    itext = iout + ierr
    if ic == 0:
        return ("UNEXPECTED (check)", "interp accepted a program both hosts must reject")
    if "Compilation aborted" not in itext:
        return ("UNEXPECTED (check)", "interp didn't abort at check time: "
                f"{itext.strip().splitlines()[-3:]}")
    missing = [c for c in header["contains"] if c not in itext]
    if missing:
        return ("CONTAINS missing (interp)", f"required substrings absent: {missing}")
    try:
        rc, stdout, stderr = run_compile_only(example)
    except subprocess.TimeoutExpired:
        return ("TIMEOUT (compile)", "")
    ntext = stdout + stderr
    if "Compilation aborted" not in ntext:
        return ("UNEXPECTED (check)", "compiler didn't abort: "
                f"{ntext.strip().splitlines()[-3:]}")
    missing = [c for c in header["contains"] if c not in ntext]
    if missing:
        return ("CONTAINS missing (native)", f"required substrings absent: {missing}")
    if NATIVE_COMPILER is not None:
        try:
            rc2, stdout2, stderr2 = run_compile_only(example, native_cmd)
        except subprocess.TimeoutExpired:
            return ("TIMEOUT (nc-compile)", "")
        if stdout2 != stdout:
            return ("MISMATCH (nc diag != hosted)", brief_diff(stdout, stdout2))
    return ("check fail", "")


def check_ok(example: Path, header: dict, verbose: bool):
    want = header["exit"] if header["exit"] is not None else 0
    try:
        ic, iout, ierr = run_interp(example)
    except subprocess.TimeoutExpired:
        return ("TIMEOUT (interp)", "")
    if ic != want:
        last = (ierr or iout).strip().splitlines()
        return ("interp ERROR", f"rc={ic} (want {want}) " + (last[-1] if last else ""))

    if is_interactive(example):
        return ("skipped (interactive)", "")

    keep = NATIVE_COMPILER is not None
    try:
        nc, nout, nerr, _, oll = run_compile_and_native(
            example, first_cmd, keep)
    except subprocess.TimeoutExpired:
        return ("TIMEOUT (native)", "")
    if nc != want:
        last = (nerr or nout).strip().splitlines()
        return ("native ERROR", f"rc={nc} (want {want}) " + (last[-1] if last else ""))

    if NATIVE_COMPILER is not None:
        try:
            c2, out2, err2, _, nll = run_compile_and_native(
                example, native_cmd, True)
        except subprocess.TimeoutExpired:
            return ("TIMEOUT (nc-native)", "")
        if c2 != want:
            last = (err2 or out2).strip().splitlines()
            return ("nc-native ERROR", f"rc={c2} (want {want}) " + (last[-1] if last else ""))
        if oll != nll:
            return ("MISMATCH (.ll hosted != nc)", ll_diff_note(oll, nll))
        if out2 != nout:
            return ("MISMATCH (nc-native != native)",
                    f"native:{nout!r} vs nc:{out2!r}")

    expected = header["output"]
    if expected is not None:
        if iout != expected:
            return ("MISMATCH (interp != OUT)", brief_diff(expected, iout))
        if nout != expected:
            return ("MISMATCH (native != OUT)", brief_diff(expected, nout))
        return ("ok", "")
    if iout != nout:
        return ("MISMATCH (interp != native)", f"interp:{iout!r} vs native:{nout!r}")
    return ("weak (no //OUT:)", "")


def check_fail(example: Path, header: dict, error_kind: str, verbose: bool):
    try:
        rc, stdout, stderr = run_compile_only(example)
    except subprocess.TimeoutExpired:
        return ("TIMEOUT (compile)", "")
    marker = f"{error_kind} error"
    if marker not in stdout:
        return (f"UNEXPECTED ({error_kind})",
                f"compiler output didn't mention {marker!r}: "
                f"{stdout.strip().splitlines()[-3:]}")
    if "Compilation aborted" not in stdout:
        return (f"UNEXPECTED ({error_kind})",
                f"compiler didn't abort: {stdout.strip().splitlines()[-3:]}")
    missing = [c for c in header["contains"] if c not in stdout]
    if missing:
        return ("CONTAINS missing", f"required substrings absent: {missing}")
    if NATIVE_COMPILER is not None:
        try:
            rc2, stdout2, stderr2 = run_compile_only(example, native_cmd)
        except subprocess.TimeoutExpired:
            return ("TIMEOUT (nc-compile)", "")
        if stdout2 != stdout:
            return ("MISMATCH (nc diag != hosted)", brief_diff(stdout, stdout2))
    return (f"{error_kind} fail", "")


def check_runtime_fail(example: Path, header: dict, verbose: bool):
    """Compiles, then stops with a runtime error: the interpreter and the
    binary must both exit 1 (or with the //EXIT: status) with the same
    output, byte for byte: what was printed before the error, then the
    error line."""
    want = header["exit"] if header["exit"] is not None else 1
    try:
        ic, iout, ierr = run_interp(example)
    except subprocess.TimeoutExpired:
        return ("TIMEOUT (interp)", "")
    if ic == 0:
        return ("UNEXPECTED (interp ran clean)", "")
    keep = NATIVE_COMPILER is not None
    try:
        nc, nout, nerr, compile_out, oll = run_compile_and_native(
            example, first_cmd, keep)
    except subprocess.TimeoutExpired:
        return ("TIMEOUT (native)", "")
    if "Compilation aborted" in compile_out:
        last = compile_out.strip().splitlines()
        return ("UNEXPECTED (compile failed)", last[-1] if last else "")
    if nc == 0:
        return ("UNEXPECTED (native ran clean)", "")
    if ic != want or nc != want:
        return ("BAD EXIT CODE", f"interp rc={ic}, native rc={nc} (want {want})")
    if iout != nout:
        return ("MISMATCH (interp != native)",
                f"interp:{iout!r} vs native:{nout!r}")
    expected = header["output"]
    if expected is not None and not iout.startswith(expected):
        return ("MISMATCH (OUT before the error)", brief_diff(expected, iout))
    missing = [c for c in header["contains"] if c not in iout]
    if missing:
        return ("CONTAINS missing", f"required substrings absent: {missing}")
    if NATIVE_COMPILER is not None:
        try:
            c2, out2, err2, compile_out2, nll = run_compile_and_native(
                example, native_cmd, True)
        except subprocess.TimeoutExpired:
            return ("TIMEOUT (nc-native)", "")
        if "Compilation aborted" in compile_out2:
            last = compile_out2.strip().splitlines()
            return ("UNEXPECTED (nc compile failed)", last[-1] if last else "")
        if oll != nll:
            return ("MISMATCH (.ll hosted != nc)", ll_diff_note(oll, nll))
        if c2 != want:
            return ("BAD EXIT CODE (nc)", f"nc rc={c2} (want {want})")
        if out2 != iout:
            return ("MISMATCH (nc-native != interp)",
                    f"interp:{iout!r} vs nc:{out2!r}")
    return ("runtime fail", "")


def ll_diff_note(a, b) -> str:
    """Say where the .ll of the compiler hosted by the interpreter (a)
    and the .ll of the native compiler (b) differ."""
    if a is None or b is None:
        return (f"missing .ll (hosted={'present' if a is not None else 'absent'}, "
                f"nc={'present' if b is not None else 'absent'})")
    n = min(len(a), len(b))
    off = next((i for i in range(n) if a[i] != b[i]), n)
    return f"first diff at byte {off} (sizes {len(a)} vs {len(b)})"


def brief_diff(expected: str, actual: str, max_lines: int = 4) -> str:
    el, al = expected.splitlines(), actual.splitlines()
    n = max(len(el), len(al))
    diffs = []
    for i in range(n):
        e = el[i] if i < len(el) else "<EOF>"
        a = al[i] if i < len(al) else "<EOF>"
        if e != a:
            diffs.append(f"line {i+1}: want {e!r} got {a!r}")
            if len(diffs) >= max_lines:
                break
    return "; ".join(diffs) if diffs else f"length differs ({len(el)} vs {len(al)})"


CATEGORY_DISPATCH = {
    "ok":          lambda ex, h, v: check_ok(ex, h, v),
    "check_fail":  check_check_fail,
    "type_fail":   lambda ex, h, v: check_fail(ex, h, "type", v),
    "scope_fail":  lambda ex, h, v: check_fail(ex, h, "scope", v),
    "parse_fail":  lambda ex, h, v: check_fail(ex, h, "parse", v),
    "runtime_fail": lambda ex, h, v: check_runtime_fail(ex, h, v),
}

PASS_STATUSES = {
    "ok", "type fail", "scope fail", "parse fail", "runtime fail",
    "check fail", "skipped (interactive)", "weak (no //OUT:)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="",
                    help="substring filter for example filenames")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="accepted and ignored")
    ap.add_argument("--compiler", metavar="PATH", default=None,
                    help="compile every test with this native compiler "
                         "instead of the compiler hosted by the interpreter")
    ap.add_argument("--native-compiler", metavar="PATH", default=None,
                    help="compile every test with this native compiler as "
                         "well, and compare its .ll, its diagnostics and the "
                         "output of its binaries with those of the compiler "
                         "hosted by the interpreter")
    args = ap.parse_args()

    global NATIVE_COMPILER, ONLY_COMPILER
    if args.compiler and args.native_compiler:
        print("--compiler and --native-compiler exclude each other")
        return 1
    for option, given in (("--compiler", args.compiler),
                          ("--native-compiler", args.native_compiler)):
        if not given:
            continue
        p = Path(given).resolve()
        if not p.is_file() or not os.access(p, os.X_OK):
            print(f"{option}: not an executable file: {p}")
            return 1
        newer = sources_newer_than(p)
        if newer:
            print(f"note: {p.name} is older than {', '.join(newer)}: "
                  "it may not be the compiler of this tree")
        if option == "--compiler":
            ONLY_COMPILER = p
            print(f"tests compiled by {p} only")
        else:
            NATIVE_COMPILER = p
            print(f"additive native-compiler mode: {p}")

    examples = sorted([p for p in EXAMPLES.glob("*.arrow")
                       if args.pattern in p.name])
    if not examples:
        print(f"no examples matching {args.pattern!r}")
        return 1

    results = []
    for ex in examples:
        src = ex.read_text(errors="replace")
        header = parse_header(src)
        expect = header["expect"] or "ok"
        dispatch = CATEGORY_DISPATCH.get(expect)
        if dispatch is None:
            results.append((ex.name, f"UNKNOWN EXPECT: {expect}", ""))
            continue
        if header["header_error"] is None and header["exit"] is not None:
            if expect not in ("ok", "runtime_fail"):
                header["header_error"] = f"//EXIT: does not apply to {expect}"
            elif expect == "runtime_fail" and header["exit"] == 0:
                header["header_error"] = "//EXIT: 0 contradicts runtime_fail"
        if header["header_error"] is not None:
            results.append((ex.name, "BAD HEADER", header["header_error"]))
            continue
        status, note = dispatch(ex, header, args.verbose)
        results.append((ex.name, status, note))

    passed = failed = weak = 0
    for name, status, note in results:
        ok = status in PASS_STATUSES
        mark = "OK " if ok else "!! "
        if ok:
            passed += 1
            if status == "weak (no //OUT:)":
                weak += 1
        else:
            failed += 1
        line = f"{mark}{name:32s}  {status}"
        if note:
            line += f"   {note}"
        print(line)

    summary = f"\n{passed} passed, {failed} failed"
    if weak:
        summary += f" ({weak} weak — no //OUT: block, only cross-checked interp vs native)"
    print(summary)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
