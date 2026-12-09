#!/usr/bin/env python3
"""
profile_interpreter.py — shows where the interpreter spends its time on
an Arrow program.

    python tools/profile_interpreter.py PROGRAM.arrow [ARGUMENTS...]
    python tools/profile_interpreter.py compiler.arrow compiler.arrow -o arrow1
                                        (the first compiler of tools/chain.py)

The program runs on the interpreter as usual. Every 10 ms a second
thread looks at the interpreter's stack and notes which Arrow function
is running and which ones called it. At the end it prints, on stderr,
the share of the samples for each function: "running" counts a function
only while its own code runs, "on the stack" also while a function that
it called runs. The second list adds up to more than 100%.

It relies on two names of lang.py: the method Interpreter._eval_call and
its local variable fn, the function being called.
"""

import collections
import importlib.util
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INTERVAL = 0.01
SHOWN = 40


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__.strip())
        return 2
    lang_path = ROOT / "lang.py"
    spec = importlib.util.spec_from_file_location("lang", lang_path)
    lang = importlib.util.module_from_spec(spec)
    sys.modules["lang"] = lang
    sys.argv = [str(lang_path)] + sys.argv[1:]
    spec.loader.exec_module(lang)
    call_code = lang.Interpreter._eval_call.__code__

    running = collections.Counter()
    on_stack = collections.Counter()
    samples = [0]
    done = threading.Event()
    main_thread = threading.main_thread().ident

    def sample() -> None:
        while not done.wait(INTERVAL):
            frame = sys._current_frames().get(main_thread)
            innermost = None
            seen = set()
            while frame is not None:
                if frame.f_code is call_code:
                    name = getattr(frame.f_locals.get("fn"), "name", None)
                    if name is not None:
                        if innermost is None:
                            innermost = name
                        seen.add(name)
                frame = frame.f_back
            samples[0] += 1
            running[innermost or "(top-level code, or the interpreter reading the program)"] += 1
            on_stack.update(seen)

    sampler = threading.Thread(target=sample, daemon=True)
    started = time.time()
    sampler.start()
    try:
        lang.main()
    finally:
        done.set()
        sampler.join()
        total = samples[0] or 1
        err = sys.stderr
        print(f"\n{samples[0]} samples in {time.time() - started:.0f} s", file=err)
        print("running:", file=err)
        for name, count in running.most_common(SHOWN):
            print(f"{100.0 * count / total:6.1f}%  {name}", file=err)
        print("on the stack:", file=err)
        for name, count in on_stack.most_common(SHOWN):
            print(f"{100.0 * count / total:6.1f}%  {name}", file=err)
    return 0


if __name__ == "__main__":
    sys.exit(main())
