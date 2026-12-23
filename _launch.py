"""Tiny helper used by the numbered scripts: runs a module from src/ exactly as if you typed `python src/<file> <args>`."""
import os
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def prepare():
    sys.path.insert(0, str(SRC))
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def run(script, *args, base=SRC):
    """Run base/script as __main__ with the given command-line arguments."""
    prepare()
    path = Path(base) / script
    old = sys.argv
    sys.argv = [str(path), *map(str, args)]
    t0 = time.time()
    print(f"\n>>> {path.relative_to(ROOT)} {' '.join(map(str, args))}".rstrip(), flush=True)
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as e:                      # some scripts end with SystemExit("message") on success
        if e.code not in (None, 0) and not isinstance(e.code, str):
            raise
        if isinstance(e.code, str):
            print(e.code)
    finally:
        sys.argv = old
    print(f"<<< done in {time.time() - t0:.0f}s", flush=True)
