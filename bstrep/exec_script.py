"""Run one of the original repo scripts unchanged, with three optional tweaks.

    python -m bstrep.exec_script [--set NAME=VALUE ...] [--workers N] [--fork] <script.py> [script args]

--set NAME=VALUE  replace the first assignment `NAME = ...` (any indentation) before running,
                  e.g. --set NUM_EPOCHS=1 --set FOLD_ONLY=0. Fails loudly if it is not found,
                  so a renamed constant can never be silently ignored.
--workers N       force DataLoader(num_workers=N). The HATR scripts use 4 workers on CPU,
                  which on macOS re-spawns processes every epoch; 0 is much faster for
                  embedding-sized inputs and gives identical results.
--fork            use the fork start method (macOS defaults to spawn).
--replace-json    [[old, new], ...] exact text replacements (each must match once); used only by the
                  CPU test suite to get past Kucukoglu's "GPU required" guard.
The working directory is left as is (run from the repo root, as the authors do).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import re
import sys
from pathlib import Path


def patch_source(src: str, sets: dict[str, str]) -> str:
    for name, value in sets.items():
        pat = re.compile(rf"^(\s*){re.escape(name)}\s*=(?!=)[^,()\n]*(#[^\n]*)?$", re.M)   # a whole-line assignment
        if not pat.search(src):
            raise SystemExit(f"[exec_script] assignment {name} = ... not found in script; refusing to run")
        src = pat.sub(lambda m: f"{m.group(1)}{name} = {value}", src, count=1)
    return src


def force_workers(n: int) -> None:
    import torch.utils.data as tud
    orig = tud.DataLoader.__init__

    def init(self, *a, **kw):
        a = list(a)              # (dataset, batch_size, shuffle, sampler, batch_sampler, num_workers, ...)
        if len(a) > 5:
            a[5] = n
        else:
            kw["num_workers"] = n
        if n == 0:
            kw.pop("persistent_workers", None)
            kw.pop("prefetch_factor", None)
        return orig(self, *a, **kw)

    tud.DataLoader.__init__ = init


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--fork", action="store_true")
    ap.add_argument("--replace-json", default=None)
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    path = Path(a.script).resolve()
    sets = dict(s.split("=", 1) for s in a.set)
    if a.fork and sys.platform == "darwin":
        mp.set_start_method("fork", force=True)
    if a.workers is not None:
        force_workers(a.workers)
    src = patch_source(path.read_text(), sets)
    if a.replace_json:
        import json
        for old, new in json.loads(a.replace_json):
            if src.count(old) != 1:
                raise SystemExit(f"[exec_script] replacement text found {src.count(old)} times: {old[:60]!r}")
            src = src.replace(old, new)
    sys.path.insert(0, str(path.parent))
    sys.argv = [str(path)] + list(a.args)
    code = compile(src, str(path), "exec")
    g = {"__name__": "__main__", "__file__": str(path), "__builtins__": __builtins__}
    exec(code, g)


if __name__ == "__main__":
    main()
