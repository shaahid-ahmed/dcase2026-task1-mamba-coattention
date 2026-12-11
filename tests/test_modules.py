"""python tests/test_modules.py  - every bstrep module imports and exposes what the CLI calls."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bstrep.__main__  # noqa: E402,F401
from bstrep import checks, collect, fetch, layout, profile, runs  # noqa: E402,F401

need = {layout: ["link", "link_dataset", "link_all", "unlink_all"],
        fetch: ["clone_repos", "install_deps", "get_dataset", "get_llm_cache", "get_checkpoints", "download"],
        runs: ["run_baseline", "run_kucukoglu", "run_cpjku", "estimate_cpjku_hours", "set_aside_author_outputs"],
        checks: ["run"], profile: ["detect"], collect: ["collect"]}
for mod, names in need.items():
    missing = [n for n in names if not hasattr(mod, n)]
    assert not missing, f"{mod.__name__} lacks {missing}"
print("module tests passed")
