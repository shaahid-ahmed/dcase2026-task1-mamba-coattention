"""python tests/test_exec_script.py  - the constant patch and the option parsing used by every run."""
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bstrep.exec_script import patch_source  # noqa: E402

SRC = """A = 1
def f(x,
      num_epochs=100, lr=0.1,
      y=2):
    pass
if __name__ == "__main__":
    num_epochs = 100
    FOLD_ONLY = None  # comment
    B = 7
    import sys, torch.utils.data as d
    dl = d.DataLoader(list(range(4)), batch_size=2, num_workers=4)
    print(num_epochs, FOLD_ONLY, B, dl.num_workers, sys.argv[1:])
"""
out = patch_source(SRC, {"num_epochs": "3", "FOLD_ONLY": "0"})
assert "      num_epochs=100, lr=0.1," in out, "must not touch function signatures"
assert "    num_epochs = 3" in out and "    FOLD_ONLY = 0" in out and "    B = 7" in out
try:
    patch_source(SRC, {"MISSING": "1"})
    raise AssertionError("missing constant must fail")
except SystemExit:
    pass
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "s.py"
    f.write_text(SRC)
    r = subprocess.run([sys.executable, "-m", "bstrep.exec_script", "--set", "num_epochs=3", "--workers", "0",
                        str(f), "--flag", "x"], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert r.stdout.strip() == "3 None 7 0 ['--flag', 'x']", (r.stdout, r.stderr)
print("exec_script tests passed")
