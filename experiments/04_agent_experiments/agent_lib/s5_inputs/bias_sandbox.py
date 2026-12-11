"""Validation-only sandbox for S5-lite (output-bias edit programs over 15 models). score() counts against the budget;
score_control() and score_shuffled() are free and only for the pre-registered controls.
    sys.path.insert(0, "<LIB>/s5_inputs"); from bias_sandbox import Sandbox
    sb = Sandbox(run, budget=40)
    r = sb.score("/path/to/my_program.py")      # module with GRID and bias(info, theta); see s5lib.py
"""
import os, sys, json, shutil, importlib.util, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from s5lib import Bank, select

def load_program(path, tag):
    spec = importlib.util.spec_from_file_location(f"s5prog_{tag}", path); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "GRID") and hasattr(mod, "bias"), "program needs GRID and bias(info, theta)"
    return mod

class _Shuffled:
    def __init__(self, prog, k):
        self.GRID = prog.GRID; self.prog = prog; self.perm = np.random.default_rng(1000 + k).permutation(23)
    def bias(self, info, theta):
        return np.asarray(self.prog.bias(info, theta))[self.perm]

class Sandbox:
    def __init__(self, run, budget=40):
        self.bank = Bank(os.path.join(HERE, "s5_val.npz"))
        self.class_names, self.top_level = self.bank.names, self.bank.top
        self.run, self.budget, self.used, self.n = run, budget, 0, 0
        run.log("note", {"sandbox": "ready", "budget": budget, "models": len(self.bank.models),
                         "val_baseline_hf": {f"f{f}_{s}": round(v, 3) for (f, s), v in self.bank.base.items()},
                         "val_baseline_mean": float(np.mean(list(self.bank.base.values())))})

    def _score(self, prog):
        th, B, ch, lofo = select(self.bank, prog, list(prog.GRID))
        v = np.array(list(ch.values())); fm = {f: float(np.mean([c for m, c in ch.items() if m[0] == f])) for f in range(5)}
        pc = {}
        for c, n in enumerate(self.class_names):
            d = [((self.bank.val[m] + B[m]).argmax(1)[self.bank.yv[m[0]] == c] == c).mean() - (self.bank.val[m].argmax(1)[self.bank.yv[m[0]] == c] == c).mean() for m in self.bank.models]
            pc[n] = round(100 * float(np.mean(d)), 2)
        return {"theta": th, "val_mean_change": float(v.mean()), "val_se": float(v.std(ddof=1) / np.sqrt(len(v))),
                "models_positive": int((v > 0).sum()), "fold_mean_change": fm,
                "lofo_mean_change": float(np.mean([x["change"] for x in lofo.values()])), "lofo_per_fold": lofo,
                "mean_abs_bias": float(np.mean([np.abs(b).mean() for b in B.values()])),
                "per_class_recall_change": pc}

    def _record(self, path, label):
        self.n += 1; dst = os.path.join(self.run.dir, "programs", f"{self.n:02d}_{label}.py")
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(path, dst); return dst

    def score(self, program_path):
        if self.used >= self.budget:
            self.run.log("error", {"budget_exhausted": True}); raise RuntimeError("budget exhausted")
        self.used += 1; saved = self._record(program_path, f"call{self.used:02d}")
        try: res = self._score(load_program(program_path, f"c{self.used}"))
        except Exception as e: self.run.log("error", {"call": self.used, "program": saved, "error": repr(e)}); raise
        self.run.log("score_call", {"call": self.used, "budget_left": self.budget - self.used, "program": saved, **res})
        return res

    def score_control(self, program_path, label="control"):
        saved = self._record(program_path, label); res = self._score(load_program(program_path, label))
        self.run.log("score_call", {"control": label, "program": saved, **res}); return res

    def score_shuffled(self, program_path, k):
        """Control (b): the same program with its bias vector's class order permuted (fixed permutation k)."""
        res = self._score(_Shuffled(load_program(program_path, f"shuf{k}"), k))
        self.run.log("score_call", {"control": f"shuffle_{k}", "program": program_path, **res}); return res
