"""Validation-only sandbox for Step 3. The agent may call score() at most BUDGET times; score_control() is free.
    from side_path_sandbox import Sandbox
    sb = Sandbox(run, budget=40, use_meta=True)   # run = agentlog Run
    r = sb.score(class_texts)                     # list of 23 (string or list of strings), class order = sb.class_names
"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from s3lib import tune, evaluate
from embed_texts import embed
class Sandbox:
    def __init__(self, run, budget=40, use_meta=True):
        z = np.load(os.path.join(HERE, "features_val.npz"), allow_pickle=False)
        self.D = {k: z[k] for k in z.files}; self.D["seeds"] = [int(s) for s in z["seeds"]]
        self.class_names = [str(n) for n in z["class_names"]]
        self.run, self.budget, self.used, self.use_meta = run, budget, 0, use_meta
        base = evaluate(self.D, np.ones((23, 512), np.float32), 0.0, 0.0, "val")
        self.base = {s: {k: v[k] for k in ("hf", "acc")} for s, v in base.items()}
        run.log("note", {"sandbox": "ready", "budget": budget, "use_meta": use_meta, "val_baseline": self.base})
    def _score(self, class_texts):
        assert len(class_texts) == 23, "need 23 class entries"
        Tc = embed(class_texts); m, a, b, r = tune(self.D, Tc, self.use_meta)
        res = {"alpha": a, "beta": b, "val_mean_hf": m,
               "val_hf_per_seed": {s: v["hf"] for s, v in r.items()}, "val_acc_per_seed": {s: v["acc"] for s, v in r.items()},
               "val_hf_change_per_seed": {s: v["hf"] - self.base[s]["hf"] for s, v in r.items()}}
        y = self.D["y_val"]; pc = {}
        for c, n in enumerate(self.class_names):
            idx = y == c; pc[n] = round(float(np.mean([(v["pred"][idx] == c).mean() - (self.D[f"L_val_{s}"][idx].argmax(1) == c).mean() for s, v in r.items()]) * 100), 2)
        res["per_class_recall_change"] = pc
        return res, Tc
    def score(self, class_texts):
        if self.used >= self.budget:
            self.run.log("error", {"budget_exhausted": True}); raise RuntimeError("budget exhausted")
        self.used += 1
        try: res, Tc = self._score(class_texts)
        except Exception as e: self.run.log("error", {"call": self.used, "error": repr(e)}); raise
        self.run.log("score_call", {"call": self.used, "budget_left": self.budget - self.used, "texts": class_texts, **res})
        return res
    def score_control(self, class_texts, label="control"):
        res, _ = self._score(class_texts); self.run.log("score_call", {"control": label, "texts": class_texts, **res}); return res
