"""USER ONLY. Score the agent's FINAL bias program once on test.  usage: python score_s5_test.py <run folder with FINAL_program.py>
theta is re-picked on the 15 VALIDATION sets exactly as the sandbox does; the bias for each model is computed from its
validation logits and training counts only, then added to that model's test logits."""
import os, sys, json, numpy as np
LIB = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(LIB, "s5_inputs"))
from s5lib import Bank, select
from bias_sandbox import load_program
run = sys.argv[1]
prog = load_program(os.path.join(run, "FINAL_program.py"), "final")
bank = Bank(os.path.join(LIB, "s5_inputs", "s5_val.npz"), os.path.join(LIB, "..", "test_PRIVATE", "s5_test.npz"))
th, B, chv, lofo = select(bank, prog, list(prog.GRID))
cht = bank.changes(B, "test")
fm = {f: float(np.mean([c for m, c in cht.items() if m[0] == f])) for f in range(5)}
v = np.array(list(cht.values()))
out = {"theta": th, "val_mean_change": float(np.mean(list(chv.values()))),
       "test_mean_change": float(v.mean()), "test_se": float(v.std(ddof=1) / np.sqrt(len(v))),
       "test_models_positive": int((v > 0).sum()), "test_fold_mean_change": fm,
       "test_per_model": {f"f{f}_{s}": round(c, 3) for (f, s), c in cht.items()},
       "pass": bool(v.mean() > 0 and sum(x > 0 for x in fm.values()) >= 4)}
print(json.dumps(out, indent=1, default=str)); json.dump(out, open(os.path.join(run, "s5_test_score_by_user.json"), "w"), indent=1, default=str)
