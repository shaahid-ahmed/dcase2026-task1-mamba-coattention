"""USER ONLY. Stacking test (README section 13): apply a fixed S5 bias program to the distilled students and score once on test.
usage: python score_s5_stack_test.py <arm: kd3 or kd> <run folder with FINAL_program.py> [<more run folders>]
theta is re-picked on the students' 15 VALIDATION sets exactly as the sandbox does (bias from each student's own validation
logits and training counts), then added to that student's test logits.
Reports, per program: change vs the student (pre-declared rule: mean > 0 and at least 4 of 5 fold means > 0), and the
student + bias vs the plain baseline (same fold and seed)."""
import os, sys, json, numpy as np
LIB = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(LIB, "s5_inputs"))
from s5lib import Bank, select, hf
from bias_sandbox import load_program
arm = sys.argv[1]; assert arm in ("kd", "kd3")
P = lambda *a: os.path.join(LIB, *a)
stud = Bank(P("s5_inputs", f"s5_val_{arm}.npz"), P("..", "test_PRIVATE", f"s5_test_{arm}.npz"))
base = Bank(P("s5_inputs", "s5_val.npz"), P("..", "test_PRIVATE", "s5_test.npz"))
assert stud.models == base.models
t_hf = lambda bank, m, B=None: hf(bank.yt[m[0]], (bank.test[m] + (0 if B is None else B[m])).argmax(1), bank.C)
student_vs_base = {m: t_hf(stud, m) - t_hf(base, m) for m in stud.models}
print(f"[{arm}] student vs baseline, test (no bias): mean {np.mean(list(student_vs_base.values())):+.3f}")
results = {"arm": arm, "student_vs_base_mean": float(np.mean(list(student_vs_base.values())))}
for run in sys.argv[2:]:
    prog = load_program(os.path.join(run, "FINAL_program.py"), "final")
    th, B, chv, lofo = select(stud, prog, list(prog.GRID))
    cht = stud.changes(B, "test")
    fm = {f: float(np.mean([c for m, c in cht.items() if m[0] == f])) for f in range(5)}
    v = np.array(list(cht.values()))
    tot = np.array([t_hf(stud, m, B) - t_hf(base, m) for m in stud.models])
    out = {"program": run, "theta": th, "val_mean_change": float(np.mean(list(chv.values()))),
           "val_lofo_mean_change": float(np.mean([x["change"] for x in lofo.values()])),
           "test_change_vs_student": float(v.mean()), "test_se": float(v.std(ddof=1) / np.sqrt(len(v))),
           "test_models_positive": int((v > 0).sum()), "test_fold_mean_change": fm,
           "pass": bool(v.mean() > 0 and sum(x > 0 for x in fm.values()) >= 4),
           "student_plus_bias_vs_baseline": float(tot.mean()), "student_plus_bias_vs_baseline_se": float(tot.std(ddof=1) / np.sqrt(len(tot))),
           "student_plus_bias_vs_baseline_positive": int((tot > 0).sum()),
           "test_per_model_vs_student": {f"f{f}_{s}": round(c, 3) for (f, s), c in cht.items()}}
    results[os.path.basename(os.path.normpath(run))] = out
    print(json.dumps({k: x for k, x in out.items() if k != "test_per_model_vs_student"}, indent=1, default=str))
os.makedirs(P("runs", "s5_stack"), exist_ok=True)
json.dump(results, open(P("runs", "s5_stack", f"s5_stack_{arm}_score_by_user.json"), "w"), indent=1, default=str)
