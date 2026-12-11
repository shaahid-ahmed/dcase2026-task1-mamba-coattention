# One scored step: python3 step.py <program.py> "<hypothesis text>"
# Logs hypothesis -> saves artifact -> score() -> logs judgment -> applies the keep rule -> logs decision.
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmd import call, log, art, summ
BEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.json")
prog, hyp = sys.argv[1], sys.argv[2]
name = os.path.basename(prog)
best = json.load(open(BEST)) if os.path.exists(BEST) else {"program": "match_pred_freq (call 1)", "lofo": 0.24399}
log("hypothesis", {"program": name, "hypothesis": hyp, "best_so_far": best})
art(f"my_programs/{name}", prog)
r = call({"op": "score", "path": prog})
if not r["ok"]:
    log("judgment", {"program": name, "failed_call": True, "error": r["error"]}); sys.exit(1)
summ(r); res = r["result"]
lofo = res["lofo_mean_change"]; folds = {k: v["change"] for k, v in res["lofo_per_fold"].items()}
npos = sum(v > 0 for v in folds.values())
log("judgment", {"program": name, "lofo": lofo, "lofo_folds_positive": npos, "val_in_sample": res["val_mean_change"],
                 "theta": res["theta"], "vs_best_lofo": lofo - best["lofo"]})
keep = (lofo > best["lofo"]) and (npos >= 4)
if keep:
    best = {"program": name, "path": prog, "lofo": lofo, "folds_pos": npos}; json.dump(best, open(BEST, "w"))
log("decision", {"program": name, "decision": "keep" if keep else "revert",
                 "rule": "keep iff lofo > best_so_far AND lofo>0 on >=4/5 folds", "best_so_far": best})
print("DECISION:", "KEEP" if keep else "REVERT", "| best:", best)
