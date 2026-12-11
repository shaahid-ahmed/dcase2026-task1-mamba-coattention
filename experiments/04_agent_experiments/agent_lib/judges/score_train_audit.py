"""USER ONLY. Score the blinded training-label audit (S6) and write per-clip training weights.
usage: python score_train_audit.py <run folder> [<second run folder>]   (each holds audit_answers.jsonl; two runs = items split in halves)
Answers: one JSON per line {"item": "T0000", "choice": "A"|"B"|"both"|"neither", "confidence": 1-5, "reason": "..."}

Weight rule (fixed 2026-12-10, before any answers existed), flagged items only; controls are never re-weighted:
  auditor prefers the model's class, confidence 4-5 -> 0.0 ; confidence 1-3 -> 0.5 ; "both" -> 0.5 ; otherwise 1.0.
Writes <run>/train_audit_score_by_user.json and ../gpu_kd/train_audit_weights.json ({sound_id: weight}, only weights < 1)."""
import json, sys, os, collections
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
key = {k["item"]: k for k in json.load(open(os.path.join(R, "audit_key_PRIVATE", "train_audit_key.json")))}
ans = {}
for run in sys.argv[1:]:
    for a in map(json.loads, open(os.path.join(run, "audit_answers.jsonl"))):
        assert a["item"] not in ans, f"item {a['item']} answered twice"
        ans[a["item"]] = a
print(f"answered {len(ans)}/{len(key)}; missing {len(set(key) - set(ans))}")

def verdict(k, a):
    c = a["choice"]
    return c if c in ("both", "neither") else ("dataset_label" if c == k["dataset_label_is"] else "other")

tab = collections.defaultdict(collections.Counter); weights = {}
for it, k in key.items():
    if it not in ans: continue
    v = verdict(k, ans[it]); tab[k["kind"]][v] += 1
    tab[f'{k["kind"]} | annot_conf<=3' if k["annotator_confidence"] <= 3 else f'{k["kind"]} | annot_conf>=4'][v] += 1
    tab[f'{k["kind"]} | heldout_p>=0.8' if k["heldout_prob_other"] >= 0.8 else f'{k["kind"]} | heldout_p<0.8'][v] += 1
    if k["kind"] == "error":
        conf = int(ans[it].get("confidence", 3))
        w = 0.0 if (v == "other" and conf >= 4) else 0.5 if v in ("other", "both") else 1.0
        if w < 1: weights[k["sound_id"]] = w
out = {}
for g in sorted(tab):
    n = sum(tab[g].values()); out[g] = {v: round(tab[g][v] / n, 3) for v in ("dataset_label", "other", "both", "neither")}; out[g]["n"] = n
    print(f"{g:32s} n={n:3d} " + "  ".join(f"{v}={out[g][v]:.2f}" for v in ("dataset_label", "other", "both", "neither")))
e, c = out.get("error", {}), out.get("control", {})
if e and c:
    out["label_noise_estimate"] = round(e["other"] - c["other"], 3); out["ambiguity_excess"] = round(e["both"] - c["both"], 3)
    print(f"\nlabel-noise estimate among flagged training clips = {out['label_noise_estimate']:+.3f}; ambiguity excess = {out['ambiguity_excess']:+.3f}")
out["weights"] = {"zero": sum(w == 0 for w in weights.values()), "half": sum(w == 0.5 for w in weights.values())}
print(f"weights written: {out['weights']['zero']} clips at 0, {out['weights']['half']} at 0.5")
json.dump(out, open(os.path.join(sys.argv[1], "train_audit_score_by_user.json"), "w"), indent=1)
os.makedirs(os.path.join(R, "gpu_kd"), exist_ok=True)
json.dump(weights, open(os.path.join(R, "gpu_kd", "train_audit_weights.json"), "w"), indent=1)
