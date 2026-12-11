"""Score the blinded audit. Run by the USER, not the agent.
usage: python score_audit.py <run folder containing audit_answers.jsonl>
Answers: one JSON per line {"item": "Q0000", "choice": "A"|"B"|"both"|"neither", "confidence": 1-5, "reason": "..."}"""
import json, sys, os, collections
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
key = {k["item"]: k for k in json.load(open(os.path.join(R, "audit_key_PRIVATE", "audit_key.json")))}
ans = {a["item"]: a for a in map(json.loads, open(os.path.join(sys.argv[1], "audit_answers.jsonl")))}
miss = sorted(set(key) - set(ans)); print(f"answered {len(ans)}/{len(key)}; missing {len(miss)}")
def verdict(k, a):
    c = a["choice"]
    if c in ("both", "neither"): return c
    return "dataset_label" if c == k["dataset_label_is"] else "other"   # other = model prediction (errors) or runner-up (controls)
tab = collections.defaultdict(collections.Counter)
for it, k in key.items():
    if it not in ans: continue
    v = verdict(k, ans[it]); tab[k["kind"]][v] += 1
    tab[f'{k["kind"]} | annot_conf<=3' if k["annotator_confidence"] <= 3 else f'{k["kind"]} | annot_conf>=4'][v] += 1
    tab[f'{k["kind"]} | multi_window' if k["multi_window"] else f'{k["kind"]} | single_window'][v] += 1
out = {}
for g in sorted(tab):
    n = sum(tab[g].values()); out[g] = {v: round(tab[g][v] / n, 3) for v in ("dataset_label", "other", "both", "neither")}; out[g]["n"] = n
    print(f"{g:32s} n={n:3d} " + "  ".join(f"{v}={out[g][v]:.2f}" for v in ("dataset_label", "other", "both", "neither")))
e, c = out.get("error", {}), out.get("control", {})
if e and c:
    est = e["other"] - c["other"]
    print(f"\nlabel-noise estimate among stable errors = P(auditor prefers model's class | error) - P(auditor prefers runner-up | control) = {est:+.3f}")
    print(f"ambiguity excess = P(both|error) - P(both|control) = {e['both'] - c['both']:+.3f}")
json.dump(out, open(os.path.join(sys.argv[1], "audit_score_by_user.json"), "w"), indent=1)
