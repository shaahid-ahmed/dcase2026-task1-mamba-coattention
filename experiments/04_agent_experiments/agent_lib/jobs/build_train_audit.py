"""Build the blinded TRAINING-label audit (S6) from the cross-fitted predictions. Run by Claude/the user, not the agent.
usage: python build_train_audit.py <dir with f0..f4 subfolders each holding oof_train.npz>

Rules (fixed before any data was seen, 2026-12-10):
- Each clip's held-out prediction = mean softmax over the folds in which it was a training clip (every prediction comes
  from a model that never trained on that clip; test labels are never used).
- Flagged ("error" items): held-out top class != dataset label AND its probability >= 0.5. If more than 800 clips qualify,
  the 800 with the highest probability are audited; the rest keep weight 1.
- Controls: 160 clips whose held-out top class == label, drawn to match the flagged items' label distribution (seed 7);
  their second candidate is the runner-up class.
- Each item shows title, tags, description, duration and two candidates in random order (seed 11), like S1.
Writes agent_lib/audit_inputs/train_audit_items.jsonl and ../audit_key_PRIVATE/train_audit_key.json."""
import os, sys, csv, json, numpy as np
LIB = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.dirname(LIB)
PROJ = os.path.abspath(os.path.join(R, "..", ".."))
src = sys.argv[1]
meta = {r["sound_id"]: r for r in csv.DictReader(open(os.path.join(PROJ, "external", "cpjku", "data", "BSD10k", "metadata", "BSD10k_metadata.csv")))}
dur = json.load(open(os.path.join(R, "gpu_kd", "durations.json")))

P, names = {}, None
for f in range(5):
    z = np.load(os.path.join(src, f"f{f}", "oof_train.npz"))
    ln = [str(x) for x in z["label_names"]]; assert names is None or ln == names; names = ln
    L = z["logits"]; p = np.exp(L - L.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    for i, y, q in zip(z["ids"], z["y"], p):
        assert names[int(y)] == meta[str(i)]["class"]
        P.setdefault(str(i), []).append(q)
ids = sorted(P); prob = np.stack([np.mean(P[i], 0) for i in ids]); y = np.array([names.index(meta[i]["class"]) for i in ids])
top = prob.argmax(1); pmax = prob.max(1); order2 = np.argsort(-prob, 1)[:, 1]
print(f"clips with a held-out prediction: {len(ids)} (mean {np.mean([len(P[i]) for i in ids]):.2f} folds each); "
      f"held-out accuracy {100 * (top == y).mean():.2f}%")
flag = np.where((top != y) & (pmax >= 0.5))[0]
print(f"flagged (wrong, p >= 0.5): {len(flag)}")
if len(flag) > 800:
    flag = flag[np.argsort(-pmax[flag])[:800]]
rng = np.random.default_rng(7); correct = np.where(top == y)[0]
want = np.bincount(y[flag], minlength=23) * 160 / len(flag)
ctrl = []
for c in range(23):
    pool = correct[y[correct] == c]; k = min(len(pool), int(round(want[c])))
    ctrl += list(rng.choice(pool, k, replace=False)) if k else []
ctrl = np.array(ctrl, int)
rows = [(j, "error", int(top[j])) for j in flag] + [(j, "control", int(order2[j])) for j in ctrl]
rng2 = np.random.default_rng(11); rng2.shuffle(rows)
items, key = [], []
for n, (j, kind, other) in enumerate(rows):
    i = ids[j]; m = meta[i]; a_is_label = bool(rng2.random() < 0.5)
    A, B = (names[y[j]], names[other]) if a_is_label else (names[other], names[y[j]])
    it = f"T{n:04d}"
    items.append({"item": it, "sound_id": i, "title": m["title"], "tags": m["tags"], "description": m["description"],
                  "duration_s": round(float(dur[i]), 1), "candidate_A": A, "candidate_B": B})
    key.append({"item": it, "sound_id": i, "kind": kind, "dataset_label": names[y[j]], "model_or_runnerup": names[other],
                "dataset_label_is": "A" if a_is_label else "B", "heldout_prob_other": round(float(prob[j, other]), 4),
                "heldout_prob_label": round(float(prob[j, y[j]]), 4), "annotator_confidence": int(m["confidence"]),
                "multi_window": bool(dur[i] > 10)})
with open(os.path.join(LIB, "audit_inputs", "train_audit_items.jsonl"), "w") as f:
    for it in items: f.write(json.dumps(it) + "\n")
os.makedirs(os.path.join(R, "audit_key_PRIVATE"), exist_ok=True)
json.dump(key, open(os.path.join(R, "audit_key_PRIVATE", "train_audit_key.json"), "w"), indent=1)
print(f"items: {len(items)} ({len(flag)} flagged + {len(ctrl)} controls)")
