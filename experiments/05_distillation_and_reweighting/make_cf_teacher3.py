"""3-seed cross-fitted teacher for one fold (run on Torch inside ./sing).  usage: python make_cf_teacher3.py <fold> <out_dir>
Like make_cf_teacher.py, but each training clip's soft label is the mean softmax of the 3 hold-out runs (seeds 865021/22/23)
that did NOT train on it. Stored as log(mean prob), so the loader's softmax (temperature 1) gives back the mean prob.
Writes <out_dir>/bsd10k_logits.npz, oof_train.npz, teacher.json (per-seed and 3-seed held-out accuracy)."""
import sys, json, glob, os, collections, numpy as np
from pathlib import Path
sys.path.insert(0, "/scratch/<netid>/bst-replication/external/cpjku/src")
from dcase2026_task1.data.splits import get_experiment_records
from dcase2026_task1.experiments.training import resolve_record_file_id

RUNS = "/scratch/<netid>/bst-replication/results/cpjku_runs"
SEEDS = (865021, 865022, 865023)
fold, out = int(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
runs = collections.defaultdict(list)
for d in sorted(glob.glob(f"{RUNS}/2026121*_BSD10k_lclap_*")):
    if not os.path.exists(d + "/summary.json"):
        continue
    c = json.load(open(d + "/config.json")); h = c["split"].get("holdout")
    if (c["embedding_model"] == "lclap" and c["split"]["fold"] == fold and h and h["parts"] == 5
            and not c["training"].get("pseudo_label_dir") and not c["split"].get("sample_weights")):
        runs[(h["part"], c["training"]["seed"])].append((d, c, h))
want = [(k, s) for k in range(5) for s in SEEDS]
missing = [x for x in want if x not in runs]
assert not missing, f"fold {fold}: missing hold-out runs (part, seed) {missing}"
assert all(len(runs[x]) == 1 for x in want), {str(x): [r[0] for r in runs[x]] for x in want if len(runs[x]) > 1}

c0 = runs[(0, SEEDS[0])][0][1]; roots = c0["dataset_roots"]; sp = c0["split"]
tr, va, te = get_experiment_records(bsd10k_root=Path(roots["BSD10k"]), bsd35k_root=Path(roots["BSD35k-CS"]),
                                    include_bsd35k_cs=False, only_bsd35k_cs=False, fold=fold,
                                    n_splits=sp["n_splits"], validation_size=sp["validation_size"])
tr_ids = [resolve_record_file_id(r) for r in tr]
for k in range(5):  # the hold-out split depends on the fold only, not the seed: all 3 seeds must hold out the same clips
    ho = [sorted(runs[(k, s)][0][2]["held_out_ids"]) for s in SEEDS]
    assert ho[0] == ho[1] == ho[2], f"fold {fold} part {k}: seeds held out different clips"
held_all = [i for k in range(5) for i in runs[(k, SEEDS[0])][0][2]["held_out_ids"]]
assert sorted(held_all) == sorted(tr_ids), "hold-out parts do not cover the training clips exactly once"

def softmax(x):
    p = np.exp(x - x.max(-1, keepdims=True)); return p / p.sum(-1, keepdims=True)

P, label_names, src = {s: {} for s in SEEDS}, None, {}
for (k, s) in want:
    d, c, h = runs[(k, s)][0]
    z = np.load(d + "/bsd10k_logits.npz", allow_pickle=False)
    ln = [str(x) for x in z["label_names"].tolist()]
    assert label_names is None or ln == label_names; label_names = ln
    for i in h["held_out_ids"]:
        P[s][i] = softmax(z[i].astype(np.float64))
    src[f"part{k}_seed{s}"] = os.path.basename(d)
T = {i: np.log(np.mean([P[s][i] for s in SEEDS], 0) + 1e-12).astype(np.float32) for i in tr_ids}
np.savez(out / "bsd10k_logits.npz", label_names=np.array(label_names), **T)

y = np.array([label_names.index(r["class"]) for r in tr])
L = np.stack([T[i] for i in tr_ids]); p = softmax(L.astype(np.float64))
np.savez(out / "oof_train.npz", ids=np.array(tr_ids), y=y, logits=L, label_names=np.array(label_names))
info = {"fold": fold, "n_train_clips": len(tr_ids), "seeds": SEEDS, "runs": src,
        "oof_train_acc_3seed": 100 * float((L.argmax(1) == y).mean()),
        "oof_train_acc_per_seed": {s: 100 * float((np.stack([P[s][i] for i in tr_ids]).argmax(1) == y).mean()) for s in SEEDS},
        "oof_mean_prob_on_label": float(p[np.arange(len(y)), y].mean()),
        "oof_mean_max_prob": float(p.max(1).mean())}
json.dump(info, open(out / "teacher.json", "w"), indent=1, default=str)
print(json.dumps(info, indent=1, default=str))
