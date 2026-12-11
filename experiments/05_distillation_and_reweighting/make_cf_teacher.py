"""Cross-fitted teacher for one fold (run on Torch inside ./sing).  usage: python make_cf_teacher.py <fold> <out_dir>
For each of the 5 hold-out runs of this fold (training.py --holdout-part k), take its logits for the clips it did NOT
train on (ids saved in config split.holdout.held_out_ids). Together they cover every training clip of the fold exactly
once, so every soft label comes from a model that never saw that clip. Val/test clips get no soft label.
Writes <out_dir>/bsd10k_logits.npz (loader format: label_names + one array per clip id) and teacher.json,
plus <out_dir>/oof_train.npz (ids, labels, logits) for the training-label audit."""
import sys, json, glob, os, numpy as np
from pathlib import Path
sys.path.insert(0, "/scratch/<netid>/bst-replication/external/cpjku/src")
from dcase2026_task1.data.splits import get_experiment_records
from dcase2026_task1.experiments.training import resolve_record_file_id

RUNS = "/scratch/<netid>/bst-replication/results/cpjku_runs"
fold, out = int(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
parts = {}
for d in sorted(glob.glob(f"{RUNS}/20261210_*_BSD10k_lclap_*")):
    if not os.path.exists(d + "/summary.json"):
        continue
    c = json.load(open(d + "/config.json")); h = c["split"].get("holdout")
    if c["embedding_model"] == "lclap" and c["split"]["fold"] == fold and h:
        parts.setdefault(h["part"], []).append((d, c, h))
assert sorted(parts) == [0, 1, 2, 3, 4], f"fold {fold}: parts present {sorted(parts)}"
assert all(len(v) == 1 for v in parts.values()), {k: [x[0] for x in v] for k, v in parts.items() if len(v) > 1}

c0 = parts[0][0][1]; roots = c0["dataset_roots"]; sp = c0["split"]
tr, va, te = get_experiment_records(bsd10k_root=Path(roots["BSD10k"]), bsd35k_root=Path(roots["BSD35k-CS"]),
                                    include_bsd35k_cs=False, only_bsd35k_cs=False, fold=fold,
                                    n_splits=sp["n_splits"], validation_size=sp["validation_size"])
tr_ids = [resolve_record_file_id(r) for r in tr]
held_all = [i for k in range(5) for i in parts[k][0][2]["held_out_ids"]]
assert sorted(held_all) == sorted(tr_ids), "hold-out parts do not cover the training clips exactly once"

T, label_names, src = {}, None, {}
for k in range(5):
    d, c, h = parts[k][0]
    z = np.load(d + "/bsd10k_logits.npz", allow_pickle=False)
    ln = [str(x) for x in z["label_names"].tolist()]
    assert label_names is None or ln == label_names; label_names = ln
    for i in h["held_out_ids"]:
        T[i] = z[i].astype(np.float32)
    src[k] = os.path.basename(d)
np.savez(out / "bsd10k_logits.npz", label_names=np.array(label_names), **T)

L = np.stack([T[i] for i in tr_ids]); y = np.array([label_names.index(r["class"]) for r in tr])
p = np.exp(L - L.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
np.savez(out / "oof_train.npz", ids=np.array(tr_ids), y=y, logits=L, label_names=np.array(label_names))
info = {"fold": fold, "n_train_clips": len(tr_ids), "runs_by_part": src,
        "oof_train_acc": 100 * float((L.argmax(1) == y).mean()),
        "oof_mean_prob_on_label": float(p[np.arange(len(y)), y].mean()),
        "oof_mean_max_prob": float(p.max(1).mean()),
        "part_test_hf": {k: json.load(open(f"{RUNS}/{src[k]}/summary.json"))["test_results"][0]["test/hierarchical_f1"] * 100 for k in range(5)}}
json.dump(info, open(out / "teacher.json", "w"), indent=1)
print(json.dumps(info, indent=1))
