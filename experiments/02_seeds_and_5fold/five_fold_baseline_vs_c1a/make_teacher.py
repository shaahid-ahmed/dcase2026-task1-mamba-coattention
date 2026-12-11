"""Build a distillation teacher for one fold (run on Torch inside ./sing).
usage: python make_teacher.py <fold> <out_dir>
Teacher = mean logits of that fold's 6 head-lr-1e-4 models (lclap + lclap_c1a, seeds 865021/22/23),
written ONLY for that fold's training clips, so no val/test clip ever gets a soft label.
Every teacher model was trained on this same fold's training split, so no test labels leak into the student."""
import sys, json, glob, os, numpy as np
from pathlib import Path
sys.path.insert(0, "/scratch/<netid>/bst-replication/external/cpjku/src")
from dcase2026_task1.data.splits import get_experiment_records
from dcase2026_task1.experiments.training import resolve_record_file_id

RUNS = "/scratch/<netid>/bst-replication/results/cpjku_runs"
ARMS, SEEDS = ("lclap", "lclap_c1a"), (865021, 865022, 865023)
fold, out = int(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)

found = {}
for d in sorted(glob.glob(f"{RUNS}/2026*_BSD10k_lclap*")):
    if os.path.basename(d)[:15] < "20261207_170000" or not os.path.exists(d + "/summary.json"):
        continue
    c = json.load(open(d + "/config.json"))
    if c["embedding_model"] in ARMS and c["split"]["fold"] == fold and c["training"]["seed"] in SEEDS \
            and c["training"].get("pseudo_label_dir") is None and not c["split"].get("holdout"):
        found.setdefault((c["embedding_model"], c["training"]["seed"]), []).append((d, c))
need = [(a, s) for a in ARMS for s in SEEDS]
missing = [k for k in need if k not in found]
assert not missing, f"fold {fold}: missing teacher runs {missing}"
dup = {k: [x[0] for x in v] for k, v in found.items() if len(v) > 1}
assert not dup, f"fold {fold}: duplicate runs {dup}"

c0 = found[need[0]][0][1]; roots = c0["dataset_roots"]; sp = c0["split"]
tr, va, te = get_experiment_records(bsd10k_root=Path(roots["BSD10k"]), bsd35k_root=Path(roots["BSD35k-CS"]),
                                    include_bsd35k_cs=False, only_bsd35k_cs=False, fold=fold,
                                    n_splits=sp["n_splits"], validation_size=sp["validation_size"])
tr_ids = [resolve_record_file_id(r) for r in tr]
held = {resolve_record_file_id(r) for r in va + te}
assert not set(tr_ids) & held and len(set(tr_ids)) == len(tr_ids)

L, label_names = [], None
for k in need:
    z = np.load(found[k][0][0] + "/bsd10k_logits.npz", allow_pickle=False)
    ln = [str(x) for x in z["label_names"].tolist()]
    assert label_names is None or ln == label_names, "label order differs between runs"
    label_names = ln
    L.append(np.stack([z[i].astype(np.float32) for i in tr_ids]))
T = np.mean(L, 0)
np.savez(out / "bsd10k_logits.npz", label_names=np.array(label_names), **{i: T[n] for n, i in enumerate(tr_ids)})

y = np.array([label_names.index(r["class"]) for r in tr])
p = np.exp(T - T.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
info = {"fold": fold, "n_train_clips": len(tr_ids), "runs": {f"{a}_{s}": os.path.basename(found[(a, s)][0][0]) for a, s in need},
        "teacher_train_acc": 100 * float((T.argmax(1) == y).mean()),
        "teacher_mean_prob_on_label": float(p[np.arange(len(y)), y].mean()),
        "teacher_mean_max_prob": float(p.max(1).mean())}
json.dump(info, open(out / "teacher.json", "w"), indent=1)
print(json.dumps(info, indent=1))
