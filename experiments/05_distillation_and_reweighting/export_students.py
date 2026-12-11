"""Export val and test logits of the distilled students (run on Torch inside ./sing).  usage: python export_students.py [out_dir]
Same layout as gpu_fold5/fold5_logits.npz: f<fold>_{val,test}_ids, f<fold>_{val,test}_y, f<fold>_{val,test}_<arm>_<seed>,
arms kd (1-seed teacher f<fold>_cf) and kd3 (3-seed teacher f<fold>_cf3). Also checks each run's recomputed test hF1
against its summary.json."""
import sys, json, glob, os, collections, numpy as np
sys.path.insert(0, "/scratch/<netid>/bst-replication/exp789")
from lib7 import records, hf

RUNS = "/scratch/<netid>/bst-replication/results/cpjku_runs"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/scratch/<netid>/bst-replication/exp789/students"
SEEDS = (865021, 865022, 865023); os.makedirs(OUT, exist_ok=True)
runs = collections.defaultdict(list)
for d in sorted(glob.glob(f"{RUNS}/2026121*_BSD10k_lclap_*")):
    if not os.path.exists(d + "/summary.json"):
        continue
    c = json.load(open(d + "/config.json")); kd = c["training"].get("pseudo_label_dir"); f = c["split"]["fold"]
    if c["embedding_model"] != "lclap" or c["split"].get("holdout") or c["split"].get("sample_weights") or not kd:
        continue
    arm = {f"f{f}_cf": "kd", f"f{f}_cf3": "kd3"}.get(os.path.basename(str(kd).rstrip("/")))
    if arm:
        runs[(arm, f, c["training"]["seed"])].append((d, c))
assert all(len(v) == 1 for v in runs.values()), {str(k): [x[0] for x in v] for k, v in runs.items() if len(v) > 1}
arrays, check = {}, {}
for f in range(5):
    cfg = runs[("kd3", f, SEEDS[0])][0][1]
    va, te, specs = records(cfg); names = [s.class_name for s in specs]
    split = {"test": te, "val": va}
    for k, v in split.items():
        arrays[f"f{f}_{k}_ids"] = np.array([str(r["sound_id"]) for r in v])
        arrays[f"f{f}_{k}_y"] = np.array([names.index(r["class"]) for r in v])
    for arm in ("kd", "kd3"):
        for s in SEEDS:
            d, c = runs[(arm, f, s)][0]
            z = np.load(d + "/bsd10k_logits.npz", allow_pickle=True)
            for k in split:
                arrays[f"f{f}_{k}_{arm}_{s}"] = np.stack([np.asarray(z[i], dtype=np.float32) for i in arrays[f"f{f}_{k}_ids"]]).astype(np.float16)
            p = arrays[f"f{f}_test_{arm}_{s}"].astype(np.float32).argmax(1); y = arrays[f"f{f}_test_y"]
            mine = hf([names[i] for i in y], [names[i] for i in p], names)
            summ = 100 * json.load(open(d + "/summary.json"))["test_results"][0]["test/hierarchical_f1"]
            check[f"f{f}_{arm}_{s}"] = round(abs(mine - summ), 4)
arrays["names"] = np.array(names)
np.savez_compressed(OUT + "/student_logits.npz", **arrays)
print("max |recomputed - summary| test hF1:", max(check.values()), "over", len(check), "runs; wrote", OUT + "/student_logits.npz")
