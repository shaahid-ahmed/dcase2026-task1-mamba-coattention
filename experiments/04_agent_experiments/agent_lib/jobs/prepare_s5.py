"""Build S5-lite inputs from gpu_fold5/fold5_logits.npz (baseline lclap only, 5 folds x 3 seeds = 15 models).
usage: python prepare_s5.py
Writes  agent_lib/s5_inputs/s5_val.npz          (agent may use only through the sandbox)
        ../test_PRIVATE/s5_test.npz             (user-only judge)
Training class counts per fold = all BSD10k clips minus that fold's val and test clips (labels from the metadata CSV)."""
import os, csv, json, numpy as np
LIB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.dirname(LIB)
PROJ = os.path.abspath(os.path.join(R, "..", ".."))
z = np.load(os.path.join(R, "gpu_fold5", "fold5_logits.npz"))
names = json.load(open(os.path.join(R, "gpu_fold5", "fold5_results.json")))["names"]
meta = {row["sound_id"]: row["class"] for row in csv.DictReader(open(os.path.join(PROJ, "external", "cpjku", "data", "BSD10k", "metadata", "BSD10k_metadata.csv")))}
assert len(meta) == 10956, len(meta)
SEEDS = (865021, 865022, 865023)
val, test = {"class_names": np.array(names), "seeds": np.array(SEEDS)}, {"class_names": np.array(names), "seeds": np.array(SEEDS)}
for f in range(5):
    vi, ti = list(z[f"f{f}_val_ids"]), list(z[f"f{f}_test_ids"])
    assert all(names[y] == meta[i] for i, y in zip(vi, z[f"f{f}_val_y"])) and all(names[y] == meta[i] for i, y in zip(ti, z[f"f{f}_test_y"]))
    held = set(vi) | set(ti); tr = [c for i, c in meta.items() if i not in held]
    assert len(tr) == 10956 - len(held)
    val[f"f{f}_train_counts"] = np.bincount([names.index(c) for c in tr], minlength=23)
    val[f"f{f}_y"] = z[f"f{f}_val_y"]
    test[f"f{f}_y"] = z[f"f{f}_test_y"]
    for s in SEEDS:
        val[f"f{f}_{s}"] = z[f"f{f}_val_lclap_{s}"].astype(np.float32)
        test[f"f{f}_{s}"] = z[f"f{f}_test_lclap_{s}"].astype(np.float32)
os.makedirs(os.path.join(LIB, "s5_inputs"), exist_ok=True); os.makedirs(os.path.join(R, "test_PRIVATE"), exist_ok=True)
np.savez(os.path.join(LIB, "s5_inputs", "s5_val.npz"), **val)
np.savez(os.path.join(R, "test_PRIVATE", "s5_test.npz"), **test)
print("train sizes", [int(val[f"f{f}_train_counts"].sum()) for f in range(5)], "val sizes", [len(val[f"f{f}_y"]) for f in range(5)])
