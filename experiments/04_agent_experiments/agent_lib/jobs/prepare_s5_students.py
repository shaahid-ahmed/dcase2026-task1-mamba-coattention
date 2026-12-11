"""Build S5 banks for the distilled students (stacking test, README section 13).  usage: python prepare_s5_students.py
Reads gpu_kd/student_logits.npz (exported on Torch by gpu_kd/export_students.py). Clip ids and labels must equal the baseline
bank's (gpu_fold5/fold5_logits.npz); training counts are copied from s5_inputs/s5_val.npz (same folds).
Writes  agent_lib/s5_inputs/s5_val_<arm>.npz   and   ../test_PRIVATE/s5_test_<arm>.npz   for arm in kd, kd3."""
import os, numpy as np
LIB = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.dirname(LIB)
st = np.load(os.path.join(R, "gpu_kd", "student_logits.npz"))
b5 = np.load(os.path.join(R, "gpu_fold5", "fold5_logits.npz"))
v0 = np.load(os.path.join(LIB, "s5_inputs", "s5_val.npz"))
names = [str(n) for n in v0["class_names"]]; SEEDS = [int(s) for s in v0["seeds"]]
assert [str(n) for n in st["names"]] == names
for arm in ("kd", "kd3"):
    val = {"class_names": v0["class_names"], "seeds": v0["seeds"]}; test = dict(val)
    for f in range(5):
        for k in ("val", "test"):
            assert list(st[f"f{f}_{k}_ids"]) == [str(x) for x in b5[f"f{f}_{k}_ids"]], (arm, f, k, "ids differ")
            assert np.array_equal(st[f"f{f}_{k}_y"], b5[f"f{f}_{k}_y"]), (arm, f, k, "labels differ")
        val[f"f{f}_train_counts"] = v0[f"f{f}_train_counts"]; val[f"f{f}_y"] = st[f"f{f}_val_y"]; test[f"f{f}_y"] = st[f"f{f}_test_y"]
        for s in SEEDS:
            val[f"f{f}_{s}"] = st[f"f{f}_val_{arm}_{s}"].astype(np.float32)
            test[f"f{f}_{s}"] = st[f"f{f}_test_{arm}_{s}"].astype(np.float32)
    np.savez(os.path.join(LIB, "s5_inputs", f"s5_val_{arm}.npz"), **val)
    np.savez(os.path.join(R, "test_PRIVATE", f"s5_test_{arm}.npz"), **test)
    print(arm, "written; val sizes", [len(val[f"f{f}_y"]) for f in range(5)])
