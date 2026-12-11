"""Run by Claude/user after align_export.py: split the export into an agent-visible val file and a private test file.
usage: python prepare_s3.py <align_features_f0.npz> <text_tower .pt>"""
import sys, os, json, shutil, numpy as np, collections
LIB = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = os.path.join(LIB, "s3_inputs"); P = os.path.join(LIB, "..", "test_PRIVATE")
z = np.load(sys.argv[1]); seeds = [865021, 865022, 865023]; names = [str(n) for n in z["class_names"]]
val = {"seeds": np.array(seeds), "class_names": z["class_names"], "y_val": z["y_val"], "val_ids": z["val_ids"]}
test = {"y_test": z["y_test"], "test_ids": z["test_ids"]}
for s in seeds:
    val[f"F_val_{s}"] = z[f"F_val_{s}"]; val[f"L_val_{s}"] = z[f"L_val_{s}"]
    test[f"F_test_{s}"] = z[f"F_test_{s}"]; test[f"L_test_{s}"] = z[f"L_test_{s}"]
np.savez_compressed(os.path.join(S, "features_val.npz"), **val); os.makedirs(P, exist_ok=True); np.savez_compressed(os.path.join(P, "features_test.npz"), **test)
shutil.copy(sys.argv[2], os.path.join(S, "text_tower_lclap_f0_s865021.pt"))
c = collections.Counter()
for s in seeds:
    p = z[f"L_val_{s}"].argmax(1)
    for t, q in zip(z["y_val"], p):
        if t != q: c[(names[t], names[q])] += 1
json.dump([{"true": a, "pred": b, "count_over_3_seeds": n} for (a, b), n in c.most_common(25)], open(os.path.join(S, "confusions_val.json"), "w"), indent=1)
print("val/test split written; confusions:", c.most_common(5))
