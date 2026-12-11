"""USER ONLY. Score the agent's FINAL texts once on test.  usage: python score_s3_test.py <run folder with FINAL.json>
FINAL.json: {"class_texts": [...23...], "use_meta": true|false}. alpha/beta are re-picked on VALIDATION exactly as the sandbox does."""
import os, sys, json, numpy as np
LIB = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(LIB, "s3_inputs"))
from s3lib import tune, evaluate
from embed_texts import embed
fin = json.load(open(os.path.join(sys.argv[1], "FINAL.json")))
zv = np.load(os.path.join(LIB, "s3_inputs", "features_val.npz")); zt = np.load(os.path.join(LIB, "..", "test_PRIVATE", "features_test.npz"))
D = {k: zv[k] for k in zv.files}; D.update({k: zt[k] for k in zt.files}); D["seeds"] = [int(s) for s in zv["seeds"]]
Tc = embed(fin["class_texts"]); m, a, b, _ = tune(D, Tc, fin.get("use_meta", True))
base = evaluate(D, Tc, 0.0, 0.0, "test"); new = evaluate(D, Tc, a, b, "test")
out = {"alpha": a, "beta": b, "test": {s: {"base_hf": base[s]["hf"], "new_hf": new[s]["hf"], "change": new[s]["hf"] - base[s]["hf"]} for s in base}}
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(sys.argv[1], "s3_test_score_by_user.json"), "w"), indent=1)
