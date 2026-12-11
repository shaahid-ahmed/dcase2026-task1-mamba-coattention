"""Step 4.1 collector (run on Torch inside ./sing, CPU is enough).
Baseline (lclap) vs c1a, head-lr 1e-4 batch, all folds found, 3 seeds.
Recomputes test hF1 from bsd10k_logits.npz (checked against summary.json), adds 3-seed logit-mean ensembles,
writes fold5_results.json and fold5_logits.npz (test and val logits per arm/fold/seed, keyed arrays + ids/labels)."""
import sys, json, glob, os, collections, numpy as np
sys.path.insert(0, "/scratch/<netid>/bst-replication/exp789")
from lib7 import records, hf

RUNS = "/scratch/<netid>/bst-replication/results/cpjku_runs"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/scratch/<netid>/bst-replication/exp789/fold5"
ARMS = ("lclap", "lclap_c1a")
os.makedirs(OUT, exist_ok=True)

runs = collections.defaultdict(list)
for d in sorted(glob.glob(f"{RUNS}/2026*_BSD10k_lclap*")):
    if os.path.basename(d)[:15] < "20261207_170000" or not os.path.exists(d + "/summary.json"):
        continue
    c = json.load(open(d + "/config.json"))
    if c["embedding_model"] not in ARMS or c["split"].get("holdout") or c["training"].get("pseudo_label_dir"):
        continue   # plain runs only: no cross-fitting hold-out runs, no distillation students
    runs[(c["embedding_model"], c["split"]["fold"], c["training"]["seed"])].append((d, c))

dups = {k: [x[0] for x in v] for k, v in runs.items() if len(v) > 1}
if dups:
    print("WARNING duplicates, using latest:", json.dumps({str(k): v for k, v in dups.items()}, indent=1))

folds = sorted({k[1] for k in runs}); seeds = sorted({k[2] for k in runs})
res = {"folds": {}, "runs": {}}; arrays = {}
for f in folds:
    cfg = next(c for (a, ff, s), v in runs.items() if ff == f for _, c in v[-1:])
    va, te, specs = records(cfg)
    names = [s.class_name for s in specs]
    split = {"test": te, "val": va}
    lab = {k: np.array([names.index(r["class"]) for r in v]) for k, v in split.items()}
    ids = {k: [str(r["sound_id"]) for r in v] for k, v in split.items()}
    for k in split:
        arrays[f"f{f}_{k}_ids"] = np.array(ids[k]); arrays[f"f{f}_{k}_y"] = lab[k]
    fr = {}
    for a in ARMS:
        L = {"test": [], "val": []}; per = {}
        for s in seeds:
            if (a, f, s) not in runs:
                continue
            d, c = runs[(a, f, s)][-1]
            z = np.load(d + "/bsd10k_logits.npz", allow_pickle=True)
            sm = json.load(open(d + "/summary.json"))["test_results"][0]
            row = {"run": os.path.basename(d), "summary_test_hf": 100 * sm["test/hierarchical_f1"]}
            for k in ("test", "val"):
                lg = np.stack([np.asarray(z[i], dtype=np.float32) for i in ids[k]])
                L[k].append(lg); arrays[f"f{f}_{k}_{a}_{s}"] = lg.astype(np.float16)
                p = lg.argmax(1)
                row[f"{k}_hf"] = hf([names[i] for i in lab[k]], [names[i] for i in p], names)
                row[f"{k}_acc"] = 100 * float((p == lab[k]).mean())
            per[s] = row
        ens = {}
        if len(L["test"]) >= 2:
            for k in ("test", "val"):
                p = np.mean(L[k], 0).argmax(1)
                ens[f"{k}_hf"] = hf([names[i] for i in lab[k]], [names[i] for i in p], names)
                ens[f"{k}_acc"] = 100 * float((p == lab[k]).mean())
            ens["n_seeds"] = len(L["test"])
        fr[a] = {"seeds": per, "ensemble": ens}
    res["folds"][f] = fr

res["names"] = names
json.dump(res, open(OUT + "/fold5_results.json", "w"), indent=1)
np.savez_compressed(OUT + "/fold5_logits.npz", **arrays)

print(f"{'fold':>4} {'arm':10} " + " ".join(f"{s:>8}" for s in seeds) + "    mean  ens3   (test hF1: seeds from summary.json, ens3 recomputed from logits)")
deltas = []
for f in folds:
    for a in ARMS:
        r = res["folds"][f][a]
        v = [r["seeds"][s]["summary_test_hf"] if s in r["seeds"] else np.nan for s in seeds]
        chk = max((abs(x["test_hf"] - x["summary_test_hf"]) for x in r["seeds"].values()), default=0)
        print(f"{f:>4} {a:10} " + " ".join(f"{x:8.2f}" for x in v) + f"  {np.nanmean(v):6.2f} {r['ensemble'].get('test_hf', np.nan):5.2f}   max|diff| {chk:.3f}")
    b, c = res["folds"][f]["lclap"]["seeds"], res["folds"][f]["lclap_c1a"]["seeds"]
    dd = [c[s]["summary_test_hf"] - b[s]["summary_test_hf"] for s in seeds if s in b and s in c]
    deltas += [(f, s, c[s]["summary_test_hf"] - b[s]["summary_test_hf"]) for s in seeds if s in b and s in c]
    print(f"     c1a - base per seed: {np.round(dd, 2)}  mean {np.mean(dd):+.2f}")
d = np.array([x[2] for x in deltas])
if len(d) > 1:
    fm = [np.mean([x[2] for x in deltas if x[0] == f]) for f in folds]
    print(f"\nALL paired c1a - base: n={len(d)} mean {d.mean():+.3f} (se {d.std(ddof=1) / np.sqrt(len(d)):.3f}), "
          f"positive {int((d > 0).sum())}/{len(d)}; fold means {np.round(fm, 2)}")
print("wrote", OUT)
