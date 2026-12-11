"""Distillation result (run on Torch inside ./sing).  usage: python collect_kd.py [out_dir]
base = plain lclap runs (no hold-out, no teacher), kd = lclap students trained with --kd-dir .../teachers/f<fold>_cf.
Per fold: 3-seed means (test hF1 from summary.json), paired kd - base per seed, base 3-seed ensemble (mean logits),
and the share of the ensemble gain the single student recovers. Pre-declared pass rule (README section 10):
5-fold mean paired change > 0 and positive on at least 4 of 5 folds."""
import sys, json, glob, os, collections, numpy as np
sys.path.insert(0, "/scratch/<netid>/bst-replication/exp789")
from lib7 import records, hf

RUNS = "/scratch/<netid>/bst-replication/results/cpjku_runs"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/scratch/<netid>/bst-replication/exp789/kd"
SEEDS = (865021, 865022, 865023); os.makedirs(OUT, exist_ok=True)
runs = collections.defaultdict(list)
for d in sorted(glob.glob(f"{RUNS}/2026*_BSD10k_lclap_*")):
    if os.path.basename(d)[:15] < "20261207_170000" or not os.path.exists(d + "/summary.json"):
        continue
    c = json.load(open(d + "/config.json"))
    if c["embedding_model"] != "lclap" or (c["split"].get("holdout") or c["split"].get("sample_weights")):
        continue
    kd = c["training"].get("pseudo_label_dir")
    f = c["split"]["fold"]
    if kd is None:
        arm = "base"
    elif os.path.basename(str(kd).rstrip("/")) == f"f{f}_cf3":
        arm = "kd"
    else:
        continue
    runs[(arm, f, c["training"]["seed"])].append(d)
dups = {str(k): v for k, v in runs.items() if len(v) > 1}
assert not dups, dups

res, rows = {}, []
for f in range(5):
    if not all(("kd", f, s) in runs and ("base", f, s) in runs for s in SEEDS):
        print(f"fold {f}: incomplete, skipped"); continue
    cfg = json.load(open(runs[("base", f, SEEDS[0])][0] + "/config.json"))
    va, te, specs = records(cfg); names = [s.class_name for s in specs]
    ids = [str(r["sound_id"]) for r in te]; yt = [r["class"] for r in te]
    r = {}
    for arm in ("base", "kd"):
        hs, L = {}, []
        for s in SEEDS:
            d = runs[(arm, f, s)][0]
            hs[s] = 100 * json.load(open(d + "/summary.json"))["test_results"][0]["test/hierarchical_f1"]
            z = np.load(d + "/bsd10k_logits.npz", allow_pickle=True); L.append(np.stack([z[i].astype(np.float32) for i in ids]))
        r[arm] = {"seeds": hs, "mean": float(np.mean(list(hs.values()))),
                  "ens3": hf(yt, [names[i] for i in np.mean(L, 0).argmax(1)], names)}
    d = [r["kd"]["seeds"][s] - r["base"]["seeds"][s] for s in SEEDS]
    gap = r["base"]["ens3"] - r["base"]["mean"]
    r["paired"] = d; r["share_of_ensemble_gain"] = float(np.mean(d) / gap) if gap > 0 else None
    res[f] = r; rows += [(f, x) for x in d]
    print(f"fold {f}: base {r['base']['mean']:.2f}  kd {r['kd']['mean']:.2f}  paired {np.round(d, 2)} mean {np.mean(d):+.2f}  "
          f"base ens3 {r['base']['ens3']:.2f} (gap {gap:+.2f})  kd ens3 {r['kd']['ens3']:.2f}")
if rows:
    v = np.array([x for _, x in rows]); fm = [float(np.mean(res[f]["paired"])) for f in res]
    summ = {"n": len(v), "mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))), "positive": int((v > 0).sum()),
            "fold_means": fm, "folds_positive": int(sum(x > 0 for x in fm)),
            "pass": bool(len(fm) == 5 and v.mean() > 0 and sum(x > 0 for x in fm) >= 4)}
    res["summary"] = summ; print(json.dumps(summ, indent=1))
json.dump(res, open(OUT + "/kd_results.json", "w"), indent=1, default=str)
