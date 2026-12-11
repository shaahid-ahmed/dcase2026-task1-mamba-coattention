"""Compare training arms with the plain baseline (run on Torch inside ./sing).  usage: python collect_arms.py [out_dir]
Arms (lclap, head-lr 1e-4 era runs, hold-out runs excluded):
  base = no teacher, no sample weights; kd = teacher f<fold>_cf (1-seed); kd3 = teacher f<fold>_cf3 (3-seed);
  sw = sample weights from the S6 audit.
For each arm vs base: per fold 3-seed means, paired change per seed, pass rule (pre-declared, README sections 10-12):
5-fold mean paired change > 0 and positive on at least 4 of 5 folds. Also kd3 vs kd paired, and per-seed means."""
import sys, json, glob, os, collections, numpy as np
RUNS = "/scratch/<netid>/bst-replication/results/cpjku_runs"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/scratch/<netid>/bst-replication/exp789/arms"
SEEDS = (865021, 865022, 865023); os.makedirs(OUT, exist_ok=True)
runs = collections.defaultdict(list)
for d in sorted(glob.glob(f"{RUNS}/2026*_BSD10k_lclap_*")):
    if os.path.basename(d)[:15] < "20261207_170000" or not os.path.exists(d + "/summary.json"):
        continue
    c = json.load(open(d + "/config.json"))
    if c["embedding_model"] != "lclap" or c["split"].get("holdout"):
        continue
    f = c["split"]["fold"]; kd = c["training"].get("pseudo_label_dir"); sw = c["split"].get("sample_weights")
    if kd and sw:
        continue
    if sw:
        arm = "sw"
    elif kd is None:
        arm = "base"
    else:
        arm = {f"f{f}_cf": "kd", f"f{f}_cf3": "kd3"}.get(os.path.basename(str(kd).rstrip("/")))
        if arm is None:
            continue
    runs[(arm, f, c["training"]["seed"])].append(d)
dups = {str(k): v for k, v in runs.items() if len(v) > 1}
assert not dups, dups
hf = {k: 100 * json.load(open(v[0] + "/summary.json"))["test_results"][0]["test/hierarchical_f1"] for k, v in runs.items()}

def compare(a, b):
    res, rows = {}, []
    for f in range(5):
        if not all((a, f, s) in hf and (b, f, s) in hf for s in SEEDS):
            continue
        d = [hf[(a, f, s)] - hf[(b, f, s)] for s in SEEDS]
        res[f] = {"a_mean": float(np.mean([hf[(a, f, s)] for s in SEEDS])), "b_mean": float(np.mean([hf[(b, f, s)] for s in SEEDS])),
                  "paired": d, "paired_mean": float(np.mean(d))}
        rows += [(f, s, x) for s, x in zip(SEEDS, d)]
    if not rows:
        return {"folds_complete": 0}
    v = np.array([x for *_, x in rows]); fm = [res[f]["paired_mean"] for f in res]
    res["summary"] = {"folds_complete": len(fm), "n": len(v), "mean": float(v.mean()),
                      "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None,
                      "positive": int((v > 0).sum()), "fold_means": fm, "folds_positive": int(sum(x > 0 for x in fm)),
                      "per_seed_mean": {s: float(np.mean([x for _, ss, x in rows if ss == s])) for s in SEEDS},
                      "pass": bool(len(fm) == 5 and v.mean() > 0 and sum(x > 0 for x in fm) >= 4)}
    return res

out = {"n_runs": {a: sum(k[0] == a for k in hf) for a in ("base", "kd", "kd3", "sw")}}
print("runs found:", out["n_runs"])
for a, b in (("kd", "base"), ("kd3", "base"), ("sw", "base"), ("kd3", "kd")):
    r = compare(a, b); out[f"{a}_vs_{b}"] = r; s = r.get("summary")
    if not s:
        print(f"{a} vs {b}: no complete fold yet"); continue
    print(f"\n{a} vs {b}: folds complete {s['folds_complete']}/5")
    for f in range(5):
        if f in r:
            print(f"  fold {f}: {r[f]['b_mean']:.2f} -> {r[f]['a_mean']:.2f}  paired {np.round(r[f]['paired'], 2)} mean {r[f]['paired_mean']:+.2f}")
    print(f"  mean {s['mean']:+.2f} (se {s['se']:.2f}), {s['positive']}/{s['n']} positive, folds positive {s['folds_positive']}, "
          f"per seed {({k: round(v, 2) for k, v in s['per_seed_mean'].items()})}, pass={s['pass']}")
json.dump(out, open(OUT + "/arms_results.json", "w"), indent=1, default=str)
