"""(a) Proxy A: closed-form residual on POOLED embeddings, frozen trained head.
  --head kuc   : Kucukoglu 'both' heads, dataset (630k-audioset-fusion CLAP) embeddings, 5 folds, all 10956 clips.
  --head cpjku : CP-JKU B0 no-prior fusion head + its fine-tuned lclap capture z (512 audio | 512 text), fold 0 only.
Fit split = that fold's VAL (the head never trained on it); selection by 5-fold cross-fitting inside VAL; report on TEST.
Controls on TEST with the selected config: random linear readout with the same ||R||_F and ||b|| (10 seeds), random
per-clip residual with the same per-clip norm (10 seeds), shuffled-VAL-label fit with the same hyper-parameters (5 seeds),
residual fit on shuffled VAL labels with selection (incl. s=0) on true VAL labels (1 seed). Diagnostic: fit on TRAIN (head-overfit residuals)."""
import sys, json, time, argparse, numpy as np, torch
EXP5 = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp5"
sys.path.insert(0, EXP5); sys.path.insert(0, EXP5.replace("exp5", "exp"))
from lib5 import *
torch.set_num_threads(8)
ap = argparse.ArgumentParser(); ap.add_argument("--head", default="kuc"); ap.add_argument("--folds", default="0,1,2,3,4")
args = ap.parse_args()
D = np.load(EXP5 + "/durations.npz")

if args.head == "kuc":
    from common import data, load, split_idx
    ids, A, T, y = data(); W = D["W"]; assert (D["ids"] == ids).all()
    def get_fold(f):
        m = load(f); fn = lambda a, t: m(audio_emb=a, text_emb=t)[1]
        return fn, {s: split_idx(f, ids, s) for s in ("train", "val", "test")}
    folds = [int(f) for f in args.folds.split(",")]
else:
    c = np.load("/Users/shaah/bst-kaggle/k2-output/bst/results/cpjku_capture/s1_lclap_nollm_865021/features_bsd10k_logits.npz")
    fid = c["file_ids"].astype(int); names = list(c["label_names"]); y = np.array([names.index(l) for l in c["labels"]])
    A = np.ascontiguousarray(c["z"][:, :512]); T = np.ascontiguousarray(c["z"][:, 512:]); ids = fid
    Wof = dict(zip(D["ids"].astype(int), D["W"])); W = np.array([Wof[i] for i in fid])
    head = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.GELU(), torch.nn.Dropout(0.0), torch.nn.Linear(1024, 23))
    head.load_state_dict(torch.load(EXP5 + "/tokens/cpjku_nollm_head.pt", weights_only=True)); head.eval()
    AUD = "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/mechlab/workstreams/orchestrator/assets_audit_20261123T0113Z/"
    pos = {v: i for i, v in enumerate(fid)}
    def get_fold(f):
        fn = lambda a, t: head(torch.cat([a, t], 1))
        return fn, {s: np.array(sorted(pos[int(l)] for l in open(AUD + f"cpjku_{s}_ids.txt"))) for s in ("train", "val", "test")}
    folds = [0]

MODS = {"audio": ("a",), "text": ("t",), "both": ("a", "t")}
out = {"head": args.head, "folds": {}}; perclip = {}
for f in folds:
    t0 = time.time(); fn, sp = get_fold(f); tr, va, te = sp["train"], sp["val"], sp["test"]
    acc = {s: float((logits_of(fn, A[i], T[i]).argmax(1) == y[i]).mean()) for s, i in sp.items()}
    tgv = {m: head_targets(fn, A[va], T[va], y[va], m) for m in ("a", "t")}
    tgt = {m: head_targets(fn, A[tr], T[tr], y[tr], m) for m in ("a", "t")}
    diag = {"acc": acc, "n": {s: int(len(i)) for s, i in sp.items()},
            "mean_|y-p|": {"train": float(tgt["a"]["rnorm"].mean()), "val": float(tgv["a"]["rnorm"].mean())},
            "mean_|grad_a|": {"train": float(np.linalg.norm(tgt["a"]["grad"], axis=1).mean()), "val": float(np.linalg.norm(tgv["a"]["grad"], axis=1).mean())}}
    base_ok = logits_of(fn, A[te], T[te]).argmax(1) == y[te]
    res = {"diag": diag}
    for name, mods in MODS.items():
        best, table, cvbase = select(fn, A[va], T[va], y[va], tgv, mods, seed=f)
        a2, t2, resid, parts = apply_cfg(fn, best, A[va], T[va], y[va], tgv, A[te], T[te], mods, seed=f)
        new_ok = logits_of(fn, a2, t2).argmax(1) == y[te]
        perclip[(f, name, "cf")] = new_ok
        r = {"cfg": list(best), "cv_val_acc_best": table[best], "cv_val_acc_base": cvbase,
             "test_base": float(base_ok.mean()), "test_new": float(new_ok.mean()), "delta_pts": 100 * float(new_ok.mean() - base_ok.mean()),
             "mcnemar": mcnemar(base_ok, new_ok),
             "rel_resid_norm": {m: float(np.median(np.linalg.norm(best[3] * resid[m], axis=1) / np.linalg.norm((A if m == 'a' else T)[te], axis=1))) for m in mods}}
        r["by_W"] = {g: {"n": int(msk.sum()), "base": float(base_ok[msk].mean()), "new": float(new_ok[msk].mean()),
                         "delta_pts": 100 * float(new_ok[msk].mean() - base_ok[msk].mean()), "mcnemar": mcnemar(base_ok[msk], new_ok[msk])}
                     for g, msk in (("W1", W[te] == 1), ("W2+", W[te] >= 2))}
        s = best[3]; ctrl = {}
        if s > 0:
            X_te = {"a": A[te], "t": T[te]}
            # random linear readout, same Frobenius norm of R and same ||b|| (same phi, same s)
            accs = []
            for seed in range(10):
                g = np.random.default_rng(1000 + seed); xs = {}
                for m in mods:
                    phi, R, b = parts[m]; Rr = g.standard_normal(R.shape).astype(np.float32); Rr *= np.linalg.norm(R) / np.linalg.norm(Rr)
                    br = g.standard_normal(b.shape).astype(np.float32); br *= np.linalg.norm(b) / np.linalg.norm(br)
                    xs[m] = X_te[m] + s * (phi(X_te[m]) @ Rr + br)
                accs.append(float((logits_of(fn, xs.get("a", A[te]), xs.get("t", T[te])).argmax(1) == y[te]).mean()))
            ctrl["random_readout_same_norm"] = {"mean_delta_pts": 100 * (np.mean(accs) - base_ok.mean()), "sd_pts": 100 * np.std(accs), "min_delta_pts": 100 * (min(accs) - base_ok.mean())}
            accs = []
            for seed in range(10):
                g = np.random.default_rng(2000 + seed); xs = {}
                for m in mods:
                    v = g.standard_normal(resid[m].shape).astype(np.float32)
                    v *= (np.linalg.norm(resid[m], axis=1) / np.linalg.norm(v, axis=1))[:, None]; xs[m] = X_te[m] + s * v
                accs.append(float((logits_of(fn, xs.get("a", A[te]), xs.get("t", T[te])).argmax(1) == y[te]).mean()))
            ctrl["random_direction_same_perclip_norm"] = {"mean_delta_pts": 100 * (np.mean(accs) - base_ok.mean()), "sd_pts": 100 * np.std(accs), "min_delta_pts": 100 * (min(accs) - base_ok.mean())}
            accs = []
            for seed in range(5):
                ysh = np.random.default_rng(3000 + seed).permutation(y[va])
                tgs = {m: head_targets(fn, A[va], T[va], ysh, m) for m in mods}
                a3, t3, _, _ = apply_cfg(fn, best, A[va], T[va], ysh, tgs, A[te], T[te], mods, seed=f)
                accs.append(float((logits_of(fn, a3, t3).argmax(1) == y[te]).mean()))
            ctrl["shuffled_labels_same_cfg"] = {"mean_delta_pts": 100 * (np.mean(accs) - base_ok.mean()), "sd_pts": 100 * np.std(accs), "min_delta_pts": 100 * (min(accs) - base_ok.mean())}
        # residual FIT on shuffled VAL labels, but hyper-parameters (incl. s, s=0 allowed) SELECTED with the true VAL labels:
        # how much 'gain' can selection alone manufacture from a label-free residual?
        ysh = np.random.default_rng(4000).permutation(y[va]); tgs = {m: head_targets(fn, A[va], T[va], ysh, m) for m in ("a", "t")}
        bsh, tsh, _ = select(fn, A[va], T[va], ysh, tgs, mods, seed=f, labels_for_score=y[va])
        a3, t3, _, _ = apply_cfg(fn, bsh, A[va], T[va], ysh, tgs, A[te], T[te], mods, seed=f)
        ctrl["shuffled_fit_true_label_selection"] = {"cfg": list(bsh), "delta_pts": 100 * float((logits_of(fn, a3, t3).argmax(1) == y[te]).mean() - base_ok.mean())}
        # diagnostic: fit on TRAIN (head trained on it -> small residuals); select config on VAL directly
        bt, btacc = None, -1
        for kt in TARGETS:
            for kp in PHIS:
                for al in ALPHAS:
                    _, _, rr, _ = apply_cfg(fn, (kt, kp, al, 1.0), A[tr], T[tr], y[tr], tgt, A[va], T[va], mods, seed=f)
                    for s2 in SCALES:
                        accv = float((logits_of(fn, A[va] + s2 * rr["a"] if "a" in mods else A[va], T[va] + s2 * rr["t"] if "t" in mods else T[va]).argmax(1) == y[va]).mean())
                        if (round(accv, 6), -s2) > (round(btacc, 6), -(bt[3] if bt else 0)): bt, btacc = (kt, kp, al, s2), accv
        a3, t3, _, _ = apply_cfg(fn, bt, A[tr], T[tr], y[tr], tgt, A[te], T[te], mods, seed=f)
        trok = logits_of(fn, a3, t3).argmax(1) == y[te]
        ctrl["fit_on_TRAIN_select_on_VAL"] = {"cfg": list(bt), "delta_pts": 100 * float(trok.mean() - base_ok.mean()), "mcnemar": mcnemar(base_ok, trok)}
        r["controls"] = ctrl; res[name] = r
        print(f"[{args.head} fold {f}] {name:5s} cfg={best} cvVal {cvbase:.4f}->{table[best]:.4f} | TEST {base_ok.mean():.4f}->{new_ok.mean():.4f} "
              f"({r['delta_pts']:+.2f} pts, McN b={r['mcnemar']['gain_b']} c={r['mcnemar']['loss_c']} p={r['mcnemar']['p']:.3f}) "
              f"W1 {r['by_W']['W1']['delta_pts']:+.2f} W2+ {r['by_W']['W2+']['delta_pts']:+.2f} | "
              + " ".join(f"{k}:{v.get('mean_delta_pts', v.get('delta_pts')):+.2f}" for k, v in ctrl.items()), flush=True)
    perclip[(f, "base")] = base_ok; perclip[(f, "W")] = W[te]
    out["folds"][f] = res; print(f"[fold {f}] diag {json.dumps(diag)}  ({time.time()-t0:.0f}s)", flush=True)

# pooled over folds (each clip is tested exactly once)
pooled = {}
for name in MODS:
    b = np.concatenate([perclip[(f, "base")] for f in folds]); n = np.concatenate([perclip[(f, name, "cf")] for f in folds])
    Wt = np.concatenate([perclip[(f, "W")] for f in folds])
    d = [out["folds"][f][name]["delta_pts"] for f in folds]
    pooled[name] = {"per_fold_delta_pts": d, "mean_delta_pts": float(np.mean(d)), "sd_delta_pts": float(np.std(d, ddof=1)) if len(d) > 1 else None,
                    "pooled_acc_base": float(b.mean()), "pooled_acc_new": float(n.mean()), "pooled_mcnemar": mcnemar(b, n),
                    "W1": {"n": int((Wt == 1).sum()), "delta_pts": 100 * float(n[Wt == 1].mean() - b[Wt == 1].mean()), "mcnemar": mcnemar(b[Wt == 1], n[Wt == 1])},
                    "W2+": {"n": int((Wt >= 2).sum()), "delta_pts": 100 * float(n[Wt >= 2].mean() - b[Wt >= 2].mean()), "mcnemar": mcnemar(b[Wt >= 2], n[Wt >= 2])}}
    # permutation test: is the per-clip change different between W1 and W2+?
    dd = n.astype(int) - b.astype(int); g = Wt >= 2; obs = dd[g].mean() - dd[~g].mean(); rng = np.random.default_rng(0)
    null = np.array([(lambda p: dd[p].mean() - dd[~p].mean())(rng.permutation(g)) for _ in range(5000)])
    pooled[name]["W2+_minus_W1_pts"] = 100 * float(obs); pooled[name]["W2+_minus_W1_perm_p"] = float((np.abs(null) >= abs(obs)).mean())
    print(f"POOLED {name}: per-fold {np.round(d, 2)} mean {np.mean(d):+.2f} | pooled {b.mean():.4f}->{n.mean():.4f} McN {pooled[name]['pooled_mcnemar']} | "
          f"W1 {pooled[name]['W1']['delta_pts']:+.2f} W2+ {pooled[name]['W2+']['delta_pts']:+.2f} (diff p={pooled[name]['W2+_minus_W1_perm_p']:.3f})")
out["pooled"] = pooled
json.dump(out, open(EXP5 + f"/proxyA_{args.head}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
np.savez(EXP5 + f"/proxyA_{args.head}_perclip.npz", **{"|".join(map(str, k)): v for k, v in perclip.items()})
