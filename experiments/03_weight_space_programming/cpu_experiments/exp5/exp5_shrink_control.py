"""Extra label-free control for proxy A (Kucukoglu, 5 folds): x' = x + s (mean_VAL(x) - x), i.e. shrink every embedding
toward the VAL mean (what a centroid-target residual degenerates to when labels carry no information), s chosen on VAL
accuracy from the same grid (s=0 allowed); plus a paired McNemar of the closed-form arm vs this control on TEST."""
import sys, json, numpy as np, torch
EXP5 = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp5"
sys.path.insert(0, EXP5); sys.path.insert(0, EXP5.replace("exp5", "exp"))
from lib5 import logits_of, mcnemar, SCALES
from common import data, load, split_idx
ids, A, T, y = data(); PC = np.load(EXP5 + "/proxyA_kuc_perclip.npz")
out = {}; allb, alls, allc = {k: [] for k in ("audio", "text", "both")}, {k: [] for k in ("audio", "text", "both")}, {k: [] for k in ("audio", "text", "both")}
for f in range(5):
    m = load(f); fn = lambda a, t: m(audio_emb=a, text_emb=t)[1]
    va, te = split_idx(f, ids, "val"), split_idx(f, ids, "test")
    base = logits_of(fn, A[te], T[te]).argmax(1) == y[te]
    for name, mods in (("audio", "a"), ("text", "t"), ("both", "at")):
        ma, mt = A[va].mean(0), T[va].mean(0)
        def tr(s, Ax, Tx): return (Ax + s * (ma - Ax) if "a" in mods else Ax), (Tx + s * (mt - Tx) if "t" in mods else Tx)
        sc = {s: (logits_of(fn, *tr(s, A[va], T[va])).argmax(1) == y[va]).mean() for s in SCALES if s <= 1}
        sb = max(sc, key=lambda s: (round(sc[s], 6), -s))
        ok = logits_of(fn, *tr(sb, A[te], T[te])).argmax(1) == y[te]
        cf = PC[f"{f}|{name}|cf"]
        out.setdefault(name, {})[f] = {"s": sb, "val_acc": float(sc[sb]), "val_base": float(sc[0.0]), "test_delta_pts": 100 * float(ok.mean() - base.mean()),
                                       "cf_delta_pts": 100 * float(cf.mean() - base.mean()), "cf_vs_shrink_mcnemar": mcnemar(ok, cf)}
        allb[name].append(base); alls[name].append(ok); allc[name].append(cf)
        print(f"fold {f} {name:5s} shrink s={sb} TEST {100*(ok.mean()-base.mean()):+.2f} | closed-form {100*(cf.mean()-base.mean()):+.2f} | CF vs shrink McN {out[name][f]['cf_vs_shrink_mcnemar']}", flush=True)
for name in allb:
    b, s, c = (np.concatenate(v[name]) for v in (allb, alls, allc))
    out[name]["pooled"] = {"shrink_delta_pts": 100 * float(s.mean() - b.mean()), "shrink_vs_base": mcnemar(b, s), "cf_vs_shrink": mcnemar(s, c)}
    print(f"POOLED {name}: shrink {100*(s.mean()-b.mean()):+.2f} (vs base {mcnemar(b, s)}) | CF minus shrink {100*(c.mean()-s.mean()):+.2f} McN {mcnemar(s, c)}")
json.dump(out, open(EXP5 + "/shrink_control_kuc.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
