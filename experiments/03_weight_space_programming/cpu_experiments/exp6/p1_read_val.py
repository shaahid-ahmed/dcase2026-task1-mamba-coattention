"""Phase 1b: READ on VAL. Uses 3 ledgered VAL evaluations:
 #1 baseline (all intermediates captured), #2 gate forced to audio (w=1), #3 gate forced to text (w=0)."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *
from collections import Counter
m = base_model()
note("Phase 1b start: baseline VAL read (#1) and forced-gate branch reads (#2 audio w=1, #3 text w=0).")
acc, pv, lgv = val_eval(m, "baseline", "unedited fold-0 'both' head", m0=m)
_, act = run(m, "val", capture=True)            # same forward pass (deterministic); capture intermediates
np.savez(OUT + "/p1_val_acts.npz", **act)
def forced(w):
    def f(split):
        with torch.no_grad():
            fa = m.audio_emb_extractor(A[split]); ft = m.text_emb_extractor(T[split]); fused = w * fa + (1 - w) * ft
            z = m.latent_projector(fused)
            for b in m.residual_classifier: z = b(z)
            return m.class_predictor(z).numpy()
    return f
_, pa, la = val_eval(None, "read:gate_forced_audio(w=1)", "fused=fa (read-only probe, not a candidate)", logits_fn=forced(1.0))
_, pt, lt = val_eval(None, "read:gate_forced_text(w=0)", "fused=ft (read-only probe, not a candidate)", logits_fn=forced(0.0))
np.savez(OUT + "/p1_val_branch_logits.npz", la=la, lt=lt, lf=lgv)
yv = Y["val"]; cb, ca, ct = pv == yv, pa == yv, pt == yv
print(f"\nVAL fused {cb.mean():.4f} audio-only {ca.mean():.4f} text-only {ct.mean():.4f} oracle(a|t) {(ca|ct).mean():.4f} oracle(a|t|f) {(ca|ct|cb).mean():.4f}")
one = ca ^ ct; both = ca & ct; none = ~ca & ~ct
print(f"exactly-one-branch-right n={one.sum()} fused right on these {cb[one].mean():.3f} | both right n={both.sum()} fused right {cb[both].mean():.3f} | neither n={none.sum()} fused right {cb[none].mean():.3f}")
print(f"errors decomposition: fused errors={(~cb).sum()}: with exactly one branch right {(~cb & one).sum()}, both branches right {(~cb & both).sum()}, neither {(~cb & none).sum()}")
# compare to TRAIN
tr = np.load(OUT + "/p1_train_acts.npz"); ytr = tr["y"]; ptr = tr["logits"].argmax(1); patr = tr["la"].argmax(1); pttr = tr["lt"].argmax(1)
ca2, ct2, cb2 = patr == ytr, pttr == ytr, ptr == ytr; one2 = ca2 ^ ct2
print(f"TRAIN: exactly-one-right n={one2.sum()} ({one2.mean():.3f}) fused right on these {cb2[one2].mean():.3f}")
# when exactly one is right on VAL, does fused follow the more confident branch?
def conf(l): p = np.exp(l - l.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return p.max(1)
d = conf(la) - conf(lt)
print(f"VAL one-right: audio right & audio more confident: {((ca&~ct)&(d>0)).sum()}/{(ca&~ct).sum()}; text right & text more confident {((ct&~ca)&(d<0)).sum()}/{(ct&~ca).sum()}")
print(f"VAL fused follows audio-pred {(pv==pa)[one].mean():.3f} text-pred {(pv==pt)[one].mean():.3f} neither {((pv!=pa)&(pv!=pt))[one].mean():.3f} (on one-right subset)")
# ---- label-free train vs val distribution comparisons ----
print("\n== label-free train vs val activation statistics ==")
for k in ["fa", "ft", "fused", "lp7", "rc1", "cp_h"]:
    xt, xv = tr[k], act[k]
    print(f"{k:6s} ||x|| train {np.linalg.norm(xt,axis=1).mean():6.2f} val {np.linalg.norm(xv,axis=1).mean():6.2f} | "
          f"||x-mu_tr|| train {np.linalg.norm(xt-xt.mean(0),axis=1).mean():6.2f} val {np.linalg.norm(xv-xt.mean(0),axis=1).mean():6.2f}")
def marg(l): s = np.sort(l, 1); return s[:, -1] - s[:, -2]
print(f"logit margin median train {np.median(marg(tr['logits'])):.2f} val {np.median(marg(lgv)):.2f}; val correct {np.median(marg(lgv)[cb]):.2f} val wrong {np.median(marg(lgv)[~cb]):.2f}")
print(f"solo-branch margin median: train audio {np.median(marg(tr['la'])):.2f} val audio {np.median(marg(la)):.2f} | train text {np.median(marg(tr['lt'])):.2f} val text {np.median(marg(lt)):.2f}")
# ---- class structure on VAL ----
cnt_true = np.bincount(yv, minlength=23); cnt_pred = np.bincount(pv, minlength=23)
print("\nclass  n_val  n_pred  pred/true  val_acc  audio_acc text_acc")
for c in range(23):
    mk = yv == c
    print(f"{CLASSES[c]:6s} {cnt_true[c]:4d}  {cnt_pred[c]:4d}   {cnt_pred[c]/cnt_true[c]:.2f}     {cb[mk].mean():.3f}    {ca[mk].mean():.3f}     {ct[mk].mean():.3f}")
cf = Counter((CLASSES[a], CLASSES[p]) for a, p in zip(yv, pv) if a != p)
print("\ntop VAL confusions (true->pred):", cf.most_common(15))
grp = np.array([c.split('-')[0] for c in CLASSES]); err = ~cb
print("VAL errors within same top-level group:", (grp[pv[err]] == grp[yv[err]]).mean(), " n errors", err.sum())
# group-level accuracy
print("VAL top-level group accuracy:", (grp[pv] == grp[yv]).mean())
