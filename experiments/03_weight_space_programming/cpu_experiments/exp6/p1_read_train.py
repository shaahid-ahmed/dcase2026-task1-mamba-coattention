"""Phase 1a: READ. Weight-only + TRAIN-split analyses (free under the protocol; no VAL/TEST forward passes here)."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *
m = base_model(); sd = m.state_dict(); out = {}
print("float scalars total", n_params(m), " trainable(no running stats)", n_params(m, True))
# ---------------- 1. weight spectra ----------------
print("\n== Linear layer spectra ==")
spec = {}
for name, mod in m.named_modules():
    if isinstance(mod, torch.nn.Linear):
        W = mod.weight.detach().numpy(); s = np.linalg.svd(W, compute_uv=False)
        e = s ** 2 / (s ** 2).sum(); erank = float(np.exp(-(e * np.log(e + 1e-12)).sum()))
        k90 = int(np.searchsorted(np.cumsum(e), 0.9) + 1)
        spec[name] = dict(shape=W.shape, fro=float(np.linalg.norm(W)), s1=float(s[0]), stable_rank=float((s ** 2).sum() / s[0] ** 2),
                          eff_rank=erank, k90=k90, minrank=min(W.shape), s_last=float(s[-1]), bias_norm=float(mod.bias.norm()))
        print(f"{name:55s} {str(W.shape):12s} fro={spec[name]['fro']:6.2f} s1={s[0]:6.2f} srank={spec[name]['stable_rank']:6.1f} erank={erank:6.1f} k90={k90:4d}/{min(W.shape)} smin={s[-1]:.3f}")
out["spectra"] = spec
# ---------------- 2. train forward with capture ----------------
lg, act = run(m, "train", capture=True); ytr = Y["train"]; pred = lg.argmax(1)
print("\ntrain acc", (pred == ytr).mean())
# branch-only (gate forced) on train
def forced(split, w):
    with torch.no_grad():
        fa = m.audio_emb_extractor(A[split]); ft = m.text_emb_extractor(T[split]); fused = w * fa + (1 - w) * ft
        z = m.latent_projector(fused)
        for b in m.residual_classifier: z = b(z)
        return m.class_predictor(z).numpy()
la, lt = forced("train", 1.0), forced("train", 0.0)
pa, pt = la.argmax(1), lt.argmax(1)
print("train audio-only(w=1) acc", (pa == ytr).mean(), " text-only(w=0) acc", (pt == ytr).mean(),
      " disagree(a vs t)", (pa != pt).mean(), " oracle", ((pa == ytr) | (pt == ytr)).mean())
# ---------------- 3. BN variance shift (input stats of each BN at eval on train vs running stats) ----------------
print("\n== BN: eval-mode train input stats vs running stats (ratio var_eval/running_var; mean shift in running-sd units) ==")
stats = {}
hooks = []
def mk(name):
    def h(mod, inp, outp):
        x = inp[0].detach()
        stats[name] = (x.mean(0).numpy(), x.var(0, unbiased=False).numpy())
    return h
for name, mod in m.named_modules():
    if isinstance(mod, torch.nn.BatchNorm1d): hooks.append(mod.register_forward_hook(mk(name)))
run(m, "train")
for h in hooks: h.remove()
bnres = {}
for name, mod in m.named_modules():
    if isinstance(mod, torch.nn.BatchNorm1d):
        mu, var = stats[name]; rm, rv = mod.running_mean.numpy(), mod.running_var.numpy()
        r = var / (rv + 1e-5); sh = (mu - rm) / np.sqrt(rv + 1e-5)
        bnres[name] = dict(var_ratio_median=float(np.median(r)), var_ratio_mean=float(r.mean()), mean_shift_abs_median=float(np.median(np.abs(sh))))
        print(f"{name:50s} var_ratio median={np.median(r):.3f} mean={r.mean():.3f} | |mean shift| median={np.median(np.abs(sh)):.3f} sd")
out["bn_train"] = bnres
# ---------------- 4. dead / saturated units ----------------
print("\n== LeakyReLU unit activity on TRAIN (fraction of samples with positive pre-activation) ==")
for k in ["lp1", "lp4", "lp7", "rc0", "rc1", "cp_h"]:
    x = act[k]; posfrac = (x > 0).mean(0)
    print(f"{k:5s} dim={x.shape[1]:4d} dead(<1% pos)={(posfrac<0.01).sum():3d} always-on(>99%)={(posfrac>0.99).sum():3d} median pos frac={np.median(posfrac):.2f}")
x = act["cp_h"]; print("cp_h (32-d bottleneck) per-unit pos frac:", np.round((x > 0).mean(0), 2))
# ---------------- 5. fusion geometry ----------------
fa, ft, g = act["fa"], act["ft"], act["gate"]
cos = (fa * ft).sum(1) / (np.linalg.norm(fa, axis=1) * np.linalg.norm(ft, axis=1))
print(f"\ngate audio mean={g[:,0].mean():.4f} sd={g[:,0].std():.4f} min={g[:,0].min():.3f} max={g[:,0].max():.3f}")
print(f"||fa|| mean={np.linalg.norm(fa,axis=1).mean():.2f}  ||ft|| mean={np.linalg.norm(ft,axis=1).mean():.2f}  cos(fa,ft) mean={cos.mean():.3f} sd={cos.std():.3f}")
mua = np.stack([fa[ytr == c].mean(0) for c in range(23)]); mut = np.stack([ft[ytr == c].mean(0) for c in range(23)])
cc = (mua * mut).sum(1) / (np.linalg.norm(mua, axis=1) * np.linalg.norm(mut, axis=1))
print("per-class cos(audio class-mean, text class-mean):", np.round(cc, 2))
# how linear is the downstream: logits(0.5fa+0.5ft) vs mean of branch logits
lin = 0.5 * la + 0.5 * lt
print("agreement argmax(fused) vs argmax(avg of branch logits) on train:", (lin.argmax(1) == pred).mean())
# ---------------- 6. per class / prior / bias ----------------
cnt = {s: np.bincount(Y[s], minlength=23) for s in ("train", "val", "test")}
b = m.class_predictor[3].bias.detach().numpy(); W = m.class_predictor[3].weight.detach().numpy()
prior = cnt["train"] / cnt["train"].sum()
print("\nclass  ntr  nval ntest  train_acc  final_bias  ||W_c||  log_prior")
for c in range(23):
    msk = ytr == c
    print(f"{CLASSES[c]:6s} {cnt['train'][c]:4d} {cnt['val'][c]:4d} {cnt['test'][c]:4d}   {(pred[msk]==c).mean():.3f}     {b[c]:+.3f}    {np.linalg.norm(W[c]):.2f}   {np.log(prior[c]):+.2f}")
print("corr(final bias, log prior) =", np.corrcoef(b, np.log(prior))[0, 1], " corr(||W_c||, log prior) =", np.corrcoef(np.linalg.norm(W, axis=1), np.log(prior))[0, 1])
# ---------------- 7. train confusion top pairs and margins ----------------
from collections import Counter
cf = Counter((CLASSES[a], CLASSES[p]) for a, p in zip(ytr, pred) if a != p)
print("\ntop train confusions (true->pred):", cf.most_common(12))
srt = np.sort(lg, 1); margin = srt[:, -1] - srt[:, -2]
print(f"train logit margin median={np.median(margin):.2f}  10%={np.percentile(margin,10):.2f}; max logit median={np.median(srt[:,-1]):.2f}")
print("train softmax max-prob median", np.median(np.exp(srt[:, -1] - np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1)) - lg.max(1))))
# group-level (top-class) errors
grp = np.array([c.split('-')[0] for c in CLASSES])
err = pred != ytr
print("train errors within same top-level group:", (grp[pred[err]] == grp[ytr[err]]).mean(), " n errors", err.sum())
np.savez(OUT + "/p1_train_acts.npz", **act, y=ytr, la=la, lt=lt)
json.dump(out, open(OUT + "/p1_read_train.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else list(o))
