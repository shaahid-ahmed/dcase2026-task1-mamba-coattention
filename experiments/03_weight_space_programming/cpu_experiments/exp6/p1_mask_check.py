"""Phase 1c (TRAIN only, free): is the BN running-stat mismatch explained by the training-time input masking
(HATRDataset aug=True, mask_pct=0.7: zero k~U{1..358} of 512 dims per branch, no rescale; noise 1e-4)?
Compare eval-mode BN-input statistics vs running stats under: clean, simulated training masking, mean-field scaling s."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *
m = base_model(); g = torch.Generator().manual_seed(0)
def mask(x):
    n, d = x.shape; k = torch.randint(1, int(d * 0.7) + 1, (n,), generator=g)
    r = torch.rand(n, d, generator=g).argsort(1); keep = (r >= k[:, None]).float()
    return x * keep + 1e-4 * torch.randn(n, d, generator=g)
def bn_ratios(a, t):
    stats = {}; hooks = []
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            hooks.append(mod.register_forward_hook(lambda mod, i, o, name=name: stats.__setitem__(name, (i[0].mean(0), i[0].var(0, unbiased=False)))))
    lg = run(m, "train", a=a, t=t)
    for h in hooks: h.remove()
    out = {}
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mu, v = stats[name]; out[name] = (float((v / (mod.running_var + 1e-5)).median()), float(((mu - mod.running_mean).abs() / (mod.running_var + 1e-5).sqrt()).median()))
    return out, float((lg.argmax(1) == Y["train"]).mean())
a, t = A["train"], T["train"]
conds = {"clean": (a, t), "train-mask(sim)": (mask(a), mask(t))}
for s in (0.65, 0.8, 0.9): conds[f"meanfield s={s}"] = (a * s, t * s)
res = {k: bn_ratios(*v) for k, v in conds.items()}
names = list(res["clean"][0])
print("BN layer".ljust(46) + "".join(k[:16].rjust(18) for k in conds))
for n_ in names:
    print(n_[:45].ljust(46) + "".join(f"{res[k][0][n_][0]:7.2f}/{res[k][0][n_][1]:5.2f}    " for k in conds))
print("TRAIN acc".ljust(46) + "".join(f"{res[k][1]:18.4f}" for k in conds))
print("(cells: median var_ratio eval/running / median |mean shift| in running-sd units)")
