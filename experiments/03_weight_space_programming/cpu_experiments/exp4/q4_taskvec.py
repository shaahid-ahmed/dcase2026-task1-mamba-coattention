"""Q4: task-vector arithmetic, ONLY for fold 0 both-mode, where the common init can be reconstructed exactly
(train_test.py: set_seed(1821) once, then the first model built is mode=both fold 0; init_weights() is a no-op).
Folds 1-4 have no recoverable common base -> skipped. lambda / BN option selected on val, reported on test."""
import json, random
from lib4 import *
import torch.nn.functional as F

f, mode = 0, "both"; sp = perm_spec(mode)
random.seed(1821); np.random.seed(1821); torch.manual_seed(1821)
init0 = {k: v.clone() for k, v in make_model(mode).state_dict().items()}
s = splits(V_BASE, f, mode)
members = V_SAME
sds = {v: shared_sd(v, f, mode) for v in members}
for v in members: assert all(np.array_equal(splits(v, f, mode)[k], s[k]) for k in s)

def ev(sd, reset):
    if reset: sd = bn_reset(sd, s["train"], mode)
    m = build(sd, mode); lv, lt = logits(m, s["val"], mode), logits(m, s["test"], mode)
    return dict(val=acc(lv, s["val"]), test=acc(lt, s["test"]), pred=lt.argmax(1).numpy())

LEARN = [k for k in init0 if init0[k].is_floating_point() and "running_" not in k]
tau = {v: {k: sds[v][k] - init0[k] for k in LEARN} for v in members}
avg_bn = lerp([sds[v] for v in members], [1 / len(members)] * len(members))  # averaged running stats

def from_tv(tv, lam):
    out = {k: (init0[k] + lam * tv[k] if k in tv else avg_bn[k].clone()) for k in init0}
    return out

def ties(taus, k_frac=0.2):
    """TIES-merging: trim to top-k% magnitude per task vector, elect sign by summed mass, disjoint mean."""
    out = {}
    for k in LEARN:
        T = torch.stack([t[k].flatten() for t in taus])
        thr = T.abs().quantile(1 - k_frac, dim=1, keepdim=True) if T.shape[1] > 1 else torch.zeros(len(taus), 1)
        T = torch.where(T.abs() >= thr, T, torch.zeros_like(T))
        sgn = torch.sign(T.sum(0)); agree = (torch.sign(T) == sgn) & (T != 0)
        out[k] = ((T * agree).sum(0) / agree.sum(0).clamp(min=1)).reshape(init0[k].shape)
    return out

rows = []
def rec(name, r, **kw):
    rows.append(dict(method=name, val=r["val"], test=r["test"], **kw)); print(f"{name:50s} val={r['val']:.2f} test={r['test']:.2f} {kw}")

base_r = ev(sds[V_BASE], False)
for v in members: rec(f"single:{SHORT[v]}", ev(sds[v], False))
rec("init (lambda=0)", ev(init0, False))
tsum = {k: sum(tau[v][k] for v in members) for k in LEARN}
tties = ties([tau[v] for v in members])
grid = [0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
cands = {}
for nm, tv, lams in [("TA_sum", tsum, grid), ("TIES20", tties, [0.5, 0.8, 1.0, 1.2, 1.5, 2.0])]:
    for lam in lams:
        for reset in (False, True):
            r = ev(from_tv(tv, lam), reset); key = f"{nm} lam={lam}" + ("+BNreset" if reset else "+BNavg")
            cands[key] = r; rec(key, r)
sel = max(cands, key=lambda k: cands[k]["val"]); rec("TA/TIES best (val-selected)", cands[sel], chosen=sel)
# matched-norm noise control around the baseline for the selected merge
selsd = from_tv(tsum if sel.startswith("TA") else tties, float(sel.split("lam=")[1].split("+")[0]))
nz = [ev(noise_like_delta(sds[V_BASE], selsd, sd_, sp), "BNreset" in sel) for sd_ in range(3)]
rec("noise_ctrl(norm of selected TA/TIES - base)", dict(val=np.mean([x["val"] for x in nz]), test=np.mean([x["test"] for x in nz])))
# McNemar exact test selected vs baseline single
from scipy.stats import binomtest
y = D()["y"][s["test"]]; a = base_r["pred"] == y; b = cands[sel]["pred"] == y
n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
p = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
print(f"McNemar selected vs base single: base-only-correct={n01} merge-only-correct={n10} p={p:.3g}")
json.dump(dict(rows=rows, mcnemar=dict(n01=n01, n10=n10, p=p)), open(S + "/exp4/q4_results.json", "w"), indent=1)
