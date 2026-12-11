"""Test forward-pass hypotheses for one branch by matching BN running stats.
Generate synthetic inputs from the input-BN running stats (diag Gaussian), propagate in
'train-mode' (batch statistics) and compare batch mean/var at each BN with stored running stats."""
import numpy as np, torch, itertools, sys
torch.manual_seed(0)
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
M = {m: {k: torch.tensor(v) for k, v in np.load(D + f"model_{m}.npz").items()} for m in [1, 2]}

def P(m, i): return M[m][f"p{i:03d}"].double()

def corr(a, b):
    a = a.flatten() - a.mean(); b = b.flatten() - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))

ACTS = {
    'relu': torch.relu, 'gelu': torch.nn.functional.gelu, 'silu': torch.nn.functional.silu,
    'elu': torch.nn.functional.elu, 'lrelu': lambda x: torch.nn.functional.leaky_relu(x, 0.01),
    'tanh': torch.tanh, 'none': lambda x: x,
}

def bn_eval(x, g, b, rm, rv, eps=1e-5):
    return (x - rm) / torch.sqrt(rv + eps) * g + b

def bn_train(x, g, b, eps=1e-5):
    mu = x.mean(0); var = x.var(0, unbiased=False)
    return (x - mu) / torch.sqrt(var + eps) * g + b, mu, x.var(0, unbiased=True)

def branch(m, base, x, act, act_after_proj=True, post_res_act=True, head_act=True, mode='train'):
    """base = index offset of the branch (0 for A, 58 for B). Returns list of (name, batch_mean, batch_var, stored_rm, stored_rv)."""
    rec = []
    def bn(z, gi):
        g, b, rm, rv = P(m, gi), P(m, gi+1), P(m, gi+2), P(m, gi+3)
        if mode == 'train':
            out, mu, var = bn_train(z, g, b)
            rec.append((f"p{gi:03d}", mu, var, rm, rv))
            return out
        else:
            rec.append((f"p{gi:03d}", z.mean(0), z.var(0), rm, rv))
            return bn_eval(z, g, b, rm, rv)
    x = bn_eval(x, P(m, base+48), P(m, base+49), P(m, base+50), P(m, base+51))  # input BN (eval: we generated x from its stats)
    h = x @ P(m, base+0).T + P(m, base+1)
    if act_after_proj: h = act(h)
    for blk in range(3):
        o = base + 2 + 14*blk
        z = h @ P(m, o).T + P(m, o+1)
        z = act(bn(z, o+4))
        z = z @ P(m, o+2).T + P(m, o+3)
        z = bn(z, o+9)
        h = h + z
        if post_res_act: h = act(h)
    z = h @ P(m, base+44).T + P(m, base+45)
    if head_act: z = act(z)
    z = z @ P(m, base+46).T + P(m, base+47)
    z = bn(z, base+53)
    return z, rec

def score(rec):
    out = []
    for name, mu, var, rm, rv in rec:
        out.append((name, corr(mu, rm), float((mu - rm).abs().mean() / rm.abs().mean()), corr(var.log(), rv.log()), float((var / rv).mean())))
    return out

N = 20000
for m in [2, 1]:
    for base in ([0] if m == 2 else [0, 58]):
        rm, rv = P(m, base+50), P(m, base+51)
        x = rm + torch.randn(N, 512, dtype=torch.float64) * rv.sqrt()
        print(f"\n######## model_{m} branch base={base}")
        results = []
        for actn, aap, pra, ha in itertools.product(['relu', 'gelu', 'silu', 'elu', 'lrelu', 'tanh', 'none'], [True, False], [True, False], [True, False]):
            _, rec = branch(m, base, x, ACTS[actn], aap, pra, ha)
            sc = score(rec)
            mc = np.mean([s[1] for s in sc]); vr = np.mean([abs(np.log(s[4])) for s in sc]); vc = np.mean([s[3] for s in sc])
            results.append((mc, vc, vr, actn, aap, pra, ha, sc))
        results.sort(key=lambda r: -r[0])
        for r in results[:12]:
            print(f"meanCorr={r[0]:.3f} logvarCorr={r[1]:.3f} |log var ratio|={r[2]:.3f} act={r[3]} act_after_proj={r[4]} post_res_act={r[5]} head_act={r[6]}")
        print("worst few:")
        for r in results[-3:]:
            print(f"meanCorr={r[0]:.3f} logvarCorr={r[1]:.3f} |log var ratio|={r[2]:.3f} act={r[3]} act_after_proj={r[4]} post_res_act={r[5]} head_act={r[6]}")
        print("per-BN detail for best:")
        for s in results[0][7]:
            print(f"   {s[0]} meanCorr={s[1]:+.3f} relMeanErr={s[2]:.3f} logvarCorr={s[3]:+.3f} var ratio(batch/stored)={s[4]:.3f}")
