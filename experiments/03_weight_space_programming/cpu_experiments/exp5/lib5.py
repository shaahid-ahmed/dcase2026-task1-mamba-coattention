"""Closed-form residual init: shared pieces.

A residual module adds  r(x) = phi(x) @ R + b  to an input embedding x (audio or text) of a FROZEN head.
R, b are solved in closed form (ridge) to regress a per-clip target displacement delta_i:
  grad     : delta = J^T (y - p)              = -dCE/dx   (one first-order step, head-aware)
  gn       : delta = J^T (J J^T + mu I)^-1 (y - p)   (damped Gauss-Newton / min-norm logit step, head-aware)
  centroid : delta = mu_{y} - x               (NCM/LDA-style pull to the class mean of the fit set; head-free)
phi: 'lin' (x itself) or 'rff' (frozen random ReLU features, 2048 wide; analogue of frozen random module internals).
Applied as x' = x + s * r(x); s=0 is the zero-init baseline. Hyper-parameters (target, phi, alpha, s) are chosen
by 5-fold cross-fitting INSIDE the fit split (val), then refit on the whole fit split; test is never used to select.
"""
import numpy as np, torch
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold

TARGETS = ("grad", "gn", "centroid")
PHIS = ("lin", "rff")
ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0)
SCALES = (0.0,) + tuple(2.0 ** k for k in range(-4, 7))   # 0, 1/16 .. 64


def softmax_np(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def logits_of(fn, a, t, bs=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(a), bs):
            out.append(fn(torch.as_tensor(a[i:i + bs]), torch.as_tensor(t[i:i + bs])).numpy())
    return np.concatenate(out)


def jacobian(fn, a, t, wrt):
    """Per-sample d logits / d x (n, C, d). Head is in eval mode, so samples are independent and the
    gradient of logits[:, c].sum() w.r.t. the batch input gives row c of every sample's Jacobian."""
    a = torch.as_tensor(a).clone().requires_grad_(wrt == "a"); t = torch.as_tensor(t).clone().requires_grad_(wrt == "t")
    x = a if wrt == "a" else t
    lg = fn(a, t); C = lg.shape[1]; J = []
    for c in range(C):
        g, = torch.autograd.grad(lg[:, c].sum(), x, retain_graph=c < C - 1); J.append(g)
    return torch.stack(J, 1).detach().numpy(), lg.detach().numpy()


def head_targets(fn, a, t, y, wrt, C=23):
    """grad and gn targets for every row (no cross-sample information is used)."""
    J, lg = jacobian(fn, a, t, wrt)
    r = np.eye(C, dtype=np.float32)[y] - softmax_np(lg)
    grad = np.einsum("ncd,nc->nd", J, r)
    JJ = np.einsum("ncd,ned->nce", J, J); mu = 0.1 * np.trace(JJ, axis1=1, axis2=2) / C
    sol = np.linalg.solve(JJ + mu[:, None, None] * np.eye(C)[None], r[..., None])[..., 0]
    gn = np.einsum("ncd,nc->nd", J, sol)
    return {"grad": grad.astype(np.float32), "gn": gn.astype(np.float32), "rnorm": np.linalg.norm(r, axis=1)}


def centroid_target(x_fit, y_fit, x, y, C=23):
    mu = np.stack([x_fit[y_fit == c].mean(0) if (y_fit == c).any() else x_fit.mean(0) for c in range(C)])
    return (mu[y] - x).astype(np.float32)


class Phi:
    def __init__(self, kind, x_fit, seed=0, width=2048):
        self.kind = kind
        if kind == "rff":
            self.m, self.s = x_fit.mean(0), x_fit.std(0) + 1e-6
            g = np.random.default_rng(seed); d = x_fit.shape[1]
            self.G = (g.standard_normal((d, width)) / np.sqrt(d)).astype(np.float32)
            self.c = g.uniform(-1, 1, width).astype(np.float32)

    def __call__(self, x):
        if self.kind == "lin": return x
        return np.maximum(((x - self.m) / self.s) @ self.G + self.c, 0).astype(np.float32)


def ridge(F, D, alpha):
    """min ||Fc R - Dc||^2 + lam ||R||^2 with unpenalised intercept; lam = alpha * tr(Fc^T Fc)/d."""
    fm, dm = F.mean(0), D.mean(0); Fc, Dc = F - fm, D - dm
    n, d = Fc.shape; lam = alpha * (Fc ** 2).sum() / d
    if d <= n: R = np.linalg.solve(Fc.T @ Fc + lam * np.eye(d), Fc.T @ Dc)
    else:      R = Fc.T @ np.linalg.solve(Fc @ Fc.T + lam * np.eye(n), Dc)
    return R.astype(np.float32), (dm - fm @ R).astype(np.float32)


def mcnemar(base_ok, new_ok):
    b = int((~base_ok & new_ok).sum()); c = int((base_ok & ~new_ok).sum())
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"gain_b": b, "loss_c": c, "p": p}


def fit_predict(kind_t, kind_phi, alpha, x_fit, y_fit, tgt_fit, x_ev, seed=0):
    """Fit residual on fit rows, return residual for eval rows (and the fitted R, b)."""
    phi = Phi(kind_phi, x_fit, seed=seed)
    D = centroid_target(x_fit, y_fit, x_fit, y_fit) if kind_t == "centroid" else tgt_fit[kind_t]
    R, b = ridge(phi(x_fit), D, alpha)
    return phi(x_ev) @ R + b, (phi, R, b)


def select(fn, A, T, y, tg, mods, seed=0, n_inner=5, labels_for_score=None):
    """5-fold cross-fitting inside the fit split. tg[mod] = head targets for all fit rows (from head_targets).
    mods: ('a',), ('t',) or ('a','t'). Returns best config and the full CV table.
    labels_for_score: labels used to score the CV accuracy (== y normally; shuffled y for the shuffled pipeline)."""
    ys = y if labels_for_score is None else labels_for_score
    skf = StratifiedKFold(n_inner, shuffle=True, random_state=seed)
    folds = list(skf.split(A, ys))
    X = {"a": A, "t": T}
    table = {}
    for kt in TARGETS:
        for kp in PHIS:
            for al in ALPHAS:
                resid = {m: np.zeros_like(X[m]) for m in mods}
                for fi, ev in folds:
                    for m in mods:
                        tf = {k: v[fi] for k, v in tg[m].items() if k in ("grad", "gn")}
                        resid[m][ev], _ = fit_predict(kt, kp, al, X[m][fi], y[fi], tf, X[m][ev], seed=seed)
                for s in SCALES:
                    a2 = A + s * resid["a"] if "a" in mods else A
                    t2 = T + s * resid["t"] if "t" in mods else T
                    table[(kt, kp, al, s)] = float((logits_of(fn, a2, t2).argmax(1) == ys).mean())
    base = table[(TARGETS[0], PHIS[0], ALPHAS[0], 0.0)]
    # best CV accuracy; ties -> smaller s (closest to zero-init), then larger alpha (more regularised)
    best = max(table, key=lambda k: (round(table[k], 6), -k[3], k[2]))
    return best, table, base


def apply_cfg(fn, cfg, A_fit, T_fit, y_fit, tg_fit, A_ev, T_ev, mods, seed=0):
    kt, kp, al, s = cfg; X_fit = {"a": A_fit, "t": T_fit}; X_ev = {"a": A_ev, "t": T_ev}; out = {}; parts = {}
    for m in mods:
        tf = {k: v for k, v in tg_fit[m].items() if k in ("grad", "gn")}
        r, parts[m] = fit_predict(kt, kp, al, X_fit[m], y_fit, tf, X_ev[m], seed=seed); out[m] = r
    a2 = A_ev + s * out["a"] if "a" in mods else A_ev
    t2 = T_ev + s * out["t"] if "t" in mods else T_ev
    return a2, t2, out, parts
