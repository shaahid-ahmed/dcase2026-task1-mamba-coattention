# P05: blend of two label-free corrections, b = s * (w * b_match + (1 - w) * b_plugin)
#   b_match : converged hard argmax-frequency matching to the training prior (as P02)
#   b_plugin: coordinate ascent on expected hierarchical F1 with soft labels softmax(2 * L / sd) (as P04, beta fixed at 2)
# theta = (w, s). w = 1 is pure matching, w = 0 is pure plug-in.
import numpy as np
GRID = [(w, s) for w in (0.0, 0.33, 0.67, 1.0) for s in (0.75, 1.0, 1.25)]
BETA = 2.0
_CACHE = {}

def _credit(top):
    K = len(top)
    return np.array([[1.0 if a == b else (0.375 if top[a] == top[b] else 0.0) for b in range(K)] for a in range(K)])

def _match(L, counts, iters=60, step=0.5):
    p = np.asarray(counts, float) + 1; lp = np.log(p / p.sum()); b = np.zeros(L.shape[1])
    for _ in range(iters):
        q = np.bincount((L + b).argmax(1), minlength=L.shape[1]) + 1.0
        b = b + step * (lp - np.log(q / q.sum())); b = b - b.mean()
    return b

def _softhf(L, b, P, C, E):
    O = E[(L + b).argmax(1)]; M = P.T @ O; npred, ntrue = O.sum(0), P.sum(0); MC = M * C
    pr = np.where(npred > 0, MC.sum(0) / np.maximum(npred, 1e-9), 0.0); rc = MC.sum(1) / np.maximum(ntrue, 1e-9)
    F = np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0.0); return F.mean()

def _plugin(L, top, beta=BETA):
    K = L.shape[1]; C = _credit(top); E = np.eye(K)
    Lc = L - L.mean(1, keepdims=True); sd = Lc.std()
    Z = beta * Lc / sd; Z = Z - Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True)
    b = np.zeros(K); cur = _softhf(L, b, P, C, E)
    for step in (0.4, 0.2, 0.1, 0.05):
        for _ in range(3):
            improved = False
            for c in range(K):
                for d in (step, -step):
                    b2 = b.copy(); b2[c] += d * sd; v = _softhf(L, b2, P, C, E)
                    if v > cur + 1e-9: b, cur, improved = b2, v, True; break
            if not improved: break
    return b - b.mean()

def bias(info, theta):
    w, s = theta; key = (info["fold"], info["seed"])
    if key not in _CACHE:
        L = np.asarray(info["val_logits"], float)
        _CACHE[key] = (_match(L, info["train_counts"]), _plugin(L, list(info["top_level"])))
    bm, bp = _CACHE[key]
    return s * (w * bm + (1 - w) * bp)
