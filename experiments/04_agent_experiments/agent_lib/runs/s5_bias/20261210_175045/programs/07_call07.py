# P06: plug-in expected-hF1 optimisation with PRIOR-CORRECTED soft labels.
# Soft labels P = softmax(beta * L / sd), then EM-style prior correction (Saerens et al.) so their mean equals the
# training class prior: P <- P * w / rowsum, w <- w * p_train / mean(P), iterated. Then coordinate ascent of the
# 23 biases on hierarchical F1 (credit 1 / 0.375 / 0) computed from the soft confusion matrix.
# theta = (beta, shrink).
import numpy as np
GRID = [(be, s) for be in (1.0, 2.0, 3.0, 5.0) for s in (0.5, 0.75, 1.0)]
_CACHE = {}

def _credit(top):
    K = len(top)
    return np.array([[1.0 if a == b else (0.375 if top[a] == top[b] else 0.0) for b in range(K)] for a in range(K)])

def _softhf(L, b, P, C, E):
    O = E[(L + b).argmax(1)]; M = P.T @ O; npred, ntrue = O.sum(0), P.sum(0); MC = M * C
    pr = np.where(npred > 0, MC.sum(0) / np.maximum(npred, 1e-9), 0.0); rc = MC.sum(1) / np.maximum(ntrue, 1e-9)
    F = np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0.0); return F.mean()

def _optimise(L, top, counts, beta):
    K = L.shape[1]; C = _credit(top); E = np.eye(K)
    Lc = L - L.mean(1, keepdims=True); sd = Lc.std()
    Z = beta * Lc / sd; Z = Z - Z.max(1, keepdims=True); P0 = np.exp(Z); P0 /= P0.sum(1, keepdims=True)
    p = np.asarray(counts, float) + 1; p /= p.sum()
    w = np.ones(K); P = P0
    for _ in range(50):
        P = P0 * w; P /= P.sum(1, keepdims=True)
        w = w * p / np.maximum(P.mean(0), 1e-12)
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
    beta, shrink = theta; key = (info["fold"], info["seed"], beta)
    if key not in _CACHE:
        _CACHE[key] = _optimise(np.asarray(info["val_logits"], float), list(info["top_level"]), info["train_counts"], beta)
    return shrink * _CACHE[key]
