"""Shared code for Step 3 (language side path). Agents use embed_texts.py and side_path_sandbox.py, not this file directly."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ALPHAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
BETAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]

def hf(yt, yp, names):
    pm = lambda a, b: 1.0 if a == b else (0.375 if a.split("-")[0] == b.split("-")[0] else 0.0)
    f = []
    for c in names:
        pr = [pm(t, p) for t, p in zip(yt, yp) if p == c]; rc = [pm(t, p) for t, p in zip(yt, yp) if t == c]
        P = np.mean(pr) if pr else 0.0; R = np.mean(rc) if rc else 0.0; f.append(0 if P + R == 0 else 2 * P * R / (P + R))
    return 100 * float(np.mean(f))

def side_logits(F, L, Tc, alpha, beta):
    F = F.astype(np.float32); t = Tc / np.linalg.norm(Tc, axis=1, keepdims=True)
    a = F[:, :512] / np.linalg.norm(F[:, :512], axis=1, keepdims=True)
    m = F[:, 512:] / np.linalg.norm(F[:, 512:], axis=1, keepdims=True)
    return L + alpha * 100 * (a @ t.T) + beta * 100 * (m @ t.T)

def evaluate(D, Tc, alpha, beta, split):
    names = [str(n) for n in D["class_names"]]; y = D[f"y_{split}"]; out = {}
    for s in D["seeds"]:
        p = side_logits(D[f"F_{split}_{s}"], D[f"L_{split}_{s}"], Tc, alpha, beta).argmax(1)
        out[str(s)] = {"hf": hf([names[i] for i in y], [names[i] for i in p], names), "acc": 100 * float((p == y).mean()), "pred": p}
    return out

def tune(D, Tc, use_meta):
    """pick (alpha, beta) maximising mean val hF1 over seeds; returns best and the per-seed val results"""
    best = None
    for a in ALPHAS:
        for b in (BETAS if use_meta else [0.0]):
            r = evaluate(D, Tc, a, b, "val"); m = np.mean([v["hf"] for v in r.values()])
            if best is None or m > best[0] + 1e-9: best = (m, a, b, r)
    return best
