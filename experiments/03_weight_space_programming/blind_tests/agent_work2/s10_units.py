"""Unit-level BN statistics: dead/always-on ReLU units (from BN gamma/beta), depth trends, gate stats."""
import numpy as np
from scipy.stats import norm
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
M = {m: {k: v.astype(np.float64) for k, v in np.load(D + f"model_{m}.npz").items()} for m in [1, 2]}
def bn_list(m):
    P = M[m]; out = []
    keys = sorted(P)
    for i, k in enumerate(keys):
        if P[k].ndim == 0:  # num_batches_tracked marks end of a BN group
            g, b, rm, rv = (P[keys[i-4]], P[keys[i-3]], P[keys[i-2]], P[keys[i-1]])
            out.append((keys[i-4], g, b, rm, rv))
    return out
for m in [1, 2]:
    print(f"=== model_{m}")
    for name, g, b, rm, rv in bn_list(m):
        # if BN is followed by ReLU, P(active) ~ Phi(b/|g|) under Gaussian pre-activation
        pa = norm.cdf(b / np.abs(g))
        print(f"{name} C={len(g):5d} gamma={g.mean():.3f}+-{g.std():.3f} beta={b.mean():+.3f}+-{b.std():.3f} "
              f"P(active) mean={pa.mean():.3f} min={pa.min():.3f}  #neg gamma={int((g<0).sum())}  rv mean={rv.mean():.4g}  |rm|/sd={np.mean(np.abs(rm)/np.sqrt(rv)):.3f}")
