# P03: converged hard frequency matching to a FLATTENED target prior p_train^alpha (alpha<1 gives small classes
# more predictions than their prior, which macro-averaged F1 tends to reward). theta = (alpha, shrink).
import numpy as np
GRID = [(a, s) for a in (0.5, 0.7, 0.85, 1.0) for s in (0.5, 0.75, 1.0)]

def _converged(L, target_logp, iters=60, step=0.5):
    b = np.zeros(L.shape[1])
    for _ in range(iters):
        q = np.bincount((L + b).argmax(1), minlength=L.shape[1]) + 1.0
        b = b + step * (target_logp - np.log(q / q.sum()))
        b = b - b.mean()
    return b

def bias(info, theta):
    alpha, shrink = theta
    L = np.asarray(info["val_logits"], float)
    p = (np.asarray(info["train_counts"], float) + 1) ** alpha
    return shrink * _converged(L, np.log(p / p.sum()))
