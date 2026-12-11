# P02: converged hard frequency matching. R does ONE step b = log p_train - log q_pred.
# Here: iterate b <- b + 0.5*(log p - log q(b)) until the argmax frequencies on the (unlabelled) val set
# match the training frequencies, then apply theta * b (theta = shrinkage of the converged correction).
import numpy as np
GRID = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5]

def _converged(L, counts, iters=60, step=0.5):
    p = np.asarray(counts, float) + 1; lp = np.log(p / p.sum())
    b = np.zeros(L.shape[1])
    for _ in range(iters):
        q = np.bincount((L + b).argmax(1), minlength=L.shape[1]) + 1.0
        b = b + step * (lp - np.log(q / q.sum()))
        b = b - b.mean()
    return b

def bias(info, theta):
    L = np.asarray(info["val_logits"], float)
    return theta * _converged(L, info["train_counts"])
