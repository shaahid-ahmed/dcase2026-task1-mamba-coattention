"""Shared S5-lite code (sandbox and judge). A program is a Python module defining
    GRID = [theta, ...]                  # at most 25 values; a theta can be a number or a tuple
    def bias(info, theta) -> array (23,) # added to that model's logits (= an edit of the output-layer bias)
info (one per model): class_names, top_level (list of 23 group names), fold, seed,
    train_counts (23 ints: that fold's training labels), val_logits (n x 23, that model's validation logits, NO labels).
The same theta is used for all 15 models. Labels are never passed to bias()."""
import numpy as np

def credit_matrix(names):
    top = [n.split("-")[0] for n in names]
    return np.array([[1.0 if a == b else (0.375 if top[a] == top[b] else 0.0) for b in range(len(names))] for a in range(len(names))])

def hf(y, p, C):
    """Hierarchical F1 (same as the training metric's partial-credit version), vectorised via the confusion matrix."""
    k = C.shape[0]; M = np.zeros((k, k)); np.add.at(M, (y, p), 1)
    npred, ntrue = M.sum(0), M.sum(1)
    P = np.where(npred > 0, (M * C).sum(0) / np.maximum(npred, 1), 0.0)
    R = np.where(ntrue > 0, (M * C).sum(1) / np.maximum(ntrue, 1), 0.0)
    F = np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-12), 0.0)
    return 100 * float(F.mean())

class Bank:
    """15 models: (fold, seed) -> logits, labels. split = 'val' or 'test' (test only for the judge)."""
    def __init__(self, val_npz, test_npz=None):
        v = np.load(val_npz); self.names = [str(n) for n in v["class_names"]]; self.seeds = [int(s) for s in v["seeds"]]
        self.C = credit_matrix(self.names); self.top = [n.split("-")[0] for n in self.names]
        self.models = [(f, s) for f in range(5) for s in self.seeds]
        self.val = {(f, s): v[f"f{f}_{s}"] for f, s in self.models}; self.yv = {f: v[f"f{f}_y"] for f in range(5)}
        self.counts = {f: v[f"f{f}_train_counts"] for f in range(5)}
        if test_npz:
            t = np.load(test_npz); self.test = {(f, s): t[f"f{f}_{s}"] for f, s in self.models}; self.yt = {f: t[f"f{f}_y"] for f in range(5)}
        self.base = {m: hf(self.yv[m[0]], self.val[m].argmax(1), self.C) for m in self.models}

    def info(self, m):
        f, s = m
        return {"class_names": list(self.names), "top_level": list(self.top), "fold": f, "seed": s,
                "train_counts": self.counts[f].copy(), "val_logits": self.val[m].copy()}

    def biases(self, prog, theta):
        out = {}
        for m in self.models:
            b = np.asarray(prog.bias(self.info(m), theta), dtype=np.float64).reshape(-1)
            assert b.shape == (23,) and np.all(np.isfinite(b)), f"bias must be 23 finite numbers, got {b.shape}"
            out[m] = b
        return out

    def changes(self, B, split="val"):
        L, Y = (self.val, self.yv) if split == "val" else (self.test, self.yt)
        return {m: hf(Y[m[0]], (L[m] + B[m]).argmax(1), self.C) - hf(Y[m[0]], L[m].argmax(1), self.C) for m in self.models}

def check_grid(grid):
    assert 1 <= len(grid) <= 25, "GRID must have 1 to 25 values"

def select(bank, prog, grid):
    """Pick theta on all 15 validation sets; also a leave-one-fold-out estimate (theta picked on 4 folds, scored on the 5th)."""
    check_grid(grid)
    table = []
    for th in grid:
        B = bank.biases(prog, th); table.append((th, B, bank.changes(B, "val")))
    mean = lambda ch, fs: float(np.mean([v for m, v in ch.items() if m[0] in fs]))
    best = max(range(len(table)), key=lambda i: mean(table[i][2], range(5)))
    lofo = {}
    for f in range(5):
        others = [g for g in range(5) if g != f]
        i = max(range(len(table)), key=lambda j: mean(table[j][2], others))
        lofo[f] = {"theta": table[i][0], "change": mean(table[i][2], [f])}
    return table[best][0], table[best][1], table[best][2], lofo
