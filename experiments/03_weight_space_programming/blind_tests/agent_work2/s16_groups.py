"""Group coherence of a hypothesised taxonomy-ordered partition vs. random contiguous groups; frequency-order test."""
import numpy as np, torch
from scipy.stats import spearmanr
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
W = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/agent_work2/"
M = {m: {k: v.astype(np.float64) for k, v in np.load(D + f"model_{m}.npz").items()} for m in [1, 2]}
def rowcos(Wm):
    Wn = Wm / np.linalg.norm(Wm, axis=1, keepdims=True); return Wn @ Wn.T
C = (rowcos(M[1]['p156'] @ M[1]['p154']) + rowcos(M[2]['p094'] @ M[2]['p092'])) / 2  # effective 64-d class vectors
sizes = [3, 4, 1, 3, 4, 3, 4, 1]
starts = np.cumsum([0] + sizes[:-1])
rng = np.random.default_rng(0)
iu = np.triu_indices(23, 1)
print("overall mean off-diag cos (effective class vectors):", C[iu].mean().round(3))
for s, n in zip(starts, sizes):
    if n < 2: continue
    idx = np.arange(s, s + n); sub = C[np.ix_(idx, idx)][np.triu_indices(n, 1)].mean()
    # null: all contiguous windows of the same size
    null = [C[np.ix_(np.arange(t, t+n), np.arange(t, t+n))][np.triu_indices(n, 1)].mean() for t in range(0, 24 - n)]
    rnd = [C[np.ix_(p, p)][np.triu_indices(n, 1)].mean() for p in (rng.choice(23, n, replace=False) for _ in range(5000))]
    print(f"group {list(idx)}: within mean cos {sub:+.3f} | random-subset null mean {np.mean(rnd):+.3f} sd {np.std(rnd):.3f}, p={np.mean(np.array(rnd) >= sub):.3f} | rank among {len(null)} contiguous windows: {int(np.sum(np.array(null) > sub)) + 1}")
outs = torch.load(W + "outs.pt")
for nm in ['out1', 'out2']:
    ms = torch.sigmoid(outs[nm]).mean(0).numpy()
    print(nm, "Spearman(mean sigmoid, class index) =", round(spearmanr(ms, np.arange(23)).correlation, 3), "(frequency-sorted label lists predict strongly negative)")
n1 = np.linalg.norm(M[1]['p156'], axis=1); n2 = np.linalg.norm(M[2]['p094'], axis=1)
print("Spearman(row norm, index) m1", round(spearmanr(n1, np.arange(23)).correlation, 3), " m2", round(spearmanr(n2, np.arange(23)).correlation, 3))
