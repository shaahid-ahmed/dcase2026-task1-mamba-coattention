"""How correlated must the two branch embeddings be (per sample) for model_1's post-fusion BN stats to be matched,
under softmax vs sigmoid vs plain-sum gating?  Also: raw (unscaled) first-layer Gram overlap A vs B, off-diagonal only."""
import sys, numpy as np, torch
sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/agent_work2")
from net import Net
from s09_calibrate import InputDist, bn_loss, corr
torch.manual_seed(4)
W = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/agent_work2/"
net1 = Net(1)
sA = torch.load(W + "distA_from_m2.pt"); sB = torch.load(W + "distB_from_m1.pt")
dA = InputDist(net1.p(50), net1.p(51)); dA.L.data = sA['L']; dA.logd.data = sA['logd']
dB = InputDist(net1.p(108), net1.p(109)); dB.L.data = sB['L']; dB.logd.data = sB['logd']
N = 16384
with torch.no_grad():
    hA = net1.branch(dA.sample(N), 0, 'train'); hB0 = net1.branch(dB.sample(N), 58, 'train')
    zA = (hA - hA.mean(0)) / hA.std(0)
    for gate in ['softmax', 'sigmoid', 'none']:
        row = []
        for rho in [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0]:
            hB = hB0.mean(0) + hB0.std(0) * (np.sqrt(rho) * zA + np.sqrt(1 - rho) * (hB0 - hB0.mean(0)) / hB0.std(0))
            gh = torch.relu(torch.cat([hA, hB], 1) @ net1.p(116).T + net1.p(117))
            gl = gh @ net1.p(118).T + net1.p(119)
            g = torch.softmax(gl, 1) if gate == 'softmax' else (torch.sigmoid(gl) if gate == 'sigmoid' else torch.ones_like(gl))
            f = g[:, :1] * hA + g[:, 1:] * hB
            net1.rec = []; net1.head(f, 'train')
            row.append(f"rho={rho:.1f}:{bn_loss(net1.rec).item():.3f}")
        print(f"gate={gate}: post-fusion BN loss  " + "  ".join(row), " | mean gate values", g.mean(0).numpy())
# Off-diagonal raw Gram overlap of first-layer weights (removes per-dim scaling confound)
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
M = {m: {k: v.astype(np.float64) for k, v in np.load(D + f"model_{m}.npz").items()} for m in [1, 2, 3]}
def offdiag_gram_cos(A, B):
    GA = A.T @ A; GB = B.T @ B; m = ~np.eye(512, dtype=bool)
    return float(np.sum(GA[m] * GB[m]) / np.linalg.norm(GA[m]) / np.linalg.norm(GB[m]))
pairs = {'m1A~m2': (M[1]['p000'], M[2]['p000']), 'm1A~m1B': (M[1]['p000'], M[1]['p058']), 'm2~m1B': (M[2]['p000'], M[1]['p058']), 'm3A~m1A': (M[3]['p000'], M[1]['p000']), 'm3A~m3B': (M[3]['p000'], M[3]['p058'])}
for k, (a, b) in pairs.items(): print("raw first-layer Gram, off-diagonal cosine", k, round(offdiag_gram_cos(a, b), 3))
# Null: random permutation of input coordinates of B
rng = np.random.default_rng(0)
nul = [offdiag_gram_cos(M[1]['p000'], M[1]['p058'][:, rng.permutation(512)]) for _ in range(50)]
print("null (B input coords permuted): mean %.3f sd %.3f max %.3f" % (np.mean(nul), np.std(nul), np.max(nul)))
