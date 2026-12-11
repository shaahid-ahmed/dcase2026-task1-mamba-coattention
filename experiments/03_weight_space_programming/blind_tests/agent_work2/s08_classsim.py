"""Class-class similarity structure of the 23-way output layer, shared between model_1 and model_2.
Uses (a) row cosines of the final 23x32 layer, (b) cosines of the 'effective' class vectors through the last
two linear layers (32x64 composed), and tests block structure for contiguous partitions."""
import numpy as np, itertools
np.set_printoptions(precision=2, suppress=True, linewidth=200)
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
M = {m: {k: v.astype(np.float64) for k, v in np.load(D + f"model_{m}.npz").items()} for m in [1, 2, 3]}
def rowcos(W):
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True); return Wn @ Wn.T
C1 = rowcos(M[1]['p156']); C2 = rowcos(M[2]['p094']); C3 = rowcos(M[3]['p156'])
# effective class vectors in the 64-d space (ignoring ReLU between) : W2 @ W1
E1 = rowcos(M[1]['p156'] @ M[1]['p154']); E2 = rowcos(M[2]['p094'] @ M[2]['p092']); E3 = rowcos(M[3]['p156'] @ M[3]['p154'])
iu = np.triu_indices(23, 1)
print("row-cos corr m1~m2", np.corrcoef(C1[iu], C2[iu])[0, 1], " eff(64d) corr m1~m2", np.corrcoef(E1[iu], E2[iu])[0, 1], " eff m1~m3", np.corrcoef(E1[iu], E3[iu])[0, 1])
# permutation null for m1~m2 correlation
rng = np.random.default_rng(0)
null = []
for _ in range(2000):
    p = rng.permutation(23); null.append(np.corrcoef(C1[iu], C2[p][:, p][iu])[0, 1])
print("perm null for row-cos corr: mean %.3f sd %.3f max %.3f" % (np.mean(null), np.std(null), np.max(null)))
Cavg = (C1 + C2) / 2
print("avg class-cos matrix (m1+m2)/2:")
print(Cavg)
# Row-norm correlation
n1 = np.linalg.norm(M[1]['p156'], axis=1); n2 = np.linalg.norm(M[2]['p094'], axis=1)
print("row norm corr m1~m2:", np.corrcoef(n1, n2)[0, 1])
# Hierarchical clustering by average linkage on Cavg
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
Dm = 1 - Cavg; np.fill_diagonal(Dm, 0)
Z = linkage(squareform(Dm, checks=False), 'average')
for k in [4, 6, 8, 10]:
    print(f"clusters k={k}:", fcluster(Z, k, 'maxclust'))
print("dendrogram leaf order:", dendrogram(Z, no_plot=True)['leaves'])
# Block-structure test for contiguous partitions: within-block mean cos minus between-block mean
def block_score(C, sizes):
    lab = np.repeat(np.arange(len(sizes)), sizes)
    same = lab[:, None] == lab[None, :]
    mask = ~np.eye(23, dtype=bool)
    return C[same & mask].mean() - C[~same].mean()
def adjacency_score(C):
    return np.mean([C[i, i+1] for i in range(22)])
print("mean cos of adjacent class indices (i,i+1):", adjacency_score(Cavg), " vs all off-diag mean:", Cavg[iu].mean())
null_adj = [adjacency_score(Cavg[p][:, p]) for p in (rng.permutation(23) for _ in range(5000))]
print("   adjacency permutation null: mean %.3f sd %.3f; p-value=%.4f" % (np.mean(null_adj), np.std(null_adj), np.mean(np.array(null_adj) >= adjacency_score(Cavg))))
hyp = {'SONYC-UST-like [3,4,1,3,4,3,4,1]': [3, 4, 1, 3, 4, 3, 4, 1]}
for name, sizes in hyp.items():
    s = block_score(Cavg, sizes)
    nulls = [block_score(Cavg[p][:, p], sizes) for p in (rng.permutation(23) for _ in range(5000))]
    print(name, "block score", round(s, 3), "perm-null mean %.3f sd %.3f p=%.4f" % (np.mean(nulls), np.std(nulls), np.mean(np.array(nulls) >= s)))
    for mm, C in [('m1', C1), ('m2', C2), ('m3', C3), ('m1eff', E1), ('m2eff', E2)]:
        s = block_score(C, sizes); nulls = [block_score(C[p][:, p], sizes) for p in (rng.permutation(23) for _ in range(3000))]
        print(f"   {mm}: score {s:.3f}, null mean {np.mean(nulls):.3f} sd {np.std(nulls):.3f} p={np.mean(np.array(nulls) >= s):.4f}")
# Best contiguous partitions into 8 groups by exhaustive-ish search (compositions of 23 into 8 parts) - scored on Cavg
best = []
def compositions(n, k, minp=1):
    if k == 1:
        yield (n,); return
    for first in range(minp, n - (k - 1) * minp + 1):
        for rest in compositions(n - first, k - 1, minp):
            yield (first,) + rest
cnt = 0
for comp in compositions(23, 8):
    cnt += 1
    best.append((block_score(Cavg, comp), comp))
best.sort(reverse=True)
print("searched", cnt, "contiguous 8-group partitions; top 10:")
for s, c in best[:10]: print("  ", round(s, 3), c)
rank = [c for s, c in best].index((3, 4, 1, 3, 4, 3, 4, 1))
print("rank of (3,4,1,3,4,3,4,1):", rank, "of", cnt, "score", [s for s, c in best][rank])
