import numpy as np
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
M = {m: dict(np.load(D + f"model_{m}.npz")) for m in [1, 2, 3]}
def erank(s):
    p = s / s.sum(); return float(np.exp(-(p * np.log(p + 1e-30)).sum()))
def stable_rank(s): return float((s**2).sum() / s[0]**2)
def mp_edge(W):
    # Marchenko-Pastur upper edge for iid matrix with same entry std
    n, m = W.shape; sd = W.std(); return sd * (np.sqrt(n) + np.sqrt(m))
for m in [1, 2, 3]:
    print(f"===== model_{m}")
    for k, W in M[m].items():
        if W.ndim != 2: continue
        s = np.linalg.svd(W.astype(np.float64), compute_uv=False)
        edge = mp_edge(W)
        nout = int((s > edge).sum())
        print(f"{k} {str(W.shape):12s} fro={np.linalg.norm(W):7.3f} s1={s[0]:6.3f} s1/MPedge={s[0]/edge:5.2f} #s>MPedge={nout:4d} erank={erank(s):7.1f}/{min(W.shape)} stable_rank={stable_rank(s):6.1f} kurt={((W-W.mean())**4).mean()/W.var()**2:5.2f} rowmean_std={W.mean(1).std():.4f}")
