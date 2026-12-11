"""Do the two branches of model_1 write into a shared 128-d space? Compare output-side singular subspaces of the
branch final linears (p046 vs p104), and how the fusion MLP (p120) and gate MLP (p116) read them."""
import numpy as np
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
M = {m: {k: v.astype(np.float64) for k, v in np.load(D + f"model_{m}.npz").items()} for m in [1, 2, 3]}
def ov(A, B): return float(np.linalg.norm(A.T @ B) ** 2 / A.shape[1])
for m in [1, 3]:
    P = M[m]
    # effective map to fused space includes BN(128) scaling gamma/sqrt(rv)
    WA = P['p046'] * (P['p053'] / np.sqrt(P['p056'] + 1e-5))[:, None]
    WB = P['p104'] * (P['p111'] / np.sqrt(P['p114'] + 1e-5))[:, None]
    UA = np.linalg.svd(WA)[0]; UB = np.linalg.svd(WB)[0]
    print(f"model_{m}: output-subspace overlap of branch-final layers (A vs B):", {k: round(ov(UA[:, :k], UB[:, :k]), 3) for k in [5, 10, 20, 40]}, "chance k/128")
    # gram similarity of output side
    GA = WA @ WA.T; GB = WB @ WB.T
    GA0 = GA - np.eye(128) * np.trace(GA) / 128; GB0 = GB - np.eye(128) * np.trace(GB) / 128
    print("   trace-removed output Gram cosine A~B:", np.sum(GA0 * GB0) / np.linalg.norm(GA0) / np.linalg.norm(GB0))
    # how the downstream fusion layer p120 reads: overlap of its input subspace with A and B output subspaces
    V120 = np.linalg.svd(P['p120'])[2].T
    print("   p120 input-subspace (k=20) overlap with A-out:", round(ov(V120[:, :20], UA[:, :20]), 3), " with B-out:", round(ov(V120[:, :20], UB[:, :20]), 3))
    # gate hidden layer reading the two halves
    G = P['p116']; GAh, GBh = G[:, :128], G[:, 128:]
    VgA = np.linalg.svd(GAh)[2].T; VgB = np.linalg.svd(GBh)[2].T
    print("   gate-half-A input subspace(k=20) vs A-out:", round(ov(VgA[:, :20], UA[:, :20]), 3), " gate-half-B vs B-out:", round(ov(VgB[:, :20], UB[:, :20]), 3), " gate-half-A vs gate-half-B:", round(ov(VgA[:, :20], VgB[:, :20]), 3))
    # elementwise corr of the two halves of gate weights (comparing hA vs hB coordinatewise?)
    print("   corr(GAh, GBh) elementwise:", np.corrcoef(GAh.ravel(), GBh.ravel())[0, 1], " corr(GAh, -GBh) per hidden unit mean:", np.mean([np.corrcoef(GAh[i], GBh[i])[0, 1] for i in range(128)]))
