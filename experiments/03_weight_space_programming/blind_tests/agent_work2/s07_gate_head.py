import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
M = {m: {k: v.astype(np.float64) for k, v in np.load(D + f"model_{m}.npz").items()} for m in [1, 2, 3]}
m1 = M[1]
G1, gb1, G2, gb2 = m1['p116'], m1['p117'], m1['p118'], m1['p119']
print("gate out bias p119:", gb2)
r0, r1 = G2
print("gate rows: norms", np.linalg.norm(r0), np.linalg.norm(r1), " cos(row0,row1)=", r0 @ r1 / np.linalg.norm(r0) / np.linalg.norm(r1))
print("model_3 gate rows cos:", M[3]['p118'][0] @ M[3]['p118'][1] / np.linalg.norm(M[3]['p118'][0]) / np.linalg.norm(M[3]['p118'][1]), "norms", np.linalg.norm(M[3]['p118'], axis=1))
d = r0 - r1; s = r0 + r1
print("||r0-r1||=", np.linalg.norm(d), " ||r0+r1||=", np.linalg.norm(s), " (init-like norm per row ~", np.sqrt(128) * 0.0883 / np.sqrt(3), ")")
# How does gate hidden layer read the two halves of the concatenated input?
nA = np.linalg.norm(G1[:, :128]); nB = np.linalg.norm(G1[:, 128:])
print("gate hidden W p116: ||W[:, :128]||=", nA, " ||W[:, 128:]||=", nB)
# Per hidden unit, ratio of weight norms on the two halves
ra = np.linalg.norm(G1[:, :128], axis=1); rb = np.linalg.norm(G1[:, 128:], axis=1)
print("per-unit norm A-half mean", ra.mean(), "B-half mean", rb.mean(), " corr", np.corrcoef(ra, rb)[0, 1])
# importance of gate hidden units for the gate logit difference
print("gate diff weights |d| top units:", np.argsort(-np.abs(d))[:10], np.round(d[np.argsort(-np.abs(d))[:10]], 3))
# Is the gate hidden layer reading the same directions from A-half and B-half (i.e. comparing them)?
WA, WB = G1[:, :128], G1[:, 128:]
print("cos(vec(WA), vec(WB)) =", np.sum(WA * WB) / nA / nB)
# project gate-diff back to input: effective linear readout (ignoring relu) for A and B halves
eA = d @ WA; eB = d @ WB
print("linearized gate-diff readout: ||eA||", np.linalg.norm(eA), "||eB||", np.linalg.norm(eB), "cos(eA,eB)", eA @ eB / np.linalg.norm(eA) / np.linalg.norm(eB))
# Relationship of branch-output BN betas (A p054 vs B p112) and gammas
for k1, k2, nm in [('p054', 'p112', 'beta'), ('p053', 'p111', 'gamma'), ('p055', 'p113', 'rmean'), ('p056', 'p114', 'rvar')]:
    a, b = m1[k1], m1[k2]
    print(f"branch-out BN {nm}: corr(A,B)={np.corrcoef(a, b)[0,1]:+.3f}")
# head first layer p120 input weights vs branch output BN betas
print("model_1 final layer bias p157:", m1['p157'])
print("model_2 final layer bias p095:", M[2]['p095'])
print("corr(m1 p157, m2 p095) =", np.corrcoef(m1['p157'], M[2]['p095'])[0, 1])
# Final classifier geometry: 23x32 rows
for m, kW, kb in [(1, 'p156', 'p157'), (2, 'p094', 'p095'), (3, 'p156', 'p157')]:
    W = M[m][kW]
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    C = Wn @ Wn.T
    off = C[~np.eye(23, dtype=bool)]
    print(f"model_{m} classifier: row norms", np.round(np.linalg.norm(W, axis=1), 2))
    print(f"   off-diag cos: mean {off.mean():+.3f} std {off.std():.3f} min {off.min():+.3f} max {off.max():+.3f}; ||mean row||/mean||row|| = {np.linalg.norm(W.mean(0))/np.linalg.norm(W,axis=1).mean():.3f}")
    print(f"   column sums (mean over classes of each of 32 hidden weights): std={W.mean(0).std():.4f}, mean={W.mean(0).mean():+.4f}")
# Compare class-similarity structure between model_1 and model_2 (class identity is shared!)
def cls_sim(m, kW):
    W = M[m][kW]; Wn = W / np.linalg.norm(W, axis=1, keepdims=True); return Wn @ Wn.T
C1 = cls_sim(1, 'p156'); C2 = cls_sim(2, 'p094'); C3 = cls_sim(3, 'p156')
iu = np.triu_indices(23, 1)
print("corr of class-similarity matrices (row cosine) m1 vs m2:", np.corrcoef(C1[iu], C2[iu])[0, 1], " m1 vs m3:", np.corrcoef(C1[iu], C3[iu])[0, 1], " m2 vs m3:", np.corrcoef(C2[iu], C3[iu])[0, 1])
