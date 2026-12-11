"""Input-space subspace overlaps of first-layer weights (effective weights on raw input) across models/branches,
and layer-to-layer alignment within a branch."""
import numpy as np
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
M = {m: {k: v.astype(np.float64) for k, v in np.load(D + f"model_{m}.npz").items()} for m in [1, 2, 3]}
def eff_first(m, base):
    W = M[m][f"p{base:03d}"]; g = M[m][f"p{base+48:03d}"]; rv = M[m][f"p{base+51:03d}"]
    return W * (g / np.sqrt(rv + 1e-5))[None, :]
def topV(W, k):
    U, s, Vt = np.linalg.svd(W, full_matrices=False); return Vt[:k].T, s
def overlap(A, B):
    # mean squared cosine of principal angles = ||A^T B||_F^2 / k
    return float(np.linalg.norm(A.T @ B) ** 2 / A.shape[1])
rng = np.random.default_rng(0)
W1A = eff_first(1, 0); W1B = eff_first(1, 58); W2 = eff_first(2, 0); W3 = eff_first(3, 0)
for k in [5, 10, 20, 36, 64]:
    VA, _ = topV(W1A, k); VB, _ = topV(W1B, k); V2, _ = topV(W2, k); V3, _ = topV(W3, k)
    print(f"k={k:3d} chance={k/512:.3f}  m1A~m2={overlap(VA,V2):.3f}  m1A~m1B={overlap(VA,VB):.3f}  m2~m1B={overlap(V2,VB):.3f}  m3~m1A={overlap(V3,VA):.3f}")
# Gram matrices of input weights: W^T W (512x512) similarity (CKA-like)
def gram_sim(A, B):
    GA = A.T @ A; GB = B.T @ B
    return float(np.sum(GA * GB) / np.linalg.norm(GA) / np.linalg.norm(GB))
print("Gram cosine (W^T W)  m1A~m2", gram_sim(W1A, W2), " m1A~m1B", gram_sim(W1A, W1B), " m2~m1B", gram_sim(W2, W1B), " m3~m1A", gram_sim(W3, W1A))
# Remove identity component (isotropic part) before comparing
def gram_sim_c(A, B):
    GA = A.T @ A; GB = B.T @ B
    GA = GA - np.eye(512) * np.trace(GA) / 512; GB = GB - np.eye(512) * np.trace(GB) / 512
    return float(np.sum(GA * GB) / np.linalg.norm(GA) / np.linalg.norm(GB))
print("Gram cosine, trace-removed  m1A~m2", gram_sim_c(W1A, W2), " m1A~m1B", gram_sim_c(W1A, W1B), " m2~m1B", gram_sim_c(W2, W1B), " m3~m1A", gram_sim_c(W3, W1A))
# Does the top input direction align with the input mean (rm) direction?
for name, (m, base) in {'m1A': (1, 0), 'm1B': (1, 58), 'm2': (2, 0)}.items():
    W = eff_first(m, base); V, s = topV(W, 10)
    rm = M[m][f"p{base+50:03d}"]; rv = M[m][f"p{base+51:03d}"]; g = M[m][f"p{base+48:03d}"]; b = M[m][f"p{base+49:03d}"]
    # direction of BN-normalized mean is zero; look at beta direction instead (beta is the mean after BN)
    bn = b / np.linalg.norm(b)
    print(name, "top-10 singular vals", np.round(s[:10], 2), " |cos(v_k, beta)| for k<10:", np.round(np.abs(V.T @ bn), 3))
# Layer-to-layer alignment: does block k fc2 output space (left sing vecs) align with next fc1 input space (right sing vecs)?
def align(Wout, Win, k=20):
    U, _, _ = np.linalg.svd(Wout, full_matrices=False); _, _, Vt = np.linalg.svd(Win, full_matrices=False)
    return overlap(U[:, :k], Vt[:k].T)
for m, base in [(1, 0), (1, 58), (2, 0), (3, 0)]:
    P = lambda i: M[m][f"p{base+i:03d}"]
    pairs = [("proj->b1fc1", P(0), P(2)), ("b1fc1->b1fc2", P(2), P(4)), ("b1fc2->b2fc1", P(4), P(16)), ("b2fc2->b3fc1", P(18), P(30)), ("b3fc2->head1", P(32), P(44)), ("head1->head2", P(44), P(46)), ("proj->b2fc1(skip)", P(0), P(16)), ("proj->head1(skip)", P(0), P(44))]
    print(f"model_{m} base {base}: " + "  ".join(f"{n}={align(a,b):.3f}" for n, a, b in pairs), " (chance k/n ~", 20/512, "or", 20/1024, ")")
