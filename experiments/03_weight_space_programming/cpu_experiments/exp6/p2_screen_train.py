"""Free TRAIN-side screen (no VAL): (a) LASER rank reduction per layer -> train acc / train NLL; (b) LDA / NCM readouts of
the 32-d bottleneck fit on TRAIN -> in-sample train acc and agreement with the original readout."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *; from edits6 import *
m0 = base_model(); ytr = Y["train"]
def stats(m):
    lg = run(m, "train"); p = softmax(lg); return float((lg.argmax(1) == ytr).mean()), float(-np.log(p[np.arange(len(ytr)), ytr] + 1e-12).mean()), lg.argmax(1)
a0, n0, p0 = stats(m0); print(f"base train acc {a0:.4f} nll {n0:.4f}")
print("\n(a) rank reduction: layer | frac -> train acc, nll, frac preds changed")
lins = [n for n, mod in m0.named_modules() if isinstance(mod, torch.nn.Linear) and "fusion" not in n]
rows = []
for n in lins:
    W = dict(m0.named_modules())[n].weight; r = min(W.shape); out = []
    for f in (0.5, 0.25, 0.1):
        k = max(1, int(round(r * f))); a, nl, p = stats(rank_reduce(m0, n, k)); out.append(f"{f:.2f}:{a:.4f}/{nl:.3f}/{(p!=p0).mean():.3f}"); rows.append((n, f, a, nl))
    print(f"{n:50s} " + "  ".join(out))
# (b) LDA / NCM in the 32-d bottleneck (cp_h, post-LeakyReLU)
_, act = run(m0, "train", capture=True); H = act["cp_h"]
mu = np.stack([H[ytr == c].mean(0) for c in range(23)]); Xc = H - mu[ytr]; S = Xc.T @ Xc / len(H)
prior = np.bincount(ytr, minlength=23) / len(ytr)
W3 = m0.class_predictor[3].weight.detach().numpy(); b3 = m0.class_predictor[3].bias.detach().numpy()
print("\n(b) readouts on TRAIN 32-d features (in-sample)")
for sh in (0.0, 0.1, 0.5, 0.9):
    St = (1 - sh) * S + sh * np.trace(S) / 32 * np.eye(32); P = np.linalg.inv(St)
    Wl = mu @ P; bl = -0.5 * np.einsum("cd,cd->c", Wl, mu) + np.log(prior)
    pl = (H @ Wl.T + bl).argmax(1)
    print(f"LDA shrink={sh}: train acc {(pl==ytr).mean():.4f} agree-with-orig {(pl==p0).mean():.4f} | cos(Wl,W3) per class median {np.median((Wl*W3).sum(1)/np.linalg.norm(Wl,axis=1)/np.linalg.norm(W3,axis=1)):.3f}")
Hn = H / np.linalg.norm(H, axis=1, keepdims=True); mun = mu / np.linalg.norm(mu, axis=1, keepdims=True)
print(f"NCM cosine: train acc {((Hn@mun.T).argmax(1)==ytr).mean():.4f}")
