"""Phase 2 step 3: (H1-alt) recompute all BN running stats on clean TRAIN inputs (fix the stats instead of the input);
(H5) TRAIN-fit shrinkage-LDA readout replacing class_predictor.3; (H4) LASER on the input projections (the only encoder layers whose
truncation moves train predictions at all; residual-block linears are inert on train even at 10% rank)."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *; from edits6 import *
m0 = base_model(); ytr = Y["train"]
#note("Step 3: H1-alt BN recompute on clean TRAIN; H5 LDA readout (TRAIN-fit, shrink 0.5 and 0.1); H4 LASER on both input_projection.0 at 25% and 10% rank.")
# H1-alt
m1 = bn_recompute(m0, lambda n: True)
val_eval(m1, "H1alt:bn_recompute_all(clean train)", "all 20 BN running_mean/var recomputed on clean TRAIN inputs, forward order", m0=m0)
# H5
_, act = run(m0, "train", capture=True); H = act["cp_h"]
mu = np.stack([H[ytr == c].mean(0) for c in range(23)]); Xc = H - mu[ytr]; S = Xc.T @ Xc / len(H)
prior = np.bincount(ytr, minlength=23) / len(ytr)
for sh in (0.5, 0.1):
    St = (1 - sh) * S + sh * np.trace(S) / 32 * np.eye(32); P = np.linalg.inv(St)
    Wl = mu @ P; bl = -0.5 * np.einsum("cd,cd->c", Wl, mu) + np.log(prior)
    m2 = clone(m0)
    with torch.no_grad():
        m2.class_predictor[3].weight.copy_(torch.tensor(Wl, dtype=torch.float32)); m2.class_predictor[3].bias.copy_(torch.tensor(bl, dtype=torch.float32))
    val_eval(m2, f"H5:LDA_readout shrink={sh}", "class_predictor.3 weight+bias <- TRAIN-fit shrinkage LDA on 32-d bottleneck", m0=m0)
# H4
for f in (0.25, 0.10):
    k = int(round(512 * f)); m3 = rank_reduce(rank_reduce(m0, "audio_emb_extractor.input_projection.0", k), "text_emb_extractor.input_projection.0", k)
    val_eval(m3, f"H4:LASER input_proj both rank={k}", f"both input_projection.0 weights -> best rank-{k} approximation", m0=m0)
