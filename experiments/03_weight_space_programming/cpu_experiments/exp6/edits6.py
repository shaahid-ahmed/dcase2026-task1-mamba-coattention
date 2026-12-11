"""Weight-space edits (no gradient steps). Each returns a NEW model; the input model is untouched."""
import copy, numpy as np, torch
from lib6 import A, T, Y, run

EPS = 1e-5


def clone(m):
    m2 = copy.deepcopy(m); m2.eval(); return m2


@torch.no_grad()
def input_scale(m, sa, st):
    """Mean-field correction for un-rescaled training-time input masking: make input_norm(x) == old_input_norm(s*x).
    Edits input_norm.running_mean / running_var of each branch (buffers)."""
    m2 = clone(m)
    for enc, s in ((m2.audio_emb_extractor, sa), (m2.text_emb_extractor, st)):
        if s == 1.0: continue
        bn = enc.input_norm; rm, rv = bn.running_mean.clone(), bn.running_var.clone()
        bn.running_mean.copy_(rm / s); bn.running_var.copy_((rv + bn.eps) / s ** 2 - bn.eps)
    return m2


@torch.no_grad()
def final_bias_add(m, delta):
    m2 = clone(m); m2.class_predictor[3].bias.add_(torch.as_tensor(delta, dtype=torch.float32)); return m2


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def equalise_bias(logits_unlabeled, prior, iters=50, lam=1.0):
    """Label-free: biases delta s.t. mean softmax(logits+delta) over UNLABELED inputs == prior
    (iterative proportional fitting / Saerens-style prior matching on 23 scalars; returns lam*delta)."""
    d = np.zeros(logits_unlabeled.shape[1])
    for _ in range(iters):
        q = softmax(logits_unlabeled + d).mean(0); d = d + np.log(prior / q)
    d -= d.mean()
    return lam * d


@torch.no_grad()
def rank_reduce(m, layer, k):
    """Replace a Linear weight with its best rank-k approximation (LASER-style)."""
    m2 = clone(m); lin = dict(m2.named_modules())[layer]
    U, S, Vh = torch.linalg.svd(lin.weight, full_matrices=False)
    lin.weight.copy_((U[:, :k] * S[:k]) @ Vh[:k]); return m2


@torch.no_grad()
def bn_recompute(m, which, split="train"):
    """Recompute running stats of BN layers matching `which` on clean inputs of `split` (default TRAIN), single full-batch pass:
    chosen BNs in train mode with cumulative averaging (momentum=None) -> they normalise with the full-batch statistics, so every
    downstream layer sees inputs normalised exactly as it will be at eval; dropout stays OFF (rest of the model in eval mode)."""
    m2 = clone(m)
    for n, mod in m2.named_modules():
        if isinstance(mod, torch.nn.BatchNorm1d) and which(n):
            mod.reset_running_stats(); mod.momentum = None; mod.train()
    a, t = A[split], T[split]
    fa = m2.audio_emb_extractor(a); ft = m2.text_emb_extractor(t); fused, _ = m2.fusion(fa, ft)
    z = m2.latent_projector(fused)
    for b in m2.residual_classifier: z = b(z)
    m2.eval(); return m2
