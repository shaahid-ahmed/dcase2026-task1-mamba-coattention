"""Sparse autoencoder (TopK SAE) on one internal site, plus feature interpretation.

The latent vector just before the classifier is a compressed, polysemantic code.
A sparse autoencoder rewrites it as a sum of a few active "features":

    h = TopK( ReLU( W_enc (x - b_dec) + b_enc ), k ),    x_hat = W_dec h + b_dec

with unit-norm decoder columns (Gao et al., 2024, "Scaling and evaluating sparse
autoencoders"). For each learned feature we report:

  * frequency           - share of clips where it is active
  * class profile       - which BST classes it fires on (purity = top class share
                          of its total activation mass)
  * top clips           - ids of the most strongly activating clips (listen to them)
  * causal logit effect - remove the feature from the site (x - h_i d_i) using
                          nnsight patching and measure the change in the true-class
                          logit and in the prediction, over the clips where it fires.

Reconstruction quality is the fraction of variance explained (FVE) on the eval set.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nnsight import NNsight

from ..adapters import get_site
from ..core import save_json
from .probes import capture


class TopKSAE(nn.Module):
    def __init__(self, d: int, n_features: int, k: int):
        super().__init__()
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.enc = nn.Linear(d, n_features)
        self.W_dec = nn.Parameter(torch.randn(n_features, d) / d**0.5)
        with torch.no_grad():
            self.W_dec.data = self.W_dec.data / self.W_dec.data.norm(dim=1, keepdim=True)
            self.enc.weight.data = self.W_dec.data.clone()
            self.enc.bias.zero_()

    def encode(self, x):
        pre = torch.relu(self.enc(x - self.b_dec))
        v, i = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, i, v)

    def decode(self, h):
        return h @ self.W_dec + self.b_dec

    def forward(self, x):
        h = self.encode(x)
        return self.decode(h), h

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.data = self.W_dec.data / self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)


def train_sae(X: torch.Tensor, expansion: int = 8, k: int = 8, epochs: int = 300,
              lr: float = 1e-3, batch_size: int = 256, seed: int = 0):
    torch.manual_seed(seed)
    scale = X.norm(dim=1).mean().clamp_min(1e-8)
    Xs = X / scale
    sae = TopKSAE(X.shape[1], expansion * X.shape[1], k)
    with torch.no_grad():
        sae.b_dec.data = Xs.mean(0)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = Xs.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            xb = Xs[perm[i : i + batch_size]]
            x_hat, _ = sae(xb)
            loss = ((x_hat - xb) ** 2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize_decoder()
    return sae, scale


def run(adapter, out_dir: str | Path, site: str | None = None, train_acts: torch.Tensor | None = None,
        expansion: int = 4, k: int = 8, epochs: int = 300, n_effect_features: int = 32,
        seed: int = 0) -> dict:
    es = adapter.evalset
    site = site or list(adapter.sites)[-1]
    X_eval = capture(adapter, sites={site: adapter.sites[site]})[site]
    X_train = train_acts if train_acts is not None else X_eval
    sae, scale = train_sae(X_train, expansion=expansion, k=k, epochs=epochs, seed=seed)

    with torch.no_grad():
        Xs = X_eval / scale
        x_hat, H = sae(Xs)
        fve = 1 - ((x_hat - Xs) ** 2).sum() / ((Xs - Xs.mean(0)) ** 2).sum()
    active = H > 0
    freq = active.float().mean(0)
    dead = float((freq == 0).float().mean())

    names = es.class_names
    y = es.y
    feats = []
    for f in torch.argsort(freq, descending=True).tolist():
        if freq[f] == 0:
            continue
        mass = torch.zeros(len(names)).index_add_(0, y, H[:, f])
        purity = float(mass.max() / mass.sum().clamp_min(1e-12))
        top_classes = [(names[c], float(mass[c] / mass.sum())) for c in mass.argsort(descending=True)[:3].tolist()]
        top_clips = [es.ids[i] for i in H[:, f].argsort(descending=True)[:10].tolist()]
        feats.append({"feature": f, "frequency": float(freq[f]), "purity": purity,
                      "top_classes": top_classes, "top_clip_ids": top_clips})

    # causal effect of removing each of the most frequent features at the site
    nmodel = NNsight(adapter.model)
    xs = [es.inputs[m] for m in adapter.modalities]
    with torch.no_grad():
        base_logits = adapter.model(*xs)
    ar = torch.arange(len(es))
    for rec in feats[:n_effect_features]:
        f = rec["feature"]
        on = active[:, f]
        removed = X_eval - (H[:, f:f + 1] * sae.W_dec[f][None, :]).detach() * scale
        with torch.no_grad():
            with nmodel.trace(*xs):
                get_site(nmodel, adapter.sites[site]).output = removed
                lg = nmodel.output.save()
        d_true = (lg[ar, y] - base_logits[ar, y])[on]
        flips = (lg.argmax(-1) != base_logits.argmax(-1))[on]
        rec["delta_true_logit_when_active"] = float(d_true.mean()) if on.any() else 0.0
        rec["prediction_flip_rate_when_active"] = float(flips.float().mean()) if on.any() else 0.0

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(feats).to_csv(out / f"sae_features_{site}.csv", index=False)
    torch.save({"state_dict": sae.state_dict(), "scale": scale, "site": site}, out / f"sae_{site}.pt")
    summary = {"site": site, "d_in": X_eval.shape[1], "n_features": expansion * X_eval.shape[1], "k": k,
               "fraction_variance_explained": float(fve), "dead_fraction": dead,
               "mean_purity_top20": float(np.mean([r["purity"] for r in feats[:20]])) if feats else None,
               "features": feats[:50]}
    save_json(summary, out / f"sae_{site}.json")
    return summary
