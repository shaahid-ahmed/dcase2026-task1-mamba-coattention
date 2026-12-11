"""Input attribution with Captum Integrated Gradients.

For each clip we attribute the target logit (the true class by default) to every
input dimension of every modality, relative to a baseline input (the dataset mean
of each modality). Summing |attribution| within a block gives that modality's
share of the decision for that clip.

Reported:
  * mean modality share overall, per top-level class and per second-level class;
  * modality share for correct vs. wrong predictions;
  * the top input dimensions per modality (by mean |attribution|);
  * the IG completeness error (sum of attributions vs. f(x) - f(baseline)), a
    sanity check that the integration used enough steps.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients

from ..core import save_json


def run(adapter, out_dir: str | Path, n_max: int = 1000, n_steps: int = 64,
        target: str = "true", batch_size: int = 128, seed: int = 0) -> dict:
    es = adapter.evalset
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(es), generator=gen)[: min(len(es), n_max)]
    sub = es.subset(idx)
    mods = adapter.modalities
    xs = [sub.inputs[m] for m in mods]
    baselines = [es.inputs[m].mean(0, keepdim=True) for m in mods]

    adapter.model.eval()
    ig = IntegratedGradients(lambda *a: adapter.model(*a))
    with torch.no_grad():
        logits = adapter.model(*xs)
    pred = logits.argmax(-1)
    tgt = sub.y if target == "true" else pred

    attrs = [[] for _ in mods]
    deltas = []
    for i in range(0, len(sub), batch_size):
        sl = slice(i, i + batch_size)
        inp = tuple(x[sl].clone().requires_grad_(True) for x in xs)
        base = tuple(b.expand_as(x[sl]) for b, x in zip(baselines, xs))
        a, d = ig.attribute(inp, baselines=base, target=tgt[sl], n_steps=n_steps,
                            return_convergence_delta=True)
        for k in range(len(mods)):
            attrs[k].append(a[k].detach())
        deltas.append(d.detach())
    attrs = [torch.cat(a, 0) for a in attrs]
    delta = torch.cat(deltas, 0)

    mass = torch.stack([a.abs().sum(1) for a in attrs], 1)  # [N, M]
    share = mass / mass.sum(1, keepdim=True).clamp_min(1e-12)
    df = pd.DataFrame(share.numpy(), columns=[f"share_{m}" for m in mods])
    df["class"] = [sub.class_names[i] for i in sub.y.tolist()]
    df["top"] = [c.split("-")[0] for c in df["class"]]
    df["correct"] = (pred == sub.y).numpy()
    df["id"] = sub.ids

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "attribution_per_clip.csv", index=False)
    cols = [f"share_{m}" for m in mods]
    by_top = df.groupby("top")[cols].mean()
    by_class = df.groupby("class")[cols].mean()
    by_correct = df.groupby("correct")[cols].mean()
    by_top.to_csv(out / "attribution_by_top.csv")
    by_class.to_csv(out / "attribution_by_class.csv")

    top_dims = {}
    for m, a in zip(mods, attrs):
        mean_abs = a.abs().mean(0)
        k = min(20, mean_abs.numel())
        v, ix = mean_abs.topk(k)
        top_dims[m] = [{"dim": int(j), "mean_abs_attr": float(s)} for s, j in zip(v, ix)]

    summary = {
        "target": target, "n_clips": len(sub), "n_steps": n_steps,
        "mean_share": df[cols].mean().to_dict(),
        "share_by_top": by_top.to_dict(orient="index"),
        "share_by_correct": by_correct.to_dict(orient="index"),
        "top_dims": top_dims,
        "completeness_error_abs_mean": float(delta.abs().mean()),
        "completeness_error_rel_median": float(
            np.median((delta.abs() / (logits.gather(1, tgt[:, None]).squeeze(1).abs() + 1e-6)).numpy())),
    }
    save_json(summary, out / "attribution.json")
    return summary
