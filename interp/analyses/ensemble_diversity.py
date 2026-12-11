"""Why do ensembles help? Diversity analysis across trained members.

Kucukoglu_NYU's main gain (+2.12 hF) and CP-JKU's final systems both come from
logit averaging. Given several adapters evaluated on the same clips:

  * per-member and ensemble hF / accuracy;
  * oracle accuracy (any member correct) - the ceiling for combination;
  * pairwise disagreement rate and error correlation (phi coefficient of the two
    members' error indicators): low correlation = complementary members;
  * linear CKA (Kornblith et al., 2019) between members' internal representations
    at a shared site, and between their logits.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..core import save_json, score_logits
from .probes import capture


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = (X.T @ Y).norm() ** 2
    return float(hsic / ((X.T @ X).norm() * (Y.T @ Y).norm()).clamp_min(1e-12))


def _align(adapters):
    common = set(adapters[0].evalset.ids)
    for a in adapters[1:]:
        common &= set(a.evalset.ids)
    order = sorted(common)
    subs = []
    for a in adapters:
        pos = {i: k for k, i in enumerate(a.evalset.ids)}
        subs.append(a.evalset.subset([pos[i] for i in order]))
    return subs


def run(adapters: list, out_dir: str | Path, site: str | None = None) -> dict:
    subs = _align(adapters)
    if len(subs[0]) == 0:
        return {"skipped": "members share no evaluation clips"}
    y = subs[0].y
    logits = [a.logits(s.inputs) for a, s in zip(adapters, subs)]
    preds = [l.argmax(-1) for l in logits]
    errors = [(p != y).float() for p in preds]

    members = []
    for a, s, l in zip(adapters, subs, logits):
        m = score_logits(l, s)
        members.append({"member": a.name, "hF": m["hF"], "accuracy": m["accuracy"]})
    ens = score_logits(torch.stack(logits).mean(0), subs[0])
    oracle = float((torch.stack(errors).min(0).values == 0).float().mean())

    pairs = []
    reps = {}
    if site is not None:
        for a, s in zip(adapters, subs):
            if site in a.sites:
                reps[a.name] = capture(a, inputs=s.inputs, sites={site: a.sites[site]})[site]
    for i, j in combinations(range(len(adapters)), 2):
        ei, ej = errors[i].numpy(), errors[j].numpy()
        phi = float(np.corrcoef(ei, ej)[0, 1]) if ei.std() > 0 and ej.std() > 0 else float("nan")
        row = {"a": adapters[i].name, "b": adapters[j].name,
               "disagreement": float((preds[i] != preds[j]).float().mean()),
               "error_correlation_phi": phi,
               "cka_logits": linear_cka(logits[i], logits[j])}
        if adapters[i].name in reps and adapters[j].name in reps:
            row[f"cka_{site}"] = linear_cka(reps[adapters[i].name], reps[adapters[j].name])
        pairs.append(row)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(members).to_csv(out / "ensemble_members.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "ensemble_pairs.csv", index=False)
    summary = {"n_clips": len(y), "members": members,
               "ensemble": {"hF": ens["hF"], "accuracy": ens["accuracy"]},
               "best_member_hF": max(m["hF"] for m in members),
               "oracle_accuracy": oracle, "pairs": pairs}
    save_json(summary, out / "ensemble_diversity.json")
    return summary
