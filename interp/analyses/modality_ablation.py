"""Modality ablation: how much does the prediction depend on each input block?

For every modality block (audio, text, LLM prior, ...) we replace it and re-score:

  zero        block set to 0                      (crude; can be off-distribution)
  mean        block set to its dataset mean       (removes sample-specific information)
  shuffle     block taken from a random other clip (keeps the marginal distribution)
  same_class  block from a random clip of the SAME class   (tests reliance on clip-specific detail)
  other_top   block from a clip of a DIFFERENT top-level class (counterfactual conflict)

Outputs per (modality, method): hF, accuracy, top-level accuracy, the share of
predictions that change, and the mean drop in true-class probability.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from ..core import save_json, score_logits

METHODS = ("zero", "mean", "shuffle", "same_class", "other_top")


def _donor_index(es, method: str, gen: torch.Generator) -> torch.Tensor:
    n = len(es)
    y, yt = es.y, es.y_top
    if method == "shuffle":
        return torch.randperm(n, generator=gen)
    donors = torch.empty(n, dtype=torch.long)
    for i in range(n):
        if method == "same_class":
            pool = torch.nonzero((y == y[i]) & (torch.arange(n) != i)).flatten()
        else:  # other_top
            pool = torch.nonzero(yt != yt[i]).flatten()
        if len(pool) == 0:
            pool = torch.arange(n)
        donors[i] = pool[torch.randint(len(pool), (1,), generator=gen)]
    return donors


def run(adapter, out_dir: str | Path, seed: int = 0) -> dict:
    es = adapter.evalset
    gen = torch.Generator().manual_seed(seed)
    base_logits = adapter.logits(es.inputs)
    base = score_logits(base_logits, es)
    base_pred = base_logits.argmax(-1)
    base_p_true = base_logits.softmax(-1).gather(1, es.y[:, None]).squeeze(1)

    rows = [{"modality": "-", "method": "none", "hF": base["hF"], "accuracy": base["accuracy"],
             "top_accuracy": base["top_accuracy"], "changed_pred": 0.0, "delta_p_true": 0.0}]
    for m in es.modalities:
        for method in METHODS:
            x = es.inputs[m]
            if method == "zero":
                xm = torch.zeros_like(x)
            elif method == "mean":
                xm = x.mean(0, keepdim=True).expand_as(x).clone()
            else:
                xm = x[_donor_index(es, method, gen)]
            inputs = dict(es.inputs)
            inputs[m] = xm
            lg = adapter.logits(inputs)
            s = score_logits(lg, es)
            p_true = lg.softmax(-1).gather(1, es.y[:, None]).squeeze(1)
            rows.append({
                "modality": m, "method": method, "hF": s["hF"], "accuracy": s["accuracy"],
                "top_accuracy": s["top_accuracy"],
                "changed_pred": float((lg.argmax(-1) != base_pred).float().mean()),
                "delta_p_true": float((p_true - base_p_true).mean()),
            })
    df = pd.DataFrame(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "modality_ablation.csv", index=False)
    summary = {"baseline": base["hF"], "table": df.to_dict(orient="records")}
    save_json(summary, out / "modality_ablation.json")
    return summary
