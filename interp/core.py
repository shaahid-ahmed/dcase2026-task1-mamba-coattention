"""Shared pieces for every analysis: the evaluation-set container, BST taxonomy
helpers, the official hierarchical P/R/F metric, and small utilities.

The metric reproduces `hierarchical_prf_weighted` from the official baseline
(`evaluate.py`), including its behaviour of skipping classes that never occur as
a prediction (a ZeroDivisionError there). Pass `skip_undefined=False` to count
them as 0 instead.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

LAMBDA_TOP = 0.75  # DCASE 2026 Task 1 default


def top_code(class_code: str) -> str:
    """'fx-a' -> 'fx'."""
    return str(class_code).split("-")[0]


@dataclass
class EvalSet:
    """Inputs and labels for one model, aligned row by row.

    inputs:      modality name -> float tensor [N, d]. Order of the dict is the
                 positional order the adapter's forward expects.
    y:           [N] long tensor of class indices in the *model's* label space.
    class_names: model index -> BST class code (e.g. 'fx-a').
    ids:         sound ids (strings), for tracing examples back to Freesound.
    extra:       optional per-row metadata lists (e.g. 'uploader', 'confidence').
    """

    inputs: dict[str, torch.Tensor]
    y: torch.Tensor
    class_names: list[str]
    ids: list[str]
    extra: dict[str, list] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    @property
    def modalities(self) -> list[str]:
        return list(self.inputs.keys())

    @property
    def top_names(self) -> list[str]:
        seen: list[str] = []
        for c in self.class_names:
            t = top_code(c)
            if t not in seen:
                seen.append(t)
        return seen

    @property
    def top_of(self) -> torch.Tensor:
        """[C] long: class index -> top-level index."""
        tops = self.top_names
        return torch.tensor([tops.index(top_code(c)) for c in self.class_names], dtype=torch.long)

    @property
    def y_top(self) -> torch.Tensor:
        return self.top_of[self.y]

    def subset(self, idx: Iterable[int] | torch.Tensor) -> "EvalSet":
        idx_t = torch.as_tensor(list(idx) if not torch.is_tensor(idx) else idx, dtype=torch.long)
        il = idx_t.tolist()
        return EvalSet(
            inputs={k: v[idx_t] for k, v in self.inputs.items()},
            y=self.y[idx_t],
            class_names=self.class_names,
            ids=[self.ids[i] for i in il],
            extra={k: [v[i] for i in il] for k, v in self.extra.items()},
        )


def hierarchical_prf(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    lam: float = LAMBDA_TOP,
    classes: list[str] | None = None,
    skip_undefined: bool = True,
) -> dict:
    """Official-style macro hierarchical precision / recall / F (Kiritchenko et al., 2005).

    Each label is extended to {top, second}. For one pair, the overlap credit is
    1 for an exact match, lam * 1/2 when only the top level matches, else 0.
    Per class: precision averages over samples *predicted* as the class, recall
    over samples whose *ground truth* is the class; F is their harmonic mean.
    hP, hR, hF are means over classes.
    """
    y_true = [str(c) for c in y_true]
    y_pred = [str(c) for c in y_pred]
    if classes is None:
        classes = sorted(set(y_true) | set(y_pred))

    def credit(p: str, g: str) -> float:
        if p == g:
            return 1.0
        if top_code(p) == top_code(g):
            return lam * 0.5
        return 0.0

    per = {}
    for c in classes:
        pp = [credit(p, g) for p, g in zip(y_pred, y_true) if p == c]
        rr = [credit(p, g) for p, g in zip(y_pred, y_true) if g == c]
        if (not pp or not rr) and skip_undefined:
            continue
        P = float(np.mean(pp)) if pp else 0.0
        R = float(np.mean(rr)) if rr else 0.0
        F = 0.0 if P + R == 0 else 2 * P * R / (P + R)
        per[c] = {"hP": P, "hR": R, "hF": F, "n_true": len(rr), "n_pred": len(pp)}
    if not per:
        return {"hP": 0.0, "hR": 0.0, "hF": 0.0, "per_class": {}}
    return {
        "hP": float(np.mean([v["hP"] for v in per.values()])),
        "hR": float(np.mean([v["hR"] for v in per.values()])),
        "hF": float(np.mean([v["hF"] for v in per.values()])),
        "per_class": per,
    }


def score_logits(logits: torch.Tensor, es: EvalSet) -> dict:
    """hF / accuracy / top-level accuracy for a [N, C] logit tensor."""
    pred = logits.argmax(-1).cpu()
    names = es.class_names
    m = hierarchical_prf([names[i] for i in es.y.tolist()], [names[i] for i in pred.tolist()])
    m["accuracy"] = float((pred == es.y).float().mean())
    m["top_accuracy"] = float((es.top_of[pred] == es.y_top).float().mean())
    return m


@torch.no_grad()
def batched(fn, tensors: list[torch.Tensor], batch_size: int = 512) -> torch.Tensor:
    """Apply fn(*row_slices) over the first dimension in batches and concatenate."""
    n = tensors[0].shape[0]
    outs = [fn(*[t[i : i + batch_size] for t in tensors]) for i in range(0, n, batch_size)]
    return torch.cat(outs, 0)


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if torch.is_tensor(o):
            return o.tolist()
        return str(o)

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=default)


def seed_everything(seed: int = 0) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
