"""Linear probes on internal activations (read out with nnsight).

At every site we fit a logistic-regression probe for:
  * top_level    - the 5 BST families
  * second_level - the 23 classes
  * uploader     - the Freesound uploader, restricted to uploaders with >= 10
                   clips (a leakage / shortcut check), if available
  * confidence   - annotator confidence >= 4 vs. lower, if available

Accuracy is 5-fold cross-validated. Each probe is paired with a control task with
the same label distribution but labels permuted across clips (Hewitt & Liang,
2019); selectivity = accuracy - control accuracy. High selectivity means the
information is linearly present at that site, not just learnable by the probe.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from nnsight import NNsight
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..adapters import get_site
from ..core import save_json


def capture(adapter, inputs=None, sites=None, batch_size: int = 1024) -> dict[str, torch.Tensor]:
    """Return site -> [N, d] activations for the adapter's eval set (or given inputs)."""
    es = adapter.evalset
    inputs = inputs or es.inputs
    sites = sites or adapter.sites
    nmodel = NNsight(adapter.model)
    xs = [inputs[m] for m in adapter.modalities]
    n = xs[0].shape[0]
    chunks: dict[str, list] = {s: [] for s in sites}
    for i in range(0, n, batch_size):
        b = [x[i : i + batch_size] for x in xs]
        saved = {}
        with torch.no_grad():
            with nmodel.trace(*b):
                for s, path in sites.items():
                    saved[s] = get_site(nmodel, path).output.save()
        for s in sites:
            v = saved[s]
            v = v[0] if isinstance(v, (tuple, list)) else v
            chunks[s].append(v.detach().reshape(v.shape[0], -1).float())
    return {s: torch.cat(c, 0) for s, c in chunks.items()}


def _cv_acc(X, y, seed):
    counts = Counter(y)
    keep = np.array([counts[v] >= 5 for v in y])
    X, y = X[keep], np.asarray(y)[keep]
    if len(set(y)) < 2:
        return float("nan"), float("nan")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    acc = cross_val_score(clf, X, y, cv=cv).mean()
    rng = np.random.default_rng(seed)
    ctrl = cross_val_score(clf, X, rng.permutation(y), cv=cv).mean()
    return float(acc), float(ctrl)


def run(adapter, out_dir: str | Path, seed: int = 0, include_inputs: bool = True) -> dict:
    es = adapter.evalset
    acts = capture(adapter)
    if include_inputs:
        for m in adapter.modalities:
            acts = {f"input_{m}": es.inputs[m], **acts}

    tasks = {
        "top_level": [es.top_names[i] for i in es.y_top.tolist()],
        "second_level": [es.class_names[i] for i in es.y.tolist()],
    }
    if "uploader" in es.extra:
        up = [str(u) for u in es.extra["uploader"]]
        c = Counter(up)
        tasks["uploader"] = [u if c[u] >= 10 and u not in ("None", "nan") else None for u in up]
    if "confidence" in es.extra:
        conf = []
        for v in es.extra["confidence"]:
            try:
                conf.append("high" if float(v) >= 4 else "low")
            except (TypeError, ValueError):
                conf.append(None)
        tasks["confidence"] = conf

    rows = []
    for site, X in acts.items():
        Xn = X.numpy()
        for task, labels in tasks.items():
            mask = np.array([l is not None for l in labels])
            if mask.sum() < 50:
                continue
            acc, ctrl = _cv_acc(Xn[mask], [l for l in labels if l is not None], seed)
            rows.append({"site": site, "task": task, "dim": X.shape[1], "n": int(mask.sum()),
                         "accuracy": acc, "control_accuracy": ctrl,
                         "selectivity": acc - ctrl if acc == acc else float("nan")})
    df = pd.DataFrame(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "probes.csv", index=False)
    summary = {"table": df.to_dict(orient="records")}
    save_json(summary, out / "probes.json")
    return summary
