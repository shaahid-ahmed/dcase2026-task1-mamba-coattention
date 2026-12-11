"""Read HATR's attention-fusion weights: how much does each clip lean on audio vs. text?

HATR's fusion computes per-clip weights w = softmax(W2 tanh(W1 [h_a; h_t])) and
mixes h = w_a h_a + w_t h_t, so the weights are an explicit, built-in explanation.
We tabulate them per class and family, compare correct vs. wrong predictions, and
measure whether the text weight alone predicts errors (ROC AUC).

Caveat: attention weights are not attributions. A large weight on a modality with
a small-norm encoding can still contribute little; cross-check with
attribution.py and modality_ablation.py.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from ..core import save_json


def run(adapter, out_dir: str | Path) -> dict:
    es = adapter.evalset
    w = adapter.fusion_weights(es.inputs)
    if w is None:
        return {"skipped": "model has no attention fusion"}
    pred = adapter.logits(es.inputs).argmax(-1)
    df = pd.DataFrame(w.numpy(), columns=[f"w_{m}" for m in adapter.modalities[: w.shape[1]]])
    df["class"] = [es.class_names[i] for i in es.y.tolist()]
    df["top"] = [c.split("-")[0] for c in df["class"]]
    df["correct"] = (pred == es.y).numpy()
    df["id"] = es.ids
    cols = [c for c in df.columns if c.startswith("w_")]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "fusion_weights_per_clip.csv", index=False)
    by_class = df.groupby("class")[cols].agg(["mean", "std"])
    by_class.to_csv(out / "fusion_weights_by_class.csv")
    auc = None
    if "w_text" in df and df["correct"].nunique() == 2:
        auc = float(roc_auc_score(~df["correct"], df["w_text"]))
    summary = {"mean": df[cols].mean().to_dict(),
               "by_top": df.groupby("top")[cols].mean().to_dict(orient="index"),
               "by_correct": df.groupby("correct")[cols].mean().to_dict(orient="index"),
               "auc_text_weight_predicts_error": auc}
    save_json(summary, out / "fusion_weights.json")
    return summary
