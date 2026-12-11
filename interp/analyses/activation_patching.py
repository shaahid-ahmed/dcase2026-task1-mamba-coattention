"""Causal activation patching with nnsight.

Question: after one input modality is corrupted, which internal site carries the
information that restores the correct answer?

For each clean clip i we build a corrupted copy by replacing ONE modality block
with the block of a clip j from a different top-level class. We then:

  1. run the clean input and save every site's output (nnsight .save());
  2. run the corrupted input -> corrupted logits;
  3. for each site s, run the corrupted input again but overwrite s's output
     with the saved clean activation, and read the logits.

Metric (per clip, then averaged):
    LD(x)    = logit_true(x) - logit_donor_class(x)
    recovery = (LD_patched - LD_corrupt) / (LD_clean - LD_corrupt)
Recovery 1 means that site alone carries everything the corruption destroyed;
0 means patching it does nothing. Clips where the corruption barely changed the
logit difference (|LD_clean - LD_corrupt| < min_effect) are excluded.

Whole-site patching is coarse: every site downstream of the point where the
modalities merge trivially recovers 100%. So we also patch ONE UNIT at a time at
`unit_site` (default: the first site after fusion) and rank units by recovery.
Units with high recovery for a corrupted modality are where that modality's
evidence is carried after fusion - candidates for closer inspection or steering.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from nnsight import NNsight

from ..adapters import get_site
from ..core import save_json


def _trace_save(nmodel, xs, sites):
    saved = {}
    with torch.no_grad():
        with nmodel.trace(*xs):
            for s, path in sites.items():
                saved[s] = get_site(nmodel, path).output.save()
            out = nmodel.output.save()
    return saved, out


def _trace_patch(nmodel, xs, path, value):
    with torch.no_grad():
        with nmodel.trace(*xs):
            get_site(nmodel, path).output = value
            out = nmodel.output.save()
    return out


def _default_unit_site(adapter) -> str:
    for s in adapter.sites:
        if not s.endswith("_encoder"):
            return s
    return list(adapter.sites)[-1]


def run(adapter, out_dir: str | Path, n_max: int = 1000, min_effect: float = 0.5, seed: int = 0,
        unit_site: str | None = None, max_units: int = 512) -> dict:
    es = adapter.evalset
    gen = torch.Generator().manual_seed(seed)
    n = min(len(es), n_max)
    idx = torch.randperm(len(es), generator=gen)[:n]
    sub = es.subset(idx)
    yt = sub.y_top
    donors = torch.empty(n, dtype=torch.long)
    for i in range(n):
        pool = torch.nonzero(yt != yt[i]).flatten()
        donors[i] = pool[torch.randint(len(pool), (1,), generator=gen)]

    nmodel = NNsight(adapter.model)
    clean_xs = [sub.inputs[m] for m in adapter.modalities]
    clean_acts, clean_logits = _trace_save(nmodel, clean_xs, adapter.sites)
    donor_class = sub.y[donors]
    ar = torch.arange(n)

    def ld(logits):
        return logits[ar, sub.y] - logits[ar, donor_class]

    unit_site = unit_site or _default_unit_site(adapter)
    unit_path = adapter.sites[unit_site]
    rows, unit_rows = [], []
    for corrupt_m in adapter.modalities:
        xs = [x.clone() for x in clean_xs]
        k = adapter.modalities.index(corrupt_m)
        xs[k] = clean_xs[k][donors]
        corrupt_acts, corrupt_logits = _trace_save(nmodel, xs, {unit_site: unit_path})
        denom = ld(clean_logits) - ld(corrupt_logits)
        valid = denom.abs() >= min_effect
        for site, path in adapter.sites.items():
            patched = _trace_patch(nmodel, xs, path, clean_acts[site])
            rec = (ld(patched) - ld(corrupt_logits)) / denom
            rows.append({
                "corrupted_modality": corrupt_m, "site": site,
                "recovery_mean": float(rec[valid].mean()) if valid.any() else float("nan"),
                "recovery_median": float(rec[valid].median()) if valid.any() else float("nan"),
                "n_effective": int(valid.sum()),
                "acc_clean": float((clean_logits.argmax(-1) == sub.y).float().mean()),
                "acc_corrupt": float((corrupt_logits.argmax(-1) == sub.y).float().mean()),
                "acc_patched": float((patched.argmax(-1) == sub.y).float().mean()),
            })
        # unit-level patching at unit_site
        if valid.any():
            C = clean_acts[unit_site]
            K = corrupt_acts[unit_site]
            gap = (C - K).abs().mean(0)
            units = gap.argsort(descending=True)[: min(max_units, gap.numel())].tolist()
            for j in units:
                v = K.clone()
                v[:, j] = C[:, j]
                patched = _trace_patch(nmodel, xs, unit_path, v)
                rec = (ld(patched) - ld(corrupt_logits)) / denom
                unit_rows.append({"corrupted_modality": corrupt_m, "site": unit_site, "unit": j,
                                  "recovery_mean": float(rec[valid].mean()),
                                  "mean_abs_clean_minus_corrupt": float(gap[j])})

    df = pd.DataFrame(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "activation_patching.csv", index=False)
    udf = pd.DataFrame(unit_rows)
    top_units = {}
    if len(udf):
        udf = udf.sort_values(["corrupted_modality", "recovery_mean"], ascending=[True, False])
        udf.to_csv(out / f"activation_patching_units_{unit_site}.csv", index=False)
        for m, g in udf.groupby("corrupted_modality"):
            top_units[m] = g.head(10)[["unit", "recovery_mean"]].to_dict(orient="records")
    summary = {"n_clips": n, "min_effect": min_effect, "unit_site": unit_site,
               "top_units": top_units, "table": df.to_dict(orient="records")}
    save_json(summary, out / "activation_patching.json")
    return summary
