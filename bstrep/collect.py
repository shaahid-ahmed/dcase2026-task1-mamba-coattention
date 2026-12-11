"""Collect every finished run, score it with one metric, and compare with the papers.

HATR models (baseline, Kucukoglu members) are re-scored from their fold checkpoints with the
official hierarchical metric (interp/core.py). The fine-tuned CLAP member is scored from its saved
test logits. CP-JKU runs are read from each run's summary.json. For Kucukoglu, each fold is also
compared clip by clip with the predictions the author shipped in the repo.

Writes <results>/replication_summary.csv and prints it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import pins
from .profile import ROOT, Profile
from .runs import Ledger

sys.path.insert(0, str(ROOT))
from interp.adapters import HATRAdapter, PrecomputedLogitsAdapter  # noqa: E402
from interp.core import hierarchical_prf, score_logits  # noqa: E402


def _fold_scores(repo: Path, run_dir: Path, data_dir: Path, author_dir: Path | None):
    scores, agree = [], []
    for k in range(5):
        if not (run_dir / f"fold_{k}" / "best_model.pth").exists():
            continue
        ad = HATRAdapter(repo, run_dir, data_dir, fold=k, split="test")
        logits = ad.logits(ad.evalset.inputs)
        scores.append(score_logits(logits, ad.evalset)["hF"])
        if author_dir is not None:
            f = author_dir / f"fold_{k}" / "evaluation" / "predictions.csv"
            if f.exists():
                theirs = pd.read_csv(f, dtype={"sound_id": str}).set_index("sound_id")["prediction"]
                names = ad.evalset.class_names
                ours = {i: names[j] for i, j in zip(ad.evalset.ids, logits.argmax(-1).tolist())}
                common = [i for i in ours if i in theirs.index]
                if common:
                    agree.append(float(np.mean([ours[i] == theirs[i] for i in common])))
    return scores, agree


def _author_fold_scores(author_dir: Path) -> list[float]:
    out = []
    for k in range(5):
        f = author_dir / f"fold_{k}" / "evaluation" / "predictions.csv"
        if f.exists():
            d = pd.read_csv(f)
            out.append(hierarchical_prf(d["ground_truth"], d["prediction"])["hF"])
    return out


def collect(p: Profile) -> pd.DataFrame:
    reported = yaml.safe_load(open(ROOT / "configs" / "reported_results.yaml"))
    rows = []

    def add(system, model, vals, ref=None, **extra):
        v = np.asarray(vals, float) * 100
        rows.append({"system": system, "model": model, "n": len(v),
                     "ours_mean": round(float(v.mean()), 2) if len(v) else None,
                     "ours_std": round(float(v.std(ddof=1)), 2) if len(v) > 1 else None,
                     "reported_mean": (ref or {}).get("mean"), "reported_std": (ref or {}).get("std"), **extra})

    b = p.repo("baseline")
    for mode, key in (("both", "multimodal"), ("audio", "audio")):
        s, _ = _fold_scores(b, b / "model_output" / mode, b / "data", None)
        if s:
            add("baseline", mode, s, reported["baseline"][key], protocol="5-fold CV")

    k = p.repo("kucukoglu")
    names = {"baseline": "baseline_repro", "mixup03": "mixup03", "bal_med": "balanced_med",
             "xswap": "xswap_noise"}   # cnx_mix02 has no single-model number in the report
    for key, (cfg, outdir, datadir) in pins.NYU_MEMBERS.items():
        run = k / outdir / "both"
        if not run.exists():
            continue
        author = k / "authors_model_outputs" / outdir.replace("model_outputs/", "") / "both"
        author = author if author.exists() else None
        s, agree = _fold_scores(k, run, k / datadir, author)
        if s:
            add("kucukoglu", key, s, reported["kucukoglu"].get(names.get(key, key)), protocol="5-fold CV",
                author_shipped_mean=round(100 * float(np.mean(_author_fold_scores(author))), 2) if author else None,
                same_prediction_as_author=round(float(np.mean(agree)), 3) if agree else None)
    ft = k / "model_outputs" / "model_output_finetune" / "both"
    if ft.exists():
        s = []
        for f in range(5):
            if (ft / f"fold_{f}" / "test_logits.npy").exists():
                ad = PrecomputedLogitsAdapter(ft, k / "data", fold=f)
                s.append(score_logits(ad.logits(ad.evalset.inputs), ad.evalset)["hF"])
        if s:
            add("kucukoglu", "clap_finetune", s, None, protocol="5-fold CV")
    ens_log = p.logs / "nyu_ensemble.log"
    if ens_log.exists():
        rows.append({"system": "kucukoglu", "model": "ensemble (see log)", "n": None,
                     "reported_mean": reported["kucukoglu"]["ensemble_task1_1"]["mean"],
                     "reported_std": reported["kucukoglu"]["ensemble_task1_1"]["std"], "log": str(ens_log)})

    groups: dict[str, list[float]] = {}
    for r in Ledger(p.results / "runs.tsv").rows():
        if r["status"] != "done" or not r["tag"].startswith(("s1_", "s2_", "s3_")):
            continue
        rd = p.results / "cpjku_capture" / r["tag"] / "run_dir.txt"
        if not rd.exists():
            continue
        summ = Path(rd.read_text().strip()) / "summary.json"
        if summ.exists():
            tr = json.load(open(summ)).get("test_results") or [{}]
            f1 = tr[0].get("test/hierarchical_f1")
            if f1 is not None:
                groups.setdefault(r["tag"].rsplit("_", 1)[0], []).append(float(f1))
    for g, vals in sorted(groups.items()):
        add("cpjku", g, vals, reported["cpjku"].get(g), protocol="held-out BSD10k split, per seed")

    df = pd.DataFrame(rows)
    out = p.results / "replication_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.to_string(index=False) if len(df) else "No finished runs yet.")
    print(f"\nwrote {out}")
    return df
