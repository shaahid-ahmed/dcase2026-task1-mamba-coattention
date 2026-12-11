"""Run the interpretability suite on trained models.

Examples (from the workspace root):

  # Official baseline or any Kucukoglu member (HATR checkpoints)
  python -m interp.run_all hatr \
      --repo external/baseline --run-dir external/baseline/model_output/both \
      --data-dir external/baseline/data --fold 0 --out results/interp/baseline_fold0

  # CP-JKU, from a capture made with interp/cpjku_capture.py
  python -m interp.run_all cpjku --capture-dir results/cpjku_capture/stage3_clap \
      --out results/interp/cpjku_stage3

  # Ensemble diversity across HATR members (same fold => same test clips)
  python -m interp.run_all ensemble --fold 0 --out results/interp/nyu_ensemble_fold0 \
      --member mixup03=external/kucukoglu:external/kucukoglu/model_outputs/model_output_mixup03/both:external/kucukoglu/data \
      --member bal_med=external/kucukoglu:external/kucukoglu/model_outputs/model_output_balanced_med/both:external/kucukoglu/data
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .adapters import CPJKUHeadAdapter, HATRAdapter, PrecomputedLogitsAdapter
from .analyses import (activation_patching, attribution, class_geometry, ensemble_diversity,
                       fusion_weights, modality_ablation, probes, sae)
from .core import save_json, score_logits, seed_everything

ALL = ["ablation", "patching", "attribution", "probes", "fusion", "geometry", "sae"]


def run_suite(adapter, out: Path, which: list[str], sae_train_acts=None, seed: int = 0) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    es = adapter.evalset
    report = {"model": adapter.name, "n_clips": len(es), "modalities": adapter.modalities,
              "sites": adapter.sites}
    base = score_logits(adapter.logits(es.inputs), es)
    report["scores"] = {k: base[k] for k in ("hF", "hP", "hR", "accuracy", "top_accuracy")}
    print(f"[{adapter.name}] n={len(es)}  hF={base['hF']:.4f}  acc={base['accuracy']:.4f}")
    steps = {
        "ablation": lambda: modality_ablation.run(adapter, out, seed=seed),
        "patching": lambda: activation_patching.run(adapter, out, seed=seed),
        "attribution": lambda: attribution.run(adapter, out, seed=seed),
        "probes": lambda: probes.run(adapter, out, seed=seed),
        "fusion": lambda: fusion_weights.run(adapter, out),
        "geometry": lambda: class_geometry.run(adapter, out),
        "sae": lambda: sae.run(adapter, out, train_acts=sae_train_acts, seed=seed),
    }
    for name in which:
        print(f"  - {name}")
        res = steps[name]()
        report[name] = {k: v for k, v in res.items() if k not in ("table", "features", "similarity")} \
            if isinstance(res, dict) else res
    save_json(report, out / "report.json")
    print(f"  wrote {out / 'report.json'}")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("hatr", help="official baseline or Kucukoglu_NYU member")
    h.add_argument("--repo", required=True)
    h.add_argument("--run-dir", required=True, help=".../<model_output_dir>/<mode>, containing fold_k/")
    h.add_argument("--data-dir", required=True, help="dir with processed_dataset.csv and class_dict.json")
    h.add_argument("--fold", type=int, default=0)
    h.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    h.add_argument("--metadata-csv", default=None, help="BSD10k metadata CSV, for uploader/confidence probes")
    h.add_argument("--aux-col", default=None, help="processed_dataset.csv column for a third modality")
    h.add_argument("--sae-train-split", default="train", choices=["train", "test", "none"])

    c = sub.add_parser("cpjku", help="CP-JKU fusion head, from interp/cpjku_capture.py output")
    c.add_argument("--capture-dir", required=True)
    c.add_argument("--features-file", default="features_bsd10k_logits.npz")
    c.add_argument("--ids-file", default=None, help="optional text file of clip ids to restrict to (e.g. the test split)")

    e = sub.add_parser("ensemble", help="diversity across HATR members")
    e.add_argument("--member", action="append", required=True,
                   help="name=repo_dir:run_dir:data_dir (repeat for each member); use "
                        "name=logits:run_dir:data_dir for members saved as test_logits.npy")
    e.add_argument("--fold", type=int, default=0)
    e.add_argument("--site", default="res_block_1")

    for sp in (h, c, e):
        sp.add_argument("--out", required=True)
        sp.add_argument("--seed", type=int, default=0)
    for sp in (h, c):
        sp.add_argument("--only", nargs="*", default=None, choices=ALL)
        sp.add_argument("--quick", action="store_true", help="at most 200 clips (wiring checks)")

    a = p.parse_args(argv)
    seed_everything(a.seed)
    out = Path(a.out)

    if a.cmd == "hatr":
        ad = HATRAdapter(a.repo, a.run_dir, a.data_dir, fold=a.fold, split=a.split,
                         metadata_csv=a.metadata_csv, aux_col=a.aux_col)
        if a.quick and len(ad.evalset) > 200:
            ad.evalset = ad.evalset.subset(range(200))
        train_acts = None
        which = a.only or ALL
        if "sae" in which and a.sae_train_split != "none" and a.sae_train_split != a.split:
            tr = HATRAdapter(a.repo, a.run_dir, a.data_dir, fold=a.fold, split=a.sae_train_split,
                             aux_col=a.aux_col)
            site = list(tr.sites)[-1]
            train_acts = probes.capture(tr, sites={site: tr.sites[site]})[site]
        run_suite(ad, out, which, sae_train_acts=train_acts, seed=a.seed)
    elif a.cmd == "cpjku":
        ids = None
        if a.ids_file:
            ids = [l.strip() for l in open(a.ids_file) if l.strip()]
        ad = CPJKUHeadAdapter(a.capture_dir, features_file=a.features_file, split_ids=ids)
        if a.quick and len(ad.evalset) > 200:
            ad.evalset = ad.evalset.subset(range(200))
        which = [w for w in (a.only or ALL) if w != "fusion"]
        run_suite(ad, out, which, seed=a.seed)
    else:
        adapters = []
        for spec in a.member:
            name, paths = spec.split("=", 1)
            repo, run_dir, data_dir = paths.split(":")
            if repo == "logits":
                adapters.append(PrecomputedLogitsAdapter(run_dir, data_dir, fold=a.fold, name=name))
            else:
                adapters.append(HATRAdapter(repo, run_dir, data_dir, fold=a.fold, split="test", name=name))
        res = ensemble_diversity.run(adapters, out, site=a.site)
        print(f"ensemble hF={res['ensemble']['hF']:.4f}  best member={res['best_member_hF']:.4f}  "
              f"oracle acc={res['oracle_accuracy']:.4f}")


if __name__ == "__main__":
    main()
