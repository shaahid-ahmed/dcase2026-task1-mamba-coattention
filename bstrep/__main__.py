"""bstrep: replicate the DCASE 2026 Task 1 baseline, CP-JKU and Kucukoglu_NYU, locally or on Kaggle.

  python -m bstrep info
  python -m bstrep setup  --repos --deps --data BSD10k-v1.2:metadata,features --llm-cache --checkpoints lclap
  python -m bstrep check  --target hatr|nyu-gpu|cpjku|cpjku-stage2|m2d|interp ...
  python -m bstrep smoke  --target hatr|nyu-gpu|cpjku [--backbones lclap,m2d] [--stages 1,2,3]
  python -m bstrep run baseline
  python -m bstrep run kucukoglu --parts members,single,convnext,finetune,ensemble [--folds 0,1,2]
  python -m bstrep run cpjku --stages 1 --seeds 865021 --backbones lclap --llm both [--max-hours 11.3]
  python -m bstrep interp <hatr|cpjku|ensemble> ...      (same arguments as interp/run_all.py)
  python -m bstrep collect
  python -m bstrep restore                                   (Kaggle: continue from an earlier session)
  python -m bstrep finalize                                  (Kaggle: last cell, keeps the output small)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import checks, fetch, layout, pins, runs
from .profile import ROOT, detect, hardware, session_hours


def _ints(s):
    return [int(x) for x in str(s).split(",") if x.strip()]


def _llm(s):
    return {"both": (False, True), "on": (True,), "off": (False,)}[s]


def cmd_info(p, a):
    print(json.dumps({**p.as_dict(), "hardware": hardware(), "session_hours": session_hours()}, indent=2))


def cmd_setup(p, a):
    for d in (p.work, p.data, p.ckpt, p.scratch, p.results):
        Path(d).mkdir(parents=True, exist_ok=True)
    if a.repos:
        fetch.clone_repos(p)
    if a.deps:
        fetch.install_deps(p, convnext=not a.no_convnext)
    for spec in a.data or []:
        ds, _, parts = spec.partition(":")
        fetch.get_dataset(p, ds, tuple((parts or "metadata,features").split(",")), keep_zips=a.keep_zips)
    if a.llm_cache:
        fetch.get_llm_cache(p)
    if a.checkpoints:
        names = a.checkpoints.split(",")
        if "lclap_fusion" in names:   # Kucukoglu's scripts fetch this through the Hugging Face cache
            names.remove("lclap_fusion")
            from huggingface_hub import hf_hub_download
            print("  ", hf_hub_download("lukewys/laion_clap", "630k-audioset-fusion-best.pt"))
        fetch.get_checkpoints(p, names)
    notes = layout.link_all(p)
    if notes:
        print("linked: " + ", ".join(notes))
    fetch.write_stamp(p)


def cmd_check(p, a):
    layout.link_all(p)
    r = checks.run(p, a.target)
    sys.exit(1 if r.failed else 0)


def cmd_smoke(p, a):
    ok = True
    if "hatr" in a.target:
        ok &= runs.run_baseline(p, smoke=True)
        ok &= runs.run_kucukoglu(p, parts=("members", "single", "ensemble"), smoke=True)
        ok &= _smoke_interp_hatr(p)
    if "nyu-gpu" in a.target:
        ok &= runs.run_kucukoglu(p, parts=("convnext", "finetune", "ensemble"), smoke=True)
    if "cpjku" in a.target:
        stages = tuple(_ints(a.stages))
        ok_runs = runs.run_cpjku(p, stages=stages, seeds=[1], backbones=a.backbones.split(","), llm=(False, True),
                                 smoke=True, batch=a.batch, accumulate=a.accumulate, teach_stage2=2 in stages,
                                 num_workers=a.num_workers, head_lr=a.head_lr)
        ok &= ok_runs and _smoke_interp_cpjku(p)
        _print_estimates(p, a)
    print("\n== SMOKE " + ("PASSED: the full runs will execute the same code paths" if ok else
                           "FAILED: read the log tail above; nothing long has been started"))
    sys.exit(0 if ok else 1)


def _smoke_interp_hatr(p) -> bool:
    repo = p.results / "smoke" / "repos" / "baseline"
    cmd = [sys.executable, "-m", "interp.run_all", "hatr", "--repo", str(repo), "--run-dir",
           str(repo / "model_output" / "both"), "--data-dir", str(repo / "data"), "--fold", "0",
           "--metadata-csv", str(p.bsd("BSD10k-v1.2") / "metadata" / "BSD10k_metadata.csv"),
           "--out", str(p.results / "smoke" / "interp_hatr"), "--quick"]
    return runs.step(runs.Ledger(p.results / "smoke" / "runs.tsv"), "interp_hatr", cmd, ROOT,
                     p.results / "smoke" / "logs" / "interp_hatr.log", runs.pyenv(), force=True)


def _smoke_interp_cpjku(p) -> bool:
    cap_dir = p.results / "smoke" / "cpjku_capture"
    # Prefer an LLM-on capture (what most backbones produce), but fall back to an LLM-off one: the six
    # modifications/controls arms (lclap_m1/c1a/c1b/c1c/m2/c2) are forced llm=(False,) unconditionally
    # (no GPT/LLM input anywhere), so a smoke run over only those arms never produces an "_llm_" capture
    # at all -- that is expected, not a sign the interpretability code path is broken.
    caps = [c for c in sorted(cap_dir.glob("s1_*_llm_*")) if (c / "head.pt").exists()]
    if not caps:
        caps = [c for c in sorted(cap_dir.glob("s1_*_nollm_*")) if (c / "head.pt").exists()]
    if not caps:
        print("no CP-JKU capture to test the interpretability suite on")
        return False
    cmd = [sys.executable, "-m", "interp.run_all", "cpjku", "--capture-dir", str(caps[0]),
           "--out", str(p.results / "smoke" / "interp_cpjku"), "--quick"]
    return runs.step(runs.Ledger(p.results / "smoke" / "runs.tsv"), "interp_cpjku", cmd, ROOT,
                     p.results / "smoke" / "logs" / "interp_cpjku.log", runs.pyenv(), force=True)


def _print_estimates(p, a):
    seeds = _ints(a.seeds) if a.seeds else pins.CPJKU_SEEDS[:1]
    plan = runs.cpjku_plan(tuple(_ints(a.stages)), seeds, a.backbones.split(","), (False, True),
                           2 in _ints(a.stages), {1: a.epochs} if a.epochs else {}, a.head_lr)
    print(f"\n== Estimated time of the full CP-JKU runs on this machine (upper bound: all "
          f"{a.epochs or 30} stage-1 epochs, longest clips)")
    total = 0.0
    for r in plan:
        h = runs.estimate_cpjku_hours(p.results / "smoke", r, p)
        total += h or 0
        flag = "  > Kaggle 12 h session!" if h and h > 11.3 else ""
        print(f"   {r.tag:<28} {'?' if h is None else f'{h:5.1f} h'}{flag}")
    print(f"   {'total':<28} {total:5.1f} h")
    (p.results / "smoke" / "estimates.json").write_text(json.dumps(
        {r.tag: runs.estimate_cpjku_hours(p.results / "smoke", r, p) for r in plan}, indent=2))


def cmd_run(p, a):
    if a.system == "baseline":
        ok = runs.run_baseline(p)
    elif a.system == "kucukoglu":
        ok = runs.run_kucukoglu(p, parts=tuple(a.parts.split(",")), folds=_ints(a.folds) if a.folds else None,
                                max_hours=a.max_hours)
    else:
        epochs = {1: a.epochs} if a.epochs else {}
        ok = runs.run_cpjku(p, stages=tuple(_ints(a.stages)), seeds=_ints(a.seeds) if a.seeds else None,
                            backbones=a.backbones.split(","), llm=_llm(a.llm), batch=a.batch,
                            accumulate=a.accumulate, epochs=epochs, teach_stage2=a.teach_stage2,
                            max_hours=a.max_hours, estimate_from=p.results / "smoke",
                            num_workers=a.num_workers, head_lr=a.head_lr, fold=a.fold,
                            kd=(a.kd_dir, a.kd_weight) if a.kd_dir else None, holdout=a.holdout_part,
                            sample_weight=a.sample_weight_file)
    sys.exit(0 if ok else 1)


def cmd_restore(p, a):
    """Kaggle: copy results of an earlier session (attached as input) into /kaggle/working/bst."""
    srcs = [d for d in Path("/kaggle/input").glob("*/**/bst") if (d / "results").exists()] if p.on_kaggle else \
        [Path(x) for x in a.src]
    if not srcs:
        print("nothing to restore (attach an earlier version's output as an input)")
        return
    if p.repo("kucukoglu").exists():
        runs.set_aside_author_outputs(p.repo("kucukoglu"))
    for src in srcs:
        print(f"restoring from {src}")
        for rel in ["results", "external/kucukoglu/model_outputs", "external/kucukoglu/authors_model_outputs",
                    "external/baseline/model_output", "external/baseline/data"] + \
                   [str(x.relative_to(src)) for x in (src / "external" / "kucukoglu").glob("model_output_*")] + \
                   [str(x.relative_to(src)) for x in (src / "external" / "kucukoglu").glob("data*")]:
            s, d = src / rel, p.work / rel
            if s.exists():
                shutil.copytree(s, d, symlinks=True, dirs_exist_ok=True)
                print(f"   {rel}")
    layout.link_all(p)


def cmd_finalize(p, a):
    """End of a Kaggle session: drop links into the datasets and temporary files from the output."""
    smoke = p.results / "smoke"
    shutil.rmtree(smoke / "repos", ignore_errors=True)                 # disposable smoke copies
    for ck in smoke.glob("cpjku_runs/**/checkpoints"):
        shutil.rmtree(ck, ignore_errors=True)
    n = layout.unlink_all(p)
    shutil.rmtree(p.scratch, ignore_errors=True)
    print(f"removed {n} links and the scratch folder; output size:")
    subprocess.call(["du", "-sh", str(p.work)])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bstrep", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("info")
    s = sp.add_parser("setup")
    s.add_argument("--repos", action="store_true")
    s.add_argument("--deps", action="store_true")
    s.add_argument("--no-convnext", action="store_true")
    s.add_argument("--data", action="append", help="BSD10k-v1.2:metadata,features,audio (repeatable)")
    s.add_argument("--keep-zips", action="store_true")
    s.add_argument("--llm-cache", action="store_true")
    s.add_argument("--checkpoints", help="comma list of " + ",".join(pins.CHECKPOINTS))
    c = sp.add_parser("check")
    c.add_argument("--target", nargs="+", default=["hatr"], choices=list(checks.TARGETS))
    m = sp.add_parser("smoke")
    m.add_argument("--target", nargs="+", default=["hatr"], choices=["hatr", "nyu-gpu", "cpjku"])
    m.add_argument("--backbones", default="lclap")
    m.add_argument("--stages", default="1")
    m.add_argument("--seeds", default=None, help="seeds of the full plan (for the time estimate)")
    m.add_argument("--batch", type=int, default=None)
    m.add_argument("--accumulate", type=int, default=None)
    m.add_argument("--num-workers", type=int, default=None)
    m.add_argument("--head-lr", default=None)
    m.add_argument("--epochs", type=int, default=None, help="stage-1 epochs of the planned full runs (estimate)")
    r = sp.add_parser("run")
    r.add_argument("system", choices=["baseline", "kucukoglu", "cpjku"])
    r.add_argument("--parts", default="members,single,ensemble")
    r.add_argument("--folds", default=None)
    r.add_argument("--stages", default="1")
    r.add_argument("--seeds", default=None)
    r.add_argument("--backbones", default="lclap")
    r.add_argument("--llm", default="both", choices=["both", "on", "off"])
    r.add_argument("--batch", type=int, default=None)
    r.add_argument("--accumulate", type=int, default=None)
    r.add_argument("--epochs", type=int, default=None, help="stage-1 epochs (paper: 30)")
    r.add_argument("--teach-stage2", action="store_true", help="stage-1 LLM runs also export BSD35k-CS logits")
    r.add_argument("--max-hours", type=float, default=None, help="refuse to start a run that will not finish in time")
    r.add_argument("--num-workers", type=int, default=None)
    r.add_argument("--head-lr", default=None, help="stage-1 learning rate for non-pretrained parameters, e.g. 1e-4")
    r.add_argument("--fold", type=int, default=None, help="cpjku stage 1 only: BSD10k fold 0-4 (default: training.py's fold 0, old tags)")
    r.add_argument("--kd-dir", default=None, help="cpjku stage 1: teacher folder with bsd10k_logits.npz (training clips of this fold only)")
    r.add_argument("--holdout-part", type=int, default=None, help="cpjku stage 1: cross-fitting, drop training part K of 5 (honest predictions for it)")
    r.add_argument("--sample-weight-file", default=None, help="cpjku stage 1: JSON {sound_id: weight} for training clips (missing = 1.0)")
    r.add_argument("--kd-weight", default="0.5", help="weight of the teacher soft-label loss (rest is the hard-label CE)")
    i = sp.add_parser("interp", add_help=False)
    i.add_argument("rest", nargs=argparse.REMAINDER)
    sp.add_parser("collect")
    sp.add_parser("finalize")
    rs = sp.add_parser("restore")
    rs.add_argument("--src", nargs="*", default=[])
    a = ap.parse_args(argv)
    p = detect()
    if a.cmd == "interp":
        sys.exit(subprocess.call([sys.executable, "-m", "interp.run_all", *a.rest], cwd=ROOT))
    if a.cmd == "collect":
        from .collect import collect
        collect(p)
        return
    {"info": cmd_info, "setup": cmd_setup, "check": cmd_check, "smoke": cmd_smoke, "run": cmd_run,
     "restore": cmd_restore, "finalize": cmd_finalize}[a.cmd](p, a)


if __name__ == "__main__":
    main()
