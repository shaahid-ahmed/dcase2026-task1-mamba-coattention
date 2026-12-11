"""Run the three systems: full runs and small "smoke" runs that exercise exactly the same code.

Every step is recorded in <results>/runs.tsv and skipped when it already succeeded, so a run
interrupted by a Kaggle session limit or a closed laptop continues where it stopped.
"""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import layout, pins
from .profile import ROOT, Profile, session_hours

PY = sys.executable


# ====================================================================== bookkeeping
class Ledger:
    COLS = ["tag", "status", "seconds", "finished", "log", "extra"]

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text("\t".join(self.COLS) + "\n")

    def rows(self) -> list[dict]:
        with open(self.path, newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    def done(self, tag: str) -> dict | None:
        hits = [r for r in self.rows() if r["tag"] == tag and r["status"] == "done"]
        return hits[-1] if hits else None

    def add(self, tag, status, seconds, log, extra=None):
        with open(self.path, "a", newline="") as f:
            f.write("\t".join([tag, status, f"{seconds:.0f}", time.strftime("%Y-%m-%d %H:%M"),
                               str(log), json.dumps(extra or {})]) + "\n")


def stream(cmd, cwd: Path, env: dict, log: Path, quiet: bool = False) -> int:
    """Run cmd, write everything to `log`, echo a readable subset (progress bars collapsed)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, **{k: str(v) for k, v in env.items()}}
    full_env.setdefault("PYTHONUNBUFFERED", "1")
    with open(log, "a") as fh:
        fh.write(f"\n$ cd {cwd} && {' '.join(map(str, cmd))}\n")
        proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=full_env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
        last_echo = 0.0
        for line in proc.stdout:
            fh.write(line)
            seg = line.rstrip("\n").split("\r")[-1]
            is_bar = "\r" in line or "it/s]" in seg or "s/it]" in seg
            now = time.time()
            if not quiet and seg.strip() and (not is_bar or now - last_echo > 60):
                print(seg[:300], flush=True)
                last_echo = now if is_bar else last_echo
        return proc.wait()


def step(ledger: Ledger, tag: str, cmd, cwd: Path, log: Path, env=None, force=False, quiet=False,
         expect=None) -> bool:
    """Run one step. `expect` is a function returning an error string if the step's outputs are
    missing: some scripts print an error and still exit 0 (e.g. "no GPU detected")."""
    if not force and ledger.done(tag):
        print(f"[skip] {tag} (already done)")
        return True
    print(f"\n=== {tag}   (log: {log})", flush=True)
    t0 = time.time()
    rc = stream(cmd, cwd, env or {}, log, quiet=quiet)
    dt = time.time() - t0
    problem = expect() if (rc == 0 and expect is not None) else None
    if problem:
        with open(log, "a") as fh:
            fh.write(f"\n[bstrep] exit code 0 but outputs are missing: {problem}\n")
        rc = 99
    ledger.add(tag, "done" if rc == 0 else f"failed({rc})", dt, log)
    status = "done" if rc == 0 else (f"FAILED: {problem}" if problem else f"FAILED with exit code {rc}")
    print(f"=== {tag}: {status} in {dt / 60:.1f} min", flush=True)
    if rc != 0:
        tail = Path(log).read_text(errors="replace").splitlines()[-25:]
        print("---- last lines of the log ----\n" + "\n".join(tail), flush=True)
    return rc == 0


def exec_cmd(script: str, *args, sets: dict | None = None, workers: int | None = None) -> list:
    cmd = [PY, "-m", "bstrep.exec_script"]          # options first: everything after the script
    for k, v in (sets or {}).items():               # path is passed to the script itself
        cmd += ["--set", f"{k}={v}"]
    if workers is not None:
        cmd += ["--workers", str(workers)]
    if sys.platform == "darwin":
        cmd += ["--fork"]
    return cmd + [script, *args]


def pyenv() -> dict:
    """Make `python -m bstrep...` importable from inside the repos, and import CP-JKU from this
    workspace's clone. CP-JKU finds data/processed_metadata relative to its own source folder, so
    an editable install pointing at another clone would silently train without LLM priors."""
    from .profile import detect
    cp_src = detect().repo("cpjku") / "src"
    return {"PYTHONPATH": os.pathsep.join([str(cp_src), str(ROOT), os.environ.get("PYTHONPATH", "")])}


# ====================================================================== smoke helpers
def smoke_ids(p: Profile, per_class: int = 12, seed: int = 0, longest: bool = False) -> list[str]:
    """A fixed, class-balanced subset of BSD10k sound ids (longest clips first if asked)."""
    meta = p.bsd("BSD10k-v1.2") / "metadata" / "BSD10k_metadata.csv"
    with open(meta, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["class"] in pins.CLASSES]
    by = {}
    for r in rows:
        by.setdefault(r["class"], []).append(r["sound_id"])
    rng = random.Random(seed)
    out = []
    audio = p.bsd("BSD10k-v1.2") / "audio"
    for c in pins.CLASSES:
        ids = by.get(c, [])
        if longest and audio.exists():
            ids = sorted(ids, key=lambda i: -(audio / f"{i}.wav").stat().st_size if (audio / f"{i}.wav").exists() else 0)
        else:
            rng.shuffle(ids)
        out += ids[:per_class]
    return out


def copy_repo(src: Path, dst: Path) -> Path:
    """Fresh copy of a repo for smoke tests (no outputs, no data)."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(
        ".git", "model_output*", "data_*", "__pycache__", "outpu", "output", "checkpoints"))
    # keep repo-shipped files in data/ (baseline ships data/bst_colours.json) but no dataset links
    for ds in ("BSD10k-v1.2", "BSD35k-CS", "BSD10k", "processed_metadata", "BSD2k"):
        q = dst / "data" / ds
        if q.is_symlink():
            q.unlink()
        elif q.exists():
            shutil.rmtree(q)
    return dst


def link_smoke_data(p: Profile, repo: Path, ids: list[str] | None, audio_subset: bool) -> None:
    for ds in ("BSD10k-v1.2", "BSD35k-CS"):
        if p.bsd(ds).exists():
            layout.link_dataset(p.bsd(ds), repo / "data" / ds)
    if audio_subset and ids is not None and (p.bsd("BSD10k-v1.2") / "audio").exists():
        a = repo / "data" / "BSD10k-v1.2" / "audio"
        if a.is_symlink():
            a.unlink()
        a.mkdir(exist_ok=True)
        for i in ids:
            src = p.bsd("BSD10k-v1.2") / "audio" / f"{i}.wav"
            if src.exists() and not (a / src.name).exists():
                (a / src.name).symlink_to(src)


def subsample_processed(csv_path: Path, ids: list[str], extra_per_class: int = 12) -> int:
    import pandas as pd
    df = pd.read_csv(csv_path)
    keep = set(map(str, ids))
    if "dataset_source" in df.columns:
        prim = df["dataset_source"] == df["dataset_source"].iloc[0]
        a = df[prim & df["index"].astype(str).isin(keep)]
        b = df[~prim].groupby("class", group_keys=False).head(extra_per_class)
        out = pd.concat([a, b])
    else:
        out = df[df["index"].astype(str).isin(keep)]
    out.to_csv(csv_path, index=False)
    return len(out)


# ====================================================================== HATR systems
def _cfg_out(repo: Path, cfg: str | None) -> tuple[str, str]:
    if cfg is None:
        return "data", "model_output"
    c = yaml.safe_load(open(repo / "configs" / cfg))
    return str(c.get("output_path", "data")).lstrip("./"), str(c.get("model_output_dir", "./model_outputs/model_output"))


def hatr_train(p, ledger, repo: Path, tag: str, cfg: str | None, logdir: Path, ids=None, force=False) -> bool:
    """build_dataset -> (subsample) -> train_test -> summarize, for the baseline (cfg None) or a Kucukoglu config."""
    scripts = repo / "scripts" if cfg else repo
    env = {**pyenv(), **({"CONFIG_FILE": f"configs/{cfg}"} if cfg else {})}
    log = logdir / f"{tag}.log"
    if not force and ledger.done(tag):
        print(f"[skip] {tag} (already done)")
        return True
    if not step(ledger, f"{tag}:build", exec_cmd(str(scripts / "build_dataset.py")), repo, log, env, force=True, quiet=True):
        return False
    out_path, model_dir = _cfg_out(repo, cfg)
    if ids is not None:
        n = subsample_processed(repo / out_path / "processed_dataset.csv", ids)
        print(f"  smoke: kept {n} rows of {out_path}/processed_dataset.csv")
    sets = {"num_epochs": 3} if ids is not None else {}       # smoke: 3 epochs per fold
    name = model_dir.lstrip("./")

    def trained():
        c = yaml.safe_load(open(repo / "configs" / cfg)) if cfg else {}
        modes = c.get("modes") or (["both", "audio"] if cfg is None else ["both", "audio", "text"])
        miss = [f"{name}/{m}/fold_{k}" for m in modes[:1] for k in range(5)
                if not (repo / name / m / f"fold_{k}" / "best_model.pth").exists()]
        return f"no best_model.pth in {miss}" if miss else None

    ok = step(ledger, f"{tag}:train", exec_cmd(str(scripts / "train_test.py"), sets=sets, workers=0), repo, log, env,
              force=True, expect=trained)
    if ok:
        # the authors' summary script is optional (for config.yaml it looks in the wrong folder);
        # `python -m bstrep collect` scores every run itself
        if stream(exec_cmd(str(scripts / "summarize_results.py")), repo, env, log, quiet=True) != 0:
            print(f"  (authors' summarize_results.py could not summarise {tag}; not needed, see `bstrep collect`)")
        if cfg:   # train_test.py wrote ./<name>/; ensemble_evaluate.py reads model_outputs/<name>/
            name = model_dir.lstrip("./")
            if not name.startswith("model_outputs/") and (repo / name).is_dir():
                dest = repo / "model_outputs" / name
                dest.parent.mkdir(exist_ok=True)
                if dest.is_symlink() or dest.is_file():
                    dest.unlink()
                elif dest.exists():
                    shutil.rmtree(dest)
                shutil.move(str(repo / name), str(dest))
        ledger.add(tag, "done", 0, log)
    return ok


def set_aside_author_outputs(repo: Path) -> None:
    """The Kucukoglu repo ships the author's model_outputs/ (predictions and metrics, no weights).
    Our runs must not mix with them: ensemble_evaluate.py would find the author's folders, see no
    weights and silently drop that member. Move them to authors_model_outputs/ once."""
    mo, marker = repo / "model_outputs", repo / "model_outputs" / ".bst_fresh"
    if mo.exists() and not marker.exists():
        dest = repo / "authors_model_outputs"
        if not dest.exists():
            mo.rename(dest)
            print(f"  moved the author's shipped results to {dest.name}/ (kept for comparison)")
    mo.mkdir(exist_ok=True)
    marker.touch()


def run_baseline(p: Profile, smoke: bool = False) -> bool:
    ledger = Ledger(p.results / ("smoke" if smoke else "") / "runs.tsv")
    if smoke:
        repo = copy_repo(p.repo("baseline"), p.results / "smoke" / "repos" / "baseline")
        ids = smoke_ids(p)
        link_smoke_data(p, repo, ids, audio_subset=False)
    else:
        repo, ids = p.repo("baseline"), None
        layout.link_all(p)
    return hatr_train(p, ledger, repo, "baseline", None, p.logs if not smoke else p.results / "smoke" / "logs",
                      ids=ids, force=smoke)


def run_kucukoglu(p: Profile, parts=("members", "single", "ensemble"), smoke=False, folds=None,
                  max_hours: float | None = None) -> bool:
    """parts: members (frozen-embedding members), single (task1_3), convnext, finetune (= finetune-folds
    + finetune-logits), ensemble. With two GPUs, run finetune-folds in two processes (different folds),
    then finetune-logits once."""
    base = p.results / "smoke" if smoke else p.results
    ledger = Ledger(base / "runs.tsv")
    logdir = base / "logs" if smoke else p.logs
    if smoke:
        ids = smoke_ids(p)
        repo = copy_repo(p.repo("kucukoglu"), base / "repos" / "kucukoglu")
        link_smoke_data(p, repo, ids, audio_subset=True)
        cnx = p.find_ckpt(pins.CHECKPOINTS["convnext"][1])
        if cnx:
            layout.link(cnx, repo / "convNeXt_model" / cnx.name)
    else:
        ids, repo = None, p.repo("kucukoglu")
        layout.link_all(p)
        set_aside_author_outputs(repo)
    ok = True
    order = ["baseline"]                               # its splits.csv is reused by the fine-tune logits
    if "members" in parts:
        order += ["mixup03", "m02_hl07", "bal_med"]
    if "single" in parts:
        order += ["xswap"]
    for key in order:
        ok &= hatr_train(p, ledger, repo, f"nyu_{key}", pins.NYU_MEMBERS[key][0], logdir, ids=ids, force=smoke)
    if "convnext" in parts:
        def extracted():
            a = repo / "data" / "BSD10k-v1.2" / "audio"
            f = repo / "data" / "BSD10k-v1.2" / "features" / "convnext_audio_embeddings"
            n_a, n_f = sum(1 for _ in a.glob("*.wav")), sum(1 for _ in f.glob("*.npy")) if f.exists() else 0
            return None if n_f >= 0.99 * n_a > 0 else f"{n_f} ConvNeXt embeddings for {n_a} audio files"

        ok &= step(ledger, "nyu_convnext:extract", exec_cmd("scripts/extract_convnext_embeddings.py"), repo,
                   logdir / "nyu_convnext.log", pyenv(), force=smoke, expect=extracted)
        ok &= hatr_train(p, ledger, repo, "nyu_cnx_mix02", pins.NYU_MEMBERS["cnx_mix02"][0], logdir, ids=ids, force=smoke)
    if "finetune" in parts or "finetune-folds" in parts:
        sets = {"NUM_EPOCHS": 1} if smoke else ({"NUM_EPOCHS": os.environ["BST_TEST_FT_EPOCHS"]}
                                                 if os.environ.get("BST_TEST_FT_EPOCHS") else {})
        fold_hours = []
        for k in (folds if folds is not None else ([0] if smoke else range(5))):
            fold_dir = repo / "model_outputs" / "model_output_finetune" / "both" / f"fold_{k}"
            if not smoke and (fold_dir / "test_predictions.npy").exists():
                print(f"[skip] fine-tune fold {k} (outputs present)")
                continue
            if max_hours is not None and fold_hours:
                left = max_hours - (session_hours() or 0)
                if max(fold_hours) * 1.1 > left:
                    print(f"[stop] fine-tune fold {k}: the last fold took {max(fold_hours):.1f} h, "
                          f"{left:.1f} h left in this session. Run it in the next version (finished folds are kept).")
                    ok = False
                    break
            t_fold = time.time()
            cpu_test = os.environ.get("BST_TEST_CPU_FINETUNE") == "1"   # test suite only: small CPU run
            cmd = exec_cmd("scripts/finetune_clap.py", sets={**sets, "FOLD_ONLY": k,
                                                              **({"BATCH_SIZE": 4} if cpu_test else {})},
                           workers=0 if cpu_test else None)
            if cpu_test:
                cmd[3:3] = ["--replace-json", json.dumps([
                    ["    if not torch.cuda.is_available():\n        print(\"ERROR", "    if False:\n        print(\"ERROR"],
                    ['print(f"GPU: {torch.cuda.get_device_name(0)}")', "pass"],
                    ['print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")', "pass"]])]
            ok &= step(ledger, f"nyu_finetune:fold{k}", cmd, repo, logdir / f"nyu_finetune_fold{k}.log", pyenv(),
                       force=True, expect=lambda d=fold_dir: None if (d / "best_model.pth").exists() and
                       (d / "test_predictions.npy").exists() else f"no checkpoint/predictions in {d}")
            fold_hours.append((time.time() - t_fold) / 3600)
    if "finetune" in parts or "finetune-logits" in parts:
        ft = repo / "model_outputs" / "model_output_finetune" / "both"
        ok &= step(ledger, "nyu_finetune:logits", exec_cmd("scripts/extract_finetune_logits.py"), repo,
                   logdir / "nyu_finetune_logits.log", pyenv(), force=True,
                   expect=lambda: None if all((d / "test_logits.npy").exists() for d in ft.glob("fold_*")
                                              if (d / "best_model.pth").exists()) and any(ft.glob("fold_*/test_logits.npy"))
                   else "test_logits.npy missing for a trained fold")
    if "ensemble" in parts:
        ok &= step(ledger, "nyu_ensemble", exec_cmd("scripts/ensemble_evaluate.py"), repo,
                   logdir / "nyu_ensemble.log", pyenv(), force=True)
    return bool(ok)


# ====================================================================== CP-JKU
@dataclass
class CPRun:
    tag: str
    args: list[str]
    exports: str = "BSD10k,BSD2k"
    needs: list[str] = field(default_factory=list)


NO_LLM_ARM_BACKBONES = {"lclap_m1", "lclap_c1a", "lclap_c1b", "lclap_c1c", "lclap_m2", "lclap_c2"}


def cpjku_plan(stages, seeds, backbones, llm, teach_stage2: bool, epochs: dict, head_lr: str | None = None,
               fold: int | None = None, kd: tuple[str, str] | None = None, holdout: int | None = None,
               sample_weight: str | None = None) -> list:
    """fold=None keeps training.py's default (fold 0) and the old tags; a given fold adds _f<fold> to the tag.
    kd=(teacher_dir, weight): stage-1 distillation from a folder holding bsd10k_logits.npz; tag gets _kd<name>w<weight>."""
    plan = []
    for s in seeds:
        if 1 in stages:
            for bb in backbones:
                # Modifications 1/2 and their controls are no-GPT/no-LLM arms by
                # design; never pair them with --use-llm-prior-embedding-fusion,
                # whatever --llm was passed (training.py also guards this, but
                # skipping it here avoids submitting a job that fails instantly).
                bb_llm = (False,) if bb in NO_LLM_ARM_BACKBONES else llm
                for use in bb_llm:
                    hlr = f"_hlr{head_lr}" if head_lr else ""          # seed stays last: collect() groups on it
                    fd = f"_f{fold}" if fold is not None else ""
                    kt = f"_kd{Path(kd[0]).name}w{kd[1]}" if kd else ""
                    ho = f"_ho{holdout}of5" if holdout is not None else ""
                    sw = f"_sw{Path(sample_weight).stem}" if sample_weight else ""
                    tag = f"s1_{bb}_{'llm' if use else 'nollm'}{hlr}{fd}{kt}{ho}{sw}_{s}"
                    a = [f"--embedding-model={bb}", f"--max-epochs={epochs.get(1, 30)}", "--seed", str(s)]
                    if fold is not None:
                        a += ["--fold", str(fold)]
                    if kd:
                        a += ["--pseudo-label-dir", str(kd[0]), f"--pseudo-label-weight={kd[1]}"]
                    if holdout is not None:
                        a += ["--holdout-part", str(holdout), "--holdout-parts", "5"]
                    if sample_weight:
                        a += ["--sample-weight-file", str(sample_weight)]
                    if use:
                        a.append("--use-llm-prior-embedding-fusion")
                    if head_lr:
                        a.append(f"--head-learning-rate={head_lr}")
                    teach = teach_stage2 and use
                    plan.append(CPRun(tag, a, "BSD10k,BSD2k" + (",BSD35k-CS" if teach else "")))
        if 2 in stages:
            plan.append(CPRun(f"s2_lclap_llm_{s}", ["--embedding-model=lclap", "--use-llm-prior-embedding-fusion",
                                                    "--only-bsd35k-cs", "--pseudo-label-weight=1.0",
                                                    f"--max-epochs={epochs.get(2, 30)}", "--early-stopping-patience=30",
                                                    "--seed", str(s)], needs=[f"ens1_{s}"]))
        if 3 in stages:
            plan.append(CPRun(f"s3_lclap_llm_{s}", ["--embedding-model=lclap", "--use-llm-prior-embedding-fusion",
                                                    f"--max-epochs={epochs.get(3, 3)}", "--early-stopping-patience=30",
                                                    "--seed", str(s)], needs=[f"s2_lclap_llm_{s}"]))
    return plan


def _run_dir(p: Profile, tag: str, smoke: bool) -> Path | None:
    f = (p.results / ("smoke" if smoke else "") / "cpjku_capture" / tag / "run_dir.txt")
    return Path(f.read_text().strip()) if f.exists() else None


def cpjku_hw_args(p: Profile, gpus: int, batch: int | None, accumulate: int | None) -> list[str]:
    eff = pins.CPJKU_EFFECTIVE_BATCH
    batch = batch or (int(os.environ["BST_CPJKU_BATCH"]) if os.environ.get("BST_CPJKU_BATCH") else None)
    if batch is None:
        batch = eff if p.on_kaggle is False else 9
    acc = accumulate or max(1, eff // batch)
    if batch * acc != eff:
        print(f"[warn] batch {batch} x accumulate {acc} = {batch * acc}, paper used {eff}")
    import torch
    if torch.cuda.is_available():
        return [f"--batch-size={batch}", f"--accumulate-grad-batches={acc}", "--accelerator=gpu", "--devices=1",
                "--precision=16-mixed"]
    return [f"--batch-size={batch}", f"--accumulate-grad-batches={acc}", "--accelerator=cpu", "--devices=1",
            "--precision=32-true"]


def ensure_ens1(p, ledger, seed, logdir, smoke=False) -> Path | None:
    tag = f"ens1_{seed}"
    root = p.results / ("smoke" if smoke else "") / "cpjku_runs"
    hit = ledger.done(tag)
    if hit and not smoke:
        return Path(json.loads(hit["extra"])["dir"])
    members = [_run_dir(p, f"s1_{bb}_llm_{seed}", smoke) for bb in ("lclap", "m2d")]
    members = [m for m in members if m]
    if not members:
        print(f"[ens1] no stage-1 LLM runs for seed {seed}")
        return None
    ens_root = root / "ensembles"
    ens_root.mkdir(parents=True, exist_ok=True)
    before = set(ens_root.iterdir())
    ok = step(ledger, tag, [PY, "-m", "bstrep.cpjku_ensemble", *map(str, members),
                            "--output-root", str(root), "--ensemble-root", str(ens_root)],
              p.repo("cpjku"), logdir / f"{tag}.log", pyenv(), force=True)
    new = sorted(set(ens_root.iterdir()) - before, key=lambda x: x.stat().st_mtime)
    if ok and new:
        ledger.add(tag, "done", 0, logdir / f"{tag}.log", {"dir": str(new[-1])})
        return new[-1]
    return None


def run_cpjku(p: Profile, stages=(1,), seeds=None, backbones=("lclap",), llm=(False, True), smoke=False,
              batch=None, accumulate=None, epochs=None, teach_stage2=False, max_hours=None,
              estimate_from: Path | None = None, num_workers: int | None = None,
              head_lr: str | None = None, fold: int | None = None, kd: tuple[str, str] | None = None,
              holdout: int | None = None, sample_weight: str | None = None) -> bool:
    seeds = list(seeds or pins.CPJKU_SEEDS)
    if num_workers is None and os.environ.get("BST_CPJKU_WORKERS"):
        num_workers = int(os.environ["BST_CPJKU_WORKERS"])
    base = p.results / ("smoke" if smoke else "")
    ledger = Ledger(base / "runs.tsv")
    logdir = base / "logs" if smoke else p.logs
    runs_root = base / "cpjku_runs"
    cap_root = base / "cpjku_capture"
    runs_root.mkdir(parents=True, exist_ok=True)
    layout.link_all(p)
    hw = cpjku_hw_args(p, 1, batch, accumulate)
    epochs = dict(epochs or {})
    if smoke:
        epochs = {1: 1, 2: 1, 3: 1}
    plan = cpjku_plan(stages, seeds, backbones, llm, teach_stage2, epochs, head_lr, fold, kd, holdout, sample_weight)
    ok = True
    for r in plan:
        if not smoke and ledger.done(r.tag):
            print(f"[skip] {r.tag} (already done)")
            continue
        extra = []
        for need in r.needs:
            if need.startswith("ens1_"):
                ens = ensure_ens1(p, ledger, int(need.split("_")[1]), logdir, smoke)
                if ens is None:
                    print(f"[skip] {r.tag}: needs {need} (stage-1 runs exported with BSD35k-CS)")
                    ok = False
                    break
                extra += ["--pseudo-label-dir", str(ens)]
            else:
                d = _run_dir(p, need, smoke)
                if d is None:
                    print(f"[skip] {r.tag}: needs {need}")
                    ok = False
                    break
                extra += ["--init-checkpoint-path", str(d)]
        else:
            if max_hours is not None and estimate_from is not None:
                est = estimate_cpjku_hours(estimate_from, r, p)
                left = max_hours - (session_hours() or 0)
                if est is not None and est > left:
                    print(f"[stop] {r.tag}: estimated {est:.1f} h > {left:.1f} h left in this session. "
                          f"Continue in a new session (finished runs are kept).")
                    return False
            env = {**pyenv(), "CAPTURE_DIR": cap_root / r.tag, "CAPTURE_EXPORTS": r.exports, "CAPTURE_SLIM": "1"}
            args = [*pins.CPJKU_COMMON, *hw, *r.args, *extra, "--output-root", str(runs_root)]
            if num_workers is not None:
                args.append(f"--num-workers={num_workers}")
            if smoke:
                if not teach_stage2:       # the stage-1 ensemble (stage-2 teacher) needs every clip's logits
                    env["CAPTURE_EXPORT_LIMIT"] = "48"
                env["CAPTURE_LONGEST_FIRST"] = "1"
                args += ["--max-train-items=36", "--max-val-items=18", "--max-test-items=18"]
            ok &= step(ledger, r.tag, [PY, str(ROOT / "interp" / "cpjku_capture.py"), *args], p.repo("cpjku"),
                       logdir / f"{r.tag}.log", env, force=smoke)
    return bool(ok)


def estimate_cpjku_hours(smoke_base: Path, r: CPRun, p: Profile) -> float | None:
    """Upper-bound hours for a full run, from the smoke run's measured seconds per item."""
    key = r.tag.rsplit("_", 1)[0]
    caps = sorted((smoke_base / "cpjku_capture").glob(f"{key}_*/timing.json"))
    if not caps:
        return None
    t = json.loads(caps[-1].read_text())
    s_tr = (t.get("train") or {}).get("sec_per_item")
    s_va = (t.get("val") or {}).get("sec_per_item") or s_tr
    if not s_tr:
        return None
    n = 33829 if "--only-bsd35k-cs" in r.args else 10956 * 0.64
    n_val, n_test = 10956 * 0.16, 10956 * 0.2
    ep = int(next((a.split("=")[1] for a in r.args if a.startswith("--max-epochs=")), 30))
    n_export = 10956 + (33829 if "BSD35k-CS" in r.exports else 0)
    secs = ep * (n * s_tr + n_val * s_va) + (n_test + n_export) * s_va + 600
    return secs / 3600
