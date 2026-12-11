"""Preflight checks: catch in seconds what would otherwise fail hours into a run.

    python -m bstrep check --target hatr        # baseline + Kucukoglu frozen-embedding members
    python -m bstrep check --target nyu-gpu     # + ConvNeXt features and fine-tuned CLAP (audio, GPU)
    python -m bstrep check --target cpjku       # CP-JKU (audio, LLM cache, checkpoints, GPU)
    python -m bstrep check --target all

Every check prints PASS / WARN / FAIL with the fix. Exit code 1 if anything FAILs.
"""
from __future__ import annotations

import csv
import importlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from . import pins
from .profile import Profile, free_gb, hardware

META_COLS = {"sound_id", "class", "class_idx", "class_top", "confidence", "uploader", "license",
             "title", "tags", "description"}
DESC_COLS = {"class_key", "class_idx", "class_key_long", "top_level", "second_level", "description", "examples"}
EXPECTED_ROWS = {"BSD10k-v1.2": 10956, "BSD35k-CS": 33829}

TARGETS = {
    "hatr": {"pkgs": ["numpy", "pandas", "sklearn", "yaml", "torch"], "repos": ["baseline", "kucukoglu"],
             "data": {"BSD10k-v1.2": ["metadata", "features"], "BSD35k-CS": ["metadata", "features"]},
             "ckpts": [], "llm": False, "gpu": False},
    "nyu-gpu": {"pkgs": ["numpy", "pandas", "sklearn", "yaml", "torch", "torchaudio", "soundfile", "librosa",
                         "laion_clap", "audioset_convnext_inf"], "repos": ["kucukoglu"],
                "data": {"BSD10k-v1.2": ["metadata", "features", "audio"]},
                "ckpts": ["lclap_fusion", "convnext"], "llm": False, "gpu": True},
    "cpjku": {"pkgs": ["numpy", "torch", "torchaudio", "soundfile", "librosa", "lightning", "transformers",
                       "laion_clap", "dcase2026_task1"], "repos": ["cpjku"],
              "data": {"BSD10k-v1.2": ["metadata", "audio"]}, "ckpts": ["lclap"], "llm": True, "gpu": True},
    "cpjku-stage2": {"pkgs": [], "repos": [], "data": {"BSD35k-CS": ["metadata", "audio"]},
                     "ckpts": [], "llm": True, "gpu": True},
    "m2d": {"pkgs": [], "repos": [], "data": {}, "ckpts": ["m2d"], "llm": False, "gpu": True},
    "interp": {"pkgs": ["nnsight", "captum", "sklearn", "scipy", "matplotlib"], "repos": [], "data": {},
               "ckpts": [], "llm": False, "gpu": False},
}


class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, str]] = []

    def add(self, status: str, what: str, detail: str = "") -> None:
        self.rows.append((status, what, detail))
        mark = {"PASS": "  ok ", "WARN": " warn", "FAIL": " FAIL", "INFO": "     "}[status]
        print(f"[{mark}] {what}" + (f"  -  {detail}" if detail else ""), flush=True)

    @property
    def failed(self) -> bool:
        return any(s == "FAIL" for s, _, _ in self.rows)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([{"status": s, "check": w, "detail": d} for s, w, d in self.rows], indent=2))


# ---------------------------------------------------------------- individual checks
def check_env(r: Report, p: Profile, need_gpu: bool) -> None:
    hw = hardware()
    r.add("INFO", f"profile={p.name} python={hw['python']} torch={hw.get('torch')} cpus={hw['cpus']}")
    if sys.version_info < (3, 10):
        r.add("FAIL", "Python >= 3.10", "CP-JKU requires 3.10+; use 3.11")
    if need_gpu:
        if hw.get("cuda"):
            g = hw["gpus"]
            names = ", ".join("%s (%s GB)" % (x["name"], x["mem_gb"]) for x in g)
            r.add("PASS", f"CUDA GPUs: {names}")
            if min(x["mem_gb"] for x in g) < 15:
                r.add("WARN", "GPU memory < 15 GB", "use a smaller --batch-size with --accumulate")
        else:
            r.add("FAIL" if p.on_kaggle and not os.environ.get("BST_ALLOW_CPU") else "WARN", "No CUDA GPU",
                  "Kaggle: Settings > Accelerator > GPU T4 x2" if p.on_kaggle else
                  "this target is meant for Kaggle/a GPU machine; it will be very slow on CPU")
    for where, need in ((p.work, 5), (p.scratch, 5)):
        gb = free_gb(where)
        r.add("PASS" if gb >= need else "WARN", f"free disk at {where}: {gb:.0f} GB")


def check_pkgs(r: Report, pkgs: list[str]) -> None:
    for m in pkgs:
        try:
            mod = importlib.import_module(m)
            r.add("PASS", f"import {m}", getattr(mod, "__version__", ""))
        except Exception as e:  # noqa: BLE001
            hint = {"audioset_convnext_inf": f"pip install {pins.CONVNEXT_PIP}",
                    "dcase2026_task1": "python -m bstrep setup --deps (pip install -e external/cpjku)"}.get(m, "python -m bstrep setup --deps")
            msg = str(e).splitlines()[0][:160]
            if "huggingface" in msg.lower() or "connect" in msg.lower():
                hint = "laion_clap downloads tokenizers on import: turn on Internet (Kaggle settings) once"
            r.add("FAIL", f"import {m}", f"{type(e).__name__}: {msg}  ->  {hint}")
    if "laion_clap" in pkgs:
        try:
            import numpy as np
            if int(np.__version__.split(".")[0]) >= 2:
                r.add("WARN", f"numpy {np.__version__}", "laion-clap declares numpy<2")
        except ImportError:
            pass


def check_repos(r: Report, p: Profile, names: list[str]) -> None:
    for n in names:
        d = p.repo(n)
        if not (d / ".git").exists():
            r.add("FAIL", f"repo {n}", f"missing at {d} -> python -m bstrep setup --repos")
            continue
        head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        ok = head == pins.REPOS[n][1]
        r.add("PASS" if ok else "WARN", f"repo {n} @ {head[:7]}", "" if ok else f"expected {pins.REPOS[n][1][:7]}")


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_dataset(r: Report, p: Profile, ds: str, parts: list[str], sample: int = 25) -> list[dict]:
    root = p.bsd(ds)
    meta = root / "metadata" / f"{ds.split('-v')[0]}_metadata.csv"
    if not meta.exists():
        r.add("FAIL", f"{ds} metadata", f"{meta} not found -> python -m bstrep setup --data {ds}:metadata")
        return []
    rows = _read_csv(meta)
    cols = set(rows[0]) if rows else set()
    missing = META_COLS - cols
    r.add("FAIL" if missing else "PASS", f"{ds} metadata: {len(rows)} rows",
          f"missing columns {sorted(missing)}" if missing else "")
    if len(rows) != EXPECTED_ROWS[ds]:
        r.add("WARN", f"{ds} row count", f"{len(rows)} (published: {EXPECTED_ROWS[ds]})")
    toplevel = sum(1 for x in rows if "-" not in str(x["class"]))
    if toplevel:
        r.add("WARN" if ds == "BSD10k-v1.2" else "FAIL", f"{ds}: {toplevel} rows with a top-level-only label",
              "CP-JKU does not filter these (it filters '-other' only): its label set would not be the 23 classes")
    second = {x["class"] for x in rows if len(str(x["class_idx"])) == 3
              and not str(x["class_idx"]).endswith(("00", "99"))}
    unknown = second - set(pins.CLASSES)
    r.add("PASS" if len(second) == 23 and not unknown else "FAIL", f"{ds} second-level classes: {len(second)}",
          f"unexpected {sorted(unknown)}" if unknown else "")
    desc = root / "metadata" / "BST_description.csv"
    if desc.exists():
        dcols = set(_read_csv(desc)[0])
        r.add("PASS" if DESC_COLS <= dcols else "FAIL", f"{ds} BST_description.csv",
              "" if DESC_COLS <= dcols else f"missing {sorted(DESC_COLS - dcols)} (CP-JKU reads these)")
    else:
        r.add("FAIL", f"{ds} BST_description.csv", "not found")
    ids = [x["sound_id"] for x in rows]
    rng = random.Random(0)
    pick = rng.sample(ids, min(sample, len(ids)))
    if "features" in parts:
        import numpy as np
        for kind in ("clap_audio_embeddings", "clap_text_embeddings"):
            d = root / "features" / kind
            if not d.exists():
                r.add("FAIL", f"{ds} features/{kind}", "missing -> python -m bstrep setup --data ...:features")
                continue
            n = sum(1 for _ in d.glob("*.npy"))
            shapes = {np.load(d / f"{i}.npy").shape for i in pick if (d / f"{i}.npy").exists()}
            miss = sum(1 for i in pick if not (d / f"{i}.npy").exists())
            ok = n >= 0.99 * len(rows) and shapes == {(512,)} and miss == 0
            r.add("PASS" if ok else "FAIL", f"{ds} {kind}: {n} files", f"sample shapes {shapes}, {miss} sampled ids missing")
    if "audio" in parts:
        d = root / "audio"
        if not d.exists():
            r.add("FAIL", f"{ds} audio", "missing -> python -m bstrep setup --data ...:audio")
        else:
            n = sum(1 for _ in d.glob("*.wav"))
            r.add("PASS" if n >= 0.99 * len(rows) else "FAIL", f"{ds} audio: {n} wav files")
            try:
                import soundfile as sf
                infos = [sf.info(str(d / f"{i}.wav")) for i in pick if (d / f"{i}.wav").exists()]
                srs = {i.samplerate for i in infos}
                longest = max((i.duration for i in infos), default=0)
                r.add("PASS" if infos else "FAIL", f"{ds} audio readable ({len(infos)} sampled)",
                      f"sample rates {srs}, longest {longest:.1f} s")
            except Exception as e:  # noqa: BLE001
                r.add("FAIL", f"{ds} audio readable", f"{type(e).__name__}: {e}")
    return rows


def check_llm_cache(r: Report, p: Profile, datasets=("BSD10k",)) -> None:
    root = p.data / "processed_metadata"
    for (ds, kind), rel in pins.LLM_CACHE_FILES.items():
        if ds not in datasets:
            continue
        f = root / rel
        if not f.exists():
            r.add("FAIL", f"LLM cache {ds} {kind}",
                  f"{f} missing -> python -m bstrep setup --llm-cache. CP-JKU would silently use all-zero priors")
            continue
        lines = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        idx = {x.get("dataset_index") for x in lines}
        detail = f"{len(lines)} rows"
        status = "PASS"
        if kind == "class_probabilities":
            bad = 0
            for x in lines[:200]:
                try:
                    v = json.loads(x.get("raw_response") or "")
                    labels = {e["label"] for e in v if isinstance(e, dict)}
                    if not labels or not labels <= set(pins.CLASSES) | {"other"}:
                        bad += 1
                except Exception:  # noqa: BLE001
                    bad += 1
            detail += f", {bad}/200 sampled responses unparsable"
            if bad > 20:
                status = "FAIL"
        dsname = {"BSD10k": "BSD10k-v1.2"}.get(ds, ds)
        meta = p.bsd(dsname) / "metadata" / f"{ds}_metadata.csv"
        exp = len(_read_csv(meta)) if meta.exists() else EXPECTED_ROWS.get(dsname)
        if exp and len(idx) < 0.98 * exp:
            status, detail = "FAIL", detail + f"; covers {len(idx)} of {exp} clips"
        r.add(status, f"LLM cache {ds} {kind}", detail)


def check_ckpts(r: Report, p: Profile, keys: list[str]) -> None:
    for k in keys:
        url, fname, use = pins.CHECKPOINTS[k]
        if k == "lclap_fusion":   # read through the Hugging Face cache by Kucukoglu's scripts
            try:
                from huggingface_hub import hf_hub_download
                f = Path(hf_hub_download("lukewys/laion_clap", fname, local_files_only=True))
                r.add("PASS", f"checkpoint {fname} (Hugging Face cache)", f"{f.stat().st_size / 1e6:.0f} MB")
            except Exception:  # noqa: BLE001
                r.add("WARN" if not p.on_kaggle else "FAIL", f"checkpoint {fname}",
                      f"not cached yet; downloads on first use (needs internet) -> python -m bstrep setup --checkpoints lclap_fusion")
            continue
        f = p.find_ckpt(fname)
        if f is None:
            r.add("FAIL", f"checkpoint {fname}", f"for {use} -> python -m bstrep setup --checkpoints {k}")
        else:
            mb = f.stat().st_size / 1e6
            r.add("PASS" if mb > 10 else "FAIL", f"checkpoint {fname}", f"{mb:.0f} MB at {f.parent}")


def check_cpjku_loader(r: Report, p: Profile) -> None:
    """Load BSD10k through CP-JKU's own dataset class and count usable LLM priors/captions."""
    code = (
        "import json,sys\n"
        "from pathlib import Path\n"
        "from dcase2026_task1.data.datasets import BSDDataset\n"
        "from dcase2026_task1.experiments.training import extract_llm_label_prior, build_label_specs\n"
        "d=BSDDataset(Path('data/BSD10k'),'BSD10k',load_audio=False); recs=d.records\n"
        "specs=build_label_specs(recs); l2i={s.class_name:s.label_id for s in specs}\n"
        "prior=sum(1 for x in recs if extract_llm_label_prior(x.get('metadata',x),l2i)[1] is not None)\n"
        "prior_rec=sum(1 for x in recs if extract_llm_label_prior(x,l2i)[1] is not None)\n"
        "summ=sum(1 for x in recs if isinstance(x.get('metadata_summary'),str) and x['metadata_summary'].strip())\n"
        "audio=sum(1 for x in recs[:200] if Path(x['audio_path']).exists())\n"
        "import dcase2026_task1\n"
        "print(json.dumps(dict(n=len(recs),classes=len(specs),prior=max(prior,prior_rec),summary=summ,audio200=audio,"
        "src=dcase2026_task1.__file__)))\n"
    )
    c = p.repo("cpjku")
    if not c.exists():
        return
    from .runs import pyenv
    res = subprocess.run([sys.executable, "-c", code], cwd=c, capture_output=True, text=True,
                         env={**os.environ, **pyenv()})
    if res.returncode != 0:
        r.add("FAIL", "CP-JKU loads BSD10k", res.stderr.strip().splitlines()[-1][:200] if res.stderr else "")
        return
    s = json.loads(res.stdout.strip().splitlines()[-1])
    inside = str(Path(s["src"]).resolve()).startswith(str(c.resolve()))
    r.add("PASS" if inside else "FAIL", "CP-JKU code imported from this workspace's clone",
          "" if inside else f"imported from {s['src']} -> pip install -e {c}")
    r.add("PASS" if s["classes"] == 23 else "FAIL", f"CP-JKU loads BSD10k: {s['n']} records, {s['classes']} classes")
    r.add("PASS" if s["prior"] >= 0.98 * s["n"] else "FAIL", f"CP-JKU LLM prior present for {s['prior']}/{s['n']}",
          "" if s["prior"] >= 0.98 * s["n"] else "processed_metadata not found where CP-JKU looks (data/processed_metadata)")
    r.add("PASS" if s["summary"] >= 0.98 * s["n"] else "FAIL", f"CP-JKU LLM caption present for {s['summary']}/{s['n']}")
    r.add("PASS" if s["audio200"] == min(200, s["n"]) else "FAIL", f"CP-JKU finds audio files ({s['audio200']}/200 checked)")


def check_hf(r: Report) -> None:
    code = "from transformers import RobertaTokenizer; RobertaTokenizer.from_pretrained('roberta-base'); print('ok')"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    r.add("PASS" if res.returncode == 0 else "FAIL", "Hugging Face tokenizer roberta-base (needed by laion_clap)",
          "" if res.returncode == 0 else "no internet and not cached: enable Internet once")


def run(p: Profile, targets: list[str]) -> Report:
    r = Report()
    want = {k: [] for k in ("pkgs", "repos", "ckpts")}
    data: dict[str, set] = {}
    llm = gpu = False
    for t in targets:
        spec = TARGETS[t]
        for k in want:
            want[k] += [x for x in spec[k] if x not in want[k]]
        for ds, parts in spec["data"].items():
            data.setdefault(ds, set()).update(parts)
        llm |= spec["llm"]
        gpu |= spec["gpu"]
    print(f"== preflight: {', '.join(targets)}")
    sys.path.insert(0, str(p.repo("cpjku") / "src"))      # the runs import CP-JKU from this clone too
    check_env(r, p, gpu)
    check_pkgs(r, want["pkgs"])
    if "laion_clap" in want["pkgs"]:
        check_hf(r)
    check_repos(r, p, want["repos"])
    for ds, parts in data.items():
        check_dataset(r, p, ds, sorted(parts))
    if llm:
        check_llm_cache(r, p, ("BSD10k", "BSD35k-CS") if "cpjku-stage2" in targets else ("BSD10k",))
        check_cpjku_loader(r, p)
    check_ckpts(r, p, want["ckpts"])
    r.save(p.results / "preflight" / f"{'+'.join(targets)}.json")
    print("== preflight " + ("FAILED: fix the FAIL lines above before any long run" if r.failed else "passed"))
    return r
