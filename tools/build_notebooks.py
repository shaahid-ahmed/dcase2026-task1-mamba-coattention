"""Generate the notebooks in notebooks/ (keeps them in sync with the CLI).

    python tools/build_notebooks.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

HELPER_LOCAL = r'''import os, subprocess, sys
from pathlib import Path

# The code folder is the one that contains bstrep/ (this notebook lives in notebooks/local/).
CODE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "bstrep").is_dir())
os.chdir(CODE)
sys.path.insert(0, str(CODE))

def bst(*args, check=True):
    """Run `python -m bstrep ...` with this kernel's Python and stream its output here."""
    cmd = [sys.executable, "-m", "bstrep", *map(str, args)]
    print("$ python -m bstrep", " ".join(map(str, args)), flush=True)
    p = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"bstrep {' '.join(map(str, args))} failed (exit {rc}); see the output above")
    return rc

print("code folder:", CODE, "| python:", sys.executable)'''

HELPER_KAGGLE = r'''import os, shutil, subprocess, sys
from pathlib import Path

# 1) Find the bst-replication code you uploaded as a Kaggle dataset and copy it to a writable place.
src = next((p.parent.parent for p in Path("/kaggle/input").rglob("bstrep/__main__.py")), None)
assert src is not None, "Attach the 'bst-replication' dataset (Add Input) - see RUN_PLAN.md, step K0"
CODE = Path("/kaggle/working/bst-code")
shutil.rmtree(CODE, ignore_errors=True)        # always take the attached (latest) version of the code
shutil.copytree(src, CODE, ignore=shutil.ignore_patterns("external", "results", "scratch", "data", "checkpoints"))
os.chdir(CODE)
sys.path.insert(0, str(CODE))

def bst(*args, check=True):
    """Run `python -m bstrep ...` and stream its output into this notebook."""
    cmd = [sys.executable, "-m", "bstrep", *map(str, args)]
    print("$ python -m bstrep", " ".join(map(str, args)), flush=True)
    p = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"bstrep {' '.join(map(str, args))} failed (exit {rc}); see the output above")
    return rc

print("code:", CODE)
!nvidia-smi --query-gpu=name,memory.total --format=csv'''

KAGGLE_DEPS = r'''# 2) Dependencies (about 3 minutes). Kaggle's preinstalled PyTorch is kept.
#    Internet must be ON (Settings > Internet) and the accelerator set to GPU T4 x2.
bst("setup", "--repos", "--deps")'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def save(cells, rel, kaggle=False):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    if kaggle:
        nb.metadata["kaggle"] = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}
    out = ROOT / "notebooks" / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    print("wrote", out)


# ------------------------------------------------------------------------------------ local
save([
    md("""
# L0 - Set up this Mac and check everything (about 15 minutes)

Run top to bottom once. Every step can be re-run; finished downloads are kept.

What it does: clones the three repositories at the pinned commits, downloads the **metadata and CLAP features**
of BSD10k and BSD35k-CS (about 200 MB, no audio: the local runs train on precomputed embeddings), runs the
preflight checks, then a **smoke test** that trains every local model for 3 epochs on 276 clips and runs the
interpretability suite on it. If the smoke test passes, notebook L1 runs the same code on the full data.
"""),
    code(HELPER_LOCAL),
    md("## 1. Repositories and Python packages\nRun this notebook in the `bst` environment made by `environment/setup_mac.sh` (it already installed the packages); `--deps` re-installs them if needed."),
    code('bst("setup", "--repos")\n# bst("setup", "--deps")   # only if setup_mac.sh was not run'),
    md("## 2. Data: metadata + CLAP features of both datasets (no audio)"),
    code('bst("setup", "--data", "BSD10k-v1.2:metadata,features", "--data", "BSD35k-CS:metadata,features")'),
    md("## 3. Preflight checks\nAll lines must say `ok` (a `warn` about having no GPU is expected on a Mac)."),
    code('bst("check", "--target", "hatr", "interp")'),
    md("## 4. Smoke test: the full pipeline on 276 clips, 3 epochs\nBaseline, the 5 Kucukoglu frozen-embedding models, the ensemble search and the interpretability suite."),
    code('bst("smoke", "--target", "hatr")'),
    md("If this cell ends with `SMOKE PASSED`, open **L1**."),
], "local/L0_setup_and_checks.ipynb")

save([
    md("""
# L1 - Train the baseline and Kucukoglu's frozen-embedding models (CPU, about 1-3 hours)

Every step is recorded in `results/runs.tsv`. If you stop the notebook, run it again: finished steps are skipped.
The GPU parts of Kucukoglu (ConvNeXt member, fine-tuned CLAP) run on Kaggle in **K1**.
"""),
    code(HELPER_LOCAL),
    code('bst("check", "--target", "hatr")'),
    md("## Official baseline (5 folds, audio+text and audio-only)"),
    code('bst("run", "baseline")'),
    md("## Kucukoglu: baseline reproduction, mixup 0.3, mixup 0.2 + hierarchical loss, balanced BSD35k, cross-modal swap; then the ensemble search over what exists"),
    code('bst("run", "kucukoglu", "--parts", "members,single,ensemble")'),
    md("## Scores next to the papers\n`same_prediction_as_author` compares our predictions clip by clip with the predictions the author shipped in his repository."),
    code('''bst("collect")
import pandas as pd
from bstrep.profile import detect
pd.read_csv(detect().results / "replication_summary.csv")'''),
], "local/L1_baseline_and_kucukoglu.ipynb")

save([
    md("""
# L2 - Interpretability

Runs the suite (modality ablation, activation patching, Integrated Gradients, probes, fusion weights, class
geometry, sparse autoencoder) on trained models. CP-JKU captures come from Kaggle **K2**: download that
notebook's output and put the `bst/results/cpjku_capture` folder into `results/` here.
See `interp/README.md` for how to read each output.
"""),
    code(HELPER_LOCAL),
    code('''from bstrep.profile import detect
P = detect()
B, K = P.repo("baseline"), P.repo("kucukoglu")
META = P.bsd("BSD10k-v1.2") / "metadata" / "BSD10k_metadata.csv"'''),
    md("## Official baseline, fold 0"),
    code('bst("interp", "hatr", "--repo", B, "--run-dir", B / "model_output/both", "--data-dir", B / "data", "--fold", 0, "--metadata-csv", META, "--out", P.results / "interp/baseline_f0")'),
    md("## Kucukoglu: cross-modal swap model vs. his baseline reproduction"),
    code('''for name, d in [("nyu_baseline", "model_outputs/model_output"), ("nyu_xswap", "model_outputs/model_output_xswap_noise")]:
    bst("interp", "hatr", "--repo", K, "--run-dir", K / d / "both", "--data-dir", K / "data", "--fold", 0,
        "--metadata-csv", META, "--out", P.results / f"interp/{name}_f0")'''),
    md("## Why does the ensemble help? (members trained here; add `clapft=logits:...` once K1's outputs are copied in)"),
    code('''members = []
for name, (cfg, d, data) in {"mixup03": (0, "model_outputs/model_output_mixup03", "data"),
                             "m02_hl07": (0, "model_outputs/model_output_mixup02_hloss07", "data"),
                             "bal_med": (0, "model_outputs/model_output_balanced_med", "data_combined")}.items():
    if (K / d / "both" / "fold_0" / "best_model.pth").exists():
        members += ["--member", f"{name}={K}:{K / d / 'both'}:{K / data}"]
bst("interp", "ensemble", "--fold", 0, *members, "--out", P.results / "interp/nyu_ensemble_f0")'''),
    md("## CP-JKU (captures from Kaggle K2)"),
    code('''caps = sorted((P.results / "cpjku_capture").glob("s1_*"))
print([c.name for c in caps])
for c in caps:
    bst("interp", "cpjku", "--capture-dir", c, "--out", P.results / f"interp/cpjku_{c.name}", check=False)'''),
    md("## Look at the results"),
    code('''import json, pandas as pd
from IPython.display import Image, display
for rep in sorted((P.results / "interp").glob("*/report.json")):
    r = json.load(open(rep)); print(rep.parent.name, {k: round(v, 3) for k, v in r.get("scores", {}).items()})
for png in sorted((P.results / "interp").glob("*/class_geometry.png")):
    print(png.parent.name); display(Image(str(png)))'''),
], "local/L2_interpretability.ipynb")

# ------------------------------------------------------------------------------------ kaggle
save([
    md("""
# K0 - Build the data input for the other Kaggle notebooks (run once, about 40 minutes)

Settings: **Internet ON**, accelerator **None** (no GPU needed). Attach the `bst-replication` code dataset.
Then **Save Version > Save & Run All**. When it finishes, the version's output (`/kaggle/working/bst-data`,
about 15 GB) is what K1 and K2 attach as input ("Add Input > Your Work > Notebooks > K0").

It downloads BSD10k-v1.2 (audio, features, metadata) and BSD35k-CS (features and metadata only, for Kucukoglu's
balanced member) from Zenodo, CP-JKU's cached LLM outputs, and the backbone checkpoints, and checks every MD5 checksum.
"""),
    code(HELPER_KAGGLE),
    code('''os.environ["BST_DATA"] = "/kaggle/working/bst-data"        # this notebook's output
os.environ["BST_CKPT"] = "/kaggle/working/bst-data/checkpoints"
bst("info")'''),
    code('''bst("setup", "--data", "BSD10k-v1.2:metadata,features,audio", "--data", "BSD35k-CS:metadata,features", "--llm-cache",
    "--checkpoints", "lclap,convnext,m2d")'''),
    code('''import shutil
shutil.rmtree("/kaggle/working/bst", ignore_errors=True)   # keep only bst-data in the output
!du -sh /kaggle/working/bst-data/*'''),
], "kaggle/K0_prepare_data.ipynb", kaggle=True)

KAGGLE_RESTORE = '''# 3) Continue from an earlier version of this notebook, if you attached its output as an input.
bst("restore")'''

save([
    md("""
# K1 - Kucukoglu GPU parts: ConvNeXt member and fine-tuned CLAP (T4 x2)

Settings: **GPU T4 x2**, **Internet ON**. Inputs: `bst-replication` (code) and the data: the **bst-data** dataset (`tools/upload_data_to_kaggle.sh`) or **K0's output**.

The fine-tune trains 5 folds x 30 epochs. Both T4s are used: the folds are split between two processes,
one per GPU (folds 0, 2, 4 on GPU 0 and 1, 3 on GPU 1), so all five usually fit in one session.
Before each fold, a guard checks that the time left in the session covers the slowest fold so far; a fold
that would not fit is left for a second version (attach this version's output as an input, Save & Run All
again: finished folds are restored and skipped). The ensemble search runs at the end over whatever exists.

Run cells 1-4 interactively first (about 20 minutes). If the smoke test passes, use **Save Version > Save & Run All**.
"""),
    code('''FOLDS = "0,1,2,3,4"       # split across the two GPUs; already finished folds are skipped
MAX_HOURS = 11.3'''),
    code(HELPER_KAGGLE),
    code(KAGGLE_DEPS),
    code(KAGGLE_RESTORE),
    md("## 4. Preflight + smoke test (stops the notebook here if anything is wrong)"),
    code('''bst("setup", "--checkpoints", "lclap_fusion")       # into the Hugging Face cache
bst("check", "--target", "hatr", "nyu-gpu")
bst("smoke", "--target", "hatr", "nyu-gpu")'''),
    md("## 5. Full runs"),
    code('''bst("run", "kucukoglu", "--parts", "members,single,convnext")'''),
    code('''import threading, torch

def bst_on_gpu(gpu, *args):
    """One bstrep process pinned to one GPU; its lines are prefixed with [gpuN]."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    p = subprocess.Popen([sys.executable, "-m", "bstrep", *map(str, args)], cwd=CODE, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(f"[gpu{gpu}] {line}", end="", flush=True)
    return p.wait()

folds = [f.strip() for f in FOLDS.split(",") if f.strip()]
n_gpu = max(1, torch.cuda.device_count())
groups = [",".join(folds[g::n_gpu]) for g in range(n_gpu)]
jobs = [threading.Thread(target=bst_on_gpu, args=(g, "run", "kucukoglu", "--parts", "finetune-folds",
                                                    "--folds", grp, "--max-hours", MAX_HOURS))
        for g, grp in enumerate(groups) if grp]
[j.start() for j in jobs]; [j.join() for j in jobs]
bst("run", "kucukoglu", "--parts", "finetune-logits", check=False)   # once, after both GPUs finish'''),
    code('''# Ensemble search over everything trained so far (all 6 members once all 5 fine-tune folds exist)
bst("run", "kucukoglu", "--parts", "ensemble", check=False)
bst("collect")
# Plain csv module on purpose: setup changed numpy under this running kernel, so importing pandas
# here would fail ("numpy.dtype size changed"). The bstrep subprocesses are unaffected.
import csv
for row in csv.DictReader(open("/kaggle/working/bst/results/replication_summary.csv")):
    print({k: v for k, v in row.items() if v})'''),
    md("## 6. Keep the output small (removes links into the dataset), then download `bst/` from the Output tab"),
    code('bst("finalize")'),
], "kaggle/K1_kucukoglu_gpu.ipynb", kaggle=True)

save([
    md("""
# K2 - CP-JKU stage 1 (T4 x2)

Settings: **GPU T4 x2**, **Internet ON**. Inputs: `bst-replication` (code) and the data: the **bst-data** dataset (`tools/upload_data_to_kaggle.sh`) or **K0's output**.

Default plan: seed 865021, LAION-CLAP backbone, **with and without** the LLM prior: the workshop paper's
78.65 -> 80.96 comparison, and the models the interpretability notebook opens up.

How the 12-hour limit is handled:
1. The smoke test trains each configuration for 1 epoch on the longest clips (peak GPU memory) and measures
   seconds per clip, then prints an upper-bound time for each full run.
2. `--max-hours 11.3` refuses to start a run that would not finish before the session ends. CP-JKU cannot resume
   a half-finished run, so this is what protects hours of GPU time.
3. The two runs use one GPU each, in two separate versions or one after the other, so the learning-rate
   schedule matches the paper (CP-JKU's schedule is computed for one device).

Run cells 1-4 interactively first. Then **Save Version > Save & Run All**. For the next configuration, attach this
notebook's previous output as an input: finished runs are restored and skipped.
"""),
    code('''SEEDS = "865021"
BACKBONES = "lclap"        # add ",m2d" for the M2D rows (needs the m2d checkpoint from K0)
LLM = "both"               # both | on | off
EPOCHS = 30                # paper: 30 (early stopping, patience 10)
MAX_HOURS = 11.3'''),
    code(HELPER_KAGGLE),
    code(KAGGLE_DEPS),
    code(KAGGLE_RESTORE),
    md("## 4. Preflight + smoke test + time estimate"),
    code('''bst("check", "--target", "cpjku", "interp", *(["m2d"] if "m2d" in BACKBONES else []))
bst("smoke", "--target", "cpjku", "--backbones", BACKBONES, "--seeds", SEEDS, "--epochs", EPOCHS)'''),
    md("## 5. Full runs (each one starts only if its estimate fits in the time left)"),
    code('''import threading, torch

def bst_on_gpu(gpu, *args):
    """One bstrep process pinned to one GPU; its lines are prefixed with [gpuN]."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    p = subprocess.Popen([sys.executable, "-m", "bstrep", *map(str, args)], cwd=CODE, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(f"[gpu{gpu}] {line}", end="", flush=True)
    return p.wait()

common = ["run", "cpjku", "--stages", "1", "--seeds", SEEDS, "--backbones", BACKBONES,
          "--epochs", EPOCHS, "--max-hours", MAX_HOURS, "--num-workers", 2]
if torch.cuda.device_count() >= 2 and LLM == "both":
    # without and with the LLM prior side by side, one GPU each (same schedule as the paper's single GPU)
    jobs = [threading.Thread(target=bst_on_gpu, args=(g, *common, "--llm", m)) for g, m in ((0, "off"), (1, "on"))]
    [j.start() for j in jobs]; [j.join() for j in jobs]
else:
    bst_on_gpu(0, *common[:-2], "--llm", LLM)'''),
    code('''bst("collect")
# Plain csv module on purpose: setup changed numpy under this running kernel, so importing pandas
# here would fail ("numpy.dtype size changed"). The bstrep subprocesses are unaffected.
import csv
for row in csv.DictReader(open("/kaggle/working/bst/results/replication_summary.csv")):
    print({k: v for k, v in row.items() if v})'''),
    md("## 6. Interpretability on the captures (CPU-light; also runs locally in L2)"),
    code('''from pathlib import Path
for cap in sorted(Path("/kaggle/working/bst/results/cpjku_capture").glob("s1_*")):
    if (cap / "features_bsd10k_logits.npz").exists():
        bst("interp", "cpjku", "--capture-dir", cap, "--out", f"/kaggle/working/bst/results/interp/cpjku_{cap.name}", check=False)'''),
    md("## 7. Keep the output small (removes links into the dataset), then download `bst/` from the Output tab"),
    code('bst("finalize")'),
], "kaggle/K2_cpjku_stage1.ipynb", kaggle=True)

save([
    md("""
# K3 - Modifications 1 & 2 and controls, overnight (T4 x2)

Settings: **GPU T4 x2**, **Internet ON**. Inputs: `bst-replication` (code, with
`external/cpjku/src/dcase2026_task1/models/modifications/` committed) and the data: the **bst-data**
dataset (`tools/upload_data_to_kaggle.sh`) or **K0's output**.

Trains the six new `--embedding-model` arms from `models/modifications/`: Modification 1 (bidirectional
Mamba encoder, `lclap_m1`), its controls C1a/C1b/C1c (attention-pool-only, plain transformer, within-window
Mamba), Modification 2 (audio<->metadata-text co-attention, `lclap_m2`, no GPT/LLM anywhere), and its
control C2 (parameter-matched deep MLP, no cross-attention). None of these six support
`--use-llm-prior-embedding-fusion` (the GPT-5.4-mini class-probability prior) -- that is a different
no-GPT/no-LLM boundary than this proposal draws, so LLM is forced off below rather than exposed as a knob.

How the 12-hour-overnight limit is handled, same mechanism as K2:
1. The pure-PyTorch unit tests (no checkpoint, no GPU, seconds) run first -- catch a broken edit before
   spending any GPU time on it.
2. The smoke test trains each arm for 1 epoch on the longest clips and measures seconds/clip, then prints
   an upper-bound time for each full run.
3. `--max-hours 11.3` refuses to start a run that would not finish before the session ends.
4. The six backbones are split 3-and-3 across the two T4s (interleaved, so each GPU gets a mix of the
   cheaper audio-only arms and the heavier co-attention ones), each GPU running its three sequentially.

Run cells 1-5 interactively first. Then **Save Version > Save & Run All** and let it run overnight. For a
second pass (e.g. the 3 that did not fit), attach this version's output as an input: finished runs are
restored and skipped.
"""),
    code('''SEEDS = "865021"
BACKBONES = "lclap_m1,lclap_c1a,lclap_c1b,lclap_c1c,lclap_m2,lclap_c2"
EPOCHS = 30        # paper: 30 (early stopping, patience 10)
MAX_HOURS = 11.3'''),
    code(HELPER_KAGGLE),
    code(KAGGLE_DEPS),
    code(KAGGLE_RESTORE),
    md("## 4. Unit tests for the new modules (no checkpoint, no GPU, seconds) + preflight + smoke test"),
    code('''from bstrep.profile import detect
P = detect()
MODS = P.repo("cpjku") / "src/dcase2026_task1/models/modifications"   # NOT under CODE: cpjku is cloned into the Profile's own external/ dir, a separate path from the copied source on Kaggle
assert MODS.exists(), f"modifications/ missing at {MODS} -- check the cpjku_patch log lines printed by setup --repos above"
subprocess.run([sys.executable, "tests/test_modifications.py"], cwd=MODS, check=True)
subprocess.run([sys.executable, "tests/test_audio_tokens.py"], cwd=MODS, check=True)'''),
    code('''bst("check", "--target", "cpjku", "interp")
bst("smoke", "--target", "cpjku", "--backbones", BACKBONES, "--seeds", SEEDS, "--epochs", EPOCHS)'''),
    md("## 5. Full runs: arms bin-packed onto both T4s by the smoke test's own measured time"),
    code('''import json, threading, torch

def bst_on_gpu(gpu, *args):
    """One bstrep process pinned to one GPU; its lines are prefixed with [gpuN]."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    p = subprocess.Popen([sys.executable, "-m", "bstrep", *map(str, args)], cwd=CODE, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(f"[gpu{gpu}] {line}", end="", flush=True)
    return p.wait()

# Bin-pack by the smoke test's own measured per-arm estimate (results/smoke/estimates.json) instead of a
# fixed interleave: `run cpjku --max-hours` refuses to START an arm that would not finish, and CP-JKU
# cannot resume a half-finished run -- so an arm whose own estimate already exceeds MAX_HOURS can never
# complete in this session no matter where it sits, and putting it FIRST on a GPU (as a plain interleave
# can) wastes that whole GPU's night, since the run stops right there instead of moving on to a smaller
# arm later in the list. Sort ascending, greedily fill each GPU up to MAX_HOURS, and defer the rest
# (run them on NYU HPC, which has no 12h wall limit, or in a later Kaggle pass with fewer epochs).
arms = [a.strip() for a in BACKBONES.split(",") if a.strip()]
est_path = Path("/kaggle/working/bst/results/smoke/estimates.json")
estimates = json.loads(est_path.read_text()) if est_path.exists() else {}
cost = {a: estimates.get(f"s1_{a}_nollm_{SEEDS}") for a in arms}
n_gpu = max(1, torch.cuda.device_count())
groups, loads, deferred = [[] for _ in range(n_gpu)], [0.0] * n_gpu, []
for a in sorted(arms, key=lambda a: cost[a] if cost[a] is not None else 1e9, reverse=True):
    h = cost[a]
    g = next((i for i in range(n_gpu) if h is not None and loads[i] + h <= MAX_HOURS), None)
    if g is None:
        deferred.append(a)
    else:
        groups[g].append(a); loads[g] += h
print("GPU groups:", [(groups[i], f"{loads[i]:.1f}h") for i in range(n_gpu)])
if deferred:
    print(f"deferred -- will not fit a single {MAX_HOURS}h session even alone; run on HPC or with "
          f"fewer epochs: {deferred}")
jobs = [threading.Thread(target=bst_on_gpu, args=(g, "run", "cpjku", "--stages", "1", "--seeds", SEEDS,
                                                    "--backbones", ",".join(grp), "--llm", "off",
                                                    "--epochs", EPOCHS, "--max-hours", MAX_HOURS,
                                                    "--num-workers", 2))
        for g, grp in enumerate(groups) if grp]
[j.start() for j in jobs]; [j.join() for j in jobs]'''),
    code('''bst("collect")
# Plain csv module on purpose: setup changed numpy under this running kernel, so importing pandas
# here would fail ("numpy.dtype size changed"). The bstrep subprocesses are unaffected.
import csv
for row in csv.DictReader(open("/kaggle/working/bst/results/replication_summary.csv")):
    print({k: v for k, v in row.items() if v})'''),
    md("## 6. Interpretability on the captures (CPU-light; also runs locally in L2)"),
    code('''from pathlib import Path
for cap in sorted(Path("/kaggle/working/bst/results/cpjku_capture").glob("s1_*")):
    if (cap / "features_bsd10k_logits.npz").exists():
        bst("interp", "cpjku", "--capture-dir", cap, "--out", f"/kaggle/working/bst/results/interp/cpjku_{cap.name}", check=False)'''),
    md("## 7. Keep the output small (removes links into the dataset), then download `bst/` from the Output tab"),
    code('bst("finalize")'),
], "kaggle/K3_modifications_overnight.ipynb", kaggle=True)
