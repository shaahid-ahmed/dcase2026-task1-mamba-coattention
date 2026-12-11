# DCASE 2026 Task 1: two architecture modifications to the CP-JKU baseline, plus a study of editing and distilling the trained classifier

CS-GY 6933 Machine Listening, final project.

**Team members:** Fnu Karuna Venkatesh, Yunhao Dong and Shaahid Ahmed Nadeem.

This repository holds the code, run logs and result tables. It is not the report; the report and slides are separate Brightspace submissions.

## What the project does

**Task.** DCASE 2026 Task 1 on BSD10k: classify 10,956 Freesound clips into 23 classes of the Broad Sound Taxonomy (5 top-level groups). The metric is hierarchical F1 (hF1): per-class hierarchical precision and recall, where a wrong class inside the right top-level group earns 0.375 credit, then the mean per-class F1 (`compute_hierarchical_metrics` in CP-JKU's `training.py`).

**Baseline.** CP-JKU's stage 1 with the LAION-CLAP backbone (`lclap`): HTS-AT audio encoder on 10 s windows, mean over windows, concatenated with a CLAP embedding of the clip's metadata text, then an MLP head (1,024-d input). Run without the GPT-5.4-mini prior. Pinned upstream commit: see `bstrep/pins.py`.

**Two modifications** (rationale: `docs/MODIFICATION_RATIONALE.md`, wiring: `modifications/INTEGRATION.md`):

| | Change | Code |
|---|---|---|
| M1 (encoder) | Tap HTS-AT tokens before pooling, run 4 bidirectional Mamba blocks across windows, attention-pool, add to the CLAP embedding through a zero-initialised residual. | `modifications/mamba_block.py`, `audio_tokens.py`, `arm.py` |
| M2 (fusion) | Replace concatenation with two co-attention layers between audio tokens and metadata-text tokens, attention-pool each stream, modality dropout 0.1, no GPT prior. M2 also contains M1's Mamba encoder and uses templated metadata text, so it is not an isolated fusion change. | `modifications/coattention.py`, `metadata_text.py` |
| Controls | c1a attention pooling only; c1b transformer instead of Mamba; c1c Mamba within each window only; c2 deep MLP of matched size (control for M2). | `modifications/controls.py` |

Arm names in runs: `lclap` (baseline), `lclap_m1`, `lclap_m2`, `lclap_c1a`, `lclap_c1b`, `lclap_c1c`, `lclap_c2`.

## Results in short

All numbers are test hF1 x 100. Recipe: pretrained CLAP at 4e-6, new layers at 1e-4 (`--head-lr 1e-4`), 30 epochs, no GPT prior, seeds 865021/22/23. Comparisons are paired by fold and seed. Full tables and caveats are in `experiments/`.

**Modifications (fold 0, 3 seeds)**: `experiments/01_modification_runs/`, `experiments/02_seeds_and_5fold/`

| Arm | Mean | Change vs baseline |
|---|---|---|
| baseline | 79.92 | n/a |
| c1a attention pooling | 80.28 | +0.37 on fold 0, but -0.39 over 5 folds (6 of 15 runs positive); does not replicate |
| m2 co-attention | 79.67 | -0.25 (not distinguishable from c2, the deep MLP control) |
| m1 Mamba | 78.73 | -1.18, worse on 3 of 3 seeds; no extra gain on clips longer than 10 s |

Neither modification beat the baseline. A learning-rate change (new layers at 1e-4 instead of 4e-6) mattered more than either.

**What did help (5 folds x 3 seeds = 15 paired runs per arm)**: `experiments/05_distillation_and_reweighting/`

| Method | Change vs baseline (79.42) | Pass rule |
|---|---|---|
| Distillation from a cross-fitted 3-seed teacher | +0.61 (se 0.15), 14 of 15 runs, 5 of 5 folds | pass |
| Distillation, 1-seed teacher | +0.52 (se 0.20), 10 of 15 runs | pass |
| Re-weighting training clips by a blinded label audit | +0.27 (se 0.16), 3 of 5 folds | fail |
| Label-free output-bias edit (agent / reference program) | +0.22 / +0.17 | pass, barely |
| Same bias edit stacked on the distilled students | +0.21 | fail |
| 3-model logit ensemble (reference) | 79.99 | n/a |

A single distilled model (80.04) matches the 3-model ensemble (79.99) at one model's inference cost. The cross-fitted teacher is the point: an ordinary teacher is 99.4% right on its own training clips, so its soft labels carry nothing.

Other nulls: HTS-AT attention-head ablation, direction ablation, merging and task vectors, weight soups, and an agent-written class-text side path. Blinded audits find many doubtful labels (label-noise estimate +0.38 on test errors, +0.49 on flagged training clips).

Limits: one backbone, one learning-rate recipe, one fixed split seed (566182). The "pass rule" was written before each experiment ran: mean paired change above 0 and at least 4 of 5 fold means above 0.

## Repository layout

```
bstrep/            pipeline and runner (setup, check, smoke, run, collect); applies the CP-JKU patch
modifications/     M1, M2, controls, unit tests, INTEGRATION.md
patches/           training.py changes against the pinned CP-JKU commit (see "Reproducing")
hpc/               Slurm scripts for NYU Torch (launch.sh, sync.sh, jobs/); copy env.example.sh to env.sh
notebooks/         Kaggle (K0-K3) and local (L0-L2) notebooks
interp/            interpretability tooling used for the proposal and for logit capture
tools/             window_split.py (clip-length analysis), notebook builder, Kaggle upload scripts
tests/             tests for the pipeline (run_all_tests.sh)
docs/              design notes
experiments/       every experiment, with scripts, logs and result tables
  LAB_NOTEBOOK.md  chronological write-up of sections 1 to 13 with every table
  01_modification_runs/                  7 arms x 2 learning rates, seed 865021; clip-length check of M1
  02_seeds_and_5fold/                    fold-0 seeds (fold0_3seeds), baseline vs c1a on 5 folds
  03_weight_space_programming/           blind weight reading, CPU experiments 1-6, HTS-AT head ablation, ensembles, soups
  04_agent_experiments/                  agent-written programs: error audit, class texts, bias edits (prompts, judges, ledgers)
  05_distillation_and_reweighting/       cross-fitted teachers, distillation, re-weighted training, per-fold results
```

Where each part of `LAB_NOTEBOOK.md` lives: sections 1-2 in `03_.../blind_tests` and `cpu_experiments`; 3 in `01_` and `02_.../fold0_3seeds`; 4 and 6 in `03_.../gpu_exp7_exp8`; 5, 7, 9, 13 in `04_...`; 8 in `02_.../five_fold_baseline_vs_c1a`; 10-12 in `05_...`. The notebook still uses the original folder names (`gpu_seed_runs`, `gpu_fold5`, `gpu_kd`, `gpu_exp7_exp8`, `agent_lib`).

## Reproducing

1. `pip install -r requirements.txt`, then `python -m bstrep setup --repos --data BSD10k-v1.2:metadata,features,audio --data BSD35k-CS:metadata,features --llm-cache --checkpoints lclap`. This clones CP-JKU at the pinned commit and copies M1/M2 and the controls into it. Then `pip install -e external/cpjku`.
2. Apply the later training changes: `patches/cpjku_training.patch` (against the pinned `training.py`; checked to apply cleanly) or copy `patches/cpjku_training_patched.py` over `src/dcase2026_task1/experiments/training.py`. It adds `--head-learning-rate`, `--fold`, `--holdout-part`/`--holdout-parts` (cross-fitting) and `--sample-weight-file`. Distillation uses CP-JKU's own `--pseudo-label-dir` and `--pseudo-label-weight`.
3. Check: `bash tests/run_all_tests.sh /tmp/bst-test` and `python modifications/tests/test_modifications.py` (the latter passed on this copy: 9 and 12 tests).
4. One run: `python -m bstrep run cpjku --stages 1 --seeds 865021 --backbones lclap_m1 --llm off --head-lr 1e-4` (add `--fold F`, `--holdout-part K`, `--kd-dir DIR --kd-weight 0.5`, `--sample-weight-file FILE` as needed).
5. Cluster: `source hpc/env.sh` (from `hpc/env.example.sh`), `hpc/launch.sh prepare|smoke|train`. Submit from a login shell; see `hpc/README.md`.
6. Analyses: `tools/window_split.py`, and the `collect_*.py` scripts in each experiment folder.

## Not included, and why

- Model checkpoints, BSD10k audio and features, the CP-JKU/baseline clones (download with `bstrep setup`; sizes in `bstrep/pins.py`).
- `test_PRIVATE/` and `audit_key_PRIVATE/` (test predictions, test labels and answer keys kept away from the agents). The judge scripts in `04_.../agent_lib/judges/` need them and cannot be re-run without them; the scored outputs they produced are included.
- Large agent inputs (text-tower weights, validation features, about 490 MB) and raw training logs beyond gzipped excerpts of the 13 modification runs.
- NYU account details and SSH config. Identifiers in copied files were replaced with `<netid>` and `<slurm-account>`.

## Caveats about the history

- Several scripts under `experiments/` contain absolute paths from the original machine and scratch folders; edit them before re-running.
- `docs/PIVOT_TWO_MODIFICATIONS.md` describes an earlier design of M2 (with the GPT prior and a combined M1+M2 arm). The code in `modifications/` is the design that was run.
- Fold 0 gave the largest gain for almost every change, so a fold-0 result should not be cited alone (c1a is the example).
