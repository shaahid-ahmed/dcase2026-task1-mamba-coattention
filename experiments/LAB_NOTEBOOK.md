# Weight-space-programming experiments, 2026-12-07/08

Inspired by https://rikiyat.github.io/blog/weight-space-programming/. All work here is read-only with respect to the project code; nothing in `bst-replication` outside this folder was modified.

Layout
- `blind_tests/` blind weight-reading experiments (packaging scripts, agent work dirs, answer key)
- `cpu_experiments/` experiments 1 to 6 on the Kucukoglu CLAP heads (`exp/`, `exp4/`, `exp5/`, `exp6/`). Large binaries (checkpoints `.pt`, activation caches, token caches) were left out; rerun the scripts to regenerate. Scripts contain absolute scratchpad paths from the original session.
- `gpu_seed_runs/` 27 Torch runs (13 single-seed + 14 added seeds): manifest, per-run config and summary, compact test-clip logits, falsifier and seed-analysis scripts.

Setup common to all: DCASE 2026 Task 1, BSD10k (23 BST classes), CLAP audio+text, fold 0 of 5 (2,192 test clips; split seed 566182, reproduced and checked against every run's reported accuracy).

## 1. Blind weight reading (Claude agents, weights only)
- Weights alone gave: architecture, untrained-network detection, a gate-like layer (types disagreed), 23-class output, taxonomic grouping of classes.
- Weights alone never named the domain or dataset. With a 700-clip probe set (inputs only), Opus xhigh recovered all 23 class meanings and named BSD10k at 55% confidence.
- Fable (stronger model) failed: it needs usage credits (claude.ai/settings/usage). Not run.
- Leaks and limits: folder names ("machine listening", "bst-replication") were ambient context the agents could see, and they disclosed it. One package leaked a BatchNorm counter and was rebuilt.

## 2. CPU experiments on the Kucukoglu head (fold 0, test 2,192 clips, baseline 79.52% acc)
| # | Experiment | Outcome |
|---|---|---|
| 1 | Read the weights | Balanced head, idle fusion gate (about 0.51), no GPT-prior direction in this head. Training zeroed 1 to 70% of input dims (mask_pct=0.7) with no rescale; BN stats run 1.5 to 1.9x hot on clean inputs. |
| 2 | Direction ablation | Every targeted edit hurts; random edits do nothing. |
| 3 | Hand-written gate | Reliability signal exists (AUC about 0.77) but no gate beats the fixed 0.5/0.5 gate. |
| 4 | Weight arithmetic across checkpoints | Merging and task vectors fail. Only the logit ensemble helps (+0.6 points). Cross-fold evaluation is leaky because each fold's test clips are in other folds' train/val. |
| 5 | Closed-form residual init | About +0.3 to +0.5 points on Kucukoglu heads, nothing on CP-JKU, vanishes with training. |
| 6 | LLM-driven edit loop | Null on test: C1 +0.05, C2 +0.00, C3 +0.05, McNemar p=1.00. Finals were declared at ledger row 33, before test rows 75 to 78. Random same-size edits match or beat the real ones. |

## 3. GPU runs on NYU Torch: M1 (Mamba) and M2 (co-attention)
Single seed 865021 (earlier, `../hpc_2026-12-07/RESULTS.md`), then seeds 865022 and 865023 added at head-lr 1e-4 (pretrained CLAP at 4e-6, everything else 1e-4). Test hierarchical F1 x100, fold 0:

| Arm | 865021 | 865022 | 865023 | Mean | sd |
|---|---|---|---|---|---|
| baseline | 79.77 | 80.42 | 79.56 | 79.92 | 0.45 |
| c1a attention pooling only | 80.25 | 80.49 | 80.10 | 80.28 | 0.20 |
| c1b transformer, no Mamba | 79.65 | 80.45 | 78.25 | 79.45 | 1.11 |
| c1c within-window Mamba | 78.66 | 79.03 | 79.12 | 78.94 | 0.25 |
| m1 Mamba | 78.44 | 78.45 | 79.30 | 78.73 | 0.49 |
| m2 co-attention | 79.81 | 80.04 | 79.16 | 79.67 | 0.46 |
| c2 deep MLP control | 78.46 | 78.95 | 79.63 | 79.02 | 0.59 |

Paired differences (same seed): m1 minus baseline -1.18 (negative on 3/3 seeds); m2 minus baseline -0.25; c1a minus baseline +0.37 (positive on 3/3, se 0.15); m1 minus c1c -0.20; m2 minus c2 +0.65 (se 0.57, not distinguishable from 0).

M1 falsifier (gain expected on multi-window clips, about 0 on single-window; multi-window = audio longer than 10 s, my own proxy, 40% of test clips), accuracy points vs baseline, mean of 3 seeds:
- m1: single -1.71, multi -0.86 (no multi-window gain)
- c1c: single -1.81, multi -1.35
- c1a: single -0.59, multi +0.94 (the predicted pattern, but from plain attention pooling)
- m2: single -0.66, multi +0.34

The 4e-6 batch (all parameters at 4e-6, one seed) is in the manifest; c2 at 4e-6 did not train (61.66 hF1) and should be ignored.

## Conclusions
- Weight-space fixes on the Kucukoglu head find nothing beyond the logit ensemble (+0.6).
- Neither Mamba nor co-attention beats the baseline here; M1 is worse. Only attention pooling (c1a) gains, about +0.4 hF.

## Caveats
- One fold. The 3-seed standard errors (0.15 to 0.5) rule out gains of 1 hF or more for M1 and M2 but not 0.2 to 0.4.
- c1b varies by 2.2 hF between seeds, so single runs are unreliable.
- Validation was reused across 23 candidates in experiment 6; accuracy-based McNemar p-values are uncorrected.
- Operational note: submit Torch jobs from `ssh torch 'bash -l'`; a non-login shell lacks singularity and jobs die in 1 s (exit 127). Slurm is in `/opt/slurm/bin`.

## Not done
Fable blind run; the other 4 folds; GPU experiments 7 (encoder edits) and 8 (compare against training); a check of the mixup claim in the Kucukoglu config.

## 4. Experiments 7 and 8 (added 2026-12-08, Torch GPU; files in `gpu_exp7_exp8/`)
There is no experiment 9: the original list ended at 8.

**Exp 7, HTS-AT attention-head ablation.** The audio encoder has 12 window-attention modules and 184 heads (4,4,8,8,16x6,32,32). Each head's output was zeroed (mask on the input of the output projection). Pipeline check: the unedited baseline reproduces the training summaries exactly on test (79.77 / 80.42 / 79.56 hF1).
- Sweep on validation only (1,753 clips, baseline seed 865021): median single-head ablation -0.23 acc points, worst -1.65 (head 2.5), only 6 of 184 heads match or improve accuracy (best +0.11, two clips). Earliest stages matter most, late stages (modules 7 to 11) are most redundant.
- Finals declared before any test evaluation (`declaration7.json`, timestamped): top-5 by val NLL, top-5 by val hF1, 5 most harmful, 10 random 5-head sets. Each applied unchanged to seeds 865021/22/23, evaluated once on test.

| Set | Test dhF1 per seed (21 / 22 / 23) | Mean |
|---|---|---|
| top-5 by val NLL | -0.91 / -0.30 / -0.54 | -0.59 |
| top-5 by val hF1 | -0.10 / -0.81 / -0.08 | -0.33 |
| 5 most harmful (sanity) | -8.53 / -10.86 / -9.53 | -9.64 |
| 10 random 5-head sets | mean -0.31, sd 0.51, range -1.26 to +0.09 | |

Result: null. The selected sets do no better than random ones (the NLL set is worse than 7 of 10 random sets), and the harmful set craters as it should, so the edit mechanism works. Selecting among 184 heads on a 1,753-clip validation set with a standard error near 0.4 points picks noise. Selection transferred across seeds only in the sense that the same heads stay important (same pretrained start).

**Exp 8, weight-space gains vs training** (test hF1, fold 0, head-lr 1e-4):
- Training cost per run (Torch GPU): baseline about 0.3 h, c1a 0.4 h, c1b 0.4 h, c1c 1 h, m1 1.6 to 2.3 h, m2 1.3 to 2.2 h, c2 2.1 h.
- Probability ensemble of the 3 seeds (inference only): baseline 79.95 -> 80.48, c1a 80.27 -> 81.56, c1b 79.48 -> 80.52, c1c 78.89 -> 79.55, m1 78.70 -> 79.37, m2 79.64 -> 80.41, c2 79.02 -> 80.11. Gains +0.5 to +1.3. Post-hoc mixed ensembles: all 21 runs 81.15; baseline+m1+m2 (9 runs) 81.77 (chosen after looking, treat as exploratory).
- Weight average of the 3 seeds ("soup"): baseline 79.83 -> 80.23 on test but 80.48 -> 79.81 on validation, so no consistent gain; c1a 80.24 -> 77.56, m1 78.73 -> 71.51, m2 79.65 -> 76.50 (the added modules start from different random values per seed, so their weights do not align).
- Reading: the cheapest, most reliable gain from inference-only methods is the logit ensemble (about +0.5 to +1.3 hF1, the cost of extra trained models). Weight averaging works only for the unmodified baseline and is unreliable there. No edit of an existing checkpoint (exp 1 to 7) beat it. Training c1a (+0.4 single model, 0.4 GPU-hours) is a cheaper single-model gain than anything done by editing weights.
- Caveats: one fold; ensemble members cost training time even though the ensembling itself is free; the soup and sweep use fp16 evaluation (baseline matches training summaries).

## 5. Step 1 of plan v2: blinded error audit (2026-12-09)
Run: `agent_lib/runs/s1_audit/20261209_151132` (Opus agent, metadata text only, 564 blinded items: 282 stable errors of the 3 fold-0 baseline seeds + 282 class-matched correct clips). Verified independently: 564/564 answers, identical to the ledger, finalised before scoring. Deviation: the agent ran the judge itself after finishing (the prompt reserved that for the user); answers were already locked, so no contamination.

| Group | n | Metadata favours dataset label | favours other candidate | both | neither |
|---|---|---|---|---|---|
| stable errors | 282 | 35% | 54% (model's class) | 4% | 7% |
| controls | 282 | 80% | 16% (runner-up) | 3% | 2% |

Label-noise estimate +0.38 (random-answer null: 0 +/- 0.04). Errors on annotator confidence <=3 vs >=4: 56% vs 49% favour the model's class, so annotator confidence is a weak proxy. Single-window errors 62%, multi-window errors 48%: multi-window errors look more like genuine model errors (fits the c1a pooling gain).

Cross-check against an independent-ish audio-only model (Kucukoglu audio head, out-of-fold, so it never trained on these clips; same dataset and CLAP features, so its errors are correlated with ours): among errors where the metadata favoured the model's class (151), the audio-only model also predicts the model's class 64% of the time and the dataset label 20%. Among controls it predicts the label 80 to 85%. Reading: about 100 stable-error clips (about 4.4% of the test set) are probably wrong or ambiguous labels that no correct model can match; the "model trusted misleading metadata" case is a minority (audio-only agrees with the label on about 20% of stable errors).

Also checked: equal-weight ensembles of the lclap 3-seed ensemble (80.48) with Kucukoglu out-of-fold models do not help (80.10 to 80.20).

## 6. Step 2 of plan v2: CLAP audio-text alignment check (2026-12-09, job 26141837, `gpu_exp7_exp8/align_results_step2.json`)
Zero-shot hF1 (cosine to class-text vectors, no head), val / test, fold 0:

| Model | Head (val / test) | Descriptions vs audio half | Descriptions vs metadata half | Names vs audio | Names vs metadata |
|---|---|---|---|---|---|
| seed 865021 | 80.17 / 79.77 | 43.8 / 43.4 | 62.3 / 63.5 | 31.1 / 34.1 | 47.3 / 47.2 |
| seed 865022 | 80.50 / 80.42 | 44.5 / 44.5 | 63.5 / 64.1 | 24.3 / 26.0 | 51.5 / 49.7 |
| seed 865023 | 80.55 / 79.56 | 42.6 / 44.0 | 62.0 / 62.3 | 30.6 / 31.6 | 48.4 / 48.0 |
| pretrained CLAP | (head mismatched, ignore) | 43.1 / 44.3 | 45.6 / 44.8 | 30.0 / 30.3 | 29.6 / 30.2 |

Gate passed: fine-tuning kept the audio-text alignment (audio zero-shot unchanged at about 44 vs chance about 4) and improved the metadata side (45 to 63). Head scores reproduce the training summaries exactly. The local CPU text tower reproduces Torch's class vectors (cosine 1.00000). Setup reference for Step 3: adding the official class descriptions as a side path changes val hF1 by +0.12 / -0.12 / +0.34; plain class names by 0.

## 7. Step 3 of plan v2: agent writes class texts as a side path (2026-12-09, run `agent_lib/runs/s3_language/20261209_155233`)
Opus agent, 40 scoring calls on validation (3 seeds), texts frozen at call 32 (FINAL.json: class phrase + keyword list per class, both halves used). alpha 0.01, beta 0.02, re-picked on validation by the judge. Test scored once by the user with `judges/score_s3_test.py` (`s3_test_score_by_user.json`).

| hF1 change | seed 865021 | seed 865022 | seed 865023 | mean |
|---|---|---|---|---|
| FINAL, validation | +0.11 | +0.73 | +0.20 | +0.35 |
| FINAL, test | **-0.23** | +0.63 | +0.27 | +0.22 |
| (a) second-level class phrases, val | +0.04 | +0.21 | +0.08 | +0.11 |
| (b) FINAL shuffled x5, val | 0 | 0 | 0 | 0 (grid picks alpha = beta = 0) |
| (c) official descriptions, val | +0.12 | -0.12 | +0.34 | +0.11 |

Verdict: **null under the pre-registered rule** (test must rise on all 3 seeds; seed 865021 fell). Passed on validation, so the miss on test is the cost of selecting the best of 36 text revisions on 1,753 clips. The mean test change (+0.22) is the same size as earlier seed-to-seed noise, and most of the gain on both splits is from one seed (865022). Plain class phrases already gave about a third of the validation gain with no search. Not used further.

## 8. Step 4.1: baseline vs c1a on all 5 folds (2026-12-10, Torch jobs 26185125-26185148, files in `gpu_fold5/`)
Same recipe as section 3 (head-lr 1e-4, seeds 865021/22/23); folds 1 to 4 are new (24 runs, 15 to 25 min each). `bstrep run cpjku` got a `--fold` flag (tag gets `_f<fold>`; no flag = old fold-0 behaviour). Single-model test hF1 is from summary.json; 3-seed ensembles (mean logits) recomputed from the exported logits (`collect5.py`).

| fold | baseline (3-seed mean) | c1a (3-seed mean) | c1a - baseline, per seed | baseline ens3 | c1a ens3 |
|---|---|---|---|---|---|
| 0 | 79.92 | 80.28 | +0.48 / +0.08 / +0.54 | 80.44 | 81.46 |
| 1 | 79.88 | 79.40 | +0.18 / -0.78 / -0.83 | 80.76 | 80.42 |
| 2 | 77.54 | 76.91 | +0.39 / -0.84 / -1.41 | 77.93 | 77.58 |
| 3 | 79.42 | 78.84 | -0.14 / -1.23 / -0.38 | 80.21 | 80.80 |
| 4 | 80.36 | 79.70 | -1.08 / +0.06 / -0.96 | 80.61 | 79.94 |
| mean | 79.42 | 79.03 | -0.39 (se 0.17), 6/15 positive | 79.99 | 80.04 |

Verdict: **c1a's fold-0 gain (+0.37) does not replicate**; it is worse on folds 1 to 4 and -0.39 overall. Fold 0 was a lucky split for c1a. The 3-seed ensemble gain is real: baseline +0.57 on average, positive on all 5 folds (+0.52, +0.88, +0.40, +0.79, +0.24). c1a ensembles equal baseline ensembles on average (+0.05). Fold 2 is about 2 points harder than the others for both arms. Any further claim needs all 5 folds.

Distillation prep (not run): `make_teacher.py` builds a per-fold teacher on training clips only. The fold-0 6-model teacher is 99.4% accurate on its own training clips (mean probability 0.976 on the label), so in-sample distillation would be close to hard-label training. A useful teacher needs predictions on clips it did not train on (cross-fitting inside each fold).

## 9. Step 5 narrowed to S5-lite: output-bias programs over 15 models (set up 2026-12-10, not yet run)
The original S5 (free-form weight edits) was conditional on Steps 1 to 3 finding a fixable slice; they did not, so it is dropped. S5-lite asks for one small program that edits each model's output bias (23 numbers added to the logits), applied unchanged to the 15 baseline models (5 folds x 3 seeds, section 8), with one shared setting picked on validation. Inputs: `agent_lib/s5_inputs/` (validation logits, labels and training class counts; built by `jobs/prepare_s5.py`); test logits in `test_PRIVATE/s5_test.npz`; judge `judges/score_s5_test.py`; prompt S5-lite in `agent_lib/PROMPTS.md`. The honest validation estimate is leave-one-fold-out (setting picked on 4 folds, scored on the 5th).

Setup reference on validation (leave-one-fold-out / in-sample mean hF1 change over 15 models):

| program | LOFO | in-sample | notes |
|---|---|---|---|
| zero | 0 | 0 | |
| logit adjustment, -tau log(train prior) | -0.06 | +0.05 | textbook; no gain |
| same, class order shuffled (5 draws) | -0.10 to 0 | 0 to +0.16 | in-sample is optimistic, LOFO is not |
| **R: match predicted class frequencies on unlabelled val to training frequencies** | **+0.24** | +0.29 (se 0.10) | 10/15 models up; LOFO positive on 4/5 folds |

Program R (`agent_lib/s5_inputs/controls/match_pred_freq.py`, copied to `agent_lib/runs/s5_reference_R/FINAL_program.py`) was written by Claude during setup and is **declared here before any S5 test scoring**: it gets one test score with the judge, on its own merits, and is also control (c) the agent must beat.

Option A (cross-fitted teacher) code ready, not yet run: `training.py --holdout-part K --holdout-parts 5` drops a fixed stratified fifth of a fold's training clips (val/test unchanged; ids saved in config), and `bstrep run cpjku --holdout-part K` passes it through (tag `_ho<K>of5`).

## 10. Option A: cross-fitted teacher and distillation (started 2026-12-10; files in `gpu_kd/`)
Why: the in-sample teacher (section 8) is 99.4% right on its own training clips, so its soft labels are almost the hard labels. Cross-fitting fixes that: inside each fold, 5 runs each train on 4/5 of the training clips (`training.py --holdout-part K`, val/test unchanged) and predict the held-out fifth. Stitched together (`make_cf_teacher.py`), every training clip gets a prediction from a model that never trained on it; test labels are never used. 25 runs (5 folds x 5 parts, seed 865021, head-lr 1e-4), Slurm names `bst-ho-f<fold>-p<part>`.

**Pre-declared before any student result:** students = lclap, 3 seeds x 5 folds, same recipe plus `--kd-dir teachers/f<fold>_cf --kd-weight 0.5` (loss = 0.5 hard-label CE + 0.5 soft CE to the teacher, temperature 1). Compared with the plain baseline of the same fold and seed (section 8) by `collect_kd.py`. Pass = 5-fold mean paired change > 0 and positive on at least 4 of 5 folds. Also reported: share of the 3-seed ensemble gain recovered. No other weights or temperatures will be tried before this result is reported.

## 11. Training-label audit (S6) and re-weighted training (set up 2026-12-10, before any data)
Uses the cross-fitted predictions of section 10. **Pre-declared rules:**
- Flag a training clip when its held-out top class (mean over the folds where it was a training clip) differs from its label with probability >= 0.5; audit at most the 800 most confident. Add 160 matched controls (held-out correct; second candidate = runner-up). Built by `agent_lib/jobs/build_train_audit.py`; key in `audit_key_PRIVATE/train_audit_key.json`.
- Blinded audit by an agent (prompt S6), scored by the user with `agent_lib/judges/score_train_audit.py`.
- Weights (flagged clips only): auditor prefers the model's class with confidence 4-5 -> 0; with confidence 1-3 -> 0.5; "both" -> 0.5; else 1. Written to `gpu_kd/train_audit_weights.json`.
- Training: `training.py --sample-weight-file` (hard-label loss = mean(weight x CE); val/test never weighted; without the flag the loss is unchanged, checked to 6 decimals). 15 runs (3 seeds x 5 folds), compared with the plain baseline of the same fold and seed. Pass = 5-fold mean paired change > 0 and positive on at least 4 of 5 folds. Test labels are never changed, so a "wrong" test label still counts as an error.
Tested on synthetic data: random answers give a label-noise estimate of +0.02 (expected 0).

**2026-12-10 progress (sections 10-11):** all 25 hold-out runs done. Cross-fitted teachers: held-out accuracy on training clips 79.5 / 81.0 / 80.9 / 80.8 / 79.9% (folds 0-4), mean probability on the label 0.77 to 0.78 (the in-sample teacher had 99.4% and 0.976). 15 distillation students submitted (`bst-kd-f<fold>-<seed>`). S6 items built: 10,925 clips have a held-out prediction (81.6% accurate); 1,646 are confidently contradicted (p >= 0.5); per the rule the 800 most confident are audited, plus 161 controls = 961 items in `agent_lib/audit_inputs/train_audit_items.jsonl`.

### Section 10 result: distillation from the cross-fitted teacher (2026-12-10, 15 students, `gpu_kd/kd_results.json`)
| fold | baseline (3 seeds) | student (3 seeds) | paired per seed (865021 / 22 / 23) | baseline ens3 | student ens3 |
|---|---|---|---|---|---|
| 0 | 79.92 | 81.53 | +1.39 / +1.68 / +1.78 | 80.44 | 81.38 |
| 1 | 79.88 | 79.69 | +0.52 / -0.69 / -0.40 | 80.76 | 80.54 |
| 2 | 77.54 | 77.83 | +1.11 / -0.15 / -0.07 | 77.93 | 78.14 |
| 3 | 79.42 | 79.74 | +0.70 / -0.42 / +0.68 | 80.21 | 79.79 |
| 4 | 80.36 | 80.90 | +0.61 / +0.93 / +0.08 | 80.61 | 81.50 |
| mean | 79.42 | **79.94** | **+0.52 (se 0.20), 10/15 positive** | 79.99 | 80.27 |

**Passes the pre-declared rule** (mean > 0, 4 of 5 folds positive). A single distilled model (79.94) recovers about 90% of the 3-seed ensemble's gain (79.99) at one model's inference cost. Caveats: fold 0 carries much of it (+1.62; folds 1 to 4 alone +0.24); and the student seed that matches the teacher's seed (865021) gains on every fold (+0.86 mean) while the other two seeds gain +0.27 and +0.42, so part of the effect may come from sharing the teacher's seed (same initialisation and data order). Training cost: 5 extra hold-out runs per fold. A 3-seed teacher (more hold-out runs) is the natural next test of that caveat.

**Section 11 progress (2026-12-10):** S6 audit answered in two runs, `agent_lib/runs/s6_train_audit/20261210_175023` (PART 1, T0000-T0480) and `20261210_175051` (PART 2, T0481-T0960); both checked complete, no gaps or duplicates. The two auditors are calibrated differently: "both" 5.8% vs 11.3%, confidence 4-5 37% vs 48% (PART 2 also truncated descriptions at 350 characters). Since items were shuffled before splitting, the halves should be alike, so the judge's result is reported per part as well as merged. Re-weighted runs: `bstrep run cpjku --sample-weight-file` (tag `_sw<stem>`) added; submit script `gpu_kd/submit_sw.sh` (15 jobs `bst-sw-f<fold>-<seed>`). Section 9: S5-lite agent run `agent_lib/runs/s5_bias/20261210_175045` passed all validation checks (lofo +0.307 vs reference +0.244); awaiting the user's single test scoring.

**Section 11 result (2026-12-10, judge run by the user on both parts merged):** 961/961 answered. Auditor sides with the held-out model's class on 62% of the 800 flagged training clips vs 14% "runner-up" on 161 matched controls: **label-noise estimate +0.487** (ambiguity excess +0.021). Same 0.62 whether annotator confidence was <=3 or >=4. Weights written: 244 clips at 0, 326 at 0.5 (570 total; frozen copy `gpu_kd/train_audit_weights_merged.json`). Caveat: the auditor reads only the metadata text, and the model's input also includes a metadata-text embedding, so "auditor agrees with model" partly means "the text disagrees with the label", not proof the audio is mislabelled. The re-weighted training runs are the real test.

**Section 9 result (2026-12-10, user scored once on test):**

| program | val in-sample | val lofo | test mean (se) | models + | fold means 0-4 | rule |
|---|---|---|---|---|---|---|
| agent FINAL (`runs/s5_bias/20261210_175045`) | +0.454 | +0.307 | **+0.219 (0.135)** | 9/15 | +0.54 / +0.66 / +0.04 / +0.00 / -0.14 | pass (fold 3 is +0.001) |
| reference R (match_pred_freq) | +0.287 | +0.244 | **+0.168 (0.094)** | 8/15 | +0.14 / +0.60 / +0.03 / +0.08 / -0.01 | pass |

Agent minus reference, paired per model: +0.05, 7/15 positive: the agent did not beat the reference. Reading: label-free bias matching (make predicted class frequencies match training frequencies) gives a small, real-looking gain of about +0.2 hF1, mostly on folds 0-1, near zero on folds 2-4. Both pass the pre-registered rule, but only just.

## 12. Re-weighted training and the 3-seed teacher (declared 2026-12-10, before any of these runs were submitted)
**Re-weighted runs (section 11 rule, one change):** for fold f, a weighted clip keeps its weight only if fold f's own hold-out models also flag it (top class != label, p >= 0.5). Reason: the merged flag averaged over all folds, so models that trained on fold f's test clips helped choose fold f's down-weighted clips (indirect leak). Effect is tiny: 394 / 364 / 348 / 357 / 357 clips kept (vs 395 / 366 / 348 / 363 / 358). Files `gpu_kd/sw/train_audit_weights_f<fold>.json`; jobs `bst-sw-f<fold>-<seed>` via `gpu_kd/submit_sw.sh`. Pass rule unchanged (5-fold mean paired change vs baseline > 0, at least 4 of 5 folds positive).

**3-seed teacher (tests the seed caveat of section 10):** 50 more hold-out runs (seeds 865022/23 x 5 folds x 5 parts); per fold, each training clip's soft label = mean softmax of the 3 hold-out models that never trained on it (`gpu_kd/make_cf_teacher3.py`, teacher `exp789/teachers/f<fold>_cf3`); 15 students, kd weight 0.5, same recipe. Jobs chained with Slurm dependencies (`gpu_kd/submit_kd3.sh`). Pre-declared:
- Main rule (same as section 10): 5-fold mean paired change vs baseline > 0 and at least 4 of 5 folds positive.
- Seed caveat resolved only if the main rule passes AND the per-seed mean change is > 0 for each of seeds 865022 and 865023 (they no longer share the whole teacher's seed).
- Reported without a pass rule: kd3 vs the 1-seed-teacher students (paired per seed), teacher held-out accuracy per seed and 3-seed.
Collector for both: `gpu_kd/collect_arms.py` (arms base / kd / kd3 / sw; hold-out runs excluded).

### Section 12 result A: re-weighted training (2026-12-10, 15 runs `bst-sw-*`, `gpu_kd/arms_results_sw.json`)
All 15 runs loaded their fold's weights (entries = applied to train, 0 on val/test; e.g. fold 0 weight sum 6733 = 7011 - 162 - 232 x 0.5).

| fold | baseline (3 seeds) | re-weighted (3 seeds) | paired per seed (865021 / 22 / 23) |
|---|---|---|---|
| 0 | 79.92 | 80.81 | +1.32 / +0.65 / +0.71 |
| 1 | 79.88 | 79.87 | +0.22 / +0.51 / -0.75 |
| 2 | 77.54 | 77.86 | +1.04 / +0.13 / -0.20 |
| 3 | 79.42 | 79.28 | +0.21 / -0.34 / -0.30 |
| 4 | 80.36 | 80.63 | +0.68 / +0.80 / -0.69 |
| mean | 79.42 | 79.69 | **+0.27 (se 0.16), 10/15 positive, 3/5 folds positive** |

**Fails the pre-declared rule** (needs 4 of 5 folds; fold 1 is -0.003, fold 3 -0.14): null. Smaller than distillation (+0.52) on the same footing. Two observations, not claims: (1) test labels are never cleaned and S1/S6 suggest a few % of them are wrong, so a model that learns "cleaner" classes may be penalised on test; (2) seed 865021 gains most here too (+0.70), although these runs share nothing with any teacher. So the section 10 "teacher-seed" caveat may instead be that the baseline 865021 runs are a low draw (any perturbation of training helps that seed); the 3-seed teacher result will tell.

### Section 12 result B: 3-seed cross-fitted teacher (2026-12-10, 50 hold-out + 5 teacher + 15 student jobs, all completed; `gpu_kd/arms_results.json`, `gpu_kd/kd3_results.json`, teachers in `gpu_kd/teachers3/`)
Teacher held-out accuracy on training clips, 3-seed (single seeds): 79.92 (79.28-79.80), 81.42 (80.59-81.00), 81.50 (80.95-81.47), 81.53 (80.62-80.78), 80.53 (79.92-79.96); mean prob on label 0.764-0.777.

| fold | baseline | 1-seed-teacher student | **3-seed-teacher student** | paired vs baseline per seed (865021 / 22 / 23) | baseline ens3 | 3-seed-teacher student ens3 |
|---|---|---|---|---|---|---|
| 0 | 79.92 | 81.53 | 81.12 | +1.91 / +0.72 / +0.98 | 80.44 | 81.35 |
| 1 | 79.88 | 79.69 | 80.38 | +0.89 / +0.23 / +0.38 | 80.76 | 80.45 |
| 2 | 77.54 | 77.83 | 77.76 | +0.85 / +0.31 / -0.50 | 77.93 | 77.96 |
| 3 | 79.42 | 79.74 | 80.02 | +0.65 / +0.04 / +1.09 | 80.21 | 80.17 |
| 4 | 80.36 | 80.90 | 80.90 | +0.29 / +1.16 / +0.15 | 80.61 | 81.35 |
| mean | 79.42 | 79.94 | **80.04** | **+0.61 (se 0.15), 14/15 positive, 5/5 folds** | 79.99 | 80.26 |

- **Main rule: PASS** (mean > 0, 5 of 5 folds positive). Folds 1-4 alone: +0.46 (1-seed teacher: +0.24).
- **Seed caveat: RESOLVED** by the pre-declared test: seed 865022 +0.49, seed 865023 +0.42 (both > 0). Seed 865021 still gains most (+0.92), as it also did with re-weighting (+0.70, no teacher): the baseline 865021 runs look like a low draw, not a teacher-seed effect.
- 3-seed vs 1-seed teacher students (no pass rule): +0.10 (se 0.14), 9/15; more consistent (14/15 vs 10/15 seeds above baseline), not clearly higher.
- **Practical reading:** one 3-seed-teacher student (80.04) matches the 3-model baseline ensemble (79.99) at one model's inference cost; 3 such students (80.26) beat it by +0.27. Training cost: 15 hold-out runs per fold for the teacher.

## 13. Stacking: S5 bias programs on the distilled students (declared 2026-12-10, before any student test score with a bias)
Question: does the label-free bias edit (section 9) still add on top of distillation (section 12 B)?
- Models: the 15 students of the 3-seed teacher (arm kd3); the 1-seed-teacher students (kd) are reported too.
- Programs, unchanged: the agent's `agent_lib/runs/s5_bias/20261210_175045/FINAL_program.py` (primary) and the reference `agent_lib/runs/s5_reference_R` (secondary). theta re-picked on the students' validation sets, as the sandbox does.
- Files: `gpu_kd/export_students.py` (Torch) -> `gpu_kd/student_logits.npz` -> `agent_lib/jobs/prepare_s5_students.py` -> `s5_inputs/s5_val_<arm>.npz`, `test_PRIVATE/s5_test_<arm>.npz`. Judge (user only): `agent_lib/judges/score_s5_stack_test.py <arm> <run> [<run>]`.
- Pre-declared rule, per program: test change vs the student has mean > 0 and at least 4 of 5 fold means > 0 (the section 9 rule). Also reported: student + bias vs plain baseline.
- Expectation written down beforehand: smaller than on the baseline (+0.17 to +0.22), because distillation already moves predictions toward the teacher's class balance.
Section 13 inputs built (ids and labels match the baseline banks; student exports differ from their training summaries by up to 0.20 hF1, the same size of gap as the baseline export, up to 0.13). Validation only, before the test scoring: on the 3-seed-teacher students the reference program picks theta 0 (no edit at all) and the agent's program has lofo +0.04, positive on 2 of 5 folds (on the baseline it was +0.31, 5 of 5). On the 1-seed-teacher students: agent lofo +0.14 (2 of 5), reference -0.08. Validation already predicts little or nothing left to add.

### Section 13 result (2026-12-10, user scored once on test; `agent_lib/runs/s5_stack/s5_stack_kd3_score_by_user.json`)
| program on the 3-seed-teacher students | theta | change vs student (se) | models + | fold means 0-4 | rule | student + bias vs baseline |
|---|---|---|---|---|---|---|
| agent FINAL | (3.0, 1.0) | +0.21 (0.12) | 10/15 | -0.15 / -0.16 / +0.61 / +0.27 / +0.48 | **fail** (3 of 5 folds) | +0.85 (se 0.12), 15/15 positive |
| reference R | 0 (no edit) | 0 | 0/15 | 0 | fail (no edit chosen) | +0.64 (= student alone) |

**Null under the pre-declared rule.** The agent's program adds about the same mean on test as it did on the baseline (+0.21 vs +0.22), but on different folds (here 2-4; on the baseline 0-1). Read together, the bias edit is worth roughly +0.2 on average with a fold pattern that looks like noise; neither application reaches 4 of 5 folds reliably. The combined student + bias figure (+0.85, 15/15) is exploratory, not a claim. Student vs baseline from the exported logits: +0.64 (summaries: +0.61).
