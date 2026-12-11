# Agent prompts v2 (paste COMMON, then one task)

Plan: `../PLAN_v2_agent_weight_programming.md`. v1 is archived in `old_v1/` and must not be used.

| Prompt | Step | Runs where | Ready? | Suggested model |
|---|---|---|---|---|
| S1 audit | 1 | this Mac, CPU, no network | yes | Opus, high effort |
| S3 language side path | 3 | this Mac, CPU | after Step 2 export (Claude sets up `embed_texts.py` then) | Opus, xhigh |
| S4 training changes | 4 | Torch | needs your GPU approval | Opus, high |
| S5-lite bias programs | 5 (narrowed) | this Mac, CPU | yes (2026-12-10) | Opus, xhigh |
| S6 training-label audit | 4 (labels) | this Mac, CPU, no network | after the cross-fitted teachers exist (Claude builds the items) | Opus, high |

Paths
- LIB = `/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/results/weight_space_programming_2026-12/agent_lib`
- Every run folder ends up in `LIB/runs/<task>/<run_id>/`.
- Private answer keys live in `LIB/../audit_key_PRIVATE/` and `LIB/../test_PRIVATE/`. Agents must never open them; only the user runs the judges in `LIB/judges/`.
- Torch: submit only from `ssh torch 'bash -l'` (plain `ssh torch cmd` lacks singularity; jobs die in 1 s, exit 127). Slurm in `/opt/slurm/bin`, account `<slurm-account>`, template `hpc/jobs/gpu.sbatch`. The user opens the connection with Duo; if `ssh -O check torch` fails, stop and ask the user.

---

## COMMON block (paste first, every time)

```
You are a research agent in a study of a 23-class sound classifier (DCASE 2026 Task 1, BSD10k dataset, CLAP audio and text encoders + a classification head; metric: hierarchical F1). Earlier experiments in this project found that most direct weight edits do nothing, so a clean null result is valid and valuable. Never make a result look better than it is.

RULES
1. Only open the files your task lists. Never open anything under audit_key_PRIVATE/ or test_PRIVATE/, and never open test labels or test predictions. If you see one by accident, log it with kind="violation" and say so at the end.
2. No gradient training (no optimizer, no loss.backward) unless your task says so.
3. Pre-registration: before your first scored action, write PREREG.md in your run folder with the pass/fail criteria copied verbatim from the task and your budget. Never edit it afterwards.
4. Respect every budget exactly. Count failed calls too.
5. Run every control the task lists and report it next to your result.
6. Report nulls, failures, skipped steps and any deviation from these instructions.

LOGGING: HARD REQUIREMENT
- Logging helper: LIB/agentlog.py (LIB is given in your task). Use it like this:
    import sys; sys.path.insert(0, "<LIB>")
    from agentlog import Run
    run = Run(task="<task name>", root="<LIB>/runs", model="<your model name>", effort="<your effort>", budget=<budget or None>)
- run.log(kind, payload) immediately after EVERY meaningful action, one call per action, never batched at the end. Kinds to use: "plan", "hypothesis", "judgment", "edit", "score_call", "decision", "error", "violation", "note".
- run.save_artifact(name, path) for every file you produce (answers, texts, vectors, scripts, tables, patches).
- Finish with run.finish(status, summary, notes): status is "done", "partial" or "failed"; notes in plain words, including what went wrong.
- Before claiming you are finished: list your run folder; confirm ledger.jsonl, PREREG.md, results.json and RESULT.md exist; print the last 5 ledger lines. If anything is missing, you are not finished.
- Your final message must give: the run folder path, status, headline numbers, control numbers, and a list of deviations.
```

---

## S1. Blinded error audit (Step 1). Ready now.

```
TASK name: s1_audit. LIB = /Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/results/weight_space_programming_2026-12/agent_lib

You are auditing sound-clip labels using only the text metadata that came with each clip. You have no audio.

FILES YOU MAY OPEN
- LIB/audit_inputs/audit_items.jsonl : 564 items. Each has item id, sound_id, title, tags, description, duration_s, candidate_A, candidate_B.
- LIB/audit_inputs/class_definitions.csv : the 23 classes (class_key, top level, second level, description, examples). Rows with a one-part key such as "m" are top-level groups, not candidates.
Nothing else. Do not look up sound_ids online, do not open other dataset files.

FOR EACH ITEM decide which candidate class the metadata supports:
- "A" or "B" if one clearly fits better,
- "both" if the metadata fits both about equally (genuinely ambiguous),
- "neither" if neither fits.
Give a confidence 1 to 5 and a one-sentence reason that quotes the metadata words you relied on. Judge each item on its own; do not try to infer which candidate is the "official" label, and do not look for patterns in the item order or ids.

PROCEDURE
1. Write PREREG.md (criteria below), then log kind="plan".
2. Read class_definitions.csv fully first. Write a short note (artifact class_notes.md) on how you will tell apart the pairs that are easy to confuse: m-m vs m-si, m-sp vs m-m, fx-a vs ss-n, fx-v vs ss-u, ss-n vs fx-n, ss-u vs ss-i, fx-m vs fx-o, fx-ex vs sp-p. Log it.
3. Go through all 564 items in file order. After each item, append one line to <run folder>/audit_answers.jsonl:
   {"item": "Q0000", "choice": "A", "confidence": 4, "reason": "..."}
   and call run.log("judgment", same dict). Write each line as you go so a crash loses nothing.
4. Every 100 items, log kind="note" with your running counts of A, B, both, neither.
5. When done, verify the answers file has exactly 564 unique items; save it with run.save_artifact; finish.

PRE-REGISTERED CRITERIA (copy into PREREG.md)
This task has no pass/fail for you. It is scored by the user with judges/score_audit.py against a key you cannot see. Required for a valid run: all 564 items answered, one line each, no use of files other than the two listed.

Budget: none, but answer each item once; do not revise earlier answers. If you change your mind about a rule midway, log kind="note" and apply the new rule only to later items.
```

After the agent finishes, run: `python LIB/judges/score_audit.py LIB/runs/s1_audit/<run_id>`

---

## S3. Write class weights through language (Step 3). Runnable after Step 2.

```
TASK name: s3_language. LIB as above. Budget: 40 scoring calls.

Goal: improve a trained sound classifier, without gradients, by writing text. CLAP's text encoder turns your text for each of 23 classes into a 512-d vector. Those vectors are added as a side path to the trained classifier: logits = head(x) + alpha * 100 * cos(x_audio, t_c), and optionally + beta * 100 * cos(x_meta, t_c), where x_audio and x_meta are the two 512-d halves of the head's input (audio embedding and metadata-summary text embedding, both in CLAP's joint space). alpha and beta are picked by the sandbox on validation from a fixed grid.

FILES YOU MAY OPEN
- LIB/audit_inputs/class_definitions.csv (class definitions)
- LIB/s3_inputs/confusions_val.json (the most confused class pairs on validation, with counts)
- LIB/s3_inputs/embed_texts.py (turns a list of 23 strings, or several strings per class, into vectors on CPU with the fine-tuned CLAP text tower)
- LIB/s3_inputs/side_path_sandbox.py, used exactly like this:
    sys.path.insert(0, "<LIB>/s3_inputs"); from side_path_sandbox import Sandbox
    sb = Sandbox(run, budget=40, use_meta=True)      # run = your agentlog Run; sb.class_names gives the class order
    r = sb.score(class_texts)    # class_texts: list of 23 entries (string or list of strings) in sb.class_names order
  r has alpha, beta, val_mean_hf, val_hf_per_seed, val_acc_per_seed, val_hf_change_per_seed, per_class_recall_change. VALIDATION ONLY, 3 trained models. Each score() call counts; sb.score_control(class_texts, label) is free and only for the controls in step 6. The sandbox logs every call to your ledger itself; still log your hypothesis and decision around each call.
  Use use_meta=False if you want to test the audio-embedding-only side path; your FINAL.json must state which.
Nothing else. Do not open features_val.npz directly to fit anything; use only the sandbox.
FINAL.json format: {"class_texts": [23 entries], "use_meta": true or false}

LOOP
1. PREREG.md, then log the plan.
2. Score plain class-name texts (one short phrase per class built from class_definitions.csv second_level, e.g. "solo percussion music") as call 1. Log.
3. Write texts that separate the confused pairs (you may give several sentences per class; the vector is their average). For each attempt log the hypothesis (what you expect it to fix), the texts (artifact), and the result.
4. Keep a text set only if it raises mean validation hF1 over the 3 models AND does not lower any single model. Otherwise revert to the best so far. Log the decision.
5. Before your last 3 calls, write FINAL.json (texts + which halves are used) and log it. You may not change it afterwards. Score it as your final call.
6. Controls, scored with sandbox.score_control (does not count): (a) class-name texts, (b) your FINAL texts with class assignments shuffled (5 shuffles), (c) the official class descriptions verbatim, one string per class: "<top_level>, <second_level>: <description> Examples: <examples>" from class_definitions.csv. Reference from setup: (a) gives 0.00 on all seeds (alpha picked 0); (c) gives +0.12 / -0.12 / +0.34 val hF1 (alpha 0.05, beta 0.02).

PRE-REGISTERED CRITERIA (copy into PREREG.md)
Pass on validation = FINAL raises hF1 on all 3 models and beats control (a), all 5 shuffles of control (b), and control (c) on mean val hF1. The user then scores FINAL once on test with judges/score_s3_test.py; the claim holds only if test hF1 also rises on all 3 models. Anything else is a null.
```

---

## S4. Training changes and runs (Step 4). Needs your GPU approval.

```
TASK name: s4_training. LIB as above. Code on Torch at /scratch/<netid>/bst-replication (training entry `python -m bstrep run cpjku ...`, trainer in external/cpjku/src/dcase2026_task1/experiments/training.py, split code in data/splits.py, added modules in models/modifications/). Helpers to load checkpoints and evaluate: /scratch/<netid>/bst-replication/exp789/lib7.py. Existing results: results/cpjku_runs and LIB/../README.md.

All changes must be additive: with default flags, outputs must reproduce existing runs. Prove it first: rerun baseline (lclap, seed 865021, head-lr 1e-4, fold 0) with defaults and confirm test hF1 79.77 (+/- 0.1). Log the job id and result.

WORK, in order (log every change, save a patch file per change as an artifact):
1. Folds: make sure `bstrep run cpjku` can run folds 1 to 4 (pass-through flag if missing). Submit lclap and lclap_c1a, folds 0 to 4, seeds 865021/865022/865023, --head-lr 1e-4, --llm off. Skip combinations that already exist for fold 0. Job names s4-<arm>-f<fold>-s<seed>, mail on failure only. Log every job id.
2. Flag --confidence-weighting {off,weight,smooth} (default off): use the metadata "confidence" column (1 to 5) of BSD10k. "weight": loss weight 0.5 for confidence <= 3; "smooth": label smoothing 0.2 for confidence <= 3, 0 otherwise. Never touch val/test labels or metrics. Run lclap fold 0, 3 seeds, for each mode.
3. Flag --module-init-seed N: added modules of the modified arms start from the same values in every seed. Run lclap_c1a fold 0, 3 seeds, with N=20261208, then average the 3 checkpoints' weights and evaluate (reuse exp789/soup8.py logic). Report soup vs mean of seeds vs 3-seed logit ensemble.
4. Distillation: flag --teacher-logits PATH, --distill-weight w (default 0). Teacher = mean softmax of the 3 existing fold-0 lclap seeds on TRAINING clips only (export them first with lib7; never use val/test logits as targets). Train lclap fold 0, 3 seeds, w=0.5, temperature 2.

PRE-REGISTERED CRITERIA (copy into PREREG.md)
A change counts as a gain only if its 3-seed mean test hF1 beats the 3-seed baseline mean AND the paired difference is positive on at least 2 of 3 seeds, on every fold it was run on. Report all numbers, including losses.

Definition of done: reproduction check, patches, all job ids, a results table (arm, fold, seed, test hF1, accuracy), the comparisons above, run folder in LIB/runs/s4_training/<run_id>/.
```

---

## S5-lite. Output-bias edit programs across 15 models (Step 5, narrowed 2026-12-10). Ready.

Replaces the original S5 (free-form edits), whose condition was not met. Runs on this Mac, CPU, seconds per call. Suggested: Opus, xhigh.

```
TASK name: s5_bias. LIB as above. Budget: 40 scoring calls.

Goal: improve 15 trained sound classifiers (5 data folds x 3 seeds, same recipe) with ONE small program that edits each model's output-layer bias. The program is a Python file defining
    GRID = [theta, ...]               # 1 to 25 values (numbers or tuples); the sandbox picks one theta shared by all 15 models
    def bias(info, theta):            # returns 23 numbers, added to that model's output logits
info holds, for one model: class_names, top_level (the 5 group names, one per class), fold, seed, train_counts (23 ints, that fold's training labels), val_logits (that model's validation logits, n x 23, WITHOUT labels). No labels ever reach bias(). Programs must be general rules (statistics of train_counts, val_logits, the class hierarchy, a few constants); do not hard-code 23 hand-tuned numbers.
Metric: hierarchical F1, the mean over 23 classes of per-class F1 where a wrong class in the right top-level group earns 0.375 credit. Errors on small classes cost as much as on large ones.

FILES YOU MAY OPEN
- LIB/s5_inputs/s5lib.py and LIB/s5_inputs/bias_sandbox.py (read them; they define the API)
- LIB/s5_inputs/controls/*.py (the control programs)
- LIB/audit_inputs/class_definitions.csv
- your own run folder
Nothing else. Do not open s5_val.npz directly: use only the sandbox. Never open anything in test_PRIVATE/ or gpu_fold5/.

SANDBOX
    sys.path.insert(0, "<LIB>/s5_inputs"); from bias_sandbox import Sandbox
    sb = Sandbox(run, budget=40); sb.class_names; sb.top_level
    r = sb.score("/path/to/program.py")
r has: theta, val_mean_change (theta picked on all 15 validation sets, so optimistic), lofo_mean_change (theta picked on 4 folds and scored on the 5th, the HONEST estimate), lofo_per_fold, fold_mean_change, models_positive, val_se, mean_abs_bias, per_class_recall_change. Each score() counts. sb.score_control(path, label) and sb.score_shuffled(path, k) are free and only for step 5. The sandbox copies every program into your run folder and logs every call; still log your hypothesis and decision around each call.

LOOP
1. PREREG.md, then log the plan.
2. Call 1: score LIB/s5_inputs/controls/match_pred_freq.py unchanged (the reference to beat). Log.
3. Write programs. For each: log the hypothesis (which classes or confusions it should fix and why), save the file as an artifact, score it, log the result. Judge by lofo_mean_change, not val_mean_change.
4. Keep a program only if lofo_mean_change beats the best so far and lofo is positive on at least 4 of 5 folds. Otherwise revert. Log the decision.
5. Before your last 3 calls, copy your chosen program to <run folder>/FINAL_program.py and log it. No changes afterwards. Score it as your final call.
6. Controls (free): (a) sb.score_control(LIB/s5_inputs/controls/logit_adjust.py, "a_logit_adjust"); (b) sb.score_shuffled(FINAL_program.py, k) for k = 0..4 (your bias vectors with class order permuted); (c) sb.score_control(LIB/s5_inputs/controls/match_pred_freq.py, "c_match_pred_freq"). Setup reference numbers (lofo / in-sample): (a) -0.06 / +0.05; (c) +0.24 / +0.29, positive on 4 of 5 folds; zero program 0.

PRE-REGISTERED CRITERIA (copy into PREREG.md)
Pass on validation = FINAL has lofo_mean_change > 0, lofo positive on at least 4 of 5 folds, and lofo_mean_change above control (a), above all 5 shuffles (b), and above control (c). The user then scores FINAL once on the 15 test sets with judges/score_s5_test.py; the claim holds only if the mean test change is positive and at least 4 of the 5 fold means are positive. Anything else is a null. If you cannot beat (c), say so plainly; FINAL may then be (c) itself, reported as "no improvement over the reference".
```

---

## S6. Blinded TRAINING-label audit. Ready once `audit_inputs/train_audit_items.jsonl` exists.

Same task as S1, but on training clips flagged by held-out predictions (models that never trained on the clip disagree with its label), plus matched controls. The result sets training weights only; test labels are never changed. If the agent cannot finish in one session, run it twice: PART 1 = first half of the items, PART 2 = the rest, each in its own run folder; the judge merges them.

```
TASK name: s6_train_audit. LIB = /Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/results/weight_space_programming_2026-12/agent_lib
PART: ALL   (or 1 = items in the first half of the file, 2 = the second half; N = number of lines in the file, half = ceil(N/2))

You are auditing sound-clip labels using only the text metadata that came with each clip. You have no audio.

FILES YOU MAY OPEN
- LIB/audit_inputs/train_audit_items.jsonl : one item per line: item id, sound_id, title, tags, description, duration_s, candidate_A, candidate_B.
- LIB/audit_inputs/class_definitions.csv : the 23 classes (class_key, top level, second level, description, examples). Rows with a one-part key such as "m" are top-level groups, not candidates.
Nothing else. In particular do not open audit_inputs/audit_items.jsonl or any earlier run folder. Do not look up sound_ids online, do not open other dataset files.

FOR EACH ITEM decide which candidate class the metadata supports:
- "A" or "B" if one clearly fits better,
- "both" if the metadata fits both about equally (genuinely ambiguous),
- "neither" if neither fits.
Give a confidence 1 to 5 and a one-sentence reason that quotes the metadata words you relied on. Judge each item on its own; do not try to infer which candidate is the "official" label, and do not look for patterns in the item order or ids. Use confidence 4 or 5 only when the metadata words clearly name what the sound is.

PROCEDURE
1. Write PREREG.md (criteria below, plus which PART you are doing), then log kind="plan".
2. Read class_definitions.csv fully first. Write a short note (artifact class_notes.md) on how you will tell apart the pairs that are easy to confuse: m-m vs m-si, m-sp vs m-m, fx-a vs ss-n, fx-v vs ss-u, ss-n vs fx-n, ss-u vs ss-i, fx-m vs fx-o, fx-ex vs sp-p. Log it.
3. Go through your items in file order. After each item, append one line to <run folder>/audit_answers.jsonl:
   {"item": "T0000", "choice": "A", "confidence": 4, "reason": "..."}
   and call run.log("judgment", same dict). Write each line as you go so a crash loses nothing.
4. Every 100 items, log kind="note" with your running counts of A, B, both, neither.
5. When done, verify the answers file has exactly one line per item of your PART, no duplicates; save it with run.save_artifact; finish.

PRE-REGISTERED CRITERIA (copy into PREREG.md)
This task has no pass/fail for you. It is scored by the user with judges/score_train_audit.py against a key you cannot see. Required for a valid run: every item of your PART answered once, one line each, no use of files other than the two listed.

Budget: none, but answer each item once; do not revise earlier answers. If you change your mind about a rule midway, log kind="note" and apply the new rule only to later items.
```

After the agent(s) finish, run (one or two run folders):
`python LIB/judges/score_train_audit.py LIB/runs/s6_train_audit/<run_id> [LIB/runs/s6_train_audit/<run_id_2>]`
It prints the label-noise estimate and writes `gpu_kd/train_audit_weights.json`, which Claude then uses for the re-weighted training runs (`training.py --sample-weight-file`).
