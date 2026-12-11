# Plan v2: agents that read and write weights, aimed where they can help

Replaces v1 (archived in `agent_lib/old_v1/`). Why v1 was dropped: its agent-dev set (~700 clips) had noise of about 0.6 hF1 points against target effects of 0.2 to 0.4; its Track A described the wrong module (c1a pools up to 96 encoder tokens into a zero-init correction of the 512-d CLAP audio embedding, not per-window embeddings); and it changed the core training split for low-prior tracks.

## Evidence this plan is built on (fold 0, baseline lclap, 3 seeds, head-lr 1e-4)
- About 65% of errors are on clips whose annotators rated their own confidence 1 to 3 (38% of clips). Error rate 30 to 52% there, 7 to 11% at confidence 4 to 5.
- 12.9% of clips are wrong in all 3 seeds (stable errors); 11.1% are wrong in only some (these are what ensembles fix).
- 59% of errors are multi-window clips (40% of clips). 229 errors cross top-level classes, 177 stay within one.
- Most confused pairs: m-m to m-si, fx-a to ss-n, fx-v to ss-u, ss-n to fx-n, ss-u and ss-i both ways.
- The baseline head input is 1024-d: the CLAP audio embedding (512, joint audio-text space, averaged over 10 s windows) concatenated with the CLAP text embedding of a per-clip metadata summary (512). So class-text vectors from CLAP's text tower can be compared directly with half of the head input.
- Earlier: weight edits of existing checkpoints (exp 2 to 7) were null; 3-seed logit ensembles gave +0.5 to +1.3; seed soups worked only for the unmodified baseline; hierarchical decoding gave about 0.

## Steps

**Step 1. Error audit (agent reads; CPU; ready now).** 564 blinded items: the 282 stable errors plus 282 clips the model gets right, matched on true class. Each item shows title, tags, description, duration and two candidate classes in random order (dataset label and either the model's prediction or, for controls, its runner-up). The auditor does not know which items are errors or which candidate is the dataset label. Scored by the user with `judges/score_audit.py`.
- Output: label-noise estimate = P(auditor prefers the model's class | error) minus P(auditor prefers the runner-up | control); ambiguity excess; both by annotator confidence and window type.
- Use: decides how much of the error is fixable at all. Not used to change test labels or to select models on this test set.
- Limit: the auditor sees text metadata, not audio.

**Step 2. Alignment check (one GPU job, ready: `agent_lib/jobs/align_export.py`).** Zero-shot accuracy of audio-vs-class-text and metadata-vs-class-text, for the fine-tuned models and for pretrained CLAP, plus export of head inputs, logits and head weights for val and test, and the fine-tuned text tower for local CPU use.
- Gate: if fine-tuned zero-shot accuracy is near chance (about 4%) while pretrained is clearly higher, the fine-tuned text tower has drifted; Step 3 then uses pretrained text vectors only through a learned-free linear map, or is dropped.

**Step 3. Agent writes weights through language.** The agent writes class texts (focused on the confused pairs); the CLAP text tower turns them into 23 vectors; they become a side path added to the trained head: logits = head(x) + alpha * s * cos(x_audio, t_c) (optionally also the metadata half). Only alpha is chosen numerically, on validation. No gradients. Scored on 3 seeds' validation as one program; test once by the user.
- Pass: mean paired val gain > 0 on all 3 seeds and test gain > 0 on all 3 seeds, and beats two controls: texts from the plain class names, and the agent's texts with class assignments shuffled.

**Step 4. Training runs that follow from the evidence (needs your GPU approval, about 11 GPU-hours for the first part).**
1. Baseline and c1a on folds 0 to 4, 3 seeds (existing code; check that `bstrep run cpjku` accepts a fold, otherwise add a pass-through flag). Required for every claim.
2. Confidence-aware loss: down-weight or label-smooth clips with annotator confidence 1 to 3 (flag, default off). 3 seeds, 5 folds if fold 0 shows a gain.
3. Shared init for added modules across seeds, then test seed soups of c1a.
4. Distil the 3-seed ensemble into one model (teacher logits from the existing runs, on training clips only).

**Step 5 (only if Steps 1 to 3 find a fixable slice). Edit programs across 15 models.** An agent writes a function edit(weights) -> weights, applied unchanged to 5 folds x 3 seeds, scored as paired change on each model's own validation (about 26,000 clip evaluations), test once at the end.

## Order
Now: Step 1 (CPU) and Step 2 (one job, once Torch is reconnected). Then Step 3. Step 4.1 can run in parallel once approved. Step 5 last, conditional.

## Honest expectation
Step 1 is the most informative and likely shows a large share of stable errors are label noise or genuine ambiguity. Step 3 has a modest prior: CLAP zero-shot is usually far below supervised accuracy, so expect gains only on a few confused or rare classes, if any. Step 4 is where measurable score gains are most likely (ensemble distillation, confidence-aware loss, c1a across folds).
