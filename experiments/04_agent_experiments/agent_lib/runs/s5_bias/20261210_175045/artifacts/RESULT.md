# s5_bias: RESULT

**Status:** done. FINAL **passes the pre-registered validation criteria**, but by a small margin over the reference (c). The test set has not been scored: the claim is open until the user runs `judges/score_s5_test.py` once.

## FINAL program
`FINAL_program.py` (sha256 `be2d71b1…afd114eb`) is P06, "plug-in expected-hF1 with prior-corrected soft labels". For each model, using only its unlabelled validation logits and training counts:
1. Soft labels P = softmax(beta · L / sd). Here sd is that model's logit spread.
2. An EM prior correction rescales P so that its mean equals the training class prior.
3. Coordinate ascent finds the 23 biases that maximise the hierarchical F1 computed from the soft confusion matrix, with credit 1 / 0.375 / 0.
4. The result is multiplied by a shrink factor.

theta = (beta, shrink), a grid of 12. Selected on all 15 models: (2.0, 1.0).

There are no hard-coded per-class numbers. The only constants are the metric's 0.375 credit and the optimiser step sizes.

## Headline (validation, change in hF1 points; baseline mean hF1 = 79.80)

| | lofo (honest) | in-sample | lofo folds > 0 | per-fold lofo (f0..f4) |
|---|---|---|---|---|
| **FINAL (P06)** | **+0.307** | +0.454 (SE 0.126, 13/15 models > 0) | **5/5** | +0.043, +0.387, +0.178, +0.374, +0.551 |
| (a) logit_adjust | −0.058 | +0.049 | 1/5 | |
| (b) shuffle k=0..4 | −0.546, −0.673, −0.466, −0.655, −0.672 | −0.45 to −0.58 | 0–1/5 | |
| (c) match_pred_freq (reference R) | +0.244 | +0.287 | 4/5 | −0.051, +0.328, +0.170, +0.296, +0.478 |
| zero program | 0 | 0 | | |

The control numbers reproduce the setup reference values: (a) −0.06 / +0.05 and (c) +0.24 / +0.29.

Pre-registered validation criteria:
- lofo > 0: yes.
- Positive on ≥4/5 folds: yes (5/5).
- Above (a): yes.
- Above all 5 shuffles: yes.
- Above (c): yes, by +0.063.

## How much to believe it
- **The gain over the reference is small.** FINAL − (c) is +0.063 hF1 points in lofo. Paired by held-out fold it is +0.094, +0.059, +0.009, +0.078, +0.073, so FINAL is ahead on 5/5 folds (sd 0.033).
- **That paired comparison is honest about theta selection only, not about program selection.** FINAL was the best of 5 new programs scored on the same 5 validation folds. Expect some winner's-curse shrinkage on test.
- **FINAL is effectively tied with another program.** P03 (frequency matching) scored lofo +0.306; FINAL's lead over it is 0.001. The exploration found several label-free rules worth about +0.24 to +0.31 lofo, not one clearly better rule.
- **Theta selection is not stable.** The LOFO splits picked beta = 3 on 4 of 5 folds and shrink 0.5 on 2 of 5, while the all-fold pick is (2, 1). The in-sample number (+0.454) is optimistic; use +0.307.
- **The correction is larger than R's** (mean |b| 0.63 vs 0.12). Recall moves a lot per class: sp-c +10.0, fx-a +12.4, fx-v +4.8, fx-ex +3.6; ss-n −4.1, ss-s −4.0, m-sp −2.3, fx-h −2.2. The net effect comes from trading recall on larger or well-recognised classes for recall on under-predicted small classes.
- The whole effect is about +0.3 points on a baseline of about 79.8 hF1. It is real on validation by the pre-registered rule, but small.

## Programs scored (7 of 40 calls)

| call | program | lofo | in-sample | folds+ | decision |
|---|---|---|---|---|---|
| 1 | reference R (match_pred_freq) | +0.244 | +0.287 | 4 | baseline |
| 2 | P02: converged argmax-frequency matching × shrink | +0.271 | +0.353 | 4 | keep |
| 3 | P03: matching to p_train^alpha × shrink | +0.306 | +0.353 | 4 | keep (alpha = 1 always chosen, so it is P02 on a coarser grid; the gain is a grid artefact) |
| 4 | P04: plug-in expected hF1, raw soft labels | +0.237 | +0.237 | 5 | revert |
| 5 | P05: blend of P02 and P04 | +0.260 | +0.392 | 4 | revert (largest in-sample/lofo gap) |
| 6 | P06: plug-in expected hF1, EM prior-corrected soft labels | +0.307 | +0.454 | 5 | keep |
| 7 | FINAL (= P06, frozen) | +0.307 | +0.454 | 5 | final |

I stopped after 6 exploratory calls on purpose. Scoring more variants on the same 5 folds would mostly select noise.

## Deviations and problems
- The task said "LIB as above" without a path. I found LIB by file-name search (names only).
- A first driver launch failed at `import numpy` (wrong interpreter) before any Run or Sandbox existed. No call was used.
- `run.save_artifact` cannot register a file that already lives in the run folder (SameFileError). PREREG.md is registered as the copy `artifacts/PREREG.md`; the original is unedited.
- Two small errors in my own helper scripts:
  - A NameError after the freeze decision was logged, before the copy. The freeze was redone.
  - A NameError after score call 7 had returned. The call 7 result was recovered from the ledger and **not re-scored**.
- "Before your last 3 calls" was read as: FINAL frozen while ≥3 budget calls remain (it was frozen with 34 left), then scored as my last call. This interpretation was logged in the plan. Literally, FINAL was frozen right before the last call I made.
- The keep rule kept P03 although I judged its gain to be a grid artefact. That is logged; it does not affect FINAL.
- beta = 2 in P05 was fixed from call 4's result (a development choice). P05 was reverted.
- Programs were smoke-tested on synthetic random logits before scoring. No project data was used for that.
- No forbidden files were opened. No violations.
