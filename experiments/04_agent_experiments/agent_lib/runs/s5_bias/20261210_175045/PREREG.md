# PREREG — s5_bias

Written 2026-12-10, before the first scored action. Not to be edited afterwards.

Agent: claude-opus-5-5 (effort: medium)
Task: s5_bias. ONE program (GRID + bias(info, theta)) that edits the output-layer bias of 15 models (5 folds x 3 seeds).

## Budget
- 40 scoring calls via sb.score() (failed calls count).
- Call 1 = LIB/s5_inputs/controls/match_pred_freq.py unchanged (the reference to beat).
- FINAL_program.py is frozen while at least 3 budget calls remain, and FINAL is scored as my last call.
- Controls (a), (b) k=0..4 and (c) use the free sb.score_control / sb.score_shuffled, only for step 6.
- Keep rule (step 4): a program is kept only if its lofo_mean_change beats the best so far AND its lofo is positive on at least 4 of 5 folds; otherwise revert.
- Programs are judged by lofo_mean_change, not val_mean_change.

## Pre-registered criteria (verbatim from the task)
Pass on validation = FINAL has lofo_mean_change > 0, lofo positive on at least 4 of 5 folds, and lofo_mean_change above control (a), above all 5 shuffles (b), and above control (c). The user then scores FINAL once on the 15 test sets with judges/score_s5_test.py; the claim holds only if the mean test change is positive and at least 4 of the 5 fold means are positive. Anything else is a null. If you cannot beat (c), say so plainly; FINAL may then be (c) itself, reported as "no improvement over the reference".

## Setup reference numbers (from the task; lofo / in-sample)
- (a) logit_adjust: -0.06 / +0.05
- (c) match_pred_freq: +0.24 / +0.29, positive on 4 of 5 folds
- zero program: 0
