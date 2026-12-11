# NYU Torch runs, 2026-12-07

Stage 1, seed 865021 only, no GPT-5.4-mini prior, test hierarchical F1 (x100).
"4e-6": every parameter at 4e-6. "1e-4": pretrained CLAP at 4e-6, everything else at 1e-4.

| Arm | What it is | 4e-6 | 1e-4 |
|---|---|---|---|
| lclap | baseline | 78.07 | 79.77 |
| lclap_m1 | Mamba encoder | 78.35 | 78.44 |
| lclap_c1a | attention pooling only | 78.43 (Kaggle) | 80.25 |
| lclap_c1b | transformer instead of Mamba | 77.45 | 79.65 |
| lclap_c1c | within-window Mamba | 78.32 | 78.66 |
| lclap_m2 | co-attention fusion (includes M1's Mamba, templated text) | 78.31 | 79.81 |
| lclap_c2 | deep MLP control for M2 | 61.66 | 78.46 |

Notes
- One seed per cell. Not enough to call differences of about 1 hF.
- c2 at 4e-6 did not train properly; m2 and c2 ran to the 30-epoch cap.
- Checkpoints and captures are only on Torch: /scratch/<netid>/bst-replication/results/

## M1's clip-length check (full output: window_split.txt; script: tools/window_split.py)

Prediction: M1 beats the baseline on multi-window clips (887 of 2192) and about ties on single-window clips (1305).
Result: not supported. M1 minus baseline, mean hierarchical credit per clip, 95% bootstrap over clips:

| Setting | single-window | multi-window | multi minus single |
|---|---|---|---|
| 4e-6 | +0.14 [-1.06, +1.27] | +0.54 [-1.71, +2.69] | +0.39 [-2.13, +2.78] |
| 1e-4 | -1.82 [-3.08, -0.56] | -0.35 [-2.45, +1.56] | +1.47 [-1.08, +3.79] |

Do not use all-class macro hF on these subsets: 11 of 23 classes have fewer than 10 clips in one group,
which moves the score by several points. Intervals cover clip sampling only, not seed variance.
