# PIVOT (2026-11-30, revised after independent review): two modifications to CP-JKU stage 1

> **Read this before `MECH_INTERP_AGENT_SPEC.md`.** Where the two disagree, this file wins.
> **Human-facing proposal (full justification, architecture diagram):** https://claude.ai/artifact/HMzBesAULnxFVeoKNTvsmL

## Why the pivot
The supervisor asked for two substantial changes to the team's selected approach:
- one to the **input/encoder path**;
- one to the **cross-modal fusion**;
- at least one of them must require retraining.

The previous long list of small tweaks (A0–A5, IM-001…IM-012) is retired. This revision applies an independent blind review from 2026-11-30.

## The selected approach
CP-JKU **stage 1** as a single model:
- LAION-CLAP `lclap` (630k-audioset-best), fine-tuned end to end, with the GPT-5.4-mini prior on.
- No pseudo-label stages and no ensemble.

Reference numbers:
- **Authors:** 78.65 ± 0.71 without the prior and 80.96 ± 0.24 with it. Source: CP-JKU workshop preprint, Table 1 (`external/cpjku/DCASE2026_workshop_preprint.pdf`).
- **Our replication:** 80.05 hF with the authors' recipe, seed 865021, Kaggle batch 9 × 2 accumulation.
- **Gap:** ours is 0.9 hF below the authors' mean. B0's 5 seeds settle whether that is seed noise. All comparisons are made against our own B0.

## Baseline facts (from `results/mechlab/e3_caption_prior_autonomous/eval/arrays.npz`)

These numbers come from the **test** split, so they motivated the plan and cannot confirm it. Recompute them on validation.

**Errors**
- 399 errors in total.
- 217 are copies of a wrong q.
- 120 are cases where q was right but was ignored.

**The prior q**
- q alone: top-1 69.98%, ECE 0.141.
- AUC(max q predicts that q is correct) = 0.727.
- q is **sparse**: `extract_llm_label_prior` (training.py L1187–1228) sets every unlisted class to exactly 0.
- A missing or empty prediction gives `None`, which becomes an all-zero row, so m = 0.

**Weak classes**

| Class | hF | Errors | Copies of a wrong q |
|---|---|---|---|
| sp-c | 0.472 | 20 | 13 |
| ss-i | 0.566 | 21 | 11 |
| fx-a | 0.576 | 18 | 9 |
| fx-ex | 0.605 | 29 | 25 |
| ss-u | 0.693 | 50 | 31 |

**Uploader overlap**
- 85.8% of test clips share an uploader with train or validation; 74.0% share both uploader and class.
- hF is 81.74 where that shortcut is available and 67.24 where it is absent.

**Segmenting**
- `audio_wrappers.py` L31–36 zero-pads the last 10 s segment, and `lclap/__init__.py` L135 discards the padding mask.
- Segment embeddings are then mean-pooled with equal weight.
- `data_filling="repeatpad"` never fires, because every segment is already exactly 480,000 samples.

## Hygiene fixes applied to EVERY arm (B0 included)
1. **Repeat-padding** of short windows, CLAP's pretraining convention.
2. **One learning rate:** every non-pretrained parameter (old head, E, new modules) uses 1e-4; the pretrained encoders stay at 4e-6. CP-JKU's original recipe trains its head at the encoder rate (training.py L1702–1706). Giving only the new modules a high learning rate would confound every comparison.
3. **Missing prior → uniform q** at training and test time, in arms that use log q (M2, M1+M2).

## M1. Input path: HTS-AT plus a clip-level bidirectional Mamba encoder
1. **Token tap.** Read HTS-AT's final grid **before** `avgpool` in `forward_features`. HTS-AT already unfolds it to (B, 768, 2 bands, 32 steps) per 10 s window, so no geometry re-derivation is needed. Unit-test that pooling this tensor reproduces CLAP's 768-d pooled feature.
2. **Sequence.** Concatenate the 2 bands into 1,536-d per step, then apply LayerNorm and Linear(1536→256). Concatenate the windows in time order, giving L = 32W ≤ 96 steps. Build a validity mask from each clip's true length.
3. **Encoder.** 4 bidirectional Mamba blocks: d 256, state 16, expand 2, dt_rank 16, shared in/out projections (Vim/AuM style), pre-LayerNorm residual.
   - Use a **pure-PyTorch selective scan** by default.
   - For the backward scan, reverse each sequence **within its valid length**; do not flip the whole tensor.
   - Zero the padded positions after in_proj and after the conv, so padding cannot leak through the conv or Δ.
4. **Readout.** Gated attention pooling (Ilse 2018), then Linear(256→512) **zero-initialised**, **added to CLAP's own 512-d audio embedding**. At initialisation M1 therefore equals B0 exactly; unit-test this.
5. **Output for M2.** Export the L × 256 sequence.
6. **Parameters** (measured in PyTorch):

| Part | Parameters |
|---|---|
| in-projection | 396,544 |
| Mamba ×4 | 1,931,264 |
| final LayerNorm | 512 |
| attention pool | 65,921 |
| **total** | **2,394,241** |
| + 256→512 readout | 131,584 |
| **with readout** | **2,525,825** |

## M2. Fusion: two-layer cross-modal fusion transformer
1. **Tokens.** Each source gets its own LayerNorm, a projection to 256, and a source-type embedding.
   - Audio: the M1 sequence plus 1 pooled token, so (L+1) × 256. When M1 is off, 1 pooled token from the 512-d embedding.
   - Caption: 1 token.
   - Prior: 23 learned class tokens (23 × 256).
   - [CLS].
2. **Two layers.** Each layer has:
   - (a) audio tokens cross-attending to [caption + class tokens];
   - (b) [CLS] attending over all tokens;
   - **separate** FFNs for the audio and [CLS] streams (256→512→256);
   - pre-LayerNorm, 4 heads.

   The output is LayerNorm and Linear(256→23) on [CLS].
3. **Prior bias.** Every attention logit to class token c gets **β_h · log(q_c + ε)**, with ε = 1e-3 and q renormalised.
   - **β_h = softplus(θ_h)**, initialised to 1 (θ ≈ 0.5413).
   - β is **excluded from weight decay** and gets a **10× learning rate**. Log it every epoch.
   - Audio and caption tokens get no bias.
4. **Modality dropout,** each with p = 0.1 independently:
   - audio → learned MISSING token;
   - caption → MISSING;
   - q → uniform.
5. **Parameters** (measured): 2,323,239 with M1 tokens; 2,389,287 with one pooled 512-d audio token. Today's head plus E is 2,145,303.

## Controls
- **C1b:** M1 with Mamba replaced by a parameter-matched transformer.
  - 4 layers, d 256, 4 heads, FFN 416, **learned positional encoding over the 96 steps plus a window-index embedding**.
  - About 1.94M parameters in the encoder.
  - Tests: Mamba, or just clip-level context?
- **C1c:** M1, but Mamba runs **within each window only**, trained. Tests: does cross-window context matter? It replaces the old test-time per-window ablation and the pooling-only C1a.
- **C2:** today's head plus **the same per-source LayerNorm** (on h_audio, h_text and m) plus M2's modality dropout. Tests: architecture, or normalisation plus training signal?

## Arms, seeds, settings

| Arm | Audio | Fusion | Seeds | Priority |
|---|---|---|---|---|
| B0 | current (with the hygiene fixes) | current | 5 | 1 |
| M1 | M1 | current | 5 | 1 |
| M2 | current | M2 | 3 | 1 |
| M1+M2 | M1 | M2 | 3 | 1 |
| C1b | transformer control | current | 3 | 2 |
| C1c | within-window Mamba | current | 3 | 2 |
| C2 | current | current + per-source LN + dropout | 3 | 2 |

- **Seeds:** 865021, 327521, 22282, plus 2 more for B0 and M1; record them in the prereg.
- **Training:** weight decay 0.01 (none on β), batch 18 (9 × 2 accumulation on a T4).
- **Selection:** early stopping and checkpoint choice on **validation hF only**.
- **Cost:** 25 runs ≈ 55 T4-hours, or about 70 with 25% slack. The 16 priority-1 runs need about 35, which takes two Kaggle accounts or the NYU cluster.

## Pre-registered analysis (Agent 8 freezes `mechlab/specs/pivot_prereg.yaml` before the first non-B0 run)

**Primary endpoints**
- M1: macro hF on **multi-window clips**, M1 vs B0.
- M2 and M1+M2: pooled macro hF vs B0.

**Tests.** One Benjamini–Hochberg family of 6:
- **Superiority (3):** M1 vs B0, M2 vs B0, M1+M2 vs B0.
- **Equivalence (3):** TOST, ±0.5 hF, for M1 vs C1b, M1 vs C1c, M2 vs C2.

**Confidence intervals.** A hierarchical bootstrap: resample seeds, then clips within class. Always report the seed-level spread.

**Minimum detectable effect.** Compute it from B0's 5 seeds **before** looking at any M1 result. Expect about 1 hF pooled at 3 seeds and about 0.8 at 5; the multi-window subset will need more.

**Labels.** Weak-class results are **exploratory**, because the classes were picked on test. Mechanism counts are reported on validation as well as test.

## Mechanism checks

**M1**
1. Its gain over B0 is larger on multi-window clips than on single-window clips.
2. C1c falls short of M1 on multi-window clips.

**M2**
1. Copied-prior errors fall **and** right-prior-ignored errors do not rise by as much. Report both, against B0's multi-seed means.
2. The E1 wrong-prior induction assay shows less pull.
3. [CLS] attention mass on class tokens predicts that q is wrong **with AUC above 0.727**, which is q's own max-prob, or above 0.5 within max-q bins.
4. Report the distributions and ranges of β and of that attention mass, plus the fraction of errors where q(true) = 0.

**Report for every arm**
- macro hF: pooled, multi-window and single-window;
- per-class hF;
- both uploader strata;
- copied-prior and right-prior-ignored counts;
- the robustness suite: q uniform, q confidently wrong, audio silenced, caption empty.

## First measurements (before any training; needs audio durations on Kaggle or the cluster)
1. The exact multi-window share over all 2,192 held-out clips, and over the full corpus.
2. The authors'-recipe checkpoint's error rate and copied-prior rate by window count.

## Agent reassignment

| Agent | New job |
|---|---|
| 2 Model internals | Compute the clip durations, the multi-window share and the error-by-window-count table. Confirm the pre-avgpool tensor shape in the `lclap` checkpoint. |
| 5 CLAP ownership | Build the token tap in the owned loader. Parity test: pooled tap equals CLAP's pooled feature (to within 1e-5). |
| 6 Infrastructure | Add M1, M2, C1b, C1c, C2 and the hygiene fixes as **config flags in the existing `bstrep` CP-JKU runner**. Unit tests: untrained M1 equals B0; masks (forward and backward); finite outputs under each dropped source; β stays finite with sparse q; parameter counts match the tables above. Run the B0 seeds first. |
| 3 Fallback | M2 mechanism checks: paired error counts, the E1 assay, attention-vs-q-wrong AUC against 0.727, β trajectories. |
| 4 Redundancy | M1 mechanism checks: the multi-window split, C1c and C1b equivalence tests. |
| 8 Validation | Freeze the prereg; run the hierarchical bootstrap and TOST; review every claim. |
| 7 Interface | One results table and one figure per modification for office hours (week of 2026-12-07). |
| 1 Research architect | Keep the proposal's prior-art notes current: Colotti (TAU), Han (CSU), XJTLU, Kil (Medisensing). |

## Paused (archived, not deleted)
- New HATR architecture arms.
- E4, E5 and E7 open-ended interpretability.
- E6 phase B v4.
- Further call-control hardening beyond what M1/M2 need.

## Human workstreams — owners MUST be named before the plan is sent (Shaahid, Karuna, Yunhao)
- **A:** input path (M1, C1b, C1c).
- **B:** fusion (M2, C2).
- **C:** training and compute.
- **D:** evaluation and write-up.
