# Modifications 1 & 2: implementation + how to run on NYU HPC ("Torch") and Kaggle

This package implements the two proposed architecture changes and their four
controls as new, additive code. **Nothing in CP-JKU's vendored
`external/cpjku` was hand-rewritten in a way that has to be remembered and
redone.** The canonical source lives at the top level, **`bst-replication/modifications/`**
-- a sibling of `bstrep/`, not inside `external/cpjku/`. That matters:
`external/cpjku` is a `git clone` of a pinned upstream commit
(`bstrep/pins.py`), re-cloned/re-checked-out by `bst setup --repos` on Mac,
HPC, *and* Kaggle (the K-notebooks explicitly exclude `external/` from the
uploaded code dataset, precisely so it's always rebuilt from the pin, not
shipped stale). Anything hand-edited only inside the cloned copy would
silently vanish the next time `bst setup --repos` runs there.

So instead, `bstrep/cpjku_patch.py` re-applies this automatically, every
time `clone_repos()` clones or re-checks-out `cpjku`: it copies
`modifications/` into the freshly cloned package tree and applies 3 small,
idempotent, additive text patches to `training.py` (same 3 edits described
below). It's called from inside `fetch.py`'s `clone_repos`, so it runs
wherever `bst setup --repos` already runs -- no extra step on HPC, no extra
step on Kaggle, no "don't forget to re-patch" instruction to follow by hand.

## What's here

| File | What it is |
|---|---|
| `mamba_block.py` | Pure-PyTorch bidirectional selective-SSM (Mamba) encoder — Modification 1. No `mamba-ssm` CUDA kernel dependency. |
| `coattention.py` | Two-stream audio↔metadata-text co-attention fusion — Modification 2. No GPT/LLM input anywhere. |
| `controls.py` | C1a (attention-pool only), C1b (plain transformer), C1c (within-window Mamba), C2 (deep MLP, no cross-attention). |
| `metadata_text.py` | Templated (no-LLM) metadata→text: `title. Tags: a, b, c. description.` |
| `audio_tokens.py` | Extracts HTS-AT's pre-pool token grid (`encode_audio(...)["fine_grained_embedding"]`) and per-token RoBERTa states (`text_branch(...)["last_hidden_state"]`), grouped/padded per clip. |
| `arm.py` | Wires all of the above into the exact `AudioEmbeddingModel` protocol `training.py` already uses, as new `LAIONCLAPEmbeddingModel` subclasses. This is the only file `training.py` imports from. |
| `tests/test_modifications.py` | Pure-PyTorch unit tests: shapes, parameter counts, the M1-zero-init-reproduces-B0 property, padding-invariance, the M2 caption-ablation mechanism check, param-matching C2 to M2. Runs anywhere, no checkpoint, no GPU, <5s. |
| `tests/test_audio_tokens.py` | Unit tests for the segment→clip token-grouping and fine-grained-embedding-shape-flattening logic, with synthetic tensors. |

Both test files were run in this session (`python3 tests/test_modifications.py` and `python3 tests/test_audio_tokens.py`) — **14/14 pass.** They do not touch `laion_clap`, Lightning, or the real dataset, so they verify the new math/masking is correct, not that the real CP-JKU integration runs end to end — that needs a GPU with the checkpoint, which this sandbox doesn't have. Run them on Torch too before a real training job, since torch's CPU build is fine for them:

```bash
cd /scratch/<netid>/bst-replication/external/cpjku/src/dcase2026_task1/models/modifications
python3 tests/test_modifications.py && python3 tests/test_audio_tokens.py
```

## New `--embedding-model` values

Each is a drop-in value for the existing `--embedding-model` flag / `bstrep --backbones` list — no new CLI flags were added.

| Value | Arm | Output fed to the existing `fusion_head` |
|---|---|---|
| `lclap_m1` | Modification 1 | 1024-d (512 Mamba-corrected audio + 512 text, same as B0's text path) |
| `lclap_c1a` | Control: attention-pool only, no Mamba | 1024-d, same shape |
| `lclap_c1b` | Control: plain transformer, not Mamba | 1024-d, same shape |
| `lclap_c1c` | Control: Mamba scanned within-window only | 1024-d, same shape |
| `lclap_m2` | Modification 2 | pooled-fused feature vector (512-d: `2*d_model`), classified by the same generic `fusion_head` every other arm uses |
| `lclap_c2` | Control: deep MLP, no cross-attention, same inputs as M2 | feature vector of matching width |

B0 itself (`--embedding-model=lclap`) is untouched — none of the above branches run unless you ask for one of these six strings.

**Never combine these with `--use-llm-prior-embedding-fusion`** (the GPT-5.4-mini class-probability-prior toggle) — that's a different "no GPT/LLM" boundary than this proposal draws, and `training.py`/`bstrep/runs.py` both now raise/guard against it for these six arms specifically.

## The 3 additive patches

1. **`external/cpjku/.../training.py`** (applied automatically by `cpjku_patch.py` on every `bst setup --repos`, not hand-maintained in the clone): new import (`from dcase2026_task1.models.modifications.arm import ...`), six new `EMBEDDING_SAMPLE_RATES` entries (all `48000`, same as every other `lclap*` variant), and two new `if` branches in `build_embedding_model` dispatching to `arm.py`'s builders. `ClassificationLightningModule.__init__`/`forward` are **not touched** — every arm returns the same `(embedding_sequence, embedding_padding_mask)` shape B0 already returns, so the generic fusion head and training loop don't know the difference.
2. **`bstrep/runs.py`** (a permanent part of the main repo, not the cloned vendor copy — no re-apply needed): `cpjku_plan` now forces `llm=(False,)` for these six backbones regardless of `--llm both|on|off`, so a sweep across backbones doesn't submit instantly-failing LLM-fusion jobs for them.
3. **`bstrep/fetch.py`**: `clone_repos()` calls `apply_cpjku_modifications_patch(p)` right after cloning/checking-out `cpjku`. Idempotent (checks for a marker string before re-patching `training.py`; always safe to re-copy `modifications/`).

`bstrep/__main__.py` needed no change — `--backbones` was already a free comma-split string with no `choices=` restriction.

If CP-JKU's pinned commit ever changes (`pins.py`), `cpjku_patch.py`'s `_patch_training_py` raises a clear error naming exactly which of the 3 string anchors no longer matches, rather than silently skipping the patch or corrupting the file.

## Running on Torch

Same pattern the project already uses, just with new backbone names:

```bash
ssh torch   # or whatever your ssh_config_torch alias is
cd /scratch/<netid>/bst-replication

# quick correctness smoke test (CPU, no checkpoint, seconds):
cd external/cpjku/src/dcase2026_task1/models/modifications
python3 tests/test_modifications.py && python3 tests/test_audio_tokens.py
cd /scratch/<netid>/bst-replication

# one GPU job training all six new arms + controls, seed 865021, stage 1 only, no GPT prior:
sbatch --account=$TORCH_ACCOUNT hpc/jobs/gpu.sbatch \
  "python -m bstrep run cpjku --stages 1 --seeds 865021 \
   --backbones lclap_m1,lclap_c1a,lclap_c1b,lclap_c1c,lclap_m2,lclap_c2 --llm off"

# or one arm at a time, e.g. just Modification 1:
sbatch --account=$TORCH_ACCOUNT hpc/jobs/gpu.sbatch \
  "python -m bstrep run cpjku --stages 1 --seeds 865021 --backbones lclap_m1 --llm off"
```

`bstrep run cpjku` plans and executes via the exact same `CPRun`/`cpjku_capture.py`/`training.py` subprocess path every other backbone already uses — nothing new to learn about job submission, only new backbone names.

## Running on Kaggle (overnight, T4 x2)

`notebooks/kaggle/K3_modifications_overnight.ipynb` (generated by `tools/build_notebooks.py`, same
convention as K0/K1/K2) runs all six arms in one overnight session:

1. Attach the `bst-replication` code dataset (now including the top-level `modifications/` folder — it
   is NOT excluded by the notebook's `shutil.copytree(..., ignore=...)`, unlike `external/`) and the
   `bst-data` dataset from K0.
2. Cell 4 runs the two pure-PyTorch unit test files first (no checkpoint, no GPU, <5s) so a broken edit
   fails fast instead of 11 hours in.
3. `bst setup --repos` clones `external/cpjku` fresh and `cpjku_patch.py` applies the patch automatically
   — nothing Kaggle-specific needed here, same mechanism as HPC.
4. The six arms are split 3-and-3 across both T4s and each GPU trains its three sequentially, same
   `--max-hours 11.3` time-budget guard K2 uses.

Save Version > Save & Run All, and it runs unattended overnight. A second pass (for the 3 arms that didn't
fit in one session) attaches the previous version's output as a new input — `bst restore` skips what's
already finished.

## What's verified vs. what the first real run will tell you

**Verified in this session** (pure PyTorch, no laion_clap): masking correctness (padding content never changes M1's output), the zero-init property (an untrained M1 reproduces B0's audio embedding exactly, bit for bit), M2 vs C2 parameter counts matching to 0.06%, M2's caption branch changing the output when ablated (so it isn't dead weight by construction), and `metadata_text.py` never calling any model or network for the text template.

**Already hit on a real Kaggle T4 run, and fixed:** the installed `laion_clap`'s `fine_grained_embedding` came back as an already-flattened 3D `(num_segments, 1024, 768)` tensor (not the 4D `(B, C, T, F)` the offline `1.1.7` wheel this repo pins gave me to inspect) — `flatten_fine_grained_embedding` now also handles a 3D `(B, steps, C)`/`(B, C, steps)` input by passing it through rather than reshaping it, since there's no way to tell from the flattened index alone whether a given laion_clap build's "steps" axis is time, freq, or already time×freq combined, and guessing wrong would silently scramble the sequence. The 1024-vs-~32-steps-per-segment mismatch *was* a correctness bug, not just a shape one: `group_segment_sequences_by_clip` fills a clip's budget sequentially, so without subsampling, segment 1 alone (1024 steps) would blow straight through the 96-step clip budget and silently drop segments 2 and 3 of a 30s clip. `extract_fine_grained_audio_tokens` now calls `subsample_time_steps` to uniformly cap every segment at `PER_SEGMENT_STEPS=32` *before* concatenation (first-to-last-spanning indices via `torch.linspace`, not a truncation), so 3 segments × 32 steps fills the 96-step budget exactly, covering the whole clip. Both the 3D-shape handling and the subsample-then-concatenate behavior now have dedicated unit tests in `tests/test_audio_tokens.py` (20/20 passing), including one that reproduces the exact `(27, 1024, 768)` shape from the failing run.

**Still not verified, worth checking on the next real GPU run:**
- `model.text_branch`'s RoBERTa `last_hidden_state` dimension is assumed to be 768 (RoBERTa-base); if CP-JKU's checkpoint uses a different text config this needs a one-line change in `arm.py`'s `text_token_dim`.
- Real wall-clock/VRAM cost of the per-timestep Python loop inside `SelectiveSSM.forward` (≤96 steps × batch) on a T4 — cheap in principle, but only a real run will say whether it's a training-loop bottleneck worth a `torch.compile` or a chunked-scan rewrite.
- Whether the installed laion_clap's flattened `steps` axis (1024 on Kaggle) genuinely spans the same ~10s window per step that `PER_SEGMENT_STEPS=32`'s uniform subsampling assumes evenly-spaced coverage over — if the per-step audio_cfg's timing differs in this laion_clap build, the actual window covered by the 32 kept steps per segment could be checked by printing a segment's raw `steps` count once (`fine_grained.shape[1]` right before it's subsampled) and sanity-checking the clip's expected `SF`/hop length against it.
