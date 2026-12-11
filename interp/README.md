# Interpretability toolkit

Every analysis works on an **adapter**. An adapter gives three things:
- `model`: an `nn.Module` whose forward takes the modality blocks in order and returns logits;
- `sites`: named internal modules where activations are read or patched;
- `evalset`: the aligned inputs, labels and clip ids.

| Adapter | Model | Modalities | Sites |
|---|---|---|---|
| `HATRAdapter` | official baseline, any Kucukoglu member (same `BaseClassifier` family) | audio, text (+ aux) | `audio_encoder`, `text_encoder`, `latent`, `res_block_0`, `res_block_1` |
| `CPJKUHeadAdapter` | CP-JKU fusion head, rebuilt from a capture | audio, text, llm (the m = qᵀE block) | `hidden_0` (post-GELU) |
| `PrecomputedLogitsAdapter` | members known only by saved logits | n/a | ensemble analysis only |

Libraries:
- **[nnsight](https://nnsight.net)** reads and overwrites activations (probes, patching, SAE ablations);
- **[Captum](https://captum.ai)** computes Integrated Gradients;
- **scikit-learn** fits the probes and clustering metrics.

`run_all.py` runs them all and writes `report.json` plus one CSV/JSON (and PNG) per analysis.

## The analyses

| Module | Question it answers | Main output | How to read it |
|---|---|---|---|
| `modality_ablation` | How much does the prediction depend on each input block? | `modality_ablation.csv` | Compare hF after replacing a block with: zeros; its mean; another clip's block; a same-class clip's block; a different-family clip's block. A same-class swap costing little while a different-family swap costs a lot means the model uses the block's *class* content, not clip-specific detail. |
| `activation_patching` | After corrupting one modality, where inside the model is that information carried? | `activation_patching.csv`, `activation_patching_units_<site>.csv` | Recovery = (LD_patched − LD_corrupt)/(LD_clean − LD_corrupt), with LD = true-class minus donor-class logit. Whole-site patching localises *which encoder* carries the evidence (sites after fusion trivially recover 1). Unit-level patching at the first post-fusion site ranks individual units. |
| `attribution` | Which modality, and which input dimensions, drive each decision? | `attribution.json`, `attribution_by_top.csv`, `…_by_class.csv` | The Integrated Gradients share of each modality per clip, averaged per family and class, and for correct vs. wrong predictions. Check `completeness_error_rel_median` stays small (raise `n_steps` if not). |
| `probes` | What is linearly decodable at each site? | `probes.csv` | Accuracy minus a permuted-label control = **selectivity** (Hewitt & Liang, 2019). The **uploader** task is a shortcut check: high selectivity means the model encodes who uploaded the clip, a leakage risk on Freesound data. |
| `fusion_weights` (HATR) | How does the built-in attention fusion weigh audio vs. text? | `fusion_weights_per_clip.csv`, `…_by_class.csv` | Attention weights are not attributions: compare them with `attribution` and `modality_ablation` before drawing conclusions. |
| `class_geometry` | Does the geometry of learned class vectors recover the BST tree? | `class_geometry.json/png` | Uses CP-JKU's E matrix and the HATR final layer. Reports RSA (Spearman) vs. same-family structure, within- vs. between-family cosine, and how well 5 clusters match the 5 families (ARI). |
| `sae` | What features does the pre-classifier representation use? | `sae_<site>.json`, `sae_features_<site>.csv`, `sae_<site>.pt` | TopK sparse autoencoder (Gao et al., 2024). Per feature: frequency, class profile and purity, top clips (go and listen to them), and the causal effect of removing it (nnsight patch) on the true-class logit. |
| `ensemble_diversity` | Why does averaging models help? | `ensemble_members.csv`, `ensemble_pairs.csv` | Disagreement, error correlation (φ), linear CKA (Kornblith et al., 2019) of logits and of a shared site, and oracle accuracy. Low error correlation with similar member accuracy is what makes Kucukoglu's ensemble work. |

## Suggested research questions

**HATR baseline**
- Do the attention-fusion weights agree with the causal reliance on each modality? Compare `fusion_weights` with `modality_ablation` and `attribution` per class.
- Which classes are audio-driven and which text-driven? Look at `attribution_by_class.csv`, then listen to the clips at the extremes.

**Kucukoglu_NYU**
- Does the cross-modal swap (task1_3) reduce reliance on clip-specific text? Compare the `same_class` text rows of `modality_ablation` between the swap model and the baseline reproduction.
- Do ensemble members differ in *what* they encode, or only in noise? Compare CKA at `res_block_1` with error correlation.
- Does the hierarchical-loss member organise its latent space more hierarchically? Compare `probes` top-level selectivity and `class_geometry` RSA with the mixup-only member.

**CP-JKU**
- How dominant is the LLM prior? Look at the `llm` rows of `modality_ablation`, especially the `other_top` swap, where the LLM vector is taken from a clip of a different family. How often does the model follow the LLM against the audio?
- Does the learned class-embedding matrix E recover the taxonomy (`class_geometry`)? Which classes does it place near each other? Do those match the paper's confusion pairs (ss-i vs. ss-u, ss-n vs. fx-n)?
- Compare stage 1 vs. stage 3 captures. Does pseudo-label pretraining on BSD35k-CS change the uploader-probe selectivity, the attribution shares, or the SAE features?

## Capturing CP-JKU

`cpjku_capture.py` wraps CP-JKU's training entry point. When training ends, CP-JKU reloads the best checkpoint and exports logits for BSD10k, BSD35k-CS and BSD2k. The wrapper records the fusion head's input z for every clip, together with the head weights and the E matrix. `python -m bstrep run cpjku` runs every model through it.

The captures cover **all** BSD10k clips, including those the model was trained on. To analyse only the held-out test split, write its ids with `interp/cpjku_split_ids.py` (the split is deterministic: CP-JKU uses a fixed split seed and fold 0 by default) and pass them with `--ids-file`.

The analysis covers the fusion head on top of the (fine-tuned) encoders. To look inside the audio encoders themselves, wrap `model.embedding_model` with nnsight in the same way.

## References

- Activation patching: Vig et al. 2020; Meng et al. 2022; Heimersheim & Nanda 2024, *How to use and interpret activation patching*.
- Integrated Gradients: Sundararajan et al. 2017.
- Probe control tasks: Hewitt & Liang 2019.
- TopK sparse autoencoders: Gao et al. 2024, *Scaling and evaluating sparse autoencoders*.
- Linear CKA: Kornblith et al. 2019.
